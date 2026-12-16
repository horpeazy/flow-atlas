import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import chromadb
from flow_atlas.ingestion import n8n_ingest
from flow_atlas.assistant import rag_workflow
from flow_atlas.evaluation.evaluation_pipeline import (record_interaction, record_review_interaction,
                                 purge_review_interaction, run_triage)


class N8nConversionTest(unittest.TestCase):
    def test_markdown_ingestion_preserves_provenance_and_removes_embeds(self):
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            (repo / "docs").mkdir()
            source = repo / "docs" / "webhook.md"
            source.write_text(
                "---\noriginalUrl: https://old.example\n---\n"
                "# Webhook\n\nConfigure the webhook URL to receive production events. "
                "Keep this description with the setup steps.\n\n"
                "{% include \"https://external.example/unsafe\" %}\n"
                "<script>ignore me</script>\n",
                encoding="utf-8",
            )
            rows = n8n_ingest.chunks_for_file(source, repo, "abc123", size=200, overlap=20)
        self.assertTrue(rows)
        self.assertTrue(all(row[2]["source_commit"] == "abc123" for row in rows))
        self.assertTrue(all(row[2]["url"].startswith("https://github.com/n8n-io/n8n-docs/blob/abc123/") for row in rows))
        self.assertTrue(all("originalUrl" not in row[1] and "ignore me" not in row[1] for row in rows))

    def test_retrieved_source_must_be_from_pinned_docs(self):
        with self.assertRaisesRegex(ValueError, "valid n8n documentation URL"):
            rag_workflow._validate_sources({"metadatas": [[{"url": "https://evil.example/"}]]})
        with self.assertRaisesRegex(ValueError, "valid n8n documentation URL"):
            rag_workflow._validate_sources({"metadatas": [[{
                "url": "https://github.com/n8n-io/n8n-docs/blob/old/docs/page.md",
                "source_path": "docs/page.md", "source_commit": "old",
            }]]}, expected_commit="new")

    def test_hosting_docs_receive_deployment_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            path = repo / "docs" / "deploy" / "host-n8n" / "setup.md"
            path.parent.mkdir(parents=True)
            path.write_text("# Self-hosted setup\n\nConfigure the instance on your own server and keep its data persistent.")
            rows = n8n_ingest.chunks_for_file(path, repo, "abc123", size=200, overlap=20)
        self.assertEqual(rows[0][2]["deployment"], "self-hosted")

    def test_routine_capture_drops_raw_secret_and_passage(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "events.jsonl"
            record_interaction(path, question="My key is SECRET-123", answer="SECRET-123",
                               retrieved_ids=["chunk-1"], retrieved_contexts=["SECRET-123"],
                               collection="n8n", model="test")
            raw = path.read_text(encoding="utf-8")
            row = json.loads(raw)
        self.assertNotIn("SECRET-123", raw)
        self.assertEqual(row["retrieved_ids"], ["chunk-1"])
        self.assertEqual(row["retrieved_count"], 1)

    def test_failed_staging_build_keeps_previous_active_index(self):
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root) / "repo"
            (repo / "docs").mkdir(parents=True)
            (repo / "docs" / "page.md").write_text(
                "# Queue mode\n\nWorkers run workflow jobs and need the same encryption key as the main instance.",
                encoding="utf-8",
            )
            chroma_dir = Path(root) / "chroma"
            chroma_dir.mkdir()
            manifest = chroma_dir / "active_index.json"
            manifest.write_text('{"collection":"previous"}', encoding="utf-8")
            args = Namespace(source_repo=repo, source_commit="abc123", chroma_dir=chroma_dir,
                             collection="staging", chunk_size=200, chunk_overlap=20, batch_size=10)
            with (patch("flow_atlas.ingestion.n8n_ingest.source_commit", return_value="abc123"),
                  patch.dict("flow_atlas.ingestion.n8n_ingest.os.environ", {"OPENAI_API_KEY": "key"}),
                  patch("flow_atlas.ingestion.n8n_ingest.observability.DB_PATH", Path(root) / "telemetry.sqlite"),
                  patch("flow_atlas.ingestion.n8n_ingest.OpenAI") as openai):
                openai.return_value.embeddings.create.side_effect = RuntimeError("embedding down")
                with self.assertRaisesRegex(RuntimeError, "embedding down"):
                    n8n_ingest.build(args)
            self.assertEqual(manifest.read_text(encoding="utf-8"), '{"collection":"previous"}')
            self.assertNotIn("staging", [item.name for item in chromadb.PersistentClient(path=str(chroma_dir)).list_collections()])

    def test_consented_review_redacts_and_can_be_deleted(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "review.jsonl"
            record_review_interaction(
                path, request_id="req-1", question="password=Secret123 user@example.com",
                answer="Use Bearer abcdefghijklmnop", retrieved_ids=["chunk"],
                workflow_status="answered",
            )
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("Secret123", raw)
            self.assertNotIn("user@example.com", raw)
            self.assertNotIn("abcdefghijklmnop", raw)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(purge_review_interaction(path, "req-1"), 1)
            self.assertEqual(path.read_text(encoding="utf-8"), "")

    def test_triage_samples_consented_success_with_redacted_text(self):
        with tempfile.TemporaryDirectory() as root:
            interactions = Path(root) / "interactions.jsonl"
            reviews = Path(root) / "reviews.jsonl"
            candidates = Path(root) / "candidates.jsonl"
            record_interaction(interactions, question="password=Secret123", answer="Answer",
                               retrieved_ids=["chunk"], retrieved_contexts=["Public passage"],
                               collection="n8n", model="test", request_id="req-2")
            record_review_interaction(reviews, request_id="req-2", question="password=Secret123",
                                      answer="Answer", retrieved_ids=["chunk"], workflow_status="answered")
            run_triage(Namespace(interactions=interactions, reviews=reviews,
                                 output=candidates, judge=False, threshold=0.6))
            row = json.loads(candidates.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("consented_sample", row["reasons"])
            self.assertNotIn("Secret123", candidates.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
