import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

CHAT_SCRIPT = Path(__file__).resolve().parents[1] / "chat.py"


class ChatWorkflowTest(unittest.TestCase):
    def test_stream_chunks_preserve_verified_markdown(self):
        from chat import verified_answer_chunks

        answer = "  **Set the URL** [1]\n\n- Use the test endpoint.\n- Then activate it."
        chunks = list(verified_answer_chunks(answer))
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), answer)

    def test_example_question_starts_a_chat(self):
        outcome = {
            "status": "direct", "answer": "Here is the answer.",
            "retrieved_ids": [], "retrieval_retries": 0, "generation_retries": 0,
            "retrieval_result": {"ids": [[]], "documents": [[]], "metadatas": [[]]},
        }
        with (
            tempfile.TemporaryDirectory() as root,
            patch("flow_atlas.operations.observability.DB_PATH", Path(root) / "telemetry.sqlite"),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "RAG_EVAL_CAPTURE": "0"}),
            patch("flow_atlas.retrieval.rag_client.active_index", return_value={"collection": "n8n_test", "source_commit": "abc123"}),
            patch("flow_atlas.retrieval.rag_client.initialize_rag_system", return_value=Mock()),
            patch("flow_atlas.assistant.rag_workflow.answer_question", return_value=outcome) as workflow,
        ):
            app = AppTest.from_file(str(CHAT_SCRIPT)).run(timeout=10)
            suggestion = app.button[0].label
            app.button[0].click().run(timeout=10)
        self.assertFalse(app.exception)
        self.assertEqual(workflow.call_args.args[1], suggestion)

    def test_suggestions_are_unique_and_stable_during_session(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("flow_atlas.operations.observability.DB_PATH", Path(root) / "telemetry.sqlite"),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "RAG_EVAL_CAPTURE": "0"}),
            patch("flow_atlas.retrieval.rag_client.active_index", return_value={"collection": "n8n_test", "source_commit": "abc123"}),
            patch("flow_atlas.retrieval.rag_client.initialize_rag_system", return_value=Mock()),
        ):
            app = AppTest.from_file(str(CHAT_SCRIPT)).run(timeout=10)
            initial = [button.label for button in app.button]
            app.run(timeout=10)
            rerun = [button.label for button in app.button]
        self.assertEqual(len(initial), 3)
        self.assertEqual(len(set(initial)), 3)
        self.assertEqual(initial, rerun)

    def test_answer_keeps_source_legend_after_chat_rerun(self):
        outcome = {
            "status": "answered", "answer": "Set the webhook URL [1].",
            "retrieved_ids": ["chunk-1"], "retrieval_retries": 0,
            "generation_retries": 0,
            "retrieval_result": {
                "ids": [["chunk-1"]], "documents": [["Webhook configuration"]],
                "metadatas": [[{"title": "Webhook configuration", "url": "https://github.com/n8n-io/n8n-docs/blob/sha/docs/webhook.md"}]],
            },
        }
        backends = {"test": {"name": "test", "path": "/tmp", "collection": "n8n_test"}}
        with (
            tempfile.TemporaryDirectory() as root,
            patch("flow_atlas.operations.observability.DB_PATH", Path(root) / "telemetry.sqlite"),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "RAG_EVAL_CAPTURE": "0",
                                   "CHROMA_DIR": "/tmp", "CHROMA_COLLECTION": "n8n_test"}),
            patch("flow_atlas.retrieval.rag_client.discover_chroma_backends", return_value=backends),
            patch("flow_atlas.retrieval.rag_client.active_index", return_value={"collection": "n8n_test", "source_commit": "abc123"}),
            patch("flow_atlas.retrieval.rag_client.initialize_rag_system", return_value=Mock()),
            patch("flow_atlas.assistant.rag_workflow.answer_question", return_value=outcome),
            patch("flow_atlas.evaluation.ragas_evaluator.evaluate_response_quality", return_value={
                "context_relevance": 0.9, "answer_relevancy": 0.8, "faithfulness": 1.0,
            }) as evaluate,
        ):
            app = AppTest.from_file(str(CHAT_SCRIPT)).run(timeout=10)
            app.chat_input[0].set_value("How do I configure webhooks?").run(timeout=10)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.checkbox), 0)
        self.assertEqual(len(app.slider), 0)
        self.assertEqual(len(app.selectbox), 0)
        evaluate.assert_not_called()
        self.assertTrue(any("abc123" in item.value for item in app.markdown))
        self.assertTrue(any("Webhook configuration" in item.value for item in app.markdown))
        self.assertTrue(any("View sources" in item.label for item in app.expander))
        self.assertTrue(any("View workflow trace" == item.label for item in app.expander))
        self.assertTrue(any("1 passages" in item.value for item in app.text))
        self.assertFalse(any("chunk-1" in item.value for item in app.markdown))

    def test_chat_shows_safe_result_and_records_retry_status(self):
        outcome = {
            "status": "insufficient_evidence",
            "answer": "I couldn't find enough information to answer reliably.",
            "retrieved_ids": [],
            "retrieval_retries": 1,
            "generation_retries": 0,
            "retrieval_result": {"ids": [[]], "documents": [[]], "metadatas": [[]]},
        }
        backends = {"test": {"name": "test", "path": "/tmp", "collection": "n8n_test"}}
        with (
            tempfile.TemporaryDirectory() as root,
            patch("flow_atlas.operations.observability.DB_PATH", Path(root) / "telemetry.sqlite"),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "RAG_EVAL_CAPTURE": "1",
                                   "CHROMA_DIR": "/tmp", "CHROMA_COLLECTION": "n8n_test"}),
            patch("flow_atlas.retrieval.rag_client.discover_chroma_backends", return_value=backends),
            patch("flow_atlas.retrieval.rag_client.active_index", return_value={"collection": "n8n_test", "source_commit": "abc123"}),
            patch("flow_atlas.retrieval.rag_client.initialize_rag_system", return_value=Mock()),
            patch("flow_atlas.assistant.rag_workflow.answer_question", return_value=outcome) as workflow,
            patch("flow_atlas.evaluation.evaluation_pipeline.record_interaction") as record,
            patch("flow_atlas.evaluation.ragas_evaluator.evaluate_response_quality") as evaluate,
        ):
            app = AppTest.from_file(str(CHAT_SCRIPT)).run(timeout=10)
            app.chat_input[0].set_value("How do I fix this webhook?").run(timeout=10)

        self.assertFalse(app.exception)
        self.assertEqual(workflow.call_count, 1)
        self.assertEqual(workflow.call_args.args[1], "How do I fix this webhook?")
        self.assertIn(outcome["answer"], [item.value for item in app.markdown])
        self.assertEqual(record.call_args.kwargs["workflow_status"], "insufficient_evidence")
        self.assertEqual(record.call_args.kwargs["retrieval_retries"], 1)
        evaluate.assert_not_called()
        self.assertEqual(len(app.sidebar.info), 0)


if __name__ == "__main__":
    unittest.main()
