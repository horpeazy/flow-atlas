import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from flow_atlas.evaluation import evaluation_pipeline as evaluation


class EvaluationPipelineTest(unittest.TestCase):
    def test_default_json_dataset_covers_n8n_support_and_holdout(self):
        cases = evaluation.read_cases(Path("evaluation/n8n_cases.json"))
        self.assertGreaterEqual(len(cases), 12)
        self.assertGreaterEqual(sum(case["split"] == "holdout" for case in cases), 4)
        self.assertTrue({"queue_mode", "node_configuration", "troubleshooting",
                         "unanswerable"}.issubset({case["category"] for case in cases}))
        for case in cases:
            evaluation.validate_reviewed_case(case)

    def test_ranked_id_scores(self):
        scores = evaluation.score_retrieval_ids(
            ["wrong", "right", "other"], ["right", "missing"]
        )
        self.assertEqual(scores, {
            "hit_at_k": 1.0,
            "precision_at_k": 1 / 3,
            "recall_at_k": 0.5,
            "mrr": 0.5,
        })

    def test_ragas_retrieval_uses_one_loop_and_closes_client(self):
        client = Mock()
        client.close = AsyncMock()
        relevance = Mock(ascore=AsyncMock(return_value=Mock(value=0.8)))
        precision = Mock(ascore=AsyncMock(return_value=Mock(value=0.7)))
        recall = Mock(ascore=AsyncMock(return_value=Mock(value=0.9)))
        with (
            patch.object(evaluation, "AsyncOpenAI", return_value=client),
            patch("ragas.llms.llm_factory", return_value=Mock()),
            patch("ragas.metrics.collections.ContextRelevance", return_value=relevance),
            patch("ragas.metrics.collections.ContextPrecision", return_value=precision),
            patch("ragas.metrics.collections.ContextRecall", return_value=recall),
        ):
            scores = evaluation.score_ragas_retrieval(
                "Question", ["Evidence"], "Reference", "test-key"
            )
        self.assertEqual(scores, {
            "context_relevance": 0.8, "context_precision": 0.7,
            "context_recall": 0.9,
        })
        client.close.assert_awaited_once()

    def test_candidate_is_not_promoted_without_review(self):
        interaction = {
            "question": "What happened?",
            "answer": "Unknown",
            "retrieved_ids": [],
            "retrieved_contexts": [],
            "feedback": "negative",
        }
        candidate = evaluation.triage_interaction(interaction)
        self.assertEqual(candidate["status"], "needs_review")
        self.assertIn("no_context", candidate["reasons"])
        self.assertIn("negative_feedback", candidate["reasons"])
        with self.assertRaisesRegex(ValueError, "reviewed"):
            evaluation.validate_reviewed_case(candidate)

    def test_live_capture_omits_credentials(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "usage.jsonl"
            evaluation.record_interaction(
                path,
                question="Apollo?",
                answer="Moon",
                retrieved_ids=["chunk-1"],
                retrieved_contexts=["Evidence"],
                collection="nasa",
                model="gpt-4.1-mini",
                workflow_status="insufficient_evidence",
                retrieval_retries=1,
                generation_retries=0,
            )
            row = json.loads(path.read_text().splitlines()[0])
        self.assertEqual(row["retrieved_ids"], ["chunk-1"])
        self.assertEqual(row["workflow_status"], "insufficient_evidence")
        self.assertEqual(row["retrieval_retries"], 1)
        self.assertNotIn("api_key", row)

    def test_guarded_failure_enters_review_queue(self):
        candidate = evaluation.triage_interaction({
            "question": "Q", "answer": "I couldn't verify it.",
            "retrieved_contexts": ["Related but incomplete"],
            "workflow_status": "unverified_answer",
        })
        self.assertIn("unverified_answer", candidate["reasons"])

    def test_successful_retry_still_enters_review_queue(self):
        candidate = evaluation.triage_interaction({
            "question": "Q", "answer": "A", "retrieved_contexts": ["Evidence"],
            "workflow_status": "answered", "retrieval_retries": 1,
            "generation_retries": 1,
        })
        self.assertIn("retrieval_retry", candidate["reasons"])
        self.assertIn("generation_retry", candidate["reasons"])

    def test_guarded_benchmark_scores_final_retrieval_and_tracks_status(self):
        case = {
            "id": "apollo", "question": "Where did Apollo 11 land?",
            "reference_answer": "The Moon", "reference_ids": ["right"],
            "status": "reviewed",
        }
        guarded = {
            "status": "answered", "answer": "On the Moon.",
            "retrieved_ids": ["right"], "retrieval_retries": 1,
            "generation_retries": 0,
            "retrieval_result": {
                "ids": [["right"]], "documents": [["Moon landing evidence"]],
                "metadatas": [[{}]],
            },
        }
        with (
            patch("flow_atlas.evaluation.evaluation_pipeline.rag_workflow.answer_question", return_value=guarded),
            patch("flow_atlas.evaluation.evaluation_pipeline.score_ragas_retrieval", return_value={}),
            patch("flow_atlas.evaluation.evaluation_pipeline.ragas_evaluator.evaluate_response_quality", return_value={
                "answer_relevancy": 0.9, "faithfulness": 1.0,
            }),
            patch("flow_atlas.evaluation.evaluation_pipeline.llm_client.generate_response") as raw_generate,
        ):
            row = evaluation.evaluate_case(case, Mock(), "key", generate=True, guarded=True)
        self.assertEqual(row["scores"]["recall_at_k"], 1.0)
        self.assertEqual(row["scores"]["answer_guard_pass"], 1.0)
        self.assertEqual(row["workflow_status"], "answered")
        self.assertEqual(row["retrieval_retries"], 1)
        raw_generate.assert_not_called()

    def test_guarded_abstention_is_counted_as_answer_failure(self):
        case = {
            "id": "apollo", "question": "Where?", "reference_answer": "The Moon",
            "reference_ids": ["right"], "status": "reviewed",
        }
        guarded = {
            "status": "unverified_answer", "answer": "I could not verify it.",
            "retrieved_ids": ["right"], "retrieval_retries": 0,
            "generation_retries": 1,
            "retrieval_result": {
                "ids": [["right"]], "documents": [["Relevant text"]],
                "metadatas": [[{}]],
            },
        }
        with (
            patch("flow_atlas.evaluation.evaluation_pipeline.rag_workflow.answer_question", return_value=guarded),
            patch("flow_atlas.evaluation.evaluation_pipeline.score_ragas_retrieval", return_value={}),
            patch("flow_atlas.evaluation.evaluation_pipeline.ragas_evaluator.evaluate_response_quality") as judge,
        ):
            row = evaluation.evaluate_case(case, Mock(), "key", generate=True, guarded=True)
        self.assertEqual(row["scores"]["answer_guard_pass"], 0.0)
        self.assertNotIn("faithfulness", row["scores"])
        judge.assert_not_called()

    def test_case_uses_real_retrieval_ids_and_contexts(self):
        case = {
            "id": "apollo-objective",
            "question": "What was the objective?",
            "reference_answer": "Land astronauts and return safely.",
            "reference_ids": ["right"],
            "status": "reviewed",
        }
        collection = Mock()
        result = {
            "ids": [["wrong", "right"]],
            "documents": [["Unrelated", "Land astronauts and return safely."]],
            "metadatas": [[{}, {}]],
        }
        with patch.object(evaluation.rag_client, "retrieve_documents", return_value=result) as retrieve:
            row = evaluation.evaluate_case(case, collection, "key", top_k=2)
        self.assertEqual(row["retrieved_ids"], ["wrong", "right"])
        self.assertEqual(row["retrieved_contexts"], result["documents"][0])
        self.assertEqual(row["scores"]["mrr"], 0.5)
        retrieve.assert_called_once_with(
            collection, case["question"], n_results=2, api_key="key",
            strategy="semantic", conversation_history=None,
        )

    def test_benchmark_reports_partial_failures_without_hiding_them(self):
        cases = [
            {"id": "one", "question": "Q1", "reference_answer": "A1",
             "reference_ids": ["gold"], "status": "reviewed"},
            {"id": "two", "question": "Q2", "reference_answer": "A2",
             "reference_ids": ["gold"], "status": "reviewed"},
        ]
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            evaluation.write_jsonl(root / "cases.jsonl", cases)
            args = Namespace(
                cases=root / "cases.jsonl", output=root / "report.json",
                chroma_dir="db", collection="nasa", top_k=3, api_key="test-key",
                ragas=False, generate=False, model="gpt-4.1-mini",
            )
            collection = Mock()
            collection.get.return_value = {"ids": ["gold"]}
            with patch.object(evaluation.rag_client, "initialize_rag_system", return_value=collection), patch.object(
                evaluation, "evaluate_case",
                side_effect=[{"id": "one", "scores": {"recall_at_k": 1.0}}, RuntimeError("API failed")],
            ):
                evaluation.run_benchmark(args)
            report = json.loads(args.output.read_text())
        self.assertEqual(report["case_count"], 2)
        self.assertEqual(report["scored_count"], 1)
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(report["averages"]["recall_at_k"], 1.0)
        self.assertEqual(report["metric_counts"]["recall_at_k"], 1)
        self.assertEqual(report["cases"][1]["error"], "API failed")

    def test_triage_judge_flags_low_score_for_review(self):
        interaction = {
            "question": "What was Apollo 11's objective?",
            "answer": "It landed on Mars.",
            "retrieved_contexts": ["Apollo 11 landed astronauts on the Moon."],
            "retrieved_ids": ["chunk-1"],
        }
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            evaluation.write_jsonl(root / "interactions.jsonl", [interaction])
            args = Namespace(
                interactions=root / "interactions.jsonl",
                output=root / "candidates.jsonl",
                judge=True, api_key="test-key", threshold=0.6,
            )
            with patch.object(
                evaluation.ragas_evaluator, "evaluate_response_quality",
                return_value={"context_relevance": 0.9, "answer_relevancy": 0.8,
                              "faithfulness": 0.2},
            ) as judge:
                evaluation.run_triage(args)
            candidates = evaluation.read_jsonl(args.output)
        judge.assert_called_once()
        self.assertEqual(len(candidates), 1)
        self.assertIn("low_faithfulness", candidates[0]["reasons"])
        self.assertEqual(candidates[0]["status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
