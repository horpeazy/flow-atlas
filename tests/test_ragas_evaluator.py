import unittest
from unittest.mock import AsyncMock, Mock, patch

from flow_atlas.evaluation import ragas_evaluator


class RagasEvaluatorTest(unittest.TestCase):
    def test_scores_the_available_question_answer_and_contexts(self):
        client = Mock()
        client.close = AsyncMock()
        llm = Mock()
        embeddings = Mock()
        context_metric = Mock()
        answer_metric = Mock()
        faithfulness_metric = Mock()
        context_metric.ascore = AsyncMock(return_value=Mock(value=0.8))
        answer_metric.ascore = AsyncMock(return_value=Mock(value=0.7))
        faithfulness_metric.ascore = AsyncMock(return_value=Mock(value=0.9))

        with (
            patch.object(ragas_evaluator, "AsyncOpenAI", return_value=client) as client_factory,
            patch.object(ragas_evaluator, "llm_factory", return_value=llm),
            patch.object(ragas_evaluator, "embedding_factory", return_value=embeddings),
            patch.object(ragas_evaluator, "ContextRelevance", return_value=context_metric),
            patch.object(ragas_evaluator, "AnswerRelevancy", return_value=answer_metric),
            patch.object(ragas_evaluator, "Faithfulness", return_value=faithfulness_metric),
        ):
            scores = ragas_evaluator.evaluate_response_quality(
                "When did Apollo 11 land?",
                "Apollo 11 landed in 1969.",
                ["Apollo 11 landed on the Moon in July 1969."],
                api_key="test-key",
                base_url="https://example.test/v1",
            )

        self.assertEqual(scores, {
            "context_relevance": 0.8,
            "answer_relevancy": 0.7,
            "faithfulness": 0.9,
        })
        client_factory.assert_called_once_with(
            api_key="test-key", base_url="https://example.test/v1"
        )
        context_metric.ascore.assert_awaited_once_with(
            user_input="When did Apollo 11 land?",
            retrieved_contexts=["Apollo 11 landed on the Moon in July 1969."],
        )
        answer_metric.ascore.assert_awaited_once_with(
            user_input="When did Apollo 11 land?",
            response="Apollo 11 landed in 1969.",
        )
        faithfulness_metric.ascore.assert_awaited_once_with(
            user_input="When did Apollo 11 land?",
            response="Apollo 11 landed in 1969.",
            retrieved_contexts=["Apollo 11 landed on the Moon in July 1969."],
        )
        client.close.assert_awaited_once()

    def test_empty_contexts_report_an_error(self):
        result = ragas_evaluator.evaluate_response_quality(
            "When did Apollo 11 land?", "In 1969.", [], api_key="test-key"
        )
        self.assertIn("error", result)
        self.assertIn("context", result["error"].lower())

    def test_empty_question_answer_and_malformed_contexts_return_errors(self):
        cases = [
            ("", "Answer", ["Evidence"], "question"),
            ("Question", "", ["Evidence"], "answer"),
            ("Question", "Answer", "Evidence", "contexts"),
            ("Question", "Answer", ["Evidence", 3], "contexts"),
            ("Question", "Answer", ["  "], "contexts"),
        ]
        with patch.object(ragas_evaluator, "AsyncOpenAI") as client:
            for question, answer, contexts, expected in cases:
                result = ragas_evaluator.evaluate_response_quality(
                    question, answer, contexts, api_key="test-key"
                )
                self.assertIn("error", result)
                self.assertIn(expected, result["error"].lower())
        client.assert_not_called()

    def test_metric_failure_returns_clear_error_instead_of_crashing(self):
        with patch.object(ragas_evaluator, "_score_response_quality", side_effect=RuntimeError("judge failed")):
            result = ragas_evaluator.evaluate_response_quality(
                "Question", "Answer", ["Evidence"], api_key="test-key"
            )
        self.assertIn("error", result)
        self.assertIn("judge failed", result["error"])


if __name__ == "__main__":
    unittest.main()
