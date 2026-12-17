"""Request orchestration is testable without rendering Streamlit."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from flow_atlas.application import answer_service
from flow_atlas.operations import observability


class AnswerServiceTest(unittest.TestCase):
    def test_success_returns_sources_and_records_outcome(self):
        outcome = {
            "status": "direct", "answer": "Hello.", "retrieved_ids": [],
            "retrieval_retries": 0, "generation_retries": 0,
            "retrieval_result": {"ids": [[]], "documents": [[]], "metadatas": [[]]},
        }
        with (tempfile.TemporaryDirectory() as root,
              patch.object(observability, "DB_PATH", Path(root) / "events.sqlite"),
              patch("flow_atlas.assistant.rag_workflow.answer_question", return_value=outcome) as workflow):
            result = answer_service.answer(
                Mock(), "Hello", "key", history=[], request_id="request-1",
                session_id="session-1", manifest={"collection": "docs", "source_commit": "abc"},
                model="gpt-4.1-mini", limits=None, app_env="development",
            )
        self.assertEqual(result.outcome["answer"], "Hello.")
        self.assertEqual(result.sources, [])
        self.assertEqual(workflow.call_args.kwargs["conversation_history"], [])

    def test_too_long_rejected_before_workflow(self):
        with (tempfile.TemporaryDirectory() as root,
              patch.object(observability, "DB_PATH", Path(root) / "events.sqlite"),
              patch("flow_atlas.assistant.rag_workflow.answer_question") as workflow):
            with self.assertRaises(answer_service.QuestionTooLong):
                answer_service.answer(
                    Mock(), "x" * 2001, "key", history=[], request_id="request-2",
                    session_id="session-1", manifest={"collection": "docs", "source_commit": "abc"},
                    model="gpt-4.1-mini", limits=None, app_env="development",
                )
        workflow.assert_not_called()

    def test_admission_reservation_is_released_when_workflow_fails(self):
        with (tempfile.TemporaryDirectory() as root,
              patch.object(observability, "DB_PATH", Path(root) / "events.sqlite"),
              patch("flow_atlas.operations.production_guard.session_fingerprint", return_value="client"),
              patch("flow_atlas.operations.production_guard.admit_request") as admit,
              patch("flow_atlas.operations.production_guard.release_request") as release,
              patch("flow_atlas.assistant.rag_workflow.answer_question", side_effect=RuntimeError("provider failed"))):
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                answer_service.answer(
                    Mock(), "Question", "key", history=[], request_id="request-3",
                    session_id="session-1", manifest={"collection": "docs", "source_commit": "abc"},
                    model="gpt-4.1-mini", limits=Mock(), app_env="community_cloud",
                )
        admit.assert_called_once()
        self.assertEqual(release.call_args.args[1], "request-3")


if __name__ == "__main__":
    unittest.main()
