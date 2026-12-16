import json
import unittest
from unittest.mock import Mock, patch

from flow_atlas.assistant import rag_workflow
from flow_atlas.retrieval import rag_client


def result(identifier="chunk-1", text="Apollo 11 landed on the Moon."):
    return {
        "ids": [[identifier]],
        "documents": [[text]],
        "metadatas": [[{"title": "Webhook", "url": "https://github.com/n8n-io/n8n-docs/blob/sha/docs/webhook.md", "source_path": "docs/webhook.md", "source_commit": "sha"}]],
        "retrieval_info": {"query_used": "Apollo 11 landing"},
    }


class RagWorkflowTest(unittest.TestCase):
    def test_short_overview_expands_into_actionable_sections(self):
        metadata = {
            "title": "Common issues", "heading": "Common issues",
            "source_path": "docs/webhook/common-issues.md", "source_commit": "abc",
            "deployment": "unspecified",
        }
        retrieved = {"ids": [["intro"]], "documents": [["# Common issues\nRead on."]],
                     "metadatas": [[metadata]]}
        collection = Mock()
        collection.get.return_value = {
            "ids": ["intro", "test-url", "wrong-version"],
            "documents": [retrieved["documents"][0][0],
                          "Use the test URL while listening for an event. " * 3,
                          "This applies to another deployment. " * 4],
            "metadatas": [metadata,
                          {**metadata, "heading": "Common issues / Test URL"},
                          {**metadata, "heading": "Common issues / Other version",
                           "deployment": "cloud"}],
        }
        added = rag_client.expand_overview_sections(
            collection, retrieved, deployment="self-hosted"
        )
        self.assertEqual(added, 1)
        self.assertEqual(retrieved["ids"][0], ["intro", "test-url"])

    def test_expanded_sections_answer_before_rewriting_query(self):
        retrieved = result("intro", "# Common issues\nSee the sections below.")
        section = result("section", "Use the test URL and listen for a test event.")
        def expand(_collection, outcome, **_kwargs):
            for key in ("ids", "documents", "metadatas"):
                outcome[key][0].extend(section[key][0])
            return 1
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="single_rag"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents", return_value=retrieved) as retrieve,
            patch("flow_atlas.assistant.rag_workflow.rag_client.expand_overview_sections", side_effect=expand),
            patch("flow_atlas.assistant.rag_workflow.judge_evidence", side_effect=[(False, "Only an overview"),
                                                               (True, "Actionable steps")]),
            patch("flow_atlas.assistant.rag_workflow.rewrite_retry_query") as rewrite,
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_response", return_value="Use the test URL [2]."),
            patch("flow_atlas.assistant.rag_workflow.judge_answer", return_value=(True, "")),
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "How do I troubleshoot a webhook?", "key")
        self.assertEqual(outcome["status"], "answered")
        self.assertEqual(outcome["retrieval_retries"], 1)
        self.assertEqual(retrieve.call_count, 1)
        rewrite.assert_not_called()

    def test_name_question_returns_exact_identity_without_provider_call(self):
        with (patch("flow_atlas.assistant.rag_workflow.OpenAI") as openai,
              patch("flow_atlas.assistant.rag_workflow.route_message") as route):
            outcome = rag_workflow.answer_question(Mock(), "What is your name?", "key")
        self.assertEqual(outcome["answer"], "I'm Flow Atlas, your n8n documentation assistant.")
        route.assert_not_called()
        openai.assert_not_called()

    def test_unrelated_factual_question_stays_out_of_scope_without_generation(self):
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="out_of_scope"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents") as retrieve,
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_conversational_response") as generate,
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "What is HIV?", "key")
        self.assertEqual(outcome["status"], "out_of_scope")
        self.assertNotIn("look up", outcome["answer"].lower())
        retrieve.assert_not_called()
        generate.assert_not_called()

    def test_planned_route_dispatches_without_single_retrieval(self):
        planned = {"status": "planned_answer", "answer": "Plan [1]"}
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="planned_rag"),
            patch("flow_atlas.assistant.rag_workflow.planned_workflow.answer_planned_question", return_value=planned) as plan,
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents") as single_retrieve,
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "Design a sales agent", "key")
        self.assertIs(outcome, planned)
        plan.assert_called_once()
        single_retrieve.assert_not_called()

    def test_router_supports_planned_and_single_paths(self):
        client = Mock()
        client.chat.completions.parse.return_value.choices = [
            Mock(message=Mock(parsed=rag_workflow.QueryRoute(route="planned_rag")))
        ]
        self.assertEqual(rag_workflow.route_message(
            client, "Design a sales agent workflow", []), "planned_rag")
        client.chat.completions.parse.return_value.choices = [
            Mock(message=Mock(parsed=rag_workflow.QueryRoute(route="single_rag")))
        ]
        self.assertEqual(rag_workflow.route_message(
            client, "What does the Code node do?", []), "single_rag")
        self.assertIs(client.chat.completions.parse.call_args.kwargs["response_format"],
                      rag_workflow.QueryRoute)

    def test_greeting_reports_direct_route_without_retrieval(self):
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="direct"),
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_conversational_response", return_value="I'm well!"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents") as retrieve,
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "How are you?", "key")
        self.assertEqual(outcome["status"], "direct")
        retrieve.assert_not_called()

    def test_private_instance_value_abstains_without_retrieval(self):
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="private"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents") as retrieve,
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_response") as generate,
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "What is my private workflow ID?", "key")
        self.assertEqual(outcome["status"], "private_data_unavailable")
        self.assertIn("can't access your n8n instance", outcome["answer"])
        retrieve.assert_not_called()
        generate.assert_not_called()

    def test_adequate_evidence_and_answer_pass_without_retries(self):
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="retrieve"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents", return_value=result()) as retrieve,
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_response", return_value="Apollo 11 landed on the Moon.") as generate,
            patch("flow_atlas.assistant.rag_workflow.judge_evidence", return_value=(True, "")),
            patch("flow_atlas.assistant.rag_workflow.judge_answer", return_value=(True, "")),
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "Where did Apollo 11 land?", "key")

        self.assertEqual(outcome["status"], "answered")
        self.assertEqual(outcome["retrieval_retries"], 0)
        self.assertEqual(outcome["generation_retries"], 0)
        self.assertEqual(retrieve.call_count, 1)
        self.assertEqual(generate.call_count, 1)

    def test_irrelevant_first_result_retries_with_alternate_hybrid_search(self):
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="retrieve"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents", side_effect=[
                result("wrong", "Mars rover"), result("right", "Apollo 11 landed on the Moon."),
            ]) as retrieve,
            patch("flow_atlas.assistant.rag_workflow.rewrite_retry_query", return_value="Apollo 11 lunar landing site"),
            patch("flow_atlas.assistant.rag_workflow.judge_evidence", side_effect=[(False, "Wrong mission"), (True, "")]),
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_response", return_value="The Moon.") as generate,
            patch("flow_atlas.assistant.rag_workflow.judge_answer", return_value=(True, "")),
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "Where did it land?", "key")

        self.assertEqual(outcome["status"], "answered")
        self.assertEqual(outcome["retrieved_ids"], ["right"])
        self.assertEqual(outcome["retrieval_retries"], 1)
        self.assertEqual(retrieve.call_args_list[1].kwargs["strategy"], "hybrid")
        self.assertEqual(retrieve.call_args_list[1].kwargs["query_override"], "Apollo 11 lunar landing site")
        self.assertEqual(generate.call_count, 1)

    def test_empty_or_still_irrelevant_results_never_generate(self):
        empty = {"ids": [[]], "documents": [[]], "metadatas": [[]]}
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="retrieve"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents", side_effect=[empty, result("wrong", "Mars rover")]) as retrieve,
            patch("flow_atlas.assistant.rag_workflow.rewrite_retry_query", return_value="Apollo 11 landing"),
            patch("flow_atlas.assistant.rag_workflow.judge_evidence", return_value=(False, "Unrelated")) as judge,
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_response") as generate,
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "Where did Apollo 11 land?", "key")

        self.assertEqual(outcome["status"], "insufficient_evidence")
        self.assertEqual(outcome["retrieval_retries"], 1)
        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(judge.call_count, 1)
        generate.assert_not_called()

    def test_failed_answer_is_revised_once_then_accepted(self):
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="retrieve"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents", return_value=result()),
            patch("flow_atlas.assistant.rag_workflow.judge_evidence", return_value=(True, "")),
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_response", side_effect=[
                "It landed on Mars.", "It landed on the Moon.",
            ]) as generate,
            patch("flow_atlas.assistant.rag_workflow.judge_answer", side_effect=[
                (False, "Mars is unsupported"), (True, ""),
            ]),
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "Where did Apollo 11 land?", "key")

        self.assertEqual(outcome["answer"], "It landed on the Moon.")
        self.assertEqual(outcome["generation_retries"], 1)
        self.assertIn("Mars is unsupported", generate.call_args_list[1].kwargs["revision_feedback"])

    def test_second_bad_answer_is_not_shown(self):
        with (
            patch("flow_atlas.assistant.rag_workflow.route_message", return_value="retrieve"),
            patch("flow_atlas.assistant.rag_workflow.rag_client.retrieve_documents", return_value=result()),
            patch("flow_atlas.assistant.rag_workflow.judge_evidence", return_value=(True, "")),
            patch("flow_atlas.assistant.rag_workflow.llm_client.generate_response", side_effect=["Mars", "Venus"]) as generate,
            patch("flow_atlas.assistant.rag_workflow.judge_answer", return_value=(False, "Unsupported")),
            patch("flow_atlas.assistant.rag_workflow.OpenAI"),
        ):
            outcome = rag_workflow.answer_question(Mock(), "Where did Apollo 11 land?", "key")

        self.assertEqual(outcome["status"], "unverified_answer")
        self.assertNotIn("Mars", outcome["answer"])
        self.assertNotIn("Venus", outcome["answer"])
        self.assertEqual(generate.call_count, 2)

    def test_judge_uses_typed_parsed_api_response(self):
        client = Mock()
        verdict = rag_workflow.JudgeVerdict(passed=True, reason="The passage answers it")
        client.chat.completions.parse.return_value.choices = [Mock(message=Mock(parsed=verdict))]
        self.assertEqual(
            rag_workflow.judge_evidence(client, "Where?", ["Apollo 11 landed on the Moon."]),
            (True, "The passage answers it"),
        )
        self.assertIs(client.chat.completions.parse.call_args.kwargs["response_format"], rag_workflow.JudgeVerdict)
        client.chat.completions.create.assert_not_called()

    def test_missing_parsed_verdict_stops_instead_of_approving(self):
        client = Mock()
        client.chat.completions.parse.return_value.choices = [Mock(message=Mock(parsed=None, refusal="Cannot judge"))]
        with self.assertRaisesRegex(ValueError, "parsed verdict"):
            rag_workflow.judge_evidence(client, "Question", ["evidence"])

    def test_answer_judge_reads_typed_verdict(self):
        client = Mock()
        client.chat.completions.parse.return_value.choices = [
            Mock(message=Mock(parsed=rag_workflow.JudgeVerdict(passed=False, reason="Unsupported claim")))
        ]
        self.assertEqual(
            rag_workflow.judge_answer(client, "Where?", "Mars [1]", ["Moon"]),
            (False, "Unsupported claim"),
        )
        payload = json.loads(client.chat.completions.parse.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["passages"][0]["source_label"], "[1]")

    def test_answer_without_valid_source_citation_is_rejected_before_model_judge(self):
        client = Mock()
        passed, _ = rag_workflow.judge_answer(client, "Where?", "The Moon.", ["Moon"])
        self.assertFalse(passed)
        passed, _ = rag_workflow.judge_answer(client, "Where?", "The Moon [2].", ["Moon"])
        self.assertFalse(passed)
        client.chat.completions.parse.assert_not_called()


if __name__ == "__main__":
    unittest.main()
