"""Planned answers must preserve evidence boundaries and useful partial results."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from flow_atlas.assistant import planned_workflow as workflow


COMMIT = "abc123"


def _result(identifier, path):
    return {
        "ids": [[identifier]],
        "documents": [["This documented n8n capability has setup steps and configuration details. " * 3]],
        "metadatas": [[{
            "title": path, "source_path": path, "source_commit": COMMIT,
            "url": f"https://github.com/n8n-io/n8n-docs/blob/{COMMIT}/{path}",
        }]],
        "distances": [[0.2]],
    }


def _plan():
    return workflow.WorkPlan(
        goal="Qualify leads and write to a CRM", assumptions=["CRM is unspecified"],
        components=[
            workflow.PlanComponent(id="c1", question="How to trigger a workflow?", essential=True),
            workflow.PlanComponent(id="c2", question="How to update a CRM?", essential=False),
        ],
    )


def _assessment(second="supported"):
    return workflow.EvidenceAssessment(items=[
        workflow.EvidenceItem(component_id="c1", status="supported", source_ids=["trigger"]),
        workflow.EvidenceItem(component_id="c2", status=second,
                              source_ids=["crm"] if second in {"supported", "partial"} else []),
    ])


def _run(assessment, verdict=True, results=None):
    client = Mock()
    client.chat.completions.create.return_value.choices = [SimpleNamespace(
        message=SimpleNamespace(content="Use a trigger [1], then a CRM node [2]."))]
    parsed = [_plan(), assessment, workflow.PlanVerdict(passed=verdict, reason="checked")]
    with (patch.object(workflow, "_parsed_call", side_effect=parsed) as calls,
          patch.object(workflow.rag_client, "retrieve_plan_candidates",
                       return_value=results or [_result("trigger", "docs/trigger.md"),
                                                _result("crm", "docs/crm.md")]) as retrieve):
        outcome = workflow.answer_planned_question(
            Mock(metadata={"source_commit": COMMIT}), "Design a sales agent", client, "key",
            model="gpt-4.1-mini")
    return outcome, client, calls, retrieve


def test_supported_plan_uses_one_batched_retrieval_and_verification():
    outcome, client, calls, retrieve = _run(_assessment())
    assert outcome["status"] == "planned_answer"
    assert outcome["retrieved_ids"] == ["trigger", "crm"]
    assert outcome["component_count"] == 2
    assert calls.call_count == 3
    assert retrieve.call_count == 1
    assert client.chat.completions.create.call_count == 1


def test_missing_optional_component_returns_partial_plan():
    outcome, _, _, _ = _run(_assessment("missing"))
    assert outcome["status"] == "partial_plan"
    assert outcome["components"][1]["status"] == "missing"


def test_partial_required_component_returns_qualified_partial_plan():
    assessment = workflow.EvidenceAssessment(items=[
        workflow.EvidenceItem(component_id="c1", status="partial", source_ids=["trigger"]),
        workflow.EvidenceItem(component_id="c2", status="supported", source_ids=["crm"]),
    ])
    outcome, _, _, _ = _run(assessment)
    assert outcome["status"] == "partial_plan"


def test_missing_required_component_returns_incomplete_partial_plan():
    assessment = workflow.EvidenceAssessment(items=[
        workflow.EvidenceItem(component_id="c1", status="missing", source_ids=[]),
        workflow.EvidenceItem(component_id="c2", status="supported", source_ids=["crm"]),
    ])
    outcome, client, calls, _ = _run(assessment)
    assert outcome["status"] == "partial_plan"
    assert calls.call_count == 3
    client.chat.completions.create.assert_called_once()


def test_no_supported_component_abstains_before_generation():
    assessment = workflow.EvidenceAssessment(items=[
        workflow.EvidenceItem(component_id="c1", status="missing", source_ids=[]),
        workflow.EvidenceItem(component_id="c2", status="missing", source_ids=[]),
    ])
    outcome, client, calls, _ = _run(assessment)
    assert outcome["status"] == "insufficient_core_evidence"
    assert calls.call_count == 2
    client.chat.completions.create.assert_not_called()


def test_rejected_verification_does_not_show_generated_plan():
    outcome, _, _, _ = _run(_assessment(), verdict=False)
    assert outcome["status"] == "unverified_plan"
    assert "Use a trigger" not in outcome["answer"]
    assert "How to trigger a workflow?" in outcome["answer"]
    assert "[1]" in outcome["answer"]
    assert len(outcome["source_attributions"]) == 2


def test_invalid_source_revision_stops_before_assessment():
    wrong = _result("trigger", "docs/trigger.md")
    wrong["metadatas"][0][0]["source_commit"] = "wrong"
    with pytest.raises(ValueError, match="invalid source"):
        _run(_assessment(), results=[wrong, _result("crm", "docs/crm.md")])


def test_unknown_assessment_source_id_is_rejected():
    assessment = workflow.EvidenceAssessment(items=[
        workflow.EvidenceItem(component_id="c1", status="supported", source_ids=["invented"]),
        workflow.EvidenceItem(component_id="c2", status="supported", source_ids=["crm"]),
    ])
    with pytest.raises(ValueError, match="unknown"):
        _run(assessment)
