"""Durable telemetry behavior, including failures and incomplete cost data."""

import sqlite3
import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

from flow_atlas.operations import observability
from flow_atlas.evaluation import evaluation_pipeline


def test_success_records_stages_calls_hits_and_private_metadata(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    path = tmp_path / "events.sqlite"
    with observability.Trace(path=path, question_chars=21, model="gpt-4.1-mini") as trace:
        with observability.stage("route"):
            response = observability.model_call(
                "route", "chat", "gpt-4.1-mini",
                lambda: SimpleNamespace(id="provider-1", usage=SimpleNamespace(
                    prompt_tokens=1000, completion_tokens=100,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=200))),
            )
        assert response.id == "provider-1"
        observability.retrieval_hits({
            "ids": [["chunk-1"]], "metadatas": [[{"source_path": "docs/a.md", "source_commit": "abc"}]],
            "distances": [[0.2]],
        }, 1)
        trace.finish(status="answered", answer_chars=45, retrieved_count=1, citation_count=1)
    with sqlite3.connect(path) as db:
        interaction = db.execute("SELECT status,estimated_cost_usd,cost_complete FROM interactions").fetchone()
        assert interaction == ("answered", observability.estimate_cost("gpt-4.1-mini", 1000, 100, 200), 1)
        assert db.execute("SELECT name,status FROM stages").fetchone() == ("route", "ok")
        assert db.execute("SELECT chunk_id,source_path FROM retrieval_hits").fetchone() == ("chunk-1", "docs/a.md")
        schema = " ".join(row[1] for row in db.execute("PRAGMA table_info(interactions)"))
        assert "question" not in schema.replace("question_chars", "")
        assert "answer" not in schema.replace("answer_chars", "")


def test_planned_route_and_component_coverage_are_metadata_only(tmp_path):
    path = tmp_path / "events.sqlite"
    with observability.Trace(path=path) as trace:
        observability.record_route("planned_rag")
        observability.plan_components("v1", [
            {"id": "c1", "status": "supported", "essential": True,
             "source_ids": ["public-chunk-id"]},
            {"id": "c2", "status": "missing", "essential": False,
             "source_ids": []},
        ])
        trace.finish(status="partial_plan")
    summary = observability.report(path)
    assert summary["routes"] == {"planned_rag": 1}
    assert summary["plan_component_coverage"] == {"supported": 1, "missing": 1}
    assert observability.evaluation_interactions(path)[0]["route"] == "planned_rag"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM plan_components").fetchone()[0] == 2
        assert db.execute("SELECT strategy FROM interactions").fetchone() == ("planned_hybrid",)
        assert "Qualify leads" not in str(db.execute("SELECT * FROM plan_components").fetchall())


def test_existing_interactions_table_gets_route_column_without_losing_rows(tmp_path):
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE interactions (request_id TEXT PRIMARY KEY, started_at TEXT, status TEXT)")
        db.execute("INSERT INTO interactions VALUES ('old', '2026-01-01', 'answered')")
    with observability.connection(path) as db:
        assert db.execute("SELECT route FROM interactions WHERE request_id='old'").fetchone() == (None,)


def test_exception_is_captured_with_stage_and_unknown_cost(tmp_path):
    path = tmp_path / "events.sqlite"
    with pytest.raises(RuntimeError):
        with observability.Trace(path=path):
            with observability.stage("embed_query"):
                observability.model_call("query_embedding", "embedding", "text-embedding-3-small",
                                         lambda: (_ for _ in ()).throw(RuntimeError("secret query")))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT status,error_type,error_stage,cost_complete,estimated_cost_usd FROM interactions").fetchone() == (
            "error", "RuntimeError", "embed_query", 0, None)
        assert db.execute("SELECT status,error_type FROM model_calls").fetchone() == ("error", "RuntimeError")
        assert "secret query" not in str(db.execute("SELECT * FROM model_calls").fetchone())


def test_missing_usage_or_unknown_price_is_not_zero(tmp_path):
    path = tmp_path / "events.sqlite"
    with observability.Trace(path=path) as trace:
        observability.model_call("generation", "chat", "unknown-model",
                                 lambda: SimpleNamespace(id="x", usage=None))
        trace.finish(status="direct")
    assert observability.report(path)["incomplete_cost_interactions"] == 1
    request_id = observability.evaluation_interactions(path)[0]["request_id"]
    observability.record_feedback(request_id, "negative", path)
    assert observability.report(path)["feedback"] == {"negative": 1}
    assert observability.evaluation_interactions(path)[0]["feedback"] == "negative"
    assert observability.evaluation_interactions(path)[0]["workflow_status"] == "direct"


def test_validation_rejection_is_logged_without_model_calls(tmp_path):
    path = tmp_path / "events.sqlite"
    with observability.Trace(path=path, question_chars=2001) as trace:
        trace.finish(status="validation_rejected")
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT status,cost_complete FROM interactions").fetchone() == ("validation_rejected", 1)
        assert db.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0] == 0


def test_live_failure_enters_evaluation_triage(tmp_path):
    path = tmp_path / "events.sqlite"
    with pytest.raises(ValueError):
        with observability.Trace(path=path):
            with observability.stage("vector_search"):
                raise ValueError("private text")
    output = tmp_path / "candidates.jsonl"
    evaluation_pipeline.run_triage(Namespace(
        interactions=path, reviews=tmp_path / "reviews.jsonl", output=output,
        judge=False, threshold=0.6,
    ))
    candidate = json.loads(output.read_text())
    assert "error" in candidate["reasons"]
    assert candidate["error_stage"] == "vector_search"
    assert "private text" not in output.read_text()


def test_purge_removes_request_and_child_events(tmp_path):
    path = tmp_path / "events.sqlite"
    with observability.Trace(path=path) as trace:
        with observability.stage("route"):
            pass
        trace.finish(status="direct")
    observability.record_feedback(trace.request_id, "positive", path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE interactions SET started_at='2000-01-01T00:00:00+00:00'")
    assert observability.purge_older_than(path, 30) == 1
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM stages").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0


def test_index_build_cost_and_failure_are_separate_from_chat(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    path = tmp_path / "events.sqlite"
    build = observability.IndexBuild("commit", "collection", "text-embedding-3-small", path).start()
    build.embedding_batch(2, lambda: SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000)))
    build.finish("success", scanned_files=2, indexed_files=2, chunks=2)
    summary = observability.report(path)
    assert summary["interactions"] == 0
    assert summary["index_builds"] == 1
    assert summary["index_estimated_cost_usd"] == 0.00002


def test_expected_direct_turn_does_not_flood_review_queue():
    candidate = evaluation_pipeline.triage_interaction({
        "workflow_status": "direct", "retrieved_count": 0,
    })
    assert candidate["reasons"] == []
