"""Public admission limits must be atomic and fail closed."""

from datetime import datetime, timezone
import sqlite3

import pytest

from flow_atlas.operations import observability
from flow_atlas.operations import production_guard as guard
from flow_atlas.retrieval import rag_client


NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc).timestamp()


def _limits(**changes):
    settings = dict(per_minute=2, per_day=3, client_per_minute=2, client_per_day=3,
                    concurrent=2,
                    daily_budget_usd=0.15, request_reservation_usd=0.05)
    settings.update(changes)
    return guard.Limits(**settings)


def test_local_mode_needs_no_public_settings(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    assert guard.load_limits() is None
    monkeypatch.setenv("APP_ENV", "prod")
    with pytest.raises(guard.ProductionConfigError, match="APP_ENV"):
        guard.load_limits()


def test_production_requires_https_and_disables_raw_capture(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("PROD_CLIENT_KEY_SECRET", "x" * 40)
    monkeypatch.setenv("PUBLIC_DOMAIN", "example.com")
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://example.com")
    with pytest.raises(guard.ProductionConfigError, match="HTTPS"):
        guard.load_limits()
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.com")
    monkeypatch.setenv("PUBLIC_DOMAIN", "other.example.com")
    with pytest.raises(guard.ProductionConfigError, match="PUBLIC_DOMAIN"):
        guard.load_limits()
    monkeypatch.setenv("PUBLIC_DOMAIN", "example.com")
    monkeypatch.setenv("RAG_EVAL_CAPTURE", "1")
    with pytest.raises(guard.ProductionConfigError, match="capture"):
        guard.load_limits()


def test_client_fingerprint_requires_proxy_header_and_does_not_store_ip(monkeypatch):
    monkeypatch.setenv("PROD_CLIENT_KEY_SECRET", "x" * 40)
    with pytest.raises(guard.AdmissionDenied):
        guard.client_fingerprint({})
    fingerprint = guard.client_fingerprint({"X-Verified-Client-IP": "192.0.2.10"})
    assert "192.0.2.10" not in fingerprint
    assert fingerprint == guard.client_fingerprint({"X-Verified-Client-IP": "192.0.2.10"})


def test_community_cloud_uses_session_key_without_proxy_header(monkeypatch):
    monkeypatch.setenv("APP_ENV", "community_cloud")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("PROD_CLIENT_KEY_SECRET", "x" * 40)
    monkeypatch.setenv("RAG_EVAL_CAPTURE", "0")
    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    monkeypatch.delenv("PUBLIC_DOMAIN", raising=False)
    assert guard.load_limits() is not None
    fingerprint = guard.session_fingerprint("session-1")
    assert fingerprint == guard.session_fingerprint("session-1")
    assert fingerprint != guard.session_fingerprint("session-2")
    assert "session-1" not in fingerprint


def test_admission_enforces_concurrency_and_releases_slot(tmp_path):
    path = tmp_path / "events.sqlite"
    limits = _limits(concurrent=1)
    guard.admit_request(path, "a", limits, "client-a", NOW)
    with pytest.raises(guard.AdmissionDenied) as exc:
        guard.admit_request(path, "b", limits, "client-b", NOW)
    assert exc.value.status == "capacity_limited"
    guard.release_request(path, "a")
    guard.admit_request(path, "b", limits, "client-b", NOW)


def test_admission_enforces_burst_and_daily_count(tmp_path):
    path = tmp_path / "events.sqlite"
    limits = _limits(per_minute=1, per_day=2)
    guard.admit_request(path, "a", limits, "client-a", NOW)
    guard.release_request(path, "a")
    with pytest.raises(guard.AdmissionDenied) as exc:
        guard.admit_request(path, "b", limits, "client-b", NOW + 1)
    assert exc.value.status == "rate_limited"
    guard.admit_request(path, "b", limits, "client-b", NOW + 61)
    guard.release_request(path, "b")
    with pytest.raises(guard.AdmissionDenied) as exc:
        guard.admit_request(path, "c", limits, "client-c", NOW + 122)
    assert exc.value.status == "rate_limited"


def test_admission_enforces_per_client_limit(tmp_path):
    path = tmp_path / "events.sqlite"
    limits = _limits(per_minute=10, per_day=10, client_per_minute=1)
    guard.admit_request(path, "a", limits, "client-a", NOW)
    guard.release_request(path, "a")
    with pytest.raises(guard.AdmissionDenied) as exc:
        guard.admit_request(path, "b", limits, "client-a", NOW + 1)
    assert exc.value.status == "rate_limited"
    guard.admit_request(path, "b", limits, "client-b", NOW + 1)


def test_budget_counts_reservations_and_completed_unknown_cost(tmp_path):
    path = tmp_path / "events.sqlite"
    limits = _limits(daily_budget_usd=0.09)
    guard.admit_request(path, "a", limits, "client-a", NOW)
    with pytest.raises(guard.AdmissionDenied) as exc:
        guard.admit_request(path, "b", limits, "client-b", NOW)
    assert exc.value.status == "budget_limited"
    with observability.Trace(path=path, request_id="a") as trace:
        trace.finish(status="direct")
    with sqlite3.connect(path) as db:
        db.execute("UPDATE interactions SET started_at=? WHERE request_id='a'",
                   (datetime.fromtimestamp(NOW, timezone.utc).isoformat(),))
    guard.release_request(path, "a")
    guard.admit_request(path, "b", limits, "client-b", NOW + 1)
    guard.release_request(path, "b")
    with sqlite3.connect(path) as db:
        db.execute("UPDATE interactions SET estimated_cost_usd=NULL WHERE request_id='a'")
    with pytest.raises(guard.AdmissionDenied) as exc:
        guard.admit_request(path, "c", limits, "client-c", NOW + 62)
    assert exc.value.status == "budget_limited"


def test_active_index_must_match_collection_and_pinned_revision():
    commit = "a" * 40
    manifest = {"source_repo": "https://github.com/n8n-io/n8n-docs",
                "source_commit": commit, "collection": "active", "chunk_count": 2,
                "embedding_model": "text-embedding-3-small"}
    from unittest.mock import Mock
    collection = Mock(name="collection")
    collection.name = "active"
    collection.metadata = {"source_commit": commit,
                           "embedding_model": "text-embedding-3-small"}
    collection.count.return_value = 2
    rag_client.validate_active_index(manifest, collection)
    collection.count.return_value = 1
    with pytest.raises(ValueError, match="manifest"):
        rag_client.validate_active_index(manifest, collection)
