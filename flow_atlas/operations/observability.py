"""Local, metadata-only request telemetry for the documentation assistant."""

import argparse
import contextlib
import contextvars
import json
import os
import sqlite3
import stat
import time
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Callable


DB_PATH = Path(os.getenv("RAG_OBSERVABILITY_DB", "runtime/observability.sqlite"))
PRICING_VERSION = "openai-standard-2026-12-16"
# USD per million tokens. Keep this snapshot with each call for reproducible estimates.
PRICES = {
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1-mini-2025-04-14": (0.40, 0.10, 1.60),
    "text-embedding-3-small": (0.02, 0.02, 0.0),
}
_current: contextvars.ContextVar["Trace | None"] = contextvars.ContextVar("request_trace", default=None)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        path.chmod(0o600)
    db.execute("PRAGMA busy_timeout=10000")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS interactions (
            request_id TEXT PRIMARY KEY, session_id TEXT, started_at TEXT NOT NULL,
            completed_at TEXT, status TEXT NOT NULL, error_type TEXT, error_stage TEXT,
            duration_ms REAL, strategy TEXT, deployment TEXT, collection TEXT,
            source_commit TEXT, model TEXT, question_chars INTEGER, answer_chars INTEGER,
            retrieval_retries INTEGER DEFAULT 0, generation_retries INTEGER DEFAULT 0,
            retrieved_count INTEGER DEFAULT 0, citation_count INTEGER DEFAULT 0,
            fallbacks_json TEXT DEFAULT '[]', estimated_cost_usd REAL,
            cost_complete INTEGER DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS stages (
            id INTEGER PRIMARY KEY, request_id TEXT NOT NULL REFERENCES interactions(request_id),
            name TEXT NOT NULL, attempt INTEGER NOT NULL, started_at TEXT NOT NULL,
            duration_ms REAL NOT NULL, status TEXT NOT NULL, error_type TEXT
        );
        CREATE TABLE IF NOT EXISTS model_calls (
            id INTEGER PRIMARY KEY, request_id TEXT NOT NULL REFERENCES interactions(request_id),
            purpose TEXT NOT NULL, kind TEXT NOT NULL, provider TEXT NOT NULL,
            model TEXT NOT NULL, provider_request_id TEXT, started_at TEXT NOT NULL,
            duration_ms REAL NOT NULL, status TEXT NOT NULL, error_type TEXT,
            input_tokens INTEGER, output_tokens INTEGER, cached_input_tokens INTEGER,
            estimated_cost_usd REAL, pricing_version TEXT, cost_complete INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS retrieval_hits (
            request_id TEXT NOT NULL REFERENCES interactions(request_id), attempt INTEGER NOT NULL,
            rank INTEGER NOT NULL, chunk_id TEXT NOT NULL, source_path TEXT,
            source_commit TEXT, distance REAL,
            PRIMARY KEY (request_id, attempt, rank)
        );
        CREATE TABLE IF NOT EXISTS feedback (
            request_id TEXT PRIMARY KEY REFERENCES interactions(request_id),
            rating TEXT NOT NULL CHECK(rating IN ('positive','negative')),
            recorded_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS plan_components (
            request_id TEXT NOT NULL REFERENCES interactions(request_id),
            component_id TEXT NOT NULL, plan_version TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('supported','partial','missing','conflicting')),
            essential INTEGER NOT NULL, source_ids_json TEXT NOT NULL,
            PRIMARY KEY (request_id, component_id)
        );
        CREATE TABLE IF NOT EXISTS index_builds (
            build_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, completed_at TEXT,
            status TEXT NOT NULL, error_type TEXT, duration_ms REAL,
            source_commit TEXT, collection TEXT, embedding_model TEXT,
            scanned_files INTEGER, indexed_files INTEGER, chunks INTEGER,
            estimated_cost_usd REAL, cost_complete INTEGER DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS index_batches (
            id INTEGER PRIMARY KEY, build_id TEXT NOT NULL REFERENCES index_builds(build_id),
            started_at TEXT NOT NULL, duration_ms REAL NOT NULL, status TEXT NOT NULL,
            error_type TEXT, document_count INTEGER NOT NULL, input_tokens INTEGER,
            estimated_cost_usd REAL, cost_complete INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_interactions_started ON interactions(started_at);
        CREATE INDEX IF NOT EXISTS idx_stages_request ON stages(request_id);
        CREATE INDEX IF NOT EXISTS idx_calls_request ON model_calls(request_id);
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(interactions)")}
    if "route" not in columns:
        db.execute("ALTER TABLE interactions ADD COLUMN route TEXT")
    return db


@contextlib.contextmanager
def connection(path: Path):
    with contextlib.closing(_connect(path)) as db:
        with db:
            yield db


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def estimate_cost(model: str, input_tokens: int | None, output_tokens: int | None,
                  cached_tokens: int | None = 0, provider: str = "openai") -> float | None:
    rates = PRICES.get(model) if provider == "openai" else None
    if rates is None or input_tokens is None or output_tokens is None:
        return None
    cached = cached_tokens or 0
    if min(input_tokens, output_tokens, cached) < 0 or cached > input_tokens:
        return None
    return round(((input_tokens - cached) * rates[0] + cached * rates[1] + output_tokens * rates[2]) / 1_000_000, 10)


class Trace:
    def __init__(self, *, path: Path | None = None, request_id: str | None = None, **metadata: Any):
        self.path = path or DB_PATH
        self.request_id = request_id or uuid.uuid4().hex
        self.metadata = metadata
        self.started = 0.0
        self.last_stage: str | None = None
        self._token = None
        self.outcome: dict[str, Any] = {}
        self.events: list[dict] = []

    def __enter__(self) -> "Trace":
        self.started = time.monotonic()
        with connection(self.path) as db:
            db.execute("""INSERT INTO interactions
                (request_id,session_id,started_at,status,strategy,deployment,collection,
                 source_commit,model,question_chars)
                 VALUES (?,?,?,?,?,?,?,?,?,?)""", (
                self.request_id, self.metadata.get("session_id"), _utc(), "started",
                self.metadata.get("strategy"), self.metadata.get("deployment"),
                self.metadata.get("collection"), self.metadata.get("source_commit"),
                self.metadata.get("model"), self.metadata.get("question_chars"),
            ))
        self._token = _current.set(self)
        return self

    def finish(self, **outcome: Any) -> None:
        self.outcome.update(outcome)

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            outcome = self.outcome
            status = "error" if exc_type else outcome.get("status", "error")
            with connection(self.path) as db:
                aggregate = db.execute("""SELECT COALESCE(SUM(estimated_cost_usd),0),
                    MIN(cost_complete), COUNT(*) FROM model_calls WHERE request_id=?""",
                    (self.request_id,)).fetchone()
                complete = bool(aggregate[1]) if aggregate[2] else True
                db.execute("""UPDATE interactions SET completed_at=?, status=?, error_type=?,
                    error_stage=?, duration_ms=?, answer_chars=?, retrieval_retries=?,
                    generation_retries=?, retrieved_count=?, citation_count=?, fallbacks_json=?,
                    estimated_cost_usd=?, cost_complete=? WHERE request_id=?""", (
                    _utc(), status, exc_type.__name__ if exc_type else None,
                    self.last_stage if exc_type else None,
                    round((time.monotonic() - self.started) * 1000, 3),
                    outcome.get("answer_chars"), outcome.get("retrieval_retries", 0),
                    outcome.get("generation_retries", 0), outcome.get("retrieved_count", 0),
                    outcome.get("citation_count", 0), json.dumps(outcome.get("fallbacks", [])),
                    aggregate[0] if complete else None, int(complete), self.request_id,
                ))
        finally:
            if self._token is not None:
                _current.reset(self._token)


@contextlib.contextmanager
def stage(name: str, attempt: int = 1):
    trace = _current.get()
    if trace is None:
        yield
        return
    trace.last_stage = name
    started_at, started = _utc(), time.monotonic()
    error = None
    try:
        yield
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        trace.events.append({"step": name, "attempt": attempt, "status": "error" if error else "ok",
                             "duration_ms": round((time.monotonic() - started) * 1000, 3)})
        with connection(trace.path) as db:
            db.execute("""INSERT INTO stages
                (request_id,name,attempt,started_at,duration_ms,status,error_type)
                VALUES (?,?,?,?,?,?,?)""", (trace.request_id, name, attempt, started_at,
                round((time.monotonic() - started) * 1000, 3),
                "error" if error else "ok", error))


def model_call(purpose: str, kind: str, model: str, invoke: Callable[[], Any], *, provider: str | None = None) -> Any:
    trace = _current.get()
    if trace is None:
        return invoke()
    provider = provider or ("custom" if os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") != "https://api.openai.com/v1" else "openai")
    started_at, started = _utc(), time.monotonic()
    response, error = None, None
    try:
        response = invoke()
        return response
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        trace.events.append({"step": purpose, "status": "error" if error else "ok",
                             "provider": provider, "model": model,
                             "duration_ms": round((time.monotonic() - started) * 1000, 3)})
        usage = _field(response, "usage")
        input_tokens = _field(usage, "prompt_tokens", _field(usage, "input_tokens"))
        output_tokens = _field(usage, "completion_tokens", _field(usage, "output_tokens"))
        if kind == "embedding" and usage is not None:
            output_tokens = 0
        details = _field(usage, "prompt_tokens_details", _field(usage, "input_tokens_details"))
        cached = _field(details, "cached_tokens", 0)
        actual_model = _field(response, "model", model) or model
        cost = estimate_cost(actual_model, input_tokens, output_tokens, cached, provider)
        with connection(trace.path) as db:
            db.execute("""INSERT INTO model_calls
                (request_id,purpose,kind,provider,model,provider_request_id,started_at,
                 duration_ms,status,error_type,input_tokens,output_tokens,cached_input_tokens,
                 estimated_cost_usd,pricing_version,cost_complete)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                trace.request_id, purpose, kind, provider, actual_model, _field(response, "id"),
                started_at, round((time.monotonic() - started) * 1000, 3),
                "error" if error else "ok", error, input_tokens, output_tokens, cached,
                cost, PRICING_VERSION if cost is not None else None, int(cost is not None),
            ))


class IndexBuild:
    """Track indexing spend separately from interactive request metrics."""

    def __init__(self, source_commit: str, collection: str, model: str,
                 path: Path | None = None):
        self.path, self.source_commit, self.collection, self.model = path or DB_PATH, source_commit, collection, model
        self.build_id = uuid.uuid4().hex
        self.started = 0.0

    def start(self) -> "IndexBuild":
        self.started = time.monotonic()
        with connection(self.path) as db:
            db.execute("""INSERT INTO index_builds
                (build_id,started_at,status,source_commit,collection,embedding_model)
                VALUES (?,?,?,?,?,?)""", (self.build_id, _utc(), "started", self.source_commit,
                self.collection, self.model))
        return self

    def embedding_batch(self, document_count: int, invoke: Callable[[], Any]) -> Any:
        started_at, started = _utc(), time.monotonic()
        response, error = None, None
        try:
            response = invoke()
            return response
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            usage = _field(response, "usage")
            tokens = _field(usage, "prompt_tokens", _field(usage, "input_tokens"))
            provider = "custom" if os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") != "https://api.openai.com/v1" else "openai"
            cost = estimate_cost(self.model, tokens, 0, provider=provider)
            with connection(self.path) as db:
                db.execute("""INSERT INTO index_batches
                    (build_id,started_at,duration_ms,status,error_type,document_count,
                     input_tokens,estimated_cost_usd,cost_complete)
                    VALUES (?,?,?,?,?,?,?,?,?)""", (self.build_id, started_at,
                    round((time.monotonic() - started) * 1000, 3),
                    "error" if error else "ok", error, document_count, tokens, cost,
                    int(cost is not None)))

    def finish(self, status: str, *, error_type: str | None = None,
               scanned_files: int | None = None, indexed_files: int | None = None,
               chunks: int | None = None) -> None:
        with connection(self.path) as db:
            total, minimum, count = db.execute("""SELECT COALESCE(SUM(estimated_cost_usd),0),
                MIN(cost_complete),COUNT(*) FROM index_batches WHERE build_id=?""",
                (self.build_id,)).fetchone()
            complete = bool(minimum) if count else True
            db.execute("""UPDATE index_builds SET completed_at=?,status=?,error_type=?,
                duration_ms=?,scanned_files=?,indexed_files=?,chunks=?,estimated_cost_usd=?,
                cost_complete=? WHERE build_id=?""", (_utc(), status, error_type,
                round((time.monotonic() - self.started) * 1000, 3), scanned_files,
                indexed_files, chunks, total if complete else None, int(complete),
                self.build_id))


def retrieval_hits(result: dict, attempt: int) -> None:
    trace = _current.get()
    if trace is None:
        return
    ids = result.get("ids", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    with connection(trace.path) as db:
        db.executemany("""INSERT INTO retrieval_hits
            (request_id,attempt,rank,chunk_id,source_path,source_commit,distance)
            VALUES (?,?,?,?,?,?,?)""", [(
            trace.request_id, attempt, rank, identifier,
            (metas[rank - 1] or {}).get("source_path") if rank <= len(metas) else None,
            (metas[rank - 1] or {}).get("source_commit") if rank <= len(metas) else None,
            distances[rank - 1] if rank <= len(distances) else None,
        ) for rank, identifier in enumerate(ids, 1)])


def record_route(route: str) -> None:
    trace = _current.get()
    if trace is None:
        return
    trace.events.append({"step": "routing_decision", "status": "ok", "route": route})
    with connection(trace.path) as db:
        db.execute("UPDATE interactions SET route=?, strategy=CASE WHEN ?='planned_rag' "
                   "THEN 'planned_hybrid' ELSE strategy END WHERE request_id=?",
                   (route, route, trace.request_id))


def plan_components(version: str, components: list[dict]) -> None:
    trace = _current.get()
    if trace is None:
        return
    with connection(trace.path) as db:
        db.executemany("""INSERT INTO plan_components
            (request_id,component_id,plan_version,status,essential,source_ids_json)
            VALUES (?,?,?,?,?,?)""", [(
                trace.request_id, part["id"], version, part["status"],
                int(part["essential"]), json.dumps(part["source_ids"]),
            ) for part in components])


def record_feedback(request_id: str, rating: str, path: Path = DB_PATH) -> None:
    if rating not in {"positive", "negative"}:
        raise ValueError("Invalid feedback rating")
    with connection(path) as db:
        db.execute("""INSERT INTO feedback (request_id,rating,recorded_at) VALUES (?,?,?)
            ON CONFLICT(request_id) DO UPDATE SET rating=excluded.rating,
            recorded_at=excluded.recorded_at""", (request_id, rating, _utc()))


def report(path: Path = DB_PATH, days: int = 7) -> dict[str, Any]:
    if not path.exists():
        return {"interactions": 0}
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with connection(path) as db:
        rows = db.execute("""SELECT status,duration_ms,estimated_cost_usd,cost_complete,
            fallbacks_json FROM interactions WHERE started_at>=? AND status!='started'""",
            (since,)).fetchall()
        started_rows = db.execute("""SELECT started_at FROM interactions
            WHERE started_at>=? AND status='started'""", (since,)).fetchall()
        feedback_counts = dict(db.execute("""SELECT f.rating,COUNT(*) FROM feedback f
            JOIN interactions i ON i.request_id=f.request_id WHERE i.started_at>=?
            GROUP BY f.rating""", (since,)).fetchall())
        route_counts = dict(db.execute("""SELECT route,COUNT(*) FROM interactions
            WHERE started_at>=? AND route IS NOT NULL GROUP BY route""",
            (since,)).fetchall())
        coverage_counts = dict(db.execute("""SELECT p.status,COUNT(*) FROM plan_components p
            JOIN interactions i ON i.request_id=p.request_id WHERE i.started_at>=?
            GROUP BY p.status""", (since,)).fetchall())
        calls = db.execute("""SELECT c.status,c.input_tokens,c.output_tokens FROM model_calls c
            JOIN interactions i ON i.request_id=c.request_id WHERE i.started_at>=?""",
            (since,)).fetchall()
        stage_rows = db.execute("""SELECT s.name,s.duration_ms,s.status FROM stages s
            JOIN interactions i ON i.request_id=s.request_id WHERE i.started_at>=?""",
            (since,)).fetchall()
        index_summary = db.execute("""SELECT COUNT(*),SUM(status='error'),
            COALESCE(SUM(estimated_cost_usd),0),SUM(cost_complete=0)
            FROM index_builds WHERE started_at>=? AND status!='started'""",
            (since,)).fetchone()
        started_index_rows = db.execute("""SELECT started_at FROM index_builds
            WHERE started_at>=? AND status='started'""", (since,)).fetchall()
    durations = sorted(row[1] for row in rows if row[1] is not None)
    def percentile(p: float) -> float | None:
        return durations[max(0, int(len(durations) * p + 0.999999) - 1)] if durations else None
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[row[0]] = statuses.get(row[0], 0) + 1
    stage_metrics: dict[str, dict[str, Any]] = {}
    for name, duration, status in stage_rows:
        item = stage_metrics.setdefault(name, {"count": 0, "errors": 0, "durations_ms": []})
        item["count"] += 1
        item["errors"] += status == "error"
        item["durations_ms"].append(duration)
    for item in stage_metrics.values():
        values = sorted(item.pop("durations_ms"))
        item["p95_ms"] = values[max(0, int(len(values) * .95 + .999999) - 1)]
    abstentions = sum(statuses.get(name, 0) for name in (
        "insufficient_evidence", "unverified_answer", "private_data_unavailable",
        "insufficient_core_evidence", "conflicting_evidence", "unverified_plan"))
    stale_cutoff = datetime.now(timezone.utc) - timedelta(minutes=5)
    return {"interactions": len(rows), "statuses": statuses,
            "routes": route_counts, "plan_component_coverage": coverage_counts,
            "started_interactions": len(started_rows),
            "stale_started_interactions": sum(datetime.fromisoformat(row[0]) < stale_cutoff for row in started_rows),
            "error_rate": round(statuses.get("error", 0) / len(rows), 4) if rows else 0,
            "abstention_rate": round(abstentions / len(rows), 4) if rows else 0,
            "p50_ms": percentile(.5), "p95_ms": percentile(.95),
            "fallback_interactions": sum(bool(json.loads(row[4] or "[]")) for row in rows),
            "feedback": feedback_counts,
            "model_calls": len(calls), "model_call_errors": sum(row[0] == "error" for row in calls),
            "input_tokens_reported": sum(row[1] or 0 for row in calls),
            "output_tokens_reported": sum(row[2] or 0 for row in calls),
            "stages": stage_metrics,
            "estimated_cost_usd": round(sum(row[2] or 0 for row in rows), 8),
            "incomplete_cost_interactions": sum(not row[3] for row in rows),
            "index_builds": index_summary[0], "index_build_errors": index_summary[1] or 0,
            "started_index_builds": len(started_index_rows),
            "stale_started_index_builds": sum(datetime.fromisoformat(row[0]) < stale_cutoff for row in started_index_rows),
            "index_estimated_cost_usd": round(index_summary[2], 8),
            "incomplete_cost_index_builds": index_summary[3] or 0}


def evaluation_interactions(path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Read operational outcomes for the existing human-review triage pipeline."""
    if not path.exists():
        return []
    with connection(path) as db:
        rows = db.execute("""SELECT i.request_id,i.started_at,i.status,i.collection,i.model,i.strategy,
            retrieval_retries,generation_retries,duration_ms,retrieved_count,fallbacks_json,
            error_type,error_stage,f.rating,i.route FROM interactions i
            LEFT JOIN feedback f ON f.request_id=i.request_id WHERE i.status!='started'""").fetchall()
        hits = db.execute("""SELECT request_id,attempt,rank,chunk_id FROM retrieval_hits
            ORDER BY request_id,attempt,rank""").fetchall()
    ids: dict[str, dict[int, list[str]]] = {}
    for request_id, attempt, _, chunk_id in hits:
        ids.setdefault(request_id, {}).setdefault(attempt, []).append(chunk_id)
    return [{
        "request_id": row[0], "timestamp": row[1], "workflow_status": row[2],
        "collection": row[3], "model": row[4], "retrieval_strategy": row[5],
        "retrieval_retries": row[6], "generation_retries": row[7],
        "duration_ms": row[8], "retrieved_count": row[9],
        "fallbacks": json.loads(row[10] or "[]"), "error_type": row[11],
        "error_stage": row[12], "feedback": row[13], "route": row[14],
        "retrieved_ids": list(dict.fromkeys(
            chunk_id for attempt in sorted(ids.get(row[0], {}))
            for chunk_id in ids[row[0]][attempt]
        )),
    } for row in rows]


def purge_older_than(path: Path, days: int) -> int:
    """Delete old operational metadata; consented review text has a separate purge."""
    if days < 0:
        raise ValueError("Retention days must not be negative")
    if not path.exists():
        return 0
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with connection(path) as db:
        old = db.execute("SELECT request_id FROM interactions WHERE started_at<?", (cutoff,)).fetchall()
        ids = [row[0] for row in old]
        for request_id in ids:
            for table in ("feedback", "retrieval_hits", "model_calls", "stages", "plan_components"):
                db.execute(f"DELETE FROM {table} WHERE request_id=?", (request_id,))
            db.execute("DELETE FROM interactions WHERE request_id=?", (request_id,))
        old_builds = [row[0] for row in db.execute(
            "SELECT build_id FROM index_builds WHERE started_at<?", (cutoff,)).fetchall()]
        for build_id in old_builds:
            db.execute("DELETE FROM index_batches WHERE build_id=?", (build_id,))
            db.execute("DELETE FROM index_builds WHERE build_id=?", (build_id,))
    return len(ids) + len(old_builds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize local RAG telemetry")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--purge-older-than-days", type=int)
    args = parser.parse_args()
    if args.purge_older_than_days is not None:
        print(json.dumps({"purged": purge_older_than(args.db, args.purge_older_than_days)}))
    else:
        print(json.dumps(report(args.db, args.days), indent=2))
