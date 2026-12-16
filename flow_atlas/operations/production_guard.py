"""Fail-closed admission limits for a single public Streamlit instance."""

from dataclasses import dataclass
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import os
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlsplit

from flow_atlas.operations import observability


class ProductionConfigError(ValueError):
    pass


class AdmissionDenied(Exception):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Limits:
    per_minute: int
    per_day: int
    client_per_minute: int
    client_per_day: int
    concurrent: int
    daily_budget_usd: float
    request_reservation_usd: float


def _positive_int(name: str, default: str) -> int:
    try:
        value = int(os.getenv(name, default))
    except ValueError as exc:
        raise ProductionConfigError(f"{name} must be an integer") from exc
    if value < 1:
        raise ProductionConfigError(f"{name} must be positive")
    return value


def _positive_float(name: str, default: str) -> float:
    try:
        value = float(os.getenv(name, default))
    except ValueError as exc:
        raise ProductionConfigError(f"{name} must be a number") from exc
    if not 0 < value < float("inf"):
        raise ProductionConfigError(f"{name} must be finite and positive")
    return value


def load_limits() -> Limits | None:
    """Local mode stays unchanged; production requires explicit public settings."""
    environment = os.getenv("APP_ENV", "development")
    if environment not in {"development", "production", "community_cloud"}:
        raise ProductionConfigError("APP_ENV must be development, production, or community_cloud")
    if environment == "development":
        return None
    if environment == "production":
        base_url = os.getenv("PUBLIC_BASE_URL", "")
        parsed = urlsplit(base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
            raise ProductionConfigError("PUBLIC_BASE_URL must be an HTTPS origin")
        if parsed.hostname != os.getenv("PUBLIC_DOMAIN", "").lower():
            raise ProductionConfigError("PUBLIC_DOMAIN must match PUBLIC_BASE_URL")
    if not os.getenv("OPENAI_API_KEY"):
        raise ProductionConfigError("OPENAI_API_KEY is required")
    if len(os.getenv("PROD_CLIENT_KEY_SECRET", "")) < 32:
        raise ProductionConfigError("PROD_CLIENT_KEY_SECRET must be at least 32 characters")
    provider_url = urlsplit(os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    if provider_url.scheme != "https" or not provider_url.hostname:
        raise ProductionConfigError("OPENAI_BASE_URL must use HTTPS in production")
    if os.getenv("RAG_EVAL_CAPTURE", "0") != "0":
        raise ProductionConfigError("Raw interaction capture must be disabled in production")
    limits = Limits(
        per_minute=_positive_int("PROD_REQUESTS_PER_MINUTE", "12"),
        per_day=_positive_int("PROD_REQUESTS_PER_DAY", "200"),
        client_per_minute=_positive_int("PROD_CLIENT_REQUESTS_PER_MINUTE", "3"),
        client_per_day=_positive_int("PROD_CLIENT_REQUESTS_PER_DAY", "20"),
        concurrent=_positive_int("PROD_CONCURRENT_REQUESTS", "3"),
        daily_budget_usd=_positive_float("PROD_DAILY_BUDGET_USD", "2"),
        request_reservation_usd=_positive_float("PROD_REQUEST_RESERVATION_USD", "0.05"),
    )
    if limits.request_reservation_usd > limits.daily_budget_usd:
        raise ProductionConfigError("Request reservation exceeds the daily budget")
    return limits


def client_fingerprint(headers) -> str:
    """Hash an address supplied only by the trusted reverse proxy."""
    address = headers.get("X-Verified-Client-IP", "")
    try:
        packed = ipaddress.ip_address(address).packed
    except ValueError as exc:
        raise AdmissionDenied("access_denied", "The service is unavailable.") from exc
    secret = os.environ["PROD_CLIENT_KEY_SECRET"].encode()
    return hmac.new(secret, packed, hashlib.sha256).hexdigest()


def session_fingerprint(session_id: str) -> str:
    """Best-effort demo quota key; a new browser session gets a new key."""
    if not session_id:
        raise AdmissionDenied("access_denied", "The service is unavailable.")
    secret = os.environ["PROD_CLIENT_KEY_SECRET"].encode()
    return hmac.new(secret, session_id.encode(), hashlib.sha256).hexdigest()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.execute("PRAGMA busy_timeout=10000")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS quota_events (
        request_id TEXT PRIMARY KEY, admitted_at REAL NOT NULL, day TEXT NOT NULL,
        client_key TEXT NOT NULL)""")
    if "client_key" not in {row[1] for row in db.execute("PRAGMA table_info(quota_events)")}:
        db.execute("ALTER TABLE quota_events ADD COLUMN client_key TEXT NOT NULL DEFAULT 'legacy'")
    db.execute("""CREATE INDEX IF NOT EXISTS idx_quota_events_time
        ON quota_events(admitted_at)""")
    db.execute("""CREATE TABLE IF NOT EXISTS quota_reservations (
        request_id TEXT PRIMARY KEY, day TEXT NOT NULL,
        expires_at REAL NOT NULL, reserved_usd REAL NOT NULL)""")
    return db


def admit_request(path: Path, request_id: str, limits: Limits, client_key: str,
                  now: float | None = None) -> None:
    """Atomically reserve one public request before any provider call."""
    now = time.time() if now is None else now
    with observability.connection(path):
        pass
    day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
    midnight = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
    with closing(_connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM quota_events WHERE admitted_at<?", (midnight - 86400,))
        db.execute("DELETE FROM quota_reservations WHERE day<?", (day,))
        minute_count = db.execute("SELECT COUNT(*) FROM quota_events WHERE admitted_at>=?",
                                  (now - 60,)).fetchone()[0]
        day_count = db.execute("SELECT COUNT(*) FROM quota_events WHERE day=?", (day,)).fetchone()[0]
        client_minute = db.execute("SELECT COUNT(*) FROM quota_events WHERE client_key=? "
                                   "AND admitted_at>=?", (client_key, now - 60)).fetchone()[0]
        client_day = db.execute("SELECT COUNT(*) FROM quota_events WHERE client_key=? "
                                "AND day=?", (client_key, day)).fetchone()[0]
        active = db.execute("SELECT COUNT(*) FROM quota_reservations WHERE expires_at>?",
                            (now,)).fetchone()[0]
        reserved = db.execute("SELECT COALESCE(SUM(reserved_usd),0) FROM quota_reservations "
                              "WHERE day=?", (day,)).fetchone()[0]
        # Completed requests with missing usage consume the full reservation, not zero.
        spent = db.execute("""SELECT COALESCE(SUM(COALESCE(estimated_cost_usd,?)),0)
            FROM interactions WHERE started_at>=? AND status!='started'""",
            (limits.request_reservation_usd, datetime.fromtimestamp(midnight, timezone.utc).isoformat()),
        ).fetchone()[0]
        if (minute_count >= limits.per_minute or day_count >= limits.per_day
                or client_minute >= limits.client_per_minute
                or client_day >= limits.client_per_day):
            raise AdmissionDenied("rate_limited", "The service is busy. Please try again later.")
        if active >= limits.concurrent:
            raise AdmissionDenied("capacity_limited", "The service is busy. Please try again shortly.")
        if spent + reserved + limits.request_reservation_usd > limits.daily_budget_usd:
            raise AdmissionDenied("budget_limited", "The service has reached its daily usage limit.")
        db.execute("INSERT INTO quota_events VALUES (?,?,?,?)",
                   (request_id, now, day, client_key))
        db.execute("INSERT INTO quota_reservations VALUES (?,?,?,?)",
                   (request_id, day, now + 300, limits.request_reservation_usd))


def release_request(path: Path, request_id: str) -> None:
    with closing(_connect(path)) as db, db:
        db.execute("DELETE FROM quota_reservations WHERE request_id=?", (request_id,))
