"""Offline evaluation and review of n8n support interactions.

Reviewed cases are the benchmark. Live interactions are candidates only.
"""

import argparse
import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from openai import AsyncOpenAI

from flow_atlas.assistant import llm_client
from flow_atlas.operations import observability
from flow_atlas.retrieval import rag_client
from flow_atlas.evaluation import ragas_evaluator
from flow_atlas.assistant import rag_workflow


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc
    return records


def read_cases(path: Path) -> list[dict[str, Any]]:
    """Read a JSON test-question array or the earlier JSONL reviewed-case format."""
    if path.suffix.lower() != ".json":
        return read_jsonl(path)
    try:
        cases = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}") from exc
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise ValueError(f"Expected a JSON array of test questions in {path}")
    return cases


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)


def record_interaction(
    path: Path,
    *,
    question: str,
    answer: str,
    retrieved_ids: list[str],
    retrieved_contexts: list[str],
    collection: str,
    model: str,
    retrieval_strategy: str = "semantic",
    workflow_status: str = "answered",
    retrieval_retries: int = 0,
    generation_retries: int = 0,
    duration_ms: int | None = None,
    fallbacks: list[str] | None = None,
    request_id: str | None = None,
) -> str:
    """Append operational metadata only; raw text stays out of routine telemetry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id or uuid.uuid4().hex,
        "retrieved_ids": retrieved_ids,
        "retrieved_count": len(retrieved_contexts),
        "collection": collection,
        "model": model,
        "retrieval_strategy": retrieval_strategy,
        "workflow_status": workflow_status,
        "retrieval_retries": retrieval_retries,
        "generation_retries": generation_retries,
        "duration_ms": duration_ms,
        "fallbacks": fallbacks or [],
    }
    with path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record["request_id"]


def redact_review_text(value: str) -> str:
    """Best-effort redaction before explicitly consented local review capture."""
    value = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "[REDACTED_KEY]", value)
    value = re.sub(r"\bBearer\s+[A-Za-z0-9._~+/-]{8,}", "Bearer [REDACTED]", value, flags=re.I)
    value = re.sub(r"\b(password|api[_-]?key|secret|token)\s*[:=]\s*[^\s,;]+",
                   r"\1=[REDACTED]", value, flags=re.I)
    value = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", value)
    return value[:4000]


def record_review_interaction(path: Path, *, request_id: str, question: str,
                              answer: str, retrieved_ids: list[str],
                              workflow_status: str) -> None:
    """Store a redacted review candidate in a restricted local file after consent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "question": redact_review_text(question),
        "answer": redact_review_text(answer),
        "retrieved_ids": retrieved_ids,
        "workflow_status": workflow_status,
        "status": "needs_human_review",
    }
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")


def purge_review_interaction(path: Path, request_id: str) -> int:
    """Delete one consented review record by request ID."""
    if not path.exists():
        return 0
    rows = read_jsonl(path)
    remaining = [row for row in rows if row.get("request_id") != request_id]
    temporary = path.with_suffix(path.suffix + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        for row in remaining:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return len(rows) - len(remaining)


def purge_review_older_than(path: Path, days: int) -> int:
    if days < 0:
        raise ValueError("Retention days must not be negative")
    if not path.exists():
        return 0
    rows = read_jsonl(path)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    remaining = [row for row in rows if datetime.fromisoformat(row["timestamp"]) >= cutoff]
    write_jsonl(path, remaining)
    return len(rows) - len(remaining)


def validate_reviewed_case(case: dict[str, Any]) -> None:
    if case.get("status") not in {"reviewed", "source_checked"}:
        raise ValueError("Only reviewed or source-checked cases may enter the benchmark")
    for field in ("id", "question", "reference_answer"):
        if not isinstance(case.get(field), str) or not case[field].strip():
            raise ValueError(f"Reviewed case requires {field}")
    if not isinstance(case.get("reference_ids"), list) or (not case["reference_ids"] and case.get("expected_status") != "abstain"):
        raise ValueError("Reviewed answerable case requires reference_ids from the collection")
    if not all(isinstance(item, str) and item for item in case["reference_ids"]):
        raise ValueError("reference_ids must contain nonempty strings")


def score_retrieval_ids(retrieved_ids: list[str], reference_ids: list[str]) -> dict[str, float]:
    """Compute deterministic retrieval scores over the returned top-k list."""
    relevant = set(reference_ids)
    hits = [index for index, item in enumerate(retrieved_ids, 1) if item in relevant]
    return {
        "hit_at_k": float(bool(hits)),
        "precision_at_k": len(hits) / len(retrieved_ids) if retrieved_ids else 0.0,
        "recall_at_k": len(set(retrieved_ids) & relevant) / len(relevant) if relevant else 0.0,
        "mrr": 1 / hits[0] if hits else 0.0,
    }


def score_ragas_retrieval(
    question: str, contexts: list[str], reference: str, api_key: str
) -> dict[str, float]:
    """Use reference-based RAGAS metrics on real retrieved text."""
    if not ragas_evaluator.RAGAS_AVAILABLE:
        raise RuntimeError("RAGAS is unavailable")
    if not contexts:
        return {"context_relevance": 0.0, "context_precision": 0.0, "context_recall": 0.0}

    url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    return asyncio.run(_score_ragas_retrieval(question, contexts, reference, api_key, url))


async def _score_ragas_retrieval(
    question: str, contexts: list[str], reference: str, api_key: str, url: str
) -> dict[str, float]:
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, ContextRelevance

    client = AsyncOpenAI(api_key=api_key, base_url=url)
    try:
        llm = llm_factory("gpt-4.1-mini", client=client)
        return {
            "context_relevance": (await ContextRelevance(llm=llm).ascore(
                user_input=question, retrieved_contexts=contexts
            )).value,
            "context_precision": (await ContextPrecision(llm=llm).ascore(
                user_input=question, retrieved_contexts=contexts, reference=reference
            )).value,
            "context_recall": (await ContextRecall(llm=llm).ascore(
                user_input=question, retrieved_contexts=contexts, reference=reference
            )).value,
        }
    finally:
        await client.close()


def evaluate_case(
    case: dict[str, Any], collection: Any, api_key: str, *, top_k: int = 3,
    ragas: bool = False, generate: bool = False, model: str = "gpt-4.1-mini",
    strategy: str = "semantic", guarded: bool = False,
) -> dict[str, Any]:
    validate_reviewed_case(case)
    if guarded and not generate:
        raise ValueError("Guarded benchmark requires answer generation")
    outcome = None
    if guarded:
        started = time.monotonic()
        outcome = rag_workflow.answer_question(
            collection, case["question"], api_key, n_results=top_k,
            strategy=strategy, conversation_history=case.get("conversation_history"),
            model=model,
        )
        result = outcome["retrieval_result"]
    else:
        started = time.monotonic()
        result = rag_client.retrieve_documents(
            collection, case["question"], n_results=top_k, api_key=api_key,
            conversation_history=case.get("conversation_history"), strategy=strategy,
        )
    ids = result["ids"][0]
    contexts = result["documents"][0]
    row = {
        "id": case["id"],
        "question": case["question"],
        "reference_ids": case["reference_ids"],
        "retrieved_ids": ids,
        "retrieved_contexts": contexts,
        "retrieved_source_paths": [metadata.get("source_path", "") for metadata in result["metadatas"][0]],
        "scores": score_retrieval_ids(ids, case["reference_ids"])
        if case.get("expected_status") != "abstain" else {},
        "retrieval_info": result.get("retrieval_info", {"strategy": strategy}),
        "duration_ms": round((time.monotonic() - started) * 1000),
    }
    if case.get("source_path"):
        ranks = [index for index, path in enumerate(row["retrieved_source_paths"], 1)
                 if path == case["source_path"]]
        row["scores"]["source_hit_at_k"] = float(bool(ranks))
        row["scores"]["source_mrr"] = 1 / ranks[0] if ranks else 0.0
    if outcome:
        row.update({
            "workflow_status": outcome["status"],
            "retrieval_retries": outcome["retrieval_retries"],
            "generation_retries": outcome["generation_retries"],
        })
        row["scores"]["answer_guard_pass"] = float(outcome["status"] == "answered")
        if case.get("expected_status") == "abstain":
            row["scores"]["correct_abstention"] = float(outcome["status"] != "answered")
    if ragas:
        row["scores"].update(score_ragas_retrieval(
            case["question"], contexts, case["reference_answer"], api_key
        ))
    if generate:
        if outcome:
            answer = outcome["answer"]
        else:
            context_text = rag_client.format_context(
                contexts, result["metadatas"][0], ids
            )
            answer = llm_client.generate_response(
                api_key, case["question"], context_text, [], model=model
            )
        row["answer"] = answer
        if ragas and contexts and (not outcome or outcome["status"] == "answered"):
            judged = ragas_evaluator.evaluate_response_quality(
                case["question"], answer, contexts, api_key=api_key
            )
            if "error" in judged:
                raise RuntimeError(judged["error"])
            row["scores"].update({
                "answer_relevancy": judged["answer_relevancy"],
                "faithfulness": judged["faithfulness"],
            })
    return row


def triage_interaction(
    interaction: dict[str, Any], critic_scores: dict[str, float] | None = None,
    threshold: float = 0.6,
) -> dict[str, Any]:
    """Flag possible failures; this record is never trusted as a reference."""
    reasons = []
    if interaction.get("feedback") == "negative":
        reasons.append("negative_feedback")
    workflow_status = interaction.get("workflow_status", "answered")
    if (workflow_status in {"answered", "insufficient_evidence", "unverified_answer"}
            and not interaction.get("retrieved_contexts") and not interaction.get("retrieved_count", 0)
            and not interaction.get("retrieved_ids")):
        reasons.append("no_context")
    if workflow_status in {"error", "insufficient_evidence", "unverified_answer", "validation_rejected"}:
        reasons.append(workflow_status)
    if interaction.get("retrieval_retries", 0) > 0:
        reasons.append("retrieval_retry")
    if interaction.get("generation_retries", 0) > 0:
        reasons.append("generation_retry")
    if interaction.get("review_consent") and not reasons:
        reasons.append("consented_sample")
    for metric, value in (critic_scores or {}).items():
        if value < threshold:
            reasons.append(f"low_{metric}")
    return {
        **interaction,
        "status": "needs_review",
        "reasons": reasons,
        "critic_scores": critic_scores or {},
    }


def run_benchmark(args: argparse.Namespace) -> None:
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    cases = read_cases(args.cases)
    split = getattr(args, "split", "all")
    if split != "all":
        cases = [case for case in cases if case.get("split", "dev") == split]
    if not cases:
        raise ValueError("Benchmark has no cases")
    for case in cases:
        validate_reviewed_case(case)
    args.collection = getattr(args, "collection", None) or rag_client.active_index(args.chroma_dir)["collection"]
    collection = rag_client.initialize_rag_system(args.chroma_dir, args.collection)
    reference_ids = {item for case in cases for item in case["reference_ids"]}
    known_ids = set(collection.get(ids=list(reference_ids))["ids"]) if reference_ids else set()
    missing = {
        item for case in cases for item in case["reference_ids"] if item not in known_ids
    }
    if missing:
        raise ValueError(f"Reference IDs missing from collection: {sorted(missing)}")

    rows = []
    for case in cases:
        try:
            rows.append(evaluate_case(
                case, collection, args.api_key, top_k=args.top_k,
                ragas=args.ragas, generate=args.generate, model=args.model,
                strategy=getattr(args, "strategy", "semantic"),
                guarded=getattr(args, "guarded", False),
            ))
        except Exception as exc:
            rows.append({"id": case["id"], "error": str(exc)})
    metric_names = {key for row in rows for key in row.get("scores", {})}
    averages = {
        metric: mean(row["scores"][metric] for row in rows if metric in row.get("scores", {}))
        for metric in sorted(metric_names)
    }
    metric_counts = {
        metric: sum(metric in row.get("scores", {}) for row in rows)
        for metric in sorted(metric_names)
    }
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "collection": args.collection,
        "chroma_dir": args.chroma_dir,
        "top_k": args.top_k,
        "strategy": getattr(args, "strategy", "semantic"),
        "split": split,
        "guarded": getattr(args, "guarded", False),
        "case_count": len(cases),
        "scored_count": sum("scores" in row for row in rows),
        "error_count": sum("error" in row for row in rows),
        "source_commit": (collection.metadata or {}).get("source_commit", "unknown")
        if isinstance(collection.metadata, dict) else "unknown",
        "averages": averages,
        "metric_counts": metric_counts,
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output} ({report['scored_count']}/{len(cases)} scored)")


def run_triage(args: argparse.Namespace) -> None:
    candidates = []
    interactions = (read_jsonl(args.interactions) if args.interactions.suffix == ".jsonl"
                    and args.interactions.exists() else
                    observability.evaluation_interactions(args.interactions)
                    if args.interactions.suffix != ".jsonl" else [])
    review_path = getattr(args, "reviews", Path("evaluation/review_interactions.jsonl"))
    reviews = {row["request_id"]: row for row in read_jsonl(review_path)} if review_path.exists() else {}
    seen = set()
    for interaction in interactions:
        review = reviews.get(interaction.get("request_id"))
        if review:
            interaction = {**interaction, "question": review["question"],
                           "answer": review["answer"], "review_consent": True}
            seen.add(review["request_id"])
        scores = None
        if (args.judge and interaction.get("workflow_status", "answered") == "answered"
                and interaction.get("retrieved_contexts") and interaction.get("answer")):
            scores = ragas_evaluator.evaluate_response_quality(
                interaction["question"], interaction["answer"],
                interaction["retrieved_contexts"], api_key=args.api_key,
            )
            if "error" in scores:
                raise RuntimeError(scores["error"])
        candidate = triage_interaction(interaction, scores, args.threshold)
        if candidate["reasons"]:
            candidates.append(candidate)
    for request_id, review in reviews.items():
        if request_id not in seen:
            candidates.append(triage_interaction({**review, "review_consent": True}, None, args.threshold))
    write_jsonl(args.output, candidates)
    print(f"Wrote {len(candidates)} candidates to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline n8n support evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="Evaluate reviewed cases")
    benchmark.add_argument("--cases", type=Path, default=Path("evaluation/n8n_cases.json"))
    benchmark.add_argument("--output", type=Path, default=Path("evaluation/results/baseline.json"))
    benchmark.add_argument("--chroma-dir", default="./chroma_db_n8n")
    benchmark.add_argument("--collection", default=None,
                           help="Collection name; defaults to the active index manifest")
    benchmark.add_argument("--top-k", type=int, default=3)
    benchmark.add_argument("--split", choices=("all", "dev", "holdout"), default="dev")
    benchmark.add_argument("--strategy", choices=rag_client.RETRIEVAL_STRATEGIES,
                           default="semantic")
    benchmark.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    benchmark.add_argument("--ragas", action="store_true")
    benchmark.add_argument("--generate", action="store_true")
    benchmark.add_argument("--guarded", action="store_true",
                           help="Run the same bounded retry and answer checks as chat (requires --generate)")
    benchmark.add_argument("--model", default="gpt-4.1-mini")
    triage = commands.add_parser("triage", help="Flag recorded interactions for review")
    triage.add_argument("--interactions", type=Path, default=observability.DB_PATH,
                        help="SQLite telemetry database, or a legacy JSONL file")
    triage.add_argument("--reviews", type=Path, default=Path("evaluation/review_interactions.jsonl"))
    triage.add_argument("--output", type=Path, default=Path("evaluation/candidates.jsonl"))
    triage.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    triage.add_argument("--judge", action="store_true")
    triage.add_argument("--threshold", type=float, default=0.6)
    purge = commands.add_parser("purge-review", help="Delete a consented review record by request ID")
    purge.add_argument("--path", type=Path, default=Path("evaluation/review_interactions.jsonl"))
    purge.add_argument("--candidates", type=Path, default=Path("evaluation/candidates.jsonl"))
    purge_mode = purge.add_mutually_exclusive_group(required=True)
    purge_mode.add_argument("--request-id")
    purge_mode.add_argument("--older-than-days", type=int)
    args = parser.parse_args()
    if (args.command == "benchmark" or (args.command == "triage" and args.judge)) and not args.api_key:
        parser.error("Set OPENAI_API_KEY for retrieval or LLM judging")
    if args.command == "benchmark":
        if args.guarded and not args.generate:
            parser.error("--guarded requires --generate")
        run_benchmark(args)
    elif args.command == "triage":
        run_triage(args)
    else:
        if args.request_id:
            removed = purge_review_interaction(args.path, args.request_id)
            removed += purge_review_interaction(args.candidates, args.request_id)
        else:
            removed = purge_review_older_than(args.path, args.older_than_days)
            removed += purge_review_older_than(args.candidates, args.older_than_days)
        print(f"Deleted {removed} review and candidate records")


if __name__ == "__main__":
    main()
