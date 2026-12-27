"""Coordinate one answer request independently of the Streamlit UI."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import sqlite3
import time

from flow_atlas.assistant import rag_workflow
from flow_atlas.assistant.contracts import AnswerOutcome
from flow_atlas.operations import observability, production_guard
from flow_atlas.retrieval import rag_client
from flow_atlas.utils.logger import logger


class ServiceNotConfigured(ValueError):
    pass


class QuestionTooLong(ValueError):
    pass


@dataclass(frozen=True)
class AnswerResult:
    outcome: AnswerOutcome
    sources: list[str]
    workflow_trace: list[dict] = field(default_factory=list)


def answer(
    collection, prompt: str, api_key: str, *, history: list[dict],
    request_id: str, session_id: str, manifest: dict, model: str,
    limits: production_guard.Limits | None, app_env: str,
    client_headers=None, strategy: str = "semantic", top_k: int = 3,
) -> AnswerResult:
    """Apply admission, run the workflow, and record the final outcome."""
    if limits is not None and model not in observability.PRICES:
        raise ServiceNotConfigured("Production model has no cost estimate")
    if len(prompt) > 2000:
        with observability.Trace(request_id=request_id, question_chars=len(prompt), model=model) as trace:
            trace.finish(status="validation_rejected")
        raise QuestionTooLong("Please keep the question under 2000 characters.")

    admitted = False
    try:
        if limits is not None:
            client_key = (production_guard.session_fingerprint(session_id)
                          if app_env == "community_cloud"
                          else production_guard.client_fingerprint(client_headers))
            production_guard.admit_request(
                observability.DB_PATH, request_id, limits, client_key,
            )
            admitted = True
        with observability.Trace(
            request_id=request_id, session_id=session_id,
            question_chars=len(prompt), strategy=strategy, deployment=None,
            collection=manifest["collection"], source_commit=manifest["source_commit"],
            model=model,
        ) as trace:
            outcome = rag_workflow.answer_question(
                collection, prompt, api_key, n_results=top_k,
                conversation_history=history, model=model, strategy=strategy,
            )
            result = outcome["retrieval_result"]
            sources = outcome.get("source_attributions") or (
                rag_client.format_source_attributions(
                    result["documents"][0], result["metadatas"][0], result["ids"][0],
                    include_chunk_ids=False,
                ) if outcome["status"] in {"answered", "planned_answer", "partial_plan"} else []
            )
            trace.finish(
                status=outcome["status"], answer_chars=len(outcome["answer"]),
                retrieval_retries=outcome["retrieval_retries"],
                generation_retries=outcome["generation_retries"],
                retrieved_count=len(outcome["retrieved_ids"]),
                citation_count=len(re.findall(r"\[\d+\]", outcome["answer"])),
                fallbacks=result.get("retrieval_info", {}).get("fallbacks", []),
            )
            if os.getenv("RAG_EVAL_CAPTURE") == "1":
                try:
                    from flow_atlas.evaluation import evaluation_pipeline
                    evaluation_pipeline.record_interaction(
                        Path(os.getenv("RAG_EVAL_LOG", "evaluation/interactions.jsonl")),
                        question=prompt, answer=outcome["answer"],
                        retrieved_ids=outcome["retrieved_ids"],
                        retrieved_contexts=result["documents"][0],
                        collection=manifest["collection"], model=model,
                        retrieval_strategy=result.get("retrieval_info", {}).get("strategy", strategy),
                        workflow_status=outcome["status"],
                        retrieval_retries=outcome["retrieval_retries"],
                        generation_retries=outcome["generation_retries"],
                        duration_ms=round((time.monotonic() - trace.started) * 1000),
                        fallbacks=result.get("retrieval_info", {}).get("fallbacks", []),
                        request_id=request_id,
                    )
                except OSError as exc:
                    logger.error("Could not save interaction metadata: %s", type(exc).__name__)
        return AnswerResult(outcome=outcome, sources=sources, workflow_trace=[
            *trace.events, {"step": "result", "status": outcome["status"],
                            "route": outcome.get("route", ""),
                            "retrieved_count": len(outcome["retrieved_ids"]),
                            "retrieval_retries": outcome["retrieval_retries"],
                            "generation_retries": outcome["generation_retries"]},
        ])
    except production_guard.AdmissionDenied as exc:
        with observability.Trace(request_id=request_id, question_chars=len(prompt), model=model) as trace:
            trace.finish(status=exc.status)
        raise
    finally:
        if admitted:
            try:
                production_guard.release_request(observability.DB_PATH, request_id)
            except (OSError, sqlite3.Error) as exc:
                logger.error("Could not release request admission: %s", type(exc).__name__)
