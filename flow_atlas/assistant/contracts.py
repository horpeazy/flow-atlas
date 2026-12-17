"""Shared result shapes for the assistant and Streamlit boundary."""

from typing import Any, NotRequired, TypedDict


class RetrievalResult(TypedDict):
    ids: list[list[str]]
    documents: list[list[str]]
    metadatas: list[list[dict]]
    distances: NotRequired[list[list[float | None]]]
    retrieval_info: NotRequired[dict[str, Any]]


class AnswerOutcome(TypedDict):
    status: str
    answer: str
    retrieval_result: RetrievalResult
    retrieved_ids: list[str]
    retrieval_retries: int
    generation_retries: int
    source_attributions: NotRequired[list[str]]
    route: NotRequired[str]
    plan_version: NotRequired[str]
    component_count: NotRequired[int]
    components: NotRequired[list[dict]]


def empty_retrieval_result() -> RetrievalResult:
    return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}


def answer_outcome(status: str, answer: str, result: RetrievalResult | None = None,
                   *, retrieval_retries: int = 0, generation_retries: int = 0,
                   **details: Any) -> AnswerOutcome:
    retrieval = result if result is not None else empty_retrieval_result()
    return {
        "status": status, "answer": answer, "retrieval_result": retrieval,
        "retrieved_ids": retrieval["ids"][0],
        "retrieval_retries": retrieval_retries,
        "generation_retries": generation_retries,
        **details,
    }
