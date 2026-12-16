"""Query rewriting, lexical retrieval, fusion, and reranking for local Chroma."""

import bm25s
import re
import time
from collections import defaultdict
from typing import Any

from flow_atlas.utils.logger import logger
from flow_atlas.operations import observability


def tokenize(text: str) -> list[str]:
    """Keep exact identifiers and their parts (for example AS-506 and AS, 506)."""
    words = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    return words + [part for word in words for part in re.split(r"[-_]", word) if part != word]


def rewrite_query(client: Any, question: str, history: list[dict] | None = None) -> str:
    """Create one standalone search query without changing the user's facts."""
    if not question.strip() or len(question.split()) <= 1:
        return question.strip()
    recent = (history or [])[-6:]
    conversation = "\n".join(
        f"{item.get('role', 'user')}: {str(item.get('content', ''))[:400]}"
        for item in recent if item.get("role") in {"user", "assistant"}
    )
    response = observability.model_call("query_rewrite", "chat", "gpt-4.1-mini", lambda: client.chat.completions.create(
        model="gpt-4.1-mini",
        temperature=0,
        max_tokens=120,
        messages=[
            {"role": "system", "content": (
                "Rewrite the final question as one concise, standalone n8n documentation search query. "
                "Resolve pronouns using the conversation when possible. Preserve exact names, "
                "node names, error codes, deployment context, and uncertainty. Do not answer or invent facts. "
                "Return only the query text."
            )},
            {"role": "user", "content": f"Conversation:\n{conversation}\nQuestion: {question}"},
        ],
    ))
    rewritten = (response.choices[0].message.content or "").strip().strip('"')
    return rewritten if rewritten and len(rewritten) <= 400 else question


def result_rows(result: dict) -> list[dict]:
    """Keep Chroma's aligned ID, document, metadata, and distance columns."""
    ids = result["ids"][0]
    docs = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = (result.get("distances") or [[]])[0]
    return [
        {"id": item, "document": docs[index], "metadata": metadatas[index] or {},
         "distance": distances[index] if index < len(distances) else None}
        for index, item in enumerate(ids)
    ]


def chroma_result(rows: list[dict], info: dict) -> dict:
    return {
        "ids": [[item["id"] for item in rows]],
        "documents": [[item["document"] for item in rows]],
        "metadatas": [[item["metadata"] for item in rows]],
        "distances": [[item.get("distance") for item in rows]],
        "retrieval_info": info,
    }


def reciprocal_rank_fusion(*rankings: list[dict], constant: int = 60) -> list[dict]:
    """Merge ranked lists by ID without mixing incomparable score scales."""
    scores: dict[str, float] = defaultdict(float)
    records: dict[str, dict] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, 1):
            identifier = item["id"]
            if identifier not in records:
                records[identifier] = item
                first_seen[identifier] = len(first_seen)
            scores[identifier] += 1 / (constant + position)
    return [records[identifier] for identifier in sorted(
        records, key=lambda item: (-scores[item], first_seen[item])
    )]


class LexicalIndex:
    """BM25S index built from the active Chroma chunk IDs."""

    def __init__(self, ids: list[str], documents: list[str], metadatas: list[dict]):
        self.rows = [
            {"id": identifier, "document": document, "metadata": metadata or {},
             "distance": None}
            for identifier, document, metadata in zip(ids, documents, metadatas)
        ]
        self.retriever = bm25s.BM25()
        if self.rows:
            self.retriever.index([tokenize(text) for text in documents], show_progress=False)

    @classmethod
    def from_collection(cls, collection: Any) -> "LexicalIndex":
        data = collection.get(include=["documents", "metadatas"])
        return cls(data["ids"], data["documents"] or [], data["metadatas"] or [])

    def search(self, query: str, limit: int, metadata_filter: dict | None = None) -> list[dict]:
        tokens = tokenize(query)
        if not self.rows or limit < 1 or not tokens:
            return []
        ranked, scores = self.retriever.retrieve([tokens], k=min(len(self.rows), max(limit * 5, limit)), show_progress=False)
        def matches(index: int) -> bool:
            if not metadata_filter:
                return True
            for key, value in metadata_filter.items():
                actual = self.rows[index]["metadata"].get(key)
                if isinstance(value, dict) and "$in" in value:
                    if actual not in value["$in"]:
                        return False
                elif actual != value:
                    return False
            return True

        return [self.rows[int(index)] for index, score in zip(ranked[0], scores[0])
                if score > 0 and matches(int(index))][:limit]


_lexical_cache: dict[tuple[str, int], tuple[float, LexicalIndex]] = {}


def lexical_index_for(collection: Any) -> LexicalIndex:
    """Refresh after collection growth or five minutes (including same-count updates)."""
    key = (str(collection.id), collection.count())
    cached = _lexical_cache.get(key)
    if cached and time.monotonic() - cached[0] < 300:
        return cached[1]
    index = LexicalIndex.from_collection(collection)
    _lexical_cache.clear()
    _lexical_cache[key] = (time.monotonic(), index)
    return index


_reranker = None


def rerank_candidates(client: Any, question: str, candidates: list[dict]) -> list[dict]:
    """Score bounded query-passage pairs with a standard CrossEncoder."""
    global _reranker
    if len(candidates) < 2:
        return candidates
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        import os
        _reranker = CrossEncoder(os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    ranks = _reranker.rank(question, [item["document"][:1800] for item in candidates])
    return [candidates[int(item["corpus_id"])] for item in ranks]
