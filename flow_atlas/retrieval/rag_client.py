import chromadb
from typing import Dict, List, Optional
from pathlib import Path
from flow_atlas.utils.logger import logger
from openai import OpenAI
import os
import json
import re
from flow_atlas.operations import observability
from flow_atlas.retrieval.embedding_model_config import collection_embedding_model
from flow_atlas.retrieval.retrieval_strategies import (
    chroma_result,
    lexical_index_for,
    reciprocal_rank_fusion,
    rerank_candidates,
    result_rows,
    rewrite_query,
)

RETRIEVAL_STRATEGIES = ("semantic", "rewrite", "rerank", "hybrid")


def active_index(chroma_dir: str) -> dict:
    path = Path(chroma_dir) / "active_index.json"
    if not path.is_file():
        raise ValueError(f"No active n8n index manifest at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_active_index(manifest: dict, collection) -> None:
    """Fail closed if the mounted index differs from its active manifest."""
    commit = manifest.get("source_commit", "")
    count = manifest.get("chunk_count")
    metadata = collection.metadata or {}
    if (manifest.get("source_repo") != "https://github.com/n8n-io/n8n-docs"
            or not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or not isinstance(count, int) or count < 1
            or collection.name != manifest.get("collection")
            or metadata.get("source_commit") != commit
            or metadata.get("embedding_model") != manifest.get("embedding_model")
            or collection.count() != count):
        raise ValueError("Active index manifest does not match the mounted collection")


def embedding_model_for_collection(collection) -> str:
    """Use the ingestion model recorded in collection metadata or Chroma config."""
    model = collection_embedding_model(collection)
    if not model:
        raise ValueError("Collection embedding model is unknown; select a collection with recorded model information")
    return model

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")

    folders = [
        folder.name
        for folder in current_dir.iterdir()
        if folder.is_dir()
        and (folder / "chroma.sqlite3").is_file()
    ]

    for folder in folders:
        try:
            path = os.path.join(current_dir, folder)
            client = chromadb.PersistentClient(path=path)
            collections = client.list_collections()

            for collection in collections:
                unique_idx = f"{folder}:{collection.name}"
                try:
                    count = collection.count()
                except Exception:
                    count = None

                info_dict = {
                    "path": path,
                    "collection": collection.name,
                    "name": f"{folder} - {collection.name}",
                    "count": count
                }

                backends[unique_idx] = info_dict
        except Exception as e:
            logger.error(e)
            continue

    return backends

def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""

    if not Path(chroma_dir).exists():
        raise ValueError(f"Chroma directory does not exist: {chroma_dir}")

    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_collection(name=collection_name)

    return collection

def retrieve_documents(collection, query: str, n_results: int = 3,
                      api_key: Optional[str] = None,
                      conversation_history: Optional[List[Dict]] = None,
                      query_override: Optional[str] = None,
                      strategy: str = "semantic", metadata_filter: Optional[Dict] = None) -> Dict:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    if n_results < 1:
        raise ValueError("n_results must be positive")
    if strategy not in RETRIEVAL_STRATEGIES:
        raise ValueError(f"Unknown retrieval strategy: {strategy}")
    query_filter = metadata_filter

    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("OpenAI API key is required for retrieval")
    embedding_model = embedding_model_for_collection(collection)
    base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    client = OpenAI(base_url=base_url, api_key=key, timeout=30.0, max_retries=1)

    info = {"strategy": strategy, "original_query": query, "query_used": query,
            "fallbacks": []}
    search_query = query_override or query
    if query_override is None and strategy == "rewrite":
        try:
            with observability.stage("query_rewrite"):
                search_query = rewrite_query(client, query, conversation_history)
        except Exception as exc:
            logger.warning("Query rewriting failed (%s); using original query", type(exc).__name__)
            info["fallbacks"].append("query_rewrite")
    info["query_used"] = search_query

    with observability.stage("embed_query"):
        embedding = observability.model_call(
            "query_embedding", "embedding", embedding_model,
            lambda: client.embeddings.create(model=embedding_model, input=search_query),
        )
    logger.info(embedding.usage)
    embedding = embedding.data[0].embedding

    candidate_count = max(n_results, 12, min(20, n_results * 4)) if strategy in {"rerank", "hybrid"} else n_results
    query_args = {"query_embeddings": embedding, "n_results": candidate_count}
    if query_filter:
        query_args["where"] = query_filter
    with observability.stage("vector_search"):
        vector_result = collection.query(**query_args)
    candidates = result_rows(vector_result)
    if strategy == "hybrid":
        try:
            with observability.stage("bm25_search"):
                lexical = lexical_index_for(collection).search(
                    search_query, candidate_count,
                    query_filter,
                )
            with observability.stage("fusion"):
                candidates = reciprocal_rank_fusion(candidates, lexical)
        except Exception as exc:
            logger.warning("Keyword retrieval failed (%s); using semantic candidates", type(exc).__name__)
            info["fallbacks"].append("keyword_search")

    if strategy == "rerank":
        try:
            with observability.stage("rerank"):
                candidates = rerank_candidates(client, query, candidates)
        except Exception as exc:
            logger.warning("Reranking failed (%s); retaining candidate order", type(exc).__name__)
            info["fallbacks"].append("rerank")
    return chroma_result(candidates[:n_results], info)


def retrieve_plan_candidates(collection, questions: List[str], *, api_key: str,
                             metadata_filter: Optional[Dict] = None,
                             candidate_count: int = 10,
                             selected_count: int = 3) -> list[Dict]:
    """Batch embeddings, then retain substantive and source-diverse evidence per question."""
    if not 1 <= len(questions) <= 4 or any(not question.strip() or len(question) > 400 for question in questions):
        raise ValueError("Plan requires one to four bounded evidence questions")
    if not 1 <= selected_count <= candidate_count <= 20:
        raise ValueError("Invalid planned retrieval limits")
    embedding_model = embedding_model_for_collection(collection)
    client = OpenAI(api_key=api_key,
                    base_url=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
                    timeout=30.0, max_retries=1)
    try:
        with observability.stage("plan_embed_queries"):
            response = observability.model_call(
                "plan_query_embeddings", "embedding", embedding_model,
                lambda: client.embeddings.create(model=embedding_model, input=questions),
            )
        vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        if len(vectors) != len(questions):
            raise ValueError("Embedding response count does not match plan")
        query_args = {"query_embeddings": vectors, "n_results": candidate_count}
        if metadata_filter:
            query_args["where"] = metadata_filter
        with observability.stage("plan_vector_search"):
            vector_results = collection.query(**query_args)
        if len(vector_results["ids"]) != len(questions):
            raise ValueError("Vector result count does not match plan")
        lexical_failed = False
        try:
            with observability.stage("plan_bm25_search"):
                lexical_index = lexical_index_for(collection)
                lexical_results = [lexical_index.search(question, candidate_count, metadata_filter)
                                   for question in questions]
        except Exception as exc:
            logger.warning("Planned keyword search failed (%s); using semantic candidates", type(exc).__name__)
            lexical_failed = True
            lexical_results = [[] for _ in questions]

        results = []
        for index, question in enumerate(questions):
            dense = result_rows({
                "ids": [vector_results["ids"][index]],
                "documents": [vector_results["documents"][index]],
                "metadatas": [vector_results["metadatas"][index]],
                "distances": [vector_results.get("distances", [[] for _ in questions])[index]],
            })
            fused = reciprocal_rank_fusion(dense, lexical_results[index])
            # Link lists and glossary summaries crowded out instructions in the observed failure.
            def substantive(row: Dict) -> bool:
                metadata = row.get("metadata") or {}
                path = metadata.get("source_path", "").lower()
                heading = metadata.get("heading", "").lower()
                return (len(row.get("document", "").strip()) >= 120
                        and "related resources" not in heading
                        and not path.endswith(("key-concept-glossary.md", "learning-paths.md")))
            ranked = sorted(enumerate(fused), key=lambda item: (not substantive(item[1]), item[0]))
            selected, paths = [], set()
            for _, row in ranked:
                path = (row.get("metadata") or {}).get("source_path", row["id"])
                if path in paths:
                    continue
                selected.append(row)
                paths.add(path)
                if len(selected) == selected_count:
                    break
            if not selected:
                selected = fused[:selected_count]
            results.append(chroma_result(selected, {
                "strategy": "planned_hybrid", "candidate_count": len(fused),
                "fallbacks": ["keyword_search"] if lexical_failed else [],
            }))
        return results
    finally:
        client.close()


def unique_context_rows(documents: List[str], metadatas: List[Dict],
                        ids: Optional[List[str]] = None) -> List[tuple]:
    """Keep the highest-ranked copy of each nonempty passage."""
    rows, seen = [], set()
    for index, document in enumerate(documents):
        if not isinstance(document, str) or not document.strip():
            continue
        normalized = " ".join(document.split()).casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        metadata = metadatas[index] if index < len(metadatas) else {}
        identifier = ids[index] if ids and index < len(ids) else ""
        rows.append((identifier, document, metadata or {}))
    return rows


def expand_overview_sections(collection, result: Dict, *, deployment: str | None = None,
                             max_extra: int = 8) -> int:
    """Add actionable sections when a short page overview tops retrieval.

    Heading-based indexing can rank a generic introduction above the sections
    beneath it. Fetching those sections from the same pinned page needs no new
    embedding call and is only used after the first evidence check fails.
    """
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    ids = result.get("ids", [[]])[0]
    if not documents or not metadatas or not ids or max_extra < 1:
        return 0
    overview = metadatas[0] or {}
    heading = overview.get("heading", "")
    path = overview.get("source_path", "")
    if (len(documents[0].strip()) > 300 or not heading
            or heading != overview.get("title") or not path.endswith(".md")):
        return 0
    siblings = collection.get(
        where={"source_path": path}, limit=32,
        include=["documents", "metadatas"],
    )
    candidates = sorted(zip(siblings["ids"], siblings["documents"], siblings["metadatas"]),
                        key=lambda row: (row[2] or {}).get("heading", ""))
    seen = set(ids)
    added = 0
    distances = result.setdefault("distances", [[]])[0]
    for identifier, document, metadata in candidates:
        metadata = metadata or {}
        if (identifier in seen or not isinstance(document, str) or len(document.strip()) < 80
                or not metadata.get("heading", "").startswith(heading + " / ")
                or metadata.get("source_commit") != overview.get("source_commit")
                or (deployment and metadata.get("deployment") not in {deployment, "unspecified"})):
            continue
        ids.append(identifier)
        documents.append(document)
        metadatas.append(metadata)
        distances.append(None)
        seen.add(identifier)
        added += 1
        if added >= max_extra:
            break
    return added


def format_context(documents: List[str], metadatas: List[Dict],
                   ids: Optional[List[str]] = None) -> str:
    """Format ranked, deduplicated passages with citation labels."""
    rows = unique_context_rows(documents, metadatas, ids)
    if not rows:
        return ""

    context = []
    for i, (identifier, document, metadata) in enumerate(rows, 1):
        source = metadata.get("url") or metadata.get("source_path", "")
        heading = metadata.get("heading", "")
        context.append(
            f"===== SOURCE [{i}] =====\nTITLE: {metadata.get('title', '')}\nSOURCE: {source}"
            f"\nHEADING: {heading}\nCHUNK ID: {identifier or 'unavailable'}"
        )

        max_doc_len = 1800
        if len(document) > max_doc_len:
            logger.info("Retrieved chunk %s was truncated", identifier)
            document = document[:max_doc_len]

        context.append(document)

    return "\n".join(context)


def format_source_attributions(documents: List[str], metadatas: List[Dict],
                               ids: Optional[List[str]] = None,
                               include_chunk_ids: bool = True) -> List[str]:
    """Build the source legend shown beside numbered answer citations."""
    return [
        f"[{index}] [{metadata.get('title') or metadata.get('source_path', 'Unknown source')}]"
        f"({metadata.get('url', '')})"
        + (f" (chunk {identifier or 'unavailable'})" if include_chunk_ids else "")
        for index, (identifier, _, metadata) in enumerate(
            unique_context_rows(documents, metadatas, ids), 1
        )
    ]

def clean_data(text: str):
    return text.replace("_", " ").capitalize()
