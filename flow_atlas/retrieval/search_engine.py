"""Shared embedding and vector search mechanics for retrieval paths."""

from flow_atlas.operations import observability


def embed_queries(client, model: str, queries: str | list[str], *, stage: str, operation: str):
    with observability.stage(stage):
        return observability.model_call(
            operation, "embedding", model,
            lambda: client.embeddings.create(model=model, input=queries),
        )


def vector_search(collection, vectors, count: int, metadata_filter, *, stage: str):
    arguments = {"query_embeddings": vectors, "n_results": count}
    if metadata_filter:
        arguments["where"] = metadata_filter
    with observability.stage(stage):
        return collection.query(**arguments)
