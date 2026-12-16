"""Planned retrieval should batch provider work and favor useful source pages."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

from flow_atlas.retrieval import rag_client


def _row(identifier: str, path: str, text: str) -> dict:
    return {"id": identifier, "document": text,
            "metadata": {"source_path": path, "heading": "Instructions"}, "distance": None}


def test_planned_retrieval_batches_embeddings_and_diversifies_pages():
    collection = Mock(metadata={"embedding_model": "text-embedding-3-small"})
    collection.query.return_value = {
        "ids": [["glossary", "agent", "agent-2", "crm"]],
        "documents": [["Related resources", "Build an agent with a model and tools. " * 5,
                       "Connect the agent to a chat trigger. " * 5,
                       "Create and update CRM contacts. " * 5]],
        "metadatas": [[
            {"source_path": "docs/get-started/key-concept-glossary.md", "heading": "Related resources"},
            {"source_path": "docs/build/build-and-manage-agents/README.md", "heading": "Build agent"},
            {"source_path": "docs/build/build-and-manage-agents/README.md", "heading": "Connect agent"},
            {"source_path": "docs/integrations/builtin/app-nodes/crm.md", "heading": "Operations"},
        ]],
        "distances": [[0.1, 0.2, 0.3, 0.4]],
    }
    client = Mock()
    client.embeddings.create.return_value.data = [SimpleNamespace(index=0, embedding=[0.1, 0.2])]
    lexical = Mock()
    lexical.search.return_value = []
    with (patch("flow_atlas.retrieval.rag_client.OpenAI", return_value=client),
          patch("flow_atlas.retrieval.rag_client.lexical_index_for", return_value=lexical)):
        results = rag_client.retrieve_plan_candidates(
            collection, ["How can an agent update CRM contacts?"], api_key="key",
            selected_count=2,
        )
    client.embeddings.create.assert_called_once()
    assert client.embeddings.create.call_args.kwargs["input"] == ["How can an agent update CRM contacts?"]
    assert collection.query.call_args.kwargs["query_embeddings"] == [[0.1, 0.2]]
    assert results[0]["ids"][0] == ["agent", "crm"]
    client.close.assert_called_once()
