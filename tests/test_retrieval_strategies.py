import json
import unittest
from unittest.mock import Mock, patch

from flow_atlas.retrieval import rag_client
from flow_atlas.retrieval.retrieval_strategies import (
    LexicalIndex, reciprocal_rank_fusion, rerank_candidates, rewrite_query,
)


def row(identifier, document, mission="apollo_11"):
    return {"id": identifier, "document": document,
            "metadata": {"mission": mission}, "distance": None}


class RetrievalStrategiesTest(unittest.TestCase):
    def test_keyword_index_prefers_exact_mission_identifier_and_filters(self):
        index = LexicalIndex(
            ["apollo", "other", "challenger"],
            ["Saturn V AS-506 launched Apollo 11", "A generic mission summary",
             "Challenger STS-51L launch countdown"],
            [{"mission": "apollo_11"}, {"mission": "apollo_11"},
             {"mission": "challenger"}],
        )
        self.assertEqual(index.search("AS-506 launch", 2)[0]["id"], "apollo")
        self.assertEqual(
            [item["id"] for item in index.search("launch", 2, {"mission": "challenger"})],
            ["challenger"],
        )

    def test_fusion_deduplicates_and_rewards_both_rankings(self):
        vector = [row("a", "first"), row("b", "second")]
        lexical = [row("b", "second"), row("c", "third")]
        self.assertEqual(
            [item["id"] for item in reciprocal_rank_fusion(vector, lexical)],
            ["b", "a", "c"],
        )

    def test_rewrite_uses_history_and_preserves_empty_response_fallback(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            Mock(message=Mock(content="What happened to Apollo 13's oxygen tank?"))
        ]
        query = rewrite_query(client, "What happened to it?", [
            {"role": "user", "content": "Tell me about Apollo 13's oxygen tank"},
        ])
        self.assertIn("Apollo 13", query)
        self.assertIn("Apollo 13", client.chat.completions.create.call_args.kwargs["messages"][1]["content"])
        client.chat.completions.create.return_value.choices[0].message.content = ""
        self.assertEqual(rewrite_query(client, "Original question"), "Original question")

    def test_cross_encoder_reranker_preserves_candidate_mapping(self):
        candidates = [row("a", "first"), row("b", "second")]
        model = Mock()
        model.rank.return_value = [{"corpus_id": 1, "score": 0.9},
                                   {"corpus_id": 0, "score": 0.1}]
        with patch("flow_atlas.retrieval.retrieval_strategies._reranker", model):
            ranked = rerank_candidates(Mock(), "Question", candidates)
        self.assertEqual([item["id"] for item in ranked], ["b", "a"])
        model.rank.assert_called_once()

    def test_hybrid_returns_aligned_chroma_columns_and_tracks_fallback(self):
        collection = Mock()
        collection.metadata = {"embedding_model": "text-embedding-3-small"}
        collection.query.return_value = {
            "ids": [["a", "b"]],
            "documents": [["semantic first", "shared text"]],
            "metadatas": [[{"mission": "apollo_11"}, {"mission": "apollo_11"}]],
            "distances": [[0.1, 0.2]],
        }
        embedding = Mock(data=[Mock(embedding=[0.1, 0.2])])
        with (
            patch("flow_atlas.retrieval.rag_client.OpenAI") as openai,
            patch("flow_atlas.retrieval.rag_client.rewrite_query") as rewrite,
            patch("flow_atlas.retrieval.rag_client.lexical_index_for") as lexical,
            patch("flow_atlas.retrieval.rag_client.rerank_candidates") as rerank,
        ):
            openai.return_value.embeddings.create.return_value = embedding
            lexical.return_value.search.return_value = [row("b", "shared text"), row("c", "exact text")]
            result = rag_client.retrieve_documents(
                collection, "original", n_results=2, api_key="key", strategy="hybrid"
            )
        self.assertEqual(result["ids"][0], ["b", "a"])
        self.assertEqual(result["documents"][0], ["shared text", "semantic first"])
        self.assertEqual(result["metadatas"][0][0]["mission"], "apollo_11")
        self.assertEqual(result["retrieval_info"]["fallbacks"], [])
        self.assertEqual(result["retrieval_info"]["query_used"], "original")
        self.assertEqual(openai.return_value.embeddings.create.call_args.kwargs["input"], "original")
        rewrite.assert_not_called()
        rerank.assert_not_called()

    def test_rewrite_failure_uses_original_query(self):
        collection = Mock()
        collection.metadata = {"embedding_model": "text-embedding-3-small"}
        collection.query.return_value = {
            "ids": [["a"]], "documents": [["text"]], "metadatas": [[{}]]
        }
        with patch("flow_atlas.retrieval.rag_client.OpenAI") as openai, patch(
            "flow_atlas.retrieval.rag_client.rewrite_query", side_effect=RuntimeError("down")
        ):
            openai.return_value.embeddings.create.return_value.data = [
                Mock(embedding=[0.1, 0.2])
            ]
            result = rag_client.retrieve_documents(
                collection, "original", api_key="key", strategy="rewrite"
            )
        self.assertEqual(result["retrieval_info"]["query_used"], "original")
        self.assertEqual(result["retrieval_info"]["fallbacks"], ["query_rewrite"])

    def test_query_override_skips_rewrite_and_drives_both_searches(self):
        collection = Mock()
        collection.metadata = {"embedding_model": "text-embedding-3-small"}
        collection.query.return_value = {
            "ids": [["a"]], "documents": [["text"]], "metadatas": [[{}]]
        }
        with (
            patch("flow_atlas.retrieval.rag_client.OpenAI") as openai,
            patch("flow_atlas.retrieval.rag_client.rewrite_query") as rewrite,
            patch("flow_atlas.retrieval.rag_client.lexical_index_for") as lexical,
            patch("flow_atlas.retrieval.rag_client.rerank_candidates", side_effect=lambda _client, _q, rows: rows),
        ):
            openai.return_value.embeddings.create.return_value.data = [Mock(embedding=[0.1])]
            lexical.return_value.search.return_value = []
            result = rag_client.retrieve_documents(
                collection, "original", api_key="key", strategy="hybrid",
                query_override="alternate n8n terms",
            )
        rewrite.assert_not_called()
        self.assertEqual(result["retrieval_info"]["query_used"], "alternate n8n terms")
        self.assertEqual(openai.return_value.embeddings.create.call_args.kwargs["input"], "alternate n8n terms")
        self.assertEqual(lexical.return_value.search.call_args.args[0], "alternate n8n terms")


if __name__ == "__main__":
    unittest.main()
