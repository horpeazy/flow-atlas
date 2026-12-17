from flow_atlas.assistant.contracts import answer_outcome
from flow_atlas.retrieval.source_policy import validate_sources


def test_outcome_has_consistent_empty_retrieval_shape():
    outcome = answer_outcome("direct", "Hello")
    assert outcome["retrieved_ids"] == []
    assert outcome["retrieval_result"]["metadatas"] == [[]]
    assert outcome["retrieval_retries"] == 0


def test_source_policy_checks_url_and_active_revision():
    valid = {"metadatas": [[{
        "source_commit": "abc", "source_path": "docs/webhook.md",
        "url": "https://github.com/n8n-io/n8n-docs/blob/abc/docs/webhook.md",
    }]]}
    validate_sources(valid, "abc")
    for changed in ({"url": "https://example.com/docs/webhook.md"},
                    {"source_commit": "other"}, {"source_path": "private.md"}):
        invalid = {"metadatas": [[{**valid["metadatas"][0][0], **changed}]]}
        try:
            validate_sources(invalid, "abc")
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid source was accepted")
