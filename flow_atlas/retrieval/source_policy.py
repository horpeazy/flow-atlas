"""One provenance rule for every answer path."""


def validate_sources(result: dict, expected_commit: str | None = None) -> None:
    for metadata in result.get("metadatas", [[]])[0]:
        metadata = metadata or {}
        commit = metadata.get("source_commit", "")
        path = metadata.get("source_path", "")
        url = metadata.get("url", "")
        if (not isinstance(commit, str) or not commit
                or not isinstance(path, str) or not path.startswith("docs/")
                or url != f"https://github.com/n8n-io/n8n-docs/blob/{commit}/{path}"
                or (expected_commit is not None and commit != expected_commit)):
            raise ValueError("Retrieved source has no valid pinned n8n documentation URL")
