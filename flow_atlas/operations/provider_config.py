"""Shared runtime settings for OpenAI-compatible clients."""

import os


def client_options() -> dict:
    """Return the same bounded transport settings for every runtime model call."""
    return {
        "base_url": os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        "timeout": 30.0,
        "max_retries": 1,
    }
