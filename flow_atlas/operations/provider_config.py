"""Shared runtime settings for OpenAI-compatible clients."""

import os
import contextvars
import functools
import time
from collections.abc import Iterator

_chat_deadline = contextvars.ContextVar("chat_deadline", default=None)


def chat_time_budget(seconds):
    """Share a soft deadline across chat attempts inside a workflow."""
    def decorate(function):
        @functools.wraps(function)
        def bounded(*args, **kwargs):
            token = _chat_deadline.set(time.monotonic() + seconds)
            try:
                return function(*args, **kwargs)
            finally:
                _chat_deadline.reset(token)
        return bounded
    return decorate


def client_options() -> dict:
    """Return the same bounded transport settings for every runtime model call."""
    return {
        "base_url": os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        "timeout": 30.0,
        "max_retries": 1,
    }


def fallback_providers() -> Iterator[dict]:
    """Read an ordered, bounded list of explicitly configured chat providers."""
    import json
    from urllib.parse import urlparse

    providers = json.loads(os.getenv("CHAT_FALLBACK_PROVIDERS", "[]"))
    if not isinstance(providers, list) or len(providers) > 2:
        raise ValueError("Configure at most two chat fallback providers")
    for provider in providers:
        if not isinstance(provider, dict) or set(provider) != {"name", "base_url", "model", "api_key_env"}:
            raise ValueError("Each fallback needs name, base_url, model, and api_key_env")
        if any(not isinstance(value, str) or not value.strip() for value in provider.values()):
            raise ValueError("Fallback settings must be nonempty strings")
        url = urlparse(provider["base_url"])
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Fallback URLs must use HTTPS without credentials or query strings")
        if not os.getenv(provider["api_key_env"]):
            raise ValueError("A configured fallback API key is missing")
        yield provider


def chat_call(client, purpose: str, method: str, **kwargs):
    """Try configured chat providers on transport, rate limit, or server failures."""
    from openai import OpenAI, APIConnectionError, APIStatusError
    from flow_atlas.operations import observability

    primary = "custom" if client_options()["base_url"].rstrip("/") != "https://api.openai.com/v1" else "openai"
    def candidates():
        yield primary, None
        for item in fallback_providers():
            yield item["name"], item

    last_error = None
    for name, settings in candidates():
        selected = client
        options = dict(kwargs)
        deadline = _chat_deadline.get()
        remaining = deadline - time.monotonic() if deadline is not None else 30.0
        if remaining <= 0:
            raise TimeoutError("Chat workflow time budget exceeded")
        if deadline is not None:
            options["timeout"] = min(30.0, remaining)
        if settings is not None:
            selected = OpenAI(api_key=os.environ[settings["api_key_env"]],
                              base_url=settings["base_url"], timeout=min(30.0, remaining), max_retries=0)
            options["model"] = settings["model"]
            if name == "openai" and settings["base_url"].rstrip("/") != "https://api.openai.com/v1":
                name = "custom"
        try:
            response = observability.model_call(
                purpose, "chat", options["model"],
                lambda: getattr(selected.chat.completions, method)(**options),
                provider=name,
            )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Chat workflow time budget exceeded")
            return response
        except (APIConnectionError, APIStatusError) as exc:
            retryable = isinstance(exc, APIConnectionError) or exc.status_code in {408, 429} or exc.status_code >= 500
            if not retryable:
                raise
            last_error = exc
        finally:
            if settings is not None:
                selected.close()

    raise last_error
