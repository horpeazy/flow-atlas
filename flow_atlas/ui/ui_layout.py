"""Presentation for the local n8n documentation assistant."""

from html import escape
from pathlib import Path

import streamlit as st


_CSS = Path(__file__).parent / "assets" / "app.css"


def render_header(manifest: dict) -> None:
    """Show compact product identity and source provenance."""
    st.markdown(f"<style>{_CSS.read_text()}</style>", unsafe_allow_html=True)
    commit = escape(str(manifest["source_commit"]), quote=True)
    st.markdown(
        '<header class="atlas-header">'
        '<div class="atlas-heading"><h1>Flow Atlas</h1>'
        '<p>Documentation-backed answers for n8n workflows and integrations.</p></div>'
        '<nav class="atlas-links" aria-label="Documentation sources">'
        f'<a href="https://github.com/n8n-io/n8n-docs/tree/{commit}/docs" target="_blank" '
        'rel="noopener noreferrer">Documentation</a>'
        f'<a href="https://github.com/n8n-io/n8n-docs/blob/{commit}/LICENSE.md" target="_blank" '
        'rel="noopener noreferrer">License</a>'
        '</nav></header>',
        unsafe_allow_html=True,
    )


def render_suggestions() -> None:
    st.markdown('<p class="atlas-suggestion-label">Try a question</p>', unsafe_allow_html=True)


def render_workflow_trace(events: list[dict]) -> None:
    """Show completed operations without exposing prompts or retrieved passages."""
    if not events:
        return
    with st.expander("View workflow trace"):
        for event in events:
            label = event["step"].replace("_", " ").capitalize()
            details = [event["status"]]
            if event.get("route"):
                details.append(event["route"])
            if "attempt" in event:
                details.append(f"attempt {event['attempt']}")
            if "provider" in event:
                details.extend([event["provider"], event["model"]])
            if "duration_ms" in event:
                details.append(f"{event['duration_ms'] / 1000:.2f} s")
            if "retrieved_count" in event:
                details.append(f"{event['retrieved_count']} passages")
                details.append(f"{event['retrieval_retries']} retrieval retries")
                details.append(f"{event['generation_retries']} generation retries")
            st.text(label + " · " + " · ".join(details))
