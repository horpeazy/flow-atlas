"""Automatic chat history stored in the visitor's browser, never in SQLite."""

import re
import math
import uuid
from pathlib import Path

import streamlit as st


_HTML = '<div id="flow-atlas-history"></div>'
_CSS = """
#flow-atlas-history { color: #202624; font: inherit; padding: .15rem 0; }
#flow-atlas-history button { font: inherit; cursor: pointer; }
#flow-atlas-history button:focus-visible { outline: 2px solid #38483e; outline-offset: 2px; }
.history-brand { font-size: .88rem; font-weight: 700; letter-spacing: -.025em;
  padding: .3rem .55rem .85rem; }
.history-new { display: block; width: 100%; border: 0; border-radius: 7px;
  background: transparent; color: #202624; text-align: left; padding: .58rem .6rem;
  font-size: .86rem; font-weight: 550; }
.history-new:hover, .history-chat:hover, .history-row-more:hover,
.history-more:hover, .history-option:hover { background: #e9eeea; }
.history-section { display: flex; justify-content: space-between; align-items: center;
  padding: 1.35rem .4rem .35rem .55rem; }
.history-section-title { color: #69716d; font-size: .72rem; font-weight: 650;
  letter-spacing: .045em; margin: 0; text-transform: uppercase; }
.history-more, .history-row-more { border: 0; border-radius: 6px; background: transparent;
  color: #69716d; width: 1.75rem; height: 1.75rem; line-height: 1; font-size: 1.1rem; }
.history-list { display: grid; grid-template-columns: minmax(0, 1fr); gap: .1rem; width: 100%; }
.history-entry { min-width: 0; }
.history-row { display: flex; align-items: center; min-width: 0; width: 100%;
  overflow: hidden; border-radius: 7px; }
.history-row.active { background: #e9eeea; }
.history-chat { flex: 1; min-width: 0; border: 0; border-radius: 7px; background: transparent;
  color: #202624; text-align: left; padding: .54rem .6rem; font-size: .83rem;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.history-row-more { flex: none; margin-right: .2rem; opacity: 0; }
.history-row:hover .history-row-more, .history-row:focus-within .history-row-more,
.history-row.active .history-row-more { opacity: 1; }
.history-options { background: #fff; border: 1px solid #e0e6e1; border-radius: 8px;
  padding: .25rem; margin: .15rem .15rem .4rem; box-shadow: 0 5px 16px rgb(32 38 36 / 7%); }
.history-option { display: block; width: 100%; border: 0; border-radius: 5px;
  background: transparent; color: #202624; text-align: left; padding: .46rem .55rem;
  font-size: .8rem; }
.history-option.danger { color: #a13730; }
.history-rename { box-sizing: border-box; width: 100%; border: 1px solid #a7b2aa;
  border-radius: 5px; background: #fff; color: #202624; padding: .45rem .5rem;
  font: inherit; font-size: .8rem; }
.history-rename:focus-visible { outline: 2px solid #38483e; outline-offset: 1px; }
.history-confirm-text { color: #202624; font-size: .8rem; margin: .45rem .55rem; }
.history-empty, .history-privacy, .history-error { color: #69716d; font-size: .76rem;
  line-height: 1.4; margin: .55rem .55rem; }
.history-privacy { margin-top: 1.5rem; }
.history-error { color: #a13730; }
@media (hover: none) { .history-row-more { opacity: 1; } }
"""
_JS = (Path(__file__).parent / "assets" / "browser_history.js").read_text(encoding="utf-8")


def storage_messages(messages: list[dict]) -> list[dict]:
    """Pass only display data to the browser component when saving is enabled."""
    return [
        {
            "role": message["role"], "content": message["content"],
            "sources": message.get("sources") or [],
            **({"workflow_trace": message["workflow_trace"]} if message.get("workflow_trace") else {}),
        }
        for message in messages
        if message.get("role") in {"user", "assistant"}
    ]


def validate_saved_chat(chat: object) -> tuple[str, list[dict]] | None:
    """Treat localStorage data as untrusted when a visitor opens a saved chat."""
    if not isinstance(chat, dict):
        return None
    identifier = chat.get("id")
    messages = chat.get("messages")
    if (not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{32}", identifier)
            or not isinstance(messages, list) or not 1 <= len(messages) <= 100):
        return None
    clean = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
            return None
        content = message.get("content")
        sources = message.get("sources", [])
        if (not isinstance(content, str) or len(content) > 40000
                or not isinstance(sources, list) or len(sources) > 20
                or any(not isinstance(item, str) or len(item) > 1000 for item in sources)):
            return None
        events = message.get("workflow_trace", [])
        if not isinstance(events, list) or len(events) > 200:
            return None
        allowed = {"step", "status", "route", "provider", "model", "attempt", "duration_ms",
                   "retrieved_count", "retrieval_retries", "generation_retries"}
        for event in events:
            if (not isinstance(event, dict) or not set(event) <= allowed
                    or not all(isinstance(event.get(key), str) for key in ("step", "status"))
                    or any(not isinstance(value, (str, int, float)) or isinstance(value, bool)
                           or (isinstance(value, str) and len(value) > 200)
                           for value in event.values())):
                return None
            if any(key in event and not isinstance(event[key], (int, float))
                   for key in allowed - {"step", "status", "route", "provider", "model"}):
                return None
            if any(key in event and not isinstance(event[key], str) for key in ("provider", "model", "route")):
                return None
            if any(isinstance(value, (int, float)) and (value < 0 or value > 1e12 or not math.isfinite(value))
                   for value in event.values()):
                return None
            if "provider" in event and not isinstance(event.get("model"), str):
                return None
            if "retrieved_count" in event and not {"retrieval_retries", "generation_retries"} <= set(event):
                return None
        cleaned = {"role": message["role"], "content": content, "sources": sources}
        if events:
            cleaned["workflow_trace"] = events
        clean.append(cleaned)
    return identifier, clean


def render_sidebar() -> dict | None:
    """Render browser-only history and return one visitor action, if any."""
    current = {
        "id": st.session_state.chat_id,
        "messages": storage_messages(st.session_state.messages),
    }
    command = st.session_state.pop("history_command", None)
    component = st.components.v2.component(
        "flow_atlas_browser_history", html=_HTML, css=_CSS, js=_JS,
    )
    with st.sidebar:
        result = component(
            key="flow_atlas_history", data={"current": current, "command": command},
            on_action_change=lambda: None,
        )
    return result.action if isinstance(result.action, dict) else None


def apply_action(action: dict) -> bool:
    """Apply a sidebar event to the current session; caller reruns on True."""
    kind = action.get("kind")
    if kind == "new":
        st.session_state.messages = []
        st.session_state.chat_id = uuid.uuid4().hex
        st.session_state.session_id = uuid.uuid4().hex
        return True
    if kind == "open":
        saved = validate_saved_chat(action.get("chat"))
        if saved is None:
            st.sidebar.error("This saved chat could not be opened.")
            return False
        st.session_state.chat_id, st.session_state.messages = saved
        return True
    if kind == "delete":
        identifier = action.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{32}", identifier):
            return False
        if identifier == st.session_state.chat_id:
            st.session_state.messages = []
            st.session_state.chat_id = uuid.uuid4().hex
            st.session_state.session_id = uuid.uuid4().hex
        st.session_state.history_command = {"kind": "delete", "id": identifier}
        return True
    if kind == "clear":
        st.session_state.messages = []
        st.session_state.chat_id = uuid.uuid4().hex
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.history_command = {"kind": "clear"}
        return True
    return False
