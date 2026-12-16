#!/usr/bin/env python3
"""Read-only n8n documentation assistant."""

import os
import random
import re
import sqlite3
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from flow_atlas.operations import observability
from flow_atlas.operations import production_guard
from flow_atlas.operations import index_bootstrap
from flow_atlas.retrieval import rag_client
from flow_atlas.assistant import rag_workflow
from flow_atlas.ui import browser_history, ui_layout
from flow_atlas.utils.logger import logger

st.set_page_config(page_title="Flow Atlas · n8n docs", page_icon="🧭", layout="centered")

DEFAULT_TOP_K = 3
DEFAULT_STRATEGY = "semantic"
SUGGESTED_QUESTIONS = (
    "How do I set up queue mode?",
    "When should I use the Code node?",
    "How do I troubleshoot a webhook?",
    "Which environment variable enables queue execution mode in n8n?",
    "Where do I switch between the Webhook node test and production URLs?",
    "How do I return a response with the Respond to Webhook node?",
    "How can I debug a failed production execution in the editor?",
    "Where do I enable pagination in the HTTP Request node?",
    "What does the Error Workflow setting do?",
)
VISIBLE_SUGGESTIONS = 3
TYPING_INDICATOR = """
<style>
@keyframes typing-pulse {
  0%, 60%, 100% { transform: translateY(0); opacity: .4; }
  30% { transform: translateY(-5px); opacity: 1; }
}
.typing-indicator { display: inline-flex; align-items: center; gap: 6px; padding: 10px 4px; }
.typing-indicator span {
  width: 7px; height: 7px; border-radius: 50%; background: currentColor;
  animation: typing-pulse 1.2s ease-in-out infinite;
}
.typing-indicator span:nth-child(2) { animation-delay: .15s; }
.typing-indicator span:nth-child(3) { animation-delay: .3s; }
@media (prefers-reduced-motion: reduce) {
  .typing-indicator span { animation: none; opacity: .7; }
}
</style>
<div class="typing-indicator" role="status" aria-label="Assistant is responding">
  <span></span><span></span><span></span>
</div>
"""


def verified_answer_chunks(answer: str):
    """Yield a checked answer in readable pieces without changing its Markdown."""
    pieces = re.findall(r"\s+|\S+", answer)
    if not pieces:
        yield answer
        return
    for offset in range(0, len(pieces), 12):
        yield "".join(pieces[offset:offset + 12])


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = uuid.uuid4().hex
    if "suggested_questions" not in st.session_state:
        st.session_state.suggested_questions = tuple(random.sample(
            SUGGESTED_QUESTIONS, VISIBLE_SUGGESTIONS,
        ))

    try:
        limits = production_guard.load_limits()
    except production_guard.ProductionConfigError as exc:
        logger.error("Production configuration rejected: %s", exc)
        st.error("The service is not configured yet.")
        st.stop()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY is not configured. Add it to .env before starting the app.")
        st.stop()

    chroma_dir = os.getenv("CHROMA_DIR", "./chroma_db_n8n")
    try:
        if os.getenv("APP_ENV") == "community_cloud":
            with st.spinner("Preparing the documentation index..."):
                index_bootstrap.install_index(Path(chroma_dir), Path("deploy/index-artifact.json"))
        manifest = rag_client.active_index(chroma_dir)
        collection = rag_client.initialize_rag_system(chroma_dir, manifest["collection"])
        if limits is not None:
            rag_client.validate_active_index(manifest, collection)
    except Exception as exc:
        logger.exception("Could not open documentation index")
        st.error("The documentation index is unavailable. Please try again later.")
        st.stop()

    action = browser_history.render_sidebar()
    if action and browser_history.apply_action(action):
        st.rerun()

    ui_layout.render_header(manifest)

    if not st.session_state.messages:
        ui_layout.render_suggestions()
        with st.container(horizontal=True):
            for index, question in enumerate(st.session_state.suggested_questions):
                if st.button(question, key=f"suggestion_{index}"):
                    st.session_state.pending_prompt = question

    for message in st.session_state.messages:
        avatar = ":material/person:" if message["role"] == "user" else ":material/support_agent:"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander(f"View sources · {len(message['sources'])}"):
                    for source in message["sources"]:
                        st.markdown(source)
            if message["role"] == "assistant" and message.get("request_id"):
                rating = st.feedback("thumbs", key=f"feedback_{message['request_id']}")
                if rating is not None:
                    label = "positive" if rating == 1 else "negative"
                    if message.get("feedback") != label:
                        try:
                            observability.record_feedback(message["request_id"], label)
                            message["feedback"] = label
                        except Exception as exc:
                            logger.error("Could not save feedback: %s", type(exc).__name__)

    typed_prompt = st.chat_input("Ask an n8n question...")
    selected_prompt = st.session_state.pop("pending_prompt", None)
    prompt = typed_prompt or selected_prompt
    if not prompt:
        return

    request_id = uuid.uuid4().hex
    model = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
    if limits is not None and model not in observability.PRICES:
        logger.error("Production model has no cost estimate")
        st.error("The service is not configured yet.")
        return
    if len(prompt) > 2000:
        with observability.Trace(request_id=request_id, question_chars=len(prompt), model=model) as trace:
            trace.finish(status="validation_rejected")
        st.error("Please keep the question under 2000 characters.")
        return
    admitted = False
    try:
        if limits is not None:
            client_key = (production_guard.session_fingerprint(st.session_state.session_id)
                          if os.getenv("APP_ENV") == "community_cloud"
                          else production_guard.client_fingerprint(st.context.headers))
            production_guard.admit_request(observability.DB_PATH, request_id, limits,
                                           client_key)
            admitted = True
        with observability.Trace(
            request_id=request_id, session_id=st.session_state.session_id,
            question_chars=len(prompt), strategy=DEFAULT_STRATEGY, deployment=None,
            collection=manifest["collection"], source_commit=manifest["source_commit"],
            model=model,
        ) as trace:
            history = st.session_state.messages.copy()
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(prompt)
            with st.chat_message("assistant", avatar=":material/support_agent:"):
                progress = st.empty()
                progress.markdown(TYPING_INDICATOR, unsafe_allow_html=True)
                try:
                    outcome = rag_workflow.answer_question(
                        collection, prompt, api_key, n_results=DEFAULT_TOP_K,
                        conversation_history=history,
                        model=model,
                        strategy=DEFAULT_STRATEGY,
                    )
                finally:
                    progress.empty()
                response = outcome["answer"]
                result = outcome["retrieval_result"]
                sources = outcome.get("source_attributions") or (
                    rag_client.format_source_attributions(
                        result["documents"][0], result["metadatas"][0], result["ids"][0],
                        include_chunk_ids=False,
                    ) if outcome["status"] in {"answered", "planned_answer", "partial_plan"} else []
                )
                st.write_stream(verified_answer_chunks(response))
                if sources:
                    with st.expander(f"View sources · {len(sources)}"):
                        for source in sources:
                            st.markdown(source)
            trace.finish(
                status=outcome["status"], answer_chars=len(response),
                retrieval_retries=outcome["retrieval_retries"],
                generation_retries=outcome["generation_retries"],
                retrieved_count=len(outcome["retrieved_ids"]),
                citation_count=len(re.findall(r"\[\d+\]", response)),
                fallbacks=result.get("retrieval_info", {}).get("fallbacks", []),
            )
            if os.getenv("RAG_EVAL_CAPTURE") == "1":
                try:
                    from flow_atlas.evaluation import evaluation_pipeline
                    evaluation_pipeline.record_interaction(
                        Path(os.getenv("RAG_EVAL_LOG", "evaluation/interactions.jsonl")),
                        question=prompt, answer=response,
                        retrieved_ids=outcome["retrieved_ids"],
                        retrieved_contexts=result["documents"][0],
                        collection=manifest["collection"], model=model,
                        retrieval_strategy=result.get("retrieval_info", {}).get(
                            "strategy", DEFAULT_STRATEGY), workflow_status=outcome["status"],
                        retrieval_retries=outcome["retrieval_retries"],
                        generation_retries=outcome["generation_retries"],
                        duration_ms=round((time.monotonic() - trace.started) * 1000),
                        fallbacks=result.get("retrieval_info", {}).get("fallbacks", []),
                        request_id=request_id,
                    )
                except OSError as exc:
                    logger.error("Could not save interaction metadata: %s", type(exc).__name__)
    except production_guard.AdmissionDenied as exc:
        with observability.Trace(request_id=request_id, question_chars=len(prompt), model=model) as trace:
            trace.finish(status=exc.status)
        st.warning(exc.message)
        return
    except Exception as exc:
        logger.error("Support answer failed: %s (request %s)", type(exc).__name__, request_id)
        st.error(f"Could not verify an answer right now. Please try again. Reference: {request_id[:8]}")
        return
    finally:
        if admitted:
            try:
                production_guard.release_request(observability.DB_PATH, request_id)
            except (OSError, sqlite3.Error) as exc:
                logger.error("Could not release request admission: %s", type(exc).__name__)
    st.session_state.messages.append({"role": "assistant", "content": response,
                                      "sources": sources, "request_id": request_id})
    st.rerun()


if __name__ == "__main__":
    main()
