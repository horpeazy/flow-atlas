FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    CHROMA_DIR=/data/chroma \
    RAG_OBSERVABILITY_DB=/data/runtime/observability.sqlite

WORKDIR /app
COPY requirements-prod.txt .
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt \
    && useradd --system --uid 10001 --create-home appuser \
    && mkdir -p /data/chroma /data/runtime \
    && chown -R appuser:appuser /app /data

COPY --chown=appuser:appuser chat.py browser_history.py ui_layout.py index_bootstrap.py rag_client.py rag_workflow.py \
    planned_workflow.py llm_client.py observability.py production_guard.py \
    retrieval_strategies.py embedding_model_config.py healthcheck.py ./
COPY --chown=appuser:appuser utils/ ./utils/
COPY --chown=appuser:appuser assets/ ./assets/
COPY --chown=appuser:appuser .streamlit/config.toml ./.streamlit/config.toml

USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python healthcheck.py

CMD ["streamlit", "run", "chat.py", "--server.headless=true", \
     "--server.address=0.0.0.0", "--server.port=8501"]
