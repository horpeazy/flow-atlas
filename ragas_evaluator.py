"""Reference-free evaluation of a single RAG response."""

import asyncio
import os
from typing import Dict, List, Optional, Union

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

try:
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextRelevance, Faithfulness
except ImportError as exc:
    RAGAS_AVAILABLE = False
    _RAGAS_IMPORT_ERROR = exc
else:
    RAGAS_AVAILABLE = True
    _RAGAS_IMPORT_ERROR = None


def evaluate_response_quality(
    question: str,
    answer: str,
    contexts: List[str],
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Union[float, str]]:
    """Score retrieval relevance, answer relevance, and grounding."""
    if not RAGAS_AVAILABLE:
        return {"error": f"RAGAS not available: {_RAGAS_IMPORT_ERROR}"}
    if not isinstance(question, str) or not question.strip():
        return {"error": "A nonempty question is required for evaluation"}
    if not isinstance(answer, str) or not answer.strip():
        return {"error": "A nonempty answer is required for evaluation"}
    if not isinstance(contexts, list) or not contexts or not all(
        isinstance(context, str) and context.strip() for context in contexts
    ):
        return {"error": "A list of nonempty retrieved contexts is required for evaluation"}

    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        return {"error": "OpenAI API key is required for evaluation"}

    url = base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    try:
        return asyncio.run(_score_response_quality(question, answer, contexts, key, url))
    except Exception as exc:
        return {"error": f"Evaluation failed ({type(exc).__name__}): {str(exc)[:200]}"}


async def _score_response_quality(
    question: str, answer: str, contexts: List[str], key: str, url: str
) -> Dict[str, float]:
    client = AsyncOpenAI(api_key=key, base_url=url)
    try:
        llm = llm_factory("gpt-4.1-mini", client=client)
        embeddings = embedding_factory(
            "openai", model="text-embedding-3-small", client=client
        )
        return {
            "context_relevance": (await ContextRelevance(llm=llm).ascore(
                user_input=question,
                retrieved_contexts=contexts,
            )).value,
            "answer_relevancy": (await AnswerRelevancy(
                llm=llm, embeddings=embeddings
            ).ascore(
                user_input=question,
                response=answer,
            )).value,
            "faithfulness": (await Faithfulness(llm=llm).ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            )).value,
        }
    finally:
        await client.close()
