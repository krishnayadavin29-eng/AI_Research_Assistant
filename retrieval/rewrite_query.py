"""Query rewriting: expand or reformulate a user query for better retrieval."""
from __future__ import annotations

import json
import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

import config

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a query expansion assistant for a scientific literature search engine.
Given a user question, output 3 alternative search queries that capture different aspects of the intent.
Respond with ONLY a JSON array of strings and nothing else.
Example: ["query 1", "query 2", "query 3"]"""


def rewrite_query(query: str) -> list[str]:
    """
    Generate alternative search queries using Gemini.

    Returns the original query plus up to 3 rewritten variants.
    """
    try:
        llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.5,
        )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]

        response = llm.invoke(messages)
        raw = response.text.strip()
        if raw.startswith("```") and raw.endswith("```"):
            raw = raw.split("\n", 1)[-1][:-3].strip()
        variants = json.loads(raw)
        if not isinstance(variants, list) or not all(isinstance(v, str) for v in variants):
            raise ValueError("Query variants must be a JSON array of strings")
        queries = [query]
        for variant in variants:
            variant = variant.strip()
            if variant and variant not in queries:
                queries.append(variant)
            if len(queries) == 4:
                break
        return queries

    except Exception as exc:
        logger.warning("Query rewriting failed (%s); using the original query.", type(exc).__name__)
        # Graceful fallback: return original query unchanged
        return [query]
