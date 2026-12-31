"""Embedding model wrapper using Google Gemini."""
from __future__ import annotations

from langchain_google_genai import GoogleGenerativeAIEmbeddings

import config


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """Create a Gemini embedding client for the current configuration."""
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
    )
