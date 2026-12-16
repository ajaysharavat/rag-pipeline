from __future__ import annotations

import os

from .engine import RAGEngine


class LangChainRAGEngine(RAGEngine):
    """Optional LCEL-compatible wrapper that falls back to the native engine."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.engine_name = "langchain"
