from __future__ import annotations

import os
from typing import Protocol

from .loader import load_documents
from .store import LocalVectorStore, PineconeVectorStore, RetrievedChunk


class GenerationClient(Protocol):
    def generate(self, prompt: str) -> str: ...


class GeminiClient:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("google-genai is required for Gemini embeddings") from exc
        client = genai.Client(api_key=self.api_key)
        result = client.models.embed_content(
            model=os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004"),
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        return [item.values for item in result.embeddings]

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required")
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("google-genai is required for Gemini generation") from exc
        client = genai.Client(api_key=self.api_key)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )
        return (response.text or "").strip()


class RAGEngine:
    def __init__(
        self,
        *,
        docs_dir: str,
        index_dir: str,
        include_pdf: bool = False,
        api_key: str | None = None,
        generation_client: GenerationClient | None = None,
    ) -> None:
        self.docs_dir = docs_dir
        self.include_pdf = include_pdf
        gemini = GeminiClient(api_key)
        self.generation_client = generation_client or (gemini if api_key or os.getenv("GEMINI_API_KEY") else None)
        embedding_client = gemini if self.generation_client else None
        if os.getenv("VECTOR_STORE", "numpy").lower() == "pinecone":
            self.store = PineconeVectorStore(
                index_dir,
                index_name=os.getenv("PINECONE_INDEX", "rag-index"),
                embedding_client=embedding_client,
            )
            self.store_name = "pinecone"
        else:
            self.store = LocalVectorStore(index_dir, embedding_client=embedding_client)
            self.store_name = "numpy"
        self.engine_name = "native-gemini" if self.generation_client else "offline"

    def reindex(self) -> dict[str, int]:
        chunks = load_documents(self.docs_dir, include_pdf=self.include_pdf)
        return self.store.reindex(chunks)

    def ask(self, question: str, top_k: int = 5) -> dict[str, object]:
        question = question.strip()
        if not question:
            raise ValueError("Question is required")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be from 1 to 20")

        retrieved = self.store.search(question, top_k)
        if not retrieved:
            return {
                "answer": "I could not find any indexed context to answer this question.",
                "sources": [],
            }

        context = "\n\n".join(
            f"[{index}] {item.chunk.record_label}\n{item.chunk.text}"
            for index, item in enumerate(retrieved, start=1)
        )
        if self.generation_client is None:
            return {
                "answer": "Indexed context found, but no Gemini API key is configured. "
                "Set GEMINI_API_KEY to generate an answer. "
                "Relevant sources are listed below.",
                "sources": [
                    {
                        "source": item.chunk.source,
                        "record": item.chunk.record_label,
                        "text": item.chunk.text,
                        "score": item.score,
                    }
                    for item in retrieved
                ],
            }

        prompt = (
            "Answer the question using only the retrieved context below. "
            "Cite evidence with bracket citations such as [1]. "
            "If the context is insufficient, say so and do not invent facts.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        answer = self.generation_client.generate(prompt)
        return {
            "answer": answer,
            "sources": [
                {
                    "source": item.chunk.source,
                    "record": item.chunk.record_label,
                    "text": item.chunk.text,
                    "score": item.score,
                }
                for item in retrieved
            ],
        }

    def status(self) -> dict[str, object]:
        return {
            "engine": self.engine_name,
            "store": self.store_name,
            "documents": len(self.store.chunks),
            "pdf_enabled": self.include_pdf,
        }


def create_engine(**kwargs: object) -> RAGEngine:
    return RAGEngine(**kwargs)
