from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .loader import DocumentChunk

EMBEDDING_DIMENSION = 768


def deterministic_embedding(text: str, dimension: int = EMBEDDING_DIMENSION) -> np.ndarray:
    """Create a stable offline embedding for tests and demo use."""
    vector = np.zeros(dimension, dtype=np.float32)
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for offset in range(0, 32, 4):
            word = int.from_bytes(digest[offset : offset + 4], byteorder="little", signed=False)
            vector[word % dimension] += 1.0
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


class LocalVectorStore:
    def __init__(
        self,
        index_dir: str | Path,
        *,
        embedding_client=None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_client = embedding_client
        self.chunks: list[DocumentChunk] = []
        self.vectors: np.ndarray | None = None
        self._load()

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        if self.embedding_client is not None:
            vectors = self.embedding_client.embed(texts)
            return np.asarray(vectors, dtype=np.float32)
        return np.vstack([deterministic_embedding(text) for text in texts])

    def _load(self) -> None:
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        vectors_path = self.index_dir / "vectors.npy"
        if not vectors_path.exists():
            return
        self.chunks = [
            DocumentChunk(
                source=item["source"],
                record_label=item["record_label"],
                text=item["text"],
                content_hash=item["content_hash"],
                metadata=item.get("metadata", {}),
            )
            for item in manifest
        ]
        self.vectors = np.load(vectors_path)

    def reindex(self, chunks: Sequence[DocumentChunk]) -> dict[str, int]:
        old_hashes = {chunk.content_hash for chunk in self.chunks}
        new_hashes = {chunk.content_hash for chunk in chunks}
        changed = [chunk for chunk in chunks if chunk.content_hash not in old_hashes]
        removed = len(old_hashes - new_hashes)

        if not chunks:
            self.chunks = []
            self.vectors = None
            for path in (self.index_dir / "manifest.json", self.index_dir / "vectors.npy"):
                if path.exists():
                    path.unlink()
            return {"indexed": 0, "changed": 0, "removed": removed}

        vectors = self._embed([chunk.text for chunk in chunks])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
        self.chunks = list(chunks)
        self.vectors = vectors
        manifest = [
            {
                "source": chunk.source,
                "record_label": chunk.record_label,
                "text": chunk.text,
                "content_hash": chunk.content_hash,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]
        (self.index_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        np.save(self.index_dir / "vectors.npy", vectors)
        return {"indexed": len(chunks), "changed": len(changed), "removed": removed}

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if self.vectors is None or not self.chunks:
            return []
        query_vector = self._embed([query])[0].astype(np.float32)
        norm = float(np.linalg.norm(query_vector))
        if norm:
            query_vector /= norm
        scores = self.vectors @ query_vector
        count = min(max(top_k, 1), len(self.chunks))
        indices = np.argsort(scores)[::-1][:count]
        return [
            RetrievedChunk(chunk=self.chunks[int(index)], score=float(scores[int(index)]))
            for index in indices
        ]


class PineconeVectorStore(LocalVectorStore):
    def __init__(
        self,
        index_dir: str | Path,
        *,
        index_name: str,
        embedding_client=None,
    ) -> None:
        super().__init__(index_dir, embedding_client=embedding_client)
        self.index_name = index_name
        try:
            from pinecone import Pinecone
        except ImportError as exc:
            raise RuntimeError("pinecone is required when VECTOR_STORE=pinecone") from exc
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY is required")
        self.client = Pinecone(api_key=api_key)
        if self.index_name not in [item.name for item in self.client.list_indexes()]:
            self.client.create_index(
                name=self.index_name,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec={"serverless": {"cloud": "aws", "region": os.getenv("PINECONE_REGION", "us-east-1")}},
                vector_type="dense",
            )
        self.index = self.client.index(self.index_name)
        schema = self.client.describe_index(self.index_name).schema
        self.document_fields = getattr(schema, "fields", {}) or {}
        self.document_index = any(
            name not in {"_values", "_sparse_values"} for name in self.document_fields
        )
        self.embedding_field = next(
            (
                name
                for name, field in self.document_fields.items()
                if getattr(field, "embed", None) is not None
            ),
            None,
        )
        if self.document_index and self.embedding_field is None:
            raise RuntimeError(
                "Pinecone document indexes must have a string field with integrated embeddings"
            )

    def _delete_all(self) -> None:
        from pinecone.exceptions import NotFoundException

        if self.document_index:
            try:
                self.index.documents.delete(namespace="__default__", delete_all=True)
            except NotFoundException:
                pass
            return

        try:
            self.index.delete(delete_all=True)
        except NotFoundException:
            pass

    def reindex(self, chunks: Sequence[DocumentChunk]) -> dict[str, int]:
        old_hashes = {chunk.content_hash for chunk in self.chunks}
        new_hashes = {chunk.content_hash for chunk in chunks}
        removed = len(old_hashes - new_hashes)
        if not chunks:
            self.chunks = []
            self._delete_all()
            manifest_path = self.index_dir / "manifest.json"
            if manifest_path.exists():
                manifest_path.unlink()
            return {"indexed": 0, "changed": 0, "removed": removed}

        self._delete_all()
        if self.document_index:
            embedding_field = self.embedding_field
            if embedding_field is None:
                raise RuntimeError("Pinecone document embedding field is unavailable")
            documents = []
            for position, chunk in enumerate(chunks):
                document = {
                    "_id": f"chunk-{position}-{chunk.content_hash[:12]}",
                    embedding_field: chunk.text,
                    "source": chunk.source,
                    "record_label": chunk.record_label,
                    "content_hash": chunk.content_hash,
                }
                if "title" in self.document_fields:
                    document["title"] = chunk.record_label
                documents.append(document)
            for offset in range(0, len(documents), 96):
                self.index.documents.upsert(
                    namespace="__default__",
                    documents=documents[offset : offset + 96],
                )
        else:
            vectors = self._embed([chunk.text for chunk in chunks])
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
            records = [
                {
                    "id": f"chunk-{position}-{chunk.content_hash[:12]}",
                    "values": vector.tolist(),
                    "metadata": {
                        "source": chunk.source,
                        "record": chunk.record_label,
                        "text": chunk.text,
                    },
                }
                for position, (chunk, vector) in enumerate(zip(chunks, vectors))
            ]
            for offset in range(0, len(records), 100):
                self.index.upsert(records[offset : offset + 100])
        manifest = [
            {
                "source": chunk.source,
                "record_label": chunk.record_label,
                "text": chunk.text,
                "content_hash": chunk.content_hash,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]
        (self.index_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.chunks = list(chunks)
        return {
            "indexed": len(chunks),
            "changed": len([chunk for chunk in chunks if chunk.content_hash not in old_hashes]),
            "removed": removed,
        }

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if self.document_index:
            embedding_field = self.embedding_field
            if embedding_field is None:
                raise RuntimeError("Pinecone document embedding field is unavailable")
            matches = self.index.documents.search(
                namespace="__default__",
                top_k=min(max(top_k, 1), 20),
                score_by=[
                    {
                        "type": "embed",
                        "fields": [embedding_field],
                        "query": query,
                    }
                ],
                include_fields=[
                    embedding_field,
                    "source",
                    "record_label",
                    "content_hash",
                ],
            ).matches
            results: list[RetrievedChunk] = []
            for match in matches:
                source = str(match.get("source", ""))
                record = str(match.get("record_label", source))
                text = str(match.get(embedding_field, ""))
                content_hash = str(match.get("content_hash", ""))
                matching_chunk = next(
                    (
                        chunk
                        for chunk in self.chunks
                        if chunk.content_hash == content_hash
                    ),
                    None,
                )
                if matching_chunk is None:
                    matching_chunk = DocumentChunk(
                        source=source,
                        record_label=record,
                        text=text,
                        content_hash=content_hash or hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        metadata={"source": source, "record": record},
                    )
                results.append(
                    RetrievedChunk(chunk=matching_chunk, score=float(match.score or 0))
                )
            return results

        query_vector = self._embed([query])[0].astype(np.float32)
        norm = float(np.linalg.norm(query_vector))
        if norm:
            query_vector /= norm
        matches = self.index.query(
            vector=query_vector.tolist(),
            top_k=min(max(top_k, 1), 20),
            include_metadata=True,
        ).matches
        results: list[RetrievedChunk] = []
        for match in matches:
            metadata = match.metadata or {}
            source = str(metadata.get("source", ""))
            record = str(metadata.get("record", source))
            text = str(metadata.get("text", ""))
            matching_chunk = next(
                (
                    chunk
                    for chunk in self.chunks
                    if chunk.source == source and chunk.record_label == record
                ),
                None,
            )
            if matching_chunk is None:
                matching_chunk = DocumentChunk(
                    source=source,
                    record_label=record,
                    text=text,
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    metadata={"source": source, "record": record},
                )
            results.append(RetrievedChunk(chunk=matching_chunk, score=float(match.score)))
        return results
