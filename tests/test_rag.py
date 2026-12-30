from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from rag.engine import RAGEngine
from rag.loader import DocumentChunk, load_documents
from rag.store import LocalVectorStore, PineconeVectorStore


class TestLoader(unittest.TestCase):
    def test_loads_markdown_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "guide.md").write_text("# Guide\n\nRefund within 30 days.", encoding="utf-8")
            (root / "policy.json").write_text(
                json.dumps({"refund": "30 days"}),
                encoding="utf-8",
            )
            chunks = load_documents(root)
            sources = {chunk.source for chunk in chunks}
            self.assertIn("guide.md", sources)
            self.assertIn("policy.json", sources)

    def test_invalid_json_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.json").write_text("{bad", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_documents(root)


class TestStoreAndEngine(unittest.TestCase):
    def test_local_store_retrieves_relevant_chunk(self) -> None:
        with patch.dict("os.environ", {"VECTOR_STORE": "numpy"}):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "docs").mkdir()
                (root / "docs" / "policy.md").write_text(
                    "# Refund policy\n\nRefund requests must be submitted within 30 days.",
                    encoding="utf-8",
                )
                engine = RAGEngine(
                    docs_dir=str(root / "docs"),
                    index_dir=str(root / "index"),
                )
                engine.reindex()
                result = engine.ask("What is the refund period?", top_k=1)
                self.assertTrue(result["sources"])
                self.assertIn("30 days", result["sources"][0]["text"])

    def test_question_and_top_k_validation(self) -> None:
        with patch.dict("os.environ", {"VECTOR_STORE": "numpy"}):
            with tempfile.TemporaryDirectory() as directory:
                engine = RAGEngine(docs_dir=directory, index_dir=str(Path(directory) / "index"))
                with self.assertRaises(ValueError):
                    engine.ask(" ")
                with self.assertRaises(ValueError):
                    engine.ask("valid", top_k=21)

    def test_pinecone_document_index_reindexes_and_searches(self) -> None:
        client = Mock()
        client.list_indexes.return_value = [SimpleNamespace(name="rag-index")]
        client.describe_index.return_value = SimpleNamespace(
            schema=SimpleNamespace(
                fields={
                    "title": SimpleNamespace(embed=None),
                    "chunk_text": SimpleNamespace(embed=object()),
                }
            )
        )
        index = Mock()
        client.index.return_value = index
        class MissingNamespaceError(Exception):
            pass

        index.documents.delete.side_effect = MissingNamespaceError("namespace not found")
        document_data = {
            "source": "guide.md",
            "record_label": "guide.md",
            "content_hash": "abc123",
            "chunk_text": "The refund period is 30 days.",
        }
        match = Mock()
        match.get.side_effect = lambda key, default=None: document_data.get(key, default)
        match.score = 0.9
        index.documents.search.return_value = SimpleNamespace(matches=[match])
        pinecone_module = ModuleType("pinecone")
        pinecone_module.Pinecone = Mock(return_value=client)
        pinecone_module.__path__ = []
        exceptions_module = ModuleType("pinecone.exceptions")
        exceptions_module.NotFoundException = MissingNamespaceError
        chunk = DocumentChunk(
            source="guide.md",
            record_label="guide.md",
            text="The refund period is 30 days.",
            content_hash="abc123",
            metadata={},
        )

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.dict(
                    sys.modules,
                    {
                        "pinecone": pinecone_module,
                        "pinecone.exceptions": exceptions_module,
                    },
                ),
                patch.dict("os.environ", {"PINECONE_API_KEY": "test-key"}),
            ):
                store = PineconeVectorStore(directory, index_name="rag-index")
                result = store.reindex([chunk])
                matches = store.search("refund period", top_k=1)

        self.assertEqual(result["indexed"], 1)
        index.documents.delete.assert_called_once_with(
            namespace="__default__",
            delete_all=True,
        )
        upserted = index.documents.upsert.call_args.kwargs
        self.assertEqual(upserted["namespace"], "__default__")
        self.assertEqual(upserted["documents"][0]["chunk_text"], chunk.text)
        self.assertEqual(matches[0].chunk, chunk)
        self.assertEqual(matches[0].score, 0.9)


if __name__ == "__main__":
    unittest.main()
