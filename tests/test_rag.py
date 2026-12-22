from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.engine import RAGEngine
from rag.loader import load_documents
from rag.store import LocalVectorStore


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


if __name__ == "__main__":
    unittest.main()
