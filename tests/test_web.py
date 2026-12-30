from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import main


class TestWebInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(main.app)

    def test_root_and_status_endpoints(self) -> None:
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("Grounded", root.text)
        self.assertIn("sidebar", root.text)
        self.assertIn("chat-panel", root.text)
        self.assertIn("Developed by Ajay Saharavat", root.text)
        self.assertIn("mailto:ajaysharavat.miet@gmail.com", root.text)

        status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        body = status.json()
        self.assertIn("engine", body)
        self.assertIn("store", body)

    def test_invalid_ask_request(self) -> None:
        response = self.client.post("/api/ask", json={"question": "", "top_k": 5})
        self.assertEqual(response.status_code, 400)

    def test_top_k_limit(self) -> None:
        response = self.client.post("/api/ask", json={"question": "hello", "top_k": 21})
        self.assertEqual(response.status_code, 400)

    def test_delete_document_removes_file_and_reindexes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            docs_dir = Path(directory)
            document = docs_dir / "policy.md"
            document.write_text("Old policy", encoding="utf-8")
            engine = Mock()
            with patch("main.DOCS_DIR", docs_dir), patch("main.engine", engine):
                response = self.client.delete("/api/docs/policy.md")

            self.assertEqual(response.status_code, 200)
            self.assertFalse(document.exists())
            engine.reindex.assert_called_once_with()

    def test_delete_missing_document_returns_404(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch("main.DOCS_DIR", Path(directory)):
                response = self.client.delete("/api/docs/missing.md")

        self.assertEqual(response.status_code, 404)

    def test_delete_document_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            outside_document = root / "outside.md"
            outside_document.write_text("Keep this file", encoding="utf-8")
            with patch("main.DOCS_DIR", docs_dir):
                response = self.client.delete("/api/docs/..%2Foutside.md")
                self.assertEqual(response.status_code, 400)
                self.assertTrue(outside_document.exists())

    def test_view_pdf_serves_original_file_inline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            docs_dir = Path(directory)
            nested_dir = docs_dir / "reference"
            nested_dir.mkdir()
            document = nested_dir / "guide.pdf"
            content = b"%PDF-1.4\noriginal pdf bytes"
            document.write_bytes(content)
            with patch("main.DOCS_DIR", docs_dir):
                response = self.client.get("/api/pdf-view/reference/guide.pdf")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertIn("inline", response.headers["content-disposition"])
        self.assertEqual(response.content, content)


if __name__ == "__main__":
    unittest.main()
