from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

import web_app


class TestWebInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(web_app.app)

    def test_root_and_status_endpoints(self) -> None:
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("Knowledge Chat", root.text)
        self.assertIn("sidebar", root.text)
        self.assertIn("chat-panel", root.text)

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


if __name__ == "__main__":
    unittest.main()
