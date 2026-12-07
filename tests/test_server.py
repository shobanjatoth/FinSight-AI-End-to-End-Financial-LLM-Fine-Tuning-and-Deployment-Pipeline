"""Unit tests for FastAPI server authentication and endpoints."""
import os
import unittest
from fastapi.testclient import TestClient
from src.serve import app, init_model


class TestServerAuth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_model()

    def setUp(self):
        self.client = TestClient(app)
        self.valid_key = os.getenv("FINQA_API_KEY", "finqa-secret-key-prod")

    def test_health_endpoint_public(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["ready"])

    def test_predict_unauthorized(self):
        payload = {"question": "What is the EBITDA margin?"}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 401)
        self.assertIn("Invalid or missing API Key", response.json()["detail"])

    def test_predict_authorized_header(self):
        payload = {"question": "Calculate the WACC with 60% equity at 10% and 40% debt at 5%."}
        headers = {"X-API-Key": self.valid_key}
        response = self.client.post("/predict", json=payload, headers=headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("response", data)
        self.assertIn("Executive Summary", data["response"])

    def test_predict_authorized_bearer(self):
        payload = {"question": "What is the DuPont ROE decomposition?"}
        headers = {"Authorization": f"Bearer {self.valid_key}"}
        response = self.client.post("/predict", json=payload, headers=headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("response", data)

    def test_chat_completions_authorized(self):
        payload = {
            "model": "finqa-qwen2.5-1.5b",
            "messages": [{"role": "user", "content": "Explain Cash Conversion Cycle."}]
        }
        headers = {"X-API-Key": self.valid_key}
        response = self.client.post("/v1/chat/completions", json=payload, headers=headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["object"], "chat.completion")
        self.assertEqual(data["choices"][0]["message"]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
