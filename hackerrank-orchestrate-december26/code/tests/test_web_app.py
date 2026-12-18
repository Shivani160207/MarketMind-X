from types import SimpleNamespace
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from web_app import create_app


class FakeCoordinator:
    def __init__(self):
        self.calls = []
        self.resets = []

    def answer(self, question, *, session_id=None):
        self.calls.append((question, session_id))
        return SimpleNamespace(
            as_dict=lambda: {
                "status": "ok",
                "intent": "case_information",
                "answer": "Test answer from MarketMind.",
                "evidence_references": [],
                "tool_results": [],
                "validation": None,
                "error_code": None,
            }
        )

    def reset_session(self, session_id):
        self.resets.append(session_id)
        return True


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.coordinator = FakeCoordinator()
        backend = SimpleNamespace(coordinator=self.coordinator)
        self.app = create_app(backend=backend, testing=True)
        self.client = self.app.test_client()

    def test_home_page_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"MarketMind", response.data)

    def test_health_endpoint(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")

    def test_chat_endpoint(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "Explain case 36"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")
        self.assertEqual(
            response.json["answer"],
            "Test answer from MarketMind.",
        )

    def test_empty_message_is_rejected(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "   "},
        )
        self.assertEqual(response.status_code, 400)

    def test_oversized_message_is_rejected(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "x" * 4001},
        )
        self.assertEqual(response.status_code, 400)

    def test_non_json_request_is_rejected(self):
        response = self.client.post(
            "/api/chat",
            data="hello",
            content_type="text/plain",
        )
        self.assertEqual(response.status_code, 415)

    def test_reset_endpoint(self):
        response = self.client.post("/api/reset")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.coordinator.resets), 1)

    def test_browser_session_is_reused(self):
        self.client.post(
            "/api/chat",
            json={"message": "First question"},
        )
        self.client.post(
            "/api/chat",
            json={"message": "Second question"},
        )

        first_id = self.coordinator.calls[0][1]
        second_id = self.coordinator.calls[1][1]

        self.assertEqual(first_id, second_id)

    def test_different_browsers_get_different_sessions(self):
        second_client = self.app.test_client()

        self.client.post(
            "/api/chat",
            json={"message": "Question one"},
        )
        second_client.post(
            "/api/chat",
            json={"message": "Question two"},
        )

        first_id = self.coordinator.calls[0][1]
        second_id = self.coordinator.calls[1][1]

        self.assertNotEqual(first_id, second_id)


if __name__ == "__main__":
    unittest.main()