
from __future__ import annotations

import json
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "tests"))

from conversation_service import ConversationCoordinator
from provider_adapter import MockProvider
from ai_contracts import ProviderTurn

from test_openai_conversation import (
    FakeQueryService,
    FakeComparisonService,
    FakeScenarioService,
    CountingToolRegistry,
)
from intent_router import IntentRouter


def intent_plan(intent, *, case_id=None):
    return {
        "intent": intent,
        "entities": {
            "case_id": case_id,
            "campaign_id": None,
            "campaign_ids": [],
            "ad_ids": [],
            "as_of": None,
            "objective": None,
            "budget_usd": None,
            "change_pct": None,
        },
        "missing_information": [],
        "requires_clarification": False,
        "clarification_question": None,
    }


def interpretation_turn(intent, *, case_id=None):
    return ProviderTurn(text=json.dumps(intent_plan(intent, case_id=case_id)))


def final_answer_turn():
    return ProviderTurn(
        text="The recorded budget is $100, and the objective is cost per outcome."
    )


class ConversationSessionIntegrationTests(unittest.TestCase):

    def setUp(self):
        self.query = FakeQueryService()
        self.comparison = FakeComparisonService()
        self.scenario = FakeScenarioService()

        self.registry = CountingToolRegistry(
            self.query,
            self.comparison,
            self.scenario,
        )

        self.router = IntentRouter(
            self.query,
            comparison_service=self.comparison,
            scenario_service=self.scenario,
        )

    def tearDown(self):
        self.router.close()

    @staticmethod
    def _provider_for_two_questions():
        return MockProvider([
            interpretation_turn("case_information", case_id="case_36"),
            final_answer_turn(),
            interpretation_turn("case_information", case_id="case_36"),
            final_answer_turn(),
        ])

    def test_followup_resolves_case_from_session_context(self):
        provider = self._provider_for_two_questions()
        coordinator = ConversationCoordinator(
            self.router, self.registry, provider
        )

        first = coordinator.answer(
            "What budget and objective are recorded for case 36?",
            session_id="session-a",
        )
        second = coordinator.answer(
            "What about its budget?",
            session_id="session-a",
        )

        self.assertEqual(first.status, "ok", first.validation)
        self.assertEqual(second.status, "ok", second.validation)
        self.assertEqual(second.tool_results[0].data["case_id"], "case_36")
        self.assertEqual(len(provider.requests), 4)

    def test_followup_retrieves_fresh_evidence_instead_of_using_cache(self):
        provider = self._provider_for_two_questions()
        coordinator = ConversationCoordinator(
            self.router, self.registry, provider
        )

        coordinator.answer(
            "What budget and objective are recorded for case 36?",
            session_id="session-a",
        )
        coordinator.answer(
            "What about its budget?",
            session_id="session-a",
        )

        self.assertEqual(self.registry.approved_dispatches, 2)
        self.assertEqual(len(provider.requests), 4)

    def test_explicit_new_case_overrides_previous_case_context(self):
        provider = MockProvider([
            interpretation_turn("case_information", case_id="case_36"),
            final_answer_turn(),
            interpretation_turn("case_information", case_id="case_38"),
            final_answer_turn(),
        ])
        coordinator = ConversationCoordinator(
            self.router, self.registry, provider
        )

        first = coordinator.answer(
            "What budget and objective are recorded for case 36?",
            session_id="session-a",
        )
        second = coordinator.answer(
            "What budget and objective are recorded for case 38?",
            session_id="session-a",
        )

        self.assertEqual(first.status, "ok", first.validation)
        self.assertEqual(second.status, "ok", second.validation)
        self.assertEqual(second.tool_results[0].data["case_id"], "case_38")

    def test_reset_prevents_old_case_context_from_being_reused(self):
        provider = MockProvider([
            interpretation_turn("case_information", case_id="case_36"),
            final_answer_turn(),
        ])
        coordinator = ConversationCoordinator(
            self.router, self.registry, provider
        )

        first = coordinator.answer(
            "What budget and objective are recorded for case 36?",
            session_id="session-a",
        )
        self.assertEqual(first.status, "ok", first.validation)

        self.assertTrue(coordinator.reset_session("session-a"))

        second = coordinator.answer(
            "What about its budget?",
            session_id="session-a",
        )

        self.assertEqual(second.status, "clarification")
        self.assertEqual(len(provider.requests), 2)

    def test_sessions_do_not_share_case_context(self):
        provider = MockProvider([
            interpretation_turn("case_information", case_id="case_36"),
            final_answer_turn(),
        ])
        coordinator = ConversationCoordinator(
            self.router, self.registry, provider
        )

        first = coordinator.answer(
            "What budget and objective are recorded for case 36?",
            session_id="session-a",
        )
        second = coordinator.answer(
            "What about its budget?",
            session_id="session-b",
        )

        self.assertEqual(first.status, "ok", first.validation)
        self.assertEqual(second.status, "clarification")
        self.assertEqual(len(provider.requests), 2)


if __name__ == "__main__":
    unittest.main()
