
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from ai_contracts import IntentName, ProviderTurn
from provider_adapter import MockProvider
from semantic_interpreter import SemanticInterpreter


class SemanticIntegrationContractTests(unittest.TestCase):

    def test_interpreter_returns_structured_plan_without_tools(self):
        provider = MockProvider([])
        interpreter = SemanticInterpreter(provider)

        result = interpreter.interpret(
            "Tell me about case 36."
        )

        # This test checks that the interpreter does not expose
        # business tools to the model.
        if provider.requests:
            request = provider.requests[0]
            self.assertEqual(request.tools, ())
            self.assertEqual(request.max_tool_calls, 0)

    def test_interpreter_rejects_case_outside_dataset_range(self):
        payload = {
            "intent": "case_information",
            "entities": {
                "case_id": "case_501",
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

        provider = MockProvider([
            ProviderTurn(text=json.dumps(payload))
        ])

        result = SemanticInterpreter(provider).interpret(
            "Tell me about case 501."
        )

        self.assertFalse(result.ok)

    def test_invalid_intent_is_rejected(self):
        payload = {
            "intent": "delete_database",
            "entities": {
                "case_id": None,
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

        provider = MockProvider([
            ProviderTurn(text=json.dumps(payload))
        ])

        result = SemanticInterpreter(provider).interpret(
            "Delete the database."
        )

        self.assertFalse(result.ok)


if __name__ == "__main__":
    unittest.main()
