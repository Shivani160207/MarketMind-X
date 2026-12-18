
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from ai_contracts import (
    ErrorCategory,
    IntentName,
    ProviderTurn,
    ToolCall,
)
from provider_adapter import MockProvider
from semantic_interpreter import SemanticInterpreter
from tool_registry import ToolCallBudget


def valid_payload():
    return {
        "intent": "case_information",
        "entities": {
            "case_id": "case_36",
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


class SemanticInterpreterTests(unittest.TestCase):

    def test_interprets_valid_structured_intent(self):
        provider = MockProvider([
            ProviderTurn(text=json.dumps(valid_payload()))
        ])

        result = SemanticInterpreter(provider).interpret(
            "How much budget is recorded for case number 36?"
        )

        self.assertTrue(result.ok, f"Interpreter error: {result.error}")
        self.assertEqual(result.plan.intent, IntentName.CASE_INFORMATION)
        self.assertEqual(result.plan.entities["case_id"], "case_36")

        self.assertEqual(len(provider.requests), 1)
        request = provider.requests[0]
        self.assertEqual(request.tools, ())
        self.assertEqual(request.max_tool_calls, 0)
        self.assertIsNotNone(request.response_schema)

    def test_interpret_uses_shared_request_budget(self):
        provider = MockProvider([
            ProviderTurn(
                text=json.dumps(valid_payload()),
                provider_request_id="semantic-1",
            )
        ])

        interpreter = SemanticInterpreter(provider)
        budget = ToolCallBudget.for_request(
            max_calls=1,
            timeout_seconds=30,
        )

        result = interpreter.interpret(
            "What is the budget for case 36?",
            budget=budget,
        )

        self.assertTrue(result.ok, f"Interpreter error: {result.error}")
        self.assertEqual(result.plan.entities["case_id"], "case_36")
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(provider.requests[0].tools, ())

    def test_uses_structured_schema_and_no_business_tools(self):
        provider = MockProvider([
            ProviderTurn(text=json.dumps(valid_payload()))
        ])

        result = SemanticInterpreter(provider).interpret(
            "Tell me about case 36."
        )

        self.assertTrue(result.ok, f"Interpreter error: {result.error}")
        self.assertEqual(len(provider.requests), 1)

        request = provider.requests[0]
        self.assertEqual(request.tools, ())
        self.assertEqual(request.max_tool_calls, 0)
        self.assertEqual(
            request.response_schema["properties"]["intent"]["type"],
            "string",
        )

    def test_returns_clarification_plan(self):
        payload = valid_payload()
        payload.update({
            "intent": "clarification",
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
            "missing_information": ["case_id"],
            "requires_clarification": True,
            "clarification_question": "Which case are you asking about?",
        })

        provider = MockProvider([
            ProviderTurn(text=json.dumps(payload))
        ])

        result = SemanticInterpreter(provider).interpret(
            "What is the budget?"
        )

        self.assertTrue(result.ok, f"Interpreter error: {result.error}")
        self.assertTrue(result.plan.requires_clarification)
        self.assertEqual(
            result.plan.clarification_question,
            "Which case are you asking about?",
        )

    def test_rejects_invalid_case_identifier(self):
        payload = valid_payload()
        payload["entities"]["case_id"] = "case_36; DROP TABLE requests"

        result = SemanticInterpreter(
            MockProvider([ProviderTurn(text=json.dumps(payload))])
        ).interpret("Tell me about case 36.")

        self.assertFalse(result.ok)
        self.assertEqual(
            result.error.category,
            ErrorCategory.INVALID_REQUEST,
        )

    def test_rejects_unknown_entity_fields(self):
        payload = valid_payload()
        payload["entities"]["sql"] = "SELECT * FROM requests"

        result = SemanticInterpreter(
            MockProvider([ProviderTurn(text=json.dumps(payload))])
        ).interpret("Tell me about case 36.")

        self.assertFalse(result.ok)
        self.assertEqual(
            result.error.category,
            ErrorCategory.INVALID_REQUEST,
        )

    def test_rejects_unsupported_objective(self):
        payload = valid_payload()
        payload["entities"]["objective"] = "revenue_prediction"

        result = SemanticInterpreter(
            MockProvider([ProviderTurn(text=json.dumps(payload))])
        ).interpret("Compare campaigns.")

        self.assertFalse(result.ok)
        self.assertEqual(
            result.error.category,
            ErrorCategory.INVALID_REQUEST,
        )

    def test_rejects_invalid_date(self):
        payload = valid_payload()
        payload["entities"]["as_of"] = "2026-02-31"

        result = SemanticInterpreter(
            MockProvider([ProviderTurn(text=json.dumps(payload))])
        ).interpret("Compare campaigns.")

        self.assertFalse(result.ok)
        self.assertEqual(
            result.error.category,
            ErrorCategory.INVALID_REQUEST,
        )

    def test_rejects_non_json_response(self):
        result = SemanticInterpreter(
            MockProvider([
                ProviderTurn(text="Here is my interpretation.")
            ])
        ).interpret("Tell me about case 36.")

        self.assertFalse(result.ok)
        self.assertEqual(
            result.error.category,
            ErrorCategory.INVALID_REQUEST,
        )

    def test_rejects_provider_tool_calls(self):
        result = SemanticInterpreter(
            MockProvider([
                ProviderTurn(
                    tool_calls=(
                        ToolCall(
                            "call-1",
                            "get_case_info",
                            {"case_id": "case_36"},
                        ),
                    )
                )
            ])
        ).interpret("Tell me about case 36.")

        self.assertFalse(result.ok)
        self.assertEqual(
            result.error.category,
            ErrorCategory.TOOL_REJECTED,
            f"Unexpected error: {result.error}",
        )

    def test_rejects_empty_or_oversized_questions(self):
        interpreter = SemanticInterpreter(
            MockProvider([]),
            max_question_chars=20,
        )

        self.assertFalse(interpreter.interpret("").ok)
        self.assertFalse(interpreter.interpret("x" * 21).ok)

    def test_rejects_negative_budget(self):
        payload = valid_payload()
        payload["intent"] = "what_if_budget"
        payload["entities"]["budget_usd"] = -100

        result = SemanticInterpreter(
            MockProvider([ProviderTurn(text=json.dumps(payload))])
        ).interpret("What if the budget was negative?")

        self.assertFalse(result.ok)
        self.assertEqual(
            result.error.category,
            ErrorCategory.INVALID_REQUEST,
        )


if __name__ == "__main__":
    unittest.main()
