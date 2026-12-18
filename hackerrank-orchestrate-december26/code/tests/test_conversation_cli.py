
from __future__ import annotations

from io import StringIO
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from ai_contracts import (
    ErrorCategory,
    ProviderError,
    ProviderTurn,
)
from conversation_service import ConversationResult
from conversation_cli import (
    CLIConfigurationError,
    _show_result,
    create_cli_application,
    run_interactive,
)
from openai_responses_adapter import OpenAIResponsesAdapter
from provider_adapter import MockProvider


def _protected_hashes():
    dataset = ROOT / "dataset"
    paths = [ROOT / "output.csv"]

    paths.extend(
        path
        for path in dataset.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}
    )

    return {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def _intent_plan(intent: str, case_id: str) -> ProviderTurn:
    """Create a valid structured semantic-interpreter response."""

    payload = {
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

    return ProviderTurn(text=json.dumps(payload))


class ConversationCLITests(unittest.TestCase):

    def test_validation_failure_displays_bounded_rule_and_metric_diagnostic(self):
        output = StringIO()

        result = ConversationResult(
            status="answer_validation_failed",
            intent="explain_allocation",
            answer=(
                "I could not validate the provider's answer "
                "against Python evidence."
            ),
            validation={
                "issues": [
                    "unsupported_named_metric_value_or_unit"
                ],
                "diagnostics": [{
                    "rule": "unsupported_named_metric_value_or_unit",
                    "category": "claim_mismatch",
                    "metric": "net_value",
                    "claim": "$999.00",
                    "extracted_token": "$999.00",
                    "expected": "$4,819.36 USD",
                    "context": "Net value was $999.00 USD.",
                }],
            },
        )

        _show_result(result, output)
        displayed = output.getvalue()

        self.assertIn(
            "unsupported_named_metric_value_or_unit",
            displayed,
        )
        self.assertIn("metric=net_value", displayed)
        self.assertIn("expected=$4,819.36 USD", displayed)
        self.assertIn("extracted_token=$999.00", displayed)
        self.assertIn(
            "context=Net value was $999.00 USD",
            displayed,
        )
        self.assertNotIn("sk-", displayed)

    def test_multiple_questions_are_independent_and_show_status_and_evidence(self):
        before = _protected_hashes()

        provider = MockProvider([
            _intent_plan("explain_allocation", "case_36"),
            ProviderTurn(
                text=(
                    "The saved allocation cites the returned "
                    "historical evidence."
                )
            ),
            _intent_plan("explain_unallocated", "case_38"),
            ProviderTurn(
                text=(
                    "The saved record lists the unallocated "
                    "amount and its reasons."
                )
            ),
        ])

        application = create_cli_application(provider=provider)
        output = StringIO()

        questions = iter((
            "Why did you select this advertisement for case 36?",
            "Why was the budget not fully allocated for case 38?",
            "quit",
        ))

        try:
            exit_code = run_interactive(
                application,
                input_fn=lambda _prompt: next(questions),
                output=output,
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(
                len(provider.requests),
                4,
                "\nCLI output:\n" + output.getvalue()
                + "\nProvider requests:\n"
                + "\n".join(
                    f"REQUEST {i + 1}: {request.messages[-1].content}"
                    for i, request in enumerate(provider.requests)
                ),
            )
            displayed = output.getvalue()

            self.assertIn("Status: ok", displayed)
            self.assertIn("Evidence references:", displayed)
            self.assertIn("outcome-report_4980", displayed)
            self.assertIn("outcome_reports record used", displayed)
            self.assertIn("Goodbye.", displayed)

            # The second question is interpreted independently.
            self.assertNotIn(
                "Why did you select this advertisement for case 36?",
                provider.requests[2].messages[-1].content,
            )

            self.assertEqual(
                application.query_service.dataset_dir,
                (ROOT / "dataset").resolve(),
            )

            self.assertIs(
                application.scenario_service.query_service,
                application.query_service,
            )

        finally:
            application.close()
            application.close()

        self.assertEqual(before, _protected_hashes())

    def test_unsupported_question_and_provider_error_are_displayed_safely(self):
        provider = MockProvider([
            ProviderTurn(
                error=ProviderError(
                    ErrorCategory.RATE_LIMIT,
                    "Provider limit reached",
                    retryable=True,
                    provider="mock",
                )
            ),
        ])

        application = create_cli_application(provider=provider)
        output = StringIO()

        questions = iter((
            "Give me tomorrow's stock price prediction.",
            "What budget is recorded for case 36?",
            "exit",
        ))

        try:
            exit_code = run_interactive(
                application,
                input_fn=lambda _prompt: next(questions),
                output=output,
            )

            self.assertEqual(exit_code, 0)

            displayed = output.getvalue()

            self.assertIn("Status: unsupported", displayed)
            self.assertIn("Status: provider_error", displayed)
            self.assertNotIn("OPENAI_API_KEY", displayed)

            # The unsupported question must not consume a provider response.
            self.assertEqual(len(provider.requests), 1)

        finally:
            application.close()

    def test_missing_credentials_fail_before_services_are_opened(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                CLIConfigurationError,
                "OPENAI_API_KEY",
            ):
                create_cli_application()

    def test_default_provider_uses_environment_configuration_without_requesting(self):
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-placeholder"},
            clear=True,
        ):
            application = create_cli_application()

        try:
            self.assertIsInstance(
                application.provider,
                OpenAIResponsesAdapter,
            )
        finally:
            application.close()

    def test_exit_eof_and_ctrl_c_are_graceful(self):
        application = create_cli_application(
            provider=MockProvider([])
        )

        try:
            output = StringIO()

            self.assertEqual(
                run_interactive(
                    application,
                    input_fn=lambda _prompt: "exit",
                    output=output,
                ),
                0,
            )
            self.assertIn("Goodbye.", output.getvalue())

            output = StringIO()

            def eof_input(_prompt):
                raise EOFError

            self.assertEqual(
                run_interactive(
                    application,
                    input_fn=eof_input,
                    output=output,
                ),
                0,
            )
            self.assertIn("Goodbye.", output.getvalue())

            output = StringIO()

            def interrupt_input(_prompt):
                raise KeyboardInterrupt

            self.assertEqual(
                run_interactive(
                    application,
                    input_fn=interrupt_input,
                    output=output,
                ),
                0,
            )
            self.assertIn("Interrupted.", output.getvalue())

        finally:
            application.close()


if __name__ == "__main__":
    unittest.main()
