
r"""Interactive terminal interface for MarketMind X.

Run from the repository root with:
    .\.venv\Scripts\python.exe .\code\conversation_cli.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import sys
from typing import Callable, TextIO
from uuid import uuid4

from comparison_service import CampaignComparisonService
from conversation_service import ConversationCoordinator, ConversationResult
from intent_router import IntentRouter
from openai_responses_adapter import OpenAIResponsesAdapter
from provider_adapter import ProviderAdapter
from query_service import ReadOnlyQueryService
from scenario_service import BudgetScenarioService
from semantic_interpreter import SemanticInterpreter
from tool_registry import ToolRegistry


DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"

# Narrow guard for requests clearly outside MarketMind's marketing-data scope.
_UNSUPPORTED_PATTERNS = (
    re.compile(
        r"\b(?:stock|share)\s+price\b.*\b(?:predict|prediction|forecast)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:predict|prediction|forecast)\b.*\b(?:stock|share)\s+price\b",
        re.IGNORECASE,
    ),
)


class CLIConfigurationError(RuntimeError):
    """The CLI cannot start because runtime configuration is unavailable."""


@dataclass
class ConversationCLI:
    query_service: ReadOnlyQueryService
    comparison_service: CampaignComparisonService
    scenario_service: BudgetScenarioService
    router: IntentRouter
    registry: ToolRegistry
    provider: ProviderAdapter
    coordinator: ConversationCoordinator
    session_id: str = field(default_factory=lambda: uuid4().hex)
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        """Close database and provider resources once."""
        if self._closed:
            return

        self._closed = True

        for close_resource in (
            self.router.close,
            self.query_service.close,
            getattr(self.provider, "close", None),
        ):
            if callable(close_resource):
                try:
                    close_resource()
                except Exception:
                    continue


def create_cli_application(
    *,
    dataset_dir: str | Path | None = None,
    provider: ProviderAdapter | None = None,
) -> ConversationCLI:
    """Construct the read-only services and conversation stack."""

    if provider is None:
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            raise CLIConfigurationError(
                "OPENAI_API_KEY is not configured in the environment."
            )
        provider = OpenAIResponsesAdapter()

    dataset = Path(dataset_dir or DEFAULT_DATASET_DIR).resolve()

    query = None
    comparison = None
    router = None

    try:
        query = ReadOnlyQueryService(dataset)
        comparison = CampaignComparisonService(dataset)
        scenario = BudgetScenarioService(query)

        router = IntentRouter(
            query,
            comparison_service=comparison,
            scenario_service=scenario,
        )

        registry = ToolRegistry(query, comparison, scenario)

        semantic_interpreter = SemanticInterpreter(provider)

        coordinator = ConversationCoordinator(
            router,
            registry,
            provider,
            semantic_interpreter=semantic_interpreter,
        )

        return ConversationCLI(
            query_service=query,
            comparison_service=comparison,
            scenario_service=scenario,
            router=router,
            registry=registry,
            provider=provider,
            coordinator=coordinator,
        )

    except Exception:
        if router is not None:
            try:
                router.close()
            except Exception:
                pass
        elif comparison is not None:
            try:
                comparison.close()
            except Exception:
                pass

        if query is not None:
            try:
                query.close()
            except Exception:
                pass

        close_provider = getattr(provider, "close", None)
        if callable(close_provider):
            try:
                close_provider()
            except Exception:
                pass

        raise


def _is_clearly_unsupported(question: str) -> bool:
    """Identify a narrow set of obviously unrelated requests."""
    return any(pattern.search(question) for pattern in _UNSUPPORTED_PATTERNS)


def _show_result(
    result: ConversationResult,
    output: TextIO,
) -> None:
    """Display a conversation result safely."""

    print(f"Status: {result.status}", file=output)

    if result.intent:
        print(f"Intent: {result.intent}", file=output)

    print(result.answer, file=output)

    if (
        result.status == "answer_validation_failed"
        and isinstance(result.validation, dict)
    ):
        diagnostics = result.validation.get("diagnostics", ())

        if diagnostics:
            print("Validation diagnostics:", file=output)

            for diagnostic in list(diagnostics)[:3]:
                if not isinstance(diagnostic, dict):
                    continue

                rule = str(
                    diagnostic.get("rule", "validation_failed")
                )[:80]

                details = []

                for key in (
                    "category",
                    "metric",
                    "claim",
                    "extracted_token",
                    "expected",
                    "context",
                ):
                    value = diagnostic.get(key)
                    if value is not None:
                        details.append(f"{key}={value}")

                suffix = (
                    f" ({', '.join(details)})"
                    if details
                    else ""
                )

                print(f"  - {rule}{suffix}", file=output)

    print("Evidence references:", file=output)

    if not result.evidence_references:
        print("  (none returned)", file=output)
    else:
        for reference in result.evidence_references:
            table = reference.get("source_table")
            source_id = reference.get("source_id")

            label = (
                f"{table} / {source_id}"
                if table
                else f"source ID {source_id}"
            )

            detail = reference.get("detail")

            if isinstance(detail, str) and detail:
                compact_detail = " ".join(detail.split())

                if len(compact_detail) > 200:
                    compact_detail = compact_detail[:197] + "..."

                label += f": {compact_detail}"

            print(f"  - {label}", file=output)


def run_interactive(
    application: ConversationCLI,
    *,
    input_fn: Callable[[str], str] | None = None,
    output: TextIO | None = None,
) -> int:
    """Read questions until exit, quit, EOF or Ctrl+C."""

    read_line = input_fn or input
    output_stream = output or sys.stdout

    print(
        "MarketMind X read-only assistant. "
        "Ask a question, type '/reset' to clear conversation context, "
        "or type 'exit' or 'quit'.",
        file=output_stream,
    )

    try:
        while True:
            try:
                question = read_line("You> ")

            except EOFError:
                print("\nGoodbye.", file=output_stream)
                return 0

            normalized = question.strip()
            lowered = normalized.casefold()

            if lowered in {"exit", "quit"}:
                print("Goodbye.", file=output_stream)
                return 0

            if not normalized:
                continue

            if lowered == "/reset":
                application.coordinator.reset_session(
                    application.session_id
                )
                print(
                    "Conversation context cleared.",
                    file=output_stream,
                )
                continue

            # Reject clearly unrelated questions without consuming a
            # provider request or invoking any business-data tool.
            if _is_clearly_unsupported(normalized):
                result = ConversationResult(
                    status="unsupported",
                    intent=None,
                    answer=(
                        "Stock-price predictions are outside "
                        "MarketMind X's supported marketing-data capabilities."
                    ),
                )
                _show_result(result, output_stream)
                continue

            try:
                result = application.coordinator.answer(
                    normalized,
                    session_id=application.session_id,
                )

            except KeyboardInterrupt:
                raise

            except Exception as exc:
                print(
                    "Status: error\n"
                    "Request could not be completed "
                    f"({type(exc).__name__}).",
                    file=output_stream,
                )
                continue

            _show_result(result, output_stream)

    except KeyboardInterrupt:
        print("\nInterrupted. Goodbye.", file=output_stream)
        return 0


def main() -> int:
    """Application entry point."""

    try:
        application = create_cli_application()

    except CLIConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    except Exception as exc:
        print(
            "Startup error: unable to initialize MarketMind X "
            f"({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 1

    try:
        return run_interactive(application)
    finally:
        application.close()


if __name__ == "__main__":
    raise SystemExit(main())
