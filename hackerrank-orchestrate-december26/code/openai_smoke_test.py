"""Manual, opt-in one-request OpenAI smoke check for case 36.

Run from the repository root with:
    python .\\code\\openai_smoke_test.py

This performs one read-only local tool call followed by at most one Responses
API request. It is never invoked by tests or the competition pipeline.
"""

from __future__ import annotations

from datetime import date
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from ai_contracts import MARKETMIND_SYSTEM_INSTRUCTIONS, MessageRole, ProviderMessage, ProviderRequest, ToolCall
from intent_router import IntentRouter, RouteStatus
from openai_responses_adapter import OpenAIResponsesAdapter
from provider_runtime import invoke_provider
from query_service import ReadOnlyQueryService
from response_validator import validate_response
from scenario_service import BudgetScenarioService
from tool_registry import ToolCallBudget, ToolRegistry
from comparison_service import CampaignComparisonService


def _trusted_case_projection(tool_result):
    """Keep only validated structured case facts; exclude free-text brief data."""
    if getattr(tool_result, "status", None) != "ok" or not isinstance(getattr(tool_result, "data", None), dict):
        raise ValueError("a successful structured case-information result is required")
    data = tool_result.data
    case_id = data.get("case_id")
    objective = data.get("objective")
    budget = data.get("requested_budget_usd")
    as_of = data.get("as_of")
    if not isinstance(case_id, str) or not re.fullmatch(r"case_[1-9][0-9]{0,2}", case_id) or int(case_id[5:]) > 500:
        raise ValueError("structured case ID is unavailable")
    if not isinstance(objective, str) or objective not in {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}:
        raise ValueError("structured objective is unavailable or unsupported")
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(float(budget)) or budget < 0:
        raise ValueError("structured requested budget is unavailable or invalid")
    if not isinstance(as_of, str):
        raise ValueError("structured as_of date is unavailable")
    try:
        date.fromisoformat(as_of)
    except ValueError as exc:
        raise ValueError("structured as_of date is invalid") from exc
    return {
        "case_id": case_id,
        "objective": objective,
        "requested_budget_usd": budget,
        "as_of": as_of,
    }


def _smoke_messages(question, tool_result):
    projection = _trusted_case_projection(tool_result)
    trusted_context = (
        "\n\nAuthoritative structured fields from the read-only Python query service "
        "(JSON; use these values for the requested facts):\n"
        + json.dumps(projection, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    return (
        ProviderMessage(MessageRole.SYSTEM, MARKETMIND_SYSTEM_INSTRUCTIONS + trusted_context),
        ProviderMessage(MessageRole.USER, question),
    )


def _refs(value):
    refs = {}
    if isinstance(value, dict):
        table, source_id = value.get("source_table"), value.get("source_id")
        if isinstance(table, str) and isinstance(source_id, (str, int)):
            refs[(table, str(source_id))] = value
        for child in value.values():
            refs.update(_refs(child))
    elif isinstance(value, list):
        for child in value:
            refs.update(_refs(child))
    return refs


def main() -> int:
    if not os.environ.get("OPENAI_API_KEY"):
        print("Configuration error: OPENAI_API_KEY is not configured.", file=sys.stderr)
        return 2
    query = comparison = router = None
    try:
        dataset = ROOT / "dataset"
        query = ReadOnlyQueryService(dataset)
        comparison = CampaignComparisonService(dataset)
        scenario = BudgetScenarioService(query)
        router = IntentRouter(query, comparison_service=comparison, scenario_service=scenario)
        question = "What budget and objective are recorded for case 36?"
        route = router.classify(question)
        if route.status is not RouteStatus.READY or route.query_method != "get_case_info":
            print("Smoke configuration error: fixed sample question did not match the expected read-only route.", file=sys.stderr)
            return 2

        registry = ToolRegistry(query, comparison, scenario)
        args = {"case_id": route.case_id}
        budget = ToolCallBudget.for_request(max_calls=1, timeout_seconds=25)
        tool = registry.execute(
            ToolCall("manual-smoke-prefetch", "get_case_info", args),
            budget=budget, allowed_tool_names={"get_case_info"},
        )
        if tool.status != "ok":
            print(f"Read-only tool error: {tool.error_message or tool.error_code}", file=sys.stderr)
            return 1

        request = ProviderRequest(
            messages=_smoke_messages(question, tool),
            timeout_seconds=min(15, budget.remaining_seconds() or 15),
            max_tool_calls=0, max_output_chars=4000,
        )
        response = invoke_provider(OpenAIResponsesAdapter(), request, budget=budget)
        if response.error is not None:
            print(f"OpenAI API error ({response.error.category.value}): {response.error.message}", file=sys.stderr)
            return 1
        if response.refused:
            print("OpenAI declined the smoke question.", file=sys.stderr)
            return 1
        if response.incomplete:
            print("OpenAI response was incomplete.", file=sys.stderr)
            return 1
        answer = response.text or "No text answer was returned."
        validation = validate_response(answer, (tool,))
        if validation.status != "no_rule_violations_detected":
            print("Answer validation flagged unsupported claims: " + ", ".join(validation.issues), file=sys.stderr)
            return 1
        print("Answer:")
        print(answer)
        facts = _trusted_case_projection(tool)
        print("Structured case facts:")
        print(f"case_id: {facts['case_id']}")
        print(f"objective: {facts['objective']}")
        print(f"requested_budget_usd: {facts['requested_budget_usd']}")
        print("Evidence references:")
        print(json.dumps(list(_refs(tool.data).values()), ensure_ascii=False, indent=2))
        print("Read-only calls: 1; provider requests: 1 maximum.")
        return 0
    except Exception as exc:
        # Keep exception details bounded and never expose environment values.
        print(f"Smoke test failed ({type(exc).__name__}).", file=sys.stderr)
        return 1
    finally:
        if router is not None:
            router.close()
        if comparison is not None:
            comparison.close()
        if query is not None:
            query.close()


if __name__ == "__main__":
    raise SystemExit(main())
