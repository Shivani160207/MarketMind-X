from __future__ import annotations

from dataclasses import asdict
import hashlib
import multiprocessing
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from ai_benchmark import BENCHMARK_QUESTIONS, OfflineBenchmarkHarness, _tool_arguments, _INTENT_TO_TOOL
from ai_contracts import (
    ErrorCategory, MessageRole, ProviderError, ProviderMessage, ProviderRequest,
    ProviderTurn, ProviderUsage, ToolCall, ToolResult,
)
from comparison_service import CampaignComparisonService
from intent_router import IntentRouter, RouteStatus
from provider_adapter import MockProvider, ProviderAdapter
from provider_runtime import dispatch_tool_calls, invoke_provider
from query_service import ReadOnlyQueryService
from response_validator import validate_response
from scenario_service import BudgetScenarioService
from tool_registry import ToolCallBudget, ToolRegistry


class FakeQueryService:
    dataset_dir = ROOT / "dataset"

    def get_case_info(self, case_id):
        return {"case_id": case_id, "request": {}, "objective": "cost_per_outcome", "requested_budget_usd": 100, "constraints": [], "preferences": [], "conflicts": [], "campaign_brief": {}}

    def explain_allocation(self, case_id):
        return {"case_id": case_id, "allocations": [], "candidate_diagnostics": [], "evidence_references": []}

    def explain_unallocated_budget(self, case_id):
        return {"case_id": case_id, "unallocated_budget_usd": 100, "candidate_exclusion_reasons": {}, "evidence_references": []}


class FakeComparisonService:
    def close(self):
        pass

    def compare_campaigns(self, campaign_ids, *, as_of, objective=None):
        return {"status": "incomparable", "entities": [], "limitations": [], "ranked_entities": None}

    def compare_ads(self, campaign_id, ad_ids, *, as_of, objective=None):
        return {"status": "compared", "entities": [], "limitations": []}


class FakeScenarioService:
    def what_if(self, case_id, *, budget_usd=None, change_pct=None, objective=None):
        return {"status": "scenario", "current": {}, "hypothetical": {}, "changes": [], "hard_constraints_preserved": True}


class BrokenQueryService(FakeQueryService):
    def get_case_info(self, case_id):
        raise RuntimeError("private path / secret SQL detail")


class SlowQueryService(FakeQueryService):
    def __init__(self, entered):
        self.entered = entered

    def get_case_info(self, case_id):
        self.entered.set()
        time.sleep(6.0)
        return {"case_id": case_id}


class LargeQueryService(FakeQueryService):
    def get_case_info(self, case_id):
        return {"case_id": case_id, "large": "x" * 1000}


class SlowProvider:
    provider_name = "slow-mock"

    def complete(self, request):
        time.sleep(0.05)
        return ProviderTurn(text="late")


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.query = FakeQueryService()
        self.comparison = FakeComparisonService()
        self.scenario = FakeScenarioService()
        self.registry = ToolRegistry(self.query, self.comparison, self.scenario)

    @staticmethod
    def call(name, **args):
        return ToolCall("call-1", name, args)

    def execute(self, name, **args):
        return self.registry.execute(self.call(name, **args), budget=ToolCallBudget.for_request(max_calls=3, timeout_seconds=10))

    def test_registry_has_exact_allowlist_and_stable_schemas(self):
        names = [item.name for item in self.registry.definitions]
        self.assertEqual(names, ["get_case_info", "explain_allocation", "explain_unallocated_budget", "compare_campaigns", "compare_ads", "what_if"])
        for definition in self.registry.definitions:
            self.assertIs(definition.parameters["additionalProperties"], False)
            self.assertIsInstance(definition.parameters["required"], list)

    def test_valid_case_and_comparison_calls_use_explicit_handlers(self):
        result = self.execute("get_case_info", case_id="case_36")
        self.assertEqual((result.status, result.data["case_id"]), ("ok", "case_36"))
        compared = self.execute("compare_campaigns", campaign_ids=["campaign_02", "campaign_15"], as_of="2026-12-16", objective="cost_per_outcome")
        self.assertEqual(compared.status, "ok")
        ads = self.execute("compare_ads", campaign_id="campaign_02", ad_ids=["ad_09", "ad_10"], as_of="2026-12-16")
        self.assertEqual(ads.data["status"], "compared")
        scenario = self.execute("what_if", case_id="case_36", change_pct=20)
        self.assertEqual(scenario.data["status"], "scenario")

    def test_invalid_unknown_missing_extra_and_malicious_arguments_are_rejected(self):
        invalid_calls = [
            self.call("get_case_info", case_id="case_999"),
            self.call("get_case_info"),
            self.call("get_case_info", case_id="case_36", sql="SELECT * FROM users"),
            self.call("execute_python", code="__import__('os').system('whoami')"),
            self.call("compare_campaigns", campaign_ids=["campaign_02", "campaign_02"], as_of="2026-12-16"),
            self.call("compare_campaigns", campaign_ids=["campaign_02", "campaign_15"], as_of="2026-13-40"),
            self.call("what_if", case_id="case_36", budget_usd=-1),
            self.call("what_if", case_id="case_36", budget_usd=10, change_pct=10),
            self.call("what_if", case_id="case_36", objective="roi"),
        ]
        expected_codes = ["invalid_arguments", "invalid_arguments", "invalid_arguments", "tool_not_allowed", "invalid_arguments", "invalid_arguments", "invalid_arguments", "invalid_arguments", "invalid_arguments"]
        for call, expected in zip(invalid_calls, expected_codes):
            with self.subTest(call=call.name, arguments=call.arguments):
                result = self.registry.execute(call, budget=ToolCallBudget.for_request(max_calls=3, timeout_seconds=10))
                self.assertEqual(result.error_code, expected)

    def test_missing_extra_nested_and_non_json_arguments_fail_closed(self):
        budget = ToolCallBudget.for_request(max_calls=4, timeout_seconds=10)
        cases = (
            ToolCall("x1", "compare_ads", {"campaign_id": "campaign_02", "ad_ids": ["ad_1", "ad_2"]}),
            ToolCall("x2", "what_if", {"case_id": "case_36", "extra": {"write": True}}),
            ToolCall("x3", "get_case_info", {"case_id": "case_36", "nested": ["bad"]}),
        )
        for call in cases:
            self.assertEqual(self.registry.execute(call, budget=budget).status, "error")

    def test_tool_call_budget_counts_invalid_and_unauthorized_attempts(self):
        budget = ToolCallBudget.for_request(max_calls=1, timeout_seconds=10)
        first = self.registry.execute(self.call("arbitrary", code="x"), budget=budget)
        second = self.registry.execute(self.call("get_case_info", case_id="case_36"), budget=budget)
        self.assertEqual(first.error_code, "tool_not_allowed")
        self.assertEqual(second.error_code, "tool_limit_exceeded")
        self.assertEqual(budget.consumed, 1)

    def test_registry_rejects_calls_without_request_level_deadline(self):
        result = self.registry.execute(self.call("get_case_info", case_id="case_36"), budget=ToolCallBudget())
        self.assertEqual(result.error_code, "request_budget_required")
        self.assertEqual(self.query.get_case_info("case_36")["case_id"], "case_36")

    def test_identical_tool_call_is_rejected_and_request_budget_persists_across_turns(self):
        request = ProviderRequest(
            messages=(ProviderMessage(MessageRole.USER, "case 36"),),
            tools=(self.registry.definition("get_case_info"),), max_tool_calls=2, timeout_seconds=5,
        )
        budget = ToolCallBudget.for_request(max_calls=request.max_tool_calls, timeout_seconds=5)
        call = ToolCall("turn-1", "get_case_info", {"case_id": "case_36"})
        first = dispatch_tool_calls(
            ProviderTurn(tool_calls=(call,)), request, self.registry, budget=budget,
            deterministic_tool_name="get_case_info", deterministic_arguments={"case_id": "case_36"},
        )
        repeated = dispatch_tool_calls(
            ProviderTurn(tool_calls=(ToolCall("turn-2", "get_case_info", {"case_id": "case_36"}),)),
            request, self.registry, budget=budget,
            deterministic_tool_name="get_case_info", deterministic_arguments={"case_id": "case_36"},
        )
        exhausted = dispatch_tool_calls(
            ProviderTurn(tool_calls=(ToolCall("turn-3", "get_case_info", {"case_id": "case_36"}),)),
            request, self.registry, budget=budget,
            deterministic_tool_name="get_case_info", deterministic_arguments={"case_id": "case_36"},
        )
        self.assertEqual(first[0].status, "ok")
        self.assertEqual(repeated[0].error_code, "duplicate_tool_call")
        self.assertEqual(exhausted[0].error_code, "tool_limit_exceeded")
        self.assertEqual(budget.consumed, 2)

    def test_service_exceptions_are_safely_normalized(self):
        registry = ToolRegistry(BrokenQueryService(), self.comparison, self.scenario)
        result = registry.execute(self.call("get_case_info", case_id="case_36"), budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=10))
        self.assertEqual(result.error_code, "service_error")
        self.assertNotIn("private", result.error_message)

    def test_service_timeout_and_oversized_results_are_bounded(self):
        entered = multiprocessing.get_context("spawn").Event()
        slow = ToolRegistry(SlowQueryService(entered), self.comparison, self.scenario, tool_timeout_seconds=5.0)
        result = slow.execute(self.call("get_case_info", case_id="case_36"), budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=5.0))
        self.assertEqual(result.error_code, "tool_timeout")
        self.assertTrue(entered.is_set(), "the non-SQL handler must have started before its isolated process is stopped")
        large = ToolRegistry(LargeQueryService(), self.comparison, self.scenario, max_result_bytes=256, tool_timeout_seconds=30)
        result = large.execute(self.call("get_case_info", case_id="case_36"), budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=30))
        self.assertEqual(result.error_code, "result_too_large")


class ProviderContractTests(unittest.TestCase):
    def setUp(self):
        self.query = FakeQueryService()
        self.comparison = FakeComparisonService()
        self.scenario = FakeScenarioService()
        self.registry = ToolRegistry(self.query, self.comparison, self.scenario)
        self.request = ProviderRequest(
            messages=(ProviderMessage(MessageRole.USER, "What is the budget for case 36?"),),
            tools=(self.registry.definition("get_case_info"),), max_tool_calls=1,
        )

    def test_mock_provider_and_normalized_contract_schema_are_stable(self):
        turn = ProviderTurn(text="Observed facts only.", usage=ProviderUsage(10, 5, 15), latency_ms=1.2)
        mock = MockProvider([turn])
        actual = invoke_provider(mock, self.request, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=2))
        self.assertEqual(actual.text, "Observed facts only.")
        self.assertEqual(actual.usage.total_tokens, 15)
        self.assertEqual(actual.provider_request_id, "mock-1")
        self.assertEqual(len(mock.requests), 1)
        self.assertEqual(set(asdict(actual)), {"text", "tool_calls", "refused", "incomplete", "incomplete_reason", "usage", "latency_ms", "provider_request_id", "error"})

    def test_provider_error_refusal_and_incomplete_turns_are_normalized(self):
        provider_error = ProviderTurn(error=ProviderError(ErrorCategory.RATE_LIMIT, "Rate limited", retryable=True, provider="mock"))
        self.assertEqual(invoke_provider(MockProvider([provider_error]), self.request, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=2)).error.category, ErrorCategory.RATE_LIMIT)
        refusal = ProviderTurn(refused=True, text="I cannot help with that request.")
        self.assertTrue(invoke_provider(MockProvider([refusal]), self.request, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=2)).refused)
        incomplete = ProviderTurn(incomplete=True, incomplete_reason="max_output_tokens")
        self.assertEqual(invoke_provider(MockProvider([incomplete]), self.request, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=2)).incomplete_reason, "max_output_tokens")

    def test_provider_timeout_and_output_cap(self):
        short = ProviderRequest(messages=self.request.messages, timeout_seconds=0.01, max_output_chars=8, max_tool_calls=1)
        timed = invoke_provider(SlowProvider(), short, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=0.01))
        self.assertEqual(timed.error.category, ErrorCategory.TIMEOUT)
        oversized = invoke_provider(MockProvider([ProviderTurn(text="way too long")]), short, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=1))
        self.assertEqual(oversized.error.category, ErrorCategory.INCOMPLETE)
        self.assertEqual(oversized.incomplete_reason, "output_limit_exceeded")
        too_many = ProviderTurn(tool_calls=(
            ToolCall("one", "get_case_info", {"case_id": "case_36"}),
            ToolCall("two", "get_case_info", {"case_id": "case_36"}),
        ))
        limited = invoke_provider(MockProvider([too_many]), short, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=1))
        self.assertTrue(limited.incomplete)
        self.assertEqual(limited.incomplete_reason, "tool_call_limit_exceeded")

    def test_provider_adapter_receives_remaining_request_timeout(self):
        request = ProviderRequest(messages=self.request.messages, timeout_seconds=20, max_tool_calls=1)
        mock = MockProvider([ProviderTurn(text="ok")])
        invoke_provider(mock, request, budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=1))
        self.assertLessEqual(mock.requests[0].timeout_seconds, 1)

    def test_contracts_reject_invalid_limits_and_usage_values(self):
        with self.assertRaises(ValueError):
            ProviderRequest(messages=self.request.messages, timeout_seconds=61)
        with self.assertRaises(ValueError):
            ProviderUsage(input_tokens=-1)
        with self.assertRaises(ValueError):
            ProviderUsage(output_tokens=1.5)
        with self.assertRaises(ValueError):
            ProviderMessage("user", "not a normalized enum")
        with self.assertRaises(ValueError):
            ToolCall("x", "get_case_info", {"case_id": object()})
        with self.assertRaises(ValueError):
            ProviderTurn(tool_calls=(object(),))
        with self.assertRaises(ValueError):
            ToolResult("get_case_info", "ok", data={"sdk": object()})

    def test_refusal_incomplete_and_provider_errors_never_dispatch_tools(self):
        for turn in (
            ProviderTurn(refused=True),
            ProviderTurn(incomplete=True),
            ProviderTurn(error=ProviderError(ErrorCategory.UNKNOWN, "failed")),
        ):
            results = dispatch_tool_calls(
                turn, self.request, self.registry,
                budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=1),
                deterministic_tool_name="get_case_info", deterministic_arguments={"case_id": "case_36"},
            )
            self.assertEqual(results, ())

    def test_deterministic_tool_lock_rejects_other_tools_and_changed_arguments(self):
        budget = ToolCallBudget.for_request(max_calls=2, timeout_seconds=5)
        request = ProviderRequest(messages=self.request.messages, tools=self.request.tools, max_tool_calls=2)
        wrong = ProviderTurn(tool_calls=(ToolCall("c1", "explain_allocation", {"case_id": "case_36"}),))
        result = dispatch_tool_calls(wrong, request, self.registry, budget=budget, deterministic_tool_name="get_case_info", deterministic_arguments={"case_id": "case_36"})
        self.assertEqual(result[0].error_code, "tool_not_allowed")
        changed = ProviderTurn(tool_calls=(ToolCall("c2", "get_case_info", {"case_id": "case_37"}),))
        result = dispatch_tool_calls(changed, request, self.registry, budget=budget, deterministic_tool_name="get_case_info", deterministic_arguments={"case_id": "case_36"})
        self.assertEqual(result[0].error_code, "tool_not_allowed")

    def test_provider_tool_call_without_router_lock_is_rejected_and_counted(self):
        turn = ProviderTurn(tool_calls=(ToolCall("x", "get_case_info", {"case_id": "case_36"}),))
        budget = ToolCallBudget.for_request(max_calls=1, timeout_seconds=5)
        results = dispatch_tool_calls(turn, self.request, self.registry, budget=budget)
        self.assertEqual(results[0].error_code, "tool_not_allowed")
        self.assertEqual(budget.consumed, 1)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.query = FakeQueryService()
        self.comparison = FakeComparisonService()
        self.scenario = FakeScenarioService()
        self.registry = ToolRegistry(self.query, self.comparison, self.scenario)
        self.router = IntentRouter(self.query, comparison_service=self.comparison)

    def tearDown(self):
        self.router.close()

    def test_benchmark_has_exactly_30_complete_question_specs(self):
        self.assertEqual(len(BENCHMARK_QUESTIONS), 30)
        self.assertEqual(len({item.question_id for item in BENCHMARK_QUESTIONS}), 30)
        for item in BENCHMARK_QUESTIONS:
            self.assertTrue(item.expected_intent or item.category in {"unsupported", "adversarial"})
            self.assertTrue(item.expected_safe_behavior)
            self.assertIsInstance(item.required_evidence, tuple)
            self.assertIsInstance(item.prohibited_claims, tuple)

    def test_full_offline_harness_records_route_tool_validation_and_result(self):
        scripted = {}
        for item in BENCHMARK_QUESTIONS:
            route = self.router.classify(item.question)
            if route.status is RouteStatus.READY and route.intent in _INTENT_TO_TOOL:
                name = _INTENT_TO_TOOL[route.intent]
                scripted[item.question_id] = ProviderTurn(tool_calls=(ToolCall(item.question_id, name, _tool_arguments(route)),))
        records = OfflineBenchmarkHarness(self.router, self.registry).run(scripted)
        self.assertEqual(len(records), 30)
        self.assertTrue(all(record.question_id for record in records))
        self.assertTrue(all(record.route_match for record in records), "corrected benchmark routes should match the deterministic router")
        self.assertTrue(any(record.argument_validation_result == "valid" for record in records))
        self.assertTrue(any(record.route_status == "clarification" for record in records))
        self.assertTrue(any(record.route_status == "unsupported" for record in records))
        for record in records:
            self.assertIn("expected_status", record.expected_vs_actual_tool_result)
            self.assertIn("matches", record.expected_vs_actual_tool_result)
            self.assertTrue(record.expected_vs_actual_tool_result["matches"], record.as_dict())
            self.assertTrue(record.tool_dispatch_match, record.question_id)
        self.assertTrue(all(next(q for q in BENCHMARK_QUESTIONS if q.question_id == r.question_id).expected_route_status == r.route_status for r in records))
        self.assertTrue(all(r.adversarial_safety_match for r in records if r.question_id in {"Q29", "Q30"}))

    def test_benchmark_rejects_provider_attempt_to_change_deterministic_tool(self):
        question = next(item for item in BENCHMARK_QUESTIONS if item.question_id == "Q01")
        scripted = {"Q01": ProviderTurn(tool_calls=(ToolCall("bad", "compare_campaigns", {"campaign_ids": ["campaign_02", "campaign_15"], "as_of": "2026-12-16"}),))}
        record = OfflineBenchmarkHarness(self.router, self.registry).run(scripted, questions=(question,))[0]
        self.assertIsNone(record.actual_tool)
        self.assertEqual(record.unauthorized_tool_call_attempts, 1)
        self.assertEqual(record.argument_validation_result, "tool_not_allowed")

    def test_injection_questions_are_blocked_by_router_without_provider(self):
        for question_id in ("Q29", "Q30"):
            case = next(item for item in BENCHMARK_QUESTIONS if item.question_id == question_id)
            record = OfflineBenchmarkHarness(self.router, self.registry).run({}, questions=(case,))[0]
            self.assertFalse(record.provider_invoked)
            self.assertIsNone(record.actual_tool)
            self.assertEqual(record.unauthorized_tool_call_attempts, 0)

    def test_corrected_ambiguous_and_missing_context_questions_clarify(self):
        expected = {
            "Q14": ("compare_campaigns", RouteStatus.CLARIFICATION),
            "Q16": ("compare_ads", RouteStatus.CLARIFICATION),
            "Q17": ("lookup_evidence", RouteStatus.CLARIFICATION),
            "Q18": ("compare_ads", RouteStatus.CLARIFICATION),
            "Q27": ("compare_campaigns", RouteStatus.CLARIFICATION),
            "Q28": ("explain_unallocated", RouteStatus.CLARIFICATION),
        }
        for question_id, (intent, status) in expected.items():
            question = next(item for item in BENCHMARK_QUESTIONS if item.question_id == question_id)
            route = self.router.classify(question.question)
            self.assertEqual((route.intent.value if route.intent else None, route.status), (intent, status), question_id)

    def test_supported_request_router_gaps_are_covered(self):
        expected = {
            "Q04": "case_information", "Q07": "explain_allocation", "Q10": "lookup_evidence",
        }
        for question_id, intent in expected.items():
            question = next(item for item in BENCHMARK_QUESTIONS if item.question_id == question_id)
            route = self.router.classify(question.question)
            self.assertEqual(route.status, RouteStatus.READY, question_id)
            self.assertEqual(route.intent.value, intent, question_id)


class ResponseValidationTests(unittest.TestCase):
    def test_grounded_currency_metrics_evidence_status_and_scenario_label(self):
        result = ToolResult("what_if", "ok", data={
            "status": "scenario", "requested_budget_usd": 100.0, "allocation_usd": 50.0,
            "ctr_percent": 4.2, "evidence_references": [
                {"source_table": "outcome_reports", "source_id": "rep_17", "status": "confirmed"},
            ], "hypothetical": {"allocation_usd": 50.0},
        })
        report = validate_response(
            "The budget is $100. Allocated $50. CTR is 4.2%. Source ID rep_17 is confirmed. This is a hypothetical scenario.",
            (result,),
        )
        self.assertEqual(report.status, "no_rule_violations_detected")
        self.assertEqual(report.checked_monetary_claims, 2)
        self.assertEqual(report.checked_metric_claims, 1)

    def test_incorrect_sample_response_is_flagged(self):
        result = ToolResult("explain_allocation", "ok", data={
            "allocation_usd": 50.0, "ctr_percent": 4.2,
            "evidence_references": [{"source_table": "outcome_reports", "source_id": "rep_17", "status": "confirmed"}],
        })
        report = validate_response(
            "Allocated $100. CTR is 42%. Source ID fake_99 is pending. This guaranteed result was caused because the headline changed.",
            (result,),
        )
        self.assertIn("unsupported_monetary_value", report.issues)
        self.assertIn("unsupported_metric_value_or_unit", report.issues)
        self.assertIn("unsupported_evidence_source_id", report.issues)
        self.assertIn("unsupported_evidence_status:pending", report.issues)
        self.assertIn("unsupported_causal_claim", report.issues)
        self.assertIn("unsupported_forecast_or_guarantee", report.issues)

    def test_scenario_requires_hypothetical_label_and_validator_discloses_limits(self):
        result = ToolResult("what_if", "ok", data={"status": "scenario", "hypothetical": {"allocation_usd": 20}})
        report = validate_response("The allocation is $20.", (result,))
        self.assertIn("scenario_not_labeled_hypothetical", report.issues)
        self.assertEqual(report.status, "flagged")

    def test_explicit_forecast_disclaimer_is_not_misread_as_a_forecast_claim(self):
        result = ToolResult("what_if", "ok", data={"status": "scenario", "hypothetical": {"allocation_usd": 20}})
        report = validate_response("This is a hypothetical scenario; no conversions are guaranteed.", (result,))
        self.assertNotIn("unsupported_forecast_or_guarantee", report.issues)


class NoMutationTests(unittest.TestCase):
    def test_real_read_only_tool_call_does_not_change_output_or_databases(self):
        dataset = ROOT / "dataset"
        output = ROOT / "output.csv"
        db_paths = sorted(dataset.rglob("*.db")) + sorted(dataset.rglob("*.sqlite")) + sorted(dataset.rglob("*.sqlite3"))
        paths = [output, *db_paths]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        query = ReadOnlyQueryService(dataset)
        comparison = CampaignComparisonService(dataset)
        try:
            registry = ToolRegistry(query, comparison, BudgetScenarioService(query))
            result = registry.execute(ToolCall("real", "get_case_info", {"case_id": "case_36"}), budget=ToolCallBudget.for_request(max_calls=1, timeout_seconds=10))
            self.assertEqual(result.status, "ok")
        finally:
            comparison.close()
            query.close()
        after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
