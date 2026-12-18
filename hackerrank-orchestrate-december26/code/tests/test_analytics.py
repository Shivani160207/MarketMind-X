from __future__ import annotations

from pathlib import Path
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from analytics import (  # noqa: E402
    analyze_objective,
    analyze_performance,
    analyze_secondary_metric,
    compare_ab_tests,
    evaluate_limit,
    sensitivity_analysis,
)
from data_foundation import EvidenceRecord  # noqa: E402


def delivery(delivery_id: str, *, impressions: int = 1000, clicks: int = 100, spend: float = 50) -> EvidenceRecord:
    return EvidenceRecord(
        "delivery_report",
        delivery_id,
        {
            "delivery_id": delivery_id,
            "scope_id": "scope_1",
            "ad_id": "ad_1",
            "delivery_date": "2026-06-01",
            "impressions": impressions,
            "clicks": clicks,
            "spend_usd": spend,
        },
    )


def outcome(
    report_id: str,
    delivery_id: str,
    *,
    count: int | None,
    event: str = "qualified_order",
    stage: str = "outcome",
    reported_on: str = "2026-06-02",
    settles_on: str | None = None,
) -> EvidenceRecord:
    return EvidenceRecord(
        "outcome_reports",
        report_id,
        {
            "report_id": report_id,
            "delivery_id": delivery_id,
            "event": event,
            "stage": stage,
            "count": count,
            "reported_on": reported_on,
            "settles_on": settles_on,
            "measurement_definition": None,
        },
    )


def secondary(
    report_id: str,
    delivery_id: str,
    *,
    numerator: int | None,
    denominator: int | None,
    window_days: int = 7,
    reported_on: str = "2026-06-02",
    settles_on: str | None = None,
) -> EvidenceRecord:
    return EvidenceRecord(
        "secondary_reports",
        report_id,
        {
            "report_id": report_id,
            "delivery_id": delivery_id,
            "metric": "review_failure_rate",
            "numerator": numerator,
            "denominator": denominator,
            "window_days": window_days,
            "reported_on": reported_on,
            "settles_on": settles_on,
        },
    )


class PerformanceMetricTests(unittest.TestCase):
    def test_metrics_use_expected_formulas_and_source_trace(self) -> None:
        d1, d2 = delivery("delivery_a"), delivery("delivery_b", impressions=500, clicks=50, spend=25)
        reports = [
            outcome("out_a", "delivery_a", count=20),
            outcome("out_b", "delivery_b", count=10),
            outcome("fun_a", "delivery_a", count=50, event="landing_page_view", stage="funnel"),
            outcome("fun_b", "delivery_b", count=20, event="landing_page_view", stage="funnel"),
        ]
        analysis = analyze_performance(
            [d1, d2], reports, success_event="qualified_order", as_of="2026-06-05"
        )
        self.assertEqual(analysis["impressions"].value, 1500)
        self.assertAlmostEqual(analysis["click_through_rate"].value, 10)
        self.assertAlmostEqual(analysis["cost_per_click"].value, 0.5)
        self.assertAlmostEqual(analysis["conversion_rate"].value, 20)
        self.assertAlmostEqual(analysis["cost_per_qualifying_outcome"].value, 2.5)
        self.assertAlmostEqual(analysis["cost_per_thousand_impressions"].value, 50)
        self.assertEqual(analysis.outcomes.qualifying_outcomes.value, 30)
        self.assertEqual(analysis.outcomes.funnel_events["landing_page_view"].value, 70)
        metric = analysis["cost_per_qualifying_outcome"]
        self.assertIn({"source_table": "delivery_report", "source_id": "delivery_a"}, metric.source_refs)
        self.assertIn({"source_table": "outcome_reports", "source_id": "out_a"}, metric.source_refs)
        self.assertEqual(metric.inputs["denominator"], 30)

    def test_latest_replacement_snapshot_prevents_duplicate_outcome_counting(self) -> None:
        rows = [
            outcome("old_snapshot", "delivery_a", count=20, reported_on="2026-06-02"),
            outcome("replacement", "delivery_a", count=12, reported_on="2026-06-04"),
        ]
        analysis = analyze_performance(
            [delivery("delivery_a")], rows, success_event="qualified_order", as_of="2026-06-05"
        )
        self.assertEqual(analysis.outcomes.qualifying_outcomes.value, 12)
        self.assertEqual(
            [ref["source_id"] for ref in analysis.outcomes.qualifying_outcomes.source_refs if ref["source_table"] == "outcome_reports"],
            ["replacement"],
        )

    def test_funnel_event_is_not_used_as_qualifying_outcome(self) -> None:
        analysis = analyze_performance(
            [delivery("delivery_a")],
            [outcome("funnel_only", "delivery_a", count=40, event="qualified_order", stage="funnel")],
            success_event="qualified_order",
            as_of="2026-06-05",
        )
        self.assertIsNone(analysis.outcomes.qualifying_outcomes.value)
        self.assertEqual(analysis.outcomes.qualifying_outcomes.status, "unavailable")
        self.assertEqual(analysis.outcomes.funnel_events["qualified_order"].value, 40)

    def test_pending_latest_outcome_stays_pending_and_does_not_fall_back(self) -> None:
        analysis = analyze_performance(
            [delivery("delivery_a")],
            [
                outcome("settled_old", "delivery_a", count=4, reported_on="2026-06-02"),
                outcome(
                    "pending_new", "delivery_a", count=None, reported_on="2026-06-04",
                    settles_on="2026-06-08",
                ),
            ],
            success_event="qualified_order",
            as_of="2026-06-05",
        )
        self.assertIsNone(analysis.outcomes.qualifying_outcomes.value)
        self.assertEqual(analysis.outcomes.qualifying_outcomes.status, "pending")
        self.assertIsNone(analysis["cost_per_qualifying_outcome"].value)
        self.assertEqual(analysis["cost_per_qualifying_outcome"].status, "pending")

    def test_zero_delivery_denominators_are_unavailable(self) -> None:
        analysis = analyze_performance(
            [delivery("zero_delivery", impressions=0, clicks=0, spend=0)],
            [outcome("zero_outcome", "zero_delivery", count=0)],
            success_event="qualified_order",
            as_of="2026-06-05",
        )
        for metric_name in (
            "click_through_rate",
            "cost_per_click",
            "conversion_rate",
            "cost_per_thousand_impressions",
            "cost_per_qualifying_outcome",
        ):
            self.assertIsNone(analysis[metric_name].value)
            self.assertEqual(analysis[metric_name].status, "unavailable")


class ObjectiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.performance = analyze_performance(
            [delivery("delivery_a", spend=75)],
            [outcome("out_a", "delivery_a", count=30)],
            success_event="qualified_order",
            as_of="2026-06-05",
        )

    def test_cost_per_outcome_objective(self) -> None:
        result = analyze_objective(self.performance, objective="cost_per_outcome")
        self.assertEqual(result.metric.name, "cost_per_outcome")
        self.assertEqual(result.metric.value, 2.5)

    def test_max_confirmed_outcomes_objective(self) -> None:
        result = analyze_objective(self.performance, objective="max_confirmed_outcomes")
        self.assertEqual(result.metric.value, 30)
        self.assertEqual(result.metric.status, "confirmed")

    def test_net_value_uses_only_supplied_values_and_correct_spend(self) -> None:
        result = analyze_objective(
            self.performance,
            objective="net_value",
            outcome_value_usd=10,
            incentive_cost_usd=2,
        )
        self.assertEqual(result.metric.value, 165)
        self.assertEqual(result.metric.inputs["delivery_spend_usd"], 75)
        missing = analyze_objective(self.performance, objective="net_value")
        self.assertIsNone(missing.metric.value)
        self.assertEqual(missing.metric.status, "unavailable")


class SecondaryMetricTests(unittest.TestCase):
    def test_rates_pool_counts_and_both_operators_include_equality(self) -> None:
        records = [
            secondary("sec_a", "delivery_a", numerator=1, denominator=10),
            secondary("sec_b", "delivery_b", numerator=3, denominator=10),
        ]
        le = analyze_secondary_metric(
            records, delivery_ids=["delivery_a", "delivery_b"],
            metric_name="review_failure_rate", as_of="2026-06-05",
            operator="<=", limit=20, expected_window_days=7,
        )
        ge = analyze_secondary_metric(
            records, delivery_ids=["delivery_a", "delivery_b"],
            metric_name="review_failure_rate", as_of="2026-06-05",
            operator=">=", limit=20, expected_window_days=7,
        )
        self.assertEqual(le.metric.value, 20)
        self.assertTrue(le.meets_limit)
        self.assertTrue(ge.meets_limit)
        self.assertIs(type(le.meets_limit), bool)
        self.assertFalse(evaluate_limit(20, "<=", 19.99))
        self.assertFalse(evaluate_limit(20, ">=", 20.01))

    def test_pending_and_partial_windows_do_not_become_zero_or_pass(self) -> None:
        pending = secondary(
            "pending", "delivery_a", numerator=None, denominator=10,
            reported_on="2026-06-04", settles_on="2026-06-08",
        )
        result = analyze_secondary_metric(
            [pending], delivery_ids=["delivery_a"], metric_name="review_failure_rate",
            as_of="2026-06-05", operator="<=", limit=20,
        )
        self.assertIsNone(result.metric.value)
        self.assertEqual(result.metric.status, "pending")
        self.assertIsNone(result.meets_limit)

        partial = analyze_secondary_metric(
            [secondary("short", "delivery_a", numerator=1, denominator=10, window_days=3)],
            delivery_ids=["delivery_a"], metric_name="review_failure_rate",
            as_of="2026-06-05", operator="<=", limit=20, expected_window_days=7,
        )
        self.assertEqual(partial.metric.value, 10)
        self.assertEqual(partial.metric.status, "partial_window")
        self.assertIsNone(partial.meets_limit)

        newer_pending = [
            secondary("settled_old", "delivery_a", numerator=1, denominator=10),
            secondary(
                "pending_new", "delivery_a", numerator=None, denominator=10,
                reported_on="2026-06-04", settles_on="2026-06-08",
            ),
        ]
        latest = analyze_secondary_metric(
            newer_pending, delivery_ids=["delivery_a"], metric_name="review_failure_rate",
            as_of="2026-06-05", operator="<=", limit=20,
        )
        self.assertIsNone(latest.metric.value)
        self.assertEqual(latest.metric.status, "pending")

        incomplete = analyze_secondary_metric(
            [pending], delivery_ids=["delivery_a", "delivery_missing"],
            metric_name="review_failure_rate", as_of="2026-06-05", operator="<=", limit=20,
        )
        self.assertEqual(incomplete.metric.status, "partial_window")
        self.assertIsNone(incomplete.meets_limit)

    def test_zero_denominator_is_unavailable(self) -> None:
        result = analyze_secondary_metric(
            [secondary("zero", "delivery_a", numerator=0, denominator=0)],
            delivery_ids=["delivery_a"], metric_name="review_failure_rate",
            as_of="2026-06-05", operator=">=", limit=0,
        )
        self.assertIsNone(result.metric.value)
        self.assertEqual(result.metric.status, "unavailable")
        self.assertIsNone(result.meets_limit)

    def test_mixed_observation_windows_are_not_reported_as_fully_confirmed(self) -> None:
        result = analyze_secondary_metric(
            [
                secondary("three_day", "delivery_a", numerator=1, denominator=10, window_days=3),
                secondary("seven_day", "delivery_b", numerator=1, denominator=10, window_days=7),
            ],
            delivery_ids=["delivery_a", "delivery_b"], metric_name="review_failure_rate",
            as_of="2026-06-05", operator="<=", limit=10,
        )
        self.assertEqual(result.metric.value, 10)
        self.assertEqual(result.metric.status, "partial_window")
        self.assertIsNone(result.meets_limit)
        self.assertEqual(result.metric.inputs["window_days"], [3, 7])


class ComparisonAndSensitivityTests(unittest.TestCase):
    def test_ab_comparisons_group_arms_and_keep_design_context(self) -> None:
        deliveries = [delivery("a_delivery", spend=50), delivery("b_delivery", spend=50)]
        tests = [
            EvidenceRecord("ab_tests", "cmp:arm_a:a_delivery", {
                "comparison_id": "cmp", "arm_id": "arm_a", "delivery_id": "a_delivery",
                "assignment_method": "Random assignment to arm A", "changed_element": "video opening",
                "held_fixed": "audience, offer, placement", "reported_on": "2026-06-02",
            }),
            EvidenceRecord("ab_tests", "cmp:arm_b:b_delivery", {
                "comparison_id": "cmp", "arm_id": "arm_b", "delivery_id": "b_delivery",
                "assignment_method": "Random assignment to arm B", "changed_element": "video opening",
                "held_fixed": "audience, offer, placement", "reported_on": "2026-06-02",
            }),
        ]
        reports = [
            outcome("oa", "a_delivery", count=10),
            outcome("ob", "b_delivery", count=5),
        ]
        seconds = [
            secondary("sa", "a_delivery", numerator=1, denominator=10),
            secondary("sb", "b_delivery", numerator=2, denominator=10),
        ]
        result = compare_ab_tests(
            tests, deliveries, reports, seconds,
            success_event="qualified_order", objective="cost_per_outcome", as_of="2026-06-05",
            secondary_metric="review_failure_rate", secondary_operator="<=", secondary_limit=10,
            expected_window_days=7,
        )[0]
        self.assertEqual(set(result.arms), {"arm_a", "arm_b"})
        self.assertEqual(result.arms["arm_a"].objective.metric.value, 5)
        self.assertEqual(result.arms["arm_b"].objective.metric.value, 10)
        self.assertEqual(result.arms["arm_a"].changed_elements, ("video opening",))
        self.assertIn("audience, offer, placement", result.arms["arm_a"].held_fixed)
        self.assertIn("descriptive", result.interpretation)
        self.assertFalse(hasattr(result, "causal_effect"))

    def test_ab_arm_secondary_audit_inputs_keep_counts_windows_dates_and_pending(self) -> None:
        deliveries = [delivery("a_delivery"), delivery("b_delivery")]
        tests = [
            EvidenceRecord("ab_tests", f"cmp:arm_{arm}:{delivery_id}", {
                "comparison_id": "cmp", "arm_id": f"arm_{arm}", "delivery_id": delivery_id,
                "assignment_method": "recorded assignment", "changed_element": "opening frame",
                "held_fixed": "audience, offer, placement", "reported_on": "2026-06-02",
            })
            for arm, delivery_id in (("a", "a_delivery"), ("b", "b_delivery"))
        ]
        reports = [outcome("oa", "a_delivery", count=8), outcome("ob", "b_delivery", count=7)]
        seconds = [
            secondary("settled_rate", "a_delivery", numerator=0, denominator=12, window_days=7, reported_on="2026-06-04"),
            secondary("pending_rate", "b_delivery", numerator=3, denominator=15, window_days=7, reported_on="2026-06-04", settles_on="2026-06-08"),
            secondary("future_publication", "a_delivery", numerator=5, denominator=10, reported_on="2026-06-06"),
        ]
        result = compare_ab_tests(
            tests, deliveries, reports, seconds,
            success_event="qualified_order", objective="cost_per_outcome", as_of="2026-06-05",
            secondary_metric="review_failure_rate", secondary_operator="<=", secondary_limit=10,
        )[0]
        settled = result.arms["arm_a"].secondary.metric
        self.assertEqual(settled.value, 0)
        self.assertEqual(settled.status, "confirmed")
        self.assertEqual(settled.inputs["numerator"], 0)
        self.assertEqual(settled.inputs["denominator"], 12)
        self.assertEqual(settled.inputs["window_days"], [7])
        self.assertEqual([row.source_id for row in settled.source_records], ["settled_rate"])
        pending = result.arms["arm_b"].secondary.metric
        self.assertIsNone(pending.value)
        self.assertEqual(pending.status, "pending")
        self.assertIsNone(pending.inputs["numerator"])
        self.assertIsNone(pending.inputs["denominator"])
        self.assertEqual(pending.inputs["window_days"], [7])
        self.assertEqual([row.source_id for row in pending.source_records], ["pending_rate"])
        self.assertEqual(pending.source_records[0].data["denominator"], 15)
        self.assertEqual(pending.source_records[0].data["reported_on"], "2026-06-04")

    def test_sensitivity_uses_fixed_denominator_and_revised_threshold(self) -> None:
        result = sensitivity_analysis(
            numerator=47, denominator=50, operator=">=", threshold=94,
            successes_reclassified=1, revised_threshold=93,
        )
        self.assertEqual(result.baseline_rate.value, 94)
        self.assertEqual(result.scenario_rate.value, 92)
        self.assertTrue(result.baseline_meets_limit)
        self.assertFalse(result.scenario_meets_limit)

    def test_sensitivity_zero_denominator_is_unavailable(self) -> None:
        result = sensitivity_analysis(
            numerator=0, denominator=0, operator="<=", threshold=5,
        )
        self.assertIsNone(result.baseline_rate.value)
        self.assertEqual(result.scenario_rate.status, "unavailable")
        self.assertIsNone(result.scenario_meets_limit)


if __name__ == "__main__":
    unittest.main()
