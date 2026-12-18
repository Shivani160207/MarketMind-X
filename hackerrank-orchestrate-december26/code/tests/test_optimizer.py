from __future__ import annotations

from pathlib import Path
import json
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from data_foundation import EvidenceRecord, EligibilityError  # noqa: E402
from optimizer import BudgetOptimizer, CapacityLedger, _cents  # noqa: E402


def record(table: str, source_id: str, data: dict) -> EvidenceRecord:
    return EvidenceRecord(table, source_id, data)


def base_request(**updates):
    request = {
        "case_id": "case_x",
        "campaign_id": "campaign_x",
        "as_of": "2026-06-05",
        "budget_usd": 100,
        "objective": "cost_per_outcome",
        "success_event": "qualified_order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "quality_failure_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10,
    }
    request.update(updates)
    return request


def base_inputs(*, with_limits: bool = True):
    scopes = [
        record("case_scopes", "scope_1", {
            "scope_id": "scope_1", "case_id": "case_x", "eligible": 1,
            "max_spend_usd": 60,
        }),
        record("case_scopes", "scope_2", {
            "scope_id": "scope_2", "case_id": "case_x", "eligible": 1,
            "max_spend_usd": 40,
        }),
        record("case_scopes", "peer_scope", {
            "scope_id": "peer_scope", "case_id": None, "eligible": None,
            "max_spend_usd": None,
        }),
    ]
    ads = [
        record("ads", "ad_a", {
            "ad_id": "ad_a", "campaign_id": "campaign_x", "ad_source": "campaign",
        }),
        record("ads", "ad_b", {
            "ad_id": "ad_b", "campaign_id": "campaign_x", "ad_source": "campaign",
        }),
        record("ads", "peer_ad", {
            "ad_id": "peer_ad", "campaign_id": "campaign_x", "ad_source": "peer",
        }),
    ]
    delivery_specs = [
        ("d_a1", "scope_1", "ad_a", 50),
        ("d_b1", "scope_1", "ad_b", 40),
        ("d_a2", "scope_2", "ad_a", 30),
        ("d_peer", "peer_scope", "ad_a", 20),
    ]
    deliveries = [
        record("delivery_report", delivery_id, {
            "delivery_id": delivery_id,
            "scope_id": scope_id,
            "ad_id": ad_id,
            "delivery_date": "2026-06-01",
            "impressions": 1000,
            "clicks": 100,
            "spend_usd": spend,
        })
        for delivery_id, scope_id, ad_id, spend in delivery_specs
    ]
    outcomes = [
        record("outcome_reports", f"out_{delivery_id}", {
            "report_id": f"out_{delivery_id}",
            "delivery_id": delivery_id,
            "event": "qualified_order",
            "stage": "outcome",
            "count": count,
            "reported_on": "2026-06-02",
            "settles_on": None,
            "measurement_definition": "settled qualifying orders",
        })
        for delivery_id, count in (("d_a1", 10), ("d_b1", 5), ("d_a2", 8), ("d_peer", 9))
    ]
    secondary = [
        record("secondary_reports", f"sec_{delivery_id}", {
            "report_id": f"sec_{delivery_id}",
            "delivery_id": delivery_id,
            "metric": "quality_failure_rate",
            "numerator": 1,
            "denominator": 20,
            "window_days": 7,
            "reported_on": "2026-06-02",
            "settles_on": None,
        })
        for delivery_id, _, _, _ in delivery_specs
    ]
    limits = []
    if with_limits:
        limits = [
            record("ad_limits", "limit_a1", {
                "limit_id": "limit_a1", "scope_id": "scope_1", "ad_id": "ad_a",
                "max_spend_usd": 25, "remaining_capacity": None,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            }),
            record("ad_limits", "limit_b1", {
                "limit_id": "limit_b1", "scope_id": "scope_1", "ad_id": "ad_b",
                "max_spend_usd": 0, "remaining_capacity": None,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            }),
            record("ad_limits", "limit_a2", {
                "limit_id": "limit_a2", "scope_id": "scope_2", "ad_id": "ad_a",
                "max_spend_usd": 30, "remaining_capacity": None,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            }),
        ]
    return {
        "scopes": scopes,
        "ads": ads,
        "deliveries": deliveries,
        "outcome_reports": outcomes,
        "secondary_reports": secondary,
        "ad_limits": limits,
    }


class CandidateGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.optimizer = BudgetOptimizer()
        self.request = base_request()
        self.inputs = base_inputs()

    def test_only_case_scoped_campaign_ads_generate_candidates(self) -> None:
        candidates = self.optimizer.generate_candidates(self.request, **self.inputs)
        self.assertEqual(
            {(candidate.ad_variant_id, candidate.scope_id) for candidate in candidates},
            {("ad_a", "scope_1"), ("ad_b", "scope_1"), ("ad_a", "scope_2"), ("ad_b", "scope_2")},
        )
        self.assertNotIn("peer_ad", {candidate.ad_variant_id for candidate in candidates})
        self.assertNotIn("peer_scope", {candidate.scope_id for candidate in candidates})
        self.assertTrue(all(candidate.evidence_records for candidate in candidates))

    def test_currency_conversion_tolerates_float_noise_but_rejects_subcents(self) -> None:
        self.assertEqual(_cents(880.1600000000001), 88016)
        with self.assertRaises(ValueError):
            _cents("10.001")

    def test_spend_caps_scope_caps_and_disqualifying_ad_limits_apply(self) -> None:
        candidates = self.optimizer.generate_candidates(self.request, **self.inputs)
        by_key = {candidate.key: candidate for candidate in candidates}
        self.assertTrue(by_key[("ad_a", "scope_1")].allocatable)
        self.assertEqual(by_key[("ad_a", "scope_1")].spend_cap_cents, 2500)
        self.assertFalse(by_key[("ad_b", "scope_1")].allocatable)
        self.assertIn("ad_spend_limit_is_zero", by_key[("ad_b", "scope_1")].reasons)
        self.assertEqual(by_key[("ad_a", "scope_2")].spend_cap_cents, 3000)

    def test_missing_spend_cap_is_not_treated_as_unlimited(self) -> None:
        inputs = base_inputs(with_limits=False)
        inputs["scopes"][0] = record("case_scopes", "scope_1", {
            "scope_id": "scope_1", "case_id": "case_x", "eligible": 1,
            "max_spend_usd": None,
        })
        candidates = self.optimizer.generate_candidates(self.request, **inputs)
        blocked = [candidate for candidate in candidates if candidate.scope_id == "scope_1"]
        self.assertTrue(blocked)
        self.assertTrue(all(not candidate.allocatable for candidate in blocked))
        self.assertTrue(all("scope_spend_cap_missing" in candidate.reasons for candidate in blocked))


class ConstraintAndEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.optimizer = BudgetOptimizer()
        self.request = base_request()
        self.inputs = base_inputs()

    def test_secondary_equality_passes_for_both_operators(self) -> None:
        for operator in ("<=", ">="):
            with self.subTest(operator=operator):
                request = base_request(secondary_operator=operator, secondary_limit_pct=5)
                candidates = self.optimizer.generate_candidates(request, **self.inputs)
                by_key = {candidate.key: candidate for candidate in candidates}
                self.assertTrue(by_key[("ad_a", "scope_1")].allocatable)
                self.assertTrue(by_key[("ad_a", "scope_1")].secondary.meets_limit)

    def test_secondary_failure_blocks_spend(self) -> None:
        inputs = base_inputs()
        inputs["secondary_reports"] = [
            record("secondary_reports", f"sec_{delivery_id}", {
                "report_id": f"sec_{delivery_id}", "delivery_id": delivery_id,
                "metric": "quality_failure_rate", "numerator": 3, "denominator": 20,
                "window_days": 7, "reported_on": "2026-06-02", "settles_on": None,
            })
            for delivery_id in ("d_a1", "d_b1", "d_a2", "d_peer")
        ]
        candidates = self.optimizer.generate_candidates(self.request, **inputs)
        self.assertTrue(all(not candidate.allocatable for candidate in candidates))
        delivery_candidates = [candidate for candidate in candidates if candidate.performance.delivery_records]
        self.assertTrue(delivery_candidates)
        self.assertTrue(all("secondary_limit_failed" in candidate.reasons for candidate in delivery_candidates))

    def test_pending_secondary_and_primary_measurements_are_not_funded(self) -> None:
        inputs = base_inputs()
        inputs["secondary_reports"] = [
            record("secondary_reports", "pending", {
                "report_id": "pending", "delivery_id": "d_a1", "metric": "quality_failure_rate",
                "numerator": None, "denominator": 20, "window_days": 7,
                "reported_on": "2026-06-04", "settles_on": "2026-06-08",
            })
        ]
        candidates = self.optimizer.generate_candidates(self.request, **inputs)
        by_key = {candidate.key: candidate for candidate in candidates}
        self.assertFalse(by_key[("ad_a", "scope_1")].allocatable)
        self.assertEqual(by_key[("ad_a", "scope_1")].secondary.metric.status, "pending")

        no_outcome_inputs = base_inputs()
        no_outcome_inputs["outcome_reports"] = []
        no_primary = self.optimizer.generate_candidates(self.request, **no_outcome_inputs)
        self.assertTrue(all(not item.allocatable for item in no_primary))
        self.assertTrue(all(item.evidence_class == "insufficient_measurement" for item in no_primary))

    def test_capacity_requires_explicit_reservation_and_is_checked_cumulatively(self) -> None:
        inputs = base_inputs()
        inputs["ad_limits"] = [
            record("ad_limits", "cap_limit", {
                "limit_id": "cap_limit", "scope_id": "scope_1", "ad_id": "ad_a",
                "max_spend_usd": 25, "remaining_capacity": 2,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            })
        ]
        no_reservation = self.optimizer.generate_candidates(self.request, **inputs)
        candidate = next(item for item in no_reservation if item.key == ("ad_a", "scope_1"))
        self.assertFalse(candidate.allocatable)
        self.assertTrue(any("capacity_units_not_provided" in reason for reason in candidate.reasons))

        with_reservation = self.optimizer.generate_candidates(
            self.request, **inputs, capacity_units_per_allocation={("ad_a", "scope_1"): 2}
        )
        reserved = next(item for item in with_reservation if item.key == ("ad_a", "scope_1"))
        self.assertTrue(reserved.allocatable)
        ledger = CapacityLedger({reserved.key: reserved.capacity_remaining})
        ledger.reserve(reserved.key, 1)
        with self.assertRaises(EligibilityError):
            ledger.reserve(reserved.key, 2)

        over_capacity = self.optimizer.generate_candidates(
            self.request, **inputs, capacity_units_per_allocation={("ad_a", "scope_1"): 3}
        )
        rejected = next(item for item in over_capacity if item.key == ("ad_a", "scope_1"))
        self.assertFalse(rejected.allocatable)
        self.assertIn("requested_capacity_exceeds_remaining_capacity", rejected.reasons)
        fractional = self.optimizer.generate_candidates(
            self.request, **inputs, capacity_units_per_allocation={("ad_a", "scope_1"): 1.5}
        )
        fractional_candidate = next(item for item in fractional if item.key == ("ad_a", "scope_1"))
        self.assertFalse(fractional_candidate.allocatable)
        self.assertIn("capacity_reservation_must_be_a_whole_number", fractional_candidate.reasons)

    def test_recommended_and_hard_capacity_ceilings_respect_unit_reservations(self) -> None:
        inputs = base_inputs()
        inputs["scopes"] = inputs["scopes"][:1]
        inputs["ads"] = inputs["ads"][:1]
        inputs["deliveries"] = inputs["deliveries"][:1]
        inputs["outcome_reports"] = inputs["outcome_reports"][:1]
        inputs["secondary_reports"] = inputs["secondary_reports"][:1]
        inputs["ad_limits"] = [record("ad_limits", "unit_cap", {
            "limit_id": "unit_cap", "scope_id": "scope_1", "ad_id": "ad_a",
            "max_spend_usd": 25, "remaining_capacity": 1,
            "effective_on": "2026-06-01", "reported_on": "2026-06-01",
        })]
        result = self.optimizer.optimize(
            self.request, **inputs,
            capacity_units_per_allocation={("ad_a", "scope_1"): 1},
        )
        self.assertEqual(result.recommendation.allocated_budget_usd, 25)
        self.assertEqual(result.hard_valid_capacity_usd, 25)
        self.assertLessEqual(
            result.recommendation.allocations[0].candidate.capacity_units_reserved,
            result.recommendation.allocations[0].candidate.capacity_remaining,
        )


class ObjectiveAndScenarioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.optimizer = BudgetOptimizer()

    def test_all_campaign_objectives_are_supported(self) -> None:
        cases = [
            ("cost_per_outcome", None, "cost_per_outcome"),
            ("max_confirmed_outcomes", None, "max_confirmed_outcomes"),
            ("net_value", 12, "net_value"),
        ]
        for objective, value, expected_name in cases:
            with self.subTest(objective=objective):
                request = base_request(
                    objective=objective,
                    outcome_value_usd=value,
                    incentive_cost_usd=1 if objective == "net_value" else None,
                )
                result = self.optimizer.optimize(request, **base_inputs())
                self.assertEqual(result.objective, objective)
                metric = next(candidate.primary for candidate in result.candidates if candidate.key == ("ad_a", "scope_1"))
                self.assertEqual(metric.name, expected_name)
                self.assertEqual(metric.status, "confirmed")

    def test_objective_ranked_and_hard_capacity_scenarios_reconcile(self) -> None:
        result = self.optimizer.optimize(self.request(), **base_inputs(with_limits=False))
        self.assertEqual(set(result.scenarios), {"objective_ranked_evidence_bounded", "hard_valid_capacity_ceiling"})
        self.assertEqual(result.selected_profile, "objective_ranked_evidence_bounded")
        for scenario in result.scenarios.values():
            total = round(sum(row.allocation_usd for row in scenario.allocations), 2)
            self.assertEqual(round(total + scenario.unallocated_budget_usd, 2), scenario.budget_usd)
            self.assertLessEqual(total, scenario.budget_usd)
        self.assertLessEqual(
            result.recommendation.allocated_budget_usd,
            result.hard_valid_capacity_usd,
        )
        self.assertEqual(result.hard_valid_capacity_usd, 100)
        self.assertEqual(result.recommendation.allocated_budget_usd, 90)
        self.assertEqual(result.recommendation.unallocated_budget_usd, 10)
        self.assertIn("settled historical spend", result.recommendation.policy_reason)
        self.assertIn("not a recommended spend target", result.scenarios["hard_valid_capacity_ceiling"].policy_reason)
        self.assertIn("not a forecast", result.as_dict()["capacity_comparison"]["interpretation"])
        output = result.as_output_record()
        self.assertEqual(
            list(output),
            ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
             "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"],
        )
        json.dumps(output)

    def test_scope_caps_apply_across_ads_in_same_scope(self) -> None:
        inputs = base_inputs(with_limits=False)
        inputs["scopes"][0] = record("case_scopes", "scope_1", {
            "scope_id": "scope_1", "case_id": "case_x", "eligible": 1,
            "max_spend_usd": 60,
        })
        request = base_request(budget_usd=100)
        result = self.optimizer.optimize(request, **inputs)
        for scenario in result.scenarios.values():
            scope_total = sum(
                row.allocation_usd for row in scenario.allocations
                if row.candidate.scope_id == "scope_1"
            )
            self.assertLessEqual(scope_total, 60)

    def test_evidence_envelope_stops_before_higher_hard_capacity(self) -> None:
        inputs = base_inputs()
        inputs["ad_limits"] = [
            record("ad_limits", "tiny_cap", {
                "limit_id": "tiny_cap_a", "scope_id": "scope_1", "ad_id": "ad_a",
                "max_spend_usd": 5, "remaining_capacity": None,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            }),
            record("ad_limits", "tiny_cap_b", {
                "limit_id": "tiny_cap_b", "scope_id": "scope_1", "ad_id": "ad_b",
                "max_spend_usd": 4, "remaining_capacity": None,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            }),
        ]
        # Keep two independently capped, strong candidates whose combined cap is below budget.
        inputs["ads"] = inputs["ads"][:2]
        inputs["scopes"] = inputs["scopes"][:1]
        inputs["deliveries"] = inputs["deliveries"][:2]
        inputs["outcome_reports"] = inputs["outcome_reports"][:2]
        inputs["secondary_reports"] = inputs["secondary_reports"][:2]
        result = self.optimizer.optimize(self.request(), **inputs)
        self.assertEqual(result.selected_profile, "objective_ranked_evidence_bounded")
        self.assertEqual(result.recommendation.allocated_budget_usd, 9)
        self.assertEqual(result.hard_valid_capacity_usd, 9)
        self.assertEqual(result.recommendation.unallocated_budget_usd, 91)

    def test_objective_specific_ranking_changes_allocation_order(self) -> None:
        inputs = base_inputs(with_limits=False)
        request = self.request(budget_usd=60)
        cost = self.optimizer.optimize(request, **inputs)
        volume = self.optimizer.optimize(
            self.request(objective="max_confirmed_outcomes", budget_usd=60), **inputs,
        )
        net = self.optimizer.optimize(
            self.request(objective="net_value", outcome_value_usd=12,
                         incentive_cost_usd=1, budget_usd=60), **inputs,
        )
        self.assertEqual(cost.recommendation.allocations[0].candidate.key, ("ad_a", "scope_2"))
        self.assertEqual(volume.recommendation.allocations[0].candidate.key, ("ad_a", "scope_1"))
        self.assertEqual(net.recommendation.allocations[0].candidate.key, ("ad_a", "scope_2"))
        self.assertEqual(volume.recommendation.allocations[0].allocation_usd, 50)

    def test_missing_net_value_economics_blocks_candidate_and_explains_remainder(self) -> None:
        result = self.optimizer.optimize(
            self.request(objective="net_value", outcome_value_usd=12,
                         incentive_cost_usd=None), **base_inputs(with_limits=False),
        )
        self.assertEqual(result.recommendation.allocations, ())
        self.assertTrue(any("incentive" in reason or "economics" in reason for reason in result.unallocated_reasons))
        self.assertIn("Net-value economics", result.rationale())

    def test_historical_spend_envelope_uses_cutoff_and_settlement(self) -> None:
        inputs = base_inputs(with_limits=False)
        inputs["deliveries"] = [
            row for row in inputs["deliveries"]
            if row.data["delivery_id"] == "d_a1"
        ]
        inputs["outcome_reports"] = [
            record("outcome_reports", "future_settlement", {
                "report_id": "future_settlement", "delivery_id": "d_a1",
                "event": "qualified_order", "stage": "outcome", "count": 10,
                "reported_on": "2026-06-02", "settles_on": "2026-06-08",
            })
        ]
        candidates = self.optimizer.generate_candidates(self.request(), **inputs)
        candidate = next(c for c in candidates if c.key == ("ad_a", "scope_1"))
        self.assertEqual(candidate.primary.status, "pending")
        self.assertEqual(candidate.evidence_spend_cap_cents, 0)
        self.assertFalse(candidate.allocatable)

        inputs["outcome_reports"] = [
            record("outcome_reports", "future_delivery", {
                "report_id": "future_delivery", "delivery_id": "d_a1",
                "event": "qualified_order", "stage": "outcome", "count": 10,
                "reported_on": "2026-06-02", "settles_on": None,
            })
        ]
        inputs["deliveries"] = [
            *inputs["deliveries"],
            record("delivery_report", "future_d", {
                "delivery_id": "future_d", "scope_id": "scope_1", "ad_id": "ad_a",
                "delivery_date": "2026-06-06", "impressions": 1000,
                "clicks": 100, "spend_usd": 999,
            }),
        ]
        visible = self.optimizer.generate_candidates(self.request(), **inputs)
        candidate = next(c for c in visible if c.key == ("ad_a", "scope_1"))
        self.assertEqual(candidate.evidence_spend_cap_cents, 5000)

    def test_unallocated_reason_names_verified_constraint_or_capacity_block(self) -> None:
        inputs = base_inputs(with_limits=False)
        inputs["scopes"] = [record("case_scopes", "scope_x", {
            "scope_id": "scope_x", "case_id": "case_x", "eligible": 1,
            "region": "California", "country": "US", "platform": "Instagram",
            "max_spend_usd": None,
        })]
        result = self.optimizer.optimize(
            self.request(question="Require one California placement."), **inputs,
        )
        self.assertTrue(any("cap" in reason.lower() for reason in result.unallocated_reasons))
        self.assertIn("spending cap", result.rationale())

    def test_no_strong_candidates_leave_budget_unallocated(self) -> None:
        inputs = base_inputs()
        inputs["secondary_reports"] = []
        result = self.optimizer.optimize(self.request(), **inputs)
        self.assertEqual(result.selected_profile, "objective_ranked_evidence_bounded")
        self.assertEqual(result.recommendation.allocations, ())
        self.assertEqual(result.recommendation.unallocated_budget_usd, 100)
        self.assertIn("Leave the $100.00 unallocated", result.rationale())

    def test_multiple_ads_and_scopes_return_source_backed_allocations(self) -> None:
        result = self.optimizer.optimize(self.request(), **base_inputs())
        self.assertTrue(result.recommendation.allocations)
        for allocation in result.recommendation.allocations:
            self.assertTrue(allocation.candidate.evidence_records)
            self.assertLessEqual(allocation.allocation_usd, allocation.candidate.spend_cap_cents / 100)
        refs = result.as_output_record()["evidence_refs_json"]
        self.assertTrue(refs)
        self.assertTrue(all("source_id" in row and "detail" in row for row in refs))

    def request(self, **updates):
        return base_request(**updates)


if __name__ == "__main__":
    unittest.main()
