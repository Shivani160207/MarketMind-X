from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from data_foundation import EvidenceRecord  # noqa: E402
from query_service import ReadOnlyQueryService  # noqa: E402
from scenario_service import BudgetScenarioService, ScenarioInputError  # noqa: E402


class BudgetScenarioServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.query_service = ReadOnlyQueryService(REPO_DIR / "dataset")
        cls.service = BudgetScenarioService(cls.query_service)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.query_service.close()

    def test_alternative_budget_increase_and_decrease_reconcile(self) -> None:
        increase = self.service.what_if("case_36", change_pct=20)
        decrease = self.service.what_if("case_36", change_pct=-20)
        self.assertEqual(increase["status"], "scenario")
        self.assertEqual(increase["hypothetical"]["budget_usd"], 150.0)
        self.assertEqual(decrease["hypothetical"]["budget_usd"], 100.0)
        for result in (increase, decrease):
            hypothetical = result["hypothetical"]
            self.assertAlmostEqual(hypothetical["allocated_budget_usd"] + hypothetical["unallocated_budget_usd"], hypothetical["budget_usd"], places=2)
            self.assertIn("not a forecast", result["scenario_label"])
            self.assertIsNone(result["performance_forecast"])

    def test_alternative_objective_uses_existing_optimizer(self) -> None:
        result = self.service.what_if("case_36", objective="max_confirmed_outcomes")
        self.assertEqual(result["current"]["objective"], "net_value")
        self.assertEqual(result["hypothetical"]["objective"], "max_confirmed_outcomes")
        self.assertIn("rationale", result["hypothetical"])

    def test_budget_and_objective_can_change_together(self) -> None:
        result = self.service.what_if("case_36", budget_usd=110, objective="cost_per_outcome")
        self.assertEqual(result["hypothetical"]["budget_usd"], 110.0)
        self.assertEqual(result["hypothetical"]["objective"], "cost_per_outcome")

    def test_scope_and_ad_limits_bound_hypothetical_allocations(self) -> None:
        original = self.query_service._evidence
        evidence = original(self.query_service._requests_by_id["case_36"])
        evidence["ad_limits"] = [*evidence["ad_limits"], EvidenceRecord(
            "ad_limits", "test_ad_limit_40", {
                "limit_id": "test_ad_limit_40", "ad_id": "ad_09", "scope_id": "scope_1379",
                "effective_on": "2026-12-16", "reported_on": "2026-12-16",
                "max_spend_usd": 40.0, "remaining_capacity": None, "blocked": 0,
            },
        )]
        with patch.object(self.query_service, "_evidence", return_value=evidence):
            result = self.service.what_if("case_36", budget_usd=500)
        for allocation in result["hypothetical"]["allocations"]:
            if allocation["ad_variant_id"] == "ad_09" and allocation["scope"]["scope_id"] == "scope_1379":
                self.assertLessEqual(allocation["allocation_usd"], 40.0)
        self.assertLessEqual(result["hypothetical"]["allocated_budget_usd"], 125.0)

    def test_invalid_or_ambiguous_scenario_parameters_are_rejected(self) -> None:
        for kwargs in (
            {"objective": "roas"}, {"budget_usd": -1}, {"budget_usd": 100, "change_pct": 10},
            {"change_pct": -100.1}, {}, {"change_pct": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ScenarioInputError):
                self.service.what_if("case_36", **kwargs)

    def test_scenarios_do_not_mutate_output_or_databases(self) -> None:
        paths = [REPO_DIR / "output.csv", *(REPO_DIR / "dataset" / name for name in (
            "ads.sqlite", "case_scopes.sqlite", "delivery_report.sqlite", "outcome_reports.sqlite",
            "secondary_reports.sqlite", "ad_limits.sqlite", "ab_tests.sqlite", "video_segment_metrics.sqlite",
        ))]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.service.what_if("case_36", budget_usd=150)
        self.service.what_if("case_36", objective="cost_per_outcome")
        after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
