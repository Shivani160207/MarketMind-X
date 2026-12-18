from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from comparison_service import CampaignComparisonService, ComparisonServiceError  # noqa: E402
from data_foundation import EvidenceRecord  # noqa: E402


def rec(table: str, source_id: str, **data) -> EvidenceRecord:
    return EvidenceRecord(table, source_id, data)


def req(case_id: str, campaign_id: str, *, objective="cost_per_outcome", event="qualified_order", as_of="2026-06-03") -> dict:
    return {
        "case_id": case_id, "campaign_id": campaign_id, "question": "", "as_of": as_of,
        "decision_deadline": as_of, "budget_usd": 100.0, "objective": objective,
        "success_event": event, "outcome_value_usd": None, "incentive_cost_usd": None,
        "secondary_metric": "quality_rate", "secondary_operator": "<=", "secondary_limit_pct": 10.0,
    }


class ComparisonServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CampaignComparisonService(REPO_DIR / "dataset")
        self.requests = [req("case_10", "campaign_02"), req("case_20", "campaign_15")]
        self.service.requests = pd.DataFrame(self.requests)
        self.ads = {
            "campaign_02": [rec("ads", "ad_09", ad_id="ad_09", campaign_id="campaign_02", ad_source="campaign", ad_copy="A")],
            "campaign_15": [rec("ads", "ad_67", ad_id="ad_67", campaign_id="campaign_15", ad_source="campaign", ad_copy="B")],
        }
        self.scopes = {
            "case_10": [rec("case_scopes", "scope_10", scope_id="scope_10", case_id="case_10", eligible=1, max_spend_usd=100)],
            "case_20": [rec("case_scopes", "scope_20", scope_id="scope_20", case_id="case_20", eligible=1, max_spend_usd=100)],
        }
        self.deliveries = [
            rec("delivery_report", "delivery_10", delivery_id="delivery_10", ad_id="ad_09", scope_id="scope_10", delivery_date="2026-06-01", impressions=1000, clicks=100, spend_usd=20),
            rec("delivery_report", "delivery_20", delivery_id="delivery_20", ad_id="ad_67", scope_id="scope_20", delivery_date="2026-06-01", impressions=1000, clicks=100, spend_usd=30),
        ]
        self.outcomes = [
            rec("outcome_reports", "outcome-report_10", report_id="outcome-report_10", delivery_id="delivery_10", event="qualified_order", stage="outcome", count=2, reported_on="2026-06-02", settles_on="2026-06-03", measurement_definition="qualified order"),
            rec("outcome_reports", "outcome-report_20", report_id="outcome-report_20", delivery_id="delivery_20", event="qualified_order", stage="outcome", count=2, reported_on="2026-06-02", settles_on="2026-06-03", measurement_definition="qualified order"),
        ]
        self.stack = ExitStack()
        repo = self.service.repository
        self.stack.enter_context(patch.object(repo, "get_advertisements", side_effect=lambda *, campaign_id=None, ad_ids=None: [row for cid, rows in self.ads.items() if campaign_id is None or cid == campaign_id for row in rows if ad_ids is None or row.source_id in set(ad_ids)]))
        self.stack.enter_context(patch.object(repo, "get_case_scopes", side_effect=lambda case_id: self.scopes.get(case_id, [])))
        self.stack.enter_context(patch.object(repo, "get_deliveries", side_effect=lambda *, scope_ids=None, ad_ids=None, as_of=None: [row for row in self.deliveries if (ad_ids is None or row.data["ad_id"] in set(ad_ids)) and (scope_ids is None or row.data["scope_id"] in set(scope_ids)) and row.data["delivery_date"] <= as_of]))
        self.stack.enter_context(patch.object(repo, "get_outcome_reports", side_effect=lambda delivery_ids, *, as_of, event=None: [row for row in self.outcomes if row.data["delivery_id"] in set(delivery_ids) and row.data["reported_on"] <= as_of and (event is None or row.data["event"] == event)]))
        self.stack.enter_context(patch.object(repo, "get_ad_limits", return_value=[]))

    def tearDown(self) -> None:
        self.stack.close()
        self.service.close()

    def test_confirmed_comparable_campaigns_rank_with_source_references(self) -> None:
        result = self.service.compare_campaigns(["campaign_02", "campaign_15"], as_of="2026-06-03", objective="cost_per_outcome")
        self.assertEqual(result["status"], "compared")
        self.assertEqual([item["entity_id"] for item in result["ranked_entities"]], ["campaign_02", "campaign_15"])
        self.assertEqual(result["entities"][0]["metrics"]["qualifying_outcomes"]["value"], 2)
        self.assertEqual(result["entities"][0]["metrics"]["qualifying_outcomes"]["status"], "confirmed")
        self.assertIn("delivery_report", {ref["source_table"] for ref in result["entities"][0]["evidence_references"]})
        self.assertEqual(result["entities"][0]["measurement_window"]["delivery_start"], "2026-06-01")
        self.assertIn("no causal effect", result["interpretation"])

    def test_different_reporting_windows_are_shown_and_disable_ranking(self) -> None:
        self.deliveries[1] = rec("delivery_report", "delivery_20", delivery_id="delivery_20", ad_id="ad_67", scope_id="scope_20", delivery_date="2026-06-02", impressions=1000, clicks=100, spend_usd=30)
        result = self.service.compare_campaigns(["campaign_02", "campaign_15"], as_of="2026-06-03", objective="cost_per_outcome")
        self.assertEqual(result["status"], "incomparable")
        self.assertIsNone(result["ranked_entities"])
        self.assertTrue(any("windows differ" in reason for reason in result["limitations"]))

    def test_pending_report_is_not_ranked_as_a_confirmed_result(self) -> None:
        row = self.outcomes[0]
        self.outcomes[0] = rec("outcome_reports", row.source_id, **{**row.data, "settles_on": "2026-06-08"})
        result = self.service.compare_campaigns(["campaign_02", "campaign_15"], as_of="2026-06-03", objective="cost_per_outcome")
        self.assertEqual(result["status"], "incomparable")
        self.assertEqual(result["entities"][0]["metrics"]["qualifying_outcomes"]["status"], "pending")
        self.assertIsNone(result["ranked_entities"])

    def test_measured_zero_and_missing_outcomes_remain_distinct(self) -> None:
        self.outcomes[0] = rec("outcome_reports", "zero_report", report_id="zero_report", delivery_id="delivery_10", event="qualified_order", stage="outcome", count=0, reported_on="2026-06-02", settles_on="2026-06-03", measurement_definition="qualified order")
        self.outcomes = self.outcomes[:1]
        result = self.service.compare_campaigns(["campaign_02", "campaign_15"], as_of="2026-06-03", objective="max_confirmed_outcomes")
        metrics = {item["entity_id"]: item["metrics"]["qualifying_outcomes"] for item in result["entities"]}
        self.assertEqual((metrics["campaign_02"]["value"], metrics["campaign_02"]["status"]), (0, "confirmed"))
        self.assertIsNone(metrics["campaign_15"]["value"])
        self.assertEqual(metrics["campaign_15"]["status"], "unavailable")
        self.assertIsNone(result["ranked_entities"])

    def test_incompatible_events_or_objectives_explain_why_not_ranked(self) -> None:
        self.service.requests.loc[self.service.requests["campaign_id"] == "campaign_15", "success_event"] = "paid_order"
        self.service.requests.loc[self.service.requests["campaign_id"] == "campaign_15", "objective"] = "max_confirmed_outcomes"
        result = self.service.compare_campaigns(["campaign_02", "campaign_15"], as_of="2026-06-03")
        self.assertEqual(result["status"], "incomparable")
        self.assertIsNone(result["ranked_entities"])
        self.assertTrue(any("qualifying-event definitions" in reason for reason in result["limitations"]))
        self.assertTrue(any("different or changing declared objectives" in reason for reason in result["limitations"]))

    def test_ads_within_campaign_compare_side_by_side(self) -> None:
        self.service.requests = pd.DataFrame([req("case_10", "campaign_02")])
        self.ads["campaign_02"].append(rec("ads", "ad_10", ad_id="ad_10", campaign_id="campaign_02", ad_source="campaign", ad_copy="C"))
        self.deliveries.append(rec("delivery_report", "delivery_11", delivery_id="delivery_11", ad_id="ad_10", scope_id="scope_10", delivery_date="2026-06-01", impressions=1000, clicks=50, spend_usd=12))
        self.outcomes.append(rec("outcome_reports", "outcome-report_11", report_id="outcome-report_11", delivery_id="delivery_11", event="qualified_order", stage="outcome", count=1, reported_on="2026-06-02", settles_on="2026-06-03", measurement_definition="qualified order"))
        result = self.service.compare_ads("campaign_02", ["ad_09", "ad_10"], as_of="2026-06-03", objective="cost_per_outcome")
        self.assertEqual(result["comparison_type"], "advertisements")
        self.assertEqual({item["entity_id"] for item in result["entities"]}, {"ad_09", "ad_10"})
        self.assertTrue(all("click_through_rate" in item["metrics"] for item in result["entities"]))

    def test_unsupported_objective_and_unknown_ad_are_rejected_structurally(self) -> None:
        invalid = self.service.compare_campaigns(["campaign_02", "campaign_15"], as_of="2026-06-03", objective="roas")
        self.assertEqual(invalid["status"], "invalid")
        with self.assertRaises(ComparisonServiceError):
            self.service.compare_ads("campaign_02", ["ad_09", "ad_missing"], as_of="2026-06-03")

    def test_invalid_campaign_and_date_inputs_are_rejected(self) -> None:
        with self.assertRaises(ComparisonServiceError):
            self.service.compare_campaigns(["campaign_unknown", "campaign_15"], as_of="2026-06-03")
        with self.assertRaises(ComparisonServiceError):
            self.service.compare_campaigns(["campaign_02", "campaign_15"], as_of="not-a-date")


if __name__ == "__main__":
    unittest.main()
