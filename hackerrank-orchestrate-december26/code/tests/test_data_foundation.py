from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from data_foundation import (  # noqa: E402
    CampaignBriefLoader,
    DatabaseManager,
    DataValidationError,
    EligibilityError,
    EvidenceRepository,
    EvidenceRecord,
    applicable_ad_limits,
    current_ad_limit,
    load_requests,
    record_status,
    validate_allocation,
    validate_client_scope,
)


DATASET = REPO_ROOT / "dataset"


class DatabaseConnectionTests(unittest.TestCase):
    def test_all_eight_connections_open_read_only_and_are_reused(self) -> None:
        manager = DatabaseManager(DATASET)
        try:
            for name in (
                "ab_tests",
                "ad_limits",
                "ads",
                "case_scopes",
                "delivery_report",
                "outcome_reports",
                "secondary_reports",
                "video_segment_metrics",
            ):
                first = manager.get_connection(name)
                self.assertIs(first, manager.get_connection(f"{name}.sqlite"))
                self.assertEqual(first.execute("PRAGMA query_only").fetchone()[0], 1)
                table_count = first.execute(
                    "SELECT count(*) FROM sqlite_master WHERE type='table'"
                ).fetchone()[0]
                self.assertGreater(table_count, 0)
            self.assertEqual(len(manager._connections), 8)
        finally:
            manager.close()
        self.assertEqual(manager._connections, {})


class RequestAndBriefTests(unittest.TestCase):
    def test_loads_and_validates_full_scored_request_list(self) -> None:
        requests = load_requests(DATASET / "marketing_requests.csv")
        self.assertEqual(len(requests), 500)
        self.assertTrue(requests["case_id"].is_unique)
        self.assertTrue(requests["budget_usd"].map(lambda x: x >= 0).all())
        self.assertRegex(requests.iloc[0]["as_of"], r"^\d{4}-\d{2}-\d{2}$")

    def test_rejects_wrong_request_count(self) -> None:
        with self.assertRaises(DataValidationError):
            load_requests(DATASET / "sample_marketing_requests.csv")

    def test_rejects_missing_columns_duplicate_ids_invalid_dates_and_budgets(self) -> None:
        original = pd.read_csv(DATASET / "marketing_requests.csv").iloc[:2].copy()
        cases = []
        cases.append((original.drop(columns=["objective"]), "missing column"))
        duplicate = original.copy()
        duplicate.loc[duplicate.index[1], "case_id"] = duplicate.iloc[0]["case_id"]
        cases.append((duplicate, "duplicate IDs"))
        bad_date = original.copy()
        bad_date.loc[bad_date.index[0], "as_of"] = "not-a-date"
        cases.append((bad_date, "invalid date"))
        bad_budget = original.copy()
        bad_budget["budget_usd"] = bad_budget["budget_usd"].astype("string")
        bad_budget.loc[bad_budget.index[0], "budget_usd"] = "not-a-number"
        cases.append((bad_budget, "invalid budget"))
        for frame, description in cases:
            with self.subTest(description=description), tempfile.TemporaryDirectory() as temp_dir:
                file_path = Path(temp_dir) / "requests.csv"
                frame.to_csv(file_path, index=False)
                with self.assertRaises(DataValidationError):
                    load_requests(file_path, expected_count=2)

    def test_brief_lookup_uses_campaign_id_declared_in_file(self) -> None:
        loader = CampaignBriefLoader(DATASET / "campaign_briefs")
        brief = loader.load("campaign_03")
        self.assertIn("campaign_03", brief.content)
        self.assertEqual(brief.source_table, "campaign_briefs")
        self.assertEqual(brief.source_id, "campaign_03")

    def test_every_scored_campaign_resolves_to_a_brief(self) -> None:
        loader = CampaignBriefLoader(DATASET / "campaign_briefs")
        requests = load_requests(DATASET / "marketing_requests.csv")
        campaign_ids = set(requests["campaign_id"].dropna().astype(str))
        self.assertEqual(len(campaign_ids), 30)
        for campaign_id in campaign_ids:
            with self.subTest(campaign_id=campaign_id):
                self.assertEqual(loader.load(campaign_id).campaign_id, campaign_id)


class EvidenceJoinTests(unittest.TestCase):
    def setUp(self) -> None:
        self.databases = DatabaseManager(DATASET)
        self.repository = EvidenceRepository(self.databases)

    def tearDown(self) -> None:
        self.databases.close()

    def test_case_scope_delivery_ad_and_report_join_paths(self) -> None:
        scopes = self.repository.get_case_scopes("case_01")
        self.assertTrue(scopes)
        self.assertTrue(all(scope.data["case_id"] == "case_01" for scope in scopes))
        scope_ids = [scope.source_id for scope in scopes]
        deliveries = self.repository.get_deliveries(scope_ids=scope_ids, as_of="2026-06-05")
        self.assertTrue(deliveries)
        self.assertTrue(all(row.data["scope_id"] in scope_ids for row in deliveries))
        self.assertTrue(all(row.data["delivery_date"] <= "2026-06-05" for row in deliveries))
        self.assertTrue(deliveries)
        ad_ids = {row.data["ad_id"] for row in deliveries}
        ads = self.repository.get_advertisements(ad_ids=ad_ids)
        self.assertEqual({ad.source_id for ad in ads}, ad_ids)
        delivery_ids = [row.source_id for row in deliveries]
        outcomes = self.repository.get_outcome_reports(
            delivery_ids, as_of="2026-06-05", event="first_fulfilled_attributed_app_order"
        )
        secondary = self.repository.get_secondary_reports(
            delivery_ids, as_of="2026-06-05", metric="seven_day_uninstall_rate"
        )
        self.assertTrue(all(row.data["delivery_id"] in delivery_ids for row in outcomes + secondary))
        self.assertTrue(outcomes)
        self.assertTrue(secondary)
        self.assertTrue(all(row.source_table in {"outcome_reports", "secondary_reports"} for row in outcomes + secondary))

    def test_all_evidence_retrievers_keep_table_and_source_id(self) -> None:
        scopes = self.repository.get_case_scopes("case_01")
        deliveries = self.repository.get_deliveries(
            scope_ids=[scope.source_id for scope in scopes], as_of="2026-06-05"
        )
        ids = [row.source_id for row in deliveries]
        sample_limit = self.repository.get_ad_limits(as_of="2026-06-05")[:1]
        ab_rows = self.repository.get_ab_test_records(ids, as_of="2026-06-05")
        video_rows = self.repository.get_video_segment_metrics(ids, as_of="2026-06-05")
        self.assertTrue(all(row.source_id for row in sample_limit + ab_rows + video_rows))
        self.assertTrue(all(row.source_table == "ad_limits" for row in sample_limit))
        self.assertTrue(all(":" in row.source_id for row in ab_rows))
        self.assertTrue(all(row.source_table == "video_segment_metrics" for row in video_rows))
        self.assertTrue(all(row.data["delivery_id"] in ids for row in ab_rows + video_rows))
        self.assertTrue(ab_rows)
        self.assertTrue(video_rows)


class HistoricalFilteringTests(unittest.TestCase):
    def test_report_status_preserves_future_settlement_pending_values(self) -> None:
        pending_empty = {
            "reported_on": "2026-06-01", "settles_on": "2026-06-08", "count": None,
        }
        pending_populated = {
            "reported_on": "2026-06-01", "settles_on": "2026-06-08", "count": 3,
        }
        pending_populated_zero = {
            "reported_on": "2026-06-01", "settles_on": "2026-06-08", "count": 0,
        }
        settled_at_cutoff_zero = {
            "reported_on": "2026-06-01", "settles_on": "2026-06-05", "count": 0,
        }
        missing_settlement = {
            "reported_on": "2026-06-01", "settles_on": None, "count": 3,
        }
        missing_value = {"reported_on": "2026-06-01", "settles_on": None, "count": None}
        published_after_cutoff = {
            "reported_on": "2026-06-06", "settles_on": "2026-06-04", "count": 3,
        }
        secondary_zero_denominator = {
            "reported_on": "2026-06-01",
            "settles_on": None,
            "numerator": 0,
            "denominator": 0,
        }
        secondary_missing_denominator = {
            "reported_on": "2026-06-01",
            "settles_on": None,
            "numerator": 0,
            "denominator": None,
        }
        cutoff = "2026-06-05"
        self.assertEqual(record_status(pending_empty, cutoff), "pending")
        self.assertEqual(record_status(pending_populated, cutoff), "pending")
        self.assertEqual(record_status(pending_populated_zero, cutoff), "pending")
        self.assertEqual(pending_populated_zero["count"], 0)
        self.assertEqual(record_status(settled_at_cutoff_zero, cutoff), "confirmed")
        self.assertEqual(settled_at_cutoff_zero["count"], 0)
        self.assertEqual(record_status(missing_settlement, cutoff), "confirmed")
        self.assertEqual(record_status(missing_value, cutoff), "unavailable")
        self.assertEqual(record_status(published_after_cutoff, cutoff), "unavailable")
        self.assertEqual(record_status(secondary_zero_denominator, "2026-06-05"), "unavailable")
        self.assertEqual(record_status(secondary_missing_denominator, "2026-06-05"), "unavailable")

    def test_secondary_zero_rate_is_confirmed_when_settled(self) -> None:
        measured_zero = {
            "reported_on": "2026-06-01", "settles_on": "2026-06-05",
            "numerator": 0, "denominator": 12,
        }
        self.assertEqual(record_status(measured_zero, "2026-06-05"), "confirmed")
        self.assertEqual(measured_zero["numerator"], 0)

    def test_historical_retrievers_exclude_future_report_and_video_rows(self) -> None:
        with DatabaseManager(DATASET) as databases:
            repository = EvidenceRepository(databases)
            cutoff = "2026-06-05"
            scope_ids = [row.source_id for row in repository.get_case_scopes("case_01")]
            deliveries = repository.get_deliveries(scope_ids=scope_ids, as_of=cutoff)
            ids = [row.source_id for row in deliveries]
            outcomes = repository.get_outcome_reports(ids, as_of=cutoff)
            secondary = repository.get_secondary_reports(ids, as_of=cutoff)
            ab_rows = repository.get_ab_test_records(ids, as_of=cutoff)
            video_rows = repository.get_video_segment_metrics(ids, as_of=cutoff)
            for record in outcomes + secondary + ab_rows + video_rows:
                self.assertLessEqual(record.data["reported_on"], cutoff)


class ScopeAndLimitTests(unittest.TestCase):
    def test_shared_peer_scope_cannot_be_booked(self) -> None:
        with DatabaseManager(DATASET) as databases:
            row = databases.get_connection("case_scopes").execute(
                "SELECT * FROM case_scopes WHERE case_id IS NULL LIMIT 1"
            ).fetchone()
        self.assertIsNotNone(row)
        with self.assertRaises(EligibilityError):
            validate_client_scope(dict(row), "case_01")

    def test_case_specific_scope_and_matching_ad_limits_are_enforced(self) -> None:
        with DatabaseManager(DATASET) as databases:
            repository = EvidenceRepository(databases)
            scopes = repository.get_case_scopes("case_01")
            scope_record = next(scope for scope in scopes if scope.source_id == "scope_110")
            scope = scope_record.data
            self.assertEqual(scope["eligible"], 1)
            limits = repository.get_ad_limits(scope_id="scope_110", ad_id="ad_12", as_of="2026-06-05")
            limit = current_ad_limit(limits, scope_id="scope_110", ad_id="ad_12", as_of="2026-06-05")
        self.assertIsNotNone(limit)
        self.assertEqual(limit.data["max_spend_usd"], 55)
        validate_allocation(
            scope=scope,
            case_id="case_01",
            ad_id="ad_12",
            amount_usd=55,
            request_budget_usd=180,
            ad_limit=limit,
            expected_units=10,
            as_of="2026-06-05",
        )
        with self.assertRaises(EligibilityError):
            validate_allocation(
                scope=scope,
                case_id="case_01",
                ad_id="ad_12",
                amount_usd=56,
                request_budget_usd=180,
                ad_limit=limit,
                expected_units=10,
                as_of="2026-06-05",
            )
        with self.assertRaises(EligibilityError):
            validate_allocation(
                scope=scope,
                case_id="case_01",
                ad_id="ad_13",
                amount_usd=1,
                request_budget_usd=180,
                ad_limit=limit,
                expected_units=10,
                as_of="2026-06-05",
            )

    def test_capacity_limit_requires_expected_units_and_enforces_cap(self) -> None:
        scope = {
            "scope_id": "scope_x",
            "case_id": "case_x",
            "eligible": 1,
            "max_spend_usd": 100,
        }
        limit = EvidenceRecord(
            "ad_limits",
            "limit_x",
            {"scope_id": "scope_x", "ad_id": "ad_x", "max_spend_usd": None, "remaining_capacity": 2},
        )
        with self.assertRaises(EligibilityError):
            validate_allocation(
                scope=scope, case_id="case_x", ad_id="ad_x", amount_usd=10,
                request_budget_usd=100, ad_limit=limit,
            )
        validate_allocation(
            scope=scope, case_id="case_x", ad_id="ad_x", amount_usd=10,
            request_budget_usd=100, ad_limit=limit, expected_units=2,
        )
        with self.assertRaises(EligibilityError):
            validate_allocation(
                scope=scope, case_id="case_x", ad_id="ad_x", amount_usd=10,
                request_budget_usd=100, ad_limit=limit, expected_units=1,
                units_allocated_before=2,
            )

    def test_cumulative_budget_and_scope_caps_are_enforced(self) -> None:
        scope = {
            "scope_id": "scope_x",
            "case_id": "case_x",
            "eligible": 1,
            "max_spend_usd": 50,
        }
        with self.assertRaises(EligibilityError):
            validate_allocation(
                scope=scope, case_id="case_x", ad_id="ad_x", amount_usd=10,
                request_budget_usd=100, total_allocated_before_usd=95,
            )
        with self.assertRaises(EligibilityError):
            validate_allocation(
                scope=scope, case_id="case_x", ad_id="ad_x", amount_usd=30,
                request_budget_usd=100, scope_allocated_before_usd=25,
            )

    def test_ad_limits_require_exact_pair_and_be_known_and_effective_by_cutoff(self) -> None:
        rows = [
            {
                "scope_id": "scope_x", "ad_id": "ad_x", "max_spend_usd": 40,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            },
            {
                "scope_id": "scope_x", "ad_id": "ad_x", "max_spend_usd": 5,
                "effective_on": "2026-06-06", "reported_on": "2026-06-05",
            },
            {
                "scope_id": "scope_y", "ad_id": "ad_x", "max_spend_usd": 0,
                "effective_on": "2026-06-01", "reported_on": "2026-06-01",
            },
        ]
        applicable = applicable_ad_limits(
            rows, scope_id="scope_x", ad_id="ad_x", as_of="2026-06-05"
        )
        self.assertEqual(len(applicable), 1)
        self.assertEqual(applicable[0]["max_spend_usd"], 40)


if __name__ == "__main__":
    unittest.main()
