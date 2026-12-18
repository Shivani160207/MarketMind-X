from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from query_service import (  # noqa: E402
    AllocationVerificationError,
    CaseNotFoundError,
    DataSourceError,
    EvidenceNotFoundError,
    QueryServiceError,
    ReadOnlyQueryService,
)


class ReadOnlyQueryServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = ReadOnlyQueryService(REPO_DIR / "dataset")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.service.close()

    def test_valid_case_info_has_stable_schema_and_structured_fields(self) -> None:
        result = self.service.get_case_info("case_36")
        self.assertEqual(set(result), {
            "case_id", "request", "campaign_brief", "objective", "requested_budget_usd",
            "as_of", "constraints", "preferences", "conflicts",
        })
        self.assertEqual(result["case_id"], "case_36")
        self.assertEqual(result["objective"], "net_value")
        self.assertGreater(result["requested_budget_usd"], 0)
        self.assertEqual(result["campaign_brief"]["source_table"], "campaign_briefs")
        self.assertTrue(all(item["strength"] == "hard" for item in result["constraints"]))
        self.assertTrue(all(item["strength"] == "preference" for item in result["preferences"]))

    def test_unknown_case_id_is_rejected(self) -> None:
        with self.assertRaises(CaseNotFoundError):
            self.service.get_case_info("case_not_present")

    def test_missing_output_is_reported_without_creating_it(self) -> None:
        missing = REPO_DIR / "missing-query-service-output.csv"
        with self.assertRaises(QueryServiceError):
            ReadOnlyQueryService(REPO_DIR / "dataset", missing)
        self.assertFalse(missing.exists())

    def _write_modified_output(self, mutate_rows, *, keep_rows: bool = True) -> Path:
        temp_dir = tempfile.TemporaryDirectory(prefix="query-service-test-", dir=REPO_DIR)
        self.addCleanup(temp_dir.cleanup)
        modified = Path(temp_dir.name) / "output.csv"
        with (REPO_DIR / "output.csv").open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = reader.fieldnames
            rows = list(reader)
        mutate_rows(rows)
        with modified.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return modified

    def test_malformed_output_json_is_rejected(self) -> None:
        path = self._write_modified_output(lambda rows: rows[0].__setitem__("allocations_json", "{broken"))
        with self.assertRaises(QueryServiceError):
            ReadOnlyQueryService(REPO_DIR / "dataset", path)

    def test_missing_or_duplicate_output_rows_are_rejected(self) -> None:
        missing = self._write_modified_output(lambda rows: rows.pop())
        duplicate = self._write_modified_output(lambda rows: rows[-1].__setitem__("case_id", rows[0]["case_id"]))
        for path in (missing, duplicate):
            with self.subTest(path=path.name), self.assertRaises(QueryServiceError):
                ReadOnlyQueryService(REPO_DIR / "dataset", path)

    def test_valid_json_with_inconsistent_budget_is_rejected(self) -> None:
        def increase_unallocated(rows):
            rows[0]["unallocated_budget_usd"] = str(float(rows[0]["unallocated_budget_usd"]) + 1.0)

        path = self._write_modified_output(increase_unallocated)
        with self.assertRaises(QueryServiceError):
            ReadOnlyQueryService(REPO_DIR / "dataset", path)

    def test_output_path_cannot_escape_configured_repository(self) -> None:
        outside = REPO_DIR.parent / "untrusted-output.csv"
        with self.assertRaises(QueryServiceError):
            ReadOnlyQueryService(REPO_DIR / "dataset", outside)
        self.assertFalse(outside.exists())

    def test_allocated_case_explains_ad_scope_amount_metrics_and_references(self) -> None:
        result = self.service.explain_allocation("case_36")
        self.assertEqual(set(result), {
            "case_id", "objective", "requested_budget_usd", "allocated_budget_usd",
            "unallocated_budget_usd", "allocations",
            "selection_rationale", "candidate_diagnostics", "evidence_references",
        })
        self.assertEqual(result["requested_budget_usd"], 125.0)
        self.assertEqual(result["allocated_budget_usd"], 125.0)
        self.assertEqual(result["unallocated_budget_usd"], 0.0)
        self.assertTrue(result["allocations"])
        allocation = result["allocations"][0]
        self.assertEqual(allocation["ad_variant_id"], "ad_09")
        self.assertEqual(allocation["scope"]["scope_id"], "scope_1379")
        self.assertEqual(allocation["allocation_usd"], 125.0)
        self.assertIsNotNone(allocation["decision_metrics"])
        self.assertTrue(result["evidence_references"])

    def test_missing_selected_advertisement_fails_closed(self) -> None:
        original = self.service._evidence(self.service._requests_by_id["case_36"])
        original["ads"] = [row for row in original["ads"] if row.source_id != "ad_09"]
        with patch.object(self.service, "_evidence", return_value=original):
            with self.assertRaises(AllocationVerificationError):
                self.service.explain_allocation("case_36")

    def test_missing_selected_scope_fails_closed(self) -> None:
        original = self.service._evidence(self.service._requests_by_id["case_36"])
        original["case_scopes"] = [row for row in original["case_scopes"] if row.source_id != "scope_1379"]
        with patch.object(self.service, "_evidence", return_value=original):
            with self.assertRaises(AllocationVerificationError):
                self.service.explain_allocation("case_36")

    def test_missing_required_decision_metric_fails_closed(self) -> None:
        request, output = self.service._case("case_36")
        edited = dict(output)
        edited["decision_metrics_json"] = [
            item for item in output["decision_metrics_json"]
            if not (item.get("ad_variant_id") == "ad_09" and item.get("scope", {}).get("scope_id") == "scope_1379")
        ]
        with patch.object(self.service, "_case", return_value=(request, edited)):
            with self.assertRaises(AllocationVerificationError):
                self.service.explain_allocation("case_36")

    def test_duplicate_required_decision_metrics_fail_closed(self) -> None:
        request, output = self.service._case("case_36")
        edited = dict(output)
        matching = next(item for item in output["decision_metrics_json"] if item.get("ad_variant_id") == "ad_09" and item.get("scope", {}).get("scope_id") == "scope_1379")
        edited["decision_metrics_json"] = [*output["decision_metrics_json"], matching]
        with patch.object(self.service, "_case", return_value=(request, edited)):
            with self.assertRaises(AllocationVerificationError):
                self.service.explain_allocation("case_36")

    def test_metrics_that_disqualify_a_saved_allocation_fail_closed(self) -> None:
        request, output = self.service._case("case_36")
        edited = dict(output)
        edited["decision_metrics_json"] = [dict(item) for item in output["decision_metrics_json"]]
        selected = next(item for item in edited["decision_metrics_json"] if item.get("ad_variant_id") == "ad_09" and item.get("scope", {}).get("scope_id") == "scope_1379")
        selected["allocation_status"] = "not_funded"
        with patch.object(self.service, "_case", return_value=(request, edited)):
            with self.assertRaises(AllocationVerificationError):
                self.service.explain_allocation("case_36")

    def test_unallocated_case_explains_amount_exclusions_and_statuses(self) -> None:
        result = self.service.explain_unallocated_budget("case_38")
        self.assertEqual(set(result), {
            "case_id", "objective", "requested_budget_usd", "allocated_budget_usd",
            "unallocated_budget_usd", "candidate_exclusion_reasons",
            "spend_or_capacity_limitations", "missing_or_nonconfirmed_evidence_statuses",
            "rationale", "evidence_references",
        })
        self.assertEqual(result["allocated_budget_usd"], 0.0)
        self.assertEqual(result["unallocated_budget_usd"], result["requested_budget_usd"])
        self.assertTrue(result["candidate_exclusion_reasons"])
        self.assertTrue(any(s in {"pending", "unavailable", "partial_window"} for s in result["missing_or_nonconfirmed_evidence_statuses"]))

    def test_evidence_lookup_preserves_provenance_cutoff_fields_and_status(self) -> None:
        result = self.service.lookup_evidence("case_36", "ads", "ad_09")
        self.assertEqual(result["source_table"], "ads")
        self.assertEqual(result["source_id"], "ad_09")
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["as_of"], "2026-12-16")
        self.assertIn("ad_copy", result["data"])

    def test_evidence_lookup_distinguishes_confirmed_and_pending_reports(self) -> None:
        found: dict[str, dict] = {}
        for case_id in ("case_36", "case_38", "case_58", "case_71", "case_205"):
            try:
                refs = self.service.explain_allocation(case_id)["evidence_references"]
            except CaseNotFoundError:
                continue
            evidence = self.service._evidence(self.service._requests_by_id[case_id])
            for row in evidence["outcome_reports"] + evidence["secondary_reports"]:
                if row.status in {"confirmed", "pending"}:
                    found.setdefault(row.status, {"case_id": case_id, "table": row.source_table, "source_id": row.source_id})
        self.assertEqual(set(found), {"confirmed", "pending"})
        for status, ref in found.items():
            result = self.service.lookup_evidence(ref["case_id"], ref["table"], ref["source_id"])
            self.assertEqual(result["status"], status)
            self.assertIn("reported_on", result["dates"])
            self.assertIn("settles_on", result["dates"])

    def test_uncited_or_unsupported_evidence_lookup_is_rejected(self) -> None:
        with self.assertRaises(EvidenceNotFoundError):
            self.service.lookup_evidence("case_36", "outcome_reports", "made_up")
        with self.assertRaises(EvidenceNotFoundError):
            self.service.lookup_evidence("case_36", "sqlite_master", "anything")
        with self.assertRaises(EvidenceNotFoundError):
            self.service.lookup_evidence("case_36", "delivery_report", "ad_09")

    def test_future_published_evidence_is_excluded_even_if_repository_returns_it(self) -> None:
        from data_foundation import EvidenceRecord

        request = self.service._requests_by_id["case_36"]
        future = EvidenceRecord("outcome_reports", "outcome-report_future_test", {
            "report_id": "outcome-report_future_test", "delivery_id": "delivery_future_test",
            "event": request["success_event"], "stage": "outcome", "count": 5,
            "reported_on": "2099-01-01", "settles_on": None,
        }, "unavailable")
        original = self.service.repository.get_outcome_reports
        with patch.object(self.service.repository, "get_outcome_reports", side_effect=lambda *args, **kwargs: [*original(*args, **kwargs), future]):
            evidence = self.service._evidence(request)
        self.assertNotIn(future.source_id, {row.source_id for row in evidence["outcome_reports"]})

    def test_measured_zero_report_remains_confirmed_zero(self) -> None:
        from data_foundation import EvidenceRecord, record_status

        request, output = self.service._case("case_36")
        source_id = "outcome-report_zero_query_test"
        zero = EvidenceRecord("outcome_reports", source_id, {
            "report_id": source_id, "delivery_id": "delivery_zero_query_test",
            "event": request["success_event"], "stage": "outcome", "count": 0,
            "reported_on": request["as_of"], "settles_on": request["as_of"],
        }, record_status({"count": 0, "reported_on": request["as_of"], "settles_on": request["as_of"]}, request["as_of"]))
        edited = dict(output)
        edited["evidence_refs_json"] = [*output["evidence_refs_json"], {"source_id": source_id, "detail": "outcome_reports record measured zero for test."}]
        with patch.object(self.service, "_case", return_value=(request, edited)), patch.object(
            self.service, "_evidence", return_value={"outcome_reports": [zero]},
        ):
            result = self.service.lookup_evidence("case_36", "outcome_reports", source_id)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["data"]["count"], 0)

    def test_ad_limit_retrieval_uses_only_case_candidate_pairs(self) -> None:
        request = self.service._requests_by_id["case_36"]
        scopes = self.service.repository.get_case_scopes("case_36")
        ads = [row for row in self.service.repository.get_advertisements(campaign_id=request["campaign_id"]) if row.data.get("ad_source") == "campaign"]
        expected = {
            (scope.source_id, ad.source_id)
            for scope in scopes if scope.data.get("case_id") == "case_36" and scope.data.get("eligible") in (1, True)
            for ad in ads
        }
        original = self.service.repository.get_ad_limits
        with patch.object(self.service.repository, "get_ad_limits", wraps=original) as get_limits:
            evidence = self.service._evidence(request)
        actual = {(call.kwargs["scope_id"], call.kwargs["ad_id"]) for call in get_limits.call_args_list}
        self.assertEqual(actual, expected)
        self.assertTrue(all((row.data["scope_id"], row.data["ad_id"]) in expected for row in evidence["ad_limits"]))

    def test_malformed_database_is_reported_as_documented_data_source_error(self) -> None:
        with patch.object(self.service.repository, "get_case_scopes", side_effect=sqlite3.DatabaseError("invalid schema")):
            with self.assertRaises(DataSourceError):
                self.service.explain_allocation("case_36")

    def test_queries_do_not_mutate_output_or_source_databases(self) -> None:
        paths = [REPO_DIR / "output.csv", *(REPO_DIR / "dataset" / name for name in (
            "ads.sqlite", "case_scopes.sqlite", "delivery_report.sqlite", "outcome_reports.sqlite",
            "secondary_reports.sqlite", "ad_limits.sqlite", "ab_tests.sqlite", "video_segment_metrics.sqlite",
        ))]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.service.get_case_info("case_36")
        self.service.explain_allocation("case_36")
        self.service.explain_unallocated_budget("case_38")
        after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
