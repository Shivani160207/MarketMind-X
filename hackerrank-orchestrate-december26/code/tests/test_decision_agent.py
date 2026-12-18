from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from decision_agent import (  # noqa: E402
    DecisionAgent,
    OutputValidationError,
    OutputValidator,
    OUTPUT_COLUMNS,
    run_full_dataset,
)
from data_foundation import EvidenceRecord, load_requests  # noqa: E402


def blank_record(case_id: str, budget: float = 10) -> dict:
    return {
        "case_id": case_id,
        "allocations_json": [],
        "unallocated_budget_usd": budget,
        "decision_metrics_json": [],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [],
        "rationale": "No evidence-backed allocation.",
    }


def requests_frame(count: int = 500) -> pd.DataFrame:
    return pd.DataFrame({"case_id": [f"case_{i:03d}" for i in range(count)], "budget_usd": [10.0] * count})


class OutputContractTests(unittest.TestCase):
    def test_valid_empty_arrays_and_measured_zero_preserve_types(self) -> None:
        requests = requests_frame()
        rows = [blank_record(case_id) for case_id in requests.case_id]
        rows[0]["decision_metrics_json"] = [{
            "ad_variant_id": "ad_x",
            "scope": {"scope_id": "scope_x"},
            "primary": {"name": "max_confirmed_outcomes", "value": 0, "unit": "count", "status": "confirmed"},
            "secondary": {
                "name": "quality_rate", "value": None, "unit": "percent", "status": "pending",
                "operator": "<=", "limit": 10, "meets_limit": None,
            },
        }]
        OutputValidator.validate(rows, requests)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "output.csv"
            OutputValidator.write_csv(path, rows)
            parsed = OutputValidator.validate_csv(path, requests)
            self.assertEqual(parsed[0]["decision_metrics_json"][0]["primary"]["value"], 0)
            self.assertIsNone(parsed[0]["decision_metrics_json"][0]["secondary"]["value"])

    def test_rejects_wrong_row_count_case_ids_columns_json_and_budget(self) -> None:
        requests = requests_frame()
        rows = [blank_record(case_id) for case_id in requests.case_id]
        with self.assertRaises(OutputValidationError):
            OutputValidator.validate(rows[:-1], requests)
        dup = [dict(row) for row in rows]
        dup[1]["case_id"] = dup[0]["case_id"]
        with self.assertRaises(OutputValidationError):
            OutputValidator.validate(dup, requests)
        bad = [dict(row) for row in rows]
        bad[0]["allocations_json"] = ["not an object"]
        with self.assertRaises(OutputValidationError):
            OutputValidator.validate(bad, requests)
        bad = [dict(row) for row in rows]
        bad[0]["unallocated_budget_usd"] = 9
        with self.assertRaises(OutputValidationError):
            OutputValidator.validate(bad, requests)
        bad = [dict(row) for row in rows]
        bad[0]["extra"] = "forbidden"
        with self.assertRaises(OutputValidationError):
            OutputValidator.validate(bad, requests)

    def test_csv_has_exact_header_utf8_lf_and_compact_json(self) -> None:
        requests = requests_frame()
        rows = [blank_record(case_id) for case_id in requests.case_id]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "output.csv"
            OutputValidator.write_csv(path, rows)
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r\n", raw)
            self.assertEqual(raw.splitlines()[0].decode(), ",".join(OUTPUT_COLUMNS))
            with path.open(encoding="utf-8", newline="") as handle:
                parsed = list(csv.DictReader(handle))
            self.assertEqual(json.loads(parsed[0]["allocations_json"]), [])


class EndToEndCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.requests = load_requests(REPO_DIR / "dataset" / "marketing_requests.csv")

    def test_actual_case_processes_with_valid_empty_or_funded_output(self) -> None:
        request = self.requests.iloc[0].to_dict()
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            outcome = agent.process_case(request)
        row = outcome.record
        self.assertEqual(tuple(row), OUTPUT_COLUMNS)
        self.assertFalse(outcome.failed, row["rationale"])
        self.assertIsInstance(row["allocations_json"], list)
        self.assertTrue(row["evidence_refs_json"])
        self.assertAlmostEqual(
            sum(x["allocation_usd"] for x in row["allocations_json"]) + row["unallocated_budget_usd"],
            float(request["budget_usd"]), places=2,
        )

    def test_phase6c_source_verified_cases_61_205_and_64_are_fundable(self) -> None:
        requests = self.requests.set_index("case_id")
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            expected_ads = {"case_61": "ad_64", "case_205": "ad_63", "case_64": "ad_132"}
            for case_id, ad_id in expected_ads.items():
                with self.subTest(case_id=case_id):
                    request = requests.loc[case_id].to_dict()
                    request["case_id"] = case_id
                    outcome = agent.process_case(request)
                    self.assertFalse(outcome.failed, outcome.record["rationale"])
                    allocations = outcome.record["allocations_json"]
                    self.assertTrue(any(item["ad_variant_id"] == ad_id for item in allocations))
                    self.assertEqual(tuple(outcome.record), OUTPUT_COLUMNS)

    def test_bad_campaign_brief_yields_explicit_fallback_without_raising(self) -> None:
        request = self.requests.iloc[0].to_dict()
        request["campaign_id"] = "campaign_missing"
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            result = agent.process_case(request)
        self.assertTrue(result.failed)
        self.assertEqual(result.record["allocations_json"], [])
        self.assertEqual(result.record["unallocated_budget_usd"], float(request["budget_usd"]))
        self.assertIn("could not be fully processed", result.record["rationale"])

    def test_missing_and_pending_evidence_remain_distinct(self) -> None:
        request = self.requests.iloc[0].to_dict()
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            with patch.object(agent.repository, "get_outcome_reports", return_value=[]):
                missing = agent.process_case(request)
            evidence = agent._load_case_evidence(request)
            pending_reports = [EvidenceRecord(
                "secondary_reports", f"pending_{delivery.source_id}", {
                    "report_id": f"pending_{delivery.source_id}",
                    "delivery_id": delivery.source_id,
                    "metric": request["secondary_metric"],
                    "numerator": None,
                    "denominator": 10,
                    "window_days": 7,
                    "reported_on": request["as_of"],
                    "settles_on": "2999-12-31",
                },
                "pending",
            ) for delivery in evidence["deliveries"]]
            with patch.object(agent.repository, "get_secondary_reports", return_value=pending_reports):
                pending = agent.process_case(request)
        self.assertFalse(missing.failed)
        self.assertEqual(missing.record["allocations_json"], [])
        self.assertTrue(all(
            item["primary"]["status"] != "confirmed"
            for item in missing.record["decision_metrics_json"]
        ))
        self.assertTrue(any(
            item["secondary"]["status"] in ("pending", "partial_window") and item["secondary"]["value"] is None
            for item in pending.record["decision_metrics_json"]
        ))

    def test_zero_eligible_scopes_leave_the_full_budget_unallocated(self) -> None:
        request = self.requests.iloc[0].to_dict()
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            with patch.object(agent.repository, "get_case_scopes", return_value=[]):
                result = agent.process_case(request)
        self.assertFalse(result.failed)
        self.assertEqual(result.record["allocations_json"], [])
        self.assertEqual(result.record["unallocated_budget_usd"], float(request["budget_usd"]))

    def test_multiple_objectives_route_through_existing_optimizer(self) -> None:
        examples = self.requests.drop_duplicates("objective").to_dict(orient="records")
        self.assertEqual({row["objective"] for row in examples}, {
            "cost_per_outcome", "max_confirmed_outcomes", "net_value",
        })
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            results = [agent.process_case(row) for row in examples]
        self.assertTrue(all(not result.failed for result in results))
        self.assertEqual(
            {result.optimization.objective for result in results if result.optimization},
            {"cost_per_outcome", "max_confirmed_outcomes", "net_value"},
        )

    def test_ab_audit_and_proposal_follow_published_comparison_schema(self) -> None:
        request = self.requests.loc[self.requests["case_id"] == "case_71"].iloc[0].to_dict()
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            result = agent.process_case(request)
        self.assertFalse(result.failed, result.record["rationale"])
        comparisons = result.record["comparisons_json"]
        analyzed = next(item for item in comparisons if item["status"] == "analyzed")
        self.assertEqual(set(analyzed), {"status", "comparison_id", "arms", "varied", "held_fixed", "finding"})
        self.assertFalse(any(item["status"] == "proposed" for item in comparisons))
        self.assertIn("aggregate_numerator_denominator", analyzed["finding"])
        self.assertIn("delivery=", analyzed["finding"])
        self.assertIn("window_days=", analyzed["finding"])
        self.assertIn("reported_on=", analyzed["finding"])
        self.assertIn("status=confirmed", analyzed["finding"])
        self.assertIn("No causal effect is inferred", analyzed["finding"])
        references = {item["source_id"] for item in result.record["evidence_refs_json"]}
        self.assertTrue(any(source_id.startswith("ab-test") for source_id in references))
        self.assertTrue(any(source_id.startswith("secondary-report") for source_id in references))

    def test_ab_proposal_omitted_when_prompt_requires_unavailable_test_price(self) -> None:
        request = self.requests.loc[self.requests["case_id"] == "case_71"].iloc[0].to_dict()
        request["question"] += " Please include the $25 per arm test price."
        with DecisionAgent(REPO_DIR / "dataset") as agent:
            result = agent.process_case(request)
        self.assertFalse(result.failed, result.record["rationale"])
        self.assertFalse(any(item["status"] == "proposed" for item in result.record["comparisons_json"]))

    def test_comparison_validator_rejects_undocumented_arm_fields(self) -> None:
        requests = requests_frame()
        rows = [blank_record(case_id) for case_id in requests.case_id]
        rows[0]["comparisons_json"] = [{
            "status": "analyzed", "comparison_id": "cmp", "arms": [], "varied": [],
            "held_fixed": [], "finding": "Descriptive only.", "arm_results": [],
        }]
        with self.assertRaises(OutputValidationError):
            OutputValidator.validate(rows, requests)

    def test_comparison_validator_accepts_exact_proposal_schema(self) -> None:
        requests = requests_frame()
        rows = [blank_record(case_id) for case_id in requests.case_id]
        rows[0]["comparisons_json"] = [{
            "status": "proposed", "comparison_id": None,
            "arms": ["current ad_x", "existing ad_y"],
            "varied": ["opening frame"], "held_fixed": ["audience", "offer"],
            "decision_rule": "Switch only if settled evidence supports the objective and limit.",
        }]
        OutputValidator.validate(rows, requests)

    def test_full_run_generates_and_validates_exact_500_rows(self) -> None:
        # The end-to-end writer is exercised in a temporary destination; no generated
        # competition artifact is placed in the repository during unit tests.
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "output.csv"
            report = run_full_dataset(REPO_DIR / "dataset", output)
            self.assertEqual(report["requests_processed"], 500)
            self.assertEqual(report["output_rows_validated"], 500)
            self.assertEqual(report["fallback_cases"], 0)
            self.assertEqual(set(report["objective_distribution"]), {
                "cost_per_outcome", "max_confirmed_outcomes", "net_value",
            })
            self.assertIn("additional_hard_valid_capacity_usd", report)
            self.assertTrue(output.is_file())
            self.assertEqual(len(OutputValidator.validate_csv(output, self.requests)), 500)


if __name__ == "__main__":
    unittest.main()
