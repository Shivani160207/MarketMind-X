"""Narrow, read-only query service over MarketMind decisions and evidence.

This module is intentionally independent of Flask and model providers. It
loads the validated existing request/output artifacts and delegates source
retrieval, historical filtering, and context extraction to the established
Phase 1/6 modules. It has no write or arbitrary SQL interface.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping

import pandas as pd

from data_foundation import (
    CampaignBriefLoader,
    DatabaseManager,
    EvidenceRecord,
    EvidenceRepository,
    applicable_ad_limits,
    is_delivery_historical,
    is_report_published,
    load_requests,
    record_status,
)
from decision_agent import OUTPUT_COLUMNS, OutputValidator
from request_understanding import understand_request


class QueryServiceError(ValueError):
    """Base error for invalid or unavailable read-only queries."""


class CaseNotFoundError(QueryServiceError):
    """The requested case ID is not in the validated request set."""


class EvidenceNotFoundError(QueryServiceError):
    """The evidence reference is not cited or is outside this case's evidence."""


class AllocationVerificationError(QueryServiceError):
    """A saved allocation cannot be joined to its required case records."""


class DataSourceError(QueryServiceError):
    """A source database is missing, malformed, or unavailable for this query."""


# Deliberately narrow projections prevent unrelated columns from becoming
# implicit tool output if a source database later gains additional fields.
_SOURCE_FIELDS: Mapping[str, tuple[str, ...]] = {
    "case_scopes": ("scope_id", "case_id", "campaign_id", "region", "country", "audience", "age_band", "platform", "channel", "placement", "eligible", "max_spend_usd"),
    "ads": ("ad_id", "campaign_id", "ad_copy", "cta", "media_path", "advertiser", "is_competitor"),
    "delivery_report": ("delivery_id", "ad_id", "scope_id", "delivery_date", "impressions", "clicks", "spend_usd"),
    "outcome_reports": ("report_id", "delivery_id", "event", "stage", "count", "reported_on", "settles_on", "measurement_definition"),
    "secondary_reports": ("report_id", "delivery_id", "metric", "numerator", "denominator", "window_days", "reported_on", "settles_on"),
    "ad_limits": ("limit_id", "ad_id", "scope_id", "effective_on", "reported_on", "max_spend_usd", "remaining_capacity", "blocked", "reason"),
    "ab_tests": ("comparison_id", "arm_id", "delivery_id", "ad_id", "scope_id", "changed_element", "held_fixed", "assignment_method", "reported_on"),
    "video_segment_metrics": ("segment_report_id", "delivery_id", "segment_start_ms", "segment_end_ms", "metric", "value", "reported_on"),
}


def _plain(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()[:10]
    if not isinstance(value, (str, bytes, Mapping, list, tuple)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
    return value


def _json_array(value: str, *, case_id: str, column: str) -> list[dict[str, Any]]:
    try:
        decoded = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise QueryServiceError(f"Invalid {column} JSON for {case_id}") from exc
    if not isinstance(decoded, list) or any(not isinstance(item, dict) for item in decoded):
        raise QueryServiceError(f"{column} must be a JSON array of objects for {case_id}")
    return decoded


class ReadOnlyQueryService:
    """Read validated decisions and case-scoped evidence without mutations.

    Public queries accept only a case ID (and, for evidence lookup, a cited
    source table and ID). Database access is through fixed repository methods.
    """

    def __init__(self, dataset_dir: str | Path, output_csv: str | Path | None = None):
        self.dataset_dir = Path(dataset_dir).resolve()
        repository_root = self.dataset_dir.parent.resolve()
        self.output_csv = Path(output_csv).resolve() if output_csv else repository_root / "output.csv"
        try:
            self.output_csv.relative_to(repository_root)
        except ValueError as exc:
            raise QueryServiceError("output_csv must be within the configured repository root") from exc
        requests_path = self.dataset_dir / "marketing_requests.csv"
        self.requests = load_requests(requests_path)
        self._requests_by_id = {
            str(row["case_id"]): {key: _plain(value) for key, value in row.items()}
            for row in self.requests.to_dict(orient="records")
        }
        self._outputs_by_id: dict[str, dict[str, Any]] = {}
        self._load_validated_output()
        self.databases = DatabaseManager(self.dataset_dir)
        self.repository = EvidenceRepository(self.databases)
        self.briefs = CampaignBriefLoader(self.dataset_dir / "campaign_briefs")

    def _load_validated_output(self) -> None:
        if not self.output_csv.is_file():
            raise QueryServiceError(f"Decision output does not exist: {self.output_csv}")
        try:
            OutputValidator.validate_csv(self.output_csv, self.requests)
            with self.output_csv.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    case_id = row["case_id"]
                    parsed = {column: row[column] for column in OUTPUT_COLUMNS}
                    for column in OUTPUT_COLUMNS:
                        if column.endswith("_json"):
                            parsed[column] = _json_array(row[column], case_id=case_id, column=column)
                    parsed["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
                    self._outputs_by_id[case_id] = parsed
        except Exception as exc:
            if isinstance(exc, QueryServiceError):
                raise
            raise QueryServiceError(f"Existing output failed validation: {exc}") from exc

    def close(self) -> None:
        self.databases.close()

    def __enter__(self) -> "ReadOnlyQueryService":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _case(self, case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(case_id, str) or case_id not in self._requests_by_id:
            raise CaseNotFoundError(f"Unknown case_id: {case_id!r}")
        return self._requests_by_id[case_id], self._outputs_by_id[case_id]

    def _evidence(self, request: Mapping[str, Any]) -> dict[str, list[EvidenceRecord]]:
        case_id, campaign_id, as_of = str(request["case_id"]), str(request["campaign_id"]), str(request["as_of"])
        try:
            scopes = self.repository.get_case_scopes(case_id)
            ads = [
                row for row in self.repository.get_advertisements(campaign_id=campaign_id)
                if row.data.get("campaign_id") == campaign_id and row.data.get("ad_source") == "campaign"
            ]
            # Only case-specific eligible scopes paired with this campaign's
            # client ads can be optimizer candidates. Query each exact pair
            # through the repository's bound-parameter, as_of-aware method.
            candidate_scopes = [
                row for row in scopes
                if row.data.get("case_id") == case_id and row.data.get("eligible") in (1, True)
            ]
            limits_by_id: dict[str, EvidenceRecord] = {}
            for scope in candidate_scopes:
                for ad in ads:
                    for limit in self.repository.get_ad_limits(
                        scope_id=scope.source_id, ad_id=ad.source_id, as_of=as_of,
                    ):
                        if applicable_ad_limits(
                            [limit], scope_id=scope.source_id, ad_id=ad.source_id, as_of=as_of,
                        ):
                            limits_by_id[limit.source_id] = limit
            scope_ids, ad_ids = [item.source_id for item in scopes], [item.source_id for item in ads]
            deliveries = [
                row for row in self.repository.get_deliveries(scope_ids=scope_ids, ad_ids=ad_ids, as_of=as_of)
                if is_delivery_historical(row.data, as_of)
            ]
            delivery_ids = [item.source_id for item in deliveries]
            outcomes = self.repository.get_outcome_reports(delivery_ids, as_of=as_of, event=str(request["success_event"]))
            secondary = self.repository.get_secondary_reports(delivery_ids, as_of=as_of, metric=str(request["secondary_metric"]))
            tests = self.repository.get_ab_test_records(delivery_ids, as_of=as_of)
            video = self.repository.get_video_segment_metrics(delivery_ids, as_of=as_of)
            return {
                "case_scopes": scopes,
                "ads": ads,
                "delivery_report": deliveries,
                "outcome_reports": [
                    EvidenceRecord(row.source_table, row.source_id, row.data, record_status(row.data, as_of))
                    for row in outcomes if is_report_published(row.data, as_of)
                ],
                "secondary_reports": [
                    EvidenceRecord(row.source_table, row.source_id, row.data, record_status(row.data, as_of))
                    for row in secondary if is_report_published(row.data, as_of)
                ],
                "ad_limits": list(limits_by_id.values()),
                "ab_tests": [row for row in tests if is_report_published(row.data, as_of)],
                "video_segment_metrics": [row for row in video if is_report_published(row.data, as_of)],
            }
        except (sqlite3.DatabaseError, OSError, KeyError, TypeError, ValueError) as exc:
            raise DataSourceError(f"Evidence records for {case_id} are unavailable or malformed") from exc

    def get_case_info(self, case_id: str) -> dict[str, Any]:
        """Return request, brief, structured objective/budget, and source-backed context."""
        request, _ = self._case(case_id)
        evidence = self._evidence(request)
        brief = self.briefs.load_for_request(request)
        context = understand_request(
            request, brief.content, scopes=evidence["case_scopes"], ads=evidence["ads"], ad_limits=evidence["ad_limits"],
        )
        return {
            "case_id": case_id,
            "request": dict(request),
            "campaign_brief": {"campaign_id": brief.campaign_id, "source_table": brief.source_table, "source_id": brief.source_id, "content": brief.content},
            "objective": request["objective"],
            "requested_budget_usd": request["budget_usd"],
            "as_of": request["as_of"],
            "constraints": [self._constraint(item) for item in context.hard_constraints],
            "preferences": [self._constraint(item) for item in context.preferences],
            "conflicts": list(context.conflicts),
        }

    @staticmethod
    def _constraint(item: Any) -> dict[str, Any]:
        return {
            "attribute": item.attribute, "operator": item.operator, "values": list(item.values),
            "strength": item.strength, "status": item.status, "source_type": item.source_type,
            "source_id": item.source_id, "excerpt": item.excerpt,
        }

    def explain_allocation(self, case_id: str) -> dict[str, Any]:
        """Explain the existing plan and candidate eligibility diagnostics."""
        request, output = self._case(case_id)
        evidence = self._evidence(request)
        ads = {item.source_id: item.data for item in evidence["ads"]}
        scopes = {item.source_id: item.data for item in evidence["case_scopes"]}
        metrics = output["decision_metrics_json"]
        allocations = []
        for allocation in output["allocations_json"]:
            ad_id = allocation["ad_variant_id"]
            scope_id = allocation["scope"]["scope_id"]
            ad_record = ads.get(ad_id)
            if ad_record is None or ad_record.get("campaign_id") != request["campaign_id"] or ad_record.get("ad_source") != "campaign":
                raise AllocationVerificationError(f"{case_id}: selected advertisement {ad_id!r} is missing or is not a campaign ad")
            scope_record = scopes.get(scope_id)
            if scope_record is None or scope_record.get("case_id") != case_id or scope_record.get("eligible") not in (1, True):
                raise AllocationVerificationError(f"{case_id}: selected scope {scope_id!r} is missing, ineligible, or belongs to another case")
            matching_metrics = [
                item for item in metrics
                if item.get("ad_variant_id") == ad_id and item.get("scope", {}).get("scope_id") == scope_id
            ]
            if len(matching_metrics) != 1:
                raise AllocationVerificationError(f"{case_id}: expected exactly one decision metric for {ad_id!r}/{scope_id!r}")
            metric = matching_metrics[0]
            primary, secondary = metric.get("primary"), metric.get("secondary")
            if (
                metric.get("allocation_status") != "eligible"
                or not isinstance(primary, Mapping) or primary.get("status") != "confirmed"
                or not isinstance(secondary, Mapping) or secondary.get("status") != "confirmed"
                or secondary.get("meets_limit") is not True
                or metric.get("exclusion_reasons")
            ):
                raise AllocationVerificationError(f"{case_id}: decision metrics do not verify eligibility for {ad_id!r}/{scope_id!r}")
            allocations.append({
                "ad_variant_id": ad_id,
                "advertisement": dict(ad_record),
                "scope": dict(scope_record),
                "allocation_usd": allocation["allocation_usd"],
                "decision_metrics": metric,
            })
        return {
            "case_id": case_id,
            "objective": request["objective"],
            "requested_budget_usd": request["budget_usd"],
            "allocated_budget_usd": round(sum(float(item["allocation_usd"]) for item in output["allocations_json"]), 2),
            "unallocated_budget_usd": output["unallocated_budget_usd"],
            "allocations": allocations,
            "selection_rationale": output["rationale"],
            "candidate_diagnostics": metrics,
            "evidence_references": output["evidence_refs_json"],
        }

    def lookup_evidence(self, case_id: str, source_table: str, source_id: str) -> dict[str, Any]:
        """Return one cited source record, restricted to this case and cutoff."""
        request, output = self._case(case_id)
        if not isinstance(source_table, str) or not isinstance(source_id, str):
            raise EvidenceNotFoundError("source_table and source_id must be strings")
        cited = any(
            ref.get("source_id") == source_id and self._citation_matches_table(ref.get("detail", ""), source_table)
            for ref in output["evidence_refs_json"]
        )
        if not cited:
            raise EvidenceNotFoundError("Evidence reference is not cited for this case")
        if source_table == "campaign_briefs":
            brief = self.briefs.load_for_request(request)
            if source_id != brief.source_id:
                raise EvidenceNotFoundError("Campaign brief reference does not match this case")
            return {"case_id": case_id, "source_table": source_table, "source_id": source_id, "status": "available", "as_of": request["as_of"], "data": {"campaign_id": brief.campaign_id, "content": brief.content}}
        if source_table == "marketing_requests":
            if source_id != case_id:
                raise EvidenceNotFoundError("Request reference does not match this case")
            return {"case_id": case_id, "source_table": source_table, "source_id": source_id, "status": "available", "as_of": request["as_of"], "data": dict(request)}
        if source_table not in _SOURCE_FIELDS:
            raise EvidenceNotFoundError(f"Unsupported source table: {source_table!r}")
        records = self._evidence(request).get(source_table, [])
        record = next((item for item in records if item.source_id == source_id), None)
        if record is None:
            raise EvidenceNotFoundError("Cited record is not available within this case's cutoff-filtered evidence")
        status = record.status
        if source_table == "delivery_report":
            status = "historical" if is_delivery_historical(record.data, request["as_of"]) else "unavailable"
        elif status is None:
            status = "available"
        fields = {key: record.data.get(key) for key in _SOURCE_FIELDS[source_table] if key in record.data}
        date_fields = {key: record.data.get(key) for key in ("delivery_date", "reported_on", "settles_on", "effective_on") if key in record.data}
        return {
            "case_id": case_id, "source_table": source_table, "source_id": source_id,
            "status": status, "as_of": request["as_of"], "dates": date_fields, "data": fields,
        }

    @staticmethod
    def _citation_matches_table(detail: str, source_table: str) -> bool:
        """Check the output reference's existing source wording against its table."""
        markers = {
            "campaign_briefs": ("campaign brief", "campaign_brief fact"),
            "marketing_requests": ("marketing_requests fact", "request objective"),
            "case_scopes": ("case_scopes record",),
            "ads": ("ads record",),
            "delivery_report": ("delivery_report record",),
            "outcome_reports": ("outcome_reports record", "A/B arm outcome_reports"),
            "secondary_reports": ("secondary_reports record", "A/B arm secondary_reports"),
            "ad_limits": ("ad_limits record",),
            "ab_tests": ("A/B assignment",),
            "video_segment_metrics": ("Video segment evidence",),
        }
        return any(marker.casefold() in str(detail).casefold() for marker in markers.get(source_table, ()))

    def explain_unallocated_budget(self, case_id: str) -> dict[str, Any]:
        """Summarize unallocated budget and evidence/capacity reasons from the saved decision."""
        request, output = self._case(case_id)
        diagnostics = output["decision_metrics_json"]
        exclusions: dict[str, list[str]] = {}
        evidence_states: set[str] = set()
        for item in diagnostics:
            reasons = item.get("exclusion_reasons") or []
            if reasons:
                key = f"{item.get('ad_variant_id')}::{item.get('scope', {}).get('scope_id')}"
                exclusions[key] = list(reasons)
            for metric_key in ("primary", "secondary"):
                metric = item.get(metric_key) or {}
                status = metric.get("status")
                if status in {"pending", "unavailable", "partial_window"}:
                    evidence_states.add(status)
        limit_reasons = {
            key: [reason for reason in reasons if any(token in reason.casefold() for token in ("cap", "capacity", "limit", "spend"))]
            for key, reasons in exclusions.items()
        }
        limit_reasons = {key: reasons for key, reasons in limit_reasons.items() if reasons}
        return {
            "case_id": case_id,
            "objective": request["objective"],
            "requested_budget_usd": request["budget_usd"],
            "allocated_budget_usd": round(sum(float(item["allocation_usd"]) for item in output["allocations_json"]), 2),
            "unallocated_budget_usd": output["unallocated_budget_usd"],
            "candidate_exclusion_reasons": exclusions,
            "spend_or_capacity_limitations": limit_reasons,
            "missing_or_nonconfirmed_evidence_statuses": sorted(evidence_states),
            "rationale": output["rationale"],
            "evidence_references": output["evidence_refs_json"],
        }
