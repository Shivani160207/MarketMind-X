"""Deterministic end-to-end MarketMind X agent and output contract validator."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from analytics import compare_ab_tests
from data_foundation import (
    CampaignBriefLoader,
    DatabaseManager,
    EvidenceRecord,
    EvidenceRepository,
    load_requests,
    record_status,
)
from optimizer import BudgetOptimizer, OptimizationResult
from request_understanding import RequestContext, understand_request


OUTPUT_COLUMNS = (
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
)
JSON_COLUMNS = (
    "allocations_json", "decision_metrics_json", "creative_recommendations_json",
    "comparisons_json", "evidence_refs_json",
)
LOGGER = logging.getLogger("marketmind.decision_agent")


class OutputValidationError(ValueError):
    """Raised when generated records do not match the published output contract."""


@dataclass(frozen=True)
class CaseOutcome:
    record: Mapping[str, Any]
    failed: bool
    optimization: OptimizationResult | None
    context: RequestContext | None = None
    candidate_set_changed: bool = False
    newly_supported_net_value: bool = False
    context_blocked_candidate_pairs: int = 0
    context_enabled_candidate_pairs: int = 0


def _plain(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


def _record_data(row: EvidenceRecord) -> Mapping[str, Any]:
    return row.data


class DecisionAgent:
    """Runs each request independently using the established Phase 1–3 modules."""

    def __init__(self, dataset_dir: str | Path, *, optimizer: BudgetOptimizer | None = None):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.databases = DatabaseManager(self.dataset_dir)
        self.repository = EvidenceRepository(self.databases)
        self.briefs = CampaignBriefLoader(self.dataset_dir / "campaign_briefs")
        self.optimizer = optimizer or BudgetOptimizer()

    def close(self) -> None:
        self.databases.close()

    def __enter__(self) -> "DecisionAgent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _load_case_evidence(self, request: Mapping[str, Any]) -> dict[str, list[EvidenceRecord]]:
        case_id, campaign_id, as_of = str(request["case_id"]), str(request["campaign_id"]), str(request["as_of"])
        scopes = self.repository.get_case_scopes(case_id)
        ads = self.repository.get_advertisements(campaign_id=campaign_id)
        scope_ids = [row.source_id for row in scopes]
        ad_ids = [row.source_id for row in ads]
        deliveries = self.repository.get_deliveries(scope_ids=scope_ids, ad_ids=ad_ids, as_of=as_of)
        delivery_ids = [row.source_id for row in deliveries]
        return {
            "scopes": scopes,
            "ads": ads,
            "deliveries": deliveries,
            "outcome_reports": self.repository.get_outcome_reports(
                delivery_ids, as_of=as_of, event=str(request["success_event"]),
            ),
            "secondary_reports": self.repository.get_secondary_reports(
                delivery_ids, as_of=as_of, metric=str(request["secondary_metric"]),
            ),
            "ad_limits": self.repository.get_ad_limits(as_of=as_of),
            "ab_tests": self.repository.get_ab_test_records(delivery_ids, as_of=as_of),
            "video_segments": self.repository.get_video_segment_metrics(delivery_ids, as_of=as_of),
        }

    @staticmethod
    def _comparison_records(
        request: Mapping[str, Any],
        evidence: Mapping[str, Sequence[EvidenceRecord]],
        optimization: OptimizationResult | None = None,
        context: RequestContext | None = None,
    ) -> list[dict[str, Any]]:
        comparisons = compare_ab_tests(
            evidence["ab_tests"], evidence["deliveries"], evidence["outcome_reports"],
            evidence["secondary_reports"], success_event=str(request["success_event"]),
            objective=str(request["objective"]), as_of=str(request["as_of"]),
            secondary_metric=str(request["secondary_metric"]),
            secondary_operator=str(request["secondary_operator"]),
            secondary_limit=float(request["secondary_limit_pct"]),
            outcome_value_usd=_plain(request.get("outcome_value_usd")),
            incentive_cost_usd=_plain(request.get("incentive_cost_usd")),
            request_context=context,
        )
        result: list[dict[str, Any]] = []
        for comparison in comparisons:
            arms: list[str] = []
            descriptions: list[str] = []
            for arm_id, arm in sorted(comparison.arms.items()):
                arms.append(arm_id)
                primary = arm.objective.metric
                primary_value = "unavailable" if primary.value is None else json.dumps(primary.value, ensure_ascii=False, allow_nan=False)
                outcome_sources = [
                    row for row in primary.source_records if row.source_table == "outcome_reports"
                ]
                primary_reports = "; ".join(
                    f"{row.source_id} delivery={row.data.get('delivery_id')} "
                    f"reported_on={row.data.get('reported_on') or 'unknown'} "
                    f"settles_on={row.data.get('settles_on') or 'not stated'} "
                    f"window_days={row.data.get('window_days') if row.data.get('window_days') is not None else 'unknown'} "
                    f"count={row.data.get('count') if row.data.get('count') is not None else 'null'} "
                    f"status={record_status(row.data, request['as_of'])}"
                    for row in outcome_sources
                ) or "no usable outcome report source"
                description = (
                    f"{arm_id}: deliveries={','.join(arm.delivery_ids) or 'none'}; "
                    f"spend_usd={arm.performance.metrics['spend'].value}; "
                    f"qualifying_outcomes={arm.performance.outcomes.qualifying_outcomes.value}; "
                    f"primary {primary.name}={primary_value} {primary.unit} status={primary.status}; "
                    f"primary reports=[{primary_reports}]"
                )
                if arm.secondary is not None:
                    secondary = arm.secondary
                    metric = secondary.metric
                    inputs = metric.inputs
                    numerator, denominator = inputs.get("numerator"), inputs.get("denominator")
                    aggregate_counts = (
                        f"{numerator}/{denominator} from settled reports"
                        if numerator is not None and denominator is not None
                        else "unavailable from settled reports (not inferred)"
                    )
                    windows = inputs.get("window_days") or []
                    expected_window = inputs.get("expected_window_days")
                    report_notes = []
                    for source in metric.source_records:
                        if source.source_table != "secondary_reports":
                            continue
                        report_status = record_status(source.data, request["as_of"])
                        report_notes.append(
                            f"{source.source_id} delivery={source.data.get('delivery_id')} "
                            f"reported_on={source.data.get('reported_on') or 'unknown'} "
                            f"settles_on={source.data.get('settles_on') or 'not stated'} "
                            f"numerator={source.data.get('numerator') if source.data.get('numerator') is not None else 'null'} "
                            f"denominator={source.data.get('denominator') if source.data.get('denominator') is not None else 'null'} "
                            f"window_days={source.data.get('window_days') if source.data.get('window_days') is not None else 'unknown'} "
                            f"status={report_status}"
                        )
                    secondary_value = "unavailable" if metric.value is None else json.dumps(metric.value, ensure_ascii=False, allow_nan=False)
                    meets = "undetermined" if secondary.meets_limit is None else ("true" if secondary.meets_limit else "false")
                    description += (
                        f"; secondary {metric.name}={secondary_value} {metric.unit} status={metric.status}; "
                        f"operator={secondary.operator} limit={secondary.limit} meets_limit={meets}; "
                        f"aggregate_numerator_denominator={aggregate_counts}; "
                        f"observed_windows_days={windows} expected_window_days={expected_window if expected_window is not None else 'not specified'}; "
                        f"reported_deliveries={inputs.get('reported_delivery_count', 0)} "
                        f"missing_deliveries={inputs.get('missing_delivery_count', 0)}; "
                        f"secondary_reports=[{'; '.join(report_notes) if report_notes else 'none available by cutoff'}]"
                    )
                descriptions.append(description)
            varied = sorted({element for arm in comparison.arms.values() for element in arm.changed_elements})
            fixed_sets = [set(arm.held_fixed) for arm in comparison.arms.values()]
            fixed = sorted(set.intersection(*fixed_sets)) if fixed_sets else []
            result.append({
                "status": "analyzed",
                "comparison_id": comparison.comparison_id,
                "arms": arms,
                "varied": varied,
                "held_fixed": fixed,
                "finding": "Descriptive arm results: " + ". ".join(descriptions) + ". No causal effect is inferred.",
            })
        if optimization is not None:
            result.extend(DecisionAgent._proposed_experiment_records(request, evidence, optimization, context))
        return result

    @staticmethod
    def _proposed_experiment_records(
        request: Mapping[str, Any],
        evidence: Mapping[str, Sequence[EvidenceRecord]],
        optimization: OptimizationResult,
        context: RequestContext | None = None,
    ) -> list[dict[str, Any]]:
        """Propose only explicitly requested, source-backed, feasible-to-assess tests."""
        question = str(request.get("question") or "")
        explicit_request = re.search(
            r"(?:propose\s+(?:one\s+)?(?:follow[- ]up\s+)?a/b\s+test|"
            r"recommend\s+(?:one\s+)?(?:a/b\s+)?test|"
            r"recommend\s+a\s+comparison|how\s+would\s+you\s+test\b|"
            r"what\s+to\s+test\s+next)",
            question,
            re.IGNORECASE,
        )
        if not explicit_request or not optimization.recommendation.allocations:
            return []
        # Without a fully stated future test quote or result deadline, those
        # feasibility estimates cannot be grounded from the supplied inputs.
        test_price_or_timing = re.search(
            r"per\s+arm|setup\s+fee|one[- ]time\s+fee|test\s+slot|signed\s+quote|"
            r"test\s+(?:price|cost)|(?:test|comparison).{0,50}(?:result\s+deadline|review\s+date|results?\s+by)",
            question,
            re.IGNORECASE,
        )
        if test_price_or_timing:
            return []

        if optimization.recommendation.unallocated_budget_usd <= 0:
            return []
        delivery_by_id = {row.source_id: row for row in evidence["deliveries"]}
        ads_by_id = {row.source_id: row for row in evidence["ads"]}
        candidate_by_pair = {candidate.key: candidate for candidate in optimization.candidates}
        funded_allocations = optimization.recommendation.allocations
        proposed: list[dict[str, Any]] = []

        comparisons = compare_ab_tests(
            evidence["ab_tests"], evidence["deliveries"], evidence["outcome_reports"],
            evidence["secondary_reports"], success_event=str(request["success_event"]),
            objective=str(request["objective"]), as_of=str(request["as_of"]),
            secondary_metric=str(request["secondary_metric"]),
            secondary_operator=str(request["secondary_operator"]),
            secondary_limit=float(request["secondary_limit_pct"]),
            outcome_value_usd=_plain(request.get("outcome_value_usd")),
            incentive_cost_usd=_plain(request.get("incentive_cost_usd")),
            request_context=context,
        )
        direction = {
            "cost_per_outcome": "lower cost per outcome",
            "max_confirmed_outcomes": "more confirmed qualifying outcomes",
            "net_value": "higher confirmed net value",
        }.get(str(request["objective"]))
        if direction is None:
            return []
        for comparison in comparisons:
            if len(comparison.arms) != 2:
                continue
            arm_ids = sorted(comparison.arms)
            arms = [comparison.arms[arm_id] for arm_id in arm_ids]
            varied = sorted({item for arm in arms for item in arm.changed_elements})
            fixed_sets = [set(arm.held_fixed) for arm in arms]
            held_fixed = sorted(set.intersection(*fixed_sets))
            if len(varied) != 1 or not held_fixed:
                continue
            # Generic catalog/playback placeholders do not identify an edit and
            # therefore cannot support a grounded follow-up experiment.
            if re.search(
                r"planned comparison|verify (?:the )?treatment|playback window|served ad catalog|"
                r"changed the presentation",
                varied[0],
                re.IGNORECASE,
            ):
                continue

            arm_ads: dict[str, set[str]] = {
                arm.arm_id: {
                    str(delivery_by_id[delivery_id].data["ad_id"])
                    for delivery_id in arm.delivery_ids
                    if delivery_id in delivery_by_id
                    and str(delivery_by_id[delivery_id].data.get("ad_id")) in ads_by_id
                }
                for arm in arms
            }
            if any(not values for values in arm_ads.values()):
                continue
            allocation_match: tuple[Any, str] | None = None
            for allocation in funded_allocations:
                candidate = allocation.candidate
                for arm_id in arm_ids:
                    if candidate.ad_variant_id in arm_ads[arm_id]:
                        allocation_match = (allocation, arm_id)
                        break
                if allocation_match:
                    break
            if allocation_match is None:
                continue
            allocation, current_arm_id = allocation_match
            alternate_arm_id = next(arm_id for arm_id in arm_ids if arm_id != current_arm_id)
            current_candidate = candidate_by_pair.get((allocation.candidate.ad_variant_id, allocation.candidate.scope_id))
            alternate_ads = arm_ads[alternate_arm_id]
            if current_candidate is None or not current_candidate.allocatable:
                continue
            supported_alternates = sorted(
                ad_id for ad_id in alternate_ads
                if (ad_id, allocation.candidate.scope_id) in candidate_by_pair
                and candidate_by_pair[(ad_id, allocation.candidate.scope_id)].allocatable
            )
            if len(supported_alternates) != 1:
                continue
            alternate_ad = supported_alternates[0]
            current_ad = allocation.candidate.ad_variant_id
            arms_out = [
                f"current {current_ad} creative ({current_arm_id})",
                f"existing {alternate_ad} creative ({alternate_arm_id})",
            ]
            secondary_name = str(request["secondary_metric"])
            operator = str(request["secondary_operator"])
            limit = request.get("secondary_limit_pct")
            decision_rule = (
                f"After both versions have settled qualifying-outcome reports and the full secondary measurement window, "
                f"switch from {current_ad} only if the tested version shows {direction} than the current version and "
                f"{secondary_name} is confirmed to satisfy {operator} {limit}. The existing comparison is descriptive; "
                "it does not establish a causal effect or guarantee the retest result."
            )
            proposed.append({
                "status": "proposed",
                "comparison_id": None,
                "arms": arms_out,
                "varied": varied,
                "held_fixed": held_fixed,
                "decision_rule": decision_rule,
            })
            break
        return proposed

    @staticmethod
    def _creative_records(
        optimization: OptimizationResult,
        ads: Sequence[EvidenceRecord],
        video_segments: Sequence[EvidenceRecord],
    ) -> list[dict[str, Any]]:
        """Describe actual funded creatives without claiming an untested lift."""
        by_ad = {row.source_id: row for row in ads}
        funded = sorted({row.candidate.ad_variant_id for row in optimization.recommendation.allocations})
        segment_by_ad: dict[str, list[EvidenceRecord]] = {}
        delivery_ad = {
            delivery.source_id: str(delivery.data.get("ad_id"))
            for candidate in optimization.candidates
            for delivery in candidate.performance.delivery_records
        }
        for segment in video_segments:
            ad_id = delivery_ad.get(str(segment.data.get("delivery_id")))
            if ad_id:
                segment_by_ad.setdefault(ad_id, []).append(segment)
        recommendations: list[dict[str, Any]] = []
        for ad_id in funded:
            ad = by_ad.get(ad_id)
            if ad is None:
                continue
            creative_fields = [
                f"{key}: {value}" for key, value in ad.data.items()
                if value is not None and any(token in key.lower() for token in ("copy", "headline", "creative", "asset", "text", "media"))
            ]
            segments = sorted(segment_by_ad.get(ad_id, ()), key=lambda row: str(row.data.get("segment_start_ms", "")))
            segment = segments[0] if segments else None
            reference = "; ".join(creative_fields[:3]) or (
                f"Video segment {segment.data.get('segment_start_ms')}–{segment.data.get('segment_end_ms')} ms"
                if segment else "Available campaign ad record"
            )
            recommendations.append({
                "ad_variant_id": ad_id,
                "element": "current creative",
                "proposed_change": "Keep this existing ad for the recommended placement; no untested performance improvement is claimed.",
                "reference": reference,
            })
        return recommendations

    @staticmethod
    def _all_evidence_refs(
        record: Mapping[str, Any], evidence: Mapping[str, Sequence[EvidenceRecord]], brief_id: str, as_of: str,
        context: RequestContext | None = None,
    ) -> list[dict[str, str]]:
        refs = list(record.get("evidence_refs_json", []))
        refs.append({"source_id": brief_id, "detail": "Campaign brief used to identify campaign context."})
        if context is not None:
            for fact in context.facts:
                if fact.status == "unavailable":
                    continue
                refs.append({
                    "source_id": fact.source_id,
                    "detail": (
                        f"{fact.source_type} fact {fact.fact_type}={fact.value!r} status={fact.status}; "
                        f"excerpt: {fact.excerpt}"
                    ),
                })
        ab_delivery_ids = {str(row.data.get("delivery_id")) for row in evidence["ab_tests"]}
        for row in evidence["ab_tests"]:
            refs.append({
                "source_id": row.source_id,
                "detail": (
                    f"A/B assignment for comparison {row.data.get('comparison_id')} arm {row.data.get('arm_id')} "
                    f"delivery {row.data.get('delivery_id')}; reported_on={row.data.get('reported_on')}."
                ),
            })
        for table_name in ("outcome_reports", "secondary_reports"):
            for row in evidence[table_name]:
                if str(row.data.get("delivery_id")) not in ab_delivery_ids:
                    continue
                refs.append({
                    "source_id": row.source_id,
                    "detail": (
                        f"A/B arm {table_name} for delivery {row.data.get('delivery_id')}; "
                        f"reported_on={row.data.get('reported_on')}; settles_on={row.data.get('settles_on') or 'not stated'}; "
                        f"status={record_status(row.data, as_of)}."
                    ),
                })
        for row in evidence["video_segments"]:
            refs.append({"source_id": row.source_id, "detail": f"Video segment evidence for delivery {row.data.get('delivery_id')}."})
        unique: dict[str, dict[str, str]] = {}
        for ref in refs:
            source_id = str(ref["source_id"])
            detail = str(ref["detail"])
            if source_id in unique and detail not in unique[source_id]["detail"]:
                unique[source_id]["detail"] += " " + detail
            else:
                unique.setdefault(source_id, {"source_id": source_id, "detail": detail})
        return list(unique.values())

    def process_case(self, request: Mapping[str, Any]) -> CaseOutcome:
        request = {str(key): _plain(value) for key, value in request.items()}
        case_id = str(request["case_id"])
        budget = float(request["budget_usd"])
        try:
            brief = self.briefs.load_for_request(request)
            evidence = self._load_case_evidence(request)
            context = understand_request(
                request, brief.content, scopes=evidence["scopes"], ads=evidence["ads"],
                ad_limits=evidence["ad_limits"],
            )
            candidate_inputs = {key: evidence[key] for key in (
                "scopes", "ads", "deliveries", "outcome_reports", "secondary_reports", "ad_limits",
            )}
            baseline_candidates = self.optimizer.generate_candidates(
                request, **candidate_inputs,
            )
            baseline_eligible = {candidate.key for candidate in baseline_candidates if candidate.allocatable}
            optimization = self.optimizer.optimize(
                request,
                **candidate_inputs,
                context=context,
            )
            record = optimization.as_output_record()
            record["comparisons_json"] = self._comparison_records(request, evidence, optimization, context)
            record["creative_recommendations_json"] = self._creative_records(
                optimization, evidence["ads"], evidence["video_segments"],
            )
            record["evidence_refs_json"] = self._all_evidence_refs(
                record, evidence, brief.source_id, str(request["as_of"]), context,
            )
            final_eligible = {candidate.key for candidate in optimization.candidates if candidate.allocatable}
            newly_supported = (
                str(request.get("objective")) == "net_value"
                and not any(candidate.allocatable for candidate in baseline_candidates)
                and any(candidate.allocatable for candidate in optimization.candidates)
            )
            return CaseOutcome(
                record, False, optimization, context,
                baseline_eligible != final_eligible, newly_supported,
                len(baseline_eligible - final_eligible),
                len(final_eligible - baseline_eligible),
            )
        except Exception as exc:   # Isolate a malformed case; do not conceal it.
            LOGGER.exception("Case %s failed; emitting explicit no-allocation fallback", case_id)
            fallback = {
                "case_id": case_id,
                "allocations_json": [],
                "unallocated_budget_usd": round(budget, 2),
                "decision_metrics_json": [],
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [{"source_id": case_id, "detail": "Request processed using no-allocation fallback because case processing failed."}],
                "rationale": f"No funds allocated; the request could not be fully processed ({type(exc).__name__}). Review the case data and diagnostic log.",
            }
            return CaseOutcome(fallback, True, None)

    def process_requests(self, requests: pd.DataFrame) -> tuple[list[CaseOutcome], dict[str, Any]]:
        outcomes = [self.process_case({key: _plain(value) for key, value in row.items()}) for row in requests.to_dict(orient="records")]
        request_by_id = {
            str(row["case_id"]): row
            for row in requests.to_dict(orient="records")
        }
        objective_summary: dict[str, dict[str, Any]] = {}
        reason_case_ids: dict[str, set[str]] = {}
        total_hard_capacity_cents = 0
        total_recommended_cents = 0
        for item in outcomes:
            case_id = str(item.record["case_id"])
            objective = str(request_by_id[case_id]["objective"])
            bucket = objective_summary.setdefault(objective, {
                "requests": 0, "funded_requests": 0,
                "allocated_budget_usd": 0.0, "unallocated_budget_usd": 0.0,
                "hard_valid_capacity_usd": 0.0, "additional_hard_valid_capacity_usd": 0.0,
            })
            bucket["requests"] += 1
            allocations = item.record["allocations_json"]
            allocated_cents = sum(int(round(float(row["allocation_usd"]) * 100)) for row in allocations)
            unallocated_cents = int(round(float(item.record["unallocated_budget_usd"]) * 100))
            bucket["funded_requests"] += bool(allocations)
            bucket["allocated_budget_usd"] += allocated_cents
            bucket["unallocated_budget_usd"] += unallocated_cents
            total_recommended_cents += allocated_cents
            if item.optimization is not None:
                hard_cents = int(round(item.optimization.hard_valid_capacity_usd * 100))
                additional_cents = max(0, hard_cents - allocated_cents)
                bucket["hard_valid_capacity_usd"] += hard_cents
                bucket["additional_hard_valid_capacity_usd"] += additional_cents
                total_hard_capacity_cents += hard_cents
                for reason in item.optimization.unallocated_reasons:
                    reason_case_ids.setdefault(reason, set()).add(case_id)
        for bucket in objective_summary.values():
            for amount_key in (
                "allocated_budget_usd", "unallocated_budget_usd",
                "hard_valid_capacity_usd", "additional_hard_valid_capacity_usd",
            ):
                bucket[amount_key] = round(bucket[amount_key] / 100, 2)
        report = {
            "requests_processed": len(outcomes),
            "requests_with_allocations": sum(bool(item.record["allocations_json"]) for item in outcomes),
            "total_unallocated_budget_usd": round(sum(float(item.record["unallocated_budget_usd"]) for item in outcomes), 2),
            "fallback_cases": sum(item.failed for item in outcomes),
            "fallback_case_ids": [item.record["case_id"] for item in outcomes if item.failed],
            "explicit_economic_facts": sum(
                fact.status == "explicit" and fact.fact_type in {"outcome_value", "incentive_cost", "economic_value"}
                for item in outcomes if item.context for fact in item.context.facts
            ),
            "ambiguous_economic_facts": sum(
                fact.status == "ambiguous" and fact.fact_type in {"outcome_value", "incentive_cost", "economic_value"}
                for item in outcomes if item.context for fact in item.context.facts
            ),
            "actionable_constraints_extracted": sum(
                constraint.status == "explicit"
                for item in outcomes if item.context for constraint in item.context.constraints
            ),
            "conflicts_detected": sum(len(item.context.conflicts) for item in outcomes if item.context),
            "net_value_cases_newly_supported": sum(item.newly_supported_net_value for item in outcomes),
            "requests_with_candidate_set_changes": sum(item.candidate_set_changed for item in outcomes),
            "candidate_pairs_blocked_by_context": sum(item.context_blocked_candidate_pairs for item in outcomes),
            "candidate_pairs_enabled_by_context": sum(item.context_enabled_candidate_pairs for item in outcomes),
            "total_recommended_allocation_usd": round(total_recommended_cents / 100, 2),
            "total_hard_valid_capacity_usd": round(total_hard_capacity_cents / 100, 2),
            "additional_hard_valid_capacity_usd": round(max(0, total_hard_capacity_cents - total_recommended_cents) / 100, 2),
            "requests_with_additional_hard_valid_capacity": sum(
                item.optimization is not None
                and item.optimization.hard_valid_capacity_usd * 100
                > sum(int(round(float(row["allocation_usd"]) * 100)) for row in item.record["allocations_json"]) + 0.5
                for item in outcomes
            ),
            "objective_distribution": objective_summary,
            "unallocated_reason_case_counts": {
                reason: len(case_ids) for reason, case_ids in sorted(reason_case_ids.items())
            },
        }
        return outcomes, report


class OutputValidator:
    """Validate CSV-contract structure and optimizer-backed allocation legality."""

    @staticmethod
    def validate(
        records: Sequence[Mapping[str, Any]],
        requests: pd.DataFrame,
        *,
        outcomes: Sequence[CaseOutcome] | None = None,
    ) -> None:
        expected_ids = [str(value) for value in requests["case_id"].tolist()]
        actual_ids = [str(row.get("case_id")) for row in records]
        if len(records) != 500:
            raise OutputValidationError(f"Expected exactly 500 output rows; found {len(records)}")
        if actual_ids != expected_ids or len(set(actual_ids)) != len(expected_ids):
            raise OutputValidationError("Output case IDs must appear once each in request order")
        request_by_id = {str(row["case_id"]): row for row in requests.to_dict(orient="records")}
        outcome_by_id = {str(item.record["case_id"]): item for item in outcomes or ()}
        for row in records:
            if tuple(row.keys()) != OUTPUT_COLUMNS:
                raise OutputValidationError(f"{row.get('case_id')}: columns/order do not match the contract")
            for column in JSON_COLUMNS:
                value = row[column]
                if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
                    raise OutputValidationError(f"{row['case_id']}: {column} must be an array of objects")
                try:
                    json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise OutputValidationError(f"{row['case_id']}: invalid JSON value in {column}") from exc
            for metric in row["decision_metrics_json"]:
                if not {"ad_variant_id", "scope", "primary", "secondary"}.issubset(metric):
                    raise OutputValidationError(f"{row['case_id']}: decision metric is missing required fields")
                if not isinstance(metric["scope"], dict) or "scope_id" not in metric["scope"]:
                    raise OutputValidationError(f"{row['case_id']}: invalid metric scope")
                for label in ("primary", "secondary"):
                    item = metric[label]
                    if not isinstance(item, dict) or not {"name", "value", "unit", "status"}.issubset(item):
                        raise OutputValidationError(f"{row['case_id']}: invalid {label} metric")
                    if item["value"] is not None and (isinstance(item["value"], bool) or not isinstance(item["value"], (int, float)) or not math.isfinite(item["value"])):
                        raise OutputValidationError(f"{row['case_id']}: metric values must be numeric or null")
                secondary = metric["secondary"]
                if not {"operator", "limit", "meets_limit"}.issubset(secondary) or secondary["operator"] not in ("<=", ">="):
                    raise OutputValidationError(f"{row['case_id']}: secondary metric limit fields are invalid")
                if secondary["meets_limit"] not in (True, False, None):
                    raise OutputValidationError(f"{row['case_id']}: meets_limit must be true, false, or null")
            for creative in row["creative_recommendations_json"]:
                if not {"ad_variant_id", "element", "proposed_change"}.issubset(creative) or not isinstance(creative["proposed_change"], str):
                    raise OutputValidationError(f"{row['case_id']}: creative recommendation lacks required fields")
            for comparison in row["comparisons_json"]:
                if not {"status", "comparison_id", "arms", "varied", "held_fixed"}.issubset(comparison):
                    raise OutputValidationError(f"{row['case_id']}: comparison is missing required fields")
                if any(not isinstance(comparison[field], list) or any(not isinstance(value, str) for value in comparison[field]) for field in ("arms", "varied", "held_fixed")):
                    raise OutputValidationError(f"{row['case_id']}: comparison arms/design fields must be string arrays")
                common = {"status", "comparison_id", "arms", "varied", "held_fixed"}
                if comparison["status"] == "analyzed":
                    if set(comparison) != common | {"finding"} or not isinstance(comparison.get("comparison_id"), str):
                        raise OutputValidationError(f"{row['case_id']}: analyzed comparison fields do not match the published guide")
                    if not isinstance(comparison["finding"], str) or not comparison["finding"].strip():
                        raise OutputValidationError(f"{row['case_id']}: analyzed comparison requires a nonempty finding")
                elif comparison["status"] == "proposed":
                    allowed = common | {"decision_rule", "estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"}
                    if set(comparison) - allowed or not set(comparison).issubset(allowed):
                        raise OutputValidationError(f"{row['case_id']}: proposed comparison contains undocumented fields")
                    if comparison["comparison_id"] is not None or not isinstance(comparison.get("decision_rule"), str) or not comparison["decision_rule"].strip():
                        raise OutputValidationError(f"{row['case_id']}: proposed comparison requires null ID and decision rule")
                    if "available_for_test_usd" in comparison and (
                        isinstance(comparison["available_for_test_usd"], bool)
                        or not isinstance(comparison["available_for_test_usd"], (int, float))
                        or not math.isfinite(comparison["available_for_test_usd"])
                    ):
                        raise OutputValidationError(f"{row['case_id']}: available_for_test_usd must be finite numeric USD")
                    for key in ("fits_budget", "fits_deadline"):
                        if key in comparison and not isinstance(comparison[key], bool):
                            raise OutputValidationError(f"{row['case_id']}: {key} must be boolean")
                else:
                    raise OutputValidationError(f"{row['case_id']}: unsupported comparison status")
            for ref in row["evidence_refs_json"]:
                if not {"source_id", "detail"}.issubset(ref) or not all(isinstance(ref[key], str) and ref[key] for key in ("source_id", "detail")):
                    raise OutputValidationError(f"{row['case_id']}: evidence references require source_id and detail")
            if not isinstance(row["rationale"], str) or not row["rationale"].strip():
                raise OutputValidationError(f"{row['case_id']}: rationale must be a nonempty string")
            budget = float(request_by_id[row["case_id"]]["budget_usd"])
            unallocated = row["unallocated_budget_usd"]
            if isinstance(unallocated, bool) or not isinstance(unallocated, (int, float)) or not math.isfinite(unallocated) or unallocated < 0:
                raise OutputValidationError(f"{row['case_id']}: unallocated budget must be a finite nonnegative number")
            total = 0.0
            scope_totals: dict[str, float] = {}
            pair_totals: dict[tuple[str, str], float] = {}
            for allocation in row["allocations_json"]:
                if set(allocation) != {"ad_variant_id", "scope", "allocation_usd"}:
                    raise OutputValidationError(f"{row['case_id']}: allocation object fields do not match the contract")
                if not isinstance(allocation["ad_variant_id"], str) or not isinstance(allocation["scope"], dict) or set(allocation["scope"]) != {"scope_id"}:
                    raise OutputValidationError(f"{row['case_id']}: invalid ad/scope allocation identifiers")
                amount = allocation["allocation_usd"]
                if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount <= 0:
                    raise OutputValidationError(f"{row['case_id']}: allocation must be positive finite USD")
                total += amount
                scope_id = allocation["scope"]["scope_id"]
                scope_totals[scope_id] = scope_totals.get(scope_id, 0.0) + amount
                pair = (allocation["ad_variant_id"], scope_id)
                pair_totals[pair] = pair_totals.get(pair, 0.0) + amount
                if outcomes is not None:
                    result = outcome_by_id.get(row["case_id"])
                    candidate = next((c for c in result.optimization.candidates if c.key == pair and c.allocatable), None) if result and result.optimization else None
                    if candidate is None or pair_totals[pair] > candidate.spend_cap_cents / 100 + 0.000001:
                        raise OutputValidationError(f"{row['case_id']}: allocation lacks an eligible evidence-backed candidate or exceeds its ad cap")
                    result_context = result.context if result is not None else None
                    if (
                        candidate is not None
                        and not (result_context is not None and result_context.requires_full_block)
                        and pair_totals[pair] > candidate.evidence_spend_cap_cents / 100 + 0.000001
                    ):
                        raise OutputValidationError(f"{row['case_id']}: allocation exceeds cutoff-visible settled historical spend envelope")
                    if scope_totals[scope_id] > candidate.scope_cap_cents / 100 + 0.000001:
                        raise OutputValidationError(f"{row['case_id']}: cumulative scope spending cap exceeded")
                    context = result.context
                    if context is not None and context.requires_full_block and (
                        candidate.required_block_cents is None
                        or round(float(amount) * 100) != candidate.required_block_cents
                    ):
                        raise OutputValidationError(f"{row['case_id']}: allocation does not match a source-backed full block")
            if round(total + float(unallocated), 2) != round(budget, 2) or total > budget + 0.000001:
                raise OutputValidationError(f"{row['case_id']}: allocations and unallocated budget do not reconcile")
            if outcomes is not None and outcome_by_id[row["case_id"]].failed and row["allocations_json"]:
                raise OutputValidationError(f"{row['case_id']}: fallback case cannot contain allocations")
            if outcomes is not None:
                result = outcome_by_id[row["case_id"]]
                context = result.context
                if context is not None:
                    if context.max_allocations is not None and len(row["allocations_json"]) > context.max_allocations:
                        raise OutputValidationError(f"{row['case_id']}: allocation count exceeds an explicit request restriction")
                    if context.requires_full_block:
                        if row["allocations_json"] and result.optimization is None:
                            raise OutputValidationError(f"{row['case_id']}: full-block allocation has no optimization evidence")

    @staticmethod
    def write_csv(path: str | Path, records: Sequence[Mapping[str, Any]]) -> None:
        output_path = Path(path)
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, lineterminator="\n", extrasaction="raise")
            writer.writeheader()
            for row in records:
                serialized = dict(row)
                for column in JSON_COLUMNS:
                    serialized[column] = json.dumps(row[column], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                writer.writerow(serialized)

    @staticmethod
    def validate_csv(
        path: str | Path,
        requests: pd.DataFrame,
        *,
        outcomes: Sequence[CaseOutcome] | None = None,
    ) -> list[dict[str, Any]]:
        output_path = Path(path)
        raw = output_path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf") or b"\r\n" in raw:
            raise OutputValidationError("CSV must be UTF-8 without BOM and use LF line endings")
        with output_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
                raise OutputValidationError("CSV header does not match exact required columns/order")
            parsed = list(reader)
        converted: list[dict[str, Any]] = []
        for row in parsed:
            item: dict[str, Any] = dict(row)
            try:
                for column in JSON_COLUMNS:
                    item[column] = json.loads(row[column])
                item["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise OutputValidationError(f"{row.get('case_id')}: malformed CSV JSON or numeric cell") from exc
            converted.append(item)
        OutputValidator.validate(converted, requests, outcomes=outcomes)
        return converted


def run_full_dataset(
    dataset_dir: str | Path,
    output_path: str | Path,
    *,
    expected_count: int = 500,
) -> dict[str, Any]:
    dataset = Path(dataset_dir).resolve()
    requests = load_requests(dataset / "marketing_requests.csv", expected_count=expected_count)
    with DecisionAgent(dataset) as agent:
        outcomes, diagnostics = agent.process_requests(requests)
    records = [item.record for item in outcomes]
    OutputValidator.validate(records, requests, outcomes=outcomes)
    OutputValidator.write_csv(output_path, records)
    OutputValidator.validate_csv(output_path, requests, outcomes=outcomes)
    diagnostics["output_path"] = str(Path(output_path).resolve())
    diagnostics["output_rows_validated"] = len(records)
    return diagnostics


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate and validate MarketMind X output.csv")
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--output", default="output.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run_full_dataset(args.dataset, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
