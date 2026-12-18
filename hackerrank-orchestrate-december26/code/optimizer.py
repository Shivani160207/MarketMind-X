"""Deterministic, evidence-gated budget optimization (no forecasts or writer)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import math
from typing import Any, Iterable, Mapping, Sequence

from analytics import (
    ObjectiveAnalysis,
    PerformanceAnalysis,
    SecondaryAnalysis,
    analyze_objective,
    analyze_performance,
    analyze_secondary_metric,
)
from data_foundation import (
    EligibilityError,
    EvidenceRecord,
    applicable_ad_limits,
    current_ad_limit,
    is_delivery_historical,
    is_report_published,
    validate_allocation,
    validate_client_scope,
)
from request_understanding import RequestContext, candidate_constraint_reasons


CAPACITY_KEY = tuple[str, str]  # (ad_variant_id, scope_id)


def _data(record: EvidenceRecord | Mapping[str, Any]) -> Mapping[str, Any]:
    return record.data if isinstance(record, EvidenceRecord) else record


def _source(record: EvidenceRecord | Mapping[str, Any]) -> EvidenceRecord | None:
    return record if isinstance(record, EvidenceRecord) else None


def _number(value: Any) -> float | None:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _cents(value: Any) -> int:
    number = _number(value)
    if number is None or number < 0:
        raise ValueError(f"Expected a finite nonnegative USD amount, got {value!r}")
    try:
        decimal_value = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid USD amount: {value!r}") from exc
    cents = decimal_value * 100
    nearest_cent = cents.to_integral_value()
    # Aggregating binary floats can leave harmless tails such as
    # 880.1600000000001. Allow only numerical representation noise, while
    # still rejecting genuine sub-cent currency amounts.
    if abs(cents - nearest_cent) > Decimal("0.000001"):
        raise ValueError(f"USD amount must be expressible in cents: {value!r}")
    return int(nearest_cent)


def _usd(cents: int) -> float:
    return float(Decimal(cents) / 100)


@dataclass(frozen=True)
class Candidate:
    ad_variant_id: str
    scope_id: str
    ad_record: EvidenceRecord
    scope_record: EvidenceRecord
    ad_limit: EvidenceRecord | None
    performance: PerformanceAnalysis
    objective: ObjectiveAnalysis
    secondary: SecondaryAnalysis
    evidence_records: tuple[EvidenceRecord, ...]
    spend_cap_cents: int
    evidence_spend_cap_cents: int
    scope_cap_cents: int
    capacity_remaining: int | None
    capacity_units_reserved: int | None
    required_block_cents: int | None
    allocatable: bool
    evidence_class: str
    reasons: tuple[str, ...]
    score: float

    @property
    def key(self) -> CAPACITY_KEY:
        return (self.ad_variant_id, self.scope_id)

    @property
    def primary(self):
        return self.objective.metric

    def decision_metric(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "spend_usd": self.performance.metrics["spend"].value,
            "qualifying_outcomes": self.performance.outcomes.qualifying_outcomes.value,
            "evidence_class": self.evidence_class,
            "allocation_status": "eligible" if self.allocatable else "not_funded",
            "primary": {
                "name": self.primary.name,
                "value": self.primary.value,
                "unit": self.primary.unit,
                "status": self.primary.status,
            },
            "secondary": {
                "name": self.secondary.metric.name,
                "value": self.secondary.metric.value,
                "unit": self.secondary.metric.unit,
                "status": self.secondary.metric.status,
                "operator": self.secondary.operator,
                "limit": self.secondary.limit,
                "meets_limit": self.secondary.meets_limit,
            },
            "exclusion_reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class Allocation:
    candidate: Candidate
    allocation_cents: int

    @property
    def allocation_usd(self) -> float:
        return _usd(self.allocation_cents)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.candidate.ad_variant_id,
            "scope": {"scope_id": self.candidate.scope_id},
            "allocation_usd": self.allocation_usd,
        }


@dataclass(frozen=True)
class ScenarioResult:
    profile: str
    allocations: tuple[Allocation, ...]
    budget_usd: float
    allocated_budget_usd: float
    unallocated_budget_usd: float
    policy_reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "allocations": [allocation.as_dict() for allocation in self.allocations],
            "budget_usd": self.budget_usd,
            "allocated_budget_usd": self.allocated_budget_usd,
            "unallocated_budget_usd": self.unallocated_budget_usd,
            "policy_reason": self.policy_reason,
        }


@dataclass(frozen=True)
class OptimizationResult:
    case_id: str
    objective: str
    selected_profile: str
    selection_reason: str
    candidates: tuple[Candidate, ...]
    scenarios: Mapping[str, ScenarioResult]
    recommendation: ScenarioResult
    budget_usd: float
    as_of: str
    unallocated_reasons: tuple[str, ...]
    hard_valid_capacity_usd: float

    def evidence_refs(self) -> list[dict[str, str]]:
        seen: set[tuple[str, str]] = set()
        refs: list[dict[str, str]] = [
            {
                "source_id": self.case_id,
                "detail": f"Request objective {self.objective}; budget ${self.budget_usd:.2f}; evidence cutoff {self.as_of}.",
            }
        ]
        for candidate in self.candidates:
            for record in candidate.evidence_records:
                key = (record.source_table, record.source_id)
                if key in seen:
                    continue
                seen.add(key)
                refs.append(
                    {
                        "source_id": record.source_id,
                        "detail": f"{record.source_table} record used to evaluate {candidate.ad_variant_id} in {candidate.scope_id}.",
                    }
                )
        refs.sort(key=lambda item: (item["source_id"], item["detail"]))
        return refs

    def rationale(self) -> str:
        funded = self.recommendation.allocations
        unallocated = self.recommendation.unallocated_budget_usd
        unallocated_note = (
            f" Unallocated ${unallocated:.2f}: " + "; ".join(self.unallocated_reasons) + "."
            if unallocated > 0 and self.unallocated_reasons else ""
        )
        if not funded:
            return (
                f"Leave the ${unallocated:.2f} unallocated. "
                + ("; ".join(self.unallocated_reasons) if self.unallocated_reasons else "No evidence-bounded allocation was supported.")
                + " Historical results are not a forecast."
            )
        funded_text = "; ".join(
            f"{item.candidate.ad_variant_id} in {item.candidate.scope_id}: ${item.allocation_usd:.2f}"
            for item in funded
        )
        return (
            f"Selected {self.selected_profile}: {self.selection_reason} Fund {funded_text}. "
            f"Historical results rank candidates; they do not forecast future performance."
            f"{unallocated_note}"
        )

    def as_output_record(self) -> dict[str, Any]:
        """Return the output-contract fields as Python values; does not write CSV."""
        decision_metrics = [candidate.decision_metric() for candidate in self.candidates]
        return {
            "case_id": self.case_id,
            "allocations_json": [row.as_dict() for row in self.recommendation.allocations],
            "unallocated_budget_usd": self.recommendation.unallocated_budget_usd,
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": self.evidence_refs(),
            "rationale": self.rationale(),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "objective": self.objective,
            "selected_profile": self.selected_profile,
            "selection_reason": self.selection_reason,
            "recommendation": self.recommendation.as_dict(),
            "scenarios": {key: value.as_dict() for key, value in self.scenarios.items()},
            "capacity_comparison": {
                "comparison_type": "hard_valid_capacity_ceiling",
                "recommended_allocation_usd": self.recommendation.allocated_budget_usd,
                "hard_valid_capacity_usd": self.hard_valid_capacity_usd,
                "additional_hard_valid_capacity_usd": round(max(0.0, self.hard_valid_capacity_usd - self.recommendation.allocated_budget_usd), 2),
                "interpretation": "Capacity comparison only; not a forecast or expected performance estimate.",
            },
            "unallocated_reasons": list(self.unallocated_reasons),
            "candidate_assessments": [
                {
                    **candidate.decision_metric(),
                    "spend_cap_usd": _usd(candidate.spend_cap_cents),
                    "evidence_spend_cap_usd": _usd(candidate.evidence_spend_cap_cents),
                    "historical_rank_score": candidate.score,
                    "capacity_remaining": candidate.capacity_remaining,
                    "capacity_units_reserved": candidate.capacity_units_reserved,
                    "sources": [
                        {"source_table": row.source_table, "source_id": row.source_id}
                        for row in candidate.evidence_records
                    ],
                }
                for candidate in self.candidates
            ],
            "output_record": self.as_output_record(),
        }


class CapacityLedger:
    """Tracks explicit capacity reservations within one scenario run."""

    def __init__(self, capacities: Mapping[CAPACITY_KEY, int]):
        self.capacities = {key: int(value) for key, value in capacities.items()}
        self.used: dict[CAPACITY_KEY, int] = {key: 0 for key in capacities}

    def can_reserve(self, key: CAPACITY_KEY, units: int) -> bool:
        if units < 0 or key not in self.capacities:
            return False
        return self.used.get(key, 0) + units <= self.capacities[key]

    def reserve(self, key: CAPACITY_KEY, units: int) -> None:
        if not self.can_reserve(key, units):
            raise EligibilityError(f"Capacity reservation exceeds remaining units for {key}")
        self.used[key] = self.used.get(key, 0) + units


class BudgetOptimizer:
    """Build evidence-gated candidates and run three deterministic profiles."""

    def generate_candidates(
        self,
        request: Mapping[str, Any],
        *,
        scopes: Iterable[EvidenceRecord],
        ads: Iterable[EvidenceRecord],
        deliveries: Iterable[EvidenceRecord],
        outcome_reports: Iterable[EvidenceRecord],
        secondary_reports: Iterable[EvidenceRecord],
        ad_limits: Iterable[EvidenceRecord],
        capacity_units_per_allocation: Mapping[CAPACITY_KEY, int] | None = None,
        expected_window_days: int | None = None,
        context: RequestContext | None = None,
    ) -> list[Candidate]:
        """Assess every same-campaign ad and case-specific eligible scope pair."""
        case_id = str(request["case_id"])
        campaign_id = str(request["campaign_id"])
        as_of = request["as_of"]
        objective = str(request["objective"])
        success_event = str(request["success_event"])
        secondary_name = str(request["secondary_metric"])
        operator = str(request["secondary_operator"])
        limit = _number(request.get("secondary_limit_pct"))
        if limit is None:
            raise ValueError("secondary_limit_pct must be a finite number")
        if operator not in ("<=", ">="):
            raise ValueError(f"Unsupported secondary operator: {operator}")
        request_budget = _number(request.get("budget_usd"))
        if request_budget is None or request_budget < 0:
            raise ValueError("budget_usd must be finite and nonnegative")

        scope_rows = [scope for scope in scopes if _data(scope).get("case_id") == case_id]
        ad_rows = [
            ad for ad in ads
            if _data(ad).get("campaign_id") == campaign_id
            and _data(ad).get("ad_source") == "campaign"
        ]
        delivery_rows = [
            row for row in deliveries
            if is_delivery_historical(row.data, as_of)
        ]
        visible_outcomes = [
            row for row in outcome_reports
            if is_report_published(row.data, as_of)
        ]
        visible_secondary = [
            row for row in secondary_reports
            if is_report_published(row.data, as_of)
        ]
        visible_limits = [
            row for row in ad_limits
            if row.data.get("effective_on") is not None
            and row.data.get("reported_on") is not None
            and row.data["effective_on"] <= str(as_of)
            and row.data["reported_on"] <= str(as_of)
        ]
        capacity_map = capacity_units_per_allocation or {}
        candidates: list[Candidate] = []

        for scope in sorted(scope_rows, key=lambda row: row.source_id):
            scope_data = scope.data
            if scope_data.get("eligible") not in (1, True):
                continue
            for ad in sorted(ad_rows, key=lambda row: row.source_id):
                ad_id, scope_id = ad.source_id, scope.source_id
                pair_deliveries = [
                    row for row in delivery_rows
                    if row.data.get("scope_id") == scope_id and row.data.get("ad_id") == ad_id
                ]
                delivery_ids = {row.source_id for row in pair_deliveries}
                pair_outcomes = [
                    row for row in visible_outcomes
                    if str(row.data.get("delivery_id")) in delivery_ids
                ]
                pair_secondary = [
                    row for row in visible_secondary
                    if str(row.data.get("delivery_id")) in delivery_ids
                ]
                pair_limits = applicable_ad_limits(
                    visible_limits, scope_id=scope_id, ad_id=ad_id, as_of=as_of
                )
                selected_limit = current_ad_limit(
                    pair_limits, scope_id=scope_id, ad_id=ad_id, as_of=as_of
                )
                selected_limit_record = _source(selected_limit) if selected_limit is not None else None
                performance = analyze_performance(
                    pair_deliveries, pair_outcomes,
                    success_event=success_event, as_of=as_of,
                )
                economic = context.economic_terms(ad_id, scope_id) if context is not None else None
                economic_sources = context.evidence_records() if context is not None else ()
                outcome_value = economic.outcome_value_usd if economic is not None else request.get("outcome_value_usd")
                incentive_cost = economic.incentive_cost_usd if economic is not None else request.get("incentive_cost_usd")
                objective_result = analyze_objective(
                    performance,
                    objective=objective,
                    outcome_value_usd=outcome_value,
                    incentive_cost_usd=incentive_cost,
                    semantic_type=economic.semantic_type if economic is not None else (
                        "contribution_margin" if request.get("outcome_value_usd") is not None else None
                    ),
                    incentive_known=economic.incentive_known if economic is not None else _number(incentive_cost) is not None,
                    incentive_included_in_value=economic.incentive_included_in_value if economic is not None else False,
                    economic_source_records=economic_sources,
                )
                secondary_result = analyze_secondary_metric(
                    pair_secondary,
                    delivery_ids=delivery_ids,
                    metric_name=secondary_name,
                    as_of=as_of,
                    operator=operator,
                    limit=limit,
                    expected_window_days=expected_window_days,
                )
                reasons: list[str] = []
                try:
                    validate_client_scope(scope_data, case_id)
                except EligibilityError as exc:
                    reasons.append(str(exc))

                scope_cap = _number(scope_data.get("max_spend_usd"))
                if scope_cap is None:
                    reasons.append("scope_spend_cap_missing")
                    scope_cap_cents = 0
                else:
                    scope_cap_cents = _cents(scope_cap)
                    if scope_cap_cents <= 0:
                        reasons.append("scope_spend_cap_is_zero")
                spend_cap_cents = scope_cap_cents
                capacity_remaining: int | None = None
                capacity_units_reserved: int | None = None
                if selected_limit is not None:
                    limit_data = _data(selected_limit)
                    limit_cap = _number(limit_data.get("max_spend_usd"))
                    if limit_cap is None:
                        reasons.append("ad_limit_has_no_spend_ceiling")
                    else:
                        limit_cents = _cents(limit_cap)
                        spend_cap_cents = min(spend_cap_cents, limit_cents)
                        if limit_cents <= 0:
                            reasons.append("ad_spend_limit_is_zero")
                    if limit_data.get("remaining_capacity") is not None:
                        capacity_remaining = int(limit_data["remaining_capacity"])
                        if capacity_remaining <= 0:
                            reasons.append("ad_remaining_capacity_is_zero")
                        else:
                            raw_units = capacity_map.get((ad_id, scope_id))
                            if raw_units is None:
                                reasons.append("capacity_units_not_provided; refusing to assume unlimited capacity")
                            else:
                                units_value = _number(raw_units)
                                if units_value is None or not units_value.is_integer():
                                    reasons.append("capacity_reservation_must_be_a_whole_number")
                                else:
                                    capacity_units_reserved = int(units_value)
                                    if capacity_units_reserved <= 0:
                                        reasons.append("capacity_reservation_must_be_positive")
                                    elif capacity_units_reserved > capacity_remaining:
                                        reasons.append("requested_capacity_exceeds_remaining_capacity")
                if spend_cap_cents <= 0 and not any(reason.endswith("is_zero") for reason in reasons):
                    reasons.append("no_positive_known_spend_cap")

                primary = objective_result.metric
                if primary.status != "confirmed":
                    reasons.append("primary_measurement_not_confirmed")
                if secondary_result.metric.status != "confirmed":
                    reasons.append("secondary_measurement_not_confirmed")
                elif secondary_result.meets_limit is False:
                    reasons.append("secondary_limit_failed")
                elif secondary_result.meets_limit is not True:
                    reasons.append("secondary_limit_not_established")

                spend_value = performance.metrics["spend"].value
                count_value = performance.outcomes.qualifying_outcomes.value
                if spend_value is None or spend_value <= 0:
                    reasons.append("historical_spend_missing_or_zero")
                if count_value is None or count_value <= 0:
                    reasons.append("no_confirmed_qualifying_outcomes")
                if objective == "net_value" and (primary.value is None or primary.value <= 0):
                    reasons.append("net_value_not_positive_or_unavailable")
                if objective not in {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}:
                    raise ValueError(f"Unsupported objective: {objective}")
                reasons.extend(candidate_constraint_reasons(
                    context,
                    scope=scope_data,
                    ad=_data(ad),
                    qualifying_outcomes=int(count_value) if count_value is not None else None,
                ))
                required_block_cents = None
                if context is not None and context.requires_full_block:
                    block_price = context.reservation_price(ad_id, scope_id)
                    if block_price is None:
                        reasons.append("full_block_amount_unavailable")
                    else:
                        required_block_cents = _cents(block_price)

                settled_spend = 0
                if (
                    spend_value is not None and spend_value > 0
                    and primary.status == "confirmed"
                    and secondary_result.metric.status == "confirmed"
                    and secondary_result.meets_limit is True
                ):
                    # The exposure envelope uses only cutoff-visible delivery
                    # spend whose primary and secondary evidence has settled.
                    settled_spend = _cents(spend_value)
                evidence_spend_cap_cents = min(spend_cap_cents, settled_spend)

                score = self._historical_score(objective, primary.value, spend_value, count_value)
                if not math.isfinite(score) or score <= 0:
                    reasons.append("historical_objective_score_unavailable")
                reasons = list(dict.fromkeys(reasons))
                if "secondary_limit_failed" in reasons:
                    evidence_class = "violating_secondary_limit"
                elif "primary_measurement_not_confirmed" in reasons or "no_confirmed_qualifying_outcomes" in reasons:
                    evidence_class = "insufficient_measurement"
                elif "secondary_measurement_not_confirmed" in reasons:
                    evidence_class = "limited_evidence"
                elif reasons:
                    evidence_class = "hard_constraint_blocked"
                else:
                    evidence_class = "strong_evidence"

                evidence: dict[tuple[str, str], EvidenceRecord] = {
                    (ad.source_table, ad.source_id): ad,
                    (scope.source_table, scope.source_id): scope,
                }
                source_candidates: Sequence[EvidenceRecord] = [
                    *pair_deliveries,
                    *pair_outcomes,
                    *pair_secondary,
                    *([selected_limit_record] if selected_limit_record is not None else []),
                    *performance.outcomes.qualifying_outcomes.source_records,
                    *secondary_result.metric.source_records,
                ]
                for row in source_candidates:
                    evidence[(row.source_table, row.source_id)] = row
                for row in economic_sources:
                    evidence[(row.source_table, row.source_id)] = row
                candidates.append(
                    Candidate(
                        ad_variant_id=ad_id,
                        scope_id=scope_id,
                        ad_record=ad,
                        scope_record=scope,
                        ad_limit=selected_limit_record,
                        performance=performance,
                        objective=objective_result,
                        secondary=secondary_result,
                        evidence_records=tuple(evidence[key] for key in sorted(evidence)),
                        spend_cap_cents=spend_cap_cents,
                        evidence_spend_cap_cents=evidence_spend_cap_cents,
                        scope_cap_cents=scope_cap_cents,
                        capacity_remaining=capacity_remaining,
                        capacity_units_reserved=capacity_units_reserved,
                        required_block_cents=required_block_cents,
                        allocatable=not reasons,
                        evidence_class=evidence_class,
                        reasons=tuple(reasons),
                        score=score if math.isfinite(score) else 0.0,
                    )
                )
        return sorted(candidates, key=lambda candidate: (candidate.ad_variant_id, candidate.scope_id))

    @staticmethod
    def _historical_score(
        objective: str,
        primary_value: float | int | None,
        spend_value: float | int | None,
        outcomes: float | int | None,
    ) -> float:
        if spend_value is None or spend_value <= 0:
            return 0.0
        if objective == "cost_per_outcome":
            return 1.0 / float(primary_value) if primary_value is not None and primary_value > 0 else 0.0
        if objective == "max_confirmed_outcomes":
            return float(outcomes) / float(spend_value) if outcomes is not None and outcomes > 0 else 0.0
        if objective == "net_value":
            return float(primary_value) / float(spend_value) if primary_value is not None and primary_value > 0 else 0.0
        return 0.0

    @staticmethod
    def _rank(candidates: Iterable[Candidate], objective: str) -> list[Candidate]:
        eligible = [candidate for candidate in candidates if candidate.allocatable]

        def rank_key(candidate: Candidate) -> tuple[Any, ...]:
            count = float(candidate.performance.outcomes.qualifying_outcomes.value or 0)
            supported_spend = candidate.evidence_spend_cap_cents
            if objective == "cost_per_outcome":
                return (-candidate.score, -count, -supported_spend, candidate.ad_variant_id, candidate.scope_id)
            if objective == "max_confirmed_outcomes":
                return (-count, -candidate.score, -supported_spend, candidate.ad_variant_id, candidate.scope_id)
            if objective == "net_value":
                return (-candidate.score, -float(candidate.primary.value or 0), -count,
                        -supported_spend, candidate.ad_variant_id, candidate.scope_id)
            raise ValueError(f"Unsupported objective: {objective}")

        return sorted(eligible, key=rank_key)

    def _run_profile(
        self,
        profile: str,
        candidates: Sequence[Candidate],
        budget_cents: int,
        *,
        objective: str,
        as_of: Any,
        max_allocations: int | None = None,
        full_block_required: bool = False,
        evidence_bounded: bool = True,
    ) -> ScenarioResult:
        """Allocate in objective rank order to supported spend or hard caps."""
        ranked = self._rank(candidates, objective)
        if max_allocations is not None:
            ranked = ranked[:max_allocations]
        allocated: dict[CAPACITY_KEY, int] = {candidate.key: 0 for candidate in ranked}
        scope_used: dict[str, int] = {}
        capacities = {
            candidate.key: candidate.capacity_remaining
            for candidate in ranked
            if candidate.capacity_remaining is not None
        }
        ledger = CapacityLedger({key: int(value) for key, value in capacities.items()})
        capacity_reserved_keys: set[CAPACITY_KEY] = set()

        def reserve_once(candidate: Candidate) -> None:
            if candidate.capacity_remaining is not None and candidate.key not in capacity_reserved_keys:
                self._reserve_capacity(candidate, ledger)
                capacity_reserved_keys.add(candidate.key)

        remaining = budget_cents
        for candidate in ranked:
            if remaining <= 0:
                break
            if full_block_required:
                amount = candidate.required_block_cents
                if amount is None:
                    continue
            else:
                amount = self._available_cents(
                    candidate, allocated, scope_used,
                    spend_limit_cents=(
                        candidate.evidence_spend_cap_cents
                        if evidence_bounded else candidate.spend_cap_cents
                    ),
                )
                amount = min(amount, remaining)
            if amount <= 0 or amount > remaining:
                continue
            if amount > self._available_cents(
                candidate, allocated, scope_used,
                spend_limit_cents=candidate.spend_cap_cents,
            ):
                continue
            reserve_once(candidate)
            allocated[candidate.key] = allocated.get(candidate.key, 0) + amount
            scope_used[candidate.scope_id] = scope_used.get(candidate.scope_id, 0) + amount
            remaining -= amount

        allocations = tuple(
            Allocation(candidate, allocated[candidate.key])
            for candidate in ranked
            if allocated.get(candidate.key, 0) > 0
        )
        allocated_cents = sum(item.allocation_cents for item in allocations)
        unallocated_cents = budget_cents - allocated_cents
        if unallocated_cents < 0:
            raise AssertionError("Optimizer produced allocations above the request budget")
        self._validate_scenario_allocations(
            allocations, budget_cents, as_of=as_of,
            max_allocations=max_allocations,
            full_block_required=full_block_required,
            enforce_evidence_spend_cap=evidence_bounded,
        )
        policy_reason = (
            "Objective-ranked allocation limited to cutoff-visible settled historical spend and verified hard caps."
            if evidence_bounded else
            "Hard-valid capacity ceiling only; this is not a recommended spend target or performance forecast."
        )
        return ScenarioResult(
            profile=profile,
            allocations=allocations,
            budget_usd=_usd(budget_cents),
            allocated_budget_usd=_usd(allocated_cents),
            unallocated_budget_usd=_usd(unallocated_cents),
            policy_reason=policy_reason,
        )

    @staticmethod
    def _available_cents(
        candidate: Candidate,
        allocated: Mapping[CAPACITY_KEY, int],
        scope_used: Mapping[str, int],
        *,
        spend_limit_cents: int | None = None,
    ) -> int:
        spend_limit = candidate.spend_cap_cents if spend_limit_cents is None else min(
            candidate.spend_cap_cents, spend_limit_cents,
        )
        candidate_remaining = spend_limit - allocated.get(candidate.key, 0)
        scope_remaining = candidate.scope_cap_cents - scope_used.get(candidate.scope_id, 0)
        return max(0, min(candidate_remaining, scope_remaining))

    @staticmethod
    def _reserve_capacity(candidate: Candidate, ledger: CapacityLedger) -> None:
        if candidate.capacity_remaining is not None:
            units = candidate.capacity_units_reserved
            if units is None:
                raise EligibilityError("Cannot fund a candidate without an explicit capacity reservation")
            ledger.reserve(candidate.key, units)

    @staticmethod
    def _validate_scenario_allocations(
        allocations: Sequence[Allocation],
        budget_cents: int,
        *,
        as_of: Any,
        max_allocations: int | None = None,
        full_block_required: bool = False,
        enforce_evidence_spend_cap: bool = False,
    ) -> None:
        if max_allocations is not None and len(allocations) > max_allocations:
            raise EligibilityError("Allocation count exceeds the request's explicit maximum")
        if full_block_required and any(
            row.candidate.required_block_cents is None
            or row.allocation_cents != row.candidate.required_block_cents
            for row in allocations
        ):
            raise EligibilityError("An allocation does not match its signed full block amount")
        total_before = 0.0
        scope_before: dict[str, float] = {}
        ad_before: dict[CAPACITY_KEY, float] = {}
        units_before: dict[CAPACITY_KEY, int] = {}
        for row in allocations:
            candidate = row.candidate
            if enforce_evidence_spend_cap and not full_block_required and (
                row.allocation_cents > candidate.evidence_spend_cap_cents
            ):
                raise EligibilityError("Allocation exceeds cutoff-visible settled historical spend envelope")
            validate_allocation(
                scope=candidate.scope_record.data,
                case_id=str(candidate.scope_record.data["case_id"]),
                ad_id=candidate.ad_variant_id,
                amount_usd=row.allocation_usd,
                request_budget_usd=_usd(budget_cents),
                total_allocated_before_usd=total_before,
                scope_allocated_before_usd=scope_before.get(candidate.scope_id, 0.0),
                ad_limit=candidate.ad_limit,
                ad_allocated_before_usd=ad_before.get(candidate.key, 0.0),
                expected_units=candidate.capacity_units_reserved,
                units_allocated_before=units_before.get(candidate.key, 0),
                as_of=as_of,
            )
            total_before += row.allocation_usd
            scope_before[candidate.scope_id] = scope_before.get(candidate.scope_id, 0.0) + row.allocation_usd
            ad_before[candidate.key] = ad_before.get(candidate.key, 0.0) + row.allocation_usd
            if candidate.capacity_units_reserved is not None:
                units_before[candidate.key] = units_before.get(candidate.key, 0) + candidate.capacity_units_reserved

    @staticmethod
    def _unallocated_reasons(
        candidates: Sequence[Candidate],
        recommendation: ScenarioResult,
        hard_valid_capacity_cents: int,
        *,
        objective: str,
    ) -> tuple[str, ...]:
        if recommendation.unallocated_budget_usd <= 0:
            return ()
        reasons: list[str] = []
        if not candidates:
            return ("No case-specific eligible ad-and-scope candidate was available.",)
        if not any(candidate.allocatable for candidate in candidates):
            if any(any(reason.startswith("request_constraint_unverified_or_violated:") for reason in c.reasons) for c in candidates):
                reasons.append("Verified client geography, audience, platform, placement, or creative requirements were unmet or could not be verified from source records.")
            if any(c.primary.status in {"pending", "partial_window"} for c in candidates):
                reasons.append("Primary outcome evidence is pending or covers only a partial measurement window.")
            elif any(c.primary.status != "confirmed" for c in candidates):
                reasons.append("Confirmed primary outcome evidence or positive historical spend is insufficient.")
            if any(c.secondary.metric.status in {"pending", "partial_window"} for c in candidates):
                reasons.append("Secondary metric evidence is pending or partial by the cutoff.")
            elif any(c.secondary.metric.status != "confirmed" for c in candidates):
                reasons.append("A confirmed secondary metric result is unavailable.")
            if any("secondary_limit_failed" in c.reasons for c in candidates):
                reasons.append("Available confirmed secondary evidence fails the client's stated limit.")
            if objective == "net_value" and any(
                c.objective.metric.value is None or c.objective.metric.value <= 0
                for c in candidates
            ):
                reasons.append("Net-value economics are missing, ambiguous, or nonpositive after known incentives and spend.")
            if any("minimum_confirmed_outcomes_not_met" in c.reasons for c in candidates):
                reasons.append("The explicit minimum confirmed-outcome requirement was not met.")
            if any(any("spend_cap" in r or "spend_limit" in r for r in c.reasons) for c in candidates):
                reasons.append("A required scope or ad spending cap is missing, zero, or otherwise insufficient.")
            if any(any("capacity" in r for r in c.reasons) for c in candidates):
                reasons.append("Remaining capacity is exhausted or cannot be verified with an explicit reservation.")
            if any("full_block_amount_unavailable" in c.reasons for c in candidates):
                reasons.append("The requested complete booking lacks a signed source-backed price.")
            if not reasons:
                reasons.append("No candidate passed all evidence, objective, and hard-constraint checks.")
            return tuple(dict.fromkeys(reasons))

        if hard_valid_capacity_cents > recommendation.allocated_budget_usd * 100 + 0.5:
            reasons.append("Additional hard-valid capacity exists, but spend beyond the cutoff-visible settled historical spend envelope is not justified by the available evidence.")
        else:
            reasons.append("Verified request, scope, ad, or remaining-capacity limits leave the balance unavailable for allocation.")
        return tuple(reasons)

    def optimize(
        self,
        request: Mapping[str, Any],
        **candidate_inputs: Any,
    ) -> OptimizationResult:
        context = candidate_inputs.get("context")
        candidates = self.generate_candidates(request, **candidate_inputs)
        budget_cents = _cents(request["budget_usd"])
        max_allocations = context.max_allocations if context is not None else None
        full_block_required = bool(context is not None and context.requires_full_block)
        objective = str(request["objective"])
        reason_by_objective = {
            "cost_per_outcome": "ranked by confirmed historical cost per qualifying outcome, then confirmed outcome volume, within each pair's settled spend envelope",
            "max_confirmed_outcomes": "ranked by confirmed qualifying outcome volume, then historical outcomes per spend and supported capacity",
            "net_value": "ranked by positive confirmed net value per historical spend using valid contribution and incentive terms",
        }
        if objective not in reason_by_objective:
            raise ValueError(f"Unsupported objective: {objective}")
        recommendation = self._run_profile(
            "objective_ranked_evidence_bounded", candidates, budget_cents,
            objective=objective, as_of=request["as_of"],
            max_allocations=max_allocations,
            full_block_required=full_block_required,
            evidence_bounded=True,
        )
        hard_capacity = self._run_profile(
            "hard_valid_capacity_ceiling", candidates, budget_cents,
            objective=objective, as_of=request["as_of"],
            max_allocations=max_allocations,
            full_block_required=full_block_required,
            evidence_bounded=False,
        )
        scenarios = {
            recommendation.profile: recommendation,
            hard_capacity.profile: hard_capacity,
        }
        unallocated_reasons = self._unallocated_reasons(
            candidates, recommendation, int(round(hard_capacity.allocated_budget_usd * 100)),
            objective=objective,
        )
        return OptimizationResult(
            case_id=str(request["case_id"]),
            objective=objective,
            selected_profile=recommendation.profile,
            selection_reason=reason_by_objective[objective],
            candidates=tuple(candidates),
            scenarios=scenarios,
            recommendation=recommendation,
            budget_usd=_usd(budget_cents),
            as_of=str(request["as_of"]),
            unallocated_reasons=unallocated_reasons,
            hard_valid_capacity_usd=hard_capacity.allocated_budget_usd,
        )
