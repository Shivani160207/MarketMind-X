"""Evidence-backed marketing metrics, objective analysis and comparisons.

The engine consumes records from :mod:`data_foundation`. It does not choose
budgets, generate an output CSV, call an LLM, or make causal claims from A/B data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
from typing import Any, Iterable, Mapping, Sequence

from data_foundation import (
    EvidenceRecord,
    is_delivery_historical,
    is_report_published,
    record_status,
)


Record = EvidenceRecord
DateLike = str | date | datetime


def _unique_records(records: Iterable[Record]) -> tuple[Record, ...]:
    found: dict[tuple[str, str], Record] = {}
    for record in records:
        found[(record.source_table, record.source_id)] = record
    return tuple(found.values())


@dataclass(frozen=True)
class MetricResult:
    """A calculated value with its inputs and source evidence attached."""

    name: str
    value: float | int | None
    unit: str
    status: str
    inputs: Mapping[str, Any]
    source_records: tuple[Record, ...]

    @property
    def source_refs(self) -> list[dict[str, str]]:
        return [
            {"source_table": row.source_table, "source_id": row.source_id}
            for row in self.source_records
        ]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
            "inputs": dict(self.inputs),
            "sources": self.source_refs,
        }


@dataclass(frozen=True)
class OutcomeAnalysis:
    qualifying_outcomes: MetricResult
    funnel_events: Mapping[str, MetricResult]
    selected_reports: tuple[Record, ...]


@dataclass(frozen=True)
class PerformanceAnalysis:
    metrics: Mapping[str, MetricResult]
    outcomes: OutcomeAnalysis
    delivery_records: tuple[Record, ...]

    def __getitem__(self, metric_name: str) -> MetricResult:
        return self.metrics[metric_name]


@dataclass(frozen=True)
class SecondaryAnalysis:
    metric: MetricResult
    operator: str
    limit: float
    meets_limit: bool | None

    def as_dict(self) -> dict[str, Any]:
        result = self.metric.as_dict()
        result.update(
            operator=self.operator,
            limit=self.limit,
            meets_limit=self.meets_limit,
        )
        return result


@dataclass(frozen=True)
class ObjectiveAnalysis:
    objective: str
    metric: MetricResult


@dataclass(frozen=True)
class ABArmAnalysis:
    arm_id: str
    delivery_ids: tuple[str, ...]
    changed_elements: tuple[str, ...]
    held_fixed: tuple[str, ...]
    assignment_methods: tuple[str, ...]
    performance: PerformanceAnalysis
    objective: ObjectiveAnalysis
    secondary: SecondaryAnalysis | None
    test_records: tuple[Record, ...]


@dataclass(frozen=True)
class ABComparisonAnalysis:
    comparison_id: str
    arms: Mapping[str, ABArmAnalysis]
    test_records: tuple[Record, ...]
    interpretation: str = "descriptive; no causal effect inferred by this engine"


@dataclass(frozen=True)
class SensitivityAnalysis:
    baseline_rate: MetricResult
    scenario_rate: MetricResult
    baseline_threshold: float
    scenario_threshold: float
    operator: str
    baseline_meets_limit: bool | None
    scenario_meets_limit: bool | None
    source_records: tuple[Record, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "baseline_rate": self.baseline_rate.as_dict(),
            "scenario_rate": self.scenario_rate.as_dict(),
            "operator": self.operator,
            "baseline_threshold": self.baseline_threshold,
            "scenario_threshold": self.scenario_threshold,
            "baseline_meets_limit": self.baseline_meets_limit,
            "scenario_meets_limit": self.scenario_meets_limit,
            "sources": [
                {"source_table": row.source_table, "source_id": row.source_id}
                for row in self.source_records
            ],
        }


def _make_metric(
    name: str,
    value: float | int | None,
    unit: str,
    status: str,
    inputs: Mapping[str, Any],
    sources: Iterable[Record],
) -> MetricResult:
    return MetricResult(name, value, unit, status, dict(inputs), _unique_records(sources))


def _latest_snapshots(
    records: Iterable[Record],
    *,
    as_of: DateLike,
    key_columns: Sequence[str],
) -> dict[tuple[Any, ...], Record]:
    """Select the latest visible snapshot for each natural key."""
    latest: dict[tuple[Any, ...], Record] = {}
    for record in records:
        if not is_report_published(record.data, as_of):
            continue
        key = tuple(record.data[column] for column in key_columns)
        prior = latest.get(key)
        order = (str(record.data["reported_on"]), record.source_id)
        if prior is None or order > (
            str(prior.data["reported_on"]), prior.source_id
        ):
            latest[key] = record
    return latest


def _combine_evidence_status(
    statuses: Sequence[str],
    *,
    missing_count: int = 0,
    partial_window: bool = False,
) -> str:
    confirmed = sum(status == "confirmed" for status in statuses)
    pending = sum(status == "pending" for status in statuses)
    unavailable = sum(status == "unavailable" for status in statuses) + missing_count
    if partial_window or (confirmed and (pending or unavailable)):
        return "partial_window"
    if confirmed and not pending and not unavailable:
        return "confirmed"
    if pending and not confirmed and not unavailable:
        return "pending"
    if pending and not confirmed:
        return "partial_window" if unavailable else "pending"
    if confirmed:
        return "partial_window"
    return "unavailable"


def analyze_outcomes(
    delivery_records: Iterable[Record],
    outcome_reports: Iterable[Record],
    *,
    success_event: str,
    as_of: DateLike,
) -> OutcomeAnalysis:
    """Separate funnel events from the requested qualifying outcome.

    Outcome report snapshots are deduplicated by delivery, event and stage. The
    latest report visible at ``as_of`` replaces earlier snapshots; snapshots are
    not added together.
    """
    deliveries = {
        row.source_id: row
        for row in delivery_records
        if is_delivery_historical(row.data, as_of)
    }
    delivery_ids = set(deliveries)
    reports = [
        row
        for row in outcome_reports
        if row.data.get("delivery_id") in delivery_ids
        and is_report_published(row.data, as_of)
    ]
    latest = _latest_snapshots(
        reports, as_of=as_of, key_columns=("delivery_id", "event", "stage")
    )
    selected = tuple(latest.values())

    def count_for(event: str, stage: str, name: str, *, check_all_deliveries: bool) -> MetricResult:
        rows = [
            row for row in selected
            if row.data.get("event") == event and row.data.get("stage") == stage
        ]
        rows_by_delivery = {str(row.data["delivery_id"]): row for row in rows}
        statuses = [record_status(row.data, as_of) for row in rows]
        missing_count = max(0, len(delivery_ids) - len(rows_by_delivery)) if check_all_deliveries else 0
        status = _combine_evidence_status(statuses, missing_count=missing_count)
        confirmed = [row for row in rows if record_status(row.data, as_of) == "confirmed"]
        count = sum(int(row.data["count"]) for row in confirmed) if confirmed else None
        if count is None and status == "confirmed":
            count = 0
        return _make_metric(
            name,
            count,
            "count",
            status,
            {
                "event": event,
                "stage": stage,
                "deduplication_key": ["delivery_id", "event", "stage"],
                "confirmed_report_count": len(confirmed),
                "expected_delivery_count": len(delivery_ids),
                "missing_delivery_count": missing_count,
            },
            [*rows, *deliveries.values()],
        )

    qualifying = count_for(success_event, "outcome", "qualifying_outcomes", check_all_deliveries=True)
    funnel_event_names = sorted(
        {
            str(row.data["event"])
            for row in selected
            if row.data.get("stage") == "funnel"
        }
    )
    funnel = {
        event: count_for(event, "funnel", f"funnel:{event}", check_all_deliveries=False)
        for event in funnel_event_names
    }
    return OutcomeAnalysis(qualifying, funnel, selected)


def _delivery_metric(
    name: str,
    value: float | int | None,
    unit: str,
    *,
    inputs: Mapping[str, Any],
    deliveries: Sequence[Record],
    status: str = "confirmed",
) -> MetricResult:
    return _make_metric(name, value, unit, status, inputs, deliveries)


def analyze_performance(
    delivery_records: Iterable[Record],
    outcome_reports: Iterable[Record],
    *,
    success_event: str,
    as_of: DateLike,
) -> PerformanceAnalysis:
    """Compute standard delivery and qualifying-outcome performance metrics.

    Conversion rate is qualifying outcomes divided by clicks. Cost per outcome
    and all delivery costs use observed delivery spend. Click/impression metrics
    use sums across unique historical delivery IDs.
    """
    deliveries_by_id: dict[str, Record] = {}
    for row in delivery_records:
        if is_delivery_historical(row.data, as_of):
            deliveries_by_id.setdefault(row.source_id, row)
    deliveries = tuple(deliveries_by_id.values())
    outcomes = analyze_outcomes(
        deliveries, outcome_reports, success_event=success_event, as_of=as_of
    )
    impressions = sum(int(row.data["impressions"]) for row in deliveries)
    clicks = sum(int(row.data["clicks"]) for row in deliveries)
    spend = sum(float(row.data["spend_usd"]) for row in deliveries)
    ids = [row.source_id for row in deliveries]
    outcome = outcomes.qualifying_outcomes
    delivery_status = "confirmed" if deliveries else "unavailable"

    metrics: dict[str, MetricResult] = {
        "impressions": _delivery_metric(
            "impressions", impressions if deliveries else None, "count",
            inputs={"delivery_ids": ids, "sum_column": "impressions"}, deliveries=deliveries,
            status=delivery_status,
        ),
        "clicks": _delivery_metric(
            "clicks", clicks if deliveries else None, "count",
            inputs={"delivery_ids": ids, "sum_column": "clicks"}, deliveries=deliveries,
            status=delivery_status,
        ),
        "spend": _delivery_metric(
            "spend", spend if deliveries else None, "USD",
            inputs={"delivery_ids": ids, "sum_column": "spend_usd"}, deliveries=deliveries,
            status=delivery_status,
        ),
    }
    ctr = clicks / impressions * 100 if impressions > 0 and deliveries else None
    cpc = spend / clicks if clicks > 0 and deliveries else None
    cpm = spend / impressions * 1000 if impressions > 0 and deliveries else None
    metrics["click_through_rate"] = _delivery_metric(
        "click_through_rate", ctr, "percent",
        inputs={"numerator": clicks, "denominator": impressions, "formula": "clicks / impressions * 100"},
        deliveries=deliveries, status=delivery_status if impressions > 0 else "unavailable",
    )
    metrics["cost_per_click"] = _delivery_metric(
        "cost_per_click", cpc, "USD/click",
        inputs={"numerator": spend, "denominator": clicks, "formula": "spend_usd / clicks"},
        deliveries=deliveries, status=delivery_status if clicks > 0 else "unavailable",
    )
    metrics["cost_per_thousand_impressions"] = _delivery_metric(
        "cost_per_thousand_impressions", cpm, "USD/1000 impressions",
        inputs={"numerator": spend, "denominator": impressions, "formula": "spend_usd / impressions * 1000"},
        deliveries=deliveries, status=delivery_status if impressions > 0 else "unavailable",
    )

    conversion = (
        float(outcome.value) / clicks * 100
        if outcome.value is not None and clicks > 0
        else None
    )
    metrics["conversion_rate"] = _make_metric(
        "conversion_rate", conversion, "percent",
        outcome.status if clicks > 0 else "unavailable",
        {
            "numerator": outcome.value,
            "denominator": clicks,
            "denominator_name": "clicks",
            "formula": "qualifying_outcomes / clicks * 100",
            "event": success_event,
        },
        [*deliveries, *outcome.source_records],
    )
    cost_per_outcome = (
        spend / float(outcome.value)
        if outcome.value is not None and float(outcome.value) > 0 and deliveries
        else None
    )
    if cost_per_outcome is not None:
        cost_status = outcome.status
    elif outcome.value is None and outcome.status in {"pending", "partial_window"}:
        cost_status = outcome.status
    else:
        cost_status = "unavailable"
    metrics["cost_per_qualifying_outcome"] = _make_metric(
        "cost_per_qualifying_outcome", cost_per_outcome, "USD/outcome", cost_status,
        {
            "numerator": spend,
            "denominator": outcome.value,
            "formula": "delivery_spend_usd / confirmed_qualifying_outcomes",
            "event": success_event,
            "spend_delivery_ids": ids,
        },
        [*deliveries, *outcome.source_records],
    )
    return PerformanceAnalysis(metrics, outcomes, deliveries)


def _optional_number(value: Any) -> float | None:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def analyze_objective(
    performance: PerformanceAnalysis,
    *,
    objective: str,
    outcome_value_usd: Any = None,
    incentive_cost_usd: Any = None,
    semantic_type: str | None = None,
    incentive_known: bool | None = None,
    incentive_included_in_value: bool = False,
    economic_source_records: Iterable[Record] = (),
) -> ObjectiveAnalysis:
    """Calculate the request's supported objective without filling missing value."""
    outcomes = performance.outcomes.qualifying_outcomes
    spend = performance.metrics["spend"]
    if objective == "cost_per_outcome":
        base = performance.metrics["cost_per_qualifying_outcome"]
        metric = _make_metric(
            "cost_per_outcome", base.value, base.unit, base.status, base.inputs,
            base.source_records,
        )
    elif objective == "max_confirmed_outcomes":
        metric = _make_metric(
            "max_confirmed_outcomes", outcomes.value, "count", outcomes.status,
            outcomes.inputs, outcomes.source_records,
        )
    elif objective == "net_value":
        unit_value = _optional_number(outcome_value_usd)
        incentive = _optional_number(incentive_cost_usd)
        economic_sources = list(economic_source_records)
        supplied_incentive = incentive is not None if incentive_known is None else incentive_known
        semantics_valid = semantic_type in (None, "contribution_margin")
        if unit_value is None or not semantics_valid:
            metric = _make_metric(
                "net_value", None, "USD", "unavailable",
                {
                    "reason": "contribution value is missing, ambiguous, or is revenue/gross value",
                    "outcome_value_usd": unit_value,
                    "semantic_type": semantic_type,
                },
                [*outcomes.source_records, *spend.source_records, *economic_sources],
            )
        elif not supplied_incentive and not incentive_included_in_value:
            metric = _make_metric(
                "net_value", None, "USD", "unavailable",
                {
                    "reason": "incentive cost is missing and is not explicitly included in the contribution value",
                    "outcome_value_usd_per_outcome": unit_value,
                    "incentive_cost_usd_per_outcome": None,
                },
                [*outcomes.source_records, *spend.source_records, *economic_sources],
            )
        elif outcomes.status != "confirmed" or outcomes.value is None or spend.value is None:
            metric = _make_metric(
                "net_value", None, "USD", outcomes.status,
                {
                    "outcome_value_usd": unit_value,
                    "incentive_cost_usd_per_outcome": incentive if supplied_incentive else None,
                    "reason": "net value requires settled qualifying outcomes and known spend",
                },
                [*outcomes.source_records, *spend.source_records, *economic_sources],
            )
        else:
            count = int(outcomes.value)
            incentive_total = count * incentive if supplied_incentive and incentive is not None and not incentive_included_in_value else 0.0
            net = count * unit_value - float(spend.value) - incentive_total
            metric = _make_metric(
                "net_value", net, "USD", "confirmed",
                {
                    "qualifying_outcomes": count,
                    "outcome_value_usd_per_outcome": unit_value,
                    "incentive_cost_usd_per_outcome": incentive if supplied_incentive and not incentive_included_in_value else None,
                    "incentive_cost_usd_total": incentive_total if supplied_incentive and not incentive_included_in_value else None,
                    "incentive_included_in_value": incentive_included_in_value,
                    "delivery_spend_usd": spend.value,
                    "semantic_type": semantic_type or "contribution_margin",
                    "formula": "outcomes * contribution_margin - delivery_spend - outcomes * incentive_cost (when known and not already included)",
                },
                [*outcomes.source_records, *spend.source_records, *economic_sources],
            )
    else:
        raise ValueError(f"Unsupported objective: {objective}")
    return ObjectiveAnalysis(objective, metric)


def evaluate_limit(value: float | int | None, operator: str, limit: float) -> bool | None:
    """Apply the request's inclusive secondary operator without rounding first."""
    if operator not in ("<=", ">="):
        raise ValueError(f"Unsupported limit operator: {operator}")
    if not math.isfinite(float(limit)):
        raise ValueError("limit must be a finite number")
    if value is None or not math.isfinite(float(value)):
        return None
    if operator == "<=":
        return bool(value <= float(limit))
    if operator == ">=":
        return bool(value >= float(limit))
    raise ValueError(f"Unsupported limit operator: {operator}")


def analyze_secondary_metric(
    reports: Iterable[Record],
    *,
    delivery_ids: Iterable[str],
    metric_name: str,
    as_of: DateLike,
    operator: str,
    limit: float,
    expected_window_days: int | None = None,
) -> SecondaryAnalysis:
    """Pool latest per-delivery counts, preserving pending and partial windows."""
    if operator not in ("<=", ">="):
        raise ValueError(f"Unsupported limit operator: {operator}")
    if not math.isfinite(float(limit)):
        raise ValueError("limit must be a finite number")
    expected_ids = set(str(item) for item in delivery_ids)
    matching = [
        row for row in reports
        if row.data.get("metric") == metric_name
        and str(row.data.get("delivery_id")) in expected_ids
        and is_report_published(row.data, as_of)
    ]
    latest = _latest_snapshots(
        matching, as_of=as_of, key_columns=("delivery_id", "metric")
    )
    rows = list(latest.values())
    by_delivery = {str(row.data["delivery_id"]): row for row in rows}
    missing_count = max(0, len(expected_ids - set(by_delivery)))
    statuses = [record_status(row.data, as_of) for row in rows]
    settled = [
        row for row in rows
        if record_status(row.data, as_of) == "confirmed"
        and row.data.get("denominator") is not None
        and int(row.data["denominator"]) > 0
    ]
    observed_windows = {int(row.data["window_days"]) for row in settled}
    partial_window = len(observed_windows) > 1 or bool(
        expected_window_days is not None
        and any(window_days < expected_window_days for window_days in observed_windows)
    )
    status = _combine_evidence_status(
        statuses,
        missing_count=missing_count,
        partial_window=partial_window,
    )
    numerator = sum(int(row.data["numerator"]) for row in settled) if settled else None
    denominator = sum(int(row.data["denominator"]) for row in settled) if settled else None
    value = (numerator / denominator * 100) if denominator else None
    if not expected_ids or not rows:
        status = "unavailable"
    sources = list(rows)
    metric = _make_metric(
        metric_name,
        value,
        "percent",
        status,
        {
            "numerator": numerator,
            "denominator": denominator,
            "delivery_ids": sorted(expected_ids),
            "expected_delivery_count": len(expected_ids),
            "reported_delivery_count": len(rows),
            "missing_delivery_count": missing_count,
            "window_days": sorted({int(row.data["window_days"]) for row in rows}),
            "expected_window_days": expected_window_days,
            "formula": "sum(numerator) / sum(denominator) * 100 over latest visible reports",
        },
        [*sources, *(row for row in rows if row.data.get("delivery_id") in expected_ids)],
    )
    meets = evaluate_limit(value, operator, limit) if status == "confirmed" else None
    return SecondaryAnalysis(metric, operator, float(limit), meets)


def compare_ab_tests(
    test_records: Iterable[Record],
    delivery_records: Iterable[Record],
    outcome_reports: Iterable[Record],
    secondary_reports: Iterable[Record],
    *,
    success_event: str,
    objective: str,
    as_of: DateLike,
    secondary_metric: str | None = None,
    secondary_operator: str | None = None,
    secondary_limit: float | None = None,
    expected_window_days: int | None = None,
    outcome_value_usd: Any = None,
    incentive_cost_usd: Any = None,
    request_context: Any = None,
) -> list[ABComparisonAnalysis]:
    """Analyze A/B arms descriptively, preserving design metadata and sources."""
    delivery_by_id = {
        row.source_id: row
        for row in delivery_records
        if is_delivery_historical(row.data, as_of)
    }
    visible_tests = [
        row for row in test_records
        if is_report_published(row.data, as_of)
    ]
    by_comparison: dict[str, list[Record]] = {}
    for row in visible_tests:
        by_comparison.setdefault(str(row.data["comparison_id"]), []).append(row)

    comparisons: list[ABComparisonAnalysis] = []
    for comparison_id, rows in sorted(by_comparison.items()):
        grouped: dict[str, list[Record]] = {}
        for row in rows:
            grouped.setdefault(str(row.data["arm_id"]), []).append(row)
        arm_analyses: dict[str, ABArmAnalysis] = {}
        for arm_id, arm_rows in sorted(grouped.items()):
            delivery_ids = tuple(sorted({str(row.data["delivery_id"]) for row in arm_rows if str(row.data["delivery_id"]) in delivery_by_id}))
            arm_deliveries = [delivery_by_id[key] for key in delivery_ids]
            performance = analyze_performance(
                arm_deliveries,
                outcome_reports,
                success_event=success_event,
                as_of=as_of,
            )
            if request_context is None:
                objective_result = analyze_objective(
                    performance,
                    objective=objective,
                    outcome_value_usd=outcome_value_usd,
                    incentive_cost_usd=incentive_cost_usd,
                )
            else:
                arm_pairs = sorted({(str(row.data.get("ad_id")), str(row.data.get("scope_id"))) for row in arm_deliveries})
                arm_terms = [request_context.economic_terms(ad_id, scope_id) for ad_id, scope_id in arm_pairs]
                same_terms = bool(arm_terms) and all(
                    (item.outcome_value_usd, item.semantic_type, item.incentive_cost_usd,
                     item.incentive_known, item.incentive_included_in_value, item.status)
                    == (arm_terms[0].outcome_value_usd, arm_terms[0].semantic_type,
                        arm_terms[0].incentive_cost_usd, arm_terms[0].incentive_known,
                        arm_terms[0].incentive_included_in_value, arm_terms[0].status)
                    for item in arm_terms
                )
                terms = arm_terms[0] if same_terms else None
                objective_result = analyze_objective(
                    performance,
                    objective=objective,
                    outcome_value_usd=terms.outcome_value_usd if terms else None,
                    incentive_cost_usd=terms.incentive_cost_usd if terms else None,
                    semantic_type=terms.semantic_type if terms else None,
                    incentive_known=terms.incentive_known if terms else False,
                    incentive_included_in_value=terms.incentive_included_in_value if terms else False,
                    economic_source_records=request_context.evidence_records() if request_context else (),
                )
            secondary = None
            if secondary_metric is not None:
                if secondary_operator not in ("<=", ">=") or secondary_limit is None:
                    raise ValueError("secondary_operator and secondary_limit are required with secondary_metric")
                secondary = analyze_secondary_metric(
                    secondary_reports,
                    delivery_ids=delivery_ids,
                    metric_name=secondary_metric,
                    as_of=as_of,
                    operator=secondary_operator,
                    limit=secondary_limit,
                    expected_window_days=expected_window_days,
                )
            arm_analyses[arm_id] = ABArmAnalysis(
                arm_id=arm_id,
                delivery_ids=delivery_ids,
                changed_elements=tuple(sorted({str(row.data["changed_element"]) for row in arm_rows})),
                held_fixed=tuple(sorted({str(row.data["held_fixed"]) for row in arm_rows})),
                assignment_methods=tuple(sorted({str(row.data["assignment_method"]) for row in arm_rows})),
                performance=performance,
                objective=objective_result,
                secondary=secondary,
                test_records=tuple(arm_rows),
            )
        comparisons.append(
            ABComparisonAnalysis(comparison_id, arm_analyses, tuple(rows))
        )
    return comparisons


def sensitivity_analysis(
    *,
    numerator: int,
    denominator: int,
    operator: str,
    threshold: float,
    successes_reclassified: int = 0,
    revised_threshold: float | None = None,
    source_records: Iterable[Record] = (),
) -> SensitivityAnalysis:
    """Recalculate an observed rate with successes removed and/or a new limit."""
    if operator not in ("<=", ">="):
        raise ValueError(f"Unsupported limit operator: {operator}")
    if denominator < 0 or numerator < 0 or numerator > denominator:
        raise ValueError("Require 0 <= numerator <= denominator")
    if successes_reclassified < 0 or successes_reclassified > numerator:
        raise ValueError("successes_reclassified must be between zero and numerator")
    sources = _unique_records(source_records)
    revised_limit = float(threshold if revised_threshold is None else revised_threshold)
    if denominator == 0:
        baseline_value = scenario_value = None
        status = "unavailable"
    else:
        baseline_value = numerator / denominator * 100
        scenario_value = (numerator - successes_reclassified) / denominator * 100
        status = "confirmed"
    baseline = _make_metric(
        "baseline_rate", baseline_value, "percent", status,
        {"numerator": numerator, "denominator": denominator, "formula": "numerator / denominator * 100"},
        sources,
    )
    scenario = _make_metric(
        "scenario_rate", scenario_value, "percent", status,
        {
            "numerator": numerator - successes_reclassified,
            "denominator": denominator,
            "successes_reclassified": successes_reclassified,
            "formula": "(numerator - successes_reclassified) / fixed denominator * 100",
        },
        sources,
    )
    return SensitivityAnalysis(
        baseline,
        scenario,
        float(threshold),
        revised_limit,
        operator,
        evaluate_limit(baseline_value, operator, float(threshold)),
        evaluate_limit(scenario_value, operator, revised_limit),
        sources,
    )
