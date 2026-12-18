"""Cutoff-aware descriptive comparisons of campaign and advertisement data."""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from analytics import MetricResult, analyze_objective, analyze_performance
from data_foundation import (
    CampaignBriefLoader,
    DatabaseManager,
    EvidenceRecord,
    EvidenceRepository,
    is_delivery_historical,
    is_report_published,
    load_requests,
)
from request_understanding import RequestContext, understand_request


SUPPORTED_OBJECTIVES = {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
PERFORMANCE_METRICS = (
    "impressions", "click_through_rate", "cost_per_click", "conversion_rate",
    "cost_per_qualifying_outcome", "cost_per_thousand_impressions",
)


class ComparisonServiceError(ValueError):
    """Invalid comparison arguments or inaccessible comparison evidence."""


def _cutoff(value: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError) as exc:
        raise ComparisonServiceError("as_of must be a valid YYYY-MM-DD date") from exc


def _unique_sources(records: Iterable[EvidenceRecord]) -> list[EvidenceRecord]:
    result: dict[tuple[str, str], EvidenceRecord] = {}
    for row in records:
        result[(row.source_table, row.source_id)] = row
    return list(result.values())


class CampaignComparisonService:
    """Compare observed performance at one reporting cutoff; never imply causality."""

    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.requests = load_requests(self.dataset_dir / "marketing_requests.csv")
        self.repository = EvidenceRepository(DatabaseManager(self.dataset_dir))
        self.briefs = CampaignBriefLoader(self.dataset_dir / "campaign_briefs")
        self.campaign_ids = frozenset(self.requests["campaign_id"].dropna().astype(str))

    def close(self) -> None:
        self.repository.databases.close()

    def __enter__(self) -> "CampaignComparisonService":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _request_metadata(self, campaign_id: str, as_of: str) -> tuple[dict[str, Any], set[str], set[str]]:
        matches = self.requests.loc[
            (self.requests["campaign_id"].astype(str) == campaign_id)
            & (self.requests["as_of"] <= as_of)
        ]
        if matches.empty:
            raise ComparisonServiceError(f"No request for {campaign_id} is available by {as_of}")
        rows = matches.to_dict(orient="records")
        latest_as_of = max(str(row["as_of"]) for row in rows)
        latest = sorted((row for row in rows if str(row["as_of"]) == latest_as_of), key=lambda row: str(row["case_id"]))[-1]
        return latest, {str(row["objective"]) for row in rows}, {str(row["success_event"]) for row in rows}

    @staticmethod
    def _metric_bundle(performance: Any, objective_result: Any) -> dict[str, Any]:
        metrics = {name: performance[name].as_dict() for name in PERFORMANCE_METRICS}
        metrics["qualifying_outcomes"] = performance.outcomes.qualifying_outcomes.as_dict()
        metrics["objective"] = objective_result.metric.as_dict()
        return metrics

    @staticmethod
    def _measurement_window(performance: Any) -> dict[str, Any]:
        deliveries = list(performance.delivery_records)
        reports = list(performance.outcomes.selected_reports)
        dates = [str(row.data["delivery_date"]) for row in deliveries if row.data.get("delivery_date")]
        published = [str(row.data["reported_on"]) for row in reports if row.data.get("reported_on")]
        settlements = [str(row.data["settles_on"]) for row in reports if row.data.get("settles_on")]
        definitions = sorted({str(row.data["measurement_definition"]) for row in reports if row.data.get("measurement_definition")})
        return {
            "delivery_start": min(dates) if dates else None,
            "delivery_end": max(dates) if dates else None,
            "outcome_report_start": min(published) if published else None,
            "outcome_report_end": max(published) if published else None,
            "settlement_end": max(settlements) if settlements else None,
            "measurement_definitions": definitions,
            "delivery_count": len(deliveries),
        }

    @staticmethod
    def _references(metrics: Mapping[str, Any]) -> list[dict[str, str]]:
        refs: dict[tuple[str, str], dict[str, str]] = {}
        for metric in metrics.values():
            for ref in metric.get("sources", []):
                key = (str(ref["source_table"]), str(ref["source_id"]))
                refs[key] = {"source_table": key[0], "source_id": key[1]}
        return [refs[key] for key in sorted(refs)]

    def _entity_data(
        self,
        *,
        entity_type: str,
        entity_id: str,
        campaign_id: str,
        request: Mapping[str, Any],
        as_of: str,
        ad_rows: Sequence[EvidenceRecord],
        deliveries: Sequence[EvidenceRecord],
        context: RequestContext | None,
        objective: str,
    ) -> dict[str, Any]:
        entity_ads = [row for row in ad_rows if row.data.get("ad_id") == entity_id] if entity_type == "ad" else list(ad_rows)
        ad_ids = {row.source_id for row in entity_ads}
        entity_deliveries = [row for row in deliveries if row.data.get("ad_id") in ad_ids and is_delivery_historical(row.data, as_of)]
        delivery_ids = {row.source_id for row in entity_deliveries}
        reports = self.repository.get_outcome_reports(
            delivery_ids, as_of=as_of, event=str(request["success_event"]),
        ) if delivery_ids else []
        reports = [row for row in reports if is_report_published(row.data, as_of)]
        performance = analyze_performance(
            entity_deliveries, reports, success_event=str(request["success_event"]), as_of=as_of,
        )
        if objective == "net_value":
            objective_result = self._net_value_objective(performance, entity_deliveries, context, request)
        else:
            objective_result = analyze_objective(performance, objective=objective)
        metrics = self._metric_bundle(performance, objective_result)
        ads_used = [row for row in entity_ads if any(d.data.get("ad_id") == row.source_id for d in entity_deliveries)]
        source_metrics = dict(metrics)
        source_metrics["advertisements"] = {"sources": [{"source_table": row.source_table, "source_id": row.source_id} for row in ads_used]}
        return {
            "entity_type": entity_type,
            "entity_id": entity_id,
            "campaign_id": campaign_id,
            "declared_objectives": sorted({str(row["objective"]) for row in self.requests.loc[self.requests["campaign_id"].astype(str) == campaign_id].to_dict(orient="records") if str(row["as_of"]) <= as_of}),
            "success_event": request["success_event"],
            "metrics": metrics,
            "measurement_window": self._measurement_window(performance),
            "evidence_references": self._references(source_metrics),
        }

    @staticmethod
    def _net_value_objective(performance: Any, deliveries: Sequence[EvidenceRecord], context: RequestContext | None, request: Mapping[str, Any]) -> Any:
        if not deliveries or context is None:
            return analyze_objective(performance, objective="net_value")
        by_pair: dict[tuple[str, str], list[EvidenceRecord]] = {}
        for row in deliveries:
            by_pair.setdefault((str(row.data["ad_id"]), str(row.data["scope_id"])), []).append(row)
        total = 0.0
        source_records: list[EvidenceRecord] = []
        pair_results = []
        for (ad_id, scope_id), pair_deliveries in sorted(by_pair.items()):
            pair_ids = {row.source_id for row in pair_deliveries}
            reports = [row for row in performance.outcomes.selected_reports if str(row.data.get("delivery_id")) in pair_ids]
            pair_perf = analyze_performance(pair_deliveries, reports, success_event=str(request["success_event"]), as_of=str(request["as_of"]))
            terms = context.economic_terms(ad_id, scope_id)
            result = analyze_objective(
                pair_perf, objective="net_value", outcome_value_usd=terms.outcome_value_usd,
                incentive_cost_usd=terms.incentive_cost_usd, semantic_type=terms.semantic_type,
                incentive_known=terms.incentive_known, incentive_included_in_value=terms.incentive_included_in_value,
                economic_source_records=context.evidence_records(),
            )
            pair_results.append(result.metric)
        statuses = {item.status for item in pair_results}
        if pair_results and statuses == {"confirmed"}:
            total = sum(float(item.value) for item in pair_results if item.value is not None)
            status, value = "confirmed", total
        elif "pending" in statuses or "partial_window" in statuses:
            status, value = ("pending" if "pending" in statuses else "partial_window"), None
        else:
            status, value = "unavailable", None
        source_records = _unique_sources(row for item in pair_results for row in item.source_records)
        metric = MetricResult(
            "net_value", value, "USD", status,
            {"formula": "sum of confirmed, pair-specific net_value metrics; missing economics remain unavailable", "pair_count": len(pair_results)},
            tuple(source_records),
        )
        from analytics import ObjectiveAnalysis
        return ObjectiveAnalysis("net_value", metric)

    def _compare(
        self,
        entity_type: str,
        campaign_ids: Sequence[str],
        as_of: str,
        objective: str | None,
        ad_ids_by_campaign: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        cutoff = _cutoff(as_of)
        if len(campaign_ids) < 1 or len(campaign_ids) > 10 or len(set(campaign_ids)) != len(campaign_ids):
            raise ComparisonServiceError("Provide 1–10 unique campaign IDs")
        unknown = sorted(set(campaign_ids) - self.campaign_ids)
        if unknown:
            raise ComparisonServiceError(f"Unknown campaign IDs: {unknown}")
        if objective is not None and objective not in SUPPORTED_OBJECTIVES:
            return {"status": "invalid", "as_of": cutoff, "objective": objective, "entities": [], "ranked_entities": None, "limitations": [f"Unsupported objective {objective!r}."]}
        entities: list[dict[str, Any]] = []
        objectives_by_campaign: dict[str, set[str]] = {}
        events_by_campaign: dict[str, set[str]] = {}
        for campaign_id in campaign_ids:
            request, declared_objectives, event_definitions = self._request_metadata(campaign_id, cutoff)
            objectives_by_campaign[campaign_id] = declared_objectives
            events_by_campaign[campaign_id] = event_definitions
            request = {**request, "as_of": cutoff}
            ad_rows = [row for row in self.repository.get_advertisements(campaign_id=campaign_id) if row.data.get("campaign_id") == campaign_id and row.data.get("ad_source") == "campaign"]
            if ad_ids_by_campaign is not None:
                requested_ads = set(ad_ids_by_campaign.get(campaign_id, ()))
                unknown_ads = requested_ads - {row.source_id for row in ad_rows}
                if unknown_ads:
                    raise ComparisonServiceError(f"Advertisements do not belong to {campaign_id}: {sorted(unknown_ads)}")
                ad_rows = [row for row in ad_rows if row.source_id in requested_ads]
            if not ad_rows:
                raise ComparisonServiceError(f"No eligible campaign-owned ads found for {campaign_id}")
            scopes = []
            campaign_rows = self.requests.loc[self.requests["campaign_id"].astype(str) == campaign_id]
            for case_id in campaign_rows.loc[campaign_rows["as_of"] <= cutoff, "case_id"].astype(str).unique():
                scopes.extend(self.repository.get_case_scopes(case_id))
            deliveries = self.repository.get_deliveries(ad_ids=[row.source_id for row in ad_rows], as_of=cutoff)
            deliveries = [row for row in deliveries if is_delivery_historical(row.data, cutoff)]
            scope_ids = {str(row.data.get("scope_id")) for row in deliveries}
            limits = []
            for ad in ad_rows:
                for scope_id in scope_ids:
                    limits.extend(self.repository.get_ad_limits(scope_id=scope_id, ad_id=ad.source_id, as_of=cutoff))
            brief = self.briefs.load_for_request(request)
            context = understand_request(request, brief.content, scopes=scopes, ads=ad_rows, ad_limits=limits)
            requested_objective = objective or (next(iter(declared_objectives)) if len(declared_objectives) == 1 else "cost_per_outcome")
            if requested_objective not in SUPPORTED_OBJECTIVES:
                requested_objective = "cost_per_outcome"
            entity_ids = list(ad_ids_by_campaign[campaign_id]) if ad_ids_by_campaign is not None else [campaign_id]
            for entity_id in entity_ids:
                entities.append(self._entity_data(
                    entity_type=entity_type, entity_id=entity_id, campaign_id=campaign_id,
                    request=request, as_of=cutoff, ad_rows=ad_rows, deliveries=deliveries,
                    context=context, objective=requested_objective,
                ))

        limitations: list[str] = []
        event_sets = [events_by_campaign[campaign_id] for campaign_id in campaign_ids]
        events_compatible = all(len(events) == 1 for events in event_sets) and len({next(iter(events)) for events in event_sets if events}) == 1
        if not events_compatible:
            limitations.append("Campaigns use different or multiple qualifying-event definitions; outcome-based comparison and ranking are disabled.")
        objective_sets = [objectives_by_campaign[campaign_id] for campaign_id in campaign_ids]
        declared_compatible = all(len(values) == 1 for values in objective_sets) and len({next(iter(values)) for values in objective_sets if values}) == 1
        if objective is None and not declared_compatible:
            limitations.append("Campaigns have different or changing declared objectives; specify a common supported objective to compare objective metrics.")
        if objective is not None and not declared_compatible:
            limitations.append("The requested common objective differs from at least one campaign's recorded objective; results use the explicitly requested objective.")
        windows = [item["measurement_window"] for item in entities]
        unique_windows = {(item["delivery_start"], item["delivery_end"]) for item in windows}
        windows_compatible = len(unique_windows) == 1 and all(item["delivery_start"] is not None for item in windows)
        if not windows_compatible:
            limitations.append("Observed delivery windows differ or are incomplete; objective ranking is disabled.")
        ranked_entities = None
        rank_objective = objective or (next(iter(objective_sets[0])) if declared_compatible else None)
        if rank_objective and rank_objective not in SUPPORTED_OBJECTIVES:
            limitations.append(f"Unsupported objective {rank_objective!r}; no ranking produced.")
        if events_compatible and windows_compatible and rank_objective and (declared_compatible or objective is not None):
            values = [(item["entity_id"], item["metrics"]["objective"]["value"], item["metrics"]["objective"]["status"]) for item in entities]
            if all(status == "confirmed" and value is not None and math.isfinite(float(value)) for _, value, status in values):
                reverse = rank_objective in {"max_confirmed_outcomes", "net_value"}
                ordered = sorted(values, key=lambda item: ((-float(item[1])) if reverse else float(item[1]), item[0]))
                ranked_entities = [{"rank": index + 1, "entity_id": entity_id, "value": value, "unit": entities[0]["metrics"]["objective"]["unit"]} for index, (entity_id, value, _) in enumerate(ordered)]
            else:
                limitations.append("At least one objective metric is pending, unavailable, or undefined; no ranking produced.")
        return {
            "status": "compared" if ranked_entities is not None else "incomparable",
            "comparison_type": "campaigns" if entity_type == "campaign" else "advertisements",
            "as_of": cutoff, "objective": rank_objective,
            "entities": entities, "ranked_entities": ranked_entities,
            "limitations": limitations,
            "interpretation": "Descriptive historical comparison only; no causal effect or future performance is inferred.",
        }

    def compare_campaigns(self, campaign_ids: Sequence[str], *, as_of: str, objective: str | None = None) -> dict[str, Any]:
        if len(campaign_ids) < 2:
            raise ComparisonServiceError("At least two campaign IDs are required")
        return self._compare("campaign", campaign_ids, as_of, objective)

    def compare_ads(self, campaign_id: str, ad_ids: Sequence[str], *, as_of: str, objective: str | None = None) -> dict[str, Any]:
        if len(ad_ids) < 2 or len(set(ad_ids)) != len(ad_ids):
            raise ComparisonServiceError("Provide at least two unique advertisement IDs")
        if campaign_id not in self.campaign_ids:
            raise ComparisonServiceError(f"Unknown campaign ID: {campaign_id}")
        return self._compare("ad", [campaign_id], as_of, objective, {campaign_id: ad_ids})
