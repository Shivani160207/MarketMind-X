"""Read-only, cutoff-aware dashboard projections for MarketMind X.

This module deliberately uses the existing EvidenceRepository and analytics
engine. It never writes to the dataset or competition output.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Iterable

from analytics import analyze_performance
from data_foundation import is_delivery_historical


DIMENSIONS = {
    "region": "region",
    "country": "country",
    "audience": "audience",
    "device": "device",
    "os": "os",
    "platform": "platform",
    "channel": "channel",
    "language": "language",
    "age_band": "age_band",
}


class DashboardService:
    """Build dashboard-safe aggregates from existing read-only services."""

    def __init__(self, comparison_service):
        self.comparison = comparison_service
        self.repository = comparison_service.repository
        self.requests = comparison_service.requests

    def default_cutoff(self) -> str:
        values = self.requests["as_of"].dropna().astype(str)
        if values.empty:
            raise ValueError("No reporting dates are available.")
        return max(values)

    @staticmethod
    def validate_cutoff(value: str | None, default: str) -> str:
        cutoff = value or default
        try:
            return date.fromisoformat(cutoff).isoformat()
        except (TypeError, ValueError) as exc:
            raise ValueError("as_of must be a valid YYYY-MM-DD date") from exc

    def _campaign_rows(self, cutoff: str, campaign_ids: Iterable[str] | None = None):
        allowed = set(self.comparison.campaign_ids)
        selected = set(campaign_ids) if campaign_ids is not None else allowed
        if not selected or not selected.issubset(allowed):
            raise ValueError("Select one or more valid campaigns.")
        result = []
        for campaign_id in sorted(selected):
            matches = self.requests.loc[
                (self.requests["campaign_id"].astype(str) == campaign_id)
                & (self.requests["as_of"].astype(str) <= cutoff)
            ]
            if matches.empty:
                continue
            latest_date = matches["as_of"].astype(str).max()
            latest = matches.loc[matches["as_of"].astype(str) == latest_date].sort_values("case_id").iloc[-1].to_dict()
            result.append((campaign_id, latest, matches))
        return result

    def _campaign_performance(self, campaign_id: str, request_row: dict[str, Any], matches, cutoff: str):
        ads = [row for row in self.repository.get_advertisements(campaign_id=campaign_id)
               if row.data.get("campaign_id") == campaign_id and row.data.get("ad_source") == "campaign"]
        ad_ids = {row.source_id for row in ads}
        deliveries = [row for row in self.repository.get_deliveries(ad_ids=ad_ids, as_of=cutoff)
                      if row.data.get("ad_id") in ad_ids and is_delivery_historical(row.data, cutoff)]
        delivery_ids = {row.source_id for row in deliveries}
        events = set(matches["success_event"].dropna().astype(str))
        event = next(iter(events)) if len(events) == 1 else ""
        reports = self.repository.get_outcome_reports(delivery_ids, as_of=cutoff, event=event) if delivery_ids and event else []
        performance = analyze_performance(deliveries, reports, success_event=event, as_of=cutoff)
        metrics = {name: metric.as_dict() for name, metric in performance.metrics.items()}
        metrics["qualifying_outcomes"] = performance.outcomes.qualifying_outcomes.as_dict()
        if len(events) != 1:
            metrics["qualifying_outcomes"] = {
                "name": "qualifying_outcomes", "value": None, "unit": "count",
                "status": "unavailable", "inputs": {"reason": "Campaign has multiple or changing qualifying-event definitions."}, "sources": []
            }
        refs = {(row.source_table, row.source_id) for row in deliveries}
        for metric in metrics.values():
            for source in metric.get("sources", []):
                refs.add((source["source_table"], source["source_id"]))
        dates = [str(row.data.get("delivery_date")) for row in deliveries if row.data.get("delivery_date")]
        return {
            "campaign_id": campaign_id,
            "success_event": event or None,
            "delivery_count": len(deliveries),
            "advertisement_count": len(ads),
            "delivery_start": min(dates) if dates else None,
            "delivery_end": max(dates) if dates else None,
            "metrics": metrics,
            "evidence_references": [{"source_table": t, "source_id": i} for t, i in sorted(refs)],
        }, deliveries

    @staticmethod
    def _sum_metric(rows, key: str, unit: str, *, require_confirmed: bool = False):
        items = [row["metrics"].get(key, {}) for row in rows]
        values = [item.get("value") for item in items]
        statuses = [item.get("status", "unavailable") for item in items]
        if not rows or any(value is None for value in values):
            value = None
        elif require_confirmed and any(status != "confirmed" for status in statuses):
            value = None
        else:
            value = sum(float(v) for v in values)
        status = "confirmed" if value is not None and all(s == "confirmed" for s in statuses) else (
            "pending" if "pending" in statuses and "confirmed" not in statuses else
            "partial_window" if "partial_window" in statuses or "confirmed" in statuses else "unavailable"
        )
        return {"name": key, "value": value, "unit": unit, "status": status}

    def overview(self, *, as_of: str | None = None, campaign_ids: Iterable[str] | None = None):
        cutoff = self.validate_cutoff(as_of, self.default_cutoff())
        per_campaign = []
        for campaign_id, request_row, matches in self._campaign_rows(cutoff, campaign_ids):
            item, _ = self._campaign_performance(campaign_id, request_row, matches, cutoff)
            per_campaign.append(item)
        if not per_campaign:
            raise ValueError("No campaign data is available at this reporting cutoff.")

        impressions = self._sum_metric(per_campaign, "impressions", "count")
        clicks = self._sum_metric(per_campaign, "clicks", "count")
        spend = self._sum_metric(per_campaign, "spend", "USD")
        outcomes = self._sum_metric(per_campaign, "qualifying_outcomes", "count", require_confirmed=True)
        def ratio(name, numerator, denominator, multiplier, unit):
            n, d = numerator.get("value"), denominator.get("value")
            value = (float(n) / float(d) * multiplier) if n is not None and d not in (None, 0) else None
            return {"name": name, "value": value, "unit": unit,
                    "status": "confirmed" if value is not None else "unavailable"}
        ads_total = sum(item["advertisement_count"] for item in per_campaign)
        delivery_total = sum(item["delivery_count"] for item in per_campaign)
        all_refs = {(ref["source_table"], ref["source_id"])
                    for item in per_campaign for ref in item["evidence_references"]}
        return {
            "as_of": cutoff,
            "summary": {
                "campaigns": {"value": len(per_campaign), "unit": "count", "status": "confirmed"},
                "advertisements": {"value": ads_total, "unit": "count", "status": "confirmed"},
                "delivery_records": {"value": delivery_total, "unit": "count", "status": "confirmed"},
                "impressions": impressions, "clicks": clicks, "spend": spend,
                "qualifying_outcomes": outcomes,
                "click_through_rate": ratio("click_through_rate", clicks, impressions, 100, "percent"),
                "cost_per_click": ratio("cost_per_click", spend, clicks, 1, "USD/click"),
                "cost_per_thousand_impressions": ratio("cost_per_thousand_impressions", spend, impressions, 1000, "USD/1000 impressions"),
                "conversion_rate": ratio("conversion_rate", outcomes, clicks, 100, "percent"),
            },
            "campaigns": per_campaign,
            "evidence_references": [{"source_table": t, "source_id": i} for t, i in sorted(all_refs)],
            "limitations": ["Qualifying outcomes are shown only when their event definition is unambiguous and evidence is confirmed.",
                            "Aggregates are descriptive historical observations, not forecasts or causal effects."],
        }

    def breakdown(self, dimension: str, *, as_of: str | None = None, campaign_ids: Iterable[str] | None = None):
        if dimension not in DIMENSIONS:
            raise ValueError(f"Unsupported breakdown dimension: {dimension}")
        cutoff = self.validate_cutoff(as_of, self.default_cutoff())
        selected = self._campaign_rows(cutoff, campaign_ids)
        scope_map = {}
        for _, _, matches in selected:
            for case_id in matches.loc[matches["as_of"].astype(str) <= cutoff, "case_id"].astype(str).unique():
                for scope in self.repository.get_case_scopes(case_id):
                    scope_map[scope.source_id] = scope.data
        ad_ids = set()
        for campaign_id, _, _ in selected:
            ad_ids.update(row.source_id for row in self.repository.get_advertisements(campaign_id=campaign_id)
                          if row.data.get("campaign_id") == campaign_id and row.data.get("ad_source") == "campaign")
        deliveries = [row for row in self.repository.get_deliveries(ad_ids=ad_ids, as_of=cutoff)
                      if row.data.get("ad_id") in ad_ids and is_delivery_historical(row.data, cutoff)]
        groups: dict[str, dict[str, Any]] = {}
        for delivery in deliveries:
            scope = scope_map.get(str(delivery.data.get("scope_id")), {})
            label = str(scope.get(DIMENSIONS[dimension]) or "Unknown")
            bucket = groups.setdefault(label, {"label": label, "impressions": 0, "clicks": 0, "spend": 0.0, "delivery_records": 0, "sources": set()})
            bucket["impressions"] += int(delivery.data.get("impressions") or 0)
            bucket["clicks"] += int(delivery.data.get("clicks") or 0)
            bucket["spend"] += float(delivery.data.get("spend_usd") or 0)
            bucket["delivery_records"] += 1
            bucket["sources"].add((delivery.source_table, delivery.source_id))
        results = []
        for label, item in sorted(groups.items(), key=lambda pair: pair[0].lower()):
            impressions, clicks, spend = item["impressions"], item["clicks"], item["spend"]
            results.append({**{k: v for k, v in item.items() if k != "sources"},
                "click_through_rate": clicks / impressions * 100 if impressions else None,
                "cost_per_click": spend / clicks if clicks else None,
                "evidence_reference_count": len(item["sources"])})
        return {"as_of": cutoff, "dimension": dimension, "rows": results,
                "limitations": ["Breakdown includes delivery metrics only. Outcome attribution is not inferred across mixed campaign event definitions."]}

    def advertisements(self, campaign_id: str):
        if campaign_id not in self.comparison.campaign_ids:
            raise ValueError("Select a valid campaign.")
        rows = self.repository.get_advertisements(campaign_id=campaign_id)
        return sorted({row.source_id for row in rows if row.data.get("campaign_id") == campaign_id and row.data.get("ad_source") == "campaign"})
