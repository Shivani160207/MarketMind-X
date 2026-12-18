"""Read-only data access and historical evidence utilities for MarketMind X.

This module deliberately stops at evidence retrieval and eligibility checks. It
does not calculate campaign performance metrics or create allocation plans.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


DATABASE_FILES: Mapping[str, str] = {
    "ab_tests": "ab_tests.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}

REQUEST_COLUMNS = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)


class DataValidationError(ValueError):
    """Raised when a kickoff input does not satisfy the published contract."""


class EligibilityError(ValueError):
    """Raised when a scope or proposed allocation violates a booking rule."""


@dataclass(frozen=True)
class EvidenceRecord:
    """A database row paired with stable provenance for later citations."""

    source_table: str
    source_id: str
    data: Mapping[str, Any]
    status: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            **dict(self.data),
            "_source_table": self.source_table,
            "_source_id": self.source_id,
            **({"_status": self.status} if self.status is not None else {}),
        }


class DatabaseManager:
    """Lazily opens and reuses read-only connections to all kickoff databases."""

    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir).resolve()
        self._connections: dict[str, sqlite3.Connection] = {}

    def _database_path(self, database: str) -> Path:
        key = Path(database).stem
        if key not in DATABASE_FILES:
            raise KeyError(f"Unknown database {database!r}; expected one of {sorted(DATABASE_FILES)}")
        path = self.dataset_dir / DATABASE_FILES[key]
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def get_connection(self, database: str) -> sqlite3.Connection:
        """Return a cached read-only connection. Accept a key or its .sqlite name."""
        key = Path(database).stem
        if key not in self._connections:
            path = self._database_path(key)
            uri = path.as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            self._connections[key] = connection
        return self._connections[key]

    def close(self) -> None:
        for connection in self._connections.values():
            connection.close()
        self._connections.clear()

    def __enter__(self) -> "DatabaseManager":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def _iso_date(value: str | date | datetime | pd.Timestamp) -> str:
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError as exc:
        raise DataValidationError(f"Invalid ISO date: {value!r}") from exc


def load_requests(
    csv_path: str | Path,
    *,
    expected_count: int = 500,
) -> pd.DataFrame:
    """Load requests with Pandas and validate count, identity, dates and budget."""
    path = Path(csv_path)
    frame = pd.read_csv(path, dtype={"case_id": "string", "campaign_id": "string"})
    missing = [column for column in REQUEST_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(f"Request CSV is missing required columns: {missing}")
    if len(frame) != expected_count:
        raise DataValidationError(f"Expected {expected_count} requests; found {len(frame)}")
    if frame["case_id"].isna().any() or frame["case_id"].str.strip().eq("").any():
        raise DataValidationError("case_id values must be present and nonempty")
    if frame["case_id"].duplicated().any():
        duplicates = frame.loc[frame["case_id"].duplicated(keep=False), "case_id"].tolist()
        raise DataValidationError(f"case_id values must be unique; duplicates: {duplicates[:10]}")
    for column in ("as_of", "decision_deadline"):
        try:
            parsed = pd.to_datetime(frame[column], format="%Y-%m-%d", errors="raise")
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"{column} must contain valid YYYY-MM-DD dates") from exc
        frame[column] = parsed.dt.strftime("%Y-%m-%d")
    try:
        budgets = pd.to_numeric(frame["budget_usd"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataValidationError("budget_usd must contain numerical values") from exc
    if not budgets.map(lambda value: math.isfinite(float(value))).all():
        raise DataValidationError("budget_usd must contain finite numerical values")
    if (budgets < 0).any():
        raise DataValidationError("budget_usd cannot be negative")
    frame["budget_usd"] = budgets.astype(float)
    return frame


@dataclass(frozen=True)
class CampaignBrief:
    campaign_id: str
    path: Path
    content: str

    @property
    def source_table(self) -> str:
        return "campaign_briefs"

    @property
    def source_id(self) -> str:
        return self.campaign_id


class CampaignBriefLoader:
    """Maps campaign IDs to the brief that declares that exact campaign ID."""

    _campaign_pattern = re.compile(r"Campaign ID\*{0,2}\s+`(campaign_[^`]+)`")

    def __init__(self, briefs_dir: str | Path):
        self.briefs_dir = Path(briefs_dir)
        self._paths_by_campaign: dict[str, Path] = {}
        for path in sorted(self.briefs_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            match = self._campaign_pattern.search(content)
            if match:
                campaign_id = match.group(1)
                if campaign_id in self._paths_by_campaign:
                    raise DataValidationError(f"Multiple briefs declare {campaign_id}")
                self._paths_by_campaign[campaign_id] = path

    def load(self, campaign_id: str) -> CampaignBrief:
        try:
            path = self._paths_by_campaign[campaign_id]
        except KeyError as exc:
            raise DataValidationError(f"No campaign brief declares {campaign_id}") from exc
        return CampaignBrief(campaign_id, path, path.read_text(encoding="utf-8"))

    def load_for_request(self, request: Mapping[str, Any] | pd.Series) -> CampaignBrief:
        return self.load(str(request["campaign_id"]))


def record_status(record: Mapping[str, Any], as_of: str | date | datetime) -> str:
    """Classify evidence only after its publication and settlement cutoffs.

    A populated value remains pending until ``settles_on`` is on or before the
    decision cutoff. The raw value stays on the source record, but downstream
    aggregates must not treat it as confirmed evidence before settlement.
    """
    cutoff = _iso_date(as_of)
    published = record.get("reported_on")
    if published is None or _iso_date(published) > cutoff:
        return "unavailable"
    settlement = record.get("settles_on")
    if settlement is not None and _iso_date(settlement) > cutoff:
        return "pending"
    value_columns = ("count",) if "count" in record else ("numerator",)
    has_value = any(record.get(column) is not None for column in value_columns)
    if not has_value:
        return "unavailable"
    if "numerator" in record and record.get("denominator") in (None, 0):
        return "unavailable"
    return "confirmed"


def is_report_published(record: Mapping[str, Any], as_of: str | date | datetime) -> bool:
    published = record.get("reported_on")
    return published is not None and _iso_date(published) <= _iso_date(as_of)


def is_delivery_historical(record: Mapping[str, Any], as_of: str | date | datetime) -> bool:
    delivered = record.get("delivery_date")
    return delivered is not None and _iso_date(delivered) <= _iso_date(as_of)


def applicable_ad_limits(
    limits: Iterable[EvidenceRecord | Mapping[str, Any]],
    *,
    scope_id: str,
    ad_id: str,
    as_of: str | date | datetime,
) -> list[EvidenceRecord | Mapping[str, Any]]:
    """Keep only exact scope/ad matches both known and effective by the cutoff."""
    cutoff = _iso_date(as_of)
    result = []
    for item in limits:
        data = item.data if isinstance(item, EvidenceRecord) else item
        if data.get("scope_id") != scope_id or data.get("ad_id") != ad_id:
            continue
        if _iso_date(data["effective_on"]) > cutoff or _iso_date(data["reported_on"]) > cutoff:
            continue
        result.append(item)
    return result


def current_ad_limit(
    limits: Iterable[EvidenceRecord | Mapping[str, Any]],
    *,
    scope_id: str,
    ad_id: str,
    as_of: str | date | datetime,
) -> EvidenceRecord | Mapping[str, Any] | None:
    """Return the latest applicable version for an exact scope/ad pair."""
    applicable = applicable_ad_limits(limits, scope_id=scope_id, ad_id=ad_id, as_of=as_of)
    if not applicable:
        return None
    def data(item: EvidenceRecord | Mapping[str, Any]) -> Mapping[str, Any]:
        return item.data if isinstance(item, EvidenceRecord) else item
    return max(applicable, key=lambda item: (data(item)["effective_on"], data(item)["reported_on"]))


def validate_client_scope(scope: Mapping[str, Any], case_id: str) -> None:
    """Raise unless the scope is a true, case-specific eligible booking scope."""
    eligible = scope.get("eligible")
    if scope.get("case_id") != case_id:
        raise EligibilityError("Client allocation requires a scope matching the request case_id")
    if eligible not in (1, True):
        raise EligibilityError("Client allocation requires eligible=true")


def validate_allocation(
    *,
    scope: Mapping[str, Any],
    case_id: str,
    ad_id: str,
    amount_usd: float,
    request_budget_usd: float,
    total_allocated_before_usd: float = 0,
    scope_allocated_before_usd: float = 0,
    ad_limit: EvidenceRecord | Mapping[str, Any] | None = None,
    ad_allocated_before_usd: float = 0,
    expected_units: int | None = None,
    units_allocated_before: int = 0,
    as_of: str | date | datetime | None = None,
) -> None:
    """Validate scope, budget, and exact-pair ad restrictions; no metric forecasts."""
    validate_client_scope(scope, case_id)
    amount = float(amount_usd)
    if not math.isfinite(amount) or amount < 0:
        raise EligibilityError("Allocation amount must be finite and nonnegative")
    if amount + float(total_allocated_before_usd) > float(request_budget_usd):
        raise EligibilityError("Allocation exceeds the remaining request budget")
    scope_cap = scope.get("max_spend_usd")
    if scope_cap is not None and amount + float(scope_allocated_before_usd) > float(scope_cap):
        raise EligibilityError("Allocation exceeds the scope spending cap")
    if ad_limit is None:
        return
    limit = ad_limit.data if isinstance(ad_limit, EvidenceRecord) else ad_limit
    if limit.get("scope_id") != scope.get("scope_id") or limit.get("ad_id") != ad_id:
        raise EligibilityError("Ad limit must match both the selected scope_id and ad_id")
    if "effective_on" in limit or "reported_on" in limit:
        if as_of is None:
            raise EligibilityError("as_of is required to validate a dated ad limit")
        cutoff = _iso_date(as_of)
        if _iso_date(limit["effective_on"]) > cutoff or _iso_date(limit["reported_on"]) > cutoff:
            raise EligibilityError("Ad limit is not both effective and reported by as_of")
    max_spend = limit.get("max_spend_usd")
    if max_spend is not None and amount + float(ad_allocated_before_usd) > float(max_spend):
        raise EligibilityError("Allocation exceeds the ad-specific spend limit")
    capacity = limit.get("remaining_capacity")
    if capacity is not None:
        if expected_units is None:
            raise EligibilityError("expected_units is required to validate remaining_capacity")
        if int(expected_units) < 0 or int(units_allocated_before) < 0:
            raise EligibilityError("Unit counts must be nonnegative")
        if int(expected_units) + int(units_allocated_before) > int(capacity):
            raise EligibilityError("Allocation exceeds the ad-specific remaining capacity")


class EvidenceRepository:
    """Retrieves records from the eight kickoff databases with source provenance."""

    def __init__(self, databases: DatabaseManager):
        self.databases = databases

    @staticmethod
    def _records(rows: Sequence[sqlite3.Row], table: str, id_column: str) -> list[EvidenceRecord]:
        return [EvidenceRecord(table, str(row[id_column]), dict(row)) for row in rows]

    def _select(
        self,
        database: str,
        table: str,
        id_column: str,
        where: str = "",
        params: Sequence[Any] = (),
        *,
        order_by: str | None = None,
    ) -> list[EvidenceRecord]:
        query = f'SELECT * FROM "{table}"' + (f" WHERE {where}" if where else "")
        if order_by:
            query += f" ORDER BY {order_by}"
        rows = self.databases.get_connection(database).execute(query, tuple(params)).fetchall()
        return self._records(rows, table, id_column)

    def get_case_scopes(self, case_id: str) -> list[EvidenceRecord]:
        return self._select("case_scopes", "case_scopes", "scope_id", "case_id = ?", (case_id,), order_by="scope_id")

    def get_advertisements(
        self,
        *,
        campaign_id: str | None = None,
        ad_ids: Iterable[str] | None = None,
    ) -> list[EvidenceRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if campaign_id is not None:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        if ad_ids is not None:
            ids = tuple(ad_ids)
            if not ids:
                return []
            clauses.append(f"ad_id IN ({','.join('?' for _ in ids)})")
            params.extend(ids)
        return self._select("ads", "ads", "ad_id", " AND ".join(clauses), params, order_by="ad_id")

    def get_deliveries(
        self,
        *,
        scope_ids: Iterable[str] | None = None,
        ad_ids: Iterable[str] | None = None,
        as_of: str | date | datetime | None = None,
    ) -> list[EvidenceRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        for column, values in (("scope_id", scope_ids), ("ad_id", ad_ids)):
            if values is not None:
                items = tuple(values)
                if not items:
                    return []
                clauses.append(f"{column} IN ({','.join('?' for _ in items)})")
                params.extend(items)
        if as_of is not None:
            clauses.append("delivery_date <= ?")
            params.append(_iso_date(as_of))
        return self._select("delivery_report", "delivery_report", "delivery_id", " AND ".join(clauses), params, order_by="delivery_date, delivery_id")

    @staticmethod
    def _ids_clause(delivery_ids: Iterable[str]) -> tuple[str, tuple[str, ...]]:
        ids = tuple(delivery_ids)
        if not ids:
            return "0 = 1", ()
        return f"delivery_id IN ({','.join('?' for _ in ids)})", ids

    def get_outcome_reports(
        self,
        delivery_ids: Iterable[str],
        *,
        as_of: str | date | datetime,
        event: str | None = None,
    ) -> list[EvidenceRecord]:
        ids_clause, ids = self._ids_clause(delivery_ids)
        clauses = [ids_clause, "reported_on <= ?"]
        params: list[Any] = [*ids, _iso_date(as_of)]
        if event is not None:
            clauses.append("event = ?")
            params.append(event)
        records = self._select("outcome_reports", "outcome_reports", "report_id", " AND ".join(clauses), params, order_by="reported_on, report_id")
        return [EvidenceRecord(r.source_table, r.source_id, r.data, record_status(r.data, as_of)) for r in records]

    def get_secondary_reports(
        self,
        delivery_ids: Iterable[str],
        *,
        as_of: str | date | datetime,
        metric: str | None = None,
    ) -> list[EvidenceRecord]:
        ids_clause, ids = self._ids_clause(delivery_ids)
        clauses = [ids_clause, "reported_on <= ?"]
        params: list[Any] = [*ids, _iso_date(as_of)]
        if metric is not None:
            clauses.append("metric = ?")
            params.append(metric)
        records = self._select("secondary_reports", "secondary_reports", "report_id", " AND ".join(clauses), params, order_by="reported_on, report_id")
        return [EvidenceRecord(r.source_table, r.source_id, r.data, record_status(r.data, as_of)) for r in records]

    def get_ad_limits(
        self,
        *,
        scope_id: str | None = None,
        ad_id: str | None = None,
        as_of: str | date | datetime | None = None,
    ) -> list[EvidenceRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if scope_id is not None:
            clauses.append("scope_id = ?")
            params.append(scope_id)
        if ad_id is not None:
            clauses.append("ad_id = ?")
            params.append(ad_id)
        if as_of is not None:
            cutoff = _iso_date(as_of)
            clauses.extend(("effective_on <= ?", "reported_on <= ?"))
            params.extend((cutoff, cutoff))
        return self._select("ad_limits", "ad_limits", "limit_id", " AND ".join(clauses), params, order_by="effective_on, reported_on, limit_id")

    def get_ab_test_records(
        self,
        delivery_ids: Iterable[str] | None = None,
        *,
        as_of: str | date | datetime,
        comparison_id: str | None = None,
    ) -> list[EvidenceRecord]:
        clauses = ["reported_on <= ?"]
        params: list[Any] = [_iso_date(as_of)]
        if delivery_ids is not None:
            ids_clause, ids = self._ids_clause(delivery_ids)
            clauses.append(ids_clause)
            params.extend(ids)
        if comparison_id is not None:
            clauses.append("comparison_id = ?")
            params.append(comparison_id)
        rows = self.databases.get_connection("ab_tests").execute(
            "SELECT * FROM ab_tests WHERE " + " AND ".join(clauses) + " ORDER BY comparison_id, arm_id, delivery_id",
            tuple(params),
        ).fetchall()
        return [
            EvidenceRecord(
                "ab_tests",
                f"{row['comparison_id']}:{row['arm_id']}:{row['delivery_id']}",
                dict(row),
            )
            for row in rows
        ]

    def get_video_segment_metrics(
        self,
        delivery_ids: Iterable[str],
        *,
        as_of: str | date | datetime,
    ) -> list[EvidenceRecord]:
        ids_clause, ids = self._ids_clause(delivery_ids)
        return self._select(
            "video_segment_metrics",
            "video_segment_metrics",
            "segment_report_id",
            f"{ids_clause} AND reported_on <= ?",
            (*ids, _iso_date(as_of)),
            order_by="delivery_id, segment_start_ms, segment_report_id",
        )
