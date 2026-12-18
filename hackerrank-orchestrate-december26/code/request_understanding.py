"""Deterministic extraction of source-backed request and campaign context.

This module intentionally uses narrow, auditable patterns. It does not guess
values from semantic similarity; facts that cannot be normalized safely remain
ambiguous or unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Any, Iterable, Mapping, Sequence

from data_foundation import EvidenceRecord, current_ad_limit


FACT_STATUSES = {"explicit", "ambiguous", "unavailable"}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "use", "with", "within",
}
GEOGRAPHY_TERMS = (
    "United States", "US Northeast", "US East", "US West Coast", "West Coast", "Northeast",
    "California", "New York", "New York City", "NYC", "Chicago", "Twin Cities", "Texas",
    "California", "Florida", "Colorado", "Massachusetts", "Georgia", "Illinois", "Pennsylvania",
    "Ohio", "Michigan", "Minnesota", "Washington", "Oregon", "New Jersey", "Connecticut",
    "Greater London", "London", "West Midlands", "UK", "United Kingdom", "Canada", "US",
    "Mumbai", "Delhi NCR", "Delhi", "Parbhani", "Nashik", "Hyderabad", "Pune", "Seoul",
    "Atlanta", "Houston", "Dallas-Fort Worth", "Dallas", "Fort Worth", "Los Angeles", "LA",
    "Orange County", "Seattle", "Boston", "New York City", "New York", "Nashville", "Austin",
)


@dataclass(frozen=True)
class ExtractedFact:
    fact_type: str
    value: Any
    unit: str | None
    status: str
    source_type: str
    source_id: str
    excerpt: str
    semantic_type: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    usable_as_of: bool | None = None
    published_on: str | None = None

    def __post_init__(self) -> None:
        if self.status not in FACT_STATUSES:
            raise ValueError(f"Unsupported fact status: {self.status}")


@dataclass(frozen=True)
class ContextConstraint:
    attribute: str
    operator: str
    values: tuple[str, ...]
    strength: str
    status: str
    source_type: str
    source_id: str
    excerpt: str

    def __post_init__(self) -> None:
        if self.strength not in {"hard", "preference"}:
            raise ValueError(f"Unsupported constraint strength: {self.strength}")
        if self.status not in FACT_STATUSES:
            raise ValueError(f"Unsupported constraint status: {self.status}")


@dataclass(frozen=True)
class EconomicTerms:
    outcome_value_usd: float | None
    semantic_type: str | None
    incentive_cost_usd: float | None
    incentive_known: bool
    incentive_included_in_value: bool
    status: str
    facts: tuple[ExtractedFact, ...]


@dataclass(frozen=True)
class RequestContext:
    case_id: str
    campaign_id: str
    as_of: str
    facts: tuple[ExtractedFact, ...]
    constraints: tuple[ContextConstraint, ...]
    conflicts: tuple[str, ...]
    economic_by_ad: Mapping[str, EconomicTerms]
    reservation_prices_by_pair: Mapping[tuple[str, str], float]
    max_allocations: int | None = None
    minimum_confirmed_outcomes: int | None = None
    requires_full_block: bool = False
    full_block_amount_usd: float | None = None

    @property
    def hard_constraints(self) -> tuple[ContextConstraint, ...]:
        return tuple(item for item in self.constraints if item.strength == "hard")

    @property
    def preferences(self) -> tuple[ContextConstraint, ...]:
        return tuple(item for item in self.constraints if item.strength == "preference")

    def economic_terms(self, ad_id: str, scope_id: str | None = None) -> EconomicTerms:
        if scope_id is not None:
            pair_terms = self.economic_by_ad.get(f"{ad_id}::{scope_id}")
            if pair_terms is not None:
                return pair_terms
        return self.economic_by_ad.get(ad_id, self.economic_by_ad.get("*", EconomicTerms(
            None, None, None, False, False, "unavailable", (),
        )))

    def reservation_price(self, ad_id: str, scope_id: str) -> float | None:
        if (ad_id, scope_id) in self.reservation_prices_by_pair:
            return self.reservation_prices_by_pair[(ad_id, scope_id)]
        return self.full_block_amount_usd

    def evidence_records(self) -> tuple[EvidenceRecord, ...]:
        """Aggregate extracted facts by original source document for provenance."""
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for fact in self.facts:
            grouped.setdefault((fact.source_type, fact.source_id), []).append({
                "fact_type": fact.fact_type,
                "value": fact.value,
                "unit": fact.unit,
                "status": fact.status,
                "semantic_type": fact.semantic_type,
                "excerpt": fact.excerpt,
                "effective_from": fact.effective_from,
                "effective_to": fact.effective_to,
                "usable_as_of": fact.usable_as_of,
                "published_on": fact.published_on,
            })
        return tuple(
            EvidenceRecord(source_type, source_id, {"facts": tuple(facts)})
            for (source_type, source_id), facts in sorted(grouped.items())
        )


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def _numeric(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 and number < float("inf") else None


def _source_excerpt(text: str, start: int, end: int) -> str:
    return text[start:end].strip()


def _known_scope_values(scopes: Sequence[EvidenceRecord], attribute: str) -> list[str]:
    aliases = {"geography": ("country", "region"), "audience": ("audience", "age_band", "language")}
    columns = aliases.get(attribute, (attribute,))
    found: dict[str, str] = {}
    for scope in scopes:
        for column in columns:
            value = scope.data.get(column)
            if value is not None and str(value).strip():
                found.setdefault(_norm(value), str(value).strip())
    if attribute == "geography":
        for value in GEOGRAPHY_TERMS:
            found.setdefault(_norm(value), value)
    return sorted(found.values(), key=lambda item: (-len(_norm(item)), _norm(item)))


def _mention_values(text: str, values: Sequence[str]) -> list[str]:
    normalized = _norm(text)
    found = []
    seen_aliases: set[str] = set()
    for value in values:
        candidates = [_norm(alias) for alias in _value_aliases(value)]
        if any(candidate and re.search(rf"(?<![a-z0-9]){re.escape(candidate)}(?![a-z0-9])", normalized) for candidate in candidates):
            aliases = {candidate for candidate in candidates if candidate}
            if aliases & seen_aliases:
                continue
            found.append(value)
            seen_aliases.update(aliases)
    return found


def _value_aliases(value: str) -> tuple[str, ...]:
    aliases = {
        "US": ("United States", "USA", "U.S."),
        "United States": ("US", "USA", "U.S."),
        "New York City": ("NYC",),
        "Los Angeles": ("LA",),
        "Dallas-Fort Worth": ("DFW",),
    }
    return (value, *aliases.get(value, ()))


def _geo_canonical(value: Any) -> str:
    normalized = _norm(value)
    if normalized in {"us", "usa", "u s", "united states", "united states of america"}:
        return "united states"
    return normalized


def _constraint_from_mentions(
    text: str,
    *,
    source_type: str,
    source_id: str,
    scopes: Sequence[EvidenceRecord],
    attribute: str,
    strength: str,
    require_cue: bool,
) -> list[ContextConstraint]:
    values = _known_scope_values(scopes, attribute)
    mentioned = _mention_values(text, values)
    if not mentioned:
        return []
    normalized_text = _norm(text)
    values_with_cue = []
    for value in mentioned:
        cue = None
        for normalized in (_norm(alias) for alias in _value_aliases(value)):
            cue = re.search(
                rf"(?:\b(?:in|within|across|one|only|must|require|requires|reserve|booking|placement|market|audience|platform|channel|use|select|target|exclude|no|avoid|not)\b)"
                rf"(?:\s+the)?\s+{re.escape(normalized)}\b",
                normalized_text,
            )
            if cue:
                break
        if cue is not None:
            values_with_cue.append(value)
    if require_cue and not values_with_cue:
        return []
    selected = values_with_cue if require_cue else mentioned
    preference_cue = any(
        re.search(
            rf"\b(?:prefer|prefers|preferred|would like|wants?|ideally)\b.{{0,50}}\b{re.escape(_norm(alias))}\b",
            normalized_text,
        )
        for value in selected for alias in _value_aliases(value)
    )
    actual_strength = "preference" if preference_cue and strength == "hard" else strength
    negative = any(re.search(
        rf"\b(?:exclude|no|not in|must avoid|must not use|do not use)\b.{{0,40}}\b{re.escape(_norm(value))}\b",
        normalized_text,
    ) for value in selected)
    return [ContextConstraint(
        attribute=attribute,
        operator="excludes" if negative else "includes",
        values=tuple(selected),
        strength=actual_strength,
        status="explicit",
        source_type=source_type,
        source_id=source_id,
        excerpt=text,
    )]


def _extract_economics(
    request: Mapping[str, Any], brief: str, as_of: str,
    *, scopes: Sequence[EvidenceRecord] = (), ads: Sequence[EvidenceRecord] = (),
    ad_limits: Sequence[EvidenceRecord] = (),
) -> tuple[list[ExtractedFact], dict[str, EconomicTerms], dict[tuple[str, str], float], list[str]]:
    case_id = str(request["case_id"])
    campaign_id = str(request["campaign_id"])
    question = str(request.get("question") or "")
    objective = str(request.get("objective") or "")
    source_text = question
    facts: list[ExtractedFact] = []
    conflicts: list[str] = []
    reservation_prices: dict[tuple[str, str], float] = {}

    question_has_contribution = bool(re.search(
        r"\b(?:net )?contribution(?: margin)?\b|\bcontribution per qualifying\b|\b(?:unit|per[- ]order) margin\b",
        question, re.IGNORECASE,
    ))
    question_has_revenue = bool(re.search(
        r"\b(?:gross )?(?:sales )?revenue\b|\bgross product value\b|\baverage order value\b",
        question, re.IGNORECASE,
    ))
    brief_has_contribution = bool(re.search(
        r"\b(?:net )?contribution(?: margin)?\b|\bcontribution per qualifying\b",
        brief, re.IGNORECASE,
    ))
    if question_has_contribution and question_has_revenue:
        semantic_type = "ambiguous_economic_semantics"
    elif question_has_revenue:
        semantic_type = "revenue_or_gross_value"
    elif question_has_contribution or brief_has_contribution:
        semantic_type = "contribution_margin"
    elif re.search(r"\b(?:gross )?(?:sales )?revenue\b|\bgross product value\b|\baverage order value\b", brief, re.IGNORECASE):
        semantic_type = "revenue_or_gross_value"
    else:
        semantic_type = None

    structured_value = _numeric(request.get("outcome_value_usd"))
    structured_value_facts: list[ExtractedFact] = []
    if structured_value is not None:
        status = "explicit" if semantic_type == "contribution_margin" else "ambiguous"
        fact = ExtractedFact(
            "outcome_value", structured_value, "USD per qualifying outcome", status,
            "marketing_requests", case_id,
            f"outcome_value_usd={request.get('outcome_value_usd')}", semantic_type,
            usable_as_of=(status == "explicit"),
        )
        facts.append(fact)
        structured_value_facts.append(fact)

    structured_incentive = _numeric(request.get("incentive_cost_usd"))
    incentive_known = structured_incentive is not None
    incentive_facts: list[ExtractedFact] = []
    if incentive_known:
        fact = ExtractedFact(
            "incentive_cost", structured_incentive, "USD per qualifying outcome", "explicit",
            "marketing_requests", case_id,
            f"incentive_cost_usd={request.get('incentive_cost_usd')}", "incentive_cost",
            usable_as_of=True,
        )
        facts.append(fact)
        incentive_facts.append(fact)

    for match in re.finditer(
        r"\$\s*(?P<amount>\d+(?:\.\d{1,2})?)\s*(?:per [\w -]+)?\s*(?P<label>gross product value|gross revenue|revenue|sales)",
        question, re.IGNORECASE,
    ):
        facts.append(ExtractedFact(
            "economic_value", float(match.group("amount")), "USD", "ambiguous",
            "marketing_requests", case_id, match.group(0), "revenue_or_gross_value",
        ))

    # Deliberately narrow: only signed, dated, per-unit contribution terms
    # explicitly keyed to an ad are eligible for objective calculations.
    signed_pattern = re.compile(
        r"signed contribution terms? published and effective on (?P<date>\d{4}-\d{2}-\d{2})"
        r"(?P<body>.*?)(?=\.\s|$)", re.IGNORECASE | re.DOTALL,
    )
    by_ad: dict[str, EconomicTerms] = {}
    for match in signed_pattern.finditer(source_text):
        effective = match.group("date")
        try:
            date.fromisoformat(effective)
        except ValueError:
            conflicts.append(f"invalid effective date for signed contribution term: {effective}")
            continue
        body = match.group("body")
        for amount_match in re.finditer(
            r"\$(?P<amount>\d+(?:\.\d{1,2})?)\s+per qualifying (?:unit|order)\s+for (?P<ad>ad_[A-Za-z0-9_-]+)",
            body, re.IGNORECASE,
        ):
            ad_id = amount_match.group("ad")
            amount = float(amount_match.group("amount"))
            start = match.start()
            end = match.end()
            excerpt = _source_excerpt(source_text, start, end)
            included = bool(re.search(
                r"already reflect[^.]{0,100}(?:incentive|offer credits?|discounts?)|"
                r"(?:after|including|net of) (?:all )?(?:incentives|offer credits?)",
                source_text[end:min(len(source_text), end + 220)], re.IGNORECASE,
            ))
            applicable = effective <= as_of
            fact = ExtractedFact(
                "outcome_value", amount, "USD per qualifying outcome", "explicit",
                "marketing_requests", case_id, excerpt, "contribution_margin",
                effective_from=effective, usable_as_of=applicable, published_on=effective,
            )
            facts.append(fact)
            if structured_value is not None:
                conflicts.append(
                    f"structured outcome_value_usd takes precedence over signed ad-specific text value for {ad_id}"
                )
                continue
            if not applicable:
                term_status = "unavailable"
                value = None
            else:
                term_status = "explicit"
                value = amount
            by_ad[ad_id] = EconomicTerms(
                value, "contribution_margin", structured_incentive, incentive_known,
                included, term_status, tuple([fact, *incentive_facts]),
            )

    # Text may state an incentive only in a narrowly explicit monetary form.
    if not incentive_known:
        for match in re.finditer(
            r"(?:incentive|offer credit)\s+(?:cost|of|is|=)?\s*\$?(?P<amount>\d+(?:\.\d{1,2})?)\s+per (?:qualifying )?(?:order|outcome|unit)",
            question, re.IGNORECASE,
        ):
            amount = float(match.group("amount"))
            fact = ExtractedFact(
                "incentive_cost", amount, "USD per qualifying outcome", "explicit",
                "marketing_requests", case_id, match.group(0), "incentive_cost",
                usable_as_of=True,
            )
            facts.append(fact)
            incentive_facts.append(fact)
            incentive_known = True
            structured_incentive = amount
            break
    if incentive_known:
        for ad_id, terms in list(by_ad.items()):
            by_ad[ad_id] = EconomicTerms(
                terms.outcome_value_usd, terms.semantic_type, structured_incentive,
                True, terms.incentive_included_in_value,
                terms.status, tuple([*terms.facts, *incentive_facts]),
            )

    # A structured value is authoritative, but only if the surrounding supplied
    # language says it is contribution rather than revenue/gross product value.
    if structured_value is not None:
        by_ad["*"] = EconomicTerms(
            structured_value, semantic_type, structured_incentive, incentive_known,
            False, "explicit" if semantic_type == "contribution_margin" else "ambiguous",
            tuple([*structured_value_facts, *incentive_facts]),
        )
    if not by_ad:
        mentioned_signed_terms = bool(re.search(r"\bsigned contribution terms?\b", question, re.IGNORECASE))
        if structured_value is None:
            facts.append(ExtractedFact(
                "outcome_value", None, "USD per qualifying outcome",
                "ambiguous" if mentioned_signed_terms else "unavailable",
                "marketing_requests", case_id,
                (re.search(r"\bsigned contribution terms?\b[^.]*", question, re.IGNORECASE).group(0)
                 if mentioned_signed_terms else "outcome_value_usd is empty and no explicit economic amount was found"),
                semantic_type, usable_as_of=False,
            ))
        by_ad["*"] = EconomicTerms(
            None, semantic_type, structured_incentive, incentive_known, False,
            "ambiguous" if mentioned_signed_terms else "unavailable",
            tuple([*structured_value_facts, *incentive_facts]),
        )

    # Exact-pair signed terms live in the effective ad-limit record. The
    # latest published/effective record is selected using the shared utility;
    # a max-spend ceiling is never mistaken for a booking price.
    for scope in scopes:
        scope_id = str(scope.data.get("scope_id"))
        for ad_row in ads:
            ad_id = ad_row.source_id
            limit = current_ad_limit(ad_limits, scope_id=scope_id, ad_id=ad_id, as_of=as_of)
            if limit is None:
                continue
            limit_data = limit.data if isinstance(limit, EvidenceRecord) else limit
            reason = str(limit_data.get("reason") or "")
            block_match = re.search(
                r"signed (?:indivisible booking|account finance terms)[^$]{0,100}\$\s*(\d+(?:\.\d{1,2})?)\s*(?:total|booking)",
                reason, re.IGNORECASE,
            )
            if block_match and ("full block price" in reason.casefold() or "full $" in reason.casefold()):
                price = float(block_match.group(1))
                reservation_prices[(ad_id, scope_id)] = price
                facts.append(ExtractedFact(
                    "signed_reservation_price", price, "USD per complete booking", "explicit",
                    "ad_limits", limit.source_id if isinstance(limit, EvidenceRecord) else str(limit_data.get("limit_id")),
                    reason, "complete_booking_cost",
                    effective_from=str(limit_data.get("effective_on")),
                    usable_as_of=True,
                    published_on=str(limit_data.get("reported_on")),
                ))
            contribution = re.search(
                r"\bcontribution is \$\s*(\d+(?:\.\d{1,2})?)\s+per qualifying (?:order|unit)(?P<qualifier>[^.;]*)",
                reason, re.IGNORECASE,
            )
            if contribution:
                amount = float(contribution.group(1))
                qualifier = contribution.group("qualifier")
                before_incentive = bool(re.search(r"before (?:the )?(?:per[- ]order )?incentive", qualifier, re.IGNORECASE))
                included = not before_incentive and bool(re.search(r"after (?:all )?(?:merchandise|product|fulfillment) costs", qualifier, re.IGNORECASE))
                source_id = limit.source_id if isinstance(limit, EvidenceRecord) else str(limit_data.get("limit_id"))
                fact = ExtractedFact(
                    "outcome_value", amount, "USD per qualifying outcome", "explicit",
                    "ad_limits", source_id, reason, "contribution_margin",
                    effective_from=str(limit_data.get("effective_on")), usable_as_of=True,
                    published_on=str(limit_data.get("reported_on")),
                )
                facts.append(fact)
                if structured_value is not None:
                    conflicts.append(f"structured outcome_value_usd takes precedence over signed ad-limit contribution for {ad_id} in {scope_id}")
                    continue
                request_term = by_ad.get(ad_id)
                if request_term and request_term.outcome_value_usd is not None and request_term.outcome_value_usd != amount:
                    conflicts.append(f"conflicting signed contribution values for {ad_id} in {scope_id}; no value selected")
                    by_ad[f"{ad_id}::{scope_id}"] = EconomicTerms(
                        None, "contribution_margin", structured_incentive, incentive_known, False,
                        "ambiguous", (fact, *request_term.facts),
                    )
                    continue
                term_status = "explicit" if incentive_known or included else "unavailable"
                by_ad[f"{ad_id}::{scope_id}"] = EconomicTerms(
                    amount, "contribution_margin", structured_incentive, incentive_known,
                    included, term_status, tuple([fact, *incentive_facts]),
                )
    return facts, by_ad, reservation_prices, conflicts


def _extract_date_facts(request: Mapping[str, Any], brief: str) -> list[ExtractedFact]:
    case_id, campaign_id = str(request["case_id"]), str(request["campaign_id"])
    facts = [
        ExtractedFact("evidence_cutoff", str(request["as_of"]), "date", "explicit", "marketing_requests", case_id,
                      f"as_of={request['as_of']}", usable_as_of=True),
        ExtractedFact("decision_deadline", str(request["decision_deadline"]), "date", "explicit", "marketing_requests", case_id,
                      f"decision_deadline={request['decision_deadline']}", usable_as_of=True),
    ]
    for match in re.finditer(r"\b(?:effective|published) (?:on )?(20\d\d-\d\d-\d\d)\b", str(request.get("question") or ""), re.IGNORECASE):
        raw = match.group(1)
        try:
            date.fromisoformat(raw)
            status = "explicit"
        except ValueError:
            status = "ambiguous"
        facts.append(ExtractedFact("effective_date", raw, "date", status, "marketing_requests", case_id,
                                   match.group(0), effective_from=raw, usable_as_of=(raw <= str(request["as_of"])) if status == "explicit" else False))
    month_number = {name.casefold(): index for index, name in enumerate((
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
    ), 1)}
    month_date = re.compile(
        r"\b(?:by|before|on)\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:,?\s+(20\d{2}))?\b",
        re.IGNORECASE,
    )
    cutoff_year = int(str(request["as_of"])[:4])
    for source_type, source_id, text in (
        ("marketing_requests", case_id, str(request.get("question") or "")),
        ("campaign_brief", campaign_id, brief),
    ):
        for match in month_date.finditer(text):
            try:
                parsed = date(int(match.group(3) or cutoff_year), month_number[match.group(1).casefold()], int(match.group(2)))
                iso = parsed.isoformat()
                status = "explicit"
            except ValueError:
                iso, status = None, "ambiguous"
            facts.append(ExtractedFact(
                "text_deadline", iso or match.group(0), "date", status, source_type, source_id,
                match.group(0), effective_to=iso,
            ))
    day_month = re.compile(
        r"\b(?:on|by|before|closes? at [^\n.]*? on)\s+(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})\b",
        re.IGNORECASE,
    )
    for source_type, source_id, text in (
        ("marketing_requests", case_id, str(request.get("question") or "")),
        ("campaign_brief", campaign_id, brief),
    ):
        for match in day_month.finditer(text):
            try:
                parsed = date(int(match.group(3)), month_number[match.group(2).casefold()], int(match.group(1)))
                iso, status = parsed.isoformat(), "explicit"
            except ValueError:
                iso, status = None, "ambiguous"
            facts.append(ExtractedFact(
                "campaign_date", iso or match.group(0), "date", status, source_type, source_id,
                match.group(0), effective_to=iso,
            ))
    for source_type, source_id, text in (
        ("marketing_requests", case_id, str(request.get("question") or "")),
        ("campaign_brief", campaign_id, brief),
    ):
        for match in re.finditer(r"\bwithin\s+(\d+)\s+(hours?|days?)\s+of (?:the )?(?:reporting )?cutoff\b", text, re.IGNORECASE):
            facts.append(ExtractedFact(
                "relative_deadline", int(match.group(1)), match.group(2).casefold(), "explicit",
                source_type, source_id, match.group(0), "cutoff_relative_deadline",
            ))
    return facts


def understand_request(
    request: Mapping[str, Any],
    brief_content: str,
    *,
    scopes: Sequence[EvidenceRecord] = (),
    ads: Sequence[EvidenceRecord] = (),
    ad_limits: Sequence[EvidenceRecord] = (),
) -> RequestContext:
    """Extract explicit facts and constraints while retaining source excerpts."""
    case_id, campaign_id = str(request["case_id"]), str(request["campaign_id"])
    as_of = str(request["as_of"])
    question = str(request.get("question") or "")
    facts, economic_by_ad, reservation_prices, conflicts = _extract_economics(
        request, brief_content, as_of, scopes=scopes, ads=ads, ad_limits=ad_limits,
    )
    facts.extend(_extract_date_facts(request, brief_content))
    for match in re.finditer(r"\b(?:reference|use|check|inspect)\s+(delivery_[A-Za-z0-9_-]+)\b", question, re.IGNORECASE):
        facts.append(ExtractedFact(
            "referenced_delivery_id", match.group(1), "delivery_id", "explicit",
            "marketing_requests", case_id, match.group(0), "historical_reference_instruction",
        ))
    facts.extend([
        ExtractedFact("objective", request.get("objective"), None, "explicit", "marketing_requests", case_id,
                      f"objective={request.get('objective')}", "structured_objective", usable_as_of=True),
        ExtractedFact("budget", _numeric(request.get("budget_usd")), "USD", "explicit", "marketing_requests", case_id,
                      f"budget_usd={request.get('budget_usd')}", "structured_budget_cap", usable_as_of=True),
    ])
    if re.search(r"\b(?:net contribution|contribution margin|contribution from)\b", question, re.IGNORECASE):
        text_objective = "net_value"
    elif re.search(r"\bcost per\b", question, re.IGNORECASE):
        text_objective = "cost_per_outcome"
    else:
        text_objective = None
    if text_objective is not None and text_objective != str(request.get("objective")):
        conflicts.append(f"structured objective {request.get('objective')} conflicts with explicit question priority {text_objective}; structured field retained")
    stated_budget = re.search(
        r"\b(?:last|next|one more)\s+\$(?P<amount>\d+(?:\.\d{1,2})?)\s+(?:block|budget|booking|spend)\b",
        question, re.IGNORECASE,
    )
    structured_budget = _numeric(request.get("budget_usd"))
    if stated_budget and structured_budget is not None and float(stated_budget.group("amount")) != structured_budget:
        conflicts.append(f"structured budget {request.get('budget_usd')} conflicts with explicit question amount ${stated_budget.group('amount')}; structured field retained")
    constraints: list[ContextConstraint] = []

    # Geography explicitly described by the campaign brief is an allowed-market
    # constraint only when it can be verified against scope metadata.
    brief_geo = _mention_values(brief_content, _known_scope_values(scopes, "geography"))
    if brief_geo:
        constraints.append(ContextConstraint(
            "geography", "includes", tuple(brief_geo), "hard", "explicit", "campaign_brief", campaign_id,
            next((line.strip() for line in brief_content.splitlines() if any(_norm(v) in _norm(line) for v in brief_geo)), brief_content[:300]),
        ))
        facts.append(ExtractedFact("geographic_target", tuple(brief_geo), None, "explicit", "campaign_brief", campaign_id,
                                   constraints[-1].excerpt, "campaign_target_market"))
    elif re.search(r"\b(?:in|within|across)\b", brief_content, re.IGNORECASE):
        facts.append(ExtractedFact("geographic_target", None, None, "unavailable", "campaign_brief", campaign_id,
                                   "Campaign brief contains geographic prose, but no target region could be matched to case scope values."))

    brief_audience = _mention_values(brief_content, _known_scope_values(scopes, "audience"))
    if brief_audience:
        excerpt = next((line.strip() for line in brief_content.splitlines() if any(_norm(v) in _norm(line) for v in brief_audience)), brief_content[:300])
        constraints.append(ContextConstraint("audience", "includes", tuple(brief_audience), "hard", "explicit", "campaign_brief", campaign_id, excerpt))
        facts.append(ExtractedFact("audience_target", tuple(brief_audience), None, "explicit", "campaign_brief", campaign_id, excerpt))
    elif re.search(r"\b(?:target|targets|targeting|audience)\b", brief_content, re.IGNORECASE):
        facts.append(ExtractedFact("audience_target", None, None, "unavailable", "campaign_brief", campaign_id,
                                   "Campaign brief states an audience target, but it could not be matched to a case-scope audience value."))

    # Explicit request geography takes precedence as a narrower requirement;
    # preference wording stays soft.
    request_geo = _constraint_from_mentions(
        question, source_type="marketing_requests", source_id=case_id,
        scopes=scopes, attribute="geography", strength="hard", require_cue=True,
    )
    for constraint in request_geo:
        if constraint.operator == "includes" and any(_norm(v) not in {_norm(x) for x in brief_geo} for v in constraint.values) and brief_geo:
            conflicts.append(f"request geography {constraint.values} conflicts with campaign brief target {tuple(brief_geo)}")
            constraint = ContextConstraint(**{**constraint.__dict__, "status": "ambiguous"})
        constraints.append(constraint)
    constraints.extend(_constraint_from_mentions(
        question, source_type="marketing_requests", source_id=case_id,
        scopes=scopes, attribute="audience", strength="hard", require_cue=True,
    ))
    # Platform and channel preferences/restrictions are only extracted when
    # their exact dimension value exists in the request's actual scope records.
    for attribute in ("platform", "channel", "language", "device", "os"):
        known = _known_scope_values(scopes, attribute)
        # A prohibition remains actionable even when the prohibited platform
        # is absent from this case's scopes; otherwise an unavailable option
        # could silently evade a client restriction. These names are only a
        # recognition vocabulary: they do not assert that the platform is
        # available or eligible.
        if attribute == "platform":
            known.extend(value for value in (
                "Facebook", "Instagram", "TikTok", "YouTube", "Google",
                "Snapchat", "Pinterest", "LinkedIn", "Reddit", "X",
            ) if _norm(value) not in {_norm(existing) for existing in known})
        for value in _mention_values(question, known):
            normalized_question = _norm(question)
            normalized_value = _norm(value)
            mention_pattern = rf"(?:must|require|requires|only|exclude|do not|cannot|no|prefer|prefers|preferred|wants?)\b.{{0,60}}\b{re.escape(normalized_value)}\b"
            cue = re.search(mention_pattern, normalized_question)
            negative = re.search(rf"(?:exclude|do not|cannot|no|must not|must avoid)\b.{{0,60}}\b{re.escape(normalized_value)}\b", normalized_question)
            preference = re.search(rf"(?:prefer|prefers|preferred|wants?|would like)\b.{{0,60}}\b{re.escape(normalized_value)}\b", normalized_question)
            if cue is None:
                continue
            constraints.append(ContextConstraint(
                attribute, "excludes" if negative else "includes", (value,),
                "preference" if preference else "hard", "explicit", "marketing_requests", case_id,
                _source_excerpt(question, 0, len(question)),
            ))

    # Creative requirements must be explicitly prescriptive. Verification is
    # performed against actual ad_copy/CTA fields by the optimizer.
    for match in re.finditer(
        r"(?:requires?|must)\s+(?:the )?(?:shipped )?creative\s+to\s+(?:use|include|show|display)\s+(?P<value>[^.;]+)",
        question, re.IGNORECASE,
    ):
        value = re.sub(
            r"\s+(?:creative\s+and\s+copy|creative/copy|creative\s+copy)$",
            "", match.group("value").strip(), flags=re.IGNORECASE,
        ).strip()
        constraints.append(ContextConstraint(
            "creative", "contains", (value,), "hard", "explicit", "marketing_requests", case_id, match.group(0),
        ))
        facts.append(ExtractedFact("creative_requirement", value, None, "explicit", "marketing_requests", case_id,
                                   match.group(0), "required_ad_copy_or_cta"))

    max_allocations = None
    if re.search(r"\buse at most one\b", question, re.IGNORECASE):
        max_allocations = 1
        match = re.search(r"\buse at most one\b[^.]*", question, re.IGNORECASE)
        excerpt = match.group(0) if match else "Use at most one allocation."
        constraints.append(ContextConstraint("allocation_count", "at_most", ("1",), "hard", "explicit", "marketing_requests", case_id, excerpt))
        facts.append(ExtractedFact("allocation_count_limit", 1, "allocation", "explicit", "marketing_requests", case_id, excerpt))

    minimum_outcomes = None
    match = re.search(r"require at least (?P<count>\d+) confirmed outcomes? before funding", question, re.IGNORECASE)
    if match:
        minimum_outcomes = int(match.group("count"))
        constraints.append(ContextConstraint("confirmed_outcomes", "at_least", (str(minimum_outcomes),), "hard", "explicit", "marketing_requests", case_id, match.group(0)))
        facts.append(ExtractedFact("minimum_confirmed_outcomes", minimum_outcomes, "count", "explicit", "marketing_requests", case_id, match.group(0)))

    requires_full_block = bool(re.search(r"\bno partial blocks?\b", question, re.IGNORECASE))
    full_block_amount = None
    if re.search(r"\bfull[- ]budget alternatives?\b", question, re.IGNORECASE):
        requires_full_block = True
        # Here the question explicitly defines each alternative as using the
        # entire structured request budget; this is not inferred from a cap.
        full_block_amount = _numeric(request.get("budget_usd"))
    if requires_full_block:
        constraints.append(ContextConstraint(
            "full_block", "equals", (str(full_block_amount) if full_block_amount is not None else "unknown",),
            "hard", "explicit", "marketing_requests", case_id,
            next((m.group(0) for m in re.finditer(r"\bno partial blocks?\b|\bfull[- ]budget alternatives\b", question, re.IGNORECASE)), question),
        ))
        facts.append(ExtractedFact(
            "full_block_budget_instruction", full_block_amount, "USD" if full_block_amount is not None else None,
            "explicit" if full_block_amount is not None else "unavailable", "marketing_requests", case_id,
            constraints[-1].excerpt,
        ))

    # Preserve instruction phrases about restrictions, dates, and priorities
    # even if their meaning cannot be safely mapped to a database dimension.
    for pattern, fact_type in (
        (r"\b(?:before|by) (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}(?:,? 20\d{2})?", "text_deadline"),
        (r"\b(?:maximize|prioritize|optimize for)\b[^.]*", "objective_priority"),
    ):
        for match in re.finditer(pattern, question, re.IGNORECASE):
            facts.append(ExtractedFact(fact_type, match.group(0), None, "explicit", "marketing_requests", case_id, match.group(0)))

    # Conflicting explicit hard requests for the same dimension are recorded;
    # constraints remain in the context and candidate checks fail closed.
    for constraint in constraints:
        facts.append(ExtractedFact(
            f"{constraint.attribute}_constraint", constraint.values, None, constraint.status,
            constraint.source_type, constraint.source_id, constraint.excerpt, constraint.operator,
        ))
    for term_map in [economic_by_ad]:
        for ad_id, terms in list(term_map.items()):
            if terms.incentive_cost_usd is None and not terms.incentive_included_in_value:
                term_map[ad_id] = EconomicTerms(
                    terms.outcome_value_usd, terms.semantic_type, None, False, False,
                    "unavailable" if terms.status == "explicit" else terms.status, terms.facts,
                )
    if requires_full_block and not reservation_prices and full_block_amount is None:
        facts.append(ExtractedFact(
            "full_block_budget_instruction", None, None, "unavailable", "marketing_requests", case_id,
            "A complete-block instruction is explicit, but no signed per-placement price is available in the request or effective ad-limit records.",
        ))
    return RequestContext(
        case_id, campaign_id, as_of, tuple(facts), tuple(constraints), tuple(dict.fromkeys(conflicts)),
        economic_by_ad, reservation_prices, max_allocations, minimum_outcomes,
        requires_full_block, full_block_amount,
    )


def constraint_matches(
    constraint: ContextConstraint,
    *,
    scope: Mapping[str, Any],
    ad: Mapping[str, Any],
) -> bool | None:
    """Return True/False only when relevant source metadata can verify a rule."""
    if constraint.status != "explicit":
        return False
    if constraint.attribute == "geography":
        fields = [scope.get("region"), scope.get("country")]
    elif constraint.attribute in {"platform", "channel", "language", "device", "os"}:
        fields = [scope.get(constraint.attribute)]
    elif constraint.attribute == "audience":
        fields = [scope.get("audience"), scope.get("age_band"), scope.get("language")]
    elif constraint.attribute == "creative":
        # Copy, CTA, and the supplied asset filename are source metadata. A
        # filename is only a tag; no unseen visual/audio content is inferred.
        fields = [ad.get("ad_copy"), ad.get("cta"), ad.get("media_path")]
    else:
        return None
    values = [_norm(item) for item in fields if item is not None and str(item).strip()]
    if not values:
        return None
    if constraint.attribute == "creative":
        content = " ".join(values)

        def creative_supported(expected: str) -> bool:
            normalized = _norm(expected)
            if normalized and normalized in content:
                return True
            concept_alternatives = {
                "football season": ("football season",),
                "first app session": ("first app session", "first session"),
                "explainer": ("explainer", "explain", "see what the first session looks like", "how the first session works"),
                "views without conversions": ("views without conversions", "views and no conversions"),
            }
            groups = []
            remaining = normalized
            if "football season" in remaining:
                groups.append(concept_alternatives["football season"])
                remaining = remaining.replace("football season", " ")
            if "first app session" in remaining:
                groups.append(concept_alternatives["first app session"])
                remaining = remaining.replace("first app session", " ")
            if "explainer" in remaining:
                groups.append(concept_alternatives["explainer"])
                remaining = remaining.replace("explainer", " ")
            if "views without conversions" in remaining:
                groups.append(concept_alternatives["views without conversions"])
                remaining = remaining.replace("views without conversions", " ")
            groups.extend((word,) for word in remaining.split() if word not in STOP_WORDS)
            return bool(groups) and all(any(option in content for option in group) for group in groups)

        matched = any(creative_supported(expected) for expected in constraint.values)
    elif constraint.attribute == "geography":
        matched = any(
            _geo_canonical(expected) == _geo_canonical(actual)
            or any(
                _geo_canonical(alias) == _geo_canonical(actual)
                for alias in _value_aliases(expected)
            )
            for expected in constraint.values
            for actual in fields if actual is not None and str(actual).strip()
        )
    else:
        matched = any(
            _norm(expected) and any(_norm(expected) in actual for actual in values)
            for expected in constraint.values
        )
    if constraint.operator == "excludes":
        return not matched
    return matched


def candidate_constraint_reasons(
    context: RequestContext | None,
    *,
    scope: Mapping[str, Any],
    ad: Mapping[str, Any],
    qualifying_outcomes: int | None,
) -> list[str]:
    if context is None:
        return []
    reasons: list[str] = []
    for constraint in context.hard_constraints:
        if constraint.attribute in {"allocation_count", "confirmed_outcomes", "full_block"}:
            continue
        matched = constraint_matches(constraint, scope=scope, ad=ad)
        if matched is not True:
            reasons.append(f"request_constraint_unverified_or_violated:{constraint.attribute}")
    if context.minimum_confirmed_outcomes is not None and (
        qualifying_outcomes is None or qualifying_outcomes < context.minimum_confirmed_outcomes
    ):
        reasons.append("minimum_confirmed_outcomes_not_met")
    return reasons
