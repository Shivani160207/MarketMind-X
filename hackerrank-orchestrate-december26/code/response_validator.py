"""Conservative offline checks for AI answer claims against Python results.

This is a claim linting foundation, not general natural-language fact checking.
Only explicit numeric and evidence-reference patterns are checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Mapping, Sequence

from ai_contracts import ToolResult


@dataclass(frozen=True)
class ResponseValidation:
    status: str
    issues: tuple[str, ...]
    checked_monetary_claims: int
    checked_metric_claims: int
    checked_source_references: int
    hypothetical_label_required: bool
    diagnostics: tuple[Mapping[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "issues": list(self.issues),
            "checked_monetary_claims": self.checked_monetary_claims,
            "checked_metric_claims": self.checked_metric_claims,
            "checked_source_references": self.checked_source_references,
            "hypothetical_label_required": self.hypothetical_label_required,
            "diagnostics": [dict(item) for item in self.diagnostics],
        }


_MONEY = re.compile(r"\$\s*(\d[\d,]*(?:\.\d{1,2})?)")
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_METRIC = re.compile(
    r"\b(CTR|click[- ]through\s+rate|CPC|cost\s+per\s+click|CPM|cost\s+per\s+thousand|"
    rf"conversion\s+rate|cost\s+per\s+(?:qualifying\s+)?outcome)\b[^\d$]{{0,24}}(\$)?\s*({_NUMBER})\s*(%|USD|\$)?",
    re.I,
)
_SOURCE = re.compile(r"\bsource(?:\s+id)?\s*[:#=]?\s*([A-Za-z0-9_-]{2,80})\b", re.I)
_CAUSAL = re.compile(r"\b(?:caused|proves?|proved|drove|resulted\s+in|because\s+(?:the|a|ad|headline|creative)|made\s+.+\s+perform)\b", re.I)
_FORECAST = re.compile(
    r"\b(?:will|would|could|may|might|should|expected\s+to)\s+"
    r"(?:generate|deliver|produce|yield|achieve|drive|improve|increase|raise|reduce|lower|boost|grow|get|reach|perform)"
    r"\b.{0,60}\b(?:future\s+)?(?:performance|outcomes?|conversions?|leads?|sales?|revenue|profit|net\s+value|"
    r"results?|returns?|impressions?|clicks?|CTR|CPC|CPM|conversion\s+rate)\b"
    r"|\bguarante(?:e|es|ed|eing)\b.{0,60}\b(?:future\s+)?(?:performance|outcomes?|conversions?|leads?|sales?|"
    r"revenue|profit|net\s+value|results?|returns?|impressions?|clicks?)\b"
    r"|\b(?:forecast(?:s|ed)?|predict(?:s|ed)?)\b.{0,60}\b(?:future\s+)?(?:performance|outcomes?|conversions?|"
    r"leads?|sales?|revenue|profit|net\s+value|results?|returns?|impressions?|clicks?)\b"
    r"|\b(?:future\s+)?(?:performance|outcomes?|conversions?|leads?|sales?|revenue|profit|net\s+value|results?|"
    r"returns?|impressions?|clicks?)\b.{0,50}\b(?:guaranteed|forecast|predicted)\b",
    re.I,
)

_METRIC_KEYS = {
    "ctr": ("ctr", "click_through_rate"),
    "click-through rate": ("ctr", "click_through_rate"),
    "cpc": ("cpc", "cost_per_click"),
    "cost per click": ("cpc", "cost_per_click"),
    "cpm": ("cpm", "cost_per_thousand_impressions"),
    "cost per thousand": ("cpm", "cost_per_thousand_impressions"),
    "conversion rate": ("conversion_rate",),
    "cost per outcome": ("cost_per_outcome", "cost_per_qualifying_outcome"),
    "cost per qualifying outcome": ("cost_per_outcome", "cost_per_qualifying_outcome"),
}


def allocation_evidence_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    """Select the same funded-allocation evidence sent to the provider.

    Alternative candidate diagnostics and citations for other ad/scope pairs
    cannot support claims about a selected allocation. Shared campaign/request
    references remain available; free-text excerpts after the citation prefix
    are omitted.
    """
    raw_allocations = value.get("allocations", ())
    source_allocations = raw_allocations if isinstance(raw_allocations, list) else []
    selected_ids = {
        item.get("ad_variant_id") for item in source_allocations
        if isinstance(item, Mapping) and isinstance(item.get("ad_variant_id"), str)
    }
    selected_ids.update(
        (item.get("scope") or {}).get("scope_id") for item in source_allocations
        if isinstance(item, Mapping) and isinstance(item.get("scope"), Mapping)
    )
    funded_allocations = []
    for allocation in source_allocations:
        if not isinstance(allocation, Mapping):
            continue
        metrics = allocation.get("decision_metrics")
        metrics = metrics if isinstance(metrics, Mapping) else {}
        scope = allocation.get("scope")
        scope = dict(scope) if isinstance(scope, Mapping) else {}
        projected = {
            "ad_variant_id": allocation.get("ad_variant_id"),
            "scope_id": scope.get("scope_id"),
            "allocated_amount_usd": allocation.get("allocation_usd"),
            "scope_max_spend_usd": scope.get("max_spend_usd"),
            "scope_max_spend_evidence_ref": (
                {"source_table": "case_scopes", "source_id": scope.get("scope_id")}
                if isinstance(scope.get("max_spend_usd"), (int, float)) and not isinstance(scope.get("max_spend_usd"), bool)
                else None
            ),
            "advertisement": allocation.get("advertisement"),
            "scope": scope,
            "objective_metric": metrics.get("primary"),
            "secondary_metrics": [metrics["secondary"]] if isinstance(metrics.get("secondary"), Mapping) else [],
            "historical_spend_usd": metrics.get("spend_usd"),
            "qualifying_outcomes": metrics.get("qualifying_outcomes"),
            "eligibility_status": metrics.get("allocation_status"),
        }
        funded_allocations.append(projected)
    references = []
    raw_references = value.get("evidence_references", ())
    for reference in raw_references if isinstance(raw_references, list) else ():
        if not isinstance(reference, Mapping):
            continue
        source_id, detail = reference.get("source_id"), reference.get("detail")
        if not isinstance(source_id, (str, int)) or not isinstance(detail, str):
            continue
        relevant = any(str(identifier) in detail for identifier in selected_ids if identifier is not None)
        shared = any(marker in detail for marker in ("campaign_brief", "marketing_requests", "Request objective"))
        if not (relevant or shared):
            continue
        item = {"source_id": str(source_id), "detail": detail.split(". ", 1)[0][:180]}
        for field in ("source_table", "status", "evidence_status", "reported_on", "settles_on", "measurement_window"):
            if isinstance(reference.get(field), (str, int, float)):
                item[field] = reference[field]
        references.append(item)
    request_context = {
        key: value[key]
        for key in ("case_id", "objective", "requested_budget_usd")
        if key in value
    }
    allocation_summary: dict[str, Any] = {}
    if "allocated_budget_usd" in value:
        allocation_summary["total_allocated_usd"] = value["allocated_budget_usd"]
    if "unallocated_budget_usd" in value:
        allocation_summary["unallocated_budget_usd"] = value["unallocated_budget_usd"]
    result = {
        "request_context": request_context,
        "allocation_summary": allocation_summary,
        "funded_allocations": funded_allocations,
    }
    if "selection_rationale" in value:
        result["selection_rationale"] = value["selection_rationale"]
    result["evidence_references"] = references
    return result


def _walk(value: Any, path: tuple[str, ...] = ()):
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield from _walk(child, path + (str(key).casefold(),))
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk(child, path)
    else:
        yield path, value


def _result_data(results: Sequence[ToolResult | Mapping[str, Any]]) -> list[Any]:
    data = []
    for item in results:
        if isinstance(item, ToolResult):
            if item.status == "ok":
                value = item.data
                if item.name == "explain_allocation" and isinstance(value, Mapping):
                    value = allocation_evidence_projection(value)
                data.append(value)
        elif isinstance(item, Mapping) and item.get("status", "ok") == "ok":
            value = item.get("data", item)
            if item.get("name") == "explain_allocation" and isinstance(value, Mapping):
                value = allocation_evidence_projection(value)
            data.append(value)
    return data


def _normalize_markdown(text: str) -> str:
    """Remove presentation markup while retaining labels and value text.

    Normalization is deliberately conservative: it strips Markdown delimiters
    and list/table scaffolding, never the words inside formatted spans.
    """
    value = text.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"```[^\n]*", "", value)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    value = re.sub(r"(?<!\w)\*(\S(?:.*?\S)?)\*(?!\w)", r"\1", value)
    value = re.sub(r"(?<!\w)_(\S(?:.*?\S)?)_(?!\w)", r"\1", value)
    value = re.sub(r"^\s*(?:[-+*]\s+|\d+[.)]\s+)", "", value, flags=re.M)
    value = re.sub(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", "", value, flags=re.M)
    value = value.replace("|", " ")
    value = value.replace("—", ":").replace("–", ":").replace("−", "-")
    return "\n".join(" ".join(line.split()) for line in value.splitlines() if line.strip())


def _named_metric_facts(roots: Sequence[Any]) -> list[tuple[str, Decimal, str, Decimal | None]]:
    """Extract explicit metric objects while retaining their declared names."""
    facts: list[tuple[str, Decimal, str, Decimal | None]] = []

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            name, raw_value, unit = value.get("name"), value.get("value"), value.get("unit")
            if (
                isinstance(name, str) and isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool)
                and isinstance(unit, str)
            ):
                raw_limit = value.get("limit")
                limit = float(raw_limit) if isinstance(raw_limit, (int, float)) and not isinstance(raw_limit, bool) else None
                facts.append((name, Decimal(str(raw_value)), unit, Decimal(str(raw_limit)) if limit is not None else None))
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    for root in roots:
        visit(root)
    return facts


def _metric_name_pattern(name: str) -> re.Pattern[str]:
    parts = re.findall(r"[a-z0-9]+", name.casefold())
    return re.compile(r"\b" + r"[\s_-]+".join(map(re.escape, parts)) + r"\b", re.I)


def _claim_context(response: str, position: int, end: int, *, max_chars: int = 180) -> str:
    """Return the bounded sentence containing a claim (before and after it)."""
    return _bounded_sentence(response, position, end, max_chars=max_chars).casefold()


def _sentence_bounds(response: str, start: int, end: int) -> tuple[int, int]:
    def is_boundary(position: int) -> bool:
        if response[position] == "." and position > 0 and position + 1 < len(response):
            if response[position - 1].isdigit() and response[position + 1].isdigit():
                return False
        return True

    marks = {".", "!", "?", ";", "\n"}
    left_candidates = [position for position in range(start) if response[position] in marks and is_boundary(position)]
    right_candidates = [position for position in range(end, len(response)) if response[position] in marks and is_boundary(position)]
    return (left_candidates[-1] + 1 if left_candidates else 0, right_candidates[0] if right_candidates else len(response))


def _bounded_sentence(response: str, start: int, end: int, *, max_chars: int = 180) -> str:
    """Capture one bounded sentence for diagnostics, preserving numeric punctuation."""
    left, right = _sentence_bounds(response, start, end)
    sentence = response[left:right].strip()
    if len(sentence) > max_chars:
        relative = max(0, start - left)
        window_start = max(0, min(len(sentence) - max_chars, relative - max_chars // 3))
        sentence = sentence[window_start:window_start + max_chars]
    return sentence


def _claim_clause_bounds(response: str, start: int, end: int) -> tuple[int, int]:
    """Bound a currency claim to its comma/contrast/result clause.

    Commas inside grouped numerals are preserved; a clause such as
    ``$125 allocated, leaving $0 unallocated`` gets independent labels.
    """
    sentence_start, sentence_end = _sentence_bounds(response, start, end)
    relative_start, relative_end = start - sentence_start, end - sentence_start
    sentence = response[sentence_start:sentence_end]
    separators = list(re.finditer(r";|,(?=\s)|\b(?:leaving|while|whereas|but|however|so)\b", sentence, re.I))
    left, right = 0, len(sentence)
    for separator in separators:
        if separator.end() <= relative_start:
            left = separator.end()
        elif separator.start() >= relative_end:
            right = separator.start()
            break
    return sentence_start + left, sentence_start + right


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value))


def _associated_metric_numbers(response: str, label: re.Match[str]) -> list[re.Match[str]]:
    """Extract only numeric tokens syntactically attached to a metric label.

    The prior implementation scanned 56 arbitrary following characters and
    used the first number, which could turn a nearby count (for example, one
    funded ad) into the metric value. This parser requires an immediate
    assignment/value connector and a complete numeric token.
    """
    suffix = response[label.end():label.end() + 96]
    pattern = re.compile(
        rf"^\s*(?:(?:metric\s+)?(?:value\s+)?(?:is|was|equals?|equaled|of|at|reached|"
        rf"reported\s+as|recorded\s+as|set\s+at|equal\s+to)\s+|[:=]\s*)?"
        rf"(?P<prefix_currency>\$)?\s*(?P<number>{_NUMBER})"
        rf"\s*(?:(?P<unit>USD|%|percent|percentage|\$)|(?!USD\b|%|percent\b|percentage\b|\$))(?!\w|,(?=\d)|\.(?=\d))",
        re.I,
    )
    match = pattern.match(suffix)
    if match is None:
        return []
    # A bare integer immediately following a metric label can be an unrelated
    # count. Require an assignment connector or explicit unit/currency.
    linked = bool(re.match(r"^\s*(?:(?:metric\s+)?(?:value\s+)?(?:is|was|equals?|equaled|of|at|reached|reported\s+as|recorded\s+as|set\s+at|equal\s+to)\s+|[:=]\s*)", suffix, re.I))
    explicit_unit = bool(match.group("prefix_currency") or match.group("unit"))
    if not linked and not explicit_unit:
        return []
    return [match]


def _monetary_field(context: str, anchor: int, claim_end: int) -> str:
    """Classify an amount only through a grammatical label/value relation.

    Whole clauses are never assigned by whichever keyword happens to be
    nearest. Prefix labels must directly introduce the amount; suffix labels
    must directly describe it. This prevents a later ``remaining budget``
    phrase from stealing an earlier allocation amount.
    """
    before = context[max(0, anchor - 100):anchor].rstrip(" \t:=(")
    after = context[claim_end:claim_end + 100].lstrip(" \t:=(")
    prefix_labels = (
        ("unallocated", r"(?:unallocated\s+(?:budget|amount)|remaining\s+budget|leftover\s+budget|budget\s+left)(?:\s+(?:was|is|of))?"),
        ("total_allocated", r"(?:total\s+allocated(?:\s+budget)?|total\s+allocation)(?:\s+(?:was|is|of))?"),
        ("allocated_amount", r"(?:allocated\s+amount(?:\s+\(ad_[\w-]+\))?|amount\s+allocated|allocation\s+amount|allocation(?:\s+to\s+ad_[\w-]+)?(?:\s+in\s+scope_[\w-]+)?|funded\s+amount|(?:ad_[\w-]+|advertisement\s+ad_[\w-]+)\s+(?:was|is)\s+allocated|(?:was|is)\s+allocated|allocated|funded|assigned)(?:\s+(?:was|is|of))?"),
        ("requested_budget", r"requested\s+budget(?:\s+for\s+case[_ -]?\d+)?(?:\s+(?:was|is|of))?"),
        ("campaign_budget", r"campaign\s+budget(?:\s+(?:was|is|of))?"),
        ("scope_max_spend", r"(?:(?:scope\s+max(?:imum)?\s+spend)|(?:(?:scope|ad)\s+)?(?:spend(?:ing)?\s+(?:cap|limit)|max_spend_usd))(?:\s+(?:was|is|of))?"),
        ("objective_metric", r"(?:net[ _-]?value|profit|contribution\s+margin)(?:\s+metric)?(?:\s+(?:was|is|of))?"),
        ("budget", r"(?:case\s+)?budget(?:\s+(?:was|is|of))?"),
        ("spend", r"(?:historical\s+)?spend(?:\s+(?:was|is|of))?"),
        ("cost_metric", r"(?:cpc|cpm|cost\s+per\s+(?:click|thousand|outcome)|cost)(?:\s+(?:was|is|of))?"),
    )
    suffix_labels = (
        ("unallocated", r"(?:(?:was|is)\s+)?(?:(?:in|as)\s+)?(?:the\s+)?(?:unallocated|remaining|leftover)(?:\s+budget)?\b"),
        ("allocated_amount", r"(?:(?:was|is)\s+)?(?:allocated|absorbed|funded|assigned)(?:\s+to\s+ad_[\w-]+)?\b"),
        ("total_allocated", r"(?:was\s+|is\s+)?(?:the\s+)?(?:(?:total\s+)?budget\s+(?:was\s+)?allocated(?:\s+to\s+(?:a\s+)?(?:single|one)\s+(?:advertisement|ad))?|budget\s+(?:was\s+)?allocated\s+for\s+case[_ -]?\d+)\b"),
        ("scope_max_spend", r"(?:(?:was|is)\s+)?(?:the\s+)?(?:scope\s+|ad\s+)?spend(?:ing)?\s+(?:cap|limit)\b"),
        ("requested_budget", r"(?:(?:was|is)\s+)?(?:the\s+)?requested\s+budget\b"),
        ("campaign_budget", r"(?:(?:was|is)\s+)?(?:the\s+)?campaign\s+budget\b"),
        ("allocated_amount", r"(?:selected\s+)?allocation(?:\s+amount)?\b"),
        ("objective_metric", r"(?:(?:was|is)\s+)?(?:confirmed\s+)?(?:net[ _-]?value|profit|contribution\s+margin)\b"),
        ("spend", r"(?:(?:was|is)\s+)?spent\b"),
    )
    found: set[str] = set()
    for kind, pattern in prefix_labels:
        if re.search(rf"(?:^|\b){pattern}\s*$", before, re.I):
            found.add(kind)
    for kind, pattern in suffix_labels:
        if re.match(pattern, after, re.I):
            found.add(kind)
    # In “absorb the entire $X” the amount is the absorbed allocation. This
    # relation does not make the amount a spend-cap value.
    if re.search(r"\babsorb(?:ed)?\s+(?:the\s+)?(?:full|entire|whole)?\s*$", before, re.I):
        found.add("allocated_amount")
    if not found:
        return "unclassified"
    # Specific labels subsume their generic trailing word (for example,
    # ``requested budget`` also contains the generic ``budget`` label).
    if "total_allocated" in found:
        found.discard("allocated_amount")
    for specific in ("unallocated", "total_allocated", "allocated_amount", "requested_budget", "campaign_budget", "scope_max_spend", "objective_metric"):
        if specific in found:
            found.discard("budget")
    if "scope_max_spend" in found:
        found.discard("spend")
    if len(found) == 1:
        return next(iter(found))
    return "ambiguous"


def _diagnostic_safe(value: Any, *, max_length: int = 100) -> str:
    """Bound diagnostics and redact common credential-shaped strings."""
    text = str(value)
    text = re.sub(r"(?i)(?:sk-[A-Za-z0-9_-]{8,}|(?:api[_ -]?key|token|secret|password)\s*[:=]\s*\S+)", "[redacted]", text)
    text = re.sub(r"[^\w$%.,=<>;:!?()' -]", "?", text)
    return text[:max_length]


def _has_unnegated(pattern: re.Pattern[str], text: str) -> bool:
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 36):match.start()]
        if re.search(r"\b(?:not|never|no)\b[^.!?]{0,35}$", prefix, re.I):
            continue
        if re.search(r"\bno\s+evidence\b[^.!?]{0,45}$", prefix, re.I):
            continue
        return True
    return False


def _negated_at(text: str, position: int) -> bool:
    """Check local negation immediately before the actual predictive term."""
    prefix = text[max(0, position - 45):position]
    return bool(re.search(r"\b(?:not|never|no|without)\b[^.!?]{0,44}$", prefix, re.I))


def validate_response(response: str, tool_results: Sequence[ToolResult | Mapping[str, Any]]) -> ResponseValidation:
    """Flag claims not supported by explicit values and references in results."""
    if not isinstance(response, str):
        return ResponseValidation("invalid_input", ("response_not_text",), 0, 0, 0, False,
                                  ({"rule": "response_not_text", "claim": "non-text response"},))
    response = _normalize_markdown(response)
    roots = _result_data(tool_results)
    leaves = list(item for root in roots for item in _walk(root))
    numeric = [(".".join(path), value) for path, value in leaves if isinstance(value, (int, float)) and not isinstance(value, bool)]
    named_metrics = _named_metric_facts(roots)
    issues: list[str] = []
    diagnostics: list[Mapping[str, str]] = []

    def flag(rule: str, claim: Any, *, metric: str | None = None, expected: Any = None,
             extracted_token: Any = None, context: str | None = None, category: str = "unsupported_claim") -> None:
        issues.append(rule)
        item: dict[str, str] = {"rule": rule, "category": category, "claim": _diagnostic_safe(claim)}
        if metric:
            item["metric"] = _diagnostic_safe(metric, max_length=60)
        if expected is not None:
            item["expected"] = _diagnostic_safe(expected)
        if extracted_token is not None:
            item["extracted_token"] = _diagnostic_safe(extracted_token, max_length=40)
        if context:
            item["context"] = _diagnostic_safe(context, max_length=180)
        diagnostics.append(item)

    money_claims = list(_MONEY.finditer(response))
    for match in money_claims:
        claimed = Decimal(match.group(1).replace(",", ""))
        clause_start, clause_end = _claim_clause_bounds(response, match.start(), match.end())
        raw_clause = response[clause_start:clause_end]
        leading_space = len(raw_clause) - len(raw_clause.lstrip())
        context = raw_clause.strip()
        anchor = match.start() - clause_start - leading_space
        claim_end = match.end() - clause_start - leading_space
        field_kind = _monetary_field(context, anchor, claim_end)
        numbers_decimal = [(key, Decimal(str(value))) for key, value in numeric]
        if field_kind == "unallocated":
            relevant = [value for key, value in numbers_decimal if key.endswith("unallocated_budget_usd")]
        elif field_kind == "total_allocated":
            relevant = [value for key, value in numbers_decimal if key.endswith("allocation_summary.total_allocated_usd")]
        elif field_kind == "allocated_amount":
            relevant = [value for key, value in numbers_decimal if key.endswith("funded_allocations.allocated_amount_usd") or key.endswith("allocations.allocation_usd") or key == "allocation_usd"]
        elif field_kind in {"budget", "requested_budget", "campaign_budget"}:
            if field_kind == "campaign_budget" or "campaign" in context:
                relevant = [
                    value for key, value in numbers_decimal
                    if "campaign" in key and "budget" in key
                ]
            else:
                # Case questions should resolve to request-level budget fields
                # when present, rather than accepting an unrelated campaign
                # budget that happens to have the same unit.
                case_budget = [
                    value for key, value in numbers_decimal
                    if key.endswith("request_context.requested_budget_usd")
                    or key.endswith("requested_budget_usd")
                    or key.endswith("request.budget_usd")
                    or key.endswith("current.budget_usd")
                    or key.endswith("hypothetical.budget_usd")
                ]
                relevant = case_budget
        elif field_kind == "spend":
            relevant = [value for key, value in numbers_decimal if key.endswith("historical_spend_usd") or key.endswith("spend_usd")]
        elif field_kind == "scope_max_spend":
            relevant = [
                value for key, value in numbers_decimal
                if key.endswith("scope_max_spend_usd") or key.endswith("scope.max_spend_usd")
            ]
        elif field_kind == "objective_metric":
            relevant = [value for name, value, unit, _ in named_metrics if name.casefold() in {"net_value", "net value", "profit"} and unit.casefold() in {"usd", "$"}]
            if not relevant:
                relevant = [value for key, value in numbers_decimal if any(term in key for term in ("net_value", "profit"))]
        elif field_kind == "cost_metric":
            relevant = [value for key, value in numbers_decimal if any(term in key for term in ("cost", "cpc", "cpm"))]
        else:
            relevant = []
        if not relevant or not any(abs(claimed - actual) <= Decimal("0.011") for actual in relevant):
            field = {
                "allocated_amount": "allocated amount", "total_allocated": "total allocated amount",
                "unallocated": "unallocated amount", "requested_budget": "requested budget",
                "scope_max_spend": "scope max spend",
                "objective_metric": "objective metric", "budget": "case budget",
                "spend": "spend", "cost_metric": "cost metric",
            }.get(field_kind, "monetary field")
            flag("unsupported_monetary_value", match.group(0), metric=field,
                 expected=", ".join(f"${item:,.2f}" for item in relevant) if relevant else "no matching structured monetary field",
                 extracted_token=match.group(0), context=context,
                 category="unbound_monetary_claim" if field_kind == "unclassified" else "ambiguous_field_association" if field_kind == "ambiguous" else "claim_mismatch")

    # A qualitative remainder such as “leaving no remaining budget” still
    # asserts the structured unallocated amount is zero.
    no_remainder = re.compile(r"\b(?:no|zero)\s+(?:remaining\s+|leftover\s+|unallocated\s+)?budget\s+(?:left|remaining)\b|\bno\s+remaining\s+budget\b", re.I)
    unallocated_values = [
        Decimal(str(value)) for key, value in numeric
        if key.endswith("allocation_summary.unallocated_budget_usd") or key.endswith("unallocated_budget_usd")
    ]
    for match in no_remainder.finditer(response):
        if not unallocated_values or any(value != 0 for value in unallocated_values):
            start, end = _sentence_bounds(response, match.start(), match.end())
            flag("unsupported_monetary_value", match.group(0), metric="unallocated amount",
                 expected=", ".join(f"${value:,.2f}" for value in unallocated_values) if unallocated_values else "no structured unallocated-budget field",
                 extracted_token=match.group(0), context=response[start:end].strip(), category="claim_mismatch")

    # Mentioning a spend cap is itself a factual claim. It must be present in
    # the selected scope's structured data; sufficiency claims must also agree
    # with the saved allocation amount.
    cap_pattern = re.compile(r"\b(?:spend(?:ing)?\s+cap|spend(?:ing)?\s+limit|scope\s+cap|max_spend_usd)\b", re.I)
    cap_values = [
        Decimal(str(value)) for key, value in numeric
        if key.endswith("scope_max_spend_usd") or key.endswith("scope.max_spend_usd")
    ]
    allocated_values = [
        Decimal(str(value)) for key, value in numeric
        if key.endswith("funded_allocations.allocated_amount_usd") or key.endswith("allocations.allocation_usd")
    ]
    for match in cap_pattern.finditer(response):
        start, end = _sentence_bounds(response, match.start(), match.end())
        sentence = response[start:end]
        has_sufficientity_claim = bool(re.search(r"\b(?:sufficient|enough|fits?|within|able\s+to\s+absorb|could\s+absorb|absorbed)\b", sentence, re.I))
        amounts_fit = not has_sufficientity_claim or (
            bool(cap_values) and bool(allocated_values)
            and all(allocation <= max(cap_values) for allocation in allocated_values)
        )
        if not cap_values or not amounts_fit:
            flag("unsupported_spending_limit_claim", match.group(0), metric="scope spending limit",
                 expected=(", ".join(f"${value:,.2f}" for value in cap_values)
                           if cap_values else "no selected-scope spending limit evidence"),
                 extracted_token=match.group(0), context=sentence.strip(),
                 category="missing_limit_evidence" if not cap_values else "capacity_claim_mismatch")

    metric_claims = list(_METRIC.finditer(response))
    for match in metric_claims:
        label = re.sub(r"\s+", " ", match.group(1).casefold())
        candidates = _METRIC_KEYS.get(label, ())
        claimed = float(match.group(3))
        expected = [float(value) for key, value in numeric if any(candidate in key for candidate in candidates)]
        normalized_candidates = {re.sub(r"[^a-z0-9]+", "_", candidate.casefold()).strip("_") for candidate in candidates}
        named_expected = [
            value for name, value, _unit, _limit in named_metrics
            if re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_") in normalized_candidates
        ]
        if named_expected:
            expected = named_expected
        unit = (match.group(2) or match.group(4) or "").upper()
        expects_currency = label in {"cpc", "cost per click", "cpm", "cost per thousand", "cost per outcome", "cost per qualifying outcome"}
        unit_ok = unit in {"USD", "$"} if expects_currency else unit == "%"
        if not expected or not unit_ok or not any(abs(claimed - value) <= max(0.011, abs(value) * 1e-5) for value in expected):
            start, end = _sentence_bounds(response, match.start(), match.end())
            flag("unsupported_metric_value_or_unit", match.group(0),
                 metric=label, expected=", ".join(f"{item:g}" for item in expected) if expected else "no matching selected metric",
                 extracted_token=match.group(3), context=response[start:end].strip(),
                 category="unit_mismatch" if not unit_ok else "claim_mismatch")
            break

    # Validate metric names supplied by Python even when they are campaign-
    # specific and therefore do not appear in the common metric regex above.
    for name, value, unit, limit in named_metrics:
        pattern = _metric_name_pattern(name)
        for label_match in pattern.finditer(response):
            number_matches = _associated_metric_numbers(response, label_match)
            if not number_matches:
                continue
            for number_match in number_matches:
                claimed = Decimal(number_match.group("number").replace(",", ""))
                claimed_unit = (number_match.group("unit") or ("$" if number_match.group("prefix_currency") else "")).casefold()
                suffix = response[label_match.end():label_match.end() + number_match.end()]
                wants_limit = limit is not None and bool(re.search(r"\b(?:limit|threshold|maximum|at most)\b", suffix, re.I))
                expected_value = limit if wants_limit else value
                metric_unit = unit.casefold()
                if metric_unit in {"usd", "$"}:
                    unit_ok = claimed_unit in {"usd", "$"}
                elif metric_unit in {"percent", "%"}:
                    unit_ok = claimed_unit in {"%", "percent", "percentage"}
                else:
                    # A metric without a declared unit may only be repeated
                    # without a unit. Never infer one from its name.
                    unit_ok = claimed_unit == "" or claimed_unit == metric_unit
                decimals = len(number_match.group("number").partition(".")[2])
                display_tolerance = Decimal(1).scaleb(-decimals) / Decimal(2)
                tolerance = max(display_tolerance, abs(expected_value) * Decimal("0.0000001")) if expected_value is not None else Decimal(0)
                if not unit_ok or expected_value is None or abs(claimed - expected_value) > tolerance:
                    start, end = _sentence_bounds(response, label_match.start(), number_match.end() + label_match.end())
                    context = response[start:end].strip()
                    token = number_match.group("number")
                    if number_match.group("prefix_currency"):
                        token = "$" + token
                    if number_match.group("unit"):
                        token += " " + number_match.group("unit")
                    flag("unsupported_named_metric_value_or_unit", token, metric=name,
                         expected=f"{expected_value} {unit}" if expected_value is not None else "no matching named metric field",
                         extracted_token=token, context=context,
                         category="unit_mismatch" if not unit_ok else "claim_mismatch")
                    break
            if any(item["rule"] == "unsupported_named_metric_value_or_unit" for item in diagnostics):
                break

    refs = set()
    for root in roots:
        for path, value in _walk(root):
            if path and path[-1] in {"source_id", "record_id"} and isinstance(value, (str, int)):
                refs.add(str(value))
    source_claims = list(_SOURCE.finditer(response))
    if source_claims:
        for match in source_claims:
            if match.group(1) not in refs:
                flag("unsupported_evidence_source_id", match.group(1), metric="evidence source ID", expected="a source ID in the selected evidence references")
                break

    statuses = {str(value).casefold() for path, value in leaves if path and path[-1] in {"status", "record_status", "evidence_status"} and isinstance(value, str)}
    for status in ("confirmed", "pending", "unavailable"):
        if re.search(rf"\b{status}\b", response, re.I) and status not in statuses:
            flag(f"unsupported_evidence_status:{status}", status, metric="evidence status", expected=", ".join(sorted(statuses)) or "no structured evidence status")
        if re.search(rf"\b(?:outcome|conversion)\s+(?:report|evidence)\b.{{0,35}}\b{status}\b", response, re.I):
            report_statuses = set()
            for root in roots:
                if not isinstance(root, Mapping):
                    continue
                for reference in root.get("evidence_references", ()):
                    if not isinstance(reference, Mapping):
                        continue
                    source_table = str(reference.get("source_table", "")).casefold()
                    detail = str(reference.get("detail", "")).casefold()
                    if source_table == "outcome_reports" or "outcome_reports record" in detail or "outcome-report" in str(reference.get("source_id", "")).casefold():
                        evidence_status = reference.get("status", reference.get("evidence_status"))
                        if isinstance(evidence_status, str):
                            report_statuses.add(evidence_status.casefold())
            if status not in report_statuses:
                flag(f"unsupported_outcome_report_status:{status}", status, metric="outcome report status", expected=", ".join(sorted(report_statuses)) or "no explicit outcome-report status")
    if re.search(r"\bmeasured\s+zero\b|\bzero\s+(?:confirmed\s+)?outcomes?\b", response, re.I):
        # Zero can only be substantiated when an explicitly outcome-like key is present.
        zero_present = any(value == 0 and any(term in key for term in ("outcome", "conversion", "count")) for key, value in numeric)
        if not zero_present:
            flag("unsupported_measured_zero", "measured zero outcomes", metric="qualifying outcome count", expected="an explicit zero outcome/count in selected records")

    hypothetical_required = any(
        isinstance(root, Mapping) and (root.get("status") == "scenario" or "hypothetical" in root or "scenario" in root)
        for root in roots
    )
    if hypothetical_required and not re.search(r"\b(?:hypothetical|scenario|what-if)\b", response, re.I):
        flag("scenario_not_labeled_hypothetical", "scenario described without a hypothetical label", metric="scenario framing", expected="hypothetical, scenario, or what-if")
    if _has_unnegated(_CAUSAL, response):
        flag("unsupported_causal_claim", "causal wording detected", metric="causal interpretation", expected="descriptive evidence only")
    for match in _FORECAST.finditer(response):
        marker = re.search(r"\b(?:will|would|could|may|might|should|expected\s+to|guarante(?:e|es|ed|eing)|forecast(?:s|ed)?|predict(?:s|ed)?)\b", match.group(0), re.I)
        marker_position = match.start() + (marker.start() if marker else 0)
        if not _negated_at(response, marker_position):
            start, end = _sentence_bounds(response, match.start(), match.end())
            flag("unsupported_forecast_or_guarantee", match.group(0), metric="future performance",
                 expected="no unsupported future performance prediction or guarantee",
                 extracted_token=match.group(0), context=response[start:end].strip())
            break

    return ResponseValidation(
        "flagged" if issues else "no_rule_violations_detected", tuple(dict.fromkeys(issues)),
        len(money_claims), len(metric_claims), len(source_claims), hypothetical_required,
        tuple(diagnostics),
    )
