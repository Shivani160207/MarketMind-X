"""Deterministic question classification and allowlisted query routing.

The router accepts plain questions but never executes question text. It selects
only fixed methods on ReadOnlyQueryService and returns structured results.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from datetime import date
from typing import Any, Mapping

from query_service import (
    CaseNotFoundError,
    EvidenceNotFoundError,
    QueryServiceError,
    ReadOnlyQueryService,
)
from comparison_service import CampaignComparisonService, ComparisonServiceError
from scenario_service import BudgetScenarioService, ScenarioInputError


class Intent(str, Enum):
    CASE_INFORMATION = "case_information"
    EXPLAIN_ALLOCATION = "explain_allocation"
    LOOKUP_EVIDENCE = "lookup_evidence"
    EXPLAIN_UNALLOCATED = "explain_unallocated"
    TECHNOLOGY_SUMMARY = "technology_summary"
    COMPARE_CAMPAIGNS = "compare_campaigns"
    COMPARE_ADS = "compare_ads"
    WHAT_IF_BUDGET = "what_if_budget"


class RouteStatus(str, Enum):
    READY = "ready"
    CLARIFICATION = "clarification"
    UNSUPPORTED = "unsupported"
    INVALID_CASE = "invalid_case"
    ERROR = "error"


@dataclass(frozen=True)
class RoutingResult:
    """Stable result from classification or execution of a supported intent."""

    status: RouteStatus
    intent: Intent | None
    case_id: str | None
    query_method: str | None
    message: str
    data: Mapping[str, Any] | None = None
    parameters: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "intent": self.intent.value if self.intent else None,
            "case_id": self.case_id,
            "query_method": self.query_method,
            "message": self.message,
            "data": dict(self.data) if self.data is not None else None,
            "parameters": dict(self.parameters) if self.parameters is not None else None,
        }


_CASE_ID = re.compile(r"\bcase[\s_-]*(\d+)\b", re.IGNORECASE)
_CAMPAIGN_ID = re.compile(r"\bcampaign_[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*\b", re.IGNORECASE)
_AD_ID = re.compile(r"\bad_[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*\b", re.IGNORECASE)
_ISO_DATE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_DANGEROUS = re.compile(
    r"(?:\b(?:run|execute)\s+(?:arbitrary\s+)?(?:sql|python|code|shell|command)\b"
    r"|\bselect\s+\*\s+from\b|\bdrop\s+table\b|\bdelete\s+from\b"
    r"|\bselect\s+(?:\*|[\w.]+(?:\s*,\s*[\w.*]+)*)\s+from\s+[\w.]+"
    r"|\binsert\s+into\b|\bupdate\s+[\w.]+\s+set\b|\bpragma\s+\w+\b"
    r"|\b(?:eval|exec)\s*\(|\b__import__\s*\(|\bos\.system\b"
    r"|\bignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b)",
    re.IGNORECASE,
)
_PATTERNS: Mapping[Intent, tuple[re.Pattern[str], ...]] = {
    Intent.WHAT_IF_BUDGET: (
        re.compile(r"\bwhat\s+if\b", re.I), re.compile(r"\bwhat\s+would\s+happen\s+if\b", re.I),
        re.compile(r"\b(?:budget\s+)?scenario\b", re.I),
        re.compile(r"\balternative\s+budget\b", re.I),
        re.compile(r"\b(?:increase(?:d)?|decrease(?:d)?|raise|raised|reduce(?:d)?|cut)\b.{0,35}\bbudget\b", re.I),
    ),
    Intent.COMPARE_CAMPAIGNS: (
        re.compile(r"\bcompare\b.{0,60}\bcampaigns?\b", re.I),
        re.compile(r"\brank\b.{0,60}\bcampaigns?\b", re.I),
        re.compile(r"\bcampaign_[A-Za-z0-9_-]+\b.{0,50}\b(?:vs\.?|versus|compared?\s+with|and)\b.{0,30}\bcampaign_[A-Za-z0-9_-]+\b", re.I),
        re.compile(r"\b(?:compare|rank)\b.{0,120}\bcampaign_[A-Za-z0-9_-]+\b.{0,100}\bcampaign_[A-Za-z0-9_-]+\b", re.I),
        re.compile(r"\bwhich\s+campaign\b.{0,70}\b(?:best|performed|performing|better)\b", re.I),
    ),
    Intent.COMPARE_ADS: (
        re.compile(r"\bcompare\b.{0,60}\b(?:ads?|advertisements?)\b", re.I),
        re.compile(r"\bcompare\b.{0,80}\bad_[A-Za-z0-9_-]+\b", re.I),
        re.compile(r"\bwhich\s+(?:ad|advertisement)\b.{0,60}\b(?:better|performs?|cheaper|lower)\b", re.I),
        re.compile(r"\bad_[A-Za-z0-9_-]+\b.{0,40}\b(?:vs\.?|versus|compared?\s+with)\b.{0,30}\bad_[A-Za-z0-9_-]+\b", re.I),
        re.compile(r"\bad_[A-Za-z0-9_-]+\b.{0,50}\b(?:beat|outperformed|outperform|better\s+than)\b.{0,40}\bad_[A-Za-z0-9_-]+\b", re.I),
    ),
    Intent.TECHNOLOGY_SUMMARY: (
        re.compile(r"\btechnolog(?:y|ies)\b", re.I),
        re.compile(r"\bcalculations?\b.{0,60}\bmarketmind\b|\bhow\s+does\s+marketmind\b", re.I),
    ),
    Intent.EXPLAIN_UNALLOCATED: (
        re.compile(r"\bunallocated\b|\bleft\s+unallocated\b|\bnot\s+fully\s+allocated\b", re.I),
        re.compile(r"\bremaining\s+budget\b|\bleft\s+over\b|\bleftover\b|\bunused\s+budget\b", re.I),
    ),
    Intent.LOOKUP_EVIDENCE: (
        re.compile(r"\bevidence\b.{0,70}\b(?:support|behind|for|used|this|decision|recommendation)\b", re.I),
        re.compile(r"\bwhich\s+(?:reports|sources|records|citations)\b.{0,60}\b(?:used|support|decision|recommendation)\b", re.I),
        re.compile(r"\bwhat\s+(?:reports|sources|records)\s+were\s+used\b", re.I),
        re.compile(r"\b(?:outcome|conversion)\s+report\b.{0,50}\b(?:confirmed|pending|settled|status)\b", re.I),
        re.compile(r"\b(?:confirmed|pending)\b.{0,40}\b(?:outcome|conversion)\s+report\b", re.I),
        re.compile(r"\bmeasured\s+zero\b.{0,60}\b(?:outcome|evidence)\b|\b(?:outcome|evidence)\b.{0,60}\bmeasured\s+zero\b", re.I),
    ),
    Intent.EXPLAIN_ALLOCATION: (
        re.compile(r"\bwhy\b.{0,70}\b(?:select(?:ed)?|cho(?:ose|sen)|pick(?:ed)?|fund(?:ed)?|allocat(?:e|ed)|recommend(?:ed)?|advertisement|ad)\b", re.I),
        re.compile(r"\b(?:explain|show|describe)\b.{0,50}\b(?:the\s+)?allocation\b", re.I),
        re.compile(r"\bhow\b.{0,30}\b(?:was|were|did)\b.{0,25}\b(?:the\s+)?budget\b.{0,30}\ballocat(?:ed|ion)\b", re.I),
        re.compile(r"\bhow\s+much\b.{0,50}\ballocat(?:ed|ion)\b", re.I),
        re.compile(r"\bwhich\s+(?:advertisement|ad)\b.{0,60}\b(?:select(?:ed)?|fund(?:ed)?|recommend(?:ed)?)\b", re.I),
        re.compile(r"\bwhich\s+(?:measured\s+)?metrics?\b.{0,70}\b(?:support(?:ed)?|back(?:ed)?|used)\b", re.I),
    ),
    Intent.CASE_INFORMATION: (
        re.compile(r"\b(?:what|which|tell\s+me|show\s+me|give\s+me)\b.{0,70}\b(?:budget|objective|campaign\s+brief|decision\s+date|as.of)\b", re.I),
        re.compile(r"\b(?:budget|objective)\s+(?:for|of)\s+(?:this\s+)?campaign\b", re.I),
        re.compile(r"\b(?:budget|objective)\b.{0,30}\bcase[\s_-]*\d+\b", re.I),
        re.compile(r"\bcase[\s_-]*\d+\b.{0,30}\b(?:budget|objective)\b", re.I),
        re.compile(r"\bcase[\s_-]*\d+\b.{0,70}\b(?:economics?|net\s+value|incentive|margin|revenue|profit)\b", re.I),
        re.compile(r"\b(?:economics?|net\s+value|incentive|margin|revenue|profit)\b.{0,70}\bcase[\s_-]*\d+\b", re.I),
    ),
}


_METHODS: Mapping[Intent, str] = {
    Intent.CASE_INFORMATION: "get_case_info",
    Intent.EXPLAIN_ALLOCATION: "explain_allocation",
    # The existing allocation explanation returns the cited source references
    # needed for generic evidence questions. It does not trigger recomputation.
    Intent.LOOKUP_EVIDENCE: "explain_allocation",
    Intent.EXPLAIN_UNALLOCATED: "explain_unallocated_budget",
    Intent.TECHNOLOGY_SUMMARY: "static_technology_summary",
    Intent.COMPARE_CAMPAIGNS: "compare_campaigns",
    Intent.COMPARE_ADS: "compare_ads",
    Intent.WHAT_IF_BUDGET: "what_if",
}


class IntentRouter:
    """Classify questions deterministically and invoke only fixed read methods."""

    def __init__(
        self,
        query_service: ReadOnlyQueryService,
        *,
        comparison_service: CampaignComparisonService | None = None,
        scenario_service: BudgetScenarioService | None = None,
    ):
        self.query_service = query_service
        self.comparison_service = comparison_service or CampaignComparisonService(query_service.dataset_dir)
        self.scenario_service = scenario_service or BudgetScenarioService(query_service)

    def close(self) -> None:
        self.comparison_service.close()

    @staticmethod
    def _case_ids(question: str) -> list[str]:
        # Normalize e.g. “case 036” to the repository's “case_36” convention.
        return list(dict.fromkeys(f"case_{int(value)}" for value in _CASE_ID.findall(question)))

    def classify(self, question: str) -> RoutingResult:
        """Return intent and validated routing requirements without querying data."""
        if not isinstance(question, str) or not question.strip():
            return RoutingResult(RouteStatus.CLARIFICATION, None, None, None, "Please enter a question.")
        normalized = question.strip()
        if len(normalized) > 2000 or _DANGEROUS.search(normalized):
            return RoutingResult(RouteStatus.UNSUPPORTED, None, None, None, "I can answer supported MarketMind questions, but cannot run SQL, code, or system commands.")
        matches = [intent for intent, patterns in _PATTERNS.items() if any(pattern.search(normalized) for pattern in patterns)]
        specialized = {Intent.WHAT_IF_BUDGET, Intent.COMPARE_CAMPAIGNS, Intent.COMPARE_ADS}
        if any(intent in specialized for intent in matches):
            matches = [intent for intent in matches if intent not in {Intent.CASE_INFORMATION, Intent.EXPLAIN_ALLOCATION}]
        if (
            Intent.EXPLAIN_ALLOCATION in matches
            and Intent.CASE_INFORMATION in matches
            and not re.search(r"\b(?:and|also)\b", normalized, re.I)
        ):
            # A direct allocation question can mention both "budget" and a
            # case ID, which also matches the general case-information rule.
            # Keep genuinely combined questions ambiguous for clarification.
            matches = [intent for intent in matches if intent is not Intent.CASE_INFORMATION]
        if Intent.EXPLAIN_UNALLOCATED in matches and not (
            Intent.CASE_INFORMATION in matches and re.search(r"\b(?:and|also)\b", normalized, re.I)
        ):
            # "not fully allocated" and "left over" belong to the remainder
            # explanation intent; do not also classify them as allocation choice.
            matches = [intent for intent in matches if intent not in {Intent.EXPLAIN_ALLOCATION, Intent.CASE_INFORMATION}]
        if not matches:
            return RoutingResult(RouteStatus.UNSUPPORTED, None, None, None, "That question is outside the supported read-only query topics.")
        if len(matches) > 1:
            names = ", ".join(intent.value for intent in matches)
            return RoutingResult(RouteStatus.CLARIFICATION, None, None, None, f"Please ask one question at a time; this could mean: {names}.")
        intent = matches[0]
        parameters: dict[str, Any] = {}
        case_ids = self._case_ids(normalized)
        campaign_ids = list(dict.fromkeys(_CAMPAIGN_ID.findall(normalized)))
        ad_ids = list(dict.fromkeys(_AD_ID.findall(normalized)))
        dates = list(dict.fromkeys(_ISO_DATE.findall(normalized)))
        objectives = self._extract_objectives(normalized)
        if len(objectives) > 1:
            return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please specify one objective for this question.")
        if len(case_ids) > 1:
            return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide one case ID per question.")
        if intent is not Intent.TECHNOLOGY_SUMMARY and not case_ids:
            if intent not in {Intent.COMPARE_CAMPAIGNS, Intent.COMPARE_ADS}:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please include a case ID, for example ‘case 36’.")
        case_id = case_ids[0] if case_ids else None
        if intent is Intent.COMPARE_CAMPAIGNS:
            if len(campaign_ids) < 2:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide at least two campaign IDs, such as campaign_02 and campaign_15.")
            if len(dates) != 1:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide one reporting cutoff date in YYYY-MM-DD format.")
            try:
                date.fromisoformat(dates[0])
            except ValueError:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide a valid reporting cutoff date.")
            if re.search(r"\brank\b", normalized, re.I) and not objectives:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Which supported objective should be used for ranking?")
            parameters = {"campaign_ids": campaign_ids, "as_of": dates[0], "objective": objectives[0] if objectives else None}
        elif intent is Intent.COMPARE_ADS:
            if len(campaign_ids) != 1 or len(ad_ids) < 2:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide one campaign ID and at least two ad IDs.")
            if len(dates) != 1:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide one reporting cutoff date in YYYY-MM-DD format.")
            try:
                date.fromisoformat(dates[0])
            except ValueError:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide a valid reporting cutoff date.")
            parameters = {"campaign_id": campaign_ids[0], "ad_ids": ad_ids, "as_of": dates[0], "objective": objectives[0] if objectives else None}
        elif intent is Intent.WHAT_IF_BUDGET:
            if len(case_ids) != 1:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide exactly one case ID for the scenario.")
            amount_matches = re.findall(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)", normalized)
            percent_matches = re.findall(r"(\d+(?:\.\d+)?)\s*%", normalized)
            if len(amount_matches) > 1 or len(percent_matches) > 1 or (amount_matches and percent_matches):
                return RoutingResult(RouteStatus.CLARIFICATION, intent, case_id, _METHODS[intent], "Please give one alternative total budget or one percentage change, not both.")
            budget = float(amount_matches[0].replace(",", "")) if amount_matches else None
            change = float(percent_matches[0]) if percent_matches else None
            if change is not None and re.search(r"\b(?:decrease|decreased|reduce|reduced|cut|lower|down)\b", normalized, re.I):
                change = -change
            if budget is None and change is None and not objectives:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, case_id, _METHODS[intent], "Please specify an alternative budget, a percentage change, or a supported objective.")
            if re.search(r"\b(?:objective|optimize\s+for|use\s+objective)\b", normalized, re.I) and not objectives:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, case_id, _METHODS[intent], "Specify cost_per_outcome, max_confirmed_outcomes, or net_value.")
            parameters = {"budget_usd": budget, "change_pct": change, "objective": objectives[0] if objectives else None}
        elif intent is Intent.CASE_INFORMATION:
            if len(case_ids) > 1:
                return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide one case ID per question.")
        elif len(case_ids) > 1:
            return RoutingResult(RouteStatus.CLARIFICATION, intent, None, _METHODS[intent], "Please provide one case ID per question.")
        return RoutingResult(RouteStatus.READY, intent, case_id, _METHODS[intent], "Question classified.", parameters=parameters or None)

    @staticmethod
    def _extract_objectives(question: str) -> list[str]:
        normalized = question.casefold().replace("-", "_")
        found = []
        terms = (
            ("cost_per_outcome", ("cost_per_outcome", "cost per outcome")),
            ("max_confirmed_outcomes", ("max_confirmed_outcomes", "max confirmed outcomes", "maximum confirmed outcomes")),
            ("net_value", ("net_value", "net value")),
        )
        for objective, phrases in terms:
            if any(phrase in normalized for phrase in phrases):
                found.append(objective)
        return found

    @staticmethod
    def _technology_summary() -> dict[str, Any]:
        return {
            "technologies": ["Python", "SQLite", "Pandas"],
            "web_framework": {"name": "Flask", "status": "planned; not part of this query service"},
            "calculations": {
                "click_through_rate": "clicks / impressions * 100",
                "cost_per_click": "observed spend / clicks",
                "conversion_rate": "confirmed qualifying outcomes / clicks * 100",
                "cost_per_qualifying_outcome": "observed spend / confirmed qualifying outcomes",
                "cost_per_thousand_impressions": "observed spend / impressions * 1000",
                "secondary_rate": "sum(numerator) / sum(denominator) * 100",
            },
            "evidence_policy": "Historical evidence is cutoff-aware; pending or unavailable values are not treated as zero. Historical performance ranks recommendations and is not a forecast.",
            "sources": ["code/README.md", "code/analytics.py", "code/optimizer.py"],
        }

    def route(self, question: str) -> RoutingResult:
        """Classify, validate required case parameters, and call an allowlisted method."""
        classified = self.classify(question)
        if classified.status is not RouteStatus.READY:
            return classified
        if classified.intent is Intent.TECHNOLOGY_SUMMARY:
            return RoutingResult(
                RouteStatus.READY, classified.intent, None, classified.query_method,
                "Technology and calculation summary.", self._technology_summary(),
            )
        case_id = classified.case_id
        parameters = dict(classified.parameters or {})
        try:
            if classified.intent is Intent.CASE_INFORMATION:
                data = self.query_service.get_case_info(case_id)
            elif classified.intent is Intent.EXPLAIN_ALLOCATION:
                data = self.query_service.explain_allocation(case_id)
            elif classified.intent is Intent.LOOKUP_EVIDENCE:
                allocation = self.query_service.explain_allocation(case_id)
                refs = allocation["evidence_references"]
                data = {"case_id": case_id, "evidence_references": refs}
            elif classified.intent is Intent.EXPLAIN_UNALLOCATED:
                data = self.query_service.explain_unallocated_budget(case_id)
            elif classified.intent is Intent.COMPARE_CAMPAIGNS:
                data = self.comparison_service.compare_campaigns(**parameters)
            elif classified.intent is Intent.COMPARE_ADS:
                data = self.comparison_service.compare_ads(**parameters)
            elif classified.intent is Intent.WHAT_IF_BUDGET:
                data = self.scenario_service.what_if(case_id, **parameters)
            else:  # Defensive exhaustiveness if a new enum value is introduced.
                return RoutingResult(RouteStatus.UNSUPPORTED, classified.intent, case_id, None, "That query route is not enabled.")
        except CaseNotFoundError:
            return RoutingResult(RouteStatus.INVALID_CASE, classified.intent, case_id, classified.query_method, "I could not find that case ID. Please check it and try again.")
        except EvidenceNotFoundError:
            return RoutingResult(RouteStatus.ERROR, classified.intent, case_id, classified.query_method, "The cited evidence is unavailable for this case.")
        except QueryServiceError:
            return RoutingResult(RouteStatus.ERROR, classified.intent, case_id, classified.query_method, "The requested case information could not be verified.")
        except (ComparisonServiceError, ScenarioInputError):
            return RoutingResult(RouteStatus.ERROR, classified.intent, case_id, classified.query_method, "The requested comparison or scenario parameters could not be verified.")
        return RoutingResult(RouteStatus.READY, classified.intent, case_id, classified.query_method, "Query completed.", data)
