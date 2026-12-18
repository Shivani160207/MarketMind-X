
"""Conservative resolution of follow-up references from session context."""

from dataclasses import dataclass
import re
from typing import Mapping


_CASE_PATTERN = re.compile(
    r"\bcase[\s_-]*0*(\d+)\b",
    re.IGNORECASE,
)

_CASE_FOLLOWUP_PATTERN = re.compile(
    r"\b("
    r"it|its|"
    r"that case|this case|the case|same case|"
    r"what about it|what about its|"
    r"how about it|"
    r"that one|this one"
    r")\b",
    re.IGNORECASE,
)

_CASE_COMPARISON_PATTERN = re.compile(
    r"\b(compare|comparison|versus|vs\.?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ContextResolution:
    """Result of attempting to resolve conversational references."""

    resolved_entities: Mapping[str, str]
    clarification_required: bool
    clarification_question: str | None
    reason: str

    def as_dict(self) -> dict:
        return {
            "resolved_entities": dict(self.resolved_entities),
            "clarification_required": self.clarification_required,
            "clarification_question": self.clarification_question,
            "reason": self.reason,
        }


class ConversationContextResolver:
    """Resolve only references supported by explicit session context."""

    @staticmethod
    def _extract_case_ids(question: str) -> list[str]:
        matches = _CASE_PATTERN.findall(question)

        result = []

        for number in matches:
            case_id = f"case_{int(number)}"

            if case_id not in result:
                result.append(case_id)

        return result

    @staticmethod
    def _active_case_ids(
        active_entities: Mapping[str, object],
    ) -> list[str]:
        raw_values = active_entities.get("case_id", ())

        if isinstance(raw_values, str):
            values = [raw_values]
        elif isinstance(raw_values, (list, tuple)):
            values = list(raw_values)
        else:
            return []

        result = []

        for value in values:
            if not isinstance(value, str):
                continue

            match = re.fullmatch(
                r"case[\s_-]*0*(\d+)",
                value.strip(),
                re.IGNORECASE,
            )

            if match:
                case_id = f"case_{int(match.group(1))}"

                if case_id not in result:
                    result.append(case_id)

        return result

    def resolve(
        self,
        question: str,
        active_entities: Mapping[str, object] | None = None,
    ) -> ContextResolution:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        if active_entities is None:
            active_entities = {}

        if not isinstance(active_entities, Mapping):
            raise TypeError("active_entities must be a mapping")

        explicit_cases = self._extract_case_ids(question)

        # Explicit identifiers always take priority.
        if explicit_cases:
            if len(explicit_cases) == 1:
                return ContextResolution(
                    resolved_entities={"case_id": explicit_cases[0]},
                    clarification_required=False,
                    clarification_question=None,
                    reason="explicit_case_identifier",
                )

            return ContextResolution(
                resolved_entities={},
                clarification_required=True,
                clarification_question=(
                    "Which case should I use? Please specify one "
                    "case ID, or clarify whether you want a comparison."
                ),
                reason="multiple_explicit_cases",
            )

        # Do not attach context to unrelated questions.
        if not _CASE_FOLLOWUP_PATTERN.search(question):
            return ContextResolution(
                resolved_entities={},
                clarification_required=False,
                clarification_question=None,
                reason="no_case_reference_detected",
            )

        active_cases = self._active_case_ids(active_entities)

        if len(active_cases) == 1:
            return ContextResolution(
                resolved_entities={"case_id": active_cases[0]},
                clarification_required=False,
                clarification_question=None,
                reason="single_active_case",
            )

        if len(active_cases) > 1:
            return ContextResolution(
                resolved_entities={},
                clarification_required=True,
                clarification_question=(
                    "Which case are you referring to? "
                    "There is more than one case in our recent conversation."
                ),
                reason="ambiguous_active_cases",
            )

        return ContextResolution(
            resolved_entities={},
            clarification_required=True,
            clarification_question=(
                "Which case are you referring to? "
                "Please provide its case ID."
            ),
            reason="missing_case_context",
        )
