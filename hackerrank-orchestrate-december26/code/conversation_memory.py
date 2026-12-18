
"""Bounded, session-isolated in-memory conversation context."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Mapping
import re


_ALLOWED_ENTITY_TYPES = {
    "case_id",
    "campaign_id",
    "ad_id",
}

_ENTITY_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


@dataclass(frozen=True)
class ConversationTurn:
    """One completed user/assistant exchange."""

    user_message: str
    assistant_message: str


@dataclass(frozen=True)
class SessionContext:
    """Read-only snapshot of a session's conversation context."""

    session_id: str
    history: tuple[ConversationTurn, ...]
    active_entities: Mapping[str, tuple[str, ...]]


class ConversationMemory:
    """Thread-safe, bounded in-memory storage for conversation sessions."""

    def __init__(
        self,
        max_turns: int = 8,
        max_sessions: int = 128,
        max_entities_per_type: int = 10,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")

        if max_entities_per_type < 1:
            raise ValueError("max_entities_per_type must be at least 1")

        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self.max_entities_per_type = max_entities_per_type

        self._sessions: OrderedDict[str, dict] = OrderedDict()
        self._lock = RLock()

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")

        if len(session_id) > 128:
            raise ValueError("session_id must not exceed 128 characters")

        return session_id.strip()

    @staticmethod
    def _validate_message(message: str, field_name: str) -> str:
        if not isinstance(message, str):
            raise TypeError(f"{field_name} must be a string")

        if not message.strip():
            raise ValueError(f"{field_name} must not be empty")

        return message.strip()

    @staticmethod
    def _normalize_entities(
        explicit_entities: Mapping[str, object] | None,
    ) -> dict[str, tuple[str, ...]]:
        if explicit_entities is None:
            return {}

        if not isinstance(explicit_entities, Mapping):
            raise TypeError("explicit_entities must be a mapping")

        normalized: dict[str, tuple[str, ...]] = {}

        for entity_type, raw_values in explicit_entities.items():
            if entity_type not in _ALLOWED_ENTITY_TYPES:
                raise ValueError(
                    f"Unsupported entity type: {entity_type}"
                )

            if isinstance(raw_values, str):
                values = [raw_values]
            elif isinstance(raw_values, (list, tuple, set)):
                values = sorted(raw_values) if isinstance(raw_values, set) else list(raw_values)
            elif isinstance(raw_values, (list, tuple)):
                values = list(raw_values)
            else:
                raise TypeError(
                    f"Values for {entity_type} must be strings "
                    "or a collection of strings"
                )

            clean_values: list[str] = []

            for value in values:
                if not isinstance(value, str):
                    raise TypeError(
                        f"Entity values for {entity_type} must be strings"
                    )

                value = value.strip()

                if not value or not _ENTITY_PATTERN.fullmatch(value):
                    raise ValueError(
                        f"Invalid entity value for {entity_type}: {value!r}"
                    )

                if value not in clean_values:
                    clean_values.append(value)

            if clean_values:
                normalized[entity_type] = tuple(clean_values)

        return normalized

    def _get_or_create_session(self, session_id: str) -> dict:
        session = self._sessions.get(session_id)

        if session is not None:
            self._sessions.move_to_end(session_id)
            return session

        session = {
            "history": [],
            "active_entities": {},
        }

        self._sessions[session_id] = session

        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

        return session

    def get_context(self, session_id: str) -> SessionContext:
        """Return a snapshot without exposing internal mutable state."""

        session_id = self._validate_session_id(session_id)

        with self._lock:
            session = self._get_or_create_session(session_id)

            history = tuple(session["history"])

            entities = {
                entity_type: tuple(values)
                for entity_type, values
                in session["active_entities"].items()
            }

            return SessionContext(
                session_id=session_id,
                history=history,
                active_entities=entities,
            )

    def record_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        explicit_entities: Mapping[str, object] | None = None,
    ) -> SessionContext:
        """Store one completed exchange and explicitly identified entities."""

        session_id = self._validate_session_id(session_id)
        user_message = self._validate_message(
            user_message, "user_message"
        )
        assistant_message = self._validate_message(
            assistant_message, "assistant_message"
        )

        new_entities = self._normalize_entities(explicit_entities)

        with self._lock:
            session = self._get_or_create_session(session_id)

            session["history"].append(
                ConversationTurn(
                    user_message=user_message,
                    assistant_message=assistant_message,
                )
            )

            session["history"] = session["history"][-self.max_turns:]

            active_entities = session["active_entities"]

            for entity_type, values in new_entities.items():
                existing = active_entities.get(entity_type, [])

                # Preserve distinct explicit identifiers so that
                # ambiguous follow-ups can be clarified later.
                merged = list(existing)

                for value in values:
                    if value in merged:
                        merged.remove(value)

                    merged.append(value)

                active_entities[entity_type] = merged[
                    -self.max_entities_per_type:
                ]

            self._sessions.move_to_end(session_id)

            return self.get_context(session_id)

    def reset_session(self, session_id: str) -> bool:
        """Delete one session. Returns True if it existed."""

        session_id = self._validate_session_id(session_id)

        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def clear_all(self) -> None:
        """Clear every in-memory session."""

        with self._lock:
            self._sessions.clear()

    def session_count(self) -> int:
        """Return the current number of stored sessions."""

        with self._lock:
            return len(self._sessions)
