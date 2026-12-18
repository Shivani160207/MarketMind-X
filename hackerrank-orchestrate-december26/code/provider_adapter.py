"""Provider adapter protocol and offline mock implementation.

Future OpenAIResponsesAdapter and GeminiInteractionsAdapter classes should
translate only to/from ai_contracts and return function-call proposals. They
must not execute local functions; provider-specific SDK objects stay here.
"""

from __future__ import annotations

from collections import deque
from typing import Protocol, runtime_checkable

from ai_contracts import ProviderRequest, ProviderTurn


@runtime_checkable
class ProviderAdapter(Protocol):
    """Common interface implemented by future API-specific adapters."""

    provider_name: str

    def complete(self, request: ProviderRequest) -> ProviderTurn:
        """Return one normalized turn; never execute a local tool itself."""


class MockProvider:
    """Offline test provider that returns supplied turns and records requests."""

    provider_name = "mock"

    def __init__(self, turns: list[ProviderTurn] | tuple[ProviderTurn, ...] = ()) -> None:
        self._turns = deque(turns)
        self.requests: list[ProviderRequest] = []

    def queue(self, turn: ProviderTurn) -> None:
        self._turns.append(turn)

    def complete(self, request: ProviderRequest) -> ProviderTurn:
        self.requests.append(request)
        if not self._turns:
            raise RuntimeError("MockProvider has no queued response")
        turn = self._turns.popleft()
        if turn.provider_request_id is None:
            return ProviderTurn(
                text=turn.text, tool_calls=turn.tool_calls, refused=turn.refused,
                incomplete=turn.incomplete, incomplete_reason=turn.incomplete_reason,
                usage=turn.usage, latency_ms=turn.latency_ms,
                provider_request_id=f"mock-{len(self.requests)}", error=turn.error,
            )
        return turn

