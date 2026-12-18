"""Bounded provider invocation and deterministic tool-call authorization."""

from __future__ import annotations

from dataclasses import replace
import queue
import threading
import time
from typing import Any, Mapping

from ai_contracts import ErrorCategory, ProviderError, ProviderRequest, ProviderTurn, ToolCall, ToolResult
from provider_adapter import ProviderAdapter
from tool_registry import ToolCallBudget, ToolRegistry


def invoke_provider(provider: ProviderAdapter, request: ProviderRequest, *, budget: ToolCallBudget) -> ProviderTurn:
    """Enforce request timeout/output bounds and map adapter exceptions safely."""
    started = time.monotonic()
    result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    # Only provider-exposed tools should reduce the shared service-call budget.
    # A structured interpretation request has no tools, but must still leave
    # the one approved Python service call available.
    if request.tools:
        budget.restrict(request.max_tool_calls)
    remaining = budget.remaining_seconds()
    if remaining is None:
        return ProviderTurn(
            incomplete=True, incomplete_reason="request_budget_required",
            error=ProviderError(ErrorCategory.INVALID_REQUEST, "A shared request-scoped budget is required.", provider=provider.provider_name),
        )
    wait_seconds = min(request.timeout_seconds, remaining) if remaining is not None else request.timeout_seconds
    if wait_seconds <= 0:
        return ProviderTurn(
            incomplete=True, incomplete_reason="request_deadline_exceeded",
            error=ProviderError(ErrorCategory.TIMEOUT, "The user request deadline expired.", retryable=True, provider=provider.provider_name),
        )
    bounded_request = replace(request, timeout_seconds=wait_seconds)

    def worker() -> None:
        try:
            result_queue.put(("turn", provider.complete(bounded_request)))
        except Exception as exc:
            result_queue.put(("error", exc))

    # This bounds the caller wait. Concrete API adapters must also enforce the
    # reduced timeout in their HTTP client; Python cannot safely cancel a thread.
    threading.Thread(target=worker, name="marketmind-provider", daemon=True).start()
    try:
        kind, value = result_queue.get(timeout=wait_seconds)
        if kind == "error":
            if isinstance(value, TimeoutError):
                return ProviderTurn(
                    incomplete=True, incomplete_reason="provider_timeout",
                    latency_ms=(time.monotonic() - started) * 1000,
                    error=ProviderError(ErrorCategory.TIMEOUT, "The reasoning provider timed out.", retryable=True, provider=provider.provider_name),
                )
            return ProviderTurn(
                latency_ms=(time.monotonic() - started) * 1000,
                error=ProviderError(ErrorCategory.PROVIDER_UNAVAILABLE, "The reasoning provider could not complete the request.", retryable=True, provider=provider.provider_name),
            )
        turn = value
    except queue.Empty:
        return ProviderTurn(
            incomplete=True, incomplete_reason="provider_timeout",
            latency_ms=(time.monotonic() - started) * 1000,
            error=ProviderError(ErrorCategory.TIMEOUT, "The reasoning provider timed out.", retryable=True, provider=provider.provider_name),
        )
    if not isinstance(turn, ProviderTurn):
        return ProviderTurn(
            latency_ms=(time.monotonic() - started) * 1000,
            error=ProviderError(ErrorCategory.INTERNAL, "Provider adapter returned an invalid normalized response.", provider=provider.provider_name),
        )

    # With no tools exposed and a zero-call limit, preserve an unexpected
    # provider tool proposal so the owning layer can classify it as rejected.
    # It is never dispatched here. SemanticInterpreter rejects such proposals;
    # ConversationCoordinator returns tool_rejected for a final-answer attempt.
    # For requests that expose tools, retain the existing hard call-limit guard.
    no_tools_were_exposed = not request.tools and request.max_tool_calls == 0
    if len(turn.tool_calls) > request.max_tool_calls and not no_tools_were_exposed:
        return ProviderTurn(
            incomplete=True, incomplete_reason="tool_call_limit_exceeded", usage=turn.usage,
            latency_ms=turn.latency_ms if turn.latency_ms is not None else (time.monotonic() - started) * 1000,
            provider_request_id=turn.provider_request_id,
            error=ProviderError(ErrorCategory.TOOL_REJECTED, "Provider requested more tools than this request permits.", provider=provider.provider_name, request_id=turn.provider_request_id),
        )
    latency = turn.latency_ms if turn.latency_ms is not None else (time.monotonic() - started) * 1000
    if turn.text is not None and len(turn.text) > request.max_output_chars:
        return ProviderTurn(
            incomplete=True, incomplete_reason="output_limit_exceeded", usage=turn.usage,
            latency_ms=latency, provider_request_id=turn.provider_request_id,
            error=ProviderError(ErrorCategory.INCOMPLETE, "Provider response exceeded the configured output limit.", provider=provider.provider_name, request_id=turn.provider_request_id),
        )
    if turn.error and turn.error.category is ErrorCategory.REFUSAL:
        refused = True
    else:
        refused = turn.refused
    if turn.error and turn.error.category is ErrorCategory.INCOMPLETE:
        incomplete = True
    else:
        incomplete = turn.incomplete
    return ProviderTurn(
        text=turn.text, tool_calls=turn.tool_calls, refused=refused,
        incomplete=incomplete, incomplete_reason=turn.incomplete_reason,
        usage=turn.usage, latency_ms=latency,
        provider_request_id=turn.provider_request_id, error=turn.error,
    )


def _same_arguments(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    def same(a: Any, b: Any) -> bool:
        if isinstance(a, bool) or isinstance(b, bool):
            return isinstance(a, bool) and isinstance(b, bool) and a is b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            return set(a) == set(b) and all(same(a[key], b[key]) for key in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return type(a) is type(b) and a == b

    return isinstance(left, Mapping) and isinstance(right, Mapping) and same(left, right)


def dispatch_tool_calls(
    turn: ProviderTurn,
    request: ProviderRequest,
    registry: ToolRegistry,
    *,
    budget: ToolCallBudget,
    deterministic_tool_name: str | None = None,
    deterministic_arguments: Mapping[str, Any] | None = None,
) -> tuple[ToolResult, ...]:
    """Dispatch only declared tools and, when supplied, an exact router decision.

    A refusal, incomplete turn, or provider error never reaches a service. The
    deterministic router can lock both tool name and arguments for a request.
    """
    if turn.refused or turn.incomplete or turn.error is not None:
        return ()
    call_budget = budget
    call_budget.restrict(request.max_tool_calls)
    if call_budget.remaining_seconds() is None:
        return (ToolResult("request", "error", error_code="request_budget_required", error_message="Create one request-scoped budget and reuse it across all turns."),)
    if call_budget.remaining_seconds() == 0:
        return (ToolResult("request", "error", error_code="tool_timeout", error_message="The user request deadline expired."),)
    if deterministic_tool_name is None or deterministic_arguments is None:
        # No model-proposed tool can execute unless the deterministic router
        # supplied both the one permitted tool and its already-parsed args.
        return tuple(registry.execute(call, budget=call_budget, allowed_tool_names=frozenset()) for call in turn.tool_calls)
    declared = frozenset(tool.name for tool in request.tools)
    allowed = declared if deterministic_tool_name is None else declared & {deterministic_tool_name}
    results: list[ToolResult] = []
    for call in turn.tool_calls:
        if deterministic_tool_name is not None and (
            call.name != deterministic_tool_name
            or deterministic_arguments is None
            or not _same_arguments(call.arguments, deterministic_arguments)
        ):
            # Count and reject the proposal through the registry's same limit
            # path; it cannot reach a handler.
            results.append(registry.execute(call, budget=call_budget, allowed_tool_names=frozenset()))
        else:
            results.append(registry.execute(call, budget=call_budget, allowed_tool_names=allowed))
    if deterministic_tool_name is not None and not turn.tool_calls:
        results.append(ToolResult(
            name=deterministic_tool_name, status="error", error_code="required_tool_missing",
            error_message="The deterministic route requires a Python result before answering.",
        ))
    return tuple(results)

