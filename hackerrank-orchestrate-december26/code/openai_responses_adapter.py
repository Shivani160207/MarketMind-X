"""OpenAI Responses API adapter; provider SDK objects stop at this boundary."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Mapping

from ai_contracts import (
    ErrorCategory, ProviderError, ProviderMessage, ProviderRequest,
    ProviderTurn, ProviderUsage, ToolCall,
)


DEFAULT_OPENAI_MODEL = "gpt-6.3-astra"  # Current official Python quickstart example.
_MAX_INPUT_ITEMS = 100


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _strict_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Convert the registry schema to Responses strict function-schema form."""
    result = dict(schema)
    properties = result.get("properties", {})
    if not isinstance(properties, Mapping):
        raise ValueError("tool parameters require an object properties map")
    original_required = set(result.get("required", ()))
    normalized: dict[str, Any] = {}
    for key, raw_property in properties.items():
        if not isinstance(raw_property, Mapping):
            raise ValueError("tool property schema must be an object")
        prop = dict(raw_property)
        if key not in original_required:
            prop_type = prop.get("type")
            if isinstance(prop_type, str):
                prop["type"] = [prop_type, "null"]
            enum = prop.get("enum")
            if isinstance(enum, list) and None not in enum:
                prop["enum"] = [*enum, None]
        normalized[key] = prop
    result["properties"] = normalized
    result["required"] = list(normalized)
    result["additionalProperties"] = False
    return result


def _request_input(messages: tuple[ProviderMessage, ...]) -> tuple[str | None, list[dict[str, Any]]]:
    instructions: list[str] = []
    input_items: list[dict[str, Any]] = []
    for message in messages:
        if message.role.value == "system":
            instructions.append(message.content)
        elif message.role.value == "tool" and message.tool_call_id:
            input_items.append({
                "type": "function_call_output",
                "call_id": message.tool_call_id,
                "output": message.content,
            })
        elif message.role.value == "tool":
            # Used only by the manual one-request smoke path, which prefetched
            # a deterministic Python result and gives the model no tools.
            input_items.append({
                "role": "user",
                "content": "Verified read-only Python result (JSON data):\n" + message.content,
            })
        else:
            input_items.append({"role": message.role.value, "content": message.content})
    if len(input_items) > _MAX_INPUT_ITEMS:
        raise ValueError("too many provider input items")
    return ("\n\n".join(instructions) if instructions else None), input_items


def _normalize_optional_nulls(name: str, arguments: dict[str, Any], request: ProviderRequest) -> dict[str, Any]:
    """Map strict-schema nulls for optional fields back to omitted arguments.

    OpenAI strict schemas require every property to be present. The registry's
    provider-neutral schemas represent optional properties by omission. This
    normalization removes only known optional properties whose value is null;
    required fields and unknown keys remain for deterministic rejection.
    """
    definition = next((item for item in request.tools if item.name == name), None)
    if definition is None:
        return arguments
    schema = definition.parameters
    properties = schema.get("properties", {})
    required = set(schema.get("required", ()))
    return {
        key: value for key, value in arguments.items()
        if not (key in properties and key not in required and value is None)
    }


class OpenAIResponsesAdapter:
    """Translate normalized provider contracts to and from the OpenAI SDK.

    The SDK is imported lazily. Tests can inject a small fake client and do not
    require the OpenAI package or credentials. Network retries are disabled;
    request timeouts are set from the remaining shared request deadline.
    """

    provider_name = "openai"

    def __init__(self, *, model: str | None = None, client: Any | None = None):
        self.model = (model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip()
        if not self.model or len(self.model) > 120:
            raise ValueError("OPENAI_MODEL must be a nonempty model identifier")
        self._injected_client = client
        self._sdk_client: Any | None = None

    def close(self) -> None:
        """Close the lazily created SDK client; injected test clients stay caller-owned."""
        client, self._sdk_client = self._sdk_client, None
        if client is not None:
            client.close()

    @staticmethod
    def _error(category: ErrorCategory, message: str, *, retryable: bool = False,
               request_id: str | None = None) -> ProviderTurn:
        return ProviderTurn(error=ProviderError(
            category, message, retryable=retryable, provider="openai", request_id=request_id,
        ))

    def _client(self, timeout_seconds: float) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise _AdapterConfigurationError("OPENAI_API_KEY is not configured.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise _AdapterConfigurationError("The OpenAI SDK is not installed; install code/requirements.txt.") from exc
        if self._sdk_client is None:
            self._sdk_client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)
        return self._sdk_client.with_options(timeout=timeout_seconds, max_retries=0)

    @staticmethod
    def _map_exception(exc: Exception) -> ProviderTurn:
        # Class-name normalization keeps the SDK dependency local and permits
        # testing without importing provider-specific exception classes.
        name = type(exc).__name__
        request_id = getattr(exc, "request_id", None)
        request_id = request_id if isinstance(request_id, str) else None
        if name in {"APITimeoutError", "TimeoutError"}:
            return OpenAIResponsesAdapter._error(ErrorCategory.TIMEOUT, "The OpenAI request timed out.", retryable=True, request_id=request_id)
        if name in {"RateLimitError"}:
            return OpenAIResponsesAdapter._error(ErrorCategory.RATE_LIMIT, "The OpenAI service rate limit was reached.", retryable=True, request_id=request_id)
        if name in {"AuthenticationError", "PermissionDeniedError"}:
            return OpenAIResponsesAdapter._error(ErrorCategory.AUTHENTICATION, "OpenAI authentication or permission was rejected.", request_id=request_id)
        if name in {"BadRequestError", "UnprocessableEntityError"}:
            return OpenAIResponsesAdapter._error(ErrorCategory.INVALID_REQUEST, "OpenAI rejected the request format.", request_id=request_id)
        if name in {"APIConnectionError", "InternalServerError"}:
            return OpenAIResponsesAdapter._error(ErrorCategory.PROVIDER_UNAVAILABLE, "OpenAI could not complete the request.", retryable=True, request_id=request_id)
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and status_code >= 500:
            return OpenAIResponsesAdapter._error(ErrorCategory.PROVIDER_UNAVAILABLE, "OpenAI could not complete the request.", retryable=True, request_id=request_id)
        if name.endswith("APIError") or name == "APIStatusError":
            return OpenAIResponsesAdapter._error(ErrorCategory.UNKNOWN, "OpenAI returned an API error.", request_id=request_id)
        return OpenAIResponsesAdapter._error(ErrorCategory.PROVIDER_UNAVAILABLE, "OpenAI could not complete the request.", retryable=True, request_id=request_id)

    def complete(self, request: ProviderRequest) -> ProviderTurn:
        if not isinstance(request, ProviderRequest):
            return self._error(ErrorCategory.INVALID_REQUEST, "A normalized ProviderRequest is required.")
        started = time.monotonic()
        try:
            instructions, input_items = _request_input(request.messages)
            client = self._client(request.timeout_seconds)
        except _AdapterConfigurationError as exc:
            return self._error(ErrorCategory.INVALID_REQUEST, str(exc))
        except (TypeError, ValueError):
            return self._error(ErrorCategory.INVALID_REQUEST, "The normalized request could not be translated.")
        except Exception:
            return self._error(ErrorCategory.INVALID_REQUEST, "The OpenAI client could not be configured.")

        tools: list[dict[str, Any]] = []
        for definition in request.tools:
            try:
                tools.append({
                    "type": "function", "name": definition.name,
                    "description": definition.description,
                    "parameters": _strict_schema(definition.parameters), "strict": True,
                })
            except (TypeError, ValueError):
                return self._error(ErrorCategory.INVALID_REQUEST, "A registered tool schema is invalid.")
        if len(tools) > 1:
            return self._error(ErrorCategory.INVALID_REQUEST, "Only the router-selected tool may be exposed.")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "max_output_tokens": max(256, min(4096, request.max_output_chars // 3)),
            "parallel_tool_calls": False,
            "timeout": request.timeout_seconds,
        }
        
        if instructions:
            kwargs["instructions"] = instructions

        if request.response_schema is not None:
            try:
                kwargs["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": "marketmind_structured_response",
                        "strict": True,
                        "schema": _strict_schema(request.response_schema),
                    }
                }
            except (TypeError, ValueError):
                return self._error(
                    ErrorCategory.INVALID_REQUEST,
                    "The structured response schema is invalid.",
                )

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = {
                "type": "function",
                "name": tools[0]["name"],
            }

        if request.continuation_id:
            kwargs["previous_response_id"] = request.continuation_id

        try:
            response = client.responses.create(**kwargs)
        except Exception as exc:  # Never return provider exception text or secrets.
            turn = self._map_exception(exc)
            return ProviderTurn(
                error=turn.error,
                latency_ms=(time.monotonic() - started) * 1000,
            )

        response_id = _field(response, "id")
        response_id = response_id if isinstance(response_id, str) else None
        usage_obj = _field(response, "usage")
        usage = ProviderUsage(
            input_tokens=_field(usage_obj, "input_tokens"),
            output_tokens=_field(usage_obj, "output_tokens"),
            total_tokens=_field(usage_obj, "total_tokens"),
            cached_input_tokens=_field(_field(usage_obj, "input_tokens_details"), "cached_tokens"),
            reasoning_tokens=_field(_field(usage_obj, "output_tokens_details"), "reasoning_tokens"),
        )
        try:
            output = _field(response, "output", ())
            if not isinstance(output, (tuple, list)):
                raise ValueError("response output must be a sequence")
            calls: list[ToolCall] = []
            texts: list[str] = []
            refused = False
            for item in output:
                item_type = _field(item, "type")
                if item_type == "function_call":
                    call_id, name, raw_args = _field(item, "call_id"), _field(item, "name"), _field(item, "arguments")
                    if not all(isinstance(value, str) and value for value in (call_id, name, raw_args)):
                        raise ValueError("invalid function call response")
                    args = json.loads(raw_args)
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be an object")
                    calls.append(ToolCall(call_id, name, _normalize_optional_nulls(name, args, request)))
                elif item_type == "message":
                    content = _field(item, "content", ())
                    if not isinstance(content, (tuple, list)):
                        raise ValueError("message content must be a sequence")
                    for block in content:
                        block_type = _field(block, "type")
                        if block_type == "output_text":
                            value = _field(block, "text")
                            if isinstance(value, str):
                                texts.append(value)
                        elif block_type == "refusal":
                            refused = True
                            value = _field(block, "refusal") or _field(block, "text")
                            if isinstance(value, str):
                                texts.append(value)
            status = _field(response, "status")
            if status not in {"completed", "incomplete", "failed", "queued", "in_progress", "cancelled"}:
                raise ValueError("unknown response status")
            incomplete = status == "incomplete"
            reason = _field(_field(response, "incomplete_details"), "reason")
            if status == "failed":
                return ProviderTurn(
                    usage=usage, latency_ms=(time.monotonic() - started) * 1000,
                    provider_request_id=response_id,
                    error=ProviderError(ErrorCategory.UNKNOWN, "OpenAI returned a failed response.", provider="openai", request_id=response_id),
                )
            if status in {"queued", "in_progress", "cancelled"}:
                return ProviderTurn(
                    incomplete=True, incomplete_reason=str(status), usage=usage,
                    latency_ms=(time.monotonic() - started) * 1000,
                    provider_request_id=response_id,
                )
            text = "\n".join(texts) or None
            convenience_text = _field(response, "output_text")
            if text is None and isinstance(convenience_text, str):
                text = convenience_text
            if text is not None and len(text) > request.max_output_chars:
                return ProviderTurn(
                    incomplete=True, incomplete_reason="output_limit_exceeded", usage=usage,
                    latency_ms=(time.monotonic() - started) * 1000, provider_request_id=response_id,
                    error=ProviderError(ErrorCategory.INCOMPLETE, "OpenAI response exceeded the configured output limit.", provider="openai", request_id=response_id),
                )
            return ProviderTurn(
                text=text, tool_calls=tuple(calls), refused=refused,
                incomplete=incomplete, incomplete_reason=reason if isinstance(reason, str) else None,
                usage=usage, latency_ms=(time.monotonic() - started) * 1000,
                provider_request_id=response_id,
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            return ProviderTurn(
                latency_ms=(time.monotonic() - started) * 1000,
                provider_request_id=response_id,
                error=ProviderError(ErrorCategory.INVALID_REQUEST, "OpenAI returned an invalid response structure.", provider="openai", request_id=response_id),
            )


class _AdapterConfigurationError(RuntimeError):
    pass
