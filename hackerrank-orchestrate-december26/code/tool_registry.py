"""Fixed, validated, read-only tools for provider-independent dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from datetime import date
import multiprocessing
import json
import math
import re
import threading
import time
from typing import Any, Callable, Mapping

from ai_contracts import ToolCall, ToolDefinition, ToolResult
from comparison_service import CampaignComparisonService
from data_foundation import DATABASE_FILES
from query_service import ReadOnlyQueryService
from scenario_service import BudgetScenarioService


class ToolArgumentError(ValueError):
    """Tool arguments do not conform to the registered schema."""


@dataclass
class ToolCallBudget:
    """Request-scoped call count, duplicate guard, and absolute deadline.

    Construct once at user-request ingress and pass the same object through
    every provider turn and tool dispatch. It is deliberately not recreated
    inside dispatch helpers.
    """

    max_calls: int = 3
    consumed: int = 0
    deadline_monotonic: float | None = None
    _signatures: set[str] = dataclass_field(default_factory=set, repr=False)
    _lock: threading.Lock = dataclass_field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.max_calls, bool) or not isinstance(self.max_calls, int) or not 0 <= self.max_calls <= 10:
            raise ValueError("max_calls must be between 0 and 10")
        if isinstance(self.consumed, bool) or not isinstance(self.consumed, int) or self.consumed < 0:
            raise ValueError("consumed must be a nonnegative integer")
        if self.deadline_monotonic is not None and (isinstance(self.deadline_monotonic, bool) or not isinstance(self.deadline_monotonic, (int, float)) or not math.isfinite(self.deadline_monotonic)):
            raise ValueError("deadline_monotonic must be finite or None")

    @classmethod
    def for_request(cls, *, max_calls: int, timeout_seconds: float) -> "ToolCallBudget":
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 60:
            raise ValueError("timeout_seconds must be in (0, 60]")
        return cls(max_calls=max_calls, deadline_monotonic=time.monotonic() + timeout_seconds)

    def restrict(self, maximum: int) -> None:
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 0 <= maximum <= 10:
            raise ValueError("maximum tool calls must be between 0 and 10")
        with self._lock:
            self.max_calls = min(self.max_calls, maximum)

    def remaining_seconds(self) -> float | None:
        if self.deadline_monotonic is None:
            return None
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def claim(self, call: ToolCall) -> str | None:
        try:
            signature = json.dumps(
                [call.name, call.arguments], sort_keys=True, separators=(",", ":"), allow_nan=False,
            )
        except (TypeError, ValueError, OverflowError):
            signature = f"{call.name}:{call.call_id}"
        with self._lock:
            if self.consumed >= self.max_calls:
                return "tool_limit_exceeded"
            self.consumed += 1
            if signature in self._signatures:
                return "duplicate_tool_call"
            self._signatures.add(signature)
            return None


_CASE_ID = re.compile(r"^case_[1-9][0-9]{0,2}$")
_CAMPAIGN_ID = re.compile(r"^campaign_[A-Za-z0-9_-]{1,40}$")
_AD_ID = re.compile(r"^ad_[A-Za-z0-9_-]{1,40}$")
_OBJECTIVES = {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
_COMMON_SCHEMA = {"type": "object", "additionalProperties": False}


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> ToolDefinition:
    return ToolDefinition(name, description, {**_COMMON_SCHEMA, "properties": properties, "required": required})


_CASE_PROPERTY = {"type": "string", "pattern": r"^case_[1-9][0-9]{0,2}$"}
_CAMPAIGN_PROPERTY = {"type": "string", "pattern": r"^campaign_[A-Za-z0-9_-]{1,40}$"}
_AD_PROPERTY = {"type": "string", "pattern": r"^ad_[A-Za-z0-9_-]{1,40}$"}
_DATE_PROPERTY = {"type": "string", "format": "date"}
_OBJECTIVE_PROPERTY = {"type": "string", "enum": sorted(_OBJECTIVES)}
_BUDGET_PROPERTY = {"type": "number", "minimum": 0}


_DEFINITIONS = (
    _schema("get_case_info", "Return one validated request, its campaign brief, objective, budget, constraints, and preferences.", {"case_id": _CASE_PROPERTY}, ["case_id"]),
    _schema("explain_allocation", "Explain the saved allocation for one case with its verified ads, scopes, metrics, and evidence references.", {"case_id": _CASE_PROPERTY}, ["case_id"]),
    _schema("explain_unallocated_budget", "Explain the saved unallocated amount and candidate exclusion reasons for one case.", {"case_id": _CASE_PROPERTY}, ["case_id"]),
    _schema("compare_campaigns", "Compare campaign evidence at one cutoff. Ranking is withheld when the evidence is not comparable.", {
        "campaign_ids": {"type": "array", "items": _CAMPAIGN_PROPERTY, "minItems": 2, "maxItems": 10},
        "as_of": _DATE_PROPERTY, "objective": _OBJECTIVE_PROPERTY,
    }, ["campaign_ids", "as_of"]),
    _schema("compare_ads", "Compare advertisement evidence within one campaign at one cutoff.", {
        "campaign_id": _CAMPAIGN_PROPERTY,
        "ad_ids": {"type": "array", "items": _AD_PROPERTY, "minItems": 2, "maxItems": 20},
        "as_of": _DATE_PROPERTY, "objective": _OBJECTIVE_PROPERTY,
    }, ["campaign_id", "ad_ids", "as_of"]),
    _schema("what_if", "Run a hypothetical case budget or objective scenario using the existing constrained optimizer.", {
        "case_id": _CASE_PROPERTY, "budget_usd": _BUDGET_PROPERTY,
        "change_pct": {"type": "number", "minimum": -100, "maximum": 100000},
        "objective": _OBJECTIVE_PROPERTY,
    }, ["case_id"]),
)


def _validate_case_id(value: Any) -> str:
    if not isinstance(value, str) or not _CASE_ID.fullmatch(value) or int(value.split("_", 1)[1]) > 500:
        raise ToolArgumentError("case_id must use the form case_1 through case_500")
    return value


def _validate_id(value: Any, pattern: re.Pattern[str], field: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ToolArgumentError(f"{field} has an invalid identifier format")
    return value


def _validate_date(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ToolArgumentError("as_of must be a YYYY-MM-DD date")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ToolArgumentError("as_of must be a valid YYYY-MM-DD date") from exc


def _validate_number(value: Any, field: str, *, minimum: float, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolArgumentError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        raise ToolArgumentError(f"{field} is outside its allowed range")
    return number


def _isolated_tool_worker(send_connection: Any, mode: str, service_payload: Any,
                          tool_name: str, args: Mapping[str, Any], timeout_seconds: float,
                          max_result_bytes: int) -> None:
    """Execute a fixed tool in a disposable process and send JSON only.

    Production workers reconstruct the read-only services from a dataset path,
    so SQLite handles and locks are never shared with the caller. Test doubles
    may be passed as picklable service objects. The worker has no model-selected
    import path or callable dispatch.
    """
    query = comparison = None
    try:
        if mode == "repository":
            dataset_dir = service_payload
            query = ReadOnlyQueryService(dataset_dir)
            comparison = CampaignComparisonService(dataset_dir)
            scenario = BudgetScenarioService(query)
        elif mode == "fixtures":
            query, comparison, scenario = service_payload
        else:
            raise ValueError("invalid worker mode")

        handlers = {
            "get_case_info": lambda: query.get_case_info(args["case_id"]),
            "explain_allocation": lambda: query.explain_allocation(args["case_id"]),
            "explain_unallocated_budget": lambda: query.explain_unallocated_budget(args["case_id"]),
            "compare_campaigns": lambda: comparison.compare_campaigns(
                args["campaign_ids"], as_of=args["as_of"], objective=args.get("objective")),
            "compare_ads": lambda: comparison.compare_ads(
                args["campaign_id"], args["ad_ids"], as_of=args["as_of"], objective=args.get("objective")),
            "what_if": lambda: scenario.what_if(
                args["case_id"], budget_usd=args.get("budget_usd"),
                change_pct=args.get("change_pct"), objective=args.get("objective")),
        }
        if tool_name not in handlers:
            raise ValueError("unknown tool")

        # SQLite interruption complements process isolation; the process boundary
        # is what bounds slow non-SQL Python handlers.
        deadline = time.monotonic() + timeout_seconds
        managers = []
        if isinstance(query, ReadOnlyQueryService):
            managers.append(query.databases)
        if isinstance(comparison, CampaignComparisonService):
            managers.append(comparison.repository.databases)
        for manager in managers:
            for database in DATABASE_FILES:
                connection = manager.get_connection(database)
                connection.set_progress_handler(lambda end=deadline: int(time.monotonic() >= end), 1000)

        data = handlers[tool_name]()
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > max_result_bytes:
            send_connection.send_bytes(json.dumps({"ok": False, "error": "result_too_large"}).encode("utf-8"))
        else:
            send_connection.send_bytes(json.dumps({"ok": True, "data": data}, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"))
    except Exception:
        try:
            send_connection.send_bytes(b'{"ok":false,"error":"service_error"}')
        except (BrokenPipeError, OSError):
            pass
    finally:
        if comparison is not None and hasattr(comparison, "close"):
            try:
                comparison.close()
            except Exception:
                pass
        if query is not None and hasattr(query, "close"):
            try:
                query.close()
            except Exception:
                pass
        send_connection.close()


class ToolRegistry:
    """Dispatch only six fixed service methods; no SQL or dynamic lookup exists."""

    def __init__(
        self,
        query_service: ReadOnlyQueryService,
        comparison_service: CampaignComparisonService,
        scenario_service: BudgetScenarioService,
        *,
        tool_timeout_seconds: float = 5.0,
        max_result_bytes: int = 32_000,
        max_argument_bytes: int = 8_000,
    ) -> None:
        if not 0 < tool_timeout_seconds <= 30:
            raise ValueError("tool_timeout_seconds must be in (0, 30]")
        if max_result_bytes < 256 or max_argument_bytes < 128:
            raise ValueError("tool payload limits are too small")
        self._timeout = tool_timeout_seconds
        self._max_result_bytes = max_result_bytes
        self._max_argument_bytes = max_argument_bytes
        self._query = query_service
        self._comparison = comparison_service
        self._scenario = scenario_service
        self._execution_lock = threading.Lock()
        if isinstance(query_service, ReadOnlyQueryService) and isinstance(comparison_service, CampaignComparisonService) and isinstance(scenario_service, BudgetScenarioService):
            self._worker_mode = "repository"
            self._worker_services = str(query_service.dataset_dir)
        else:
            self._worker_mode = "fixtures"
            self._worker_services = (query_service, comparison_service, scenario_service)
        # Explicit name-to-wrapper table. This is intentionally not getattr-based.
        self._handlers: Mapping[str, Callable[[Mapping[str, Any]], Any]] = {
            "get_case_info": self._get_case_info,
            "explain_allocation": self._explain_allocation,
            "explain_unallocated_budget": self._explain_unallocated,
            "compare_campaigns": self._compare_campaigns,
            "compare_ads": self._compare_ads,
            "what_if": self._what_if,
        }
        self._definitions = {item.name: item for item in _DEFINITIONS}

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(self._definitions.values())

    def definition(self, name: str) -> ToolDefinition | None:
        return self._definitions.get(name)

    @staticmethod
    def _require_keys(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        schemas = {item.name: item.parameters for item in _DEFINITIONS}
        schema = schemas[name]
        allowed = set(schema["properties"])
        required = set(schema["required"])
        extra, missing = set(args) - allowed, required - set(args)
        if extra:
            raise ToolArgumentError(f"Unexpected argument(s): {', '.join(sorted(extra))}")
        if missing:
            raise ToolArgumentError(f"Missing required argument(s): {', '.join(sorted(missing))}")
        return dict(args)

    def _validate(self, name: str, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise ToolArgumentError("arguments must be a JSON object")
        try:
            encoded = json.dumps(raw, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ToolArgumentError("arguments must contain JSON-compatible values") from exc
        if len(encoded) > self._max_argument_bytes:
            raise ToolArgumentError("arguments exceed the configured size limit")
        args = self._require_keys(name, raw)
        if name in {"get_case_info", "explain_allocation", "explain_unallocated_budget", "what_if"}:
            args["case_id"] = _validate_case_id(args["case_id"])
        if name == "compare_campaigns":
            ids = args["campaign_ids"]
            if not isinstance(ids, list) or not 2 <= len(ids) <= 10:
                raise ToolArgumentError("campaign_ids must contain 2 to 10 IDs")
            args["campaign_ids"] = [_validate_id(item, _CAMPAIGN_ID, "campaign_id") for item in ids]
            if len(set(args["campaign_ids"])) != len(args["campaign_ids"]):
                raise ToolArgumentError("campaign_ids must be unique")
            args["as_of"] = _validate_date(args["as_of"])
        elif name == "compare_ads":
            args["campaign_id"] = _validate_id(args["campaign_id"], _CAMPAIGN_ID, "campaign_id")
            ids = args["ad_ids"]
            if not isinstance(ids, list) or not 2 <= len(ids) <= 20:
                raise ToolArgumentError("ad_ids must contain 2 to 20 IDs")
            args["ad_ids"] = [_validate_id(item, _AD_ID, "ad_id") for item in ids]
            if len(set(args["ad_ids"])) != len(args["ad_ids"]):
                raise ToolArgumentError("ad_ids must be unique")
            args["as_of"] = _validate_date(args["as_of"])
        if "objective" in args:
            if not isinstance(args["objective"], str) or args["objective"] not in _OBJECTIVES:
                raise ToolArgumentError("objective is unsupported")
        if name == "what_if":
            has_budget, has_change = "budget_usd" in args, "change_pct" in args
            if has_budget and has_change:
                raise ToolArgumentError("Specify budget_usd or change_pct, not both")
            if not has_budget and not has_change and "objective" not in args:
                raise ToolArgumentError("Specify a budget, percentage change, or objective")
            if has_budget:
                args["budget_usd"] = _validate_number(args["budget_usd"], "budget_usd", minimum=0)
            if has_change:
                args["change_pct"] = _validate_number(args["change_pct"], "change_pct", minimum=-100, maximum=100000)
        return args

    def _get_case_info(self, args: Mapping[str, Any]) -> Any:
        return self._query.get_case_info(args["case_id"])

    def _explain_allocation(self, args: Mapping[str, Any]) -> Any:
        return self._query.explain_allocation(args["case_id"])

    def _explain_unallocated(self, args: Mapping[str, Any]) -> Any:
        return self._query.explain_unallocated_budget(args["case_id"])

    def _compare_campaigns(self, args: Mapping[str, Any]) -> Any:
        return self._comparison.compare_campaigns(args["campaign_ids"], as_of=args["as_of"], objective=args.get("objective"))

    def _compare_ads(self, args: Mapping[str, Any]) -> Any:
        return self._comparison.compare_ads(args["campaign_id"], args["ad_ids"], as_of=args["as_of"], objective=args.get("objective"))

    def _what_if(self, args: Mapping[str, Any]) -> Any:
        return self._scenario.what_if(
            args["case_id"], budget_usd=args.get("budget_usd"),
            change_pct=args.get("change_pct"), objective=args.get("objective"),
        )

    def _database_managers(self) -> tuple[Any, ...]:
        managers = []
        if isinstance(self._query, ReadOnlyQueryService):
            managers.append(self._query.databases)
        if isinstance(self._comparison, CampaignComparisonService):
            managers.append(self._comparison.repository.databases)
        return tuple({id(manager): manager for manager in managers}.values())

    def execute(
        self,
        call: ToolCall,
        *,
        budget: ToolCallBudget,
        allowed_tool_names: frozenset[str] | set[str] | None = None,
    ) -> ToolResult:
        """Validate and run one call; callers share budget across the request."""
        started = time.monotonic()
        if budget.remaining_seconds() is None:
            return ToolResult("request", "error", error_code="request_budget_required", error_message="Create one request-scoped budget at request ingress and reuse it across turns.")
        claim_error = budget.claim(call)
        if claim_error == "tool_limit_exceeded":
            return ToolResult(call.name, "error", error_code=claim_error, error_message="Tool-call limit reached.")
        if claim_error == "duplicate_tool_call":
            return ToolResult(call.name, "error", error_code=claim_error, error_message="This identical tool call was already attempted for the request.")
        if call.name not in self._handlers or (allowed_tool_names is not None and call.name not in allowed_tool_names):
            return ToolResult(call.name, "error", error_code="tool_not_allowed", error_message="This tool is not allowed for the current request.")
        try:
            args = self._validate(call.name, call.arguments)
        except ToolArgumentError as exc:
            return ToolResult(call.name, "error", error_code="invalid_arguments", error_message=str(exc))

        deadline = min(started + self._timeout, budget.deadline_monotonic or float("inf"))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ToolResult(call.name, "error", error_code="tool_timeout", error_message="The request execution deadline has expired.", elapsed_ms=(time.monotonic() - started) * 1000)
        if not self._execution_lock.acquire(timeout=remaining):
            return ToolResult(call.name, "error", error_code="tool_timeout", error_message="The read-only query timed out.", elapsed_ms=(time.monotonic() - started) * 1000)
        process = None
        receive_connection = send_connection = None
        try:
            context = multiprocessing.get_context("spawn")
            receive_connection, send_connection = context.Pipe(duplex=False)
            worker_timeout = max(0.001, deadline - time.monotonic())
            process = context.Process(
                target=_isolated_tool_worker,
                args=(send_connection, self._worker_mode, self._worker_services,
                      call.name, args, worker_timeout, self._max_result_bytes),
                name="marketmind-readonly-tool",
            )
            process.daemon = True
            process.start()
            send_connection.close()
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not receive_connection.poll(remaining):
                return ToolResult(call.name, "error", error_code="tool_timeout", error_message="The request execution deadline expired; isolated read-only work was stopped.", elapsed_ms=(time.monotonic() - started) * 1000)
            try:
                payload = json.loads(receive_connection.recv_bytes(self._max_result_bytes + 4096).decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return ToolResult(call.name, "error", error_code="service_error", error_message="The isolated read-only service returned an invalid response.", elapsed_ms=(time.monotonic() - started) * 1000)
            if not payload.get("ok"):
                code = payload.get("error")
                return ToolResult(call.name, "error", error_code=code if code in {"result_too_large"} else "service_error",
                                  error_message="The verified result exceeds the configured response limit." if code == "result_too_large" else "The read-only service could not complete this query.", elapsed_ms=(time.monotonic() - started) * 1000)
            data = payload["data"]
        except Exception:
            return ToolResult(call.name, "error", error_code="service_error", error_message="The isolated read-only service could not complete this query.", elapsed_ms=(time.monotonic() - started) * 1000)
        finally:
            if send_connection is not None:
                send_connection.close()
            if receive_connection is not None:
                receive_connection.close()
            if process is not None:
                process.join(timeout=0.05)
                if process.is_alive():
                    # The worker owns only its own read-only service objects and
                    # SQLite handles, so terminating this isolated process does
                    # not strand parent locks or interrupt shared work.
                    process.terminate()
                    process.join(timeout=0.5)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=0.5)
            self._execution_lock.release()
        if time.monotonic() >= deadline:
            return ToolResult(call.name, "error", error_code="tool_timeout", error_message="The request execution deadline expired.", elapsed_ms=(time.monotonic() - started) * 1000)
        try:
            encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError, OverflowError):
            return ToolResult(call.name, "error", error_code="invalid_service_result", error_message="The service returned an invalid result.", elapsed_ms=(time.monotonic() - started) * 1000)
        if len(encoded) > self._max_result_bytes:
            return ToolResult(call.name, "error", error_code="result_too_large", error_message="The verified result exceeds the configured response limit.", elapsed_ms=(time.monotonic() - started) * 1000, output_bytes=len(encoded))
        return ToolResult(call.name, "ok", data=data, elapsed_ms=(time.monotonic() - started) * 1000, output_bytes=len(encoded))

