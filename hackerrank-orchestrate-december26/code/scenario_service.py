"""Side-effect-free alternative-budget and objective scenarios."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import math
from typing import Any

from optimizer import BudgetOptimizer
from query_service import ReadOnlyQueryService
from request_understanding import understand_request


SUPPORTED_OBJECTIVES = {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}


class ScenarioInputError(ValueError):
    """Invalid alternative budget or objective request."""


class BudgetScenarioService:
    """Compare a saved plan with a fresh optimizer result without writing output."""

    def __init__(self, query_service: ReadOnlyQueryService, *, optimizer: BudgetOptimizer | None = None):
        self.query_service = query_service
        self.optimizer = optimizer or BudgetOptimizer()

    @staticmethod
    def _money(value: Any, *, field: str) -> float:
        if isinstance(value, bool):
            raise ScenarioInputError(f"{field} must be a finite nonnegative number")
        try:
            amount = Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ScenarioInputError(f"{field} must be a finite nonnegative number") from exc
        if not amount.is_finite() or amount < 0:
            raise ScenarioInputError(f"{field} must be a finite nonnegative number")
        return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def what_if(
        self,
        case_id: str,
        *,
        budget_usd: float | None = None,
        change_pct: float | None = None,
        objective: str | None = None,
    ) -> dict[str, Any]:
        """Run a hypothetical plan with all original request and evidence constraints."""
        if (budget_usd is None) == (change_pct is None) and objective is None:
            raise ScenarioInputError("Provide one alternative budget, one budget percentage, or an alternative objective")
        if budget_usd is not None and change_pct is not None:
            raise ScenarioInputError("Provide either budget_usd or change_pct, not both")
        if objective is not None and objective not in SUPPORTED_OBJECTIVES:
            raise ScenarioInputError(f"Unsupported objective: {objective!r}")
        request, saved = self.query_service._case(case_id)
        current_budget = self._money(request["budget_usd"], field="current budget")
        if budget_usd is not None:
            scenario_budget = self._money(budget_usd, field="budget_usd")
        elif change_pct is not None:
            if isinstance(change_pct, bool):
                raise ScenarioInputError("change_pct must be a finite percentage greater than or equal to -100")
            try:
                pct = Decimal(str(change_pct))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise ScenarioInputError("change_pct must be a finite percentage greater than or equal to -100") from exc
            if not pct.is_finite() or pct < Decimal("-100"):
                raise ScenarioInputError("change_pct must be a finite percentage greater than or equal to -100")
            scenario_budget = self._money(Decimal(str(current_budget)) * (Decimal("1") + pct / Decimal("100")), field="scenario budget")
        else:
            scenario_budget = current_budget
        target_objective = objective or str(request["objective"])
        hypothetical_request = dict(request)
        hypothetical_request["budget_usd"] = scenario_budget
        hypothetical_request["objective"] = target_objective
        evidence = self.query_service._evidence(request)
        brief = self.query_service.briefs.load_for_request(request)
        context = understand_request(
            request, brief.content,
            scopes=evidence["case_scopes"], ads=evidence["ads"], ad_limits=evidence["ad_limits"],
        )
        optimizer_inputs = {
            "scopes": evidence["case_scopes"],
            "ads": evidence["ads"],
            "deliveries": evidence["delivery_report"],
            "outcome_reports": evidence["outcome_reports"],
            "secondary_reports": evidence["secondary_reports"],
            "ad_limits": evidence["ad_limits"],
            "context": context,
        }
        result = self.optimizer.optimize(hypothetical_request, **optimizer_inputs)
        scenario_record = result.as_output_record()
        current_allocations = saved["allocations_json"]
        scenario_allocations = scenario_record["allocations_json"]
        current_allocated = round(sum(float(item["allocation_usd"]) for item in current_allocations), 2)
        scenario_allocated = round(sum(float(item["allocation_usd"]) for item in scenario_allocations), 2)
        return {
            "status": "scenario",
            "scenario_label": "Hypothetical deterministic allocation; not a forecast or guarantee of future performance.",
            "case_id": case_id,
            "current": {
                "objective": request["objective"], "budget_usd": current_budget,
                "allocations": current_allocations, "allocated_budget_usd": current_allocated,
                "unallocated_budget_usd": saved["unallocated_budget_usd"],
            },
            "hypothetical": {
                "objective": target_objective, "budget_usd": scenario_budget,
                "allocations": scenario_allocations, "allocated_budget_usd": scenario_allocated,
                "unallocated_budget_usd": scenario_record["unallocated_budget_usd"],
                "decision_metrics": scenario_record["decision_metrics_json"],
                "rationale": result.rationale(),
                "unallocated_reasons": list(result.unallocated_reasons),
            },
            "changes": {
                "budget_delta_usd": round(scenario_budget - current_budget, 2),
                "allocated_delta_usd": round(scenario_allocated - current_allocated, 2),
                "unallocated_delta_usd": round(float(scenario_record["unallocated_budget_usd"]) - float(saved["unallocated_budget_usd"]), 2),
            },
            "hard_constraints_preserved": True,
            "performance_forecast": None,
        }
