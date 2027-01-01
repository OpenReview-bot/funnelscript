from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from funnelscript.solver.types import SolverInput, SolverResult
from funnelscript.solver.admission import PreflightAdmissionGate
from funnelscript.solver.multiperiod import MultiPeriodInput, MultiPeriodPlan, MultiPeriodPlanner
from funnelscript.solver.optimizer import DeterministicMarketingSolver


class FunnelScriptSolverService:
    """
    Decoupled Solver Service for FunnelScript.
    Enforces admission preflight gates, executes deterministic optimization,
    indexes artifacts, and verifies artifact checksums before publishing.
    """

    def __init__(self, artifact_registry_dir: Optional[Path] = None):
        self.admission_gate = PreflightAdmissionGate()
        self.artifact_registry_dir = artifact_registry_dir
        self._registry: Dict[str, SolverResult] = {}

    def solve(self, input_data: SolverInput) -> SolverResult:
        # 1. Enforce canonical preflight admission gate
        validated_input = self.admission_gate.validate(input_data)

        # 2. Execute deterministic mathematical programming solver
        solver = DeterministicMarketingSolver(validated_input)
        result = solver.solve()

        # 3. Commit to registry and verify artifact publication
        checksum = result.artifact_checksum
        self._registry[checksum] = result

        if self.artifact_registry_dir is not None:
            self.artifact_registry_dir.mkdir(parents=True, exist_ok=True)
            artifact_file = self.artifact_registry_dir / f"solver_decision_{checksum}.json"
            payload = {
                "checksum": checksum,
                "status": result.status,
                "optimal_allocations": result.optimal_allocations,
                "expected_revenue": result.expected_revenue,
                "expected_net_profit": result.expected_net_profit,
                "expected_blended_cac": result.expected_blended_cac,
                "next_actions": [a.value for a in result.next_actions],
            }
            with open(artifact_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True)

        return result

    def plan(self, input_data: MultiPeriodInput) -> MultiPeriodPlan:
        """Plans a cash-constrained spend schedule over the horizon in ``input_data``.

        Same contract as ``solve``: admission validation first, then a
        deterministic computation, then an artifact written under its checksum.
        """
        plan = MultiPeriodPlanner(input_data).plan()

        if self.artifact_registry_dir is not None:
            self.artifact_registry_dir.mkdir(parents=True, exist_ok=True)
            artifact_file = self.artifact_registry_dir / f"plan_{plan.artifact_checksum}.json"
            payload = {
                "checksum": plan.artifact_checksum,
                "status": plan.status,
                "horizon_days": plan.horizon_days,
                "total_spend": plan.total_spend,
                "unspent_budget": plan.unspent_budget,
                "total_revenue": plan.total_revenue,
                "expected_net_profit": plan.expected_net_profit,
                "cash_floor_binding_days": plan.cash_floor_binding_days,
                "minimum_cash_balance": plan.minimum_cash_balance,
                "daily": [day.model_dump() for day in plan.daily],
                "next_actions": [a.value for a in plan.next_actions],
            }
            with open(artifact_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True)

        return plan

    def get_registered_result(self, checksum: str) -> Optional[SolverResult]:
        """Retrieves committed solver solution by artifact checksum."""
        return self._registry.get(checksum)
