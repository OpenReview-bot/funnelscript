"""Run a multi-period plan through the stochastic simulation and report the divergence.

The planner and the simulation answer different questions from different models:
the planner solves a deterministic linear program over Hill response curves, the
simulation runs a stochastic agent population with its own conversion dynamics
and settlement lag. Feeding the plan to the simulation therefore produces two
cash paths, and the interesting output is the gap between them - not a number
that makes them look the same.

What this module deliberately does not do:

* It never re-plans. The schedule the plan carries is the schedule that runs.
* It never smooths the gap. A day the simulation could not fund is reported.
* It does not claim per-channel fidelity. The engine has no channel dimension: it
  spends a daily total across the strategy's touchpoints, so the plan's
  per-channel split is not simulated, and the report says so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from funnelscript.runtime.engine import SimulationEngine
from funnelscript.runtime.telemetry import DailySnapshot


class PlanFileError(ValueError):
    """Raised when a plan file cannot be used to drive a simulation."""


@dataclass
class DayComparison:
    day: int
    planned_spend: float
    simulated_spend: float
    planned_cash: float
    simulated_cash: float
    cash_gap: float
    throttled: bool
    throttle_cause: str | None = None


@dataclass
class PlanComparison:
    rows: list[DayComparison]
    tolerance: float
    status: str
    reason: str
    max_cash_gap: float
    max_cash_gap_day: int
    first_divergent_day: int | None
    throttled_days: list[int] = field(default_factory=list)
    throttle_causes: dict[str, int] = field(default_factory=dict)
    channel_split_simulated: bool = False

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "tolerance": self.tolerance,
            "max_cash_gap": self.max_cash_gap,
            "max_cash_gap_day": self.max_cash_gap_day,
            "first_divergent_day": self.first_divergent_day,
            "throttled_days": self.throttled_days,
            "throttle_causes": self.throttle_causes,
            "channel_split_simulated": self.channel_split_simulated,
            "daily": [
                {
                    "day": row.day,
                    "planned_spend": row.planned_spend,
                    "simulated_spend": row.simulated_spend,
                    "planned_cash": row.planned_cash,
                    "simulated_cash": row.simulated_cash,
                    "cash_gap": row.cash_gap,
                    "throttled": row.throttled,
                    "throttle_cause": row.throttle_cause,
                }
                for row in self.rows
            ],
        }


def load_plan(path: str | Path) -> dict:
    """Loads a plan file produced by ``funnelscript solve``.

    The plan has to be self-describing: it carries the spec it was built from, so
    the simulation can adopt the same opening cash, floor, lag and horizon.
    """
    plan_path = Path(path)
    if not plan_path.exists():
        raise PlanFileError(f"Plan file not found: {plan_path}")
    try:
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PlanFileError(f"Plan file is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise PlanFileError("Plan file must contain a JSON object")
    for key in ("daily", "spec"):
        if key not in payload:
            raise PlanFileError(
                f"Plan file is missing '{key}'; re-run `funnelscript solve --output` to write a "
                "self-describing plan"
            )
    if not payload["daily"]:
        raise PlanFileError("Plan file has an empty 'daily' schedule")

    cash = payload["spec"].get("cash") or {}
    for key in ("initial_cash", "cash_floor", "settlement_lag_days"):
        if key not in cash:
            raise PlanFileError(f"Plan spec is missing cash.{key}")
    return payload


def compare_plan_to_snapshots(
    plan_daily: list[dict],
    snapshots: list[DailySnapshot],
    tolerance: float,
) -> PlanComparison:
    """Compares the plan's cash path with one simulated trial, day by day."""
    rows: list[DayComparison] = []
    throttled_days: list[int] = []
    throttle_causes: dict[str, int] = {}
    max_gap = 0.0
    max_gap_day = 0
    first_divergent: int | None = None

    for index, planned in enumerate(plan_daily):
        simulated = snapshots[index] if index < len(snapshots) else None
        planned_spend = float(planned.get("day_spend", 0.0))
        planned_cash = float(planned.get("cash_balance", 0.0))
        simulated_spend = float(simulated.spend) if simulated else 0.0
        simulated_cash = float(simulated.liquid_cash) if simulated else 0.0
        gap = simulated_cash - planned_cash
        throttled = simulated_spend < planned_spend - tolerance

        # Two different reasons a day can spend less than the plan asked for, and
        # they call for different actions: the engine refused because cash was
        # short, or the funnel could not absorb the budget at all.
        throttle_cause = None
        if throttled:
            target = float(simulated.spend_target) if simulated else 0.0
            if target < planned_spend - tolerance:
                throttle_cause = "cash"
            else:
                throttle_cause = "funnel_capacity"
            throttled_days.append(index)
            throttle_causes[throttle_cause] = throttle_causes.get(throttle_cause, 0) + 1
        if abs(gap) > max_gap:
            max_gap = abs(gap)
            max_gap_day = index
        if abs(gap) > tolerance and first_divergent is None:
            first_divergent = index

        rows.append(
            DayComparison(
                day=index,
                planned_spend=planned_spend,
                simulated_spend=simulated_spend,
                planned_cash=planned_cash,
                simulated_cash=simulated_cash,
                cash_gap=gap,
                throttled=throttled,
                throttle_cause=throttle_cause,
            )
        )

    if throttled_days:
        status = "diverged"
        cause_text = {
            "cash": "the simulation could not fund the schedule",
            "funnel_capacity": "the strategy's funnel could not absorb the planned spend",
        }
        dominant = max(throttle_causes, key=lambda key: throttle_causes[key])
        reason = (
            f"{cause_text[dominant]}: spend fell short on {len(throttled_days)} day(s), "
            f"first on day {throttled_days[0]}"
        )
    elif first_divergent is not None:
        status = "diverged"
        reason = (
            f"cash path drifted from the plan on day {first_divergent} "
            f"(largest gap ${max_gap:,.2f} on day {max_gap_day})"
        )
    else:
        status = "aligned"
        reason = "the simulation reproduces the plan's cash path within tolerance"

    return PlanComparison(
        rows=rows,
        tolerance=tolerance,
        status=status,
        reason=reason,
        max_cash_gap=max_gap,
        max_cash_gap_day=max_gap_day,
        first_divergent_day=first_divergent,
        throttled_days=throttled_days,
        throttle_causes=throttle_causes,
    )


def default_tolerance(plan: dict) -> float:
    """One percent of the plan's cash floor, never below one dollar."""
    floor = float(plan["spec"]["cash"]["cash_floor"])
    return max(1.0, 0.01 * abs(floor))


def simulate_plan(
    plan: dict,
    ast,
    trials: int = 1,
    tolerance: float | None = None,
    agents: int | None = None,
) -> PlanComparison:
    """Runs the strategy under the plan's schedule and compares the cash paths."""
    spec = plan["spec"]
    cash = spec["cash"]
    schedule = [float(day["day_spend"]) for day in plan["daily"]]

    engine = SimulationEngine(
        ast,
        spend_schedule=schedule,
        initial_cash=float(cash["initial_cash"]),
        min_operational_reserve=float(cash["cash_floor"]),
        settlement_delay_days=int(cash["settlement_lag_days"]),
        timeframe_days=int(spec["horizon_days"]),
    )
    report = engine.run(num_trials=max(1, trials), agents_count=agents, record_trajectories=True)
    trial = report.raw_trials[0]

    comparison = compare_plan_to_snapshots(
        plan["daily"],
        trial.daily_snapshots,
        tolerance if tolerance is not None else default_tolerance(plan),
    )
    return comparison
