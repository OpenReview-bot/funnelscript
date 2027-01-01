"""Plan-to-simulation bridge (runtime/plan_bridge.py).

The planner is deterministic and the simulation is stochastic, so the two cash
paths will not agree to the cent. What these tests pin is that the disagreement is
reported honestly: the right day, the right cause, and no silent repair.
"""

from __future__ import annotations

import json

import pytest

from funnelscript.runtime.engine import SimulationEngine
from funnelscript.runtime.plan_bridge import (
    PlanFileError,
    compare_plan_to_snapshots,
    default_tolerance,
    load_plan,
    simulate_plan,
)
from funnelscript.runtime.telemetry import DailySnapshot
from funnelscript.solver.multiperiod import CashEnvelope, MultiPeriodInput, MultiPeriodPlanner
from funnelscript.solver.types import ChannelModel, EmpiricalSupportMetadata, ModelLineage

STRATEGY = "examples/black_friday_2026.fnls"


def _snapshot(day: int, spend: float, cash: float, target: float) -> DailySnapshot:
    return DailySnapshot(
        day=day,
        spend=spend,
        clicks=0,
        conversions=0,
        gross_revenue=0.0,
        settled_revenue=0.0,
        liquid_cash=cash,
        pending_receivables=0.0,
        spend_target=target,
    )


def _plan_daily(spends: list[float], cash_path: list[float]) -> list[dict]:
    return [
        {"day": index, "day_spend": spend, "cash_balance": cash}
        for index, (spend, cash) in enumerate(zip(spends, cash_path, strict=True))
    ]


def test_identical_paths_are_aligned() -> None:
    plan_daily = _plan_daily([100.0, 200.0], [1000.0, 900.0])
    snapshots = [_snapshot(0, 100.0, 1000.0, 100.0), _snapshot(1, 200.0, 900.0, 200.0)]

    comparison = compare_plan_to_snapshots(plan_daily, snapshots, tolerance=1.0)

    assert comparison.status == "aligned"
    assert comparison.max_cash_gap == 0.0
    assert comparison.throttled_days == []


def test_cash_shortfall_is_reported_as_cash() -> None:
    plan_daily = _plan_daily([500.0, 500.0], [1000.0, 500.0])
    snapshots = [
        _snapshot(0, 500.0, 1000.0, 500.0),
        # The engine aimed lower than the plan asked: it refused to fund the day.
        _snapshot(1, 100.0, 900.0, 100.0),
    ]

    comparison = compare_plan_to_snapshots(plan_daily, snapshots, tolerance=1.0)

    assert comparison.status == "diverged"
    assert comparison.throttled_days == [1]
    assert comparison.rows[1].throttle_cause == "cash"
    assert comparison.throttle_causes == {"cash": 1}
    assert "could not fund" in comparison.reason


def test_funnel_shortfall_is_reported_separately_from_cash() -> None:
    plan_daily = _plan_daily([500.0, 500.0], [1000.0, 500.0])
    snapshots = [
        _snapshot(0, 500.0, 1000.0, 500.0),
        # The engine aimed at the plan's figure but its funnel could not spend it.
        _snapshot(1, 120.0, 900.0, 500.0),
    ]

    comparison = compare_plan_to_snapshots(plan_daily, snapshots, tolerance=1.0)

    assert comparison.status == "diverged"
    assert comparison.rows[1].throttle_cause == "funnel_capacity"
    assert comparison.throttle_causes == {"funnel_capacity": 1}
    assert "funnel could not absorb" in comparison.reason


def test_cash_drift_without_throttling_is_reported() -> None:
    plan_daily = _plan_daily([100.0, 100.0], [1000.0, 900.0])
    snapshots = [_snapshot(0, 100.0, 1000.0, 100.0), _snapshot(1, 100.0, 300.0, 100.0)]

    comparison = compare_plan_to_snapshots(plan_daily, snapshots, tolerance=1.0)

    assert comparison.status == "diverged"
    assert comparison.throttled_days == []
    assert comparison.first_divergent_day == 1
    assert comparison.max_cash_gap == pytest.approx(600.0)
    assert "drifted" in comparison.reason


def _plan_payload(horizon: int = 5) -> dict:
    lineage = ModelLineage(
        dataset_fingerprint="sha256:a",
        currency="USD",
        population_hash="sha256:b",
    )
    channel = ChannelModel(
        channel_id="meta",
        v_max=200_000.0,
        k_sat=30_000.0,
        alpha=0.85,
        max_spend=20_000.0,
        empirical_support=EmpiricalSupportMetadata(
            min_observed_spend=1000.0,
            max_observed_spend=20_000.0,
            observations_count=100,
        ),
    )
    spec = MultiPeriodInput(
        total_budget=20_000.0,
        channels=[channel],
        lineage=lineage,
        horizon_days=horizon,
        calibration_period_days=horizon,
        cash=CashEnvelope(initial_cash=5_000.0, cash_floor=1_000.0, settlement_lag_days=1),
    )
    plan = MultiPeriodPlanner(spec).plan()
    return {
        "status": plan.status,
        "artifact_checksum": plan.artifact_checksum,
        "spec": spec.model_dump(),
        "daily": [day.model_dump() for day in plan.daily],
    }


def test_load_plan_requires_a_self_describing_file(tmp_path) -> None:
    incomplete = tmp_path / "plan.json"
    incomplete.write_text(json.dumps({"daily": [{"day_spend": 1.0}]}))

    with pytest.raises(PlanFileError) as excinfo:
        load_plan(incomplete)
    assert "spec" in str(excinfo.value)


def test_default_tolerance_scales_with_the_floor() -> None:
    plan = _plan_payload()
    assert default_tolerance(plan) == pytest.approx(max(1.0, 0.01 * 1_000.0))


def test_engine_uses_the_plan_as_its_daily_target() -> None:
    from funnelscript.parser import Parser

    ast = Parser.from_file(STRATEGY)
    schedule = [50.0, 75.0, 25.0, 0.0, 40.0]
    engine = SimulationEngine(
        ast,
        spend_schedule=schedule,
        initial_cash=10_000.0,
        min_operational_reserve=0.0,
        settlement_delay_days=1,
        timeframe_days=len(schedule),
    )
    report = engine.run(num_trials=1, agents_count=2_000, record_trajectories=True)

    targets = [snapshot.spend_target for snapshot in report.raw_trials[0].daily_snapshots]
    assert targets == pytest.approx(schedule)
    assert engine.total_budget == pytest.approx(sum(schedule))


def test_simulate_plan_returns_one_row_per_day() -> None:
    from funnelscript.parser import Parser

    plan = _plan_payload(horizon=5)
    ast = Parser.from_file(STRATEGY)

    comparison = simulate_plan(plan, ast, trials=1, agents=2_000)

    assert len(comparison.rows) == 5
    assert comparison.status in {"aligned", "diverged"}
    assert comparison.channel_split_simulated is False
    assert comparison.reason


def test_cli_plans_and_simulates_in_one_command(tmp_path, capsys) -> None:
    from funnelscript.cli import solve_command

    spec = _plan_payload(horizon=5)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps({k: v for k, v in spec["spec"].items() if k not in ("cash",)} | {"cash": spec["spec"]["cash"]})
    )

    exit_code = solve_command(
        str(spec_path),
        as_json=True,
        simulate_path=STRATEGY,
        agents=2_000,
    )
    captured = capsys.readouterr()

    assert exit_code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["plan"]["status"] == "OPTIMAL"
    assert len(payload["simulation"]["daily"]) == 5
    assert payload["simulation"]["channel_split_simulated"] is False
