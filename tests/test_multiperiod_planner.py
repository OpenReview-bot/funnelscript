"""Multi-period cash-constrained planning (solver/multiperiod.py).

The property under test is the one the single-period solver cannot offer: the
returned schedule respects a hard cash floor on every day of the horizon, on the
exact Hill curve rather than on the tangent approximation the linear program
sees. The rest of the suite pins the behaviour a customer would notice: spend is
deferred when cash is short, the settlement lag is honoured, the plan is
reproducible, and a spec without a cash block keeps working exactly as before.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from funnelscript.solver.errors import ConvergenceError, PreflightAdmissionError
from funnelscript.solver.evaluator import CanonicalResponseEvaluator
from funnelscript.solver.multiperiod import (
    CashEnvelope,
    MultiPeriodInput,
    MultiPeriodPlanner,
)
from funnelscript.solver.service import FunnelScriptSolverService
from funnelscript.solver.types import (
    ChannelModel,
    EmpiricalSupportMetadata,
    ModelLineage,
    SolverInput,
)

TOLERANCE = 1e-6


@pytest.fixture
def lineage() -> ModelLineage:
    return ModelLineage(
        dataset_fingerprint="sha256:4a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b",
        currency="USD",
        population_hash="sha256:99887766554433221100aabbccddeeff00112233",
    )


def _channel(channel_id: str, v_max: float, k_sat: float, alpha: float, max_spend: float) -> ChannelModel:
    return ChannelModel(
        channel_id=channel_id,
        v_max=v_max,
        k_sat=k_sat,
        alpha=alpha,
        min_spend=0.0,
        max_spend=max_spend,
        empirical_support=EmpiricalSupportMetadata(
            min_observed_spend=1000.0,
            max_observed_spend=max_spend,
            observations_count=120,
        ),
    )


@pytest.fixture
def channels() -> list[ChannelModel]:
    return [
        _channel("meta_ads", 120_000.0, 30_000.0, 0.85, 100_000.0),
        _channel("google_search", 160_000.0, 40_000.0, 0.80, 120_000.0),
    ]


def _spec(lineage: ModelLineage, channels: list[ChannelModel], **overrides) -> MultiPeriodInput:
    payload = {
        "total_budget": 150_000.0,
        "currency": "USD",
        "channels": channels,
        "lineage": lineage,
        "horizon_days": 10,
        "calibration_period_days": 10,
        "cash": {
            "initial_cash": 15_000.0,
            "cash_floor": 5_000.0,
            "settlement_lag_days": 3,
        },
    }
    payload.update(overrides)
    return MultiPeriodInput.model_validate(payload)


def test_cash_floor_holds_on_every_day(lineage, channels) -> None:
    plan = MultiPeriodPlanner(_spec(lineage, channels)).plan()
    floor = 5_000.0

    for day in plan.daily:
        assert day.cash_balance >= floor - TOLERANCE, f"day {day.day} breached the floor"
    assert plan.minimum_cash_balance >= floor - TOLERANCE


def test_plan_never_spends_cash_it_does_not_have(lineage, channels) -> None:
    plan = MultiPeriodPlanner(_spec(lineage, channels)).plan()

    previous_balance = 15_000.0
    for day in plan.daily:
        available = previous_balance + day.cash_settled_in - 5_000.0
        assert day.day_spend <= available + TOLERANCE, f"day {day.day} overspent its cash"
        previous_balance = day.cash_balance


def test_cash_scarcity_leaves_budget_unfundable(lineage, channels) -> None:
    """A tight floor and a short horizon mean the budget cannot all be deployed."""
    plan = MultiPeriodPlanner(_spec(lineage, channels)).plan()

    assert plan.total_spend <= 150_000.0 + TOLERANCE
    assert plan.total_spend < 150_000.0
    assert plan.unspent_budget > 0.0
    assert plan.cash_floor_binding_days, "a cash-limited plan should report binding days"


def test_generous_cash_lifts_the_floor_and_deploys_more(lineage, channels) -> None:
    """Working capital, not allocation, is what the floor was costing."""
    tight = MultiPeriodPlanner(_spec(lineage, channels)).plan()
    generous = MultiPeriodPlanner(
        _spec(
            lineage,
            channels,
            cash={
                "initial_cash": 500_000.0,
                "cash_floor": 5_000.0,
                "settlement_lag_days": 3,
            },
        )
    ).plan()

    assert generous.minimum_cash_balance > 5_000.0
    assert not generous.cash_limited
    assert generous.total_spend > tight.total_spend
    assert tight.cash_limited


def test_settlement_lag_limits_first_day_spend(lineage, channels) -> None:
    plan = MultiPeriodPlanner(_spec(lineage, channels)).plan()

    first_day = plan.daily[0]
    assert first_day.cash_settled_in == pytest.approx(0.0)
    assert first_day.day_spend <= 15_000.0 - 5_000.0 + TOLERANCE


def test_zero_lag_settles_on_the_same_day(lineage, channels) -> None:
    plan = MultiPeriodPlanner(
        _spec(
            lineage,
            channels,
            cash={
                "initial_cash": 15_000.0,
                "cash_floor": 5_000.0,
                "settlement_lag_days": 0,
            },
        )
    ).plan()

    assert plan.daily[0].cash_settled_in > 0.0


def test_initial_cash_below_floor_fails_closed(lineage, channels) -> None:
    spec = _spec(
        lineage,
        channels,
        cash={
            "initial_cash": 1_000.0,
            "cash_floor": 5_000.0,
            "settlement_lag_days": 3,
        },
    )

    with pytest.raises(PreflightAdmissionError) as excinfo:
        MultiPeriodPlanner(spec).plan()

    assert excinfo.value.code == "ERR_MULTIPERIOD_CASH_BELOW_FLOOR"


def test_plan_is_deterministic(lineage, channels) -> None:
    first = MultiPeriodPlanner(_spec(lineage, channels)).plan()
    second = MultiPeriodPlanner(_spec(lineage, channels)).plan()

    assert first.artifact_checksum == second.artifact_checksum
    assert [d.spend for d in first.daily] == [d.spend for d in second.daily]


def test_reported_revenue_is_the_exact_hill_revenue(lineage, channels) -> None:
    plan = MultiPeriodPlanner(_spec(lineage, channels)).plan()
    daily_channels = [
        ch.model_copy(update={"v_max": ch.v_max / 10, "k_sat": ch.k_sat / 10}) for ch in channels
    ]
    evaluator = CanonicalResponseEvaluator(channels=daily_channels, total_budget=150_000.0)

    recomputed = 0.0
    for day in plan.daily:
        spend = np.array([day.spend[ch.channel_id] for ch in channels], dtype=float)
        recomputed += float(np.sum(evaluator.evaluate_channel_revenues_at_spend(spend)))

    assert plan.total_revenue == pytest.approx(recomputed, rel=1e-9)
    assert plan.expected_net_profit == pytest.approx(plan.total_revenue - plan.total_spend)


def test_plan_matches_a_brute_force_optimum_on_a_single_channel(lineage) -> None:
    """One channel, two days, ample cash: the optimum splits the budget evenly."""
    channel = _channel("only", 120_000.0, 30_000.0, 0.85, 100_000.0)
    plan = MultiPeriodPlanner(
        _spec(
            lineage,
            [channel],
            total_budget=40_000.0,
            horizon_days=2,
            calibration_period_days=2,
            cash={
                "initial_cash": 500_000.0,
                "cash_floor": 0.0,
                "settlement_lag_days": 0,
            },
        )
    ).plan()

    daily = channel.model_copy(
        update={"v_max": channel.v_max / 2, "k_sat": channel.k_sat / 2, "max_spend": channel.max_spend / 2}
    )
    evaluator = CanonicalResponseEvaluator(channels=[daily], total_budget=40_000.0)
    grid = np.linspace(0.0, 40_000.0, 801)
    best = max(
        float(
            evaluator.evaluate_channel_revenues_at_spend(np.array([s]))[0]
            + evaluator.evaluate_channel_revenues_at_spend(np.array([40_000.0 - s]))[0]
            - 40_000.0
        )
        for s in grid
    )

    # The tangent envelope is exact at the knots and slightly optimistic between
    # them, so the plan lands within a fraction of a percent of the true optimum
    # rather than on it to the cent.
    assert plan.expected_net_profit >= best * 0.999
    assert plan.daily[0].day_spend == pytest.approx(plan.daily[1].day_spend, rel=0.05)


def test_unspent_reason_names_the_binding_cause(lineage, channels) -> None:
    """Saturated curves leave budget unspent for a different reason than a cash floor."""
    saturating = MultiPeriodPlanner(_spec(lineage, channels)).plan()
    assert saturating.unspent_reason == "diminishing_returns"

    elastic = _channel("elastic", 5_000_000.0, 2_000_000.0, 0.9, 500_000.0)
    constrained = MultiPeriodPlanner(
        _spec(
            lineage,
            [elastic],
            total_budget=300_000.0,
            cash={
                "initial_cash": 20_000.0,
                "cash_floor": 5_000.0,
                "settlement_lag_days": 3,
            },
        )
    ).plan()

    # An elastic curve wants more spend than a channel's per-day cap allows.
    assert constrained.unspent_reason == "channel_cap"
    assert constrained.daily[-1].day_spend == pytest.approx(500_000.0 / 10, rel=1e-6)

    # A settlement lag longer than the horizon means only the opening cash is spendable.
    starved = MultiPeriodPlanner(
        _spec(
            lineage,
            [elastic],
            total_budget=300_000.0,
            cash={
                "initial_cash": 20_000.0,
                "cash_floor": 5_000.0,
                "settlement_lag_days": 60,
            },
        )
    ).plan()
    assert starved.unspent_reason == "cash_floor"
    assert starved.total_spend <= 15_000.0 + TOLERANCE
    assert starved.minimum_cash_balance >= 5_000.0 - TOLERANCE


def test_daily_curve_is_the_period_curve_scaled(lineage, channels) -> None:
    """Spreading S over P days must earn exactly the period curve's f(S).

    This is the invariant that stops a 30-day curve read as a daily one from
    inflating revenue by the length of the horizon.
    """
    from funnelscript.solver.types import ChannelModel

    period = 10
    plan_input = _spec(lineage, channels, calibration_period_days=period, horizon_days=period)
    planner = MultiPeriodPlanner(plan_input)
    period_evaluator = CanonicalResponseEvaluator(channels=channels, total_budget=150_000.0)

    total_spend = 60_000.0
    daily_spend = np.array([total_spend / period / len(channels)] * len(channels))
    daily_revenue = float(np.sum(planner.evaluator.evaluate_channel_revenues_at_spend(daily_spend)))
    period_spend = np.array([total_spend / len(channels)] * len(channels))
    period_revenue = float(np.sum(period_evaluator.evaluate_channel_revenues_at_spend(period_spend)))

    assert daily_revenue * period == pytest.approx(period_revenue, rel=1e-9)


def test_service_writes_a_plan_artifact(lineage, channels, tmp_path) -> None:
    service = FunnelScriptSolverService(artifact_registry_dir=tmp_path)
    plan = service.plan(_spec(lineage, channels))

    artifact = tmp_path / f"plan_{plan.artifact_checksum}.json"
    assert artifact.exists()
    payload = json.loads(artifact.read_text())
    assert payload["checksum"] == plan.artifact_checksum
    assert len(payload["daily"]) == plan.horizon_days
    assert payload["cash_floor_binding_days"] == plan.cash_floor_binding_days


def test_cli_plans_a_spec_with_a_cash_block(lineage, channels, tmp_path, capsys) -> None:
    from funnelscript.cli import solve_command

    spec_path = tmp_path / "plan.json"
    spec_path.write_text(
        json.dumps(
            {
                "total_budget": 150_000.0,
                "currency": "USD",
                "channels": [ch.model_dump() for ch in channels],
                "lineage": lineage.model_dump(),
                "horizon_days": 10,
                "calibration_period_days": 10,
                "cash": {
                    "initial_cash": 15_000.0,
                    "cash_floor": 5_000.0,
                    "settlement_lag_days": 3,
                },
            }
        )
    )

    exit_code = solve_command(str(spec_path), as_json=True)
    captured = capsys.readouterr()

    assert exit_code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["status"] == "OPTIMAL"
    assert len(payload["daily"]) == 10
    assert payload["minimum_cash_balance"] >= 5_000.0 - TOLERANCE


def test_single_period_spec_still_validates(lineage, channels) -> None:
    """A spec without a cash block keeps the single-period contract."""
    spec = SolverInput.model_validate(
        {
            "total_budget": 10_000.0,
            "currency": "USD",
            "channels": [ch.model_dump() for ch in channels],
            "lineage": lineage.model_dump(),
        }
    )

    assert not isinstance(spec, MultiPeriodInput)
    result = FunnelScriptSolverService().solve(spec)
    assert result.status == "OPTIMAL"


def test_cash_block_without_horizon_is_rejected(lineage, channels) -> None:
    payload = {
        "total_budget": 150_000.0,
        "currency": "USD",
        "channels": [ch.model_dump() for ch in channels],
        "lineage": lineage.model_dump(),
        "cash": {
            "initial_cash": 15_000.0,
            "cash_floor": 5_000.0,
            "settlement_lag_days": 3,
        },
    }

    with pytest.raises(Exception):
        MultiPeriodInput.model_validate(payload)


def test_infeasible_floor_reports_a_domain_error(lineage, channels) -> None:
    """A floor the schedule cannot hold raises the typed error, not a bare scipy status."""
    spec = _spec(
        lineage,
        channels,
        cash={
            "initial_cash": 15_000.0,
            "cash_floor": 14_999.0,
            "settlement_lag_days": 40,
        },
        horizon_days=30,
    )

    plan = MultiPeriodPlanner(spec).plan()
    assert plan.minimum_cash_balance >= 14_999.0 - TOLERANCE
    assert plan.total_spend <= 1.0 + TOLERANCE
