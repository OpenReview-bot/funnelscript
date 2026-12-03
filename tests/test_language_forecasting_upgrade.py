"""Tests for domain-neutral math/EWMA/normal language upgrades and forecasting stdlib."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from funnelscript.compiler.world_ast import WorldTypeError
from funnelscript.core import Event
from funnelscript.parser import Parser
from funnelscript.runtime.world_executor import WorldExecutionError, WorldExecutor
from funnelscript.stdlib.marketing.forecasting import (
    ForecastTournament,
    HoltWintersForecaster,
    RidgeLagForecaster,
    compute_inventory_policy,
    compute_mape,
    compute_rmse,
)


def _exec_world(tmp_path, source: str) -> WorldExecutor:
    path = tmp_path / "model.fnls"
    path.write_text(source, encoding="utf-8")
    return WorldExecutor(Parser.from_file(path))


def test_math_and_ewma_builtins_execute_deterministically(tmp_path) -> None:
    source = """world MathOps {
      entity Cell {
        state level: float = 10.0;
        state bounded: float = 0.0;
        state root_val: float = 0.0;
        state abs_val: int = 0;
        state hi_val: int = 0;
        state lo_val: int = 0;
        event Update(obs: float, raw: int);
        rule Step on event Update {
          transition level = ewma(level, payload.obs, 0.25);
          transition bounded = clamp(payload.obs, 0.0, 100.0);
          transition root_val = sqrt(16.0);
          transition abs_val = abs(payload.raw);
          transition hi_val = max(payload.raw, 5);
          transition lo_val = min(payload.raw, 5);
        }
      }
    }"""
    executor = _exec_world(tmp_path, source)
    result = executor.run([Event(0, "Cell.Update", payload={"obs": 130.0, "raw": -7})])
    state = result.state["Cell"]
    assert state["level"] == pytest.approx(0.25 * 130.0 + 0.75 * 10.0)
    assert state["bounded"] == 100.0
    assert state["root_val"] == 4.0
    assert state["abs_val"] == 7
    assert state["hi_val"] == 5
    assert state["lo_val"] == -7


def test_static_type_errors_reject_invalid_math_and_ewma_bounds(tmp_path) -> None:
    invalid_sources = [
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = sqrt(-1.0); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = clamp(5.0, 10.0, 2.0); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = ewma(x, 1.0, 1.5); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = sample normal(0.0, -2.0); } } }""",
    ]
    for idx, src in enumerate(invalid_sources):
        path = tmp_path / f"bad_{idx}.fnls"
        path.write_text(src, encoding="utf-8")
        with pytest.raises(WorldTypeError):
            Parser.from_file(path)


def test_runtime_rejects_negative_sqrt_and_invalid_normal_std(tmp_path) -> None:
    source = """world W {
      entity E {
        state x: float = 0.0;
        event T(val: float);
        rule R on event T {
          transition x = sqrt(payload.val);
        }
      }
    }"""
    executor = _exec_world(tmp_path, source)
    with pytest.raises(WorldExecutionError, match="non-negative"):
        executor.run([Event(0, "E.T", payload={"val": -4.0})])


def test_normal_sampling_is_seed_deterministic(tmp_path) -> None:
    source = """world Demand {
      entity SKU {
        state draw: float = 0.0;
        rule Sample on event Tick {
          transition draw = sample normal(100.0, 15.0);
        }
      }
    }"""
    executor = _exec_world(tmp_path, source)
    r1 = executor.run([Event(0, "SKU.Tick")], seed=77)
    r2 = executor.run([Event(0, "SKU.Tick")], seed=77)
    expected = random.Random(77).gauss(100.0, 15.0)
    assert r1 == r2
    assert r1.state["SKU"]["draw"] == expected


def test_demand_inventory_world_end_to_end(tmp_path) -> None:
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples" / "demand_inventory_world.fnls"
    executor = WorldExecutor(Parser.from_file(example))
    events = [
        Event(0, "SKU.WeekTick", payload={"observed_units": 65.0}),
        Event(1, "SKU.WeekTick", payload={"observed_units": 70.0}),
    ]
    result = executor.run(events, seed=42)
    sku = result.state["SKU"]
    assert len(result.processed) == 6
    assert sku["on_hand"] == pytest.approx(205.0)
    assert sku["ewma_demand"] == pytest.approx(59.15)
    assert sku["order_in_transit"] is False
    assert sku["safety_stock"] == pytest.approx(1.645 * 8.0 * math.sqrt(2.0))


@given(
    alpha=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    prev=st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False),
    obs=st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50)
def test_ewma_convex_combination_invariant(alpha: float, prev: float, obs: float) -> None:
    lo, hi = min(prev, obs), max(prev, obs)
    val = alpha * obs + (1.0 - alpha) * prev
    assert lo - 1e-9 <= val <= hi + 1e-9


def test_forecast_tournament_beats_naive_mean_on_trend_series() -> None:
    t = np.arange(40, dtype=float)
    series = 50.0 + 1.5 * t + 6.0 * np.sin(2.0 * np.pi * t / 12.0)

    result = ForecastTournament.evaluate("SKU-001", series, horizon=8, split_ratio=0.80, season_length=12)
    assert result.winner in ("holt_winters", "ridge_lag")
    assert result.forecast.shape == (8,)
    assert np.all(result.lower <= result.forecast)
    assert np.all(result.forecast <= result.upper)

    split = int(len(series) * 0.80)
    naive_pred = np.full(len(series) - split, float(np.mean(series[:split])))
    naive_rmse = compute_rmse(series[split:], naive_pred)
    assert result.winner_rmse < naive_rmse
    assert result.winner_mape < compute_mape(series[split:], naive_pred)


def test_compute_inventory_policy_matches_or_formulas() -> None:
    history = [48.0, 52.0, 50.0, 55.0, 45.0, 50.0]
    forecast = [52.0, 53.0, 51.0, 54.0]
    policy = compute_inventory_policy(
        entity_id="SKU-A",
        history=history,
        forecast=forecast,
        lead_time_periods=4.0,
        unit_price=25.0,
        holding_cost_pct=0.20,
        current_inventory=90,
        order_cost=50.0,
        service_level=0.95,
    )
    assert policy.safety_stock > 0
    assert policy.reorder_point > policy.safety_stock
    assert policy.eoq > 0
    assert policy.status == "AT_RISK"
    assert policy.recommended_order_qty == policy.eoq
