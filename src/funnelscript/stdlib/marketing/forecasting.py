"""Domain-owned Demand Forecasting Tournament & Inventory Optimization Stdlib.

Provides pure NumPy/SciPy forecasting and supply-chain inventory primitives:
- Out-of-sample temporal backtesting (80/20 split, MAPE, RMSE)
- Competing forecasters: Holt-Winters Exponential Smoothing vs Ridge Autoregressive Lag
- Per-entity automatic model selection with 95% residual prediction intervals
- Safety Stock, Reorder Point (ROP), Harris-Wilson EOQ, Weeks of Supply, and Risk Flags
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

InventoryStatus = Literal["AT_RISK", "WATCH", "HEALTHY", "OVERSTOCKED"]


@dataclass(frozen=True)
class ForecastResult:
    """Out-of-sample evaluation and forward forecast for a single model."""

    model_name: str
    mape: float
    rmse: float
    forecast: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class TournamentResult:
    """Per-entity model selection outcome comparing competing forecasters."""

    entity_id: str
    winner: str
    winner_mape: float
    winner_rmse: float
    candidates: dict[str, ForecastResult]
    forecast: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class InventoryPolicy:
    """Actionable inventory control parameters derived from demand and forecast."""

    entity_id: str
    avg_demand: float
    std_demand: float
    avg_forecasted_demand: float
    lead_time_periods: float
    service_level: float
    z_score: float
    safety_stock: int
    reorder_point: int
    eoq: int
    current_inventory: int
    weeks_of_supply: float
    recommended_order_qty: int
    status: InventoryStatus


def compute_mape(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Mean Absolute Percentage Error (%) over strictly positive actuals."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    mask = actual > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)


def compute_rmse(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Root Mean Squared Error in demand units."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


class HoltWintersForecaster:
    """Damped Holt-Winters additive exponential smoothing forecaster."""

    name = "holt_winters"

    def __init__(self, season_length: int | None = None) -> None:
        self.season_length = season_length
        self._level = 0.0
        self._trend = 0.0
        self._seasonal: np.ndarray | None = None
        self._phi = 0.9
        self._resid_std = 0.0

    def _simulate(
        self, y: np.ndarray, alpha: float, beta: float, gamma: float, phi: float
    ) -> tuple[np.ndarray, float, float, np.ndarray | None]:
        n = len(y)
        m = self.season_length if (self.season_length and n >= 2 * self.season_length) else 0
        level = float(np.mean(y[:m])) if m > 0 else float(y[0])
        trend = float((np.mean(y[m : 2 * m]) - np.mean(y[:m])) / m) if m > 0 else (float(y[1] - y[0]) if n > 1 else 0.0)
        seasonal = (y[:m] - level).copy() if m > 0 else None
        fitted = np.empty(n, dtype=float)

        for t in range(n):
            s_t = seasonal[t % m] if seasonal is not None else 0.0
            pred = level + phi * trend + s_t
            fitted[t] = pred
            prev_level = level
            level = alpha * (y[t] - s_t) + (1.0 - alpha) * (level + phi * trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
            if seasonal is not None:
                seasonal[t % m] = gamma * (y[t] - level) + (1.0 - gamma) * s_t
        return fitted, level, trend, seasonal

    def fit(self, series: Sequence[float] | np.ndarray) -> HoltWintersForecaster:
        y = np.asarray(series, dtype=float)
        if y.size < 3:
            raise ValueError("HoltWintersForecaster requires at least 3 observations")

        def loss(params: np.ndarray) -> float:
            fitted, _, _, _ = self._simulate(y, params[0], params[1], params[2], params[3])
            return float(np.mean((y - fitted) ** 2))

        res = minimize(
            loss,
            x0=np.array([0.3, 0.1, 0.2, 0.9]),
            bounds=[(0.05, 0.95), (0.01, 0.5), (0.01, 0.5), (0.7, 0.99)],
            method="L-BFGS-B",
        )
        alpha, beta, gamma, phi = res.x
        fitted, level, trend, seasonal = self._simulate(y, alpha, beta, gamma, phi)
        self._level = level
        self._trend = trend
        self._seasonal = seasonal
        self._phi = float(phi)
        self._resid_std = float(np.std(y - fitted, ddof=1)) if y.size > 1 else 0.0
        return self

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if horizon <= 0:
            raise ValueError("Forecast horizon must be positive")
        preds = np.empty(horizon, dtype=float)
        damped_sum = 0.0
        m = len(self._seasonal) if self._seasonal is not None else 0
        for h in range(1, horizon + 1):
            damped_sum += self._phi ** h
            s_h = self._seasonal[(h - 1) % m] if self._seasonal is not None else 0.0
            preds[h - 1] = max(0.0, self._level + damped_sum * self._trend + s_h)
        margin = 1.96 * self._resid_std * np.sqrt(np.arange(1, horizon + 1))
        lower = np.maximum(0.0, preds - margin)
        upper = preds + margin
        return preds, lower, upper


class RidgeLagForecaster:
    """Autoregressive lag and rolling-mean Ridge regression forecaster."""

    name = "ridge_lag"

    def __init__(self, l2_penalty: float = 1.0, max_lag: int = 4) -> None:
        self.l2_penalty = float(l2_penalty)
        self.max_lag = int(max_lag)
        self._weights: np.ndarray | None = None
        self._history: list[float] = []
        self._n_train = 0
        self._resid_std = 0.0

    def _build_row(self, buf: Sequence[float], step_idx: int) -> np.ndarray:
        lag1 = buf[-1]
        lag_k = buf[-self.max_lag] if len(buf) >= self.max_lag else float(np.mean(buf))
        roll4 = float(np.mean(buf[-4:]))
        roll12 = float(np.mean(buf[-12:]))
        return np.array([1.0, lag1, lag_k, roll4, roll12, float(step_idx)], dtype=float)

    def fit(self, series: Sequence[float] | np.ndarray) -> RidgeLagForecaster:
        y = np.asarray(series, dtype=float)
        if y.size <= self.max_lag + 1:
            raise ValueError(f"RidgeLagForecaster requires > {self.max_lag + 1} observations")
        rows = [self._build_row(y[:t], t) for t in range(self.max_lag, len(y))]
        X = np.vstack(rows)
        targets = y[self.max_lag :]
        penalty = np.eye(X.shape[1]) * self.l2_penalty
        penalty[0, 0] = 0.0
        self._weights = np.linalg.solve(X.T @ X + penalty, X.T @ targets)
        fitted = X @ self._weights
        self._resid_std = float(np.std(targets - fitted, ddof=1)) if targets.size > 1 else 0.0
        self._history = list(y.astype(float))
        self._n_train = len(y)
        return self

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._weights is None:
            raise RuntimeError("Forecaster must be fit before calling predict()")
        if horizon <= 0:
            raise ValueError("Forecast horizon must be positive")
        buf = list(self._history)
        preds = np.empty(horizon, dtype=float)
        for h in range(horizon):
            row = self._build_row(buf, self._n_train + h)
            yhat = max(0.0, float(row @ self._weights))
            preds[h] = yhat
            buf.append(yhat)
        margin = 1.96 * self._resid_std * np.sqrt(np.arange(1, horizon + 1))
        lower = np.maximum(0.0, preds - margin)
        upper = preds + margin
        return preds, lower, upper


class ForecastTournament:
    """Runs temporal holdout backtesting across models and selects the winner."""

    @classmethod
    def evaluate(
        cls,
        entity_id: str,
        series: Sequence[float] | np.ndarray,
        horizon: int = 12,
        split_ratio: float = 0.80,
        season_length: int | None = None,
    ) -> TournamentResult:
        y = np.asarray(series, dtype=float)
        if y.size < 12:
            raise ValueError("ForecastTournament requires at least 12 observations")
        if not (0.5 <= split_ratio < 1.0):
            raise ValueError("split_ratio must be in [0.5, 1.0)")

        split_idx = max(6, int(y.size * split_ratio))
        train, test = y[:split_idx], y[split_idx:]
        if test.size == 0:
            raise ValueError("Holdout test window cannot be empty")

        models = [HoltWintersForecaster(season_length=season_length), RidgeLagForecaster()]
        candidates: dict[str, ForecastResult] = {}

        for model in models:
            model.fit(train)
            test_pred, _, _ = model.predict(len(test))
            mape = compute_mape(test, test_pred)
            rmse = compute_rmse(test, test_pred)

            full_model = type(model)(season_length=season_length) if isinstance(model, HoltWintersForecaster) else RidgeLagForecaster()
            full_model.fit(y)
            fut_pred, fut_lo, fut_hi = full_model.predict(horizon)
            candidates[model.name] = ForecastResult(
                model_name=model.name,
                mape=mape,
                rmse=rmse,
                forecast=fut_pred,
                lower=fut_lo,
                upper=fut_hi,
            )

        winner_name = min(candidates, key=lambda k: (candidates[k].rmse, candidates[k].mape))
        win = candidates[winner_name]
        return TournamentResult(
            entity_id=entity_id,
            winner=winner_name,
            winner_mape=win.mape,
            winner_rmse=win.rmse,
            candidates=candidates,
            forecast=win.forecast,
            lower=win.lower,
            upper=win.upper,
        )


def compute_inventory_policy(
    entity_id: str,
    history: Sequence[float] | np.ndarray,
    forecast: Sequence[float] | np.ndarray,
    lead_time_periods: float,
    unit_price: float,
    holding_cost_pct: float,
    current_inventory: int,
    order_cost: float = 50.0,
    service_level: float = 0.95,
    periods_per_year: int = 52,
) -> InventoryPolicy:
    """Computes Safety Stock, Reorder Point, Harris-Wilson EOQ, and Risk Status."""
    if lead_time_periods <= 0 or unit_price <= 0 or holding_cost_pct <= 0 or order_cost <= 0:
        raise ValueError("lead_time_periods, unit_price, holding_cost_pct, and order_cost must be positive")
    if not (0.5 < service_level < 1.0):
        raise ValueError("service_level must be in (0.5, 1.0)")

    hist = np.asarray(history, dtype=float)
    fcst = np.asarray(forecast, dtype=float)
    avg_demand = float(np.mean(hist))
    std_demand = float(np.std(hist, ddof=1)) if hist.size > 1 else 0.0
    avg_fcst = float(np.mean(fcst)) if fcst.size > 0 else avg_demand

    z_score = float(norm.ppf(service_level))
    safety_stock = int(round(z_score * std_demand * math.sqrt(lead_time_periods)))
    reorder_point = int(round(avg_demand * lead_time_periods + safety_stock))

    annual_demand = max(0.0, avg_demand * periods_per_year)
    holding_cost = unit_price * holding_cost_pct
    eoq = int(round(math.sqrt((2.0 * annual_demand * order_cost) / holding_cost)))

    wos = round(current_inventory / avg_fcst, 1) if avg_fcst > 1e-9 else float("inf")
    if current_inventory <= reorder_point * 0.5 or wos < lead_time_periods:
        status: InventoryStatus = "AT_RISK"
    elif current_inventory <= reorder_point:
        status = "WATCH"
    elif wos > 16.0:
        status = "OVERSTOCKED"
    else:
        status = "HEALTHY"

    recommended_order = eoq if status in ("AT_RISK", "WATCH") else 0
    return InventoryPolicy(
        entity_id=entity_id,
        avg_demand=round(avg_demand, 2),
        std_demand=round(std_demand, 2),
        avg_forecasted_demand=round(avg_fcst, 2),
        lead_time_periods=float(lead_time_periods),
        service_level=float(service_level),
        z_score=round(z_score, 4),
        safety_stock=safety_stock,
        reorder_point=reorder_point,
        eoq=eoq,
        current_inventory=int(current_inventory),
        weeks_of_supply=wos,
        recommended_order_qty=recommended_order,
        status=status,
    )
