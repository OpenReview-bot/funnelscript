"""Multi-period, cash-constrained allocation planning.

The single-period solver in ``optimizer.py`` divides one budget across static
response curves and never asks whether the plan can be funded while it runs.
Cash is only an outcome there: ``runtime/engine.py`` walks the days afterwards
and records insolvency. This module plans the schedule itself under a hard cash
floor, so the answer is a spend path that can be paid for rather than a ruin
probability attached to a path that cannot.

Formulation, as a linear program solved by HiGHS through the existing scipy
dependency (no new package):

    variables   s[t][i]  spend on channel i on day t
                r[t][i]  revenue credited on channel i on day t
                c[t]     end-of-day cash balance

    maximise    sum(r) - sum(s)
    subject to  r[t][i] <= tangent_k(s[t][i])              for every knot k
                c[t] = c[t-1] + rate * sum_i r[t-lag][i] - sum_i s[t][i]
                c[t] >= cash_floor                          hard, every period
                0 <= s[t][i] <= channel.max_spend            per day
                sum(s) <= total_budget

Two readings are deliberate and worth stating, because the numbers depend on
them:

* The Hill curve is calibrated for a *period*, not for a day, so the spec says
  how many days that period is (``calibration_period_days``). The planner scales
  the curve to a daily one exactly - ``v_max / P`` and ``k_sat / P`` - which makes
  ``f_daily(s) = f_horizon(P * s) / P``. Spending ``S / P`` a day for ``P`` days
  therefore earns exactly ``f_horizon(S)``, the same revenue the single-period
  solver would report, instead of inflating revenue by the length of the horizon.
* Channel ``max_spend`` and ``min_spend`` stay horizon figures, as they are in
  the single-period spec: the planner caps each channel's total over the horizon
  and derives a per-day cap of ``max_spend / P``.
* ``cash_floor`` is a hard constraint on every period, never a penalty term.
  A plan that breaches it is not returned at all.

The Hill curve is concave for ``alpha <= 1``, and the maximum of a concave
function equals the minimum of its tangents. The tangent lines are therefore an
exact upper envelope at the approximation knots and slightly optimistic between
them, which means the linear program can value cash marginally higher than the
real curve does. The returned schedule is checked against the exact evaluator
and, if the exact cash path dips below the floor, the floor is tightened by the
observed deficit and the program re-solved. The plan that comes back is feasible
on the exact numbers, not on the approximation.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from funnelscript.solver.errors import ConvergenceError, PreflightAdmissionError, SolverDomainError
from funnelscript.solver.evaluator import CanonicalResponseEvaluator
from funnelscript.solver.types import (
    EmpiricalSupportMetadata,
    RegisteredAction,
    SolverInput,
)

KNOTS_PER_CHANNEL = 40
MAX_TIGHTENING_PASSES = 6
FLOOR_TOLERANCE = 1e-6
KNOT_FLOOR_FRACTION = 1e-6


class CashEnvelope(BaseModel):
    """Working-capital terms the plan has to live inside."""

    model_config = ConfigDict(frozen=True)

    initial_cash: float = Field(ge=0.0, description="Liquid cash available on day 0")
    cash_floor: float = Field(ge=0.0, description="Hard minimum end-of-day cash balance")
    settlement_lag_days: int = Field(
        ge=0,
        description=(
            "Days between earning revenue and receiving the cash. Required: defaulting to "
            "same-day settlement is the assumption that hides ruin."
        ),
    )
    settlement_rate: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="Fraction of earned revenue that eventually settles (1.0 = no leakage)",
    )


class MultiPeriodInput(SolverInput):
    """A ``SolverInput`` with a horizon and a cash envelope."""

    horizon_days: int = Field(gt=0, le=366)
    calibration_period_days: int = Field(
        gt=0,
        description=(
            "Number of days the channel curves were calibrated over. Required: the Hill "
            "parameters are a period curve, and reading a 30-day curve as a daily one "
            "inflates revenue by the length of the horizon."
        ),
    )
    cash: CashEnvelope


class DailyPlan(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    day: int
    spend: Dict[str, float]
    day_spend: float
    revenue_earned: float
    cash_settled_in: float
    cash_balance: float
    cash_floor_binding: bool


class MultiPeriodPlan(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: str
    horizon_days: int
    daily: List[DailyPlan]
    total_spend: float
    unspent_budget: float
    total_revenue: float
    expected_net_profit: float
    cash_floor_binding_days: List[int]
    cash_limited: bool
    unspent_reason: str
    minimum_cash_balance: float
    cash_shadow_prices: Dict[str, float]
    channel_diagnostics: Dict[str, EmpiricalSupportMetadata]
    artifact_checksum: str
    next_actions: List[RegisteredAction]


def _tangent_table(channel, knots: int = KNOTS_PER_CHANNEL) -> tuple[np.ndarray, np.ndarray]:
    """Tangent lines to a channel's Hill curve, sampled across its spend range.

    Slopes are sampled on a log grid so the near-zero curvature is represented:
    with ``alpha < 1`` the derivative is unbounded at zero, and a coarse grid
    there would let the program collect revenue for no spend.
    """
    low = max(channel.max_spend * KNOT_FLOOR_FRACTION, 1e-9)
    high = float(channel.max_spend)
    sample = np.geomspace(low, high, knots)

    k_pow = channel.k_sat**channel.alpha
    s_pow = sample**channel.alpha
    denom = (k_pow + s_pow) ** 2
    slopes = channel.v_max * channel.alpha * sample ** (channel.alpha - 1.0) * k_pow / denom
    values = channel.v_max * s_pow / (k_pow + s_pow)
    intercepts = values - slopes * sample
    return slopes, intercepts


class MultiPeriodPlanner:
    """Plans a spend schedule that respects a hard per-period cash floor."""

    def __init__(self, input_data: MultiPeriodInput):
        self.input_data = input_data
        self.channels = input_data.channels
        self.days = input_data.horizon_days
        self.channel_count = len(input_data.channels)
        self.period_days = input_data.calibration_period_days

        # Scale each period curve to a daily one: v/P and k/P together make
        # f_daily(s) = f_period(P*s)/P, so spreading S over P days earns f_period(S).
        self.daily_channels = [
            ch.model_copy(
                update={
                    "v_max": ch.v_max / self.period_days,
                    "k_sat": ch.k_sat / self.period_days,
                    "min_spend": 0.0,
                    "max_spend": ch.max_spend / self.period_days,
                }
            )
            for ch in input_data.channels
        ]
        self.evaluator = CanonicalResponseEvaluator(
            channels=self.daily_channels,
            total_budget=input_data.total_budget,
        )
        self.daily_max = np.array([ch.max_spend for ch in self.daily_channels], dtype=float)
        self.tangents = [_tangent_table(ch) for ch in self.daily_channels]

    # -- validation ---------------------------------------------------------

    def _admit(self) -> None:
        cash = self.input_data.cash
        if cash.initial_cash < cash.cash_floor:
            raise PreflightAdmissionError(
                code="ERR_MULTIPERIOD_CASH_BELOW_FLOOR",
                message=(
                    f"Initial cash {cash.initial_cash:,.2f} is below the cash floor "
                    f"{cash.cash_floor:,.2f} on day 0, so no plan can satisfy the floor."
                ),
                remediation="Lower cash_floor or raise initial_cash before planning.",
                remediation_action=RegisteredAction.EXPAND_BUDGET_ENVELOPE,
            )
        if self.input_data.total_budget <= 0.0:
            raise PreflightAdmissionError(
                code="ERR_MULTIPERIOD_INVALID_BUDGET",
                message=f"total_budget must be positive, got {self.input_data.total_budget}",
                remediation="Specify the capital you are willing to deploy over the horizon.",
                remediation_action=RegisteredAction.EXPAND_BUDGET_ENVELOPE,
            )

    # -- linear program -----------------------------------------------------

    def _build_and_solve(self, floor: float) -> np.ndarray:
        days, m = self.days, self.channel_count
        n_spend = days * m
        n_rev = days * m
        n_cash = days
        n_vars = n_spend + n_rev + n_cash

        def spend_idx(t: int, i: int) -> int:
            return t * m + i

        def rev_idx(t: int, i: int) -> int:
            return n_spend + t * m + i

        def cash_idx(t: int) -> int:
            return n_spend + n_rev + t

        cost = np.zeros(n_vars, dtype=float)
        cost[:n_spend] = 1.0
        cost[n_spend : n_spend + n_rev] = -1.0

        ub_rows: list[int] = []
        ub_cols: list[int] = []
        ub_vals: list[float] = []
        ub_rhs: list[float] = []
        row = 0

        for t in range(days):
            for i in range(m):
                slopes, intercepts = self.tangents[i]
                for slope, intercept in zip(slopes, intercepts, strict=True):
                    ub_rows.extend([row, row])
                    ub_cols.extend([spend_idx(t, i), rev_idx(t, i)])
                    ub_vals.extend([-float(slope), 1.0])
                    ub_rhs.append(float(intercept))
                    row += 1

        for t in range(days):
            for i in range(m):
                ub_rows.append(row)
                ub_cols.append(spend_idx(t, i))
                ub_vals.append(1.0)
        ub_rhs.append(float(self.input_data.total_budget))
        row += 1

        # Channel totals keep their single-period meaning: max_spend is a horizon cap.
        for i, channel in enumerate(self.channels):
            for t in range(days):
                ub_rows.append(row)
                ub_cols.append(spend_idx(t, i))
                ub_vals.append(1.0)
            ub_rhs.append(float(channel.max_spend))
            row += 1

        a_ub = csr_matrix(
            (ub_vals, (ub_rows, ub_cols)), shape=(row, n_vars)
        )
        b_ub = np.array(ub_rhs, dtype=float)

        eq_rows: list[int] = []
        eq_cols: list[int] = []
        eq_vals: list[float] = []
        b_eq = np.zeros(days, dtype=float)
        lag = self.input_data.cash.settlement_lag_days
        rate = self.input_data.cash.settlement_rate

        for t in range(days):
            eq_rows.append(t)
            eq_cols.append(cash_idx(t))
            eq_vals.append(1.0)
            if t > 0:
                eq_rows.append(t)
                eq_cols.append(cash_idx(t - 1))
                eq_vals.append(-1.0)
            else:
                b_eq[t] = float(self.input_data.cash.initial_cash)
            for i in range(m):
                eq_rows.append(t)
                eq_cols.append(spend_idx(t, i))
                eq_vals.append(1.0)
            settled_day = t - lag
            if settled_day >= 0:
                for i in range(m):
                    eq_rows.append(t)
                    eq_cols.append(rev_idx(settled_day, i))
                    eq_vals.append(-float(rate))

        a_eq = csr_matrix((eq_vals, (eq_rows, eq_cols)), shape=(days, n_vars))

        bounds = (
            [(0.0, float(cap)) for cap in self.daily_max] * days
            + [(0.0, float(ch.v_max)) for ch in self.daily_channels] * days
            + [(float(floor), None)] * days
        )

        result = linprog(
            cost,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if not result.success:
            raise ConvergenceError(
                code="ERR_MULTIPERIOD_PLAN_INFEASIBLE",
                message=(
                    f"No schedule satisfies the cash floor of {floor:,.2f} over "
                    f"{days} day(s): {result.message}"
                ),
                remediation=(
                    "Raise initial_cash, lower cash_floor, or shorten the horizon so the "
                    "settlement lag can fund later spend."
                ),
                remediation_action=RegisteredAction.EXPAND_BUDGET_ENVELOPE,
            )

        self._eq_marginals = np.asarray(getattr(result.eqlin, "marginals", np.zeros(days)), dtype=float)
        schedule = np.asarray(result.x[:n_spend], dtype=float).reshape(days, m)
        return np.clip(schedule, 0.0, self.daily_max)

    # -- exact evaluation ---------------------------------------------------

    def _simulate(self, schedule: np.ndarray) -> MultiPeriodPlan:
        cash = self.input_data.cash
        lag = cash.settlement_lag_days
        rate = cash.settlement_rate
        earned = np.zeros(self.days, dtype=float)
        per_channel_revenue = np.zeros((self.days, self.channel_count), dtype=float)

        balance = float(cash.initial_cash)
        minimum = balance
        binding_days: list[int] = []
        daily: list[DailyPlan] = []

        for t in range(self.days):
            # Revenue is earned today; with a zero lag it also settles today, so
            # the day's revenue has to be known before the cash movement.
            row = self.evaluator.evaluate_channel_revenues_at_spend(schedule[t])
            per_channel_revenue[t] = row
            earned[t] = float(np.sum(row))

            settled = 0.0
            settled_day = t - lag
            if settled_day >= 0:
                settled = float(rate * np.sum(per_channel_revenue[settled_day]))

            spend_today = float(np.sum(schedule[t]))
            balance = balance + settled - spend_today
            minimum = min(minimum, balance)
            is_binding = balance <= cash.cash_floor + FLOOR_TOLERANCE
            if is_binding:
                binding_days.append(t)

            daily.append(
                DailyPlan(
                    day=t,
                    spend={
                        ch.channel_id: float(schedule[t][i])
                        for i, ch in enumerate(self.channels)
                    },
                    day_spend=spend_today,
                    revenue_earned=earned[t],
                    cash_settled_in=settled,
                    cash_balance=balance,
                    cash_floor_binding=is_binding,
                )
            )

        total_spend = float(np.sum(schedule))
        total_revenue = float(np.sum(earned))
        channel_totals = np.sum(schedule, axis=0)
        diagnostics = self.evaluator.classify_spend_support_at_spend(channel_totals)

        next_actions: list[RegisteredAction] = [RegisteredAction.REBALANCE_BUDGET]
        if binding_days:
            next_actions.append(RegisteredAction.EXPAND_BUDGET_ENVELOPE)
        for diag in diagnostics.values():
            if diag.extrapolation_ratio > 1.05:
                if RegisteredAction.COLLECT_EMPIRICAL_SPEND not in next_actions:
                    next_actions.append(RegisteredAction.COLLECT_EMPIRICAL_SPEND)
                break

        # Why budget is left over: the plan stops where the last dollar stops
        # earning a dollar (diminishing returns), or a constraint stops it first.
        last_spend = schedule[-1]
        marginal = self.evaluator.marginal_revenue_at_spend(last_spend)
        if float(np.max(marginal)) <= 1.0 + 1e-6:
            unspent_reason = "diminishing_returns"
        elif binding_days:
            unspent_reason = "cash_floor"
        elif total_spend >= float(self.input_data.total_budget) - 1e-6:
            unspent_reason = "budget"
        else:
            unspent_reason = "channel_cap"

        shadow = {
            f"day_{t}": float(-self._eq_marginals[t]) for t in range(self.days)
        }

        payload = {
            "dataset_fingerprint": self.input_data.lineage.dataset_fingerprint,
            "population_hash": self.input_data.lineage.population_hash,
            "currency": self.input_data.currency,
            "total_budget": self.input_data.total_budget,
            "horizon_days": self.days,
            "cash": self.input_data.cash.model_dump(),
            "schedule": [[round(float(v), 6) for v in row] for row in schedule.tolist()],
        }
        checksum = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

        return MultiPeriodPlan(
            status="OPTIMAL",
            horizon_days=self.days,
            daily=daily,
            total_spend=total_spend,
            unspent_budget=max(0.0, float(self.input_data.total_budget) - total_spend),
            total_revenue=total_revenue,
            expected_net_profit=total_revenue - total_spend,
            cash_floor_binding_days=binding_days,
            cash_limited=bool(binding_days),
            unspent_reason=unspent_reason,
            minimum_cash_balance=minimum,
            cash_shadow_prices=shadow,
            channel_diagnostics=diagnostics,
            artifact_checksum=checksum,
            next_actions=next_actions,
        )

    # -- entry point --------------------------------------------------------

    def plan(self) -> MultiPeriodPlan:
        self._admit()
        floor = float(self.input_data.cash.cash_floor)
        plan: Optional[MultiPeriodPlan] = None

        for _ in range(MAX_TIGHTENING_PASSES):
            schedule = self._build_and_solve(floor)
            plan = self._simulate(schedule)
            if plan.minimum_cash_balance >= self.input_data.cash.cash_floor - FLOOR_TOLERANCE:
                return plan
            # The tangent envelope was optimistic on the exact curve: tighten the
            # floor by the observed deficit and re-solve.
            deficit = self.input_data.cash.cash_floor - plan.minimum_cash_balance
            floor += deficit

        raise SolverDomainError(
            code="ERR_MULTIPERIOD_FLOOR_NOT_REACHED",
            message=(
                "Could not produce a schedule whose exact cash path respects the floor "
                f"after {MAX_TIGHTENING_PASSES} passes (lowest balance "
                f"{plan.minimum_cash_balance if plan else float('nan'):,.2f})."
            ),
            remediation="Relax cash_floor, raise initial_cash, or shorten the horizon.",
            remediation_action=RegisteredAction.EXPAND_BUDGET_ENVELOPE,
        )
