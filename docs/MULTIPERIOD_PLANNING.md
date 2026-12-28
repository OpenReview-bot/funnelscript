# Multi-period, cash-constrained planning

`funnelscript solve` has two modes, chosen by the spec:

- **Single period** (no `cash` block): the existing allocation problem, one budget across static response curves.
- **Multi-period** (`cash` block plus `horizon_days`): a spend schedule over the horizon that never breaches a cash floor.

## Why

The single-period solver answers "how should I divide this budget", and its answer can be unfundable: ad spend leaves the bank before revenue settles. The simulation reports that afterwards as `cash_ruin_probability`, on a plan that has already been chosen. The multi-period mode makes cash a constraint on the decision instead of a verdict on it.

## The model

```
variables   s[t][i]  spend on channel i on day t
            r[t][i]  revenue credited on channel i on day t
            c[t]     end-of-day cash balance

maximise    sum(r) - sum(s)
subject to  r[t][i] <= tangent_k(s[t][i])          for every knot k
            c[t] = c[t-1] + rate * sum_i r[t-lag][i] - sum_i s[t][i]
            c[t] >= cash_floor                      hard, every period
            0 <= s[t][i] <= channel.max_spend / P    per day
            sum_t s[t][i] <= channel.max_spend       horizon cap, as in the single-period spec
            sum(s) <= total_budget
```

It is a linear program solved by HiGHS through the `scipy` dependency the package already has; no new dependency. The Hill response curve is concave for `alpha <= 1`, and the maximum of a concave function equals the minimum of its tangents, so the tangent lines are an exact upper envelope at the approximation knots. The returned schedule is then checked against the exact curve, and if the exact cash path dips below the floor the floor is tightened by the observed deficit and the program re-solved. The plan that comes back is feasible on the exact numbers.

## Three readings to know

- **The Hill curve is a period curve, so the spec states its period.** `calibration_period_days` is required. The planner scales the curve to a daily one exactly — `v_max / P` and `k_sat / P`, which makes `f_daily(s) = f_period(P * s) / P`. Spending `S / P` a day for `P` days therefore earns exactly `f_period(S)`, the same revenue the single-period solver reports, instead of inflating revenue by the length of the horizon.
- **Channel `max_spend` and `min_spend` stay horizon figures.** The planner caps each channel's total over the horizon and derives a per-day cap of `max_spend / P`.
- **`cash_floor` is hard.** A plan that breaches it is not returned. `settlement_lag_days` is required for the same reason: a default of zero would silently assume same-day settlement, which is the assumption that hides ruin.

## Spec

```json
{
  "total_budget": 90000.0,
  "currency": "USD",
  "horizon_days": 30,
  "calibration_period_days": 30,
  "cash": {
    "initial_cash": 8000.0,
    "cash_floor": 5000.0,
    "settlement_lag_days": 3,
    "settlement_rate": 1.0
  },
  "lineage": { "...": "..." },
  "channels": [ "... ChannelModel, as in the single-period spec ..." ]
}
```

`settlement_rate` is the fraction of earned revenue that eventually settles (1.0 means none is lost to refunds, fees or write-offs).

## Output

```
$ funnelscript solve examples/multiperiod_cash_plan.json
```

Prints the daily schedule: spend per channel, revenue earned, cash settled in, end-of-day balance, and which days bind the floor. Below it:

- **Planned spend against budget**, and why anything is left unspent: `diminishing_returns` (the next dollar stops earning a dollar), `cash_floor` (the floor bound on the reported days), `budget` (fully deployed), or `channel_cap` (a channel's per-day cap was reached).
- Expected revenue and net profit, computed on the exact curve.
- Lowest cash balance against the floor.
- The days where the floor binds.
- The artifact checksum, so a plan is reproducible.

`--json` emits the full daily path, per-day cash shadow prices (the marginal value of an extra dollar of cash that day, from the LP duals), channel spend-support diagnostics, and registered next actions. `--output` writes the same payload to a file.

## Running the plan through the simulation

```
$ funnelscript solve examples/multiperiod_cash_plan.json --simulate examples/black_friday_2026.fnls
```

plans and then simulates the plan in one command. `funnelscript simulate <strategy> --plan plan.json` does the second half alone, against a plan file written earlier with `solve --output`.

The simulation adopts the plan's assumptions — opening cash, cash floor as its operational reserve, settlement lag, horizon — and spends the plan's daily total instead of the flat `total_budget / timeframe_days`. It then prints both cash paths side by side and reports the divergence:

- **Status** `aligned` or `diverged`, with the day it first drifted and the largest gap against the tolerance (1% of the cash floor by default, `--tolerance` to change it).
- **The cause of any shortfall**, which is not always cash. `cash` means the engine refused to fund the day; `funnel_capacity` means the strategy's funnel could not absorb the planned spend at all. They call for different fixes, so they are reported separately.
- **No repair.** The schedule the plan carries is the schedule that runs. Nothing is re-planned or smoothed to make the two agree, and the engine has no channel dimension, so the plan's per-channel split is not simulated.

The two models are different on purpose: the planner solves a deterministic linear program over Hill curves, the simulation runs a stochastic agent population. Expect the paths to differ; the question the report answers is whether the plan survives contact with the simulated world, and if not, where it breaks and why.

## Limits

- The response curve is static: the same Hill parameters every day. Seasonality and weekday effects are not modelled.
- No on/off decisions and no per-day minimum spend obligations. Those need binaries and a MILP; not built.
- The simulation consumes the plan's daily total, not its per-channel split, and the plan's response curves are not the simulation's conversion dynamics. A wide divergence usually means the two models disagree about what a dollar buys, not that the plan is wrong.
