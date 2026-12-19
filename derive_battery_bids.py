"""
derive_battery_bids.py — stage 4: bids of a storage fleet by KM-damped iterated
best-response on the anticipated price shift.

Each of N players solves the Wang-Udell mean-CVaR program for a 250 MW unit
(`derive_bids`), with an own-impact term from the local slope of the raw curves,
against scenarios shifted by the price change that the other players (and a
centrally dispatched share, if any) cause on the cluster's representative day
(`iterate_best_response_cluster`). This is an iterated best-response with
aggregated-dMCP anticipation under Krasnoselskii-Mann damping; it is not an
N-player equilibrium in bid schedules.

Sampled-price restriction
-------------------------
At each hour t, candidate bid prices are restricted to a finite grid Lambda_t.
By default Lambda_t = {lambda_{s,t}: s=1..S} — the set of distinct observed
scenario prices, per Wang & Udell (arXiv 2606.14050, 2026). Clearing indicators
against these candidate prices are piecewise-constant across scenarios,
eliminating MILP binaries and yielding an exact LP conditional on the scenario
set being fixed.

Two additional Lambda_t constructions are available for the Appendix
`Bid_Price_Grid` sensitivity, which stress-tests the sampled-scenario
restriction in the price-maker feedback regime (where the fleet moves the
price distribution itself):

  augmentation = "none"   Lambda_t = unique observed scenario prices (default).
  augmentation = "dense"  Lambda_t ∪ integer prices on
                          [min-DENSE_MARGIN, max+DENSE_MARGIN] EUR/MWh.
                          Fine granularity inside a modest extrapolation
                          shoulder; representative of allowing the LP to
                          "fill in" scenario gaps.
  augmentation = "wide"   Lambda_t ∪ every WIDE_STEP EUR/MWh across
                          [price_grid.min, price_grid.max]. Lets the LP
                          propose bids anywhere the market permits — the
                          motivating case is DA bids widened to reflect
                          ID-market re-arbitrage upside (Veenstra & Mulder
                          2025, Energy Economics).

Efficiency convention (documented)
----------------------------------
Charging adds `eta * q_buy` MWh to SoC; discharging removes `q_sell / eta` MWh
from SoC. Round-trip efficiency = eta**2.

Objective (Wang-Udell 2026 literal convention)
----------------------------------------------
maximize  (1 - lambda) * mean_s(R[s])  -  lambda * CVaR_alpha(loss)
  loss = -R,
  CVaR_alpha(loss) = tau + (1 / ((1 - alpha) * S)) * sum_s z[s],
  z[s] >= 0,  z[s] >= -R[s] - tau.

Parameter semantics (Wang-Udell literal — LARGE alpha = risk-averse):
  lambda in [0, 1] — mean-CVaR weight.
    lambda = 0  -> pure expected-revenue maximization (risk-neutral).
    lambda = 1  -> pure CVaR of loss minimization (max risk-averse mix).
    Default 0.5 (balanced).
  alpha  in [0, 1) — CVaR confidence level (Wang-Udell literal).
    alpha = 0    -> CVaR_0(loss) = E[loss] (no tail focus; risk-neutral).
    alpha -> 1   -> CVaR concentrates on the worst scenario (max tail focus).
    Default 0.95 (average worst 5% of scenarios).
    NB. This is the OPPOSITE polarity from the earlier code which treated
    alpha as an inverse tail-probability weight — kept here to stay
    consistent with Wang-Udell notation across the paper.

Solver
------
Preferred: Gurobi (academic license — matches Battery_Congestion_Alleviation
setup with SOLVER_NAME='gurobi', barrier method). Fallback: CLARABEL, then
ECOS. Gurobi is auto-selected if `cvxpy.GUROBI in cvxpy.installed_solvers()`
and `--solver auto` (the default).

Sell-over-buy deadband
----------------------
Validated post-solve; not enforced as an LP constraint. See CLAUDE.md and
battery_bids docstring history for rationale.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass, field, replace as _dc_replace
from pathlib import Path

warnings.filterwarnings("once", message=r".*contains too many subexpressions.*")
warnings.filterwarnings("once", message=r".*Solution may be inaccurate.*")

import cvxpy as cp
import os
CYCLING_COST_EUR_MWH = float(os.environ.get("CYCLING_COST_EUR_MWH", "0"))
import numpy as np
import pandas as pd

from pipeline_utils import add_hard_rerun_flag, can_skip_compute, write_stage_params
from reclear_core import (
    reclear_all, load_scheduled_netimp, slopes_per_hour_for_days,
)
from load_curves_and_drivers import DEFAULT_DATA_ROOT, PRE_EUPHEMIA_ZONES

GUROBI_OPTIONS = {
    "Method": 2,             # barrier
    "Crossover": 0,
    "BarConvTol": 1e-6,
    "FeasibilityTol": 1e-6,
    "OptimalityTol": 1e-6,
    "Threads": 8,
    "NumericFocus": 1,
    "OutputFlag": 0,
}

# Fallback used when barrier fails to converge on the degenerate LPs that
# occur for scarcity clusters + certain σ initial conditions. Dual simplex
# with crossover is slower but numerically robust — barrier without crossover
# can bail with `user_limit` on high-|dMCP| clusters, returning nan for
# players whose LP conditioning happens to sit near the barrier duality gap.
GUROBI_FALLBACK_OPTIONS = {
    **GUROBI_OPTIONS,
    "Method": 1,             # dual simplex
    "Crossover": 1,          # ensure a basic solution
}


@dataclass
class Battery:
    """Per-player battery parameters entering the LP.

    Wang-Udell literal convention:
      lam   in [0, 1]  — mean-CVaR weight. 0 = risk-neutral (E[R] only),
                         1 = pure -CVaR maximization.
      alpha in [0, 1)  — CVaR confidence level. 0 = no tail focus (CVaR = E[loss]),
                         →1 = worst-case tail focus (large alpha = risk-averse).
    """
    p_mw: float
    e_mwh: float
    eta: float
    soc_min: float
    soc_max: float
    soc_initial: float
    lam: float
    alpha: float


@dataclass
class BidSchedule:
    buy: list[np.ndarray]
    sell: list[np.ndarray]
    objective_value: float
    solve_status: str
    solve_time: float
    diagnostics: dict = field(default_factory=dict)


DENSE_MARGIN_EUR = 20.0     # EUR/MWh; extrapolation shoulder on either side.
DENSE_STEP_EUR = 1.0
WIDE_STEP_EUR = 5.0


# ---------------------------------------------------------------------------
# Residual-load-dependent re-pricing of storage sell bids.
#
# De Blauwe, Weiskopf, Gaur, Ardone & Keles (Energy Policy 220, 115620) estimate
# from the anonymised aggregate curves how the bid prices of flexible generation
# rise when residual load (RL) is in the upper percentiles of its annual
# distribution, and embed the result as a bidding rule: an agent forecasts RL,
# infers the scarcity regime, and moves its bid from the price it would have on
# the regular-regime mean curve to the price at the same volume position on the
# scarcity-regime mean curve. These are estimates of bid elevation on the bids
# that form the curve; realised markups of individual firms are not observable
# in the anonymised data.
#
# The same rule is applied here to storage SELL bids. The node values are the
# regime-conditional mean bid prices at +1..+4 GW from the shared reference
# point (10 EUR/MWh) for the German zone, Apr 2024 - Mar 2025 (their Table 7).
# A candidate price b is re-priced to
#     b + rho_rl * sum_q w[t, q] * (f_q(b) - b)
# where f_q maps the regular curve onto the regime-q curve (piecewise linear,
# no uplift below 10 EUR/MWh, constant uplift beyond the last node), and
# w[t, q] is the share of the cluster's member days whose day-ahead RL forecast
# in hour t lies in regime band q. The operator knows the day type, not the
# day, so the expected regime is what it can act on. rho_rl in [0, 1] scales
# the rule; 0 switches it off. A higher re-priced bid clears in fewer price
# scenarios, which is the risk the operator takes on.
# ---------------------------------------------------------------------------
RL_REGIME_PERCENTILES = (90.0, 95.0, 97.5, 99.0)
RL_REGULAR_CURVE = np.array([10.0, 74.47, 94.40, 124.72, 174.67])
RL_SCARCITY_CURVES = np.array([
    [10.0, 84.04, 108.79, 156.07, 318.51],     # RL >= 90th percentile
    [10.0, 87.68, 114.66, 161.78, 357.60],     # RL >= 95th
    [10.0, 92.88, 120.50, 166.74, 391.12],     # RL >= 97.5th
    [10.0, 93.81, 123.68, 174.37, 495.49],     # RL >= 99th
])


def rl_bid_uplift(prices: np.ndarray, regime_weights: np.ndarray) -> np.ndarray:
    """Expected bid-price uplift (EUR/MWh) for candidate `prices` given the
    regime weights of one hour (length 4, bands [90,95), [95,97.5), [97.5,99),
    [99,100]; the remainder is the regular regime with no uplift)."""
    prices = np.asarray(prices, dtype=float)
    out = np.zeros_like(prices)
    for q, w in enumerate(np.asarray(regime_weights, dtype=float)):
        if w <= 0.0:
            continue
        out += w * np.interp(prices, RL_REGULAR_CURVE,
                             RL_SCARCITY_CURVES[q] - RL_REGULAR_CURVE)
    return out


def rl_regime_weights(drivers_csv: Path, member_days: list[str],
                      *, column: str = "Residual Load") -> np.ndarray:
    """Share of `member_days` in each RL scarcity band, per hour: (24, 4).

    Thresholds are the percentiles of the hourly RL distribution of each
    calendar year, as in De Blauwe et al. `drivers_csv` is the stage-0 driver
    panel (hourly, day-ahead forecast based RL).
    """
    df = pd.read_csv(drivers_csv, usecols=["Time_CET", column], parse_dates=["Time_CET"])
    df = df.dropna(subset=[column])
    df["year"] = df["Time_CET"].dt.year
    thr = {y: np.percentile(g[column].to_numpy(), RL_REGIME_PERCENTILES)
           for y, g in df.groupby("year")}
    df["day"] = df["Time_CET"].dt.strftime("%Y%m%d")
    df["hour"] = df["Time_CET"].dt.hour
    df = df[df["day"].isin(set(member_days))]
    weights = np.zeros((24, len(RL_REGIME_PERCENTILES)))
    counts = np.zeros(24)
    for (year, hour), g in df.groupby(["year", "hour"]):
        band = np.searchsorted(thr[year], g[column].to_numpy(), side="right")
        counts[hour] += band.size
        for q in range(1, len(RL_REGIME_PERCENTILES) + 1):
            weights[hour, q - 1] += float((band == q).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(counts[:, None] > 0, weights / counts[:, None], 0.0)
    return weights


def _hour_candidates(
    price_scenarios: np.ndarray,
    *,
    augmentation: str = "none",
    price_grid_min: float = -500.0,
    price_grid_max: float = 4000.0,
) -> list[np.ndarray]:
    """Build the per-hour candidate bid-price set Lambda_t.

    See module docstring for the three augmentation modes. The returned
    arrays are strictly increasing and always contain the observed scenario
    prices for that hour, so `augmentation="none"` reproduces the original
    Wang-Udell restriction bit-for-bit.
    """
    if augmentation not in {"none", "dense", "wide"}:
        raise ValueError(
            f"--candidate-price-augmentation must be 'none', 'dense', or "
            f"'wide'; got {augmentation!r}"
        )
    T = price_scenarios.shape[1]
    out: list[np.ndarray] = []
    for t in range(T):
        observed = np.unique(price_scenarios[:, t])
        if augmentation == "none":
            out.append(observed)
            continue
        if augmentation == "dense":
            lo = float(observed.min()) - DENSE_MARGIN_EUR
            hi = float(observed.max()) + DENSE_MARGIN_EUR
            step = DENSE_STEP_EUR
        else:  # wide
            lo, hi, step = price_grid_min, price_grid_max, WIDE_STEP_EUR
        n_steps = int(np.floor((hi - lo) / step)) + 1
        overlay = lo + step * np.arange(n_steps)
        combined = np.unique(np.concatenate([observed, overlay]))
        out.append(combined)
    return out


def _resolve_solver(solver: str) -> tuple[str, dict]:
    """Return (cvxpy solver constant, kwargs) — Gurobi if available."""
    installed = set(cp.installed_solvers())
    if solver == "auto":
        if "GUROBI" in installed:
            return "GUROBI", {"solver_opts": GUROBI_OPTIONS}
        if "CLARABEL" in installed:
            return "CLARABEL", {}
        return "ECOS", {}
    if solver.upper() == "GUROBI":
        return "GUROBI", {"solver_opts": GUROBI_OPTIONS}
    return solver.upper(), {}


def derive_bids(
    price_scenarios: np.ndarray,
    batt: Battery,
    *,
    solver: str = "auto",
    verbose: bool = False,
    tol_deadband: float = 1e-6,
    candidate_price_augmentation: str = "none",
    price_grid_min: float = -500.0,
    price_grid_max: float = 4000.0,
    soc_end_target: float | None = None,
    k_own_per_hour: np.ndarray | None = None,
    fleet_tiling_tau: float = 1.0,
    rho_id: float = 0.0,
    rho_rl: float = 0.0,
    rl_weights: np.ndarray | None = None,
    soc_constraint: str = "per_scenario",
) -> BidSchedule:
    """Solve the mean-CVaR LP (or QP under price-maker mode) for one battery /
    one cluster.

    Parameters
    ----------
    soc_end_target : float or None
        If set (fractional SoC in [0, 1]), adds the periodic-boundary
        constraint ``soc[:, T] == soc_end_target * batt.e_mwh`` (in the form
        selected by `soc_constraint`). Stage 4 sets it to each player's
        initial SoC, which is what makes the players differ. ``None``
        leaves the end-of-day SoC unconstrained.

    k_own_per_hour : (T,) array, (S, T) array, or None
        Local slope dp/dq (EUR/MWh per MW) of the residual supply-demand
        balance at the anticipated clearing point. Shape (T,) applies the
        same k to every scenario (legacy behaviour, frozen per-cluster
        secant). Shape (S, T) allows the slope to depend on both hour and
        scenario, capturing state-dependent curve steepness: under high
        residual load the empirical curve is steeper, so k rises, and the
        LP self-limits more strongly at scarcity hours. This is the
        mechanism through which Aspect 6 (residual-load-dependent bidding)
        enters — no hard-coded WP4 coefficients, only the physical steepness
        of the raw curve at each (scenario, hour) anchor. When provided, the
        per-scenario objective adds a concave own-impact term
        ``− k[s, t] · (q_sell²[t][s] + q_buy²[t][s])`` per hour t and
        scenario s (LP-scale q), turning the LP into a convex QP.
        ``None`` (default) reproduces the price-taker LP bit-for-bit.

    fleet_tiling_tau : float
        Fleet-tiling factor τ = per_player_real_mw / per_player_lp_mw =
        fleet_capacity_mw / (N_players · per_player_lp_mw). Retained on the
        signature for diagnostics only; the KM anticipation loop already
        aggregates per-player LP bids to fleet scale before re-clearing, so
        multiplying the per-player LP quadratic by τ here would double-count
        the aggregation (fix 2026-07-24 — see project_pmls_double_count.md).
        The LP quadratic is now ``k · q_LP²`` with the factor hard-fixed at 1.

    rho_id : float
        Intraday overlay. Scales the weight on the CVaR term by
        m = max(0.5, 1 − ρ_ID/2); nothing else changes. Because the
        objective can be rescaled, a run at (λ, ρ_ID) is identical to a run
        without overlay at λ' = λ·m / (1 − λ + λ·m): for λ = 0.5 the labels
        off / very_low / low / moderate / high (ρ_ID = 0, 0.25, 0.5, 0.75, 1)
        correspond to λ' = 0.500, 0.467, 0.429, 0.385, 0.333. The overlay
        therefore adds no dimension beyond the risk weight and no intraday
        revenue. An earlier form, a residual value on rejected volume
        (+ ρ_ID·η²·S_DA(s)·q_rt(s)), was dropped on 2026-09-16 because the
        program then bid full capacity at edge prices only to collect it.
    """
    S, T = price_scenarios.shape
    candidates = _hour_candidates(
        price_scenarios,
        augmentation=candidate_price_augmentation,
        price_grid_min=price_grid_min,
        price_grid_max=price_grid_max,
    )
    K = [c.size for c in candidates]

    # Residual-load-dependent re-pricing of sell bids (see rl_bid_uplift). The
    # volumes are still chosen by the program, which knows that a re-priced
    # step clears only in scenarios whose price reaches the higher bid.
    rl_active = bool(rho_rl > 0.0 and rl_weights is not None
                     and float(np.max(rl_weights)) > 0.0)
    if rl_active:
        sell_prices = [candidates[t]
                       + float(rho_rl) * rl_bid_uplift(candidates[t], rl_weights[t])
                       for t in range(T)]
    else:
        sell_prices = candidates

    I_sell = [np.less_equal.outer(sell_prices[t], price_scenarios[:, t]).T.astype(float)
              for t in range(T)]
    I_buy = [np.greater_equal.outer(candidates[t], price_scenarios[:, t]).T.astype(float)
             for t in range(T)]

    q_sell = [cp.Variable(K[t], nonneg=True) for t in range(T)]
    q_buy = [cp.Variable(K[t], nonneg=True) for t in range(T)]
    soc = cp.Variable((S, T + 1))
    tau = cp.Variable()
    z = cp.Variable(S, nonneg=True)

    constraints: list[cp.Constraint] = []
    sell_cleared = [I_sell[t] @ q_sell[t] for t in range(T)]
    buy_cleared = [I_buy[t] @ q_buy[t] for t in range(T)]

    constraints.append(soc[:, 0] == batt.soc_initial * batt.e_mwh)
    for t in range(T):
        constraints.append(
            soc[:, t + 1]
            == soc[:, t] + batt.eta * buy_cleared[t] - sell_cleared[t] / batt.eta
        )
    # State-of-charge feasibility.
    #   "per_scenario" (default, behaviour of all runs so far): bounds and the
    #       end-of-day target hold in every price scenario. Volumes that clear
    #       in only some scenarios then leave the end-of-day state off target
    #       in the others, so the program places almost all volume on the
    #       lowest sell / highest buy candidate, i.e. price-inelastic bids.
    #   "expected_end": bounds in every scenario, end-of-day target on average.
    #   "expected": bounds and the end-of-day target hold for the scenario-
    #       averaged trajectory, which is the Wang-Udell formulation (their s_t
    #       is the expected state of charge). Price-contingent bids are then
    #       admissible; infeasible realisations are capped in the re-clear.
    if soc_constraint == "expected":
        soc_mean = cp.sum(soc, axis=0) / S
        constraints.append(soc_mean >= batt.soc_min * batt.e_mwh)
        constraints.append(soc_mean <= batt.soc_max * batt.e_mwh)
        if soc_end_target is not None:
            constraints.append(soc_mean[T] == soc_end_target * batt.e_mwh)
    elif soc_constraint == "per_scenario":
        constraints.append(soc >= batt.soc_min * batt.e_mwh)
        constraints.append(soc <= batt.soc_max * batt.e_mwh)
        if soc_end_target is not None:
            constraints.append(soc[:, T] == soc_end_target * batt.e_mwh)
    elif soc_constraint == "expected_end":
        # Physical bounds in every scenario, end-of-day target on average.
        # Keeps every realised trajectory feasible while letting cleared
        # volumes, and hence the end-of-day state, differ across scenarios.
        constraints.append(soc >= batt.soc_min * batt.e_mwh)
        constraints.append(soc <= batt.soc_max * batt.e_mwh)
        if soc_end_target is not None:
            constraints.append(cp.sum(soc[:, T]) / S == soc_end_target * batt.e_mwh)
    else:
        raise ValueError(f"unknown soc_constraint: {soc_constraint!r}")
    for t in range(T):
        constraints.append(cp.sum(q_sell[t]) <= batt.p_mw)
        constraints.append(cp.sum(q_buy[t]) <= batt.p_mw)

    # Vectorised per-scenario linear DA revenue. Each hour contributes an
    # (S,) vector: price_scenarios[:, t] elementwise * (sell_cleared[t] -
    # buy_cleared[t]). Summed across hours → (S,) revenue vector.
    # This avoids the O(S·T) subexpression explosion of the earlier
    # double Python loop, which blew up CVXPY compile time at S≥100.
    R_linear = cp.multiply(
        price_scenarios[:, 0], sell_cleared[0] - buy_cleared[0]
    )
    for t in range(1, T):
        R_linear = R_linear + cp.multiply(
            price_scenarios[:, t], sell_cleared[t] - buy_cleared[t]
        )
    # Cycling cost per MWh discharged (environment variable
    # CYCLING_COST_EUR_MWH, default 0 = the main runs), the same cost as in
    # the cycling-cost sensitivity of the central part.
    if CYCLING_COST_EUR_MWH > 0.0:
        for t in range(T):
            R_linear = R_linear - CYCLING_COST_EUR_MWH * sell_cleared[t]

    # Price-maker own-impact quadratic (optional). Concave in q; keeps the
    # problem convex. Applied per scenario s per hour t as
    #   − k[s, t] · (sell_cleared[t][s]² + buy_cleared[t][s]²)
    # on LP-scale q. The k array can be (T,) (legacy: same k every scenario)
    # or (S, T) (state-dependent k, Aspect 6: k rises where the empirical
    # residual-supply curve is steeper, i.e. at high residual load).
    # Fix 2026-07-24: the LP-quadratic factor is hard-fixed at 1.0 (was
    # fleet_tiling_tau τ). The KM anticipation loop already aggregates
    # per-player LP bids to fleet scale before re-clearing, so multiplying
    # by τ here double-counts the aggregation (see
    # project_pmls_double_count.md).
    LP_QUAD_TAU = 1.0
    price_maker_active = (
        k_own_per_hour is not None
        and float(np.nanmax(np.asarray(k_own_per_hour, dtype=float))) > 0.0
    )
    if price_maker_active:
        k_arr = np.asarray(k_own_per_hour, dtype=float)
        if k_arr.ndim == 1:
            if k_arr.shape != (T,):
                raise ValueError(
                    f"k_own_per_hour 1D must have shape (T={T},), got {k_arr.shape}"
                )
            k_st = np.tile(k_arr[None, :], (S, 1))
        elif k_arr.ndim == 2:
            if k_arr.shape != (S, T):
                raise ValueError(
                    f"k_own_per_hour 2D must have shape (S={S}, T={T}), got {k_arr.shape}"
                )
            k_st = k_arr
        else:
            raise ValueError(
                f"k_own_per_hour must be 1D or 2D, got ndim={k_arr.ndim}"
            )
        k_st = np.where(np.isfinite(k_st) & (k_st > 0.0), k_st, 0.0)
        quad_scen = 0
        for t in range(T):
            k_col = k_st[:, t]  # (S,)
            if not np.any(k_col > 0.0):
                continue
            quad_scen = quad_scen + cp.multiply(
                k_col * LP_QUAD_TAU,
                cp.square(sell_cleared[t]) + cp.square(buy_cleared[t]),
            )
        R = R_linear - quad_scen
    else:
        R = R_linear

    # Intraday-market option-value (Aspect 5, 2026-09-16 rev 2). ρ_ID > 0
    # reduces the effective CVaR risk penalty proportionally, encoding that
    # DA tail losses are cushioned by ID rescue. This is analytically
    # cleaner than the earlier "residual-value on rejected volume"
    # formulation, which produced a pathological "phantom volume" strategy
    # (LP bids full capacity at edge prices purely to claim rescue on
    # rejected volume, with no coupling to actual dispatch). CVaR shrinkage
    # preserves LP exactness (no new variables), preserves Wang-Udell (no
    # new objective coupling to prices), and delivers exactly the intended
    # "slightly more risk-tolerant DA bidding" behaviour: the tail penalty
    # is softer so the LP admits slightly wider bid ranges. See
    # project_id_option_calibration.md.
    #
    # Effective mean-CVaR weight under ρ_ID:
    #   objective = (1-λ) · E[R] − (1 - ρ_ID/2) · λ · CVaR_α(loss)
    # At ρ_ID = 0.5 (headline), tail penalty reduced 25%. At ρ_ID = 1.0,
    # tail penalty reduced 50%. Never below 50% — ID does not eliminate
    # tail risk, only cushions it.
    id_active = bool(rho_id > 0.0)
    lam_effective_multiplier = max(0.5, 1.0 - float(rho_id) / 2.0)

    constraints.append(z >= -R - tau)
    if batt.alpha >= 1.0:
        raise ValueError(
            f"alpha must be strictly less than 1 (got {batt.alpha}); "
            "alpha=1 yields a degenerate 1/0 CVaR weight under Wang-Udell literal convention."
        )
    cvar = tau + (1.0 / ((1.0 - batt.alpha) * S)) * cp.sum(z)
    lam_effective = batt.lam * lam_effective_multiplier
    objective = cp.Maximize((1.0 - batt.lam) * cp.sum(R) / S - lam_effective * cvar)
    problem = cp.Problem(objective, constraints)

    solver_name, solver_kwargs = _resolve_solver(solver)

    t0 = time.perf_counter()
    fallback_used = False
    first_error = None
    try:
        if solver_name == "GUROBI":
            problem.solve(solver=cp.GUROBI, verbose=verbose,
                          **GUROBI_OPTIONS)
        else:
            problem.solve(solver=solver_name, verbose=verbose)
    except cp.error.SolverError as exc:
        first_error = exc
    # 2026-10-16: on the Spanish day type 1 Gurobi's presolve leaves the
    # barrier with "Unknown termination status" (0 iterations), which cvxpy
    # raises as a SolverError. Under Gurobi such an error goes to the
    # fallback chain below instead of ending the solve.
    if first_error is not None and solver_name != "GUROBI":
        solve_time = time.perf_counter() - t0
        return BidSchedule(
            buy=[np.empty((0, 2)) for _ in range(T)],
            sell=[np.empty((0, 2)) for _ in range(T)],
            objective_value=float("nan"),
            solve_status=f"solver_error:{first_error}",
            solve_time=solve_time,
            diagnostics={"solver": solver_name},
        )

    # Retry if barrier stopped short of optimal or raised. Under price-taker LP
    # we fall back to dual simplex + crossover; under the price-maker QP dual
    # simplex is not applicable, so we re-solve barrier at the highest NumericFocus.
    if (solver_name == "GUROBI"
            and (first_error is not None
                 or problem.status not in ("optimal", "optimal_inaccurate"))):
        fallback_used = True
        if price_maker_active:
            # 2026-10-15: on the two-hour units the barrier QP of the largest
            # day type stops on its iteration limit (`user_limit`) for most
            # operator types. The chain tries, in order, barrier without
            # presolve, then the same with the cone convergence tolerance
            # relaxed to 1e-5 (2026-10-16: the only settings that solve the
            # Spanish day type 1 to optimality; the first is optimal on 4
            # threads but not on 2, the second on both, objectives within
            # 2e-6), the earlier fallback, the homogeneous barrier with a
            # higher iteration limit, and dual simplex; the first optimal
            # solution is kept.
            fallback_chain = [
                {**GUROBI_OPTIONS, "Presolve": 0, "NumericFocus": 3},
                {**GUROBI_OPTIONS, "Presolve": 0, "NumericFocus": 3,
                 "BarQCPConvTol": 1e-5},
                {**GUROBI_OPTIONS, "NumericFocus": 3, "BarConvTol": 1e-5},
                {**GUROBI_OPTIONS, "NumericFocus": 3, "BarConvTol": 1e-5,
                 "BarHomogeneous": 1, "BarIterLimit": 10000},
                {**GUROBI_OPTIONS, "Method": 1, "NumericFocus": 2},
            ]
        else:
            fallback_chain = [GUROBI_FALLBACK_OPTIONS]
        fallback_errors = []
        for opts in fallback_chain:
            try:
                problem.solve(solver=cp.GUROBI, verbose=verbose, **opts)
            except cp.error.SolverError as exc:
                fallback_errors.append(str(exc))
                continue
            if problem.status in ("optimal", "optimal_inaccurate"):
                break
        if (fallback_errors and len(fallback_errors) == len(fallback_chain)):
            solve_time = time.perf_counter() - t0
            return BidSchedule(
                buy=[np.empty((0, 2)) for _ in range(T)],
                sell=[np.empty((0, 2)) for _ in range(T)],
                objective_value=float("nan"),
                solve_status=f"solver_error_after_fallback:{fallback_errors[-1]}",
                solve_time=solve_time,
                diagnostics={"solver": solver_name, "fallback": "chain"},
            )

    solve_time = time.perf_counter() - t0

    if problem.status not in ("optimal", "optimal_inaccurate"):
        return BidSchedule(
            buy=[np.empty((0, 2)) for _ in range(T)],
            sell=[np.empty((0, 2)) for _ in range(T)],
            objective_value=float("nan"),
            solve_status=str(problem.status),
            solve_time=solve_time,
            diagnostics={"solver": solver_name,
                          "fallback_attempted": fallback_used},
        )

    buy_out: list[np.ndarray] = []
    sell_out: list[np.ndarray] = []
    for t in range(T):
        qb = np.asarray(q_buy[t].value).ravel()
        qs = np.asarray(q_sell[t].value).ravel()
        buy_out.append(_pack_steps(candidates[t], qb))
        sell_out.append(_pack_steps(sell_prices[t], qs))

    deadband_ok = True
    for t in range(T):
        if buy_out[t].size and sell_out[t].size:
            max_buy_price = float(buy_out[t][:, 0].max())
            min_sell_price = float(sell_out[t][:, 0].min())
            if max_buy_price > min_sell_price + tol_deadband:
                deadband_ok = False
                break

    # Expected DA cash revenue per scenario, before the mean-CVaR blend and
    # before the price-maker quadratic penalty. This is the honest cash driver
    # for downstream NPV — problem.value is the risk-adjusted LP objective
    # (1-λ)·E[R] − λ·CVaR_α(-R) with R = R_linear − quadratic, which double-
    # discounts the cash for NPV purposes.
    try:
        r_linear_vals = np.asarray(R_linear.value, dtype=float).ravel()
        expected_cash_revenue = float(np.mean(r_linear_vals))
    except Exception:
        expected_cash_revenue = float("nan")
    if price_maker_active:
        try:
            quad_vals = np.asarray(quad_scen.value, dtype=float).ravel()
            expected_quadratic_penalty = float(np.mean(quad_vals))
        except Exception:
            expected_quadratic_penalty = float("nan")
    else:
        expected_quadratic_penalty = 0.0

    # ID cushion is a CVaR-weight multiplier (no new decision variables).
    # Diagnostic reports the effective CVaR weight and the shrinkage.
    lam_effective_reported = float(batt.lam * lam_effective_multiplier)

    if price_maker_active:
        k_diag = np.asarray(k_own_per_hour, dtype=float)
        k_finite = k_diag[np.isfinite(k_diag) & (k_diag > 0)]
        k_own_mean = float(np.mean(k_finite)) if k_finite.size else 0.0
        k_own_max = float(np.max(k_finite)) if k_finite.size else 0.0
        k_own_p50 = float(np.percentile(k_finite, 50)) if k_finite.size else 0.0
        k_own_p95 = float(np.percentile(k_finite, 95)) if k_finite.size else 0.0
        k_own_p99 = float(np.percentile(k_finite, 99)) if k_finite.size else 0.0
        k_shape = str(list(k_diag.shape))
    else:
        k_own_mean = None
        k_own_max = None
        k_own_p50 = None
        k_own_p95 = None
        k_own_p99 = None
        k_shape = None

    return BidSchedule(
        buy=buy_out,
        sell=sell_out,
        objective_value=float(problem.value),
        solve_status=str(problem.status),
        solve_time=solve_time,
        diagnostics={
            "solver": solver_name,
            "S": S, "T": T,
            "K_max": int(max(K)), "K_mean": float(np.mean(K)),
            "deadband_respected": deadband_ok,
            "fallback_used": fallback_used,
            "price_maker_active": bool(price_maker_active),
            "fleet_tiling_tau": float(fleet_tiling_tau) if price_maker_active else None,
            "k_shape": k_shape,
            "k_own_mean": k_own_mean,
            "k_own_max": k_own_max,
            "k_own_p50": k_own_p50,
            "k_own_p95": k_own_p95,
            "k_own_p99": k_own_p99,
            "id_active": id_active,
            "rho_id": float(rho_id) if id_active else 0.0,
            "rl_active": rl_active,
            "rho_rl": float(rho_rl) if rl_active else 0.0,
            "rl_mean_uplift_eur_mwh": (
                float(np.mean([np.mean(sell_prices[t] - candidates[t])
                               for t in range(T) if candidates[t].size]))
                if rl_active else 0.0),
            "lam_nominal": float(batt.lam),
            "lam_effective": lam_effective_reported,
            "lam_cushion_multiplier": float(lam_effective_multiplier),
            "expected_cash_revenue_eur": expected_cash_revenue,
            "expected_quadratic_penalty_eur": expected_quadratic_penalty,
        },
    )


def _pack_steps(prices: np.ndarray, quantities: np.ndarray,
                *, min_qty: float = 1e-6) -> np.ndarray:
    mask = quantities > min_qty
    if not mask.any():
        return np.empty((0, 2), dtype=float)
    return np.column_stack([prices[mask], quantities[mask]])


def save_bid_schedule(path: Path, schedule: BidSchedule) -> None:
    """Write canonical JSON at `path` and a human-readable CSV sibling.

    The CSV (`path.with_suffix('.csv')`) is a tidy long-form table
    (hour, side, price_eur_per_mwh, qty_mwh) suitable for pandas / Excel.
    JSON remains the source of truth for downstream loaders.
    """
    payload = {
        "objective_value": schedule.objective_value,
        "solve_status": schedule.solve_status,
        "solve_time": schedule.solve_time,
        "diagnostics": schedule.diagnostics,
    }
    for t in range(24):
        payload[f"buy_{t:02d}"] = schedule.buy[t].tolist()
        payload[f"sell_{t:02d}"] = schedule.sell[t].tolist()
    path.write_text(json.dumps(payload, indent=2))

    rows: list[str] = ["hour,side,price_eur_per_mwh,qty_mwh"]
    for t in range(24):
        for price, qty in schedule.buy[t]:
            rows.append(f"{t},buy,{price},{qty}")
        for price, qty in schedule.sell[t]:
            rows.append(f"{t},sell,{price},{qty}")
    path.with_suffix(".csv").write_text("\n".join(rows) + "\n")


def load_bid_schedule(path: Path) -> BidSchedule:
    data = json.loads(path.read_text())
    buy = [np.asarray(data[f"buy_{t:02d}"], dtype=float) for t in range(24)]
    sell = [np.asarray(data[f"sell_{t:02d}"], dtype=float) for t in range(24)]
    return BidSchedule(
        buy=buy, sell=sell,
        objective_value=data["objective_value"],
        solve_status=data["solve_status"],
        solve_time=data["solve_time"],
        diagnostics=data["diagnostics"],
    )


def _resolve_e_mwh(b: dict, p_mw: float,
                   duration_h_override: float | None = None) -> float:
    """Compute per-player energy capacity from config.

    Preferred path: e_mwh = p_mw × duration_h (duration_h is the standard
    BESS spec, e.g. 1h/2h/4h). Legacy path: raw `battery.e_mwh` field.
    Precedence: duration_h_override → battery.duration_h → battery.e_mwh
    → default (1h).
    """
    if duration_h_override is not None:
        return float(p_mw) * float(duration_h_override)
    if "duration_h" in b:
        return float(p_mw) * float(b["duration_h"])
    if "e_mwh" in b:
        return float(b["e_mwh"])
    return float(p_mw) * 1.0


def _battery_from_config(
    cfg: dict,
    *,
    p_mw_override: float | None = None,
    duration_h_override: float | None = None,
    lam_override: float | None = None,
    alpha_override: float | None = None,
) -> Battery:
    """Build a Battery from config with optional CLI overrides.

    Reads `battery.lambda` and `battery.alpha` under Wang-Udell literal
    convention (see module docstring). Legacy keys `battery.theta` and the
    old `battery.alpha` (inverse tail-probability weight) are no longer
    supported — the config file has been migrated.

    Energy capacity is derived from `battery.duration_h` (× p_mw) rather
    than a raw `e_mwh`; see `_resolve_e_mwh` for precedence.
    """
    b = cfg.get("battery", {})
    p_mw = float(p_mw_override if p_mw_override is not None else b.get("p_mw", 250.0))
    return Battery(
        p_mw=p_mw,
        e_mwh=_resolve_e_mwh(b, p_mw, duration_h_override),
        eta=float(b.get("eta", 0.95)),
        soc_min=float(b.get("soc_min", 0.05)),
        soc_max=float(b.get("soc_max", 0.95)),
        soc_initial=float(b.get("soc_initial", 0.5)),
        lam=float(lam_override if lam_override is not None else b.get("lambda", 0.5)),
        alpha=float(alpha_override if alpha_override is not None else b.get("alpha", 0.95)),
    )


# ============================================================================
# KM-damped iterated best-response loop (stage 4 core).
# ============================================================================

def build_player_batteries(
    batt_template: Battery,
    *,
    n_players: int,
    soc_mode: str,
    sigma_list: list[float],
    sigma_single: float,
) -> list[Battery]:
    """Build N per-player Battery objects with heterogeneous or homogeneous
    initial SoC. All players share the same LP-scale power/energy from the
    template (per-player capacity); only soc_initial differs."""
    if soc_mode == "homogeneous":
        sigmas = [float(sigma_single)] * int(n_players)
    elif soc_mode == "heterogeneous":
        if len(sigma_list) != n_players:
            # Space evenly across [min, max] of the list if length mismatch.
            lo, hi = float(min(sigma_list)), float(max(sigma_list))
            sigmas = (np.linspace(lo, hi, n_players)
                      if n_players > 1 else [0.5 * (lo + hi)]).tolist()
        else:
            sigmas = [float(s) for s in sigma_list]
    else:
        raise ValueError(f"soc_mode must be 'homogeneous' or 'heterogeneous', got {soc_mode!r}")
    return [_dc_replace(batt_template, soc_initial=float(s)) for s in sigmas]


def combine_and_scale_ladders(
    per_player_scheds: list[BidSchedule],
    *,
    per_player_lp_mw: float,
    fleet_capacity_mw: float,
) -> BidSchedule:
    """Aggregate N per-player ladders into one fleet-scale ladder.

    Each player represents (fleet_capacity_mw / N) MW of real capacity. Their
    LP-scale ladders (bid quantities in units of per_player_lp_mw) are scaled
    by (fleet_capacity_mw / N) / per_player_lp_mw, then summed per hour.

    Same-price entries across players are merged (quantities summed). The
    resulting schedule is a valid single-ladder BidSchedule that downstream
    reclear code treats as a fleet-sized battery of capacity fleet_capacity_mw.
    """
    N = len(per_player_scheds)
    if N == 0:
        raise ValueError("combine_and_scale_ladders: empty schedule list")
    per_player_real_mw = fleet_capacity_mw / N
    scale = per_player_real_mw / per_player_lp_mw if per_player_lp_mw > 0 else 0.0

    T = 24
    combined_buy: list[np.ndarray] = []
    combined_sell: list[np.ndarray] = []
    for t in range(T):
        for side, out_list in (("buy", combined_buy), ("sell", combined_sell)):
            stacked = []
            for s in per_player_scheds:
                pq = getattr(s, side)[t]
                if pq.size == 0:
                    continue
                scaled = np.column_stack([pq[:, 0], pq[:, 1] * scale])
                stacked.append(scaled)
            if not stacked:
                out_list.append(np.zeros((0, 2)))
                continue
            arr = np.vstack(stacked)
            prices, inv = np.unique(arr[:, 0], return_inverse=True)
            qtys = np.zeros_like(prices)
            np.add.at(qtys, inv, arr[:, 1])
            out_list.append(np.column_stack([prices, qtys]))

    total_obj = float(sum(s.objective_value * scale for s in per_player_scheds
                          if np.isfinite(s.objective_value)))
    return BidSchedule(
        buy=combined_buy,
        sell=combined_sell,
        objective_value=total_obj,
        solve_status="aggregate_fleet",
        solve_time=float(sum(s.solve_time for s in per_player_scheds)),
        diagnostics={
            "n_players": N,
            "per_player_lp_mw": float(per_player_lp_mw),
            "per_player_real_mw": float(per_player_real_mw),
            "total_capacity_mw": float(fleet_capacity_mw),
            "sigmas": [float(s.diagnostics.get("sigma_initial", np.nan))
                        for s in per_player_scheds],
        },
    )


def _representative_dates(
    representative_mode: str,
    member_days: list[str],
    medoid_date: str,
) -> list[str]:
    if representative_mode == "medoid":
        return [medoid_date]
    if representative_mode == "member_days":
        return list(member_days)
    raise ValueError(f"unknown representative_mode: {representative_mode!r}")


def _fleet_battery(
    batt_template: Battery,
    *,
    per_player_lp_mw: float,
    fleet_capacity_mw: float,
    sigma_mean: float,
) -> Battery:
    """Battery object representing the aggregate fleet for reclearing.

    p_mw = fleet_capacity_mw, e_mwh scaled proportionally, soc_initial =
    average of the per-player sigmas so aggregate starting energy matches
    the sum of per-player initial energies.
    """
    scale = fleet_capacity_mw / per_player_lp_mw if per_player_lp_mw > 0 else 1.0
    return _dc_replace(
        batt_template,
        p_mw=float(fleet_capacity_mw),
        e_mwh=float(batt_template.e_mwh * scale),
        soc_initial=float(sigma_mean),
    )


def iterate_best_response_cluster(
    scenarios_raw: np.ndarray,
    batts: list[Battery],
    *,
    zone: str,
    member_days: list[str],
    medoid_date: str,
    per_player_lp_mw: float,
    fleet_capacity_mw: float,
    n_iter: int,
    fp_tol: float,
    damping_gamma: float,
    representative_mode: str,
    data_root: Path,
    solver: str,
    net_import_series: pd.Series | None,
    price_cap: float,
    price_floor: float,
    candidate_price_augmentation: str,
    price_grid_min: float,
    price_grid_max: float,
    price_maker_mode: str = "off",
    slope_epsilon_mw: float = 0.0,
    slope_cap_eur_per_mwh_per_mw: float = 0.5,
    km_stabilisation: str = "off",
    cv_theta: float = 1.0,
    anticipation_mode: str = "full",
    rho_id: float = 0.0,
    central_capacity_mw: float = 0.0,
    loo_scale_fix: bool = True,
    rho_rl: float = 0.0,
    rl_weights: np.ndarray | None = None,
    soc_constraint: str = "per_scenario",
) -> dict:
    """One cluster's iterated best-response iteration under KM damping.

    central_capacity_mw > 0 adds a centrally dispatched storage share to every
    anticipation re-clear: after the strategic bids are embedded, the central
    share is scheduled to maximise total surplus on the day's curves
    (central_dispatch.py). The strategic players then anticipate the price
    shift caused by their rivals AND by the central share's response.

    loo_scale_fix sizes the battery used in the leave-one-out re-clear to the
    rivals' capacity. Without it the rivals' bids, already scaled to
    (N-1)/N of the fleet by combine_and_scale_ladders, are scaled by (N-1)/N a
    second time inside clear_day_with_bids, so the anticipated shift is
    understated. On by default; switch off only to reproduce runs made before
    2026-10-12 (run tags without the _lf suffix).

    rho_rl, rl_weights: residual-load-dependent re-pricing of sell bids, see
    rl_bid_uplift.

    anticipation_mode ∈ {"full", "leave_one_out"}:
      - "full" (default, back-compat): each player anticipates the aggregate
        of ALL N players tiled to fleet scale, so each player's own bid
        contributes 1/N to the shift it reacts to (over-withholding at
        large fleets; exploration runs E1-E5).
      - "leave_one_out": each player i anticipates the aggregate of the
        OTHER N-1 players only, tiled to (N-1)/N of fleet scale. A best
        response to the rivals alone. Costs N reclears per KM iteration
        instead of 1 (~5× compute). Emits per-player dmcp shift and
        convergence traces.

    Anticipation scheme (aggregate-conjecture): each player anticipates that
    the fleet (all N players tiled to fleet scale) will shift day-ahead prices
    by an anticipated dMCP profile. Player i best-responds to the shifted
    scenarios; damping is applied to the anticipated dMCP feedback (not to the
    bids). The scenario-wide shift is the *mean* of the anticipated dMCP
    surface across representative days (in medoid mode n_dates=1, so the
    mean is the medoid day's own profile).

    km_stabilisation controls how γ evolves across iterations:
      "off" (default)        γ held constant at damping_gamma.
      "adaptive_gamma"       Armijo-style halving: if sup-norm of the
                             current step exceeds the previous step's
                             sup-norm, halve γ for the next step (clipped
                             at γ_min = 0.02); on clean contraction
                             (sup-norm < 0.75×previous), grow γ back
                             toward damping_gamma by ×1.25. Rescues the
                             non-contracting cluster pathologies seen at
                             15–20 GW without hand-tuning γ per cluster.
                             Source: Hobbs-Metzler-Pang 2000 IEEE TPS.

    cv_theta ∈ (0, 1] is the conjectural-variation share on the aggregate
    anticipation feedback. Each player prices in only θ·dmcp_shift, i.e.
    only fraction θ of the fleet's expected impact is treated as
    strategically internalised; the rest is treated as unpriced by the
    individual bidder. θ=1.0 (default) recovers the full aggregate-
    conjecture Cournot iterate; θ=0 recovers the Wang-Udell price-taker
    LP. Keep θ = 1: using θ < 1 as a calibration device was tried and
    rejected (2026-08-05, runs calib_* and headline_*_theta_*); the
    over-withholding it was meant to cure is removed structurally by
    leave-one-out anticipation.

    Convention:
      iteration 0 = no anticipation, each player solves LP against raw prices
      iteration k (k>=1) = solve LP against raw + damped_anticipated_dmcp
      convergence: max|dmcp_k - dmcp_{k-1}| < fp_tol (sup-norm); RMS is also
        emitted for diagnostic separation of bulk vs single-hour convergence.
        NB the test is on the DAMPED step γ·|T(x) − x|. With the adaptive
        step at its floor γ = 0.02, a step of 0.1 EUR/MWh still leaves a
        fixed-point residual of 5 EUR/MWh; report step/γ, as
        analyze_grid_results.py does, when stating how close a run is.
      n_iter = 1 stops after iteration 0, which is solved without the
        own-impact term: the price-taking, no-anticipation limit.

    Price-maker own-impact term (when price_maker_mode != "off"): k_t is a
    frozen per-cluster secant, anchored at the pre-battery baseline MCP and
    probed over ±slope_band_mw (default: fleet_capacity_mw when
    slope_epsilon_mw<=0). Computed once at iteration 0 and held constant
    for the rest of the KM loop; prevents the pmls QP from chasing its own
    tail into trading collapse (2026-07-22 fix, see
    reference_km_stabilisation_lit.md).

    Returns a dict with per-player BidSchedules, the fleet-aggregate schedule,
    per-iteration solve_stats and convergence trace, and the last anticipated
    baseline/counterfactual/dMCP arrays over representative days.
    """
    N = len(batts)
    dates = _representative_dates(representative_mode, member_days, medoid_date)
    n_dates = len(dates)

    sigma_mean = float(np.mean([b.soc_initial for b in batts]))
    batt_fleet = _fleet_battery(
        batts[0], per_player_lp_mw=per_player_lp_mw,
        fleet_capacity_mw=fleet_capacity_mw, sigma_mean=sigma_mean,
    )

    # Fleet-tiling factor τ enters the per-player QP as the coefficient that
    # scales the player's LP-scale bid quantity into the physical fleet quantity
    # that moves the market. See derive_bids docstring.
    per_player_real_mw = fleet_capacity_mw / N if N > 0 else 0.0
    fleet_tiling_tau = (per_player_real_mw / per_player_lp_mw
                        if per_player_lp_mw > 0 else 0.0)

    def _best_response(scenarios,
                       k_own_per_hour: np.ndarray | None) -> list[BidSchedule]:
        """Solve each player's LP. `scenarios` is either a single (S, T) array
        (all players use it — 'full' mode) or a list of N (S, T) arrays
        (one per player — 'leave_one_out' mode)."""
        out: list[BidSchedule] = []
        per_player_scenarios = (
            scenarios if isinstance(scenarios, list) else [scenarios] * len(batts)
        )
        for i, batt_i in enumerate(batts):
            sched = derive_bids(
                per_player_scenarios[i], batt_i, solver=solver,
                candidate_price_augmentation=candidate_price_augmentation,
                price_grid_min=price_grid_min, price_grid_max=price_grid_max,
                soc_end_target=batt_i.soc_initial,
                k_own_per_hour=k_own_per_hour,
                fleet_tiling_tau=fleet_tiling_tau,
                rho_id=rho_id,
                rho_rl=rho_rl,
                rl_weights=rl_weights,
                soc_constraint=soc_constraint,
            )
            sched.diagnostics.update({
                "player_index": int(i),
                "sigma_initial": float(batt_i.soc_initial),
            })
            out.append(sched)
        return out

    # Frozen-secant band. Sentinel epsilon<=0 → auto to fleet_capacity_mw, so
    # k is the secant over the true quantity range the fleet crosses. Per the
    # 2026-07-22 lit review (see reference_km_stabilisation_lit.md): local
    # ε-probes on raw EPEX step curves either understate (flat segment) or
    # explode (step edge), and re-probing at the iterate's shifted MCP causes
    # the pmls QP to chase its own tail into trading collapse.
    slope_band_mw = (float(slope_epsilon_mw) if slope_epsilon_mw > 0
                     else float(fleet_capacity_mw))

    def _slopes_per_scenario_hour() -> tuple[np.ndarray | None, dict]:
        """Per-(scenario, hour) own-impact slope k[s, t] with shape (S, T),
        anchored at each scenario's raw realised MCP and computed as a
        secant over ±slope_band_mw around it. Called ONCE at iteration 0
        and held constant across the KM loop (frozen anchor, 2026-07-22
        stability fix; see reference_km_stabilisation_lit.md).

        Uses each member day's raw MCP as the anchor (scenarios_raw[s, t]),
        so k varies with hour AND scenario. This is Aspect 6's mechanism
        embedded through the physical steepness of the empirical curve:
        under high residual load the empirical curve is steeper, giving a
        larger local slope, giving a larger k, giving stronger LP self-
        limiting at scarcity hours. No hard-coded WP4 coefficients — the
        curve steepness itself carries the mechanism (2026-09-16 design).

        Returns (k[S, T], stats). When price_maker_mode == "off", returns
        (None, {"active": False}) — derive_bids then reduces to the LP.
        """
        if price_maker_mode == "off":
            return None, {"active": False}
        S_lp, T_lp = scenarios_raw.shape
        # Probe at each member day's realised MCP if member_days is provided
        # (natural pairing since scenarios_raw[s, :] = member_day s prices).
        # Fallback: use representative dates and broadcast to (S, T).
        if member_days and len(member_days) == S_lp:
            probe_dates = list(member_days)
            probe_mcp = scenarios_raw
        else:
            probe_dates = list(dates)
            # Anchor at first row of scenarios; will be broadcast below.
            probe_mcp = scenarios_raw[:len(probe_dates), :]
        k_raw = slopes_per_hour_for_days(
            zone, probe_dates, probe_mcp, slope_band_mw,
            data_root=data_root, net_import_series=net_import_series,
        )  # (len(probe_dates), T)
        if k_raw.shape[0] != S_lp:
            # Broadcast: use mean of what we probed for all S scenarios.
            with np.errstate(invalid="ignore"):
                k_mean_over_probes = np.nanmean(k_raw, axis=0)  # (T,)
            k_raw = np.tile(k_mean_over_probes[None, :], (S_lp, 1))
        # Non-negative clip + defensive numerical cap. The cap is expected to
        # be non-binding in normal hours (empirical p99 well below 0.5); it
        # exists to defend the solver against step-straddle artefacts on
        # cliff-scarcity hours (see project_id_option_calibration.md context
        # and 2026-07-24 pmls_double_count for cap justification).
        n_defined = int(np.sum(np.isfinite(k_raw)))
        finite_over_cap = np.isfinite(k_raw) & (k_raw > slope_cap_eur_per_mwh_per_mw)
        n_clipped = int(np.sum(finite_over_cap))
        k_clipped = np.clip(k_raw, 0.0, slope_cap_eur_per_mwh_per_mw)
        k_st = np.where(np.isfinite(k_clipped), k_clipped, 0.0)  # (S, T)
        k_flat = k_st[k_st > 0]
        stats = {
            "active": True,
            "mode": price_maker_mode,
            "anchor": "per_scenario_raw_mcp",
            "band_mw": float(slope_band_mw),
            "epsilon_mw": float(slope_epsilon_mw),
            "cap": float(slope_cap_eur_per_mwh_per_mw),
            "fleet_tiling_tau": float(fleet_tiling_tau),
            "shape": [int(k_st.shape[0]), int(k_st.shape[1])],
            "k_mean": float(np.mean(k_flat)) if k_flat.size else 0.0,
            "k_max": float(np.max(k_flat)) if k_flat.size else 0.0,
            "k_p50": float(np.percentile(k_flat, 50)) if k_flat.size else 0.0,
            "k_p95": float(np.percentile(k_flat, 95)) if k_flat.size else 0.0,
            "k_p99": float(np.percentile(k_flat, 99)) if k_flat.size else 0.0,
            "clip_rate": (n_clipped / n_defined) if n_defined > 0 else 0.0,
            "n_defined": n_defined,
        }
        return k_st, stats

    central_lp = None
    if central_capacity_mw > 0.0:
        from central_dispatch import CentralLP, reclear_with_central
        duration_h_fleet = (batt_fleet.e_mwh / batt_fleet.p_mw
                            if batt_fleet.p_mw > 0 else 1.0)
        central_lp = CentralLP(
            central_capacity_mw, central_capacity_mw * duration_h_fleet,
            batt_fleet.eta, batt_fleet.soc_min, batt_fleet.soc_max,
            sigma_mean, 40,
        )

    def _reclear(agg_sched: BidSchedule, ref_mw: float,
                 batt_ref: Battery) -> tuple[np.ndarray, np.ndarray]:
        """Baseline and counterfactual prices over the representative days.

        With a centrally dispatched share the counterfactual includes that
        share's surplus-maximising response to the strategic bids.
        """
        if central_lp is None:
            base_, counter_, _surp = reclear_all(
                zone, dates, agg_sched, ref_mw, batt_ref,
                data_root=data_root, net_import_series=net_import_series,
                price_cap=price_cap, price_floor=price_floor,
            )
            return base_, counter_
        batt_s = _dc_replace(
            batt_ref, p_mw=float(ref_mw),
            e_mwh=float(batt_ref.e_mwh * ref_mw / batt_ref.p_mw),
        )
        return reclear_with_central(
            zone, dates, agg_sched, batt_s, central_lp,
            data_root=data_root, net_import_series=net_import_series,
        )

    def _anticipated_dmcp(scheds: list[BidSchedule]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full-fleet reclear. Returns (baseline, counter, dmcp) each (n_dates, 24)."""
        agg = combine_and_scale_ladders(
            scheds, per_player_lp_mw=per_player_lp_mw,
            fleet_capacity_mw=fleet_capacity_mw,
        )
        baseline, counter = _reclear(agg, fleet_capacity_mw, batt_fleet)
        return baseline, counter, counter - baseline

    def _anticipated_dmcp_loo(scheds: list[BidSchedule]) -> np.ndarray:
        """Leave-one-out per-player reclear.

        For each player i, aggregates ladders of {j ≠ i} at their real fleet
        share (per_player_real_mw each; total = (N-1) × per_player_real_mw =
        fleet_capacity_mw × (N-1)/N), re-clears, and returns the dmcp that
        rivals produce. Player i then best-responds to this "rivals-only"
        anticipation.

        Returns dmcp array of shape (N, n_dates, 24).
        """
        N_local = len(scheds)
        out = np.zeros((N_local, n_dates, 24))
        fleet_minus_i_mw = fleet_capacity_mw * (N_local - 1) / N_local
        for i in range(N_local):
            scheds_minus_i = [s for j, s in enumerate(scheds) if j != i]
            # combine_and_scale_ladders internally divides fleet_capacity_mw by
            # len(scheds) — since we pass N-1 ladders + fleet_minus_i_mw, each
            # player is scaled to fleet_minus_i_mw / (N-1) = fleet_capacity_mw / N,
            # preserving the correct per-player physical scale.
            agg_minus_i = combine_and_scale_ladders(
                scheds_minus_i,
                per_player_lp_mw=per_player_lp_mw,
                fleet_capacity_mw=fleet_minus_i_mw,
            )
            batt_minus_i = batt_fleet
            if loo_scale_fix:
                batt_minus_i = _dc_replace(
                    batt_fleet, p_mw=float(fleet_minus_i_mw),
                    e_mwh=float(batt_fleet.e_mwh * (N_local - 1) / N_local),
                )
            baseline_i, counter_i = _reclear(agg_minus_i, fleet_minus_i_mw,
                                             batt_minus_i)
            out[i] = counter_i - baseline_i
        return out

    convergence: list[float] = []              # sup-norm shift per iter
    convergence_rms: list[float] = []           # RMS shift per iter (fix E)
    solve_stats_by_iter: list[dict] = []
    converged = False

    def _snapshot_players(scheds: list[BidSchedule]) -> list[dict]:
        """Serialise per-player bid ladders + objective for one iter.

        Captured so downstream plotting (bid evolution across iters, objective
        convergence per player) can be produced without a rerun.
        """
        out: list[dict] = []
        for i, s in enumerate(scheds):
            entry = {
                "player_index": int(s.diagnostics.get("player_index", i)),
                "sigma_initial": float(s.diagnostics.get("sigma_initial", np.nan)),
                "objective_value": (float(s.objective_value)
                                    if np.isfinite(s.objective_value) else None),
                "solve_status": str(s.solve_status),
                "diagnostics": dict(s.diagnostics),
            }
            for t in range(24):
                entry[f"buy_{t:02d}"] = s.buy[t].tolist()
                entry[f"sell_{t:02d}"] = s.sell[t].tolist()
            out.append(entry)
        return out

    # Iteration 0: no anticipation, no own-impact term (atomistic play against
    # raw prices). This gives us the pre-battery baseline_ant which anchors the
    # frozen-secant k for all subsequent iterations.
    dmcp_anticipated = np.zeros((n_dates, 24))                 # full-mode iterate
    dmcp_anticipated_loo = np.zeros((N, n_dates, 24))          # loo-mode iterate
    per_player = _best_response(scenarios_raw, k_own_per_hour=None)
    baseline_ant, counter_ant, dmcp_realized = _anticipated_dmcp(per_player)
    # Under LOO, ALSO compute the per-player rivals-only dmcp for feedback.
    # Under FULL, dmcp_realized_loo is unused but we keep the diagnostic emission
    # cheap by only computing when the mode requests it.
    if anticipation_mode == "leave_one_out":
        dmcp_realized_loo = _anticipated_dmcp_loo(per_player)
    else:
        dmcp_realized_loo = np.zeros((N, n_dates, 24))
    # Frozen k anchored at each scenario's raw MCP. Shape (S, T). Held
    # constant across the KM loop (no per-iteration re-probe — 2026-07-22
    # stability fix). State-dependent per (scenario, hour) — captures
    # Aspect 6 through physical curve steepness, no WP4 hard-coding.
    k_per_hour, k_stats = _slopes_per_scenario_hour()
    solve_stats_by_iter.append({
        "iter": 0,
        "max_abs_dmcp_realized": float(np.nanmax(np.abs(dmcp_realized))) if dmcp_realized.size else float("nan"),
        "price_maker": k_stats,
        "per_player": [s.diagnostics for s in per_player],
        "per_player_snapshot": _snapshot_players(per_player),
        "gamma_effective": float(damping_gamma),
        "km_stabilisation": km_stabilisation,
    })

    # Adaptive γ state (Stage A stabilisation, active only when
    # km_stabilisation == "adaptive_gamma"). γ starts at the config value,
    # halves after a step that grew the sup-norm, and grows back on clean
    # contraction. γ_min prevents lockup on the anti-monotone regime.
    gamma_base = float(damping_gamma)
    gamma_min = 0.02
    gamma_current = gamma_base
    prev_max_shift = float("inf")

    for it in range(1, n_iter):
        # Damped update on anticipated dMCP (Krasnoselskii-Mann step on the
        # fixed-point map T). Under FULL: T acts on (n_dates, 24) full-fleet
        # dmcp. Under LOO: T acts elementwise on (N, n_dates, 24) per-player
        # rivals-only dmcp.
        if anticipation_mode == "leave_one_out":
            dmcp_anticipated_loo_new = (
                gamma_current * dmcp_realized_loo
                + (1.0 - gamma_current) * dmcp_anticipated_loo
            )
            diff = dmcp_anticipated_loo_new - dmcp_anticipated_loo
        else:
            dmcp_anticipated_new = (
                gamma_current * dmcp_realized
                + (1.0 - gamma_current) * dmcp_anticipated
            )
            diff = dmcp_anticipated_new - dmcp_anticipated
        # Fix E: emit both sup-norm (dominated by scarcity hours) and RMS
        # (bulk convergence). fp_tol is still checked against sup-norm.
        max_shift = float(np.nanmax(np.abs(diff))) if diff.size else float("nan")
        rms_shift = float(np.sqrt(np.nanmean(diff ** 2))) if diff.size else float("nan")
        convergence.append(max_shift)
        convergence_rms.append(rms_shift)
        if anticipation_mode == "leave_one_out":
            dmcp_anticipated_loo = dmcp_anticipated_loo_new
        else:
            dmcp_anticipated = dmcp_anticipated_new
        gamma_used = gamma_current
        # Adapt γ for the NEXT step based on how this step's sup-norm compares
        # to the previous. No-op when km_stabilisation == "off".
        if km_stabilisation == "adaptive_gamma" and np.isfinite(max_shift):
            if max_shift > prev_max_shift:
                gamma_current = max(gamma_min, gamma_current * 0.5)
            elif max_shift < 0.75 * prev_max_shift:
                gamma_current = min(gamma_base, gamma_current * 1.25)
        prev_max_shift = max_shift

        # Build per-player shifted scenarios.
        # FULL: same shift for all players.
        # LOO:  per-player shift = θ · mean_days(dmcp_anticipated_loo[i]).
        # cv_theta scaling preserved in both branches (default 1.0).
        if anticipation_mode == "leave_one_out":
            scenarios_per_player = []
            for i in range(N):
                shift_i = cv_theta * np.nanmean(dmcp_anticipated_loo[i], axis=0)
                shift_i = np.nan_to_num(shift_i, nan=0.0)
                scenarios_per_player.append(scenarios_raw + shift_i[None, :])
            per_player = _best_response(scenarios_per_player, k_own_per_hour=k_per_hour)
        else:
            dmcp_shift = cv_theta * np.nanmean(dmcp_anticipated, axis=0)
            dmcp_shift = np.nan_to_num(dmcp_shift, nan=0.0)
            scenarios_shifted = scenarios_raw + dmcp_shift[None, :]
            per_player = _best_response(scenarios_shifted, k_own_per_hour=k_per_hour)
        baseline_ant, counter_ant, dmcp_realized = _anticipated_dmcp(per_player)
        if anticipation_mode == "leave_one_out":
            dmcp_realized_loo = _anticipated_dmcp_loo(per_player)

        solve_stats_by_iter.append({
            "iter": it,
            "max_abs_dmcp_shift": max_shift,
            "rms_dmcp_shift": rms_shift,
            "max_abs_dmcp_realized": float(np.nanmax(np.abs(dmcp_realized))) if dmcp_realized.size else float("nan"),
            "max_abs_dmcp_realized_loo": (
                float(np.nanmax(np.abs(dmcp_realized_loo))) if anticipation_mode == "leave_one_out" else None
            ),
            "price_maker": k_stats,
            "per_player": [s.diagnostics for s in per_player],
            "per_player_snapshot": _snapshot_players(per_player),
            "gamma_effective": float(gamma_used),
            "km_stabilisation": km_stabilisation,
            "anticipation_mode": anticipation_mode,
        })
        if max_shift < fp_tol:
            converged = True
            break

    agg = combine_and_scale_ladders(
        per_player, per_player_lp_mw=per_player_lp_mw,
        fleet_capacity_mw=fleet_capacity_mw,
    )
    return {
        "per_player_schedules": per_player,
        "aggregate_schedule": agg,
        "convergence": convergence,
        "convergence_rms": convergence_rms,
        "solve_stats_by_iter": solve_stats_by_iter,
        "converged": converged,
        "n_iter_effective": 1 + len(convergence),
        "dates_representative": dates,
        "baseline_mcp_anticipated": baseline_ant,
        "counterfactual_mcp_anticipated": counter_ant,
        "delta_mcp_anticipated": dmcp_realized,
    }


def save_cluster_result(
    path: Path,
    *,
    aggregate: BidSchedule,
    per_player: list[BidSchedule],
    convergence: list[float],
    convergence_rms: list[float],
    solve_stats_by_iter: list[dict],
    converged: bool,
    n_iter_effective: int,
    dates_representative: list[str],
    baseline_mcp_anticipated: np.ndarray,
    counterfactual_mcp_anticipated: np.ndarray,
    delta_mcp_anticipated: np.ndarray,
    stage4_params: dict,
) -> None:
    """Write stage-4 cluster output.

    Format: the top-level JSON uses the canonical bid-schedule keys (buy_00..
    sell_23, objective_value, solve_status, solve_time, diagnostics) referring
    to the AGGREGATE fleet ladder — so downstream stages can call
    `load_bid_schedule` without change. Auxiliary keys (`players`, `stage4`,
    `convergence`, `anticipated_*`) hold per-player + iteration info.
    """
    payload: dict = {
        "objective_value": aggregate.objective_value,
        "solve_status": aggregate.solve_status,
        "solve_time": aggregate.solve_time,
        "diagnostics": aggregate.diagnostics,
    }
    for t in range(24):
        payload[f"buy_{t:02d}"] = aggregate.buy[t].tolist()
        payload[f"sell_{t:02d}"] = aggregate.sell[t].tolist()

    payload["players"] = [
        {
            "player_index": int(s.diagnostics.get("player_index", i)),
            "sigma_initial": float(s.diagnostics.get("sigma_initial", np.nan)),
            "objective_value": s.objective_value,
            "expected_cash_revenue_eur": float(
                s.diagnostics.get("expected_cash_revenue_eur", float("nan"))
            ),
            "expected_quadratic_penalty_eur": float(
                s.diagnostics.get("expected_quadratic_penalty_eur", 0.0)
            ),
            "solve_status": s.solve_status,
            "solve_time": s.solve_time,
            "diagnostics": s.diagnostics,
            **{f"buy_{t:02d}": s.buy[t].tolist() for t in range(24)},
            **{f"sell_{t:02d}": s.sell[t].tolist() for t in range(24)},
        }
        for i, s in enumerate(per_player)
    ]
    payload["stage4"] = stage4_params
    payload["convergence"] = {
        "max_abs_dmcp_shift_per_iter": [float(x) for x in convergence],
        "rms_dmcp_shift_per_iter": [float(x) for x in convergence_rms],
        "converged": bool(converged),
        "n_iter_effective": int(n_iter_effective),
        "solve_stats_by_iter": solve_stats_by_iter,
    }
    payload["anticipated"] = {
        "dates": list(dates_representative),
        "baseline_mcp": baseline_mcp_anticipated.tolist(),
        "counterfactual_mcp": counterfactual_mcp_anticipated.tolist(),
        "delta_mcp": delta_mcp_anticipated.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2))


def _fmt_pct(x: float) -> str:
    """Compact 2-digit percent formatting for RUN_TAG (0.95 -> '95', 0.5 -> '50')."""
    return f"{int(round(x * 100)):02d}"


def build_run_tag(
    *,
    n_players: int,
    soc_mode: str,
    fleet_capacity_gw: float,
    alpha: float,
    lam: float,
    id_regime: str,
    n_iter: int,
    price_maker_mode: str = "off",
    duration_h: float = 1.0,
    id_option_strength: str = "off",
    rho_rl: float = 0.0,
    loo_scale_fix: bool = True,
    central_capacity_gw: float = 0.0,
    soc_constraint: str = "per_scenario",
) -> str:
    """Deterministic, human-readable stage-4 output folder name.

    Format:  {N}p_{soc[:3]}_{gw:g}gw[_d{H}h]_a{alpha*100:02d}_l{lambda*100:02d}_id{regime[:3]}_n{n_iter}[_pm{mode[:2]}]
    Examples:
      5p_het_30gw_a95_l50_idmod_n10               (price-taker, 1h default)
      5p_het_30gw_a95_l50_idmod_n10_pmls          (price-maker, local slope, 1h)
      5p_het_30gw_d4h_a95_l50_idmod_n10_pmls      (4h battery, price-maker)

    The duration suffix appears right after the GW field and only when
    `duration_h != 1.0`, so existing 1h-battery runs continue to resolve
    to the same folder.
    """
    tag = f"{int(n_players)}p_{soc_mode[:3].lower()}_{fleet_capacity_gw:g}gw"
    if not np.isclose(duration_h, 1.0):
        tag = f"{tag}_d{duration_h:g}h"
    tag = (f"{tag}_a{_fmt_pct(alpha)}_l{_fmt_pct(lam)}"
           f"_id{id_regime[:3].lower()}_n{int(n_iter)}")
    if price_maker_mode != "off":
        # e.g. 'local_slope' -> 'ls'; 'off' handled above.
        suffix = "".join(w[0] for w in price_maker_mode.split("_"))[:2].lower()
        tag = f"{tag}_pm{suffix}"
    if id_option_strength != "off":
        # e.g. 'very_low' -> 'vl', 'low' -> 'lo', 'moderate' -> 'md',
        # 'high' -> 'hi'. Preserves backward-compatible tags when option is off.
        strength_code = {"very_low": "vl", "low": "lo",
                         "moderate": "md", "high": "hi"}.get(
            id_option_strength, id_option_strength[:2].lower()
        )
        tag = f"{tag}_opt{strength_code}"
    if rho_rl > 0.0:
        # residual-load-dependent re-pricing of sell bids, e.g. 0.5 -> _rl50
        tag = f"{tag}_rl{_fmt_pct(rho_rl)}"
    if soc_constraint != "per_scenario":
        # e.g. 'expected' -> _socexp, 'expected_end' -> _socend
        tag = f"{tag}_soc{'end' if soc_constraint == 'expected_end' else soc_constraint[:3]}"
    if loo_scale_fix:
        # corrected leave-one-out scaling (default since 2026-10-12)
        tag = f"{tag}_lf"
    if central_capacity_gw > 0.0:
        tag = f"{tag}_cen{central_capacity_gw:g}gw"
    return tag


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])

    # --- I/O ---
    ap.add_argument("--bidding-zone", default="germany",
                    help="Output subfolder under results/. E.g. 'germany' or 'denmark 1'.")
    ap.add_argument("--zone", default="DE",
                    help="ENTSO-E zone code (DE|DK1|DK2|DK). Consumed by the anticipation-loop "
                         "reclear when tiling bids to fleet scale.")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                    help="Root containing 'EPEX Spot Data/...' — needed by the "
                         "anticipation-loop reclear.")
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    ap.add_argument("--config", type=Path, default=Path("config/config.default.yaml"))
    ap.add_argument("--solver", default="auto", help="auto | GUROBI | CLARABEL | ECOS")
    ap.add_argument("--n-clusters", type=int, default=None,
                    help="Number of clusters (K). When provided, reads scenarios from "
                         "3_price_scenarios/{K}_clusters/ and member_days.json from "
                         "2_clustering/{K}_clusters/. Omit to use legacy top-level paths.")
    ap.add_argument("--cluster", type=int, default=None,
                    help="Restrict solve to a single cluster (for debug / partial reruns).")
    ap.add_argument("--representative-mode", default="medoid",
                    choices=["medoid", "member_days"],
                    help="Days used inside the anticipation-loop reclear: 'medoid' (fast, "
                         "single-day proxy) or 'member_days' (all cluster members, slower "
                         "but averages over the distribution).")
    ap.add_argument("--scheduled-netimp", type=Path,
                    default=Path("data/scheduled_exchanges/denmark/scheduled_net_position_DK_2025.csv"),
                    help="DK-wide scheduled NetImp CSV. Only used for pre-EUPHEMIA zones "
                         "(DK1/DK2/DK) inside the anticipation-loop reclear; ignored for DE.")

    # --- Fleet composition ---
    ap.add_argument("--n-players", type=int, default=None,
                    help="Number of SoC-heterogeneous players (default: config stage4.n_players).")
    ap.add_argument("--soc-mode", choices=["homogeneous", "heterogeneous"], default=None,
                    help="Whether each player has a distinct initial SoC (default: config).")
    ap.add_argument("--sigma-list", type=float, nargs="+", default=None,
                    help="Per-player initial SoC when --soc-mode=heterogeneous (space-separated).")
    ap.add_argument("--sigma-single", type=float, default=None,
                    help="Initial SoC when --soc-mode=homogeneous.")

    # --- Scale parameters ---
    ap.add_argument("--per-player-mw", type=float, default=None,
                    help="LP per-player power capacity in MW (default: config battery.p_mw = 250). "
                         "This is the LP numerical scale; fleet impact is anticipated via --fleet-capacity-gw.")
    ap.add_argument("--duration-h", type=float, default=None,
                    help="Battery duration in hours; e_mwh = per_player_mw × duration_h "
                         "(default: config battery.duration_h = 1.0). Standard BESS "
                         "specs: 1.0 (1h), 2.0 (2h), 4.0 (4h).")
    ap.add_argument("--fleet-capacity-gw", type=float, default=None,
                    help="Total fleet capacity in GW that each player anticipates when best-responding. "
                         "Default: config stage4.fleet_capacity_gw = 30.")

    # --- Wang-Udell risk parameters (LITERAL convention: large alpha = risk-averse) ---
    ap.add_argument("--alpha", type=float, default=None,
                    help="CVaR confidence level, Wang-Udell literal (default: config battery.alpha = 0.95). "
                         "0 = risk-neutral (CVaR = E[loss]); →1 = worst-case tail focus.")
    ap.add_argument("--lambda", dest="lam", type=float, default=None,
                    help="Mean-CVaR weight, Wang-Udell literal (default: config battery.lambda = 0.5). "
                         "0 = pure E[R] (risk-neutral); 1 = pure -CVaR maximization.")

    # --- ID uplift regime ---
    ap.add_argument("--id-regime", choices=["off", "low", "moderate", "high"], default=None,
                    help="Intraday uplift regime label (post-processor, threaded through RUN_TAG). "
                         "Default: config stage4.id_regime = 'moderate'.")

    # --- Intraday option-value in LP objective (Aspect 5, 2026-09-16) ---
    ap.add_argument("--id-option-strength",
                    choices=["off", "very_low", "low", "moderate", "high"], default=None,
                    help="Intraday overlay: scales the CVaR weight by 1 - rho_ID/2 "
                         "(off=0, very_low=0.25, low=0.50 headline, moderate=0.75, "
                         "high=1.00). Equivalent to a lower risk weight; see the rho_id "
                         "entry of derive_bids. RUN_TAG suffix _opt{vl,lo,md,hi}.")

    # --- Price-maker own-impact term (stage-4 QP extension) ---
    ap.add_argument("--price-maker-mode", choices=["off", "local_slope"], default=None,
                    help="Own-impact modelling. 'off' (default) = Wang-Udell price-taker LP. "
                         "'local_slope' turns the LP into a convex QP by adding "
                         "− k[s,t]·q² per scenario and hour (q at the 250 MW program "
                         "scale, no fleet-tiling factor), where k is a frozen secant of "
                         "the raw residual curve around each member day's baseline MCP.")
    ap.add_argument("--slope-epsilon-mw", type=float, default=None,
                    help="Secant band half-width (MW) for probing the residual-curve slope "
                         "around the baseline MCP (default: config stage4.price_maker.epsilon_mw "
                         "= 0 → auto to fleet_capacity_mw, i.e. secant over the fleet's "
                         "physical quantity range). Any positive value overrides the auto "
                         "default with a fixed probe width.")
    ap.add_argument("--slope-cap", type=float, default=None,
                    help="Upper cap on k_t (EUR/MWh per MW; default: "
                         "config stage4.price_maker.slope_cap = 0.5). Prevents the "
                         "QP from becoming ill-conditioned when the residual curve is "
                         "nearly vertical at scarcity hours. Clip rate is logged.")

    # --- Iterated best-response control ---
    ap.add_argument("--n-iter", type=int, default=None,
                    help="Best-response iterations (default: config stage4.n_iter = 25). "
                         "1 = iteration 0 only: price-taking program, no own-impact "
                         "term and no anticipation.")
    ap.add_argument("--fp-tol", type=float, default=None,
                    help="Fixed-point tolerance on max|dMCP_k - dMCP_{k-1}| (default: config stage4.fp_tol = 0.1).")
    ap.add_argument("--damping-gamma", type=float, default=None,
                    help="KM step on anticipated dMCP in [0, 1] (default: config stage4.damping_gamma = 0.15; "
                         "small γ required because T is anti-monotone at peak scarcity hours).")
    ap.add_argument("--km-stabilisation", choices=["off", "adaptive_gamma"], default=None,
                    help="KM stabilisation policy. 'off' (default) keeps γ constant. "
                         "'adaptive_gamma' halves γ when the sup-norm grows and restores "
                         "it on clean contraction (Hobbs-Metzler-Pang 2000). Turn on for "
                         "≥15 GW fleet runs where cluster-3 pathologies emerge.")
    ap.add_argument("--cv-theta", type=float, default=None,
                    help="Conjectural-variation share θ ∈ (0,1] on the aggregate "
                         "anticipation. Each player prices in only θ·dmcp_shift into their "
                         "best-response LP. θ=1.0 (default) = full Cournot; θ=0 = "
                         "Wang-Udell price-taker; θ≈0.2-0.5 = empirical calibration. "
                         "Held constant across the fleet sweep after Modo calibration.")
    ap.add_argument("--anticipation-mode",
                    choices=["full", "leave_one_out"], default=None,
                    help="How each player anticipates the fleet's dMCP feedback. "
                         "'full' (default) = each player anticipates the ENTIRE N-player "
                         "aggregate including their own 1/N share (over-attributes "
                         "market impact). 'leave_one_out' = each player i "
                         "anticipates only the aggregate of the OTHER N-1 players re-cleared "
                         "at (N-1)/N of fleet capacity. "
                         "LOO costs N reclears per KM iteration (~5× compute) but "
                         "structurally fixes the aggregate-conjecture withholding.")

    # --- Centrally dispatched share and leave-one-out scaling ---
    ap.add_argument("--central-capacity-gw", type=float, default=0.0,
                    help="Capacity (GW) of a centrally dispatched storage share that the "
                         "strategic players anticipate. Its schedule maximises total surplus "
                         "on the day's curves given the strategic bids (central_dispatch.py). "
                         "RUN_TAG gets the suffix _cen{gw}gw. Implies --loo-scale-fix.")
    ap.add_argument("--loo-scale-fix", action=argparse.BooleanOptionalAction, default=True,
                    help="Size the battery of the leave-one-out re-clear to the rivals' "
                         "capacity, so that their bids are not scaled by (N-1)/N twice. "
                         "On by default (RUN_TAG suffix _lf); --no-loo-scale-fix reproduces "
                         "runs made before 2026-10-12.")
    ap.add_argument("--soc-constraint", default="per_scenario",
                    choices=["per_scenario", "expected_end", "expected"],
                    help="State-of-charge feasibility in the bid program. 'per_scenario' "
                         "(default; all runs so far): bounds and end-of-day target in every "
                         "price scenario, which yields price-inelastic bids. 'expected': "
                         "bounds and target on the scenario-averaged trajectory (Wang-Udell), "
                         "which admits price-contingent bids; infeasible realisations are "
                         "capped in the re-clear. 'expected_end': bounds per scenario, target "
                         "on average. RUN_TAG suffix _socexp / _socend.")
    ap.add_argument("--rho-rl", type=float, default=None,
                    help="Strength in [0, 1] of the residual-load-dependent re-pricing of "
                         "sell bids (De Blauwe et al. regime curves; see rl_bid_uplift). "
                         "0 = off. Default: stage4.rho_rl in the config, else 0. "
                         "RUN_TAG suffix _rl{pct}.")

    # --- Output tagging ---
    ap.add_argument("--run-tag-override", default="",
                    help="If non-empty, use this string as the stage-4 output folder name "
                         "instead of the auto-generated RUN_TAG. Downstream stages consume "
                         "the tag as-is.")

    # --- Candidate bid-price grid (kept for Appendix_Bid_Price_Grid sensitivity) ---
    ap.add_argument("--candidate-price-augmentation",
                    default="none", choices=["none", "dense", "wide"],
                    help="Extend the sampled-scenario bid-price grid Lambda_t. 'none' reproduces "
                         "Wang-Udell exactly; 'dense'/'wide' augment for the appendix sensitivity.")

    # --- Widened scenario source (Appendix ID-widening sensitivity) ---
    ap.add_argument("--id-widening-scenarios",
                    default="off", choices=["off", "low", "moderate", "high"],
                    help="Select which stage-3 scenario set feeds the LP. "
                         "'off' (default) → baseline 3_price_scenarios/{K}_clusters/, "
                         "bit-identical to headline runs. Non-off → "
                         "3_price_scenarios/{K}_clusters/id_widen_{mode}/, produced "
                         "by stage 3 (build_price_scenarios.py runs all four modes "
                         "in one submission by default). RUN_TAG auto-appends "
                         "_wid{mode[:3]} when non-off so widened reruns sit next to "
                         "baseline outputs. Independent of --id-regime (which drives "
                         "the stage-6 NPV post-processor); setting both to the same "
                         "non-off mode double-counts the ID uplift.")
    add_hard_rerun_flag(ap)
    return ap.parse_args(argv)


def _resolve_stage4_params(args, cfg: dict) -> dict:
    """Merge CLI overrides with config defaults for the stage-4 parameter surface."""
    s4 = cfg.get("stage4", {}) or {}
    b = cfg.get("battery", {}) or {}
    pm = (s4.get("price_maker", {}) or {})
    return {
        "n_players":         int(args.n_players         if args.n_players         is not None else s4.get("n_players", 5)),
        "soc_mode":          str(args.soc_mode          if args.soc_mode          is not None else s4.get("soc_mode", "heterogeneous")),
        "sigma_list":        list(args.sigma_list       if args.sigma_list        is not None else s4.get("sigma_list", [0.2, 0.3, 0.4, 0.5, 0.6])),
        "sigma_single":      float(args.sigma_single    if args.sigma_single      is not None else s4.get("sigma_single", 0.5)),
        "per_player_mw":     float(args.per_player_mw   if args.per_player_mw     is not None else b.get("p_mw", 250.0)),
        "duration_h":        float(args.duration_h      if args.duration_h        is not None else b.get("duration_h", 1.0)),
        "fleet_capacity_gw": float(args.fleet_capacity_gw if args.fleet_capacity_gw is not None else s4.get("fleet_capacity_gw", 30.0)),
        "alpha":             float(args.alpha           if args.alpha             is not None else b.get("alpha", 0.95)),
        "lam":               float(args.lam             if args.lam               is not None else b.get("lambda", 0.5)),
        "id_regime":         str(args.id_regime         if args.id_regime         is not None else s4.get("id_regime", "moderate")),
        "n_iter":            int(args.n_iter            if args.n_iter            is not None else s4.get("n_iter", 25)),
        "fp_tol":            float(args.fp_tol          if args.fp_tol            is not None else s4.get("fp_tol", 0.1)),
        "damping_gamma":     float(args.damping_gamma   if args.damping_gamma     is not None else s4.get("damping_gamma", 0.15)),
        "km_stabilisation":  str(args.km_stabilisation  if args.km_stabilisation  is not None else s4.get("km_stabilisation", "off")),
        "cv_theta":          float(args.cv_theta       if args.cv_theta          is not None else s4.get("cv_theta", 1.0)),
        "anticipation_mode": str(args.anticipation_mode if args.anticipation_mode is not None else s4.get("anticipation_mode", "full")),
        "price_maker_mode":  str(args.price_maker_mode  if args.price_maker_mode  is not None else pm.get("mode", "off")),
        "slope_epsilon_mw":  float(args.slope_epsilon_mw if args.slope_epsilon_mw is not None else pm.get("epsilon_mw", 0.0)),
        "slope_cap":         float(args.slope_cap        if args.slope_cap        is not None else pm.get("slope_cap", 0.5)),
        "id_option_strength": str(args.id_option_strength if args.id_option_strength is not None else s4.get("id_option_strength", "off")),
        "rho_rl":            float(args.rho_rl if getattr(args, "rho_rl", None) is not None else s4.get("rho_rl", 0.0)),
    }


# Aspect 5 mapping (2026-09-16). See project_id_option_calibration.md for
# derivation: Kiesel-Paraschiv nominal 1.5-2.0 discounted for bid-ask friction
# (~0.7×) and 2035-anchor cannibalisation (~0.3-0.6×).
ID_OPTION_STRENGTH_TO_RHO = {
    "off":      0.00,
    "very_low": 0.25,
    "low":      0.50,   # headline default
    "moderate": 0.75,
    "high":     1.00,
}


def main(argv=None) -> int:
    import yaml
    args = _parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    params = _resolve_stage4_params(args, cfg)

    # Per-player Battery template (LP-scale). The loop replicates this N times
    # with per-player initial-SoC overrides.
    batt_template = _battery_from_config(
        cfg,
        p_mw_override=params["per_player_mw"],
        duration_h_override=params["duration_h"],
        lam_override=params["lam"],
        alpha_override=params["alpha"],
    )
    batts = build_player_batteries(
        batt_template,
        n_players=params["n_players"],
        soc_mode=params["soc_mode"],
        sigma_list=params["sigma_list"],
        sigma_single=params["sigma_single"],
    )

    id_widening_scenarios = str(args.id_widening_scenarios)
    rho_id = ID_OPTION_STRENGTH_TO_RHO.get(params["id_option_strength"], 0.0)
    central_capacity_gw = float(args.central_capacity_gw)
    # A central share is re-cleared with batteries sized to what they represent,
    # which is the corrected leave-one-out scaling; the two go together.
    loo_scale_fix = bool(args.loo_scale_fix) or central_capacity_gw > 0.0
    rho_rl = float(np.clip(params["rho_rl"], 0.0, 1.0))
    params["rho_rl"] = rho_rl
    soc_constraint = str(args.soc_constraint)
    params["soc_constraint"] = soc_constraint
    run_tag = args.run_tag_override or build_run_tag(
        n_players=params["n_players"],
        soc_mode=params["soc_mode"],
        fleet_capacity_gw=params["fleet_capacity_gw"],
        alpha=params["alpha"],
        lam=params["lam"],
        id_regime=params["id_regime"],
        n_iter=params["n_iter"],
        price_maker_mode=params["price_maker_mode"],
        duration_h=params["duration_h"],
        id_option_strength=params["id_option_strength"],
        rho_rl=params["rho_rl"],
        loo_scale_fix=loo_scale_fix,
        central_capacity_gw=central_capacity_gw,
        soc_constraint=soc_constraint,
    )
    # Auto-differentiate widened runs so they cannot silently clobber the
    # baseline output at the same otherwise-identical parameter setting.
    if id_widening_scenarios != "off" and not args.run_tag_override:
        run_tag = f"{run_tag}_wid{id_widening_scenarios[:3].lower()}"
    params["central_capacity_gw"] = central_capacity_gw
    params["loo_scale_fix"] = loo_scale_fix

    bidding_zone = args.bidding_zone
    zone_dir = args.results_root / bidding_zone
    n_clusters = args.n_clusters
    price_dir_k = zone_dir / "3_price_scenarios" / f"{n_clusters}_clusters"
    price_dir_legacy = zone_dir / "3_price_scenarios"
    if n_clusters is not None and not any(price_dir_k.glob("cluster_*.npz")):
        if any(price_dir_legacy.glob("cluster_*.npz")):
            print(f"[derive_battery_bids] --n-clusters={n_clusters} but "
                  f"{price_dir_k} has no cluster_*.npz; falling back to legacy "
                  f"top-level {price_dir_legacy}.")
            price_dir_baseline = price_dir_legacy
        else:
            price_dir_baseline = price_dir_k
    else:
        price_dir_baseline = price_dir_k if n_clusters is not None else price_dir_legacy

    if id_widening_scenarios == "off":
        price_dir = price_dir_baseline
    else:
        price_dir = price_dir_baseline / f"id_widen_{id_widening_scenarios}"
        if not any(price_dir.glob("cluster_*.npz")):
            raise SystemExit(
                f"[derive_battery_bids] --id-widening-scenarios={id_widening_scenarios} "
                f"requested but {price_dir} has no cluster_*.npz files. Rerun stage 3 "
                f"(build_price_scenarios.py) — by default it emits all widening modes "
                f"in a single submission, e.g.\n"
                f"    python3 build_price_scenarios.py --zone {args.zone} "
                f"--bidding-zone {bidding_zone!r} --n-clusters {n_clusters} "
                f"--id-tail-widening off low moderate high\n"
                f"(or restrict to just {id_widening_scenarios!r})."
            )
    out_dir = (zone_dir / "4_battery_bids" / f"{n_clusters}_clusters" / run_tag
               if n_clusters is not None else zone_dir / "4_battery_bids" / run_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario_clusters = sorted(int(f.stem.split("_")[1])
                                for f in price_dir.glob("cluster_*.npz"))
    if not scenario_clusters:
        raise SystemExit(
            f"[derive_battery_bids] no cluster_*.npz scenario files found under "
            f"{price_dir} (checked {price_dir_k} and legacy {price_dir_legacy}). "
            f"Run stage 3 (build_price_scenarios) first, or drop --n-clusters "
            f"if scenarios live at the top-level path.")
    cluster_dir_k = zone_dir / "2_clustering" / f"{n_clusters}_clusters"
    cluster_dir_legacy = zone_dir / "2_clustering"
    if n_clusters is not None and not (cluster_dir_k / "member_days.json").exists():
        if (cluster_dir_legacy / "member_days.json").exists():
            print(f"[derive_battery_bids] --n-clusters={n_clusters} but "
                  f"{cluster_dir_k}/member_days.json missing; falling back to "
                  f"legacy top-level {cluster_dir_legacy}.")
            cluster_dir = cluster_dir_legacy
        else:
            cluster_dir = cluster_dir_k
    else:
        cluster_dir = cluster_dir_k if n_clusters is not None else cluster_dir_legacy
    member_days_by_cluster: dict[int, list[str]] = {}
    if (cluster_dir / "member_days.json").exists():
        with (cluster_dir / "member_days.json").open() as fh:
            member_days_by_cluster = {int(k): list(v)
                                       for k, v in json.load(fh).items()}
    medoid_by_cluster: dict[int, str] = {}
    if (cluster_dir / "medoids.csv").exists():
        _med = pd.read_csv(cluster_dir / "medoids.csv")
        medoid_by_cluster = dict(zip(_med["cluster"].astype(int),
                                      _med["medoid_date"].astype(str)))
    total_member_days = sum(len(v) for v in member_days_by_cluster.values())

    # DK zones need scheduled net-import injection into the reclear so the
    # coupling residual cancels in the anticipated dMCP.
    net_import_series = None
    if args.zone in PRE_EUPHEMIA_ZONES and args.scheduled_netimp.exists():
        net_import_series = load_scheduled_netimp(args.scheduled_netimp)
        print(f"[derive_battery_bids] coupling injection ON "
              f"({len(net_import_series)} hours from {args.scheduled_netimp})")

    stage_params = {
        "bidding_zone": bidding_zone,
        "zone": args.zone,
        "solver": args.solver,
        "config": str(args.config),
        "cluster_filter": args.cluster,
        "clusters": scenario_clusters,
        "run_tag": run_tag,
        "stage4": params,
        "sigmas_per_player": [b.soc_initial for b in batts],
        "candidate_price_augmentation": args.candidate_price_augmentation,
        "id_widening_scenarios": id_widening_scenarios,
        "price_dir": str(price_dir),
        "representative_mode": args.representative_mode,
        "coupling_injection": net_import_series is not None,
    }
    required = [out_dir / f"cluster_{c:02d}.json" for c in scenario_clusters] + \
               [out_dir / "solve_diagnostics.csv"]
    skip, reason = can_skip_compute(out_dir, stage_params, required)
    if not args.hard_rerun and skip:
        print(f"[derive_battery_bids] RUN_TAG={run_tag}: --no-hard-rerun: {reason}; "
              f"{len(scenario_clusters)} bid schedules already present. Nothing to do.")
        return 0
    if not args.hard_rerun:
        print(f"[derive_battery_bids] RUN_TAG={run_tag}: --no-hard-rerun requested but {reason}; "
              f"falling through to full recompute.")

    per_player_lp_mw = params["per_player_mw"]
    fleet_capacity_mw = float(params["fleet_capacity_gw"]) * 1000.0
    per_player_real_mw = fleet_capacity_mw / params["n_players"]
    print(f"[derive_battery_bids] RUN_TAG={run_tag}")
    print(f"[derive_battery_bids]   N={params['n_players']} ({params['soc_mode']}, σ={[round(b.soc_initial,3) for b in batts]}), "
          f"per-player LP scale={per_player_lp_mw:g}MW × {params['duration_h']:g}h "
          f"(E={batt_template.e_mwh:g}MWh), "
          f"per-player real={per_player_real_mw:g}MW, fleet={fleet_capacity_mw/1000:g}GW")
    print(f"[derive_battery_bids]   Wang-Udell α={params['alpha']}, λ={params['lam']}; "
          f"ID={params['id_regime']}; n_iter={params['n_iter']} (γ={params['damping_gamma']}, tol={params['fp_tol']}, "
          f"km_stabilisation={params['km_stabilisation']}, cv_θ={params['cv_theta']:g})")
    print(f"[derive_battery_bids]   scenario source: id_widening_scenarios={id_widening_scenarios} "
          f"→ {price_dir}")
    if params["price_maker_mode"] != "off":
        _band = (params['slope_epsilon_mw'] if params['slope_epsilon_mw'] > 0
                 else fleet_capacity_mw)
        _band_src = "fixed" if params['slope_epsilon_mw'] > 0 else "auto→fleet"
        print(f"[derive_battery_bids]   price-maker={params['price_maker_mode']} "
              f"(frozen secant, anchor=baseline; band={_band:g}MW [{_band_src}], "
              f"k_cap={params['slope_cap']:g} EUR/MWh/MW, "
              f"τ_agg={fleet_capacity_mw / (params['n_players'] * per_player_lp_mw):g} "
              f"[aggregation only; LP quadratic uses q_LP² with τ_LP=1])")
    else:
        print(f"[derive_battery_bids]   price-maker=off (Wang-Udell price-taker LP)")
    print(f"[derive_battery_bids]   leave-one-out scaling fix={'on' if loo_scale_fix else 'OFF (pre-2026-10-12 behaviour)'}; "
          f"central share={central_capacity_gw:g} GW; RL re-pricing rho_rl={rho_rl:g}; "
          f"SoC constraint={soc_constraint}")

    price_grid_cfg = cfg.get("price_grid", {}) or {}
    price_grid_min = float(price_grid_cfg.get("min", -500.0))
    price_grid_max = float(price_grid_cfg.get("max", 4000.0))
    price_cap = price_grid_max
    price_floor = price_grid_min

    diag_rows: list[dict] = []
    for f in sorted(price_dir.glob("cluster_*.npz")):
        cluster = int(f.stem.split("_")[1])
        if args.cluster is not None and cluster != args.cluster:
            continue
        scenarios = np.load(f)["scenarios"]
        if scenarios.size == 0 or np.isnan(scenarios).any():
            print(f"[derive_battery_bids] cluster {cluster}: empty/NaN scenarios, skipping.")
            continue
        member_days = member_days_by_cluster.get(cluster, [])
        medoid_date = medoid_by_cluster.get(cluster,
                                            member_days[0] if member_days else "")
        if not medoid_date:
            print(f"[derive_battery_bids] cluster {cluster}: no medoid date, skipping.")
            continue

        rl_weights = None
        if rho_rl > 0.0:
            driver_files = sorted((zone_dir / "0_data_quality").glob("drivers_*.csv"),
                                  key=lambda q: len(q.name))
            if not driver_files:
                raise SystemExit("[derive_battery_bids] --rho-rl > 0 needs the stage-0 "
                                 f"driver panel under {zone_dir / '0_data_quality'}.")
            # Longest name = panel covering the most years.
            rl_weights = rl_regime_weights(driver_files[-1], list(member_days))
            print(f"[derive_battery_bids] cluster {cluster}: RL re-pricing rho_rl={rho_rl:g}; "
                  f"share of member-day hours in a scarcity band = "
                  f"{float(rl_weights.sum(axis=1).mean()):.3f} "
                  f"(peak hour {int(np.argmax(rl_weights.sum(axis=1)))}: "
                  f"{float(rl_weights.sum(axis=1).max()):.3f})")

        t0 = time.perf_counter()
        result = iterate_best_response_cluster(
            scenarios, batts,
            zone=args.zone,
            member_days=member_days,
            medoid_date=medoid_date,
            per_player_lp_mw=per_player_lp_mw,
            fleet_capacity_mw=fleet_capacity_mw,
            n_iter=params["n_iter"],
            fp_tol=params["fp_tol"],
            damping_gamma=params["damping_gamma"],
            representative_mode=args.representative_mode,
            data_root=args.data_root,
            solver=args.solver,
            net_import_series=net_import_series,
            price_cap=price_cap,
            price_floor=price_floor,
            candidate_price_augmentation=args.candidate_price_augmentation,
            price_grid_min=price_grid_min,
            price_grid_max=price_grid_max,
            price_maker_mode=params["price_maker_mode"],
            slope_epsilon_mw=params["slope_epsilon_mw"],
            slope_cap_eur_per_mwh_per_mw=params["slope_cap"],
            km_stabilisation=params["km_stabilisation"],
            cv_theta=params["cv_theta"],
            anticipation_mode=params["anticipation_mode"],
            rho_id=rho_id,
            central_capacity_mw=1000.0 * central_capacity_gw,
            loo_scale_fix=loo_scale_fix,
            rho_rl=rho_rl,
            rl_weights=rl_weights,
            soc_constraint=soc_constraint,
        )
        wall = time.perf_counter() - t0

        agg = result["aggregate_schedule"]
        save_cluster_result(
            out_dir / f"cluster_{cluster:02d}.json",
            aggregate=agg,
            per_player=result["per_player_schedules"],
            convergence=result["convergence"],
            convergence_rms=result["convergence_rms"],
            solve_stats_by_iter=result["solve_stats_by_iter"],
            converged=result["converged"],
            n_iter_effective=result["n_iter_effective"],
            dates_representative=result["dates_representative"],
            baseline_mcp_anticipated=result["baseline_mcp_anticipated"],
            counterfactual_mcp_anticipated=result["counterfactual_mcp_anticipated"],
            delta_mcp_anticipated=result["delta_mcp_anticipated"],
            stage4_params=params,
        )

        max_abs_dmcp = (float(np.nanmax(np.abs(result["delta_mcp_anticipated"])))
                        if result["delta_mcp_anticipated"].size else float("nan"))
        conv_tag = ("converged" if result["converged"]
                    else "single-shot" if params["n_iter"] == 1
                    else "hit cap")
        # Price-maker slope stats from the LAST solved iteration (if active).
        last_pm = {}
        for entry in reversed(result["solve_stats_by_iter"]):
            pm = entry.get("price_maker") or {}
            if pm.get("active"):
                last_pm = pm
                break
        diag_rows.append({
            "cluster": cluster,
            "n_iter_effective": result["n_iter_effective"],
            "converged": result["converged"],
            "max_abs_dmcp_anticipated": max_abs_dmcp,
            "aggregate_objective_value": agg.objective_value,
            "wall_time_s": wall,
            "price_maker_active": bool(last_pm.get("active", False)),
            "k_mean": last_pm.get("k_mean", float("nan")),
            "k_max": last_pm.get("k_max", float("nan")),
            "k_clip_rate": last_pm.get("clip_rate", float("nan")),
        })
        n_days = len(member_days)
        share = (n_days / total_member_days) if total_member_days else float("nan")
        print(f"[derive_battery_bids] cluster {cluster}: "
              f"iters={result['n_iter_effective']} ({conv_tag}), "
              f"max|anticipated dMCP|={max_abs_dmcp:.3f} EUR/MWh, "
              f"aggregate obj={agg.objective_value:.0f} EUR/day, "
              f"n_days={n_days}/{total_member_days} = {share:.1%}, "
              f"medoid={medoid_date}, wall={wall:.1f}s")

    # Targeted single-cluster reruns write sidecar diagnostics + params so the
    # baseline snapshot from the last full-fleet run is preserved.
    if args.cluster is not None:
        cid = int(args.cluster)
        diag_path = out_dir / f"solve_diagnostics_c{cid:02d}.csv"
        params_name = f"_stage_params_c{cid:02d}.json"
    else:
        diag_path = out_dir / "solve_diagnostics.csv"
        params_name = "_stage_params.json"
    pd.DataFrame(diag_rows).to_csv(diag_path, index=False)
    write_stage_params(out_dir, stage_params, name=params_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
