"""
central_dispatch.py — surplus-maximising central storage dispatch on raw curves.

Shared by `strategic_social_grid.py` (evaluation of the capacity x share grid)
and `derive_battery_bids.py` (stage 4, when the strategic players anticipate a
centrally dispatched share). Depends only on the clearing and re-clear
primitives, not on stage 4.

For each hour t let p_t(x) be the clearing price when the central share injects
a net inelastic volume x (x > 0 discharge, x < 0 charge) into the curves,
strategic bids included. The central share solves

    max  sum_t  integral_0^{x_t} p_t(u) du
    s.t. soc_{t+1} = soc_t + eta c_t - d_t / eta,   x_t = d_t - c_t
         soc_min E <= soc_t <= soc_max E,  0 <= c_t, d_t <= Q
         soc_0 = soc_T = sigma E

p_t is non-increasing in x, so the problem is a linear program once p_t is
tabulated on a volume grid. The marginal as-bid surplus of one more MW is the
clearing price, so the schedule maximises total surplus on the day's curves.

The linear program does not exclude c_t > 0 and d_t > 0 in the same hour. At
negative prices it uses both to dissipate energy through the conversion
losses, which a storage unit cannot do. A day on which this occurs is solved
again with one binary per hour that admits one direction only (Matsumoto and
Bunn 2026, Remark 3.1).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from clearing import clear_hour, inject_coupling_flow, _demand_step, _supply_step
from load_curves_and_drivers import load_hour_curves
from reclear_core import (
    _add_steps_to_curve, _cap_total_quantity, _cleared_quantity, hourly_surplus,
)

_PRICE_CAP = 4000.0
_PRICE_FLOOR = -500.0
T = 24


# ---------------------------------------------------------------------------
# Curves.
# ---------------------------------------------------------------------------
def load_day_curves(zone: str, date: datetime, *, data_root: Path,
                    net_import_series: pd.Series | None) -> list:
    """Return 24 (supply, demand) pairs; None for a missing or empty hour."""
    out: list = []
    for h in range(T):
        try:
            s, d = load_hour_curves(zone, date, h, data_root=data_root)
        except FileNotFoundError:
            out.append(None)
            continue
        if s.size == 0 or d.size == 0:
            out.append(None)
            continue
        if net_import_series is not None:
            ts = pd.Timestamp(date) + pd.Timedelta(hours=h)
            ni = net_import_series.get(ts, np.nan)
            if not np.isnan(ni):
                s, d = inject_coupling_flow(s, d, float(ni), variant="net")
        out.append((s, d))
    return out


def price_response(supply: np.ndarray, demand: np.ndarray,
                   x: np.ndarray) -> np.ndarray:
    """Clearing price for each net inelastic injection in `x` (MW).

    Injection x shifts the balance B(p) = S(p) - D(p) by +x at every price,
    so the clearing price is where B crosses -x, linearly interpolated between
    the two adjacent price points as clear_hour does.
    """
    prices = np.unique(np.concatenate([supply[:, 0], demand[:, 0]]))
    bal = _supply_step(supply, prices) - _demand_step(demand, prices)
    bal = np.maximum.accumulate(bal)
    target = -np.asarray(x, dtype=float)
    idx = np.searchsorted(bal, target, side="left")
    lo = np.clip(idx - 1, 0, len(prices) - 1)
    hi = np.clip(idx, 0, len(prices) - 1)
    b1, b2 = bal[lo], bal[hi]
    p1, p2 = prices[lo], prices[hi]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(b2 > b1, (target - b1) / (b2 - b1), 1.0)
    w = np.clip(w, 0.0, 1.0)
    out = p1 + w * (p2 - p1)
    out = np.where(idx <= 0, prices[0], out)
    out = np.where(idx >= len(prices), prices[-1], out)
    return out


# ---------------------------------------------------------------------------
# Central dispatch: surplus-maximising schedule on tabulated price responses.
# ---------------------------------------------------------------------------
class CentralLP:
    """LP structure for one (power, energy) size; prices change per solve."""

    def __init__(self, p_mw: float, e_mwh: float, eta: float, soc_min: float,
                 soc_max: float, soc0_frac: float, n_seg: int):
        self.P = float(p_mw)
        self.J = int(n_seg)
        self.w = self.P / self.J                      # segment width (MW)
        self.mid = (np.arange(self.J) + 0.5) * self.w  # segment midpoints
        J = self.J
        n_d = T * J
        n_c = T * J
        n_s = T + 1
        self.n_d, self.n_c, self.n_s = n_d, n_c, n_s
        n = n_d + n_c + n_s
        soc0 = soc0_frac * e_mwh
        rows, cols, vals = [], [], []
        # soc[t+1] - soc[t] - eta * sum_j c[t,j] + (1/eta) * sum_j d[t,j] = 0
        for t in range(T):
            rows += [t] * J
            cols += list(range(t * J, (t + 1) * J))
            vals += [1.0 / eta] * J
            rows += [t] * J
            cols += list(range(n_d + t * J, n_d + (t + 1) * J))
            vals += [-eta] * J
            rows += [t, t]
            cols += [n_d + n_c + t + 1, n_d + n_c + t]
            vals += [1.0, -1.0]
        self.A_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(T, n))
        self.b_eq = np.zeros(T)
        lb = np.zeros(n)
        ub = np.full(n, self.w)
        lb[n_d + n_c:] = soc_min * e_mwh
        ub[n_d + n_c:] = soc_max * e_mwh
        lb[n_d + n_c] = ub[n_d + n_c] = soc0          # soc_0
        lb[-1] = ub[-1] = soc0                         # soc_T = soc_0
        self.lb, self.ub = lb, ub
        # One direction per hour, for the re-solve: with u_t = 1 discharging,
        #   sum_j d[t,j] - P u_t <= 0   and   sum_j c[t,j] + P u_t <= P.
        rows, cols, vals = [], [], []
        for t in range(T):
            rows += [t] * J + [t]
            cols += list(range(t * J, (t + 1) * J)) + [n + t]
            vals += [1.0] * J + [-self.P]
            rows += [T + t] * J + [T + t]
            cols += list(range(n_d + t * J, n_d + (t + 1) * J)) + [n + t]
            vals += [1.0] * J + [self.P]
        self.A_dir = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * T, n + T))
        self.ub_dir = np.concatenate([np.zeros(T), np.full(T, self.P)])
        self.A_eq_dir = sparse.hstack([self.A_eq, sparse.csr_matrix((T, T))]).tocsr()
        self.integrality = np.concatenate([np.zeros(n), np.ones(T)])
        self.n_solved = 0      # days solved by this instance
        self.n_one_direction = 0   # of which re-solved with one direction per hour
        self.n_unresolved = 0      # of which the re-solve returned no schedule

    def solve(self, p_dis: np.ndarray, p_chg: np.ndarray,
              available: np.ndarray) -> np.ndarray:
        """p_dis[t, j], p_chg[t, j]: price at the j-th discharge / charge
        segment. `available[t]` False blocks the hour. Returns net x[t]."""
        # Enforce the monotonicity that makes the objective concave.
        p_dis = np.minimum.accumulate(p_dis, axis=1)
        p_chg = np.maximum.accumulate(p_chg, axis=1)
        c = np.concatenate([-p_dis.ravel(), p_chg.ravel(), np.zeros(self.n_s)])
        ub = self.ub.copy()
        blocked = np.repeat(~available, self.J)
        ub[:self.n_d][blocked] = 0.0
        ub[self.n_d:self.n_d + self.n_c][blocked] = 0.0
        res = linprog(c, A_eq=self.A_eq, b_eq=self.b_eq,
                      bounds=np.column_stack([self.lb, ub]), method="highs")
        if res.status != 0 or res.x is None:
            return np.zeros(T)
        self.n_solved += 1
        d = res.x[:self.n_d].reshape(T, self.J).sum(axis=1)
        ch = res.x[self.n_d:self.n_d + self.n_c].reshape(T, self.J).sum(axis=1)
        tol = 1e-6 * self.P
        if not np.any((d > tol) & (ch > tol)):
            return d - ch
        # Charging and discharging in the same hour: one direction per hour.
        self.n_one_direction += 1
        res = milp(np.concatenate([c, np.zeros(T)]),
                   constraints=[LinearConstraint(self.A_eq_dir, self.b_eq, self.b_eq),
                                LinearConstraint(self.A_dir, -np.inf, self.ub_dir)],
                   bounds=Bounds(np.concatenate([self.lb, np.zeros(T)]),
                                 np.concatenate([ub, np.ones(T)])),
                   integrality=self.integrality,
                   options={"time_limit": 120.0, "mip_rel_gap": 1e-6})
        if res.x is None:      # no incumbent within the time limit: keep the LP volume
            self.n_unresolved += 1
            return d - ch
        d = res.x[:self.n_d].reshape(T, self.J).sum(axis=1)
        ch = res.x[self.n_d:self.n_d + self.n_c].reshape(T, self.J).sum(axis=1)
        return d - ch


# ---------------------------------------------------------------------------
# Sequential day re-clear with strategic bids and a fixed central schedule.
# ---------------------------------------------------------------------------
def clear_day(curves: list, schedule: BidSchedule | None, batt_s: Battery | None,
              x_central: np.ndarray, *, with_surplus: bool) -> dict:
    """Mirror of reclear_core.clear_day_with_bids with an additional inelastic
    central volume per hour. Strategic bids are capped by the strategic
    fleet's state of charge as the day advances."""
    mcp = np.full(T, np.nan)
    capped_buy: list = [np.empty((0, 2))] * T
    capped_sell: list = [np.empty((0, 2))] * T
    out = {
        "cs": np.zeros(T), "cs_ex_cap": np.zeros(T), "ps": np.zeros(T),
        "bp_strat": np.zeros(T), "bp_central": np.zeros(T),
        "dis_strat": np.zeros(T), "dis_central": np.zeros(T),
        "chg_strat": np.zeros(T),
    }
    has_s = schedule is not None and batt_s is not None and batt_s.p_mw > 0
    if has_s:
        eta = max(batt_s.eta, 1e-6)
        soc = batt_s.soc_initial * batt_s.e_mwh
        soc_lo = batt_s.soc_min * batt_s.e_mwh
        soc_hi = batt_s.soc_max * batt_s.e_mwh
    for h in range(T):
        if curves[h] is None:
            continue
        supply, demand = curves[h]
        buy_s = sell_s = np.empty((0, 2))
        if has_s:
            buy_s = schedule.buy[h] if schedule.buy[h].size else np.empty((0, 2))
            sell_s = schedule.sell[h] if schedule.sell[h].size else np.empty((0, 2))
            max_charge = min((soc_hi - soc) / eta, batt_s.p_mw)
            max_discharge = min((soc - soc_lo) * eta, batt_s.p_mw)
            buy_s = _cap_total_quantity(buy_s, max(max_charge, 0.0))
            sell_s = _cap_total_quantity(sell_s, max(max_discharge, 0.0))
        capped_buy[h], capped_sell[h] = buy_s, sell_s

        x = float(x_central[h])
        buy_c = np.array([[_PRICE_CAP - 1.0, -x]]) if x < 0 else np.empty((0, 2))
        sell_c = np.array([[_PRICE_FLOOR + 1.0, x]]) if x > 0 else np.empty((0, 2))
        buy_all = np.vstack([buy_s, buy_c]) if (buy_s.size or buy_c.size) else np.empty((0, 2))
        sell_all = np.vstack([sell_s, sell_c]) if (sell_s.size or sell_c.size) else np.empty((0, 2))
        supply_mod = _add_steps_to_curve(supply, sell_all, "supply")
        demand_mod = _add_steps_to_curve(demand, buy_all, "demand")
        p, vol = clear_hour(supply_mod, demand_mod)
        mcp[h] = p
        if with_surplus:
            surp = hourly_surplus(supply, demand, p, vol,
                                  price_cap=_PRICE_CAP, price_floor=_PRICE_FLOOR)
            out["cs"][h] = surp["cs"]
            out["cs_ex_cap"][h] = surp["cs_ex_cap"]
            out["ps"][h] = surp["ps"]
        if has_s:
            ch = _cleared_quantity(buy_s, p, side="buy")
            dis = _cleared_quantity(sell_s, p, side="sell")
            if np.isfinite(p):
                out["bp_strat"][h] = p * (dis - ch)
            out["dis_strat"][h] = dis
            out["chg_strat"][h] = ch
            soc = float(np.clip(soc + eta * ch - dis / eta, soc_lo, soc_hi))
        if np.isfinite(p):
            out["bp_central"][h] = p * x
        out["dis_central"][h] = max(x, 0.0)
    out["mcp"] = mcp
    out["capped_buy"] = capped_buy
    out["capped_sell"] = capped_sell
    return out


def central_schedule(curves: list, capped_buy: list, capped_sell: list,
                     lp: CentralLP) -> np.ndarray:
    """Surplus-maximising central schedule given capped strategic bids."""
    p_dis = np.zeros((T, lp.J))
    p_chg = np.zeros((T, lp.J))
    available = np.zeros(T, dtype=bool)
    for h in range(T):
        if curves[h] is None:
            continue
        supply, demand = curves[h]
        if capped_sell[h].size:
            supply = _add_steps_to_curve(supply, capped_sell[h], "supply")
        if capped_buy[h].size:
            demand = _add_steps_to_curve(demand, capped_buy[h], "demand")
        p_dis[h] = price_response(supply, demand, lp.mid)
        p_chg[h] = price_response(supply, demand, -lp.mid)
        available[h] = True
    return lp.solve(p_dis, p_chg, available)


def reclear_with_central(
    zone: str,
    dates: list[str],
    schedule,
    batt_s,
    central_lp: CentralLP,
    *,
    data_root: Path,
    net_import_series: pd.Series | None = None,
    n_pass: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-clear `dates` with strategic bids and the central share's response.

    Returns (baseline_mcp, counter_mcp), each (n_dates, 24). The baseline has
    no storage at all; the counterfactual has the strategic schedule (capped
    by `batt_s`, sized to the strategic capacity it represents) and the
    central schedule that maximises surplus given those bids.
    """
    zero = np.zeros(T)
    baseline = np.full((len(dates), T), np.nan)
    counter = np.full((len(dates), T), np.nan)
    for i, d_str in enumerate(dates):
        date = datetime.strptime(d_str, "%Y%m%d")
        curves = load_day_curves(zone, date, data_root=data_root,
                                 net_import_series=net_import_series)
        baseline[i] = clear_day(curves, None, None, zero, with_surplus=False)["mcp"]
        res = clear_day(curves, schedule, batt_s, zero, with_surplus=False)
        x = zero
        for _ in range(max(int(n_pass), 1)):
            x = central_schedule(curves, res["capped_buy"], res["capped_sell"], central_lp)
            res = clear_day(curves, schedule, batt_s, x, with_surplus=False)
        counter[i] = res["mcp"]
    return baseline, counter
