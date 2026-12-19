"""
reclear_core.py — pure reclear primitives shared by stages 4 and 5.

Extracted from the old embed_battery_and_reclear.py so that:
- Stage 4 (`derive_battery_bids.py`) can call the reclear inside the
  iterated best-response loop (per iteration k, tile the aggregate bids
  to fleet scale, reclear representative days, compute anticipated dMCP).
- Stage 5 (`reclear_and_analyze.py`) can call the same reclear once as
  the final empirical placement step.

No fixed-point loop lives here — that's a stage-4 concern. This module holds
only the deterministic single-schedule reclear primitives.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from clearing import clear_hour, inject_coupling_flow, _demand_step, _supply_step
from load_curves_and_drivers import load_hour_curves


def load_scheduled_netimp(path: Path) -> pd.Series:
    """Load Denmark-wide scheduled net-import series indexed by Time_CET (MW)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df["NetImp_DK"].astype(float)


def _add_steps_to_curve(curve: np.ndarray, added_steps: np.ndarray,
                        side: str) -> np.ndarray:
    """Add battery step bids to a raw curve.

    Supply side (sell): shift cumulative volume up for all prices >= bid price.
    Demand side (buy):  shift cumulative demand up for all prices <= bid price.
    Follows the reference-repo modify_raw_bidding_curve convention.
    """
    if curve.size == 0 or added_steps.size == 0:
        return curve.copy() if curve.size else np.empty((0, 2), dtype=float)
    out = curve.copy()
    for p_bid, q in added_steps:
        if q <= 0:
            continue
        if side == "supply":
            out[out[:, 0] >= p_bid, 1] += q
        else:
            out[out[:, 0] <= p_bid, 1] += q
    if side == "supply":
        out[:, 1] = np.maximum.accumulate(out[:, 1])
    else:
        out[:, 1] = np.minimum.accumulate(out[:, 1])
    return out


def _cap_total_quantity(steps: np.ndarray, cap: float) -> np.ndarray:
    if steps.size == 0 or cap <= 0:
        return np.empty((0, 2), dtype=float)
    total = steps[:, 1].sum()
    if total <= cap:
        return steps
    factor = cap / total
    scaled = steps.copy()
    scaled[:, 1] *= factor
    return scaled


def residual_slope_window(
    supply: np.ndarray,
    demand: np.ndarray,
    mcp: float,
    epsilon_mw: float,
) -> float:
    """Mean local slope dp/dq of the residual supply-demand balance around `mcp`,
    averaged over a ±`epsilon_mw` window.

    Used by the stage-4 price-maker QP to build a per-hour own-impact coefficient
    `k_t = dp/dq | mcp`. The window mitigates the point-slope pathology on step
    curves — evaluating at a single price step can give either 0 (flat segment)
    or ∞ (step edge). Averaging over ±ε in MW smooths this out and captures the
    slope that a fleet-scale bid actually experiences.

    Implementation
    --------------
    The balance `B(p) = S(p) - D(p)` is monotone-nondecreasing in `p`
    (supply nondecreasing, demand nonincreasing). At market clearing, B(p*) ≈ 0.
    A demand shock of +ε MW shifts the clearing point to `p_hi` such that
    `B(p_hi) = +ε`; a shock of −ε MW gives `p_lo` such that `B(p_lo) = −ε`.
    Mean slope over the window:
        k = (p_hi − p_lo) / (2 · ε)
    Returns 0.0 when the window extends beyond curve support (no local
    price-impact defined at that clearing point) or ε ≤ 0.
    """
    if not np.isfinite(mcp) or epsilon_mw <= 0:
        return 0.0
    s = np.asarray(supply, dtype=float)
    d = np.asarray(demand, dtype=float)
    if s.size == 0 or d.size == 0:
        return 0.0
    prices = np.unique(np.concatenate([s[:, 0], d[:, 0]]))
    S = _supply_step(s, prices)
    D = _demand_step(d, prices)
    balance = S - D
    # `balance` is nondecreasing in `prices`; use searchsorted on the values.
    idx_lo = int(np.clip(np.searchsorted(balance, -epsilon_mw, side="left"),
                         0, len(prices) - 1))
    idx_hi = int(np.clip(np.searchsorted(balance, +epsilon_mw, side="left"),
                         0, len(prices) - 1))
    p_lo = float(prices[idx_lo])
    p_hi = float(prices[idx_hi])
    if p_hi <= p_lo:
        return 0.0
    return (p_hi - p_lo) / (2.0 * epsilon_mw)


def _cleared_quantity(steps: np.ndarray, mcp: float, *, side: str) -> float:
    if steps.size == 0 or np.isnan(mcp):
        return 0.0
    if side == "sell":
        return float(steps[steps[:, 0] <= mcp, 1].sum())
    return float(steps[steps[:, 0] >= mcp, 1].sum())


def hourly_surplus(
    supply_steps: np.ndarray,
    demand_steps: np.ndarray,
    mcp: float,
    cleared_volume: float,
    *,
    price_cap: float,
    price_floor: float,
) -> dict:
    """Incumbent consumer/producer surplus at one cleared hour.

    `supply_steps` / `demand_steps` are the INCUMBENT (pre-battery) raw curves.
    Evaluates them at the realized `mcp` to compute cs, cs_ex_cap, ps.
    """
    out = {"cs": 0.0, "cs_ex_cap": 0.0, "ps": 0.0}
    if not np.isfinite(mcp) or cleared_volume <= 0:
        return out
    s = np.asarray(supply_steps, dtype=float)
    d = np.asarray(demand_steps, dtype=float)

    if d.size:
        d_at_mcp = float(_demand_step(d, np.array([mcp], dtype=float))[0])
        remaining = min(d_at_mcp, cleared_volume)
        cs = 0.0
        cs_ex = 0.0
        prev_cum = 0.0
        for idx in np.argsort(d[:, 0])[::-1]:
            wtp = float(d[idx, 0])
            cum = float(d[idx, 1])
            vol = cum - prev_cum
            prev_cum = cum
            if vol <= 0:
                continue
            if remaining <= 0:
                break
            take = min(vol, remaining)
            remaining -= take
            wtp_eff = min(wtp, price_cap)
            contrib = (wtp_eff - mcp) * take
            cs += contrib
            if wtp < price_cap:
                cs_ex += contrib
        out["cs"] = cs
        out["cs_ex_cap"] = cs_ex

    if s.size:
        s_at_mcp = float(_supply_step(s, np.array([mcp], dtype=float))[0])
        remaining = min(s_at_mcp, cleared_volume)
        ps = 0.0
        prev_cum = 0.0
        for idx in np.argsort(s[:, 0]):
            mc = float(s[idx, 0])
            cum = float(s[idx, 1])
            vol = cum - prev_cum
            prev_cum = cum
            if vol <= 0:
                continue
            if remaining <= 0:
                break
            take = min(vol, remaining)
            remaining -= take
            mc_eff = max(mc, price_floor)
            ps += (mcp - mc_eff) * take
        out["ps"] = ps

    return out


def clear_day_with_bids(
    zone: str,
    date: datetime,
    schedule,                    # BidSchedule — from derive_battery_bids
    ref_capacity_mw: float,
    batt,                        # Battery — from derive_battery_bids
    *,
    data_root: Path,
    net_import_series: pd.Series | None = None,
    price_cap: float = 4000.0,
    price_floor: float = -500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Reclear one raw day with (baseline) and with battery bids embedded.

    `schedule.buy[h]` / `schedule.sell[h]` are per-hour (price, qty) ladders.
    `ref_capacity_mw` is the TOTAL fleet capacity to embed. The per-unit LP
    schedule is broadcast by `n_units = ref_capacity_mw / batt.p_mw`.

    Returns (baseline_mcp[24], counter_mcp[24], soc[25], surplus_dict).
    """
    n_units = float(ref_capacity_mw) / batt.p_mw if batt.p_mw > 0 else 0.0
    embed_battery = n_units > 0.0

    baseline = np.full(24, np.nan)
    counter = np.full(24, np.nan)
    soc = np.zeros(25)
    soc[0] = batt.soc_initial * batt.e_mwh * n_units
    surplus = {
        "baseline_cs": np.zeros(24), "baseline_cs_ex_cap": np.zeros(24),
        "baseline_ps": np.zeros(24), "baseline_battery_profit": np.zeros(24),
        "counter_cs": np.zeros(24), "counter_cs_ex_cap": np.zeros(24),
        "counter_ps": np.zeros(24), "counter_battery_profit": np.zeros(24),
    }

    for h in range(24):
        try:
            supply, demand = load_hour_curves(zone, date, h, data_root=data_root)
        except FileNotFoundError:
            soc[h + 1] = soc[h]
            continue
        if supply.size == 0 or demand.size == 0:
            soc[h + 1] = soc[h]
            continue

        if net_import_series is not None:
            ts = pd.Timestamp(date) + pd.Timedelta(hours=h)
            netimp = net_import_series.get(ts, np.nan)
            if not np.isnan(netimp):
                supply, demand = inject_coupling_flow(
                    supply, demand, float(netimp), variant="net",
                )

        mcp_b, vol_b = clear_hour(supply, demand)
        baseline[h] = mcp_b
        base_surp = hourly_surplus(supply, demand, mcp_b, vol_b,
                                   price_cap=price_cap, price_floor=price_floor)
        surplus["baseline_cs"][h] = base_surp["cs"]
        surplus["baseline_cs_ex_cap"][h] = base_surp["cs_ex_cap"]
        surplus["baseline_ps"][h] = base_surp["ps"]

        if not embed_battery:
            counter[h] = mcp_b
            surplus["counter_cs"][h] = base_surp["cs"]
            surplus["counter_cs_ex_cap"][h] = base_surp["cs_ex_cap"]
            surplus["counter_ps"][h] = base_surp["ps"]
            soc[h + 1] = soc[h]
            continue

        buy_steps = schedule.buy[h].copy() if schedule.buy[h].size else np.empty((0, 2))
        sell_steps = schedule.sell[h].copy() if schedule.sell[h].size else np.empty((0, 2))
        if buy_steps.size:
            buy_steps = np.column_stack([buy_steps[:, 0], buy_steps[:, 1] * n_units])
        if sell_steps.size:
            sell_steps = np.column_stack([sell_steps[:, 0], sell_steps[:, 1] * n_units])

        max_charge = min(
            (batt.soc_max * batt.e_mwh * n_units - soc[h]) / max(batt.eta, 1e-6),
            batt.p_mw * n_units,
        )
        max_discharge = min(
            (soc[h] - batt.soc_min * batt.e_mwh * n_units) * batt.eta,
            batt.p_mw * n_units,
        )
        buy_steps = _cap_total_quantity(buy_steps, max_charge)
        sell_steps = _cap_total_quantity(sell_steps, max_discharge)

        supply_mod = _add_steps_to_curve(supply, sell_steps, "supply")
        demand_mod = _add_steps_to_curve(demand, buy_steps, "demand")
        mcp_c, vol_c = clear_hour(supply_mod, demand_mod)
        counter[h] = mcp_c
        counter_surp = hourly_surplus(supply, demand, mcp_c, vol_c,
                                      price_cap=price_cap, price_floor=price_floor)
        surplus["counter_cs"][h] = counter_surp["cs"]
        surplus["counter_cs_ex_cap"][h] = counter_surp["cs_ex_cap"]
        surplus["counter_ps"][h] = counter_surp["ps"]

        charged = _cleared_quantity(buy_steps, mcp_c, side="buy")
        discharged = _cleared_quantity(sell_steps, mcp_c, side="sell")
        if np.isfinite(mcp_c):
            surplus["counter_battery_profit"][h] = mcp_c * (discharged - charged)
        soc[h + 1] = np.clip(
            soc[h] + batt.eta * charged - discharged / batt.eta,
            batt.soc_min * batt.e_mwh * n_units,
            batt.soc_max * batt.e_mwh * n_units,
        )
    return baseline, counter, soc, surplus


def slopes_per_hour_for_days(
    zone: str,
    dates: list[str],
    mcp_by_hour: np.ndarray,
    epsilon_mw: float,
    *,
    data_root: Path,
    net_import_series: pd.Series | None = None,
) -> np.ndarray:
    """Per-hour residual-supply slope k_{d,h} evaluated at `mcp_by_hour[d, h]`.

    Loads each day's raw hourly curves (with coupling injection for DK), calls
    `residual_slope_window`, and returns a (len(dates), 24) array. Entries are
    NaN where curves are missing or the MCP is not finite. Used by the stage-4
    price-maker QP to build the per-hour own-impact coefficient from the medoid
    day's residual curve at the current anticipated clearing point.
    """
    n = len(dates)
    T = 24
    out = np.full((n, T), np.nan)
    for i, d_str in enumerate(dates):
        d = datetime.strptime(d_str, "%Y%m%d")
        for h in range(T):
            mcp = float(mcp_by_hour[i, h])
            if not np.isfinite(mcp):
                continue
            try:
                supply, demand = load_hour_curves(zone, d, h, data_root=data_root)
            except FileNotFoundError:
                continue
            if supply.size == 0 or demand.size == 0:
                continue
            if net_import_series is not None:
                ts = pd.Timestamp(d) + pd.Timedelta(hours=h)
                netimp = net_import_series.get(ts, np.nan)
                if not np.isnan(netimp):
                    supply, demand = inject_coupling_flow(
                        supply, demand, float(netimp), variant="net",
                    )
            out[i, h] = residual_slope_window(supply, demand, mcp, epsilon_mw)
    return out


def reclear_all(
    zone: str,
    dates: list[str],
    schedule,
    ref_capacity_mw: float,
    batt,
    *,
    data_root: Path,
    net_import_series: pd.Series | None = None,
    price_cap: float = 4000.0,
    price_floor: float = -500.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reclear a list of representative days. Returns baseline_mcp (N,24),
    counter_mcp (N,24), surplus dict of 8 per-hour arrays."""
    baseline_mcp = np.full((len(dates), 24), np.nan)
    counter_mcp = np.full((len(dates), 24), np.nan)
    surplus_keys = ("baseline_cs", "baseline_cs_ex_cap", "baseline_ps",
                    "baseline_battery_profit", "counter_cs", "counter_cs_ex_cap",
                    "counter_ps", "counter_battery_profit")
    surplus = {k: np.zeros((len(dates), 24)) for k in surplus_keys}
    for i, d_str in enumerate(dates):
        d = datetime.strptime(d_str, "%Y%m%d")
        b, c, _soc, surp = clear_day_with_bids(
            zone, d, schedule, ref_capacity_mw, batt,
            data_root=data_root, net_import_series=net_import_series,
            price_cap=price_cap, price_floor=price_floor,
        )
        baseline_mcp[i] = b
        counter_mcp[i] = c
        for k in surplus_keys:
            surplus[k][i] = surp[k]
    return baseline_mcp, counter_mcp, surplus
