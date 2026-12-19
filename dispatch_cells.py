"""
dispatch_cells.py — exact dispatch cells: objective x information.

Separates the two differences between storage that bids on its own account and
storage that is dispatched within the clearing: what the dispatch maximises,
and what is known when it is decided. Every cell is a volume schedule for a
fleet of C GW, solved on the tabulated price response of the raw curves and
then evaluated by re-clearing every member day. No bid program, no iteration
and no slope approximation are involved.

Objective
---------
For each hour t let p_t(X) be the clearing price when the fleet injects a net
volume X (X > 0 discharge, X < 0 charge). With N identical operators that each
hold C / N and choose volumes, operator j maximises sum_t p_t(X_t) x_{j,t}.
In the symmetric outcome x_j = X / N, and the first-order condition
p_t + p_t' X_t / N = (value of stored energy) is the first-order condition of

    max  sum_t  [ (1/N) p_t(X_t) X_t  +  (1 - 1/N) int_0^{X_t} p_t(u) du ]

over the fleet schedule, subject to the fleet's energy and power limits. N = 1
is a single profit-maximising operator, N -> infinity the surplus-maximising
schedule (the central dispatch of central_dispatch.py), and N = C / 250 MW the
fleet of 250 MW operators of the paper. On step curves the revenue term is not
concave, so the schedule is found by dynamic programming over a state-of-charge
grid, and the characterisation is checked by letting one operator deviate
against the others' volumes (column deviation_gain_share).

Information
-----------
    own_day    the schedule is chosen on the day's own order book;
    day_type   one schedule per day type (stage-2 cluster), chosen on the mean
               price response of its member days;
    forecast   one schedule per day, chosen on the mean price response of the
               K days whose day-ahead forecasts are closest (information_sets.py),
               the day itself excluded.

Under day_type and forecast the schedule is committed before the curves are
known, and the objective is the expectation over the scenario days.

Outputs -> results/{zone}/8_sensitivities/dispatch_cells/{out_tag}/
    cells_results.csv     one row per (capacity, objective, information):
                          annualised welfare split, price moments, cycles
    cells_daily.csv.gz    the same per day
    cells_hourly.npz      hourly baseline price, and per cell the hourly price
                          and net volume (discharge positive)
    _stage_params.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from central_dispatch import T, clear_day, load_day_curves, price_response
from derive_battery_bids import _battery_from_config
from information_sets import forecast_neighbours
from load_curves_and_drivers import PRE_EUPHEMIA_ZONES
from pipeline_utils import write_stage_params
from reclear_core import load_scheduled_netimp
from strategic_social_grid import DAYS_PER_YEAR, _moments

OBJECTIVES = ("planner", "operators", "monopolist")
INFORMATION = ("own_day", "day_type", "forecast")
_BLOCKED = -1e18


# ---------------------------------------------------------------------------
# Schedule by dynamic programming on a state-of-charge grid.
# ---------------------------------------------------------------------------
class ScheduleDP:
    """Schedule of one storage size that maximises sum_t reward[t](x_t).

    reward[t] is tabulated on `x_grid` (MW, discharge positive). A move between
    two state-of-charge levels fixes the net volume of the hour, so any reward
    shape is handled, concave or not. The day starts and ends at `soc0_frac`.
    """

    def __init__(self, x_grid: np.ndarray, p_mw: float, e_mwh: float, eta: float,
                 soc_min: float, soc_max: float, soc0_frac: float, n_soc: int):
        levels = np.linspace(soc_min * e_mwh, soc_max * e_mwh, n_soc)
        self.i0 = int(np.argmin(np.abs(levels - soc0_frac * e_mwh)))
        d_e = levels[None, :] - levels[:, None]                    # to - from
        self.x = np.where(d_e >= 0, -d_e / eta, -d_e * eta)        # MW over one hour
        self.infeasible = np.abs(self.x) > p_mw + 1e-9
        pos = np.clip((self.x - x_grid[0]) / (x_grid[1] - x_grid[0]), 0, x_grid.size - 1)
        self.lo = np.minimum(pos.astype(int), x_grid.size - 2)
        self.w = pos - self.lo
        self.n_soc = n_soc

    def solve(self, reward: np.ndarray) -> np.ndarray:
        value = np.full(self.n_soc, _BLOCKED)
        value[self.i0] = 0.0
        choice = np.zeros((T, self.n_soc), dtype=int)
        for t in range(T - 1, -1, -1):
            r = reward[t][self.lo] * (1.0 - self.w) + reward[t][self.lo + 1] * self.w
            r[self.infeasible] = _BLOCKED
            q = r + value[None, :]
            choice[t] = q.argmax(axis=1)
            value = q.max(axis=1)
        x = np.zeros(T)
        i = self.i0
        for t in range(T):
            j = choice[t, i]
            x[t] = self.x[i, j]
            i = j
        return x


def fleet_reward(x_grid: np.ndarray, price: np.ndarray, n_operators: float,
                 degradation_cost: float) -> np.ndarray:
    """(1/N) p X + (1 - 1/N) int_0^X p du per hour, on `x_grid`.

    `price` is (T, nx); an hour without curves (NaN) admits no volume.
    """
    p = np.nan_to_num(price, nan=0.0)
    dx = x_grid[1] - x_grid[0]
    area = np.concatenate([np.zeros((T, 1)),
                           np.cumsum(0.5 * (p[:, 1:] + p[:, :-1]) * dx, axis=1)], axis=1)
    i_zero = int(np.argmin(np.abs(x_grid)))
    area -= area[:, [i_zero]]
    share = 0.0 if np.isinf(n_operators) else 1.0 / n_operators
    reward = share * p * x_grid[None, :] + (1.0 - share) * area
    reward -= degradation_cost * np.maximum(x_grid, 0.0)[None, :]
    missing = ~np.isfinite(price).all(axis=1)
    reward[missing] = _BLOCKED
    reward[missing, i_zero] = 0.0
    return reward


def deviation_gain(x_grid: np.ndarray, price: np.ndarray, x_fleet: np.ndarray,
                   n_operators: float, unit_dp: ScheduleDP, y_grid: np.ndarray,
                   degradation_cost: float) -> tuple[float, float]:
    """Profit of one operator at its share of `x_fleet`, and what it gains by
    its best schedule against the unchanged volumes of the other operators."""
    p = np.nan_to_num(price, nan=0.0)
    others = x_fleet * (n_operators - 1.0) / n_operators
    reward = np.empty((T, y_grid.size))
    profit = 0.0
    for t in range(T):
        reward[t] = (np.interp(others[t] + y_grid, x_grid, p[t]) * y_grid
                     - degradation_cost * np.maximum(y_grid, 0.0))
        y_t = x_fleet[t] / n_operators
        profit += (np.interp(x_fleet[t], x_grid, p[t]) * y_t
                   - degradation_cost * max(y_t, 0.0))
    y_best = unit_dp.solve(reward)
    best = sum(np.interp(others[t] + y_best[t], x_grid, p[t]) * y_best[t]
               - degradation_cost * max(y_best[t], 0.0) for t in range(T))
    return profit, max(best - profit, 0.0)


# ---------------------------------------------------------------------------
# Workers. Globals are set in the parent before the pool forks.
# ---------------------------------------------------------------------------
_G: dict = {}


def _tabulate_day(task: tuple[int, str]) -> dict:
    cluster, d_str = task
    curves = load_day_curves(_G["zone"], datetime.strptime(d_str, "%Y%m%d"),
                             data_root=_G["data_root"],
                             net_import_series=_G["net_import_series"])
    price = np.full((T, _G["x_grid"].size), np.nan, dtype=np.float32)
    for h in range(T):
        if curves[h] is not None:
            price[h] = price_response(curves[h][0], curves[h][1], _G["x_grid"])
    return {"cluster": cluster, "date": d_str, "price": price}


def _n_operators(objective: str, capacity_mw: float) -> float:
    if objective == "planner":
        return np.inf
    if objective == "monopolist":
        return 1.0
    return max(capacity_mw / _G["operator_mw"], 1.0)


def _plan(price: np.ndarray, capacity_gw: float, objective: str) -> tuple[np.ndarray, float, float]:
    """Schedule of one cell on the price table `price`, with the deviation check."""
    n_op = _n_operators(objective, 1000.0 * capacity_gw)
    x = _G["fleet_dp"][capacity_gw].solve(
        fleet_reward(_G["x_grid"], price, n_op, _G["degradation_cost"]))
    if objective != "operators" or n_op <= 1.0:
        return x, np.nan, np.nan
    y_grid = _G["y_frac"] * 1000.0 * capacity_gw / n_op
    profit, gain = deviation_gain(_G["x_grid"], price, x, n_op, _G["unit_dp"][capacity_gw],
                                  y_grid, _G["degradation_cost"])
    return x, profit, gain


def _evaluate_day(i_day: int) -> dict:
    d_str = _G["dates"][i_day]
    cluster = int(_G["clusters"][i_day])
    curves = load_day_curves(_G["zone"], datetime.strptime(d_str, "%Y%m%d"),
                             data_root=_G["data_root"],
                             net_import_series=_G["net_import_series"])
    zero = np.zeros(T)
    base = clear_day(curves, None, None, zero, with_surplus=True)
    tables = {"own_day": _G["price"][i_day].astype(float)}
    if "forecast" in _G["information"]:
        tables["forecast"] = np.nanmean(_G["price"][_G["neighbours"][i_day]], axis=0)
    rows: list[dict] = []
    for capacity_gw in _G["capacities"]:
        for objective in _G["objectives"]:
            for info in _G["information"]:
                if info == "day_type":
                    x, profit, gain = _G["type_plans"][(cluster, capacity_gw, objective)]
                else:
                    x, profit, gain = _plan(tables[info], capacity_gw, objective)
                res = clear_day(curves, None, None, x, with_surplus=True)
                d_cs = res["cs"].sum() - base["cs"].sum()
                d_ps = res["ps"].sum() - base["ps"].sum()
                margin = res["bp_central"].sum()
                rows.append({
                    "cluster": cluster, "date": d_str, "capacity_gw": capacity_gw,
                    "objective": objective, "information": info,
                    "d_cs_eur": d_cs,
                    "d_cs_ex_cap_eur": res["cs_ex_cap"].sum() - base["cs_ex_cap"].sum(),
                    "d_ps_eur": d_ps, "margin_eur": margin,
                    "d_total_surplus_eur": d_cs + d_ps + margin,
                    "discharge_mwh": res["dis_central"].sum(),
                    "planned_unit_profit_eur": profit, "planned_deviation_gain_eur": gain,
                    "mcp": res["mcp"].astype(np.float32), "net_mw": x.astype(np.float32),
                })
    return {"i_day": i_day, "base_mcp": base["mcp"].astype(np.float32), "rows": rows}


# ---------------------------------------------------------------------------
def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bidding-zone", required=True)
    p.add_argument("--zone", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("config/config.default.yaml"))
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--n-clusters", type=int, default=5)
    p.add_argument("--capacity-grid-gw", type=float, nargs="+",
                   default=[2, 4, 6, 8, 10, 12, 15])
    p.add_argument("--objectives", nargs="+", choices=OBJECTIVES, default=list(OBJECTIVES))
    p.add_argument("--information", nargs="+", choices=INFORMATION, default=list(INFORMATION))
    p.add_argument("--operator-mw", type=float, default=250.0,
                   help="Unit size of the 'operators' objective; N = capacity / unit size.")
    p.add_argument("--duration-h", type=float, default=None)
    p.add_argument("--soc-initial", type=float, default=0.3,
                   help="State of charge at the start and end of the day (the central "
                        "share of the capacity x share grid uses 0.3).")
    p.add_argument("--degradation-cost", type=float, default=0.0,
                   help="EUR per MWh discharged, charged in every objective.")
    p.add_argument("--n-neighbours", type=int, default=50,
                   help="Scenario days of the 'forecast' information set.")
    p.add_argument("--fuel-weight", type=float, default=1.0,
                   help="Weight of the gas-plant marginal cost against the 24-hour "
                        "residual-load profile in the forecast distance; 0 drops it.")
    p.add_argument("--volume-step-mw", type=float, default=25.0,
                   help="Grid step of the tabulated price response.")
    p.add_argument("--n-soc", type=int, default=181,
                   help="State-of-charge levels of the dynamic program.")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--max-days-per-cluster", type=int, default=0,
                   help="Smoke-test limit; 0 uses every member day.")
    p.add_argument("--out-tag", default="main")
    p.add_argument("--scheduled-netimp", type=Path, default=Path(
        "data/scheduled_exchanges/denmark/scheduled_net_position_DK_2025.csv"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    zone_dir = args.results_root / args.bidding_zone
    out_dir = zone_dir / "8_sensitivities" / "dispatch_cells" / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    with (zone_dir / "2_clustering" / f"{args.n_clusters}_clusters" / "member_days.json").open() as fh:
        member_days = {int(k): list(v) for k, v in json.load(fh).items()}
    tasks: list[tuple[int, str]] = []
    for cluster, days in sorted(member_days.items()):
        if args.max_days_per_cluster > 0:
            days = days[:args.max_days_per_cluster]
        tasks += [(cluster, d) for d in days]

    net_import_series = None
    if args.zone in PRE_EUPHEMIA_ZONES and args.scheduled_netimp.exists():
        net_import_series = load_scheduled_netimp(args.scheduled_netimp)

    batt = _battery_from_config(cfg, duration_h_override=args.duration_h)
    duration_h = batt.e_mwh / batt.p_mw
    capacities = [float(c) for c in args.capacity_grid_gw]
    x_max = 1000.0 * max(capacities)
    x_grid = np.linspace(-x_max, x_max, 2 * int(round(x_max / args.volume_step_mw)) + 1)

    _G.update({"zone": args.zone, "data_root": args.data_root,
               "net_import_series": net_import_series, "x_grid": x_grid})
    ctx = mp.get_context("fork")
    t0 = time.perf_counter()
    print(f"[dispatch_cells] tabulating the price response of {len(tasks)} days, "
          f"workers {args.n_workers}", flush=True)
    if args.n_workers > 1:
        with ctx.Pool(args.n_workers) as pool:
            tabs = pool.map(_tabulate_day, tasks, chunksize=4)
    else:
        tabs = [_tabulate_day(t) for t in tasks]
    dates = [r["date"] for r in tabs]
    clusters = np.array([r["cluster"] for r in tabs], dtype=np.int16)
    price = np.stack([r["price"] for r in tabs])
    del tabs
    print(f"[dispatch_cells] tabulated in {time.perf_counter() - t0:.0f}s", flush=True)

    def _dp(p_mw: float) -> ScheduleDP:
        return ScheduleDP(x_grid, p_mw, p_mw * duration_h,
                          float(batt.eta), float(batt.soc_min), float(batt.soc_max),
                          args.soc_initial, args.n_soc)

    y_frac = np.linspace(-1.0, 1.0, 401)
    unit_dp = {}
    for c in capacities:
        u_mw = 1000.0 * c / max(1000.0 * c / args.operator_mw, 1.0)
        unit_dp[c] = ScheduleDP(y_frac * u_mw, u_mw, u_mw * duration_h, float(batt.eta),
                                float(batt.soc_min), float(batt.soc_max),
                                args.soc_initial, args.n_soc)
    _G.update({
        "dates": dates, "clusters": clusters, "price": price, "capacities": capacities,
        "objectives": list(args.objectives), "information": list(args.information),
        "operator_mw": args.operator_mw, "degradation_cost": args.degradation_cost,
        "fleet_dp": {c: _dp(1000.0 * c) for c in capacities},
        "unit_dp": unit_dp, "y_frac": y_frac,
    })

    if "forecast" in args.information:
        _G["neighbours"] = forecast_neighbours(
            zone_dir / "0_data_quality", dates, args.n_neighbours,
            fuel_weight=args.fuel_weight)
    if "day_type" in args.information:
        type_plans = {}
        for cluster in sorted(set(clusters.tolist())):
            mean_price = np.nanmean(price[clusters == cluster], axis=0)
            for c in capacities:
                for objective in args.objectives:
                    type_plans[(cluster, c, objective)] = _plan(mean_price, c, objective)
        _G["type_plans"] = type_plans

    t0 = time.perf_counter()
    print(f"[dispatch_cells] capacities {capacities}, objectives {args.objectives}, "
          f"information {args.information}", flush=True)
    if args.n_workers > 1:
        with ctx.Pool(args.n_workers) as pool:
            results = pool.map(_evaluate_day, range(len(dates)), chunksize=4)
    else:
        results = [_evaluate_day(i) for i in range(len(dates))]
    print(f"[dispatch_cells] re-cleared in {time.perf_counter() - t0:.0f}s", flush=True)

    # ---- assemble ----
    cells = [(c, o, i) for c in capacities for o in args.objectives for i in args.information]
    cell_index = {cell: k for k, cell in enumerate(cells)}
    mcp = np.full((len(cells), len(dates), T), np.nan, dtype=np.float32)
    net = np.full((len(cells), len(dates), T), np.nan, dtype=np.float32)
    base_mcp = np.vstack([res["base_mcp"] for res in results])
    daily_rows: list[dict] = []
    for res in results:
        for r in res["rows"]:
            k = cell_index[(r["capacity_gw"], r["objective"], r["information"])]
            mcp[k, res["i_day"]] = r.pop("mcp")
            net[k, res["i_day"]] = r.pop("net_mw")
            daily_rows.append(r)
    daily = pd.DataFrame(daily_rows)
    daily.to_csv(out_dir / "cells_daily.csv.gz", index=False)
    np.savez_compressed(
        out_dir / "cells_hourly.npz", dates=np.array(dates), cluster=clusters,
        base_mcp=base_mcp, capacity_gw=np.array([c[0] for c in cells], dtype=np.float32),
        objective=np.array([c[1] for c in cells]), information=np.array([c[2] for c in cells]),
        mcp=mcp, net_mw=net)

    # Annualisation: mean day x 365.25, clusters weighted by their member count
    # (identical to the plain mean when every member day is evaluated).
    weights = {c: len(v) for c, v in member_days.items()}
    n_days_total = sum(weights.values())
    value_cols = ["d_cs_eur", "d_cs_ex_cap_eur", "d_ps_eur", "margin_eur",
                  "d_total_surplus_eur", "discharge_mwh",
                  "planned_unit_profit_eur", "planned_deviation_gain_eur"]
    keys = ["capacity_gw", "objective", "information"]
    by_cluster = daily.groupby(keys + ["cluster"])[value_cols].mean().reset_index()
    by_cluster["n_members"] = by_cluster["cluster"].map(weights)
    rows = []
    for (c, o, i), g in by_cluster.groupby(keys):
        row = {"capacity_gw": c, "objective": o, "information": i,
               "n_operators": _n_operators(o, 1000.0 * c)}
        for col in value_cols:
            row["annual_" + col] = (float((g[col] * g["n_members"]).sum())
                                    / n_days_total * DAYS_PER_YEAR)
        k = cell_index[(c, o, i)]
        row.update(_moments(base_mcp.astype(float), mcp[k].astype(float)))
        row["price_volatility_change_pct"] = (
            100.0 * (row["counter_price_std"] / row["base_price_std"] - 1.0)
            if row.get("base_price_std") else np.nan)
        row["cycles_per_day"] = (row["annual_discharge_mwh"] / DAYS_PER_YEAR
                                 / (1000.0 * c * duration_h))
        row["deviation_gain_share"] = (
            row["annual_planned_deviation_gain_eur"] / row["annual_planned_unit_profit_eur"]
            if row["annual_planned_unit_profit_eur"] > 0 else np.nan)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(keys)
    table.to_csv(out_dir / "cells_results.csv", index=False)

    write_stage_params(out_dir, {
        "bidding_zone": args.bidding_zone, "zone": args.zone,
        "capacity_grid_gw": capacities, "objectives": list(args.objectives),
        "information": list(args.information), "operator_mw": args.operator_mw,
        "duration_h": duration_h, "eta": float(batt.eta), "soc_initial": args.soc_initial,
        "degradation_cost": args.degradation_cost, "n_neighbours": args.n_neighbours,
        "fuel_weight": args.fuel_weight, "volume_step_mw": args.volume_step_mw,
        "n_soc": args.n_soc, "n_clusters": args.n_clusters,
        "max_days_per_cluster": args.max_days_per_cluster,
        "n_days_evaluated": len(dates), "n_days_sample": n_days_total,
        "days_per_year": DAYS_PER_YEAR,
    })
    print(f"[dispatch_cells] wrote -> {out_dir}")
    show = ["capacity_gw", "objective", "information", "annual_d_total_surplus_eur",
            "annual_d_cs_eur", "annual_d_ps_eur", "annual_margin_eur",
            "price_volatility_change_pct", "cycles_per_day", "deviation_gain_share"]
    with pd.option_context("display.width", 220, "display.float_format", "{:,.2f}".format):
        print(table[show].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
