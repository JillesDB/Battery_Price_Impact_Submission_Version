"""
strategic_equilibrium.py — stage 4, repaired: bids of the strategic fleet by
iterated best response on the price response of the scenario days.

The operator's problem is unchanged: a 250 MW unit solves the mean-CVaR bid
program of `derive_battery_bids.derive_bids` with an own-impact term, under
the energy limits in every scenario. What changes is how the unit's scenario
prices and its own-impact slope are obtained in the iteration:

    derive_battery_bids.py                 this module
    -------------------------------------  -----------------------------------
    price shift of the rivals from one     price of every scenario day at the
    re-cleared medoid day, added to all    rivals' volume, read from that
    scenario prices of the hour            day's own price response
    rivals = the other operator types      rivals = all other strategic units,
                                           the unit's own type included
    slope from a +-3,000 MW window at the  slope over the unit's own range
    price without storage                  (+-unit size) at the rivals' volume
    damped step on the price shift,        damped step on the volumes, stop on
    stopping test on the damped step       the undamped residual, best iterate
                                           kept

For each hour t and scenario day s let p_{s,t}(X) be the clearing price when
the strategic fleet injects a net volume X (discharge positive), tabulated
from the raw curves. Centrally dispatched storage does not enter: strategic
operators do not know how much of it there is. With x_j the hourly net volume of a unit of type j and n_j the number
of such units, a unit of type i faces X_{-i} = sum_j n_j x_j - x_i. It solves
the bid program on the scenario prices p_{s,t}(X_{-i,t}) with slope

    k_{s,t} = [ p_{s,t}(X_{-i,t} - u) - p_{s,t}(X_{-i,t} + u) ] / (2u),

u the unit size. Its bids are single price steps that clear in every scenario
(the energy limits hold per scenario), so the net volume they imply is known
and the iteration runs on volumes: x <- x + gamma (BR(x) - x), with the step halved after an iteration that
moved away and lengthened otherwise. The residual is
the change in the mean scenario price between x and BR(x), in EUR/MWh.

This is an iterated best response under damping, an anticipatory equilibrium.
With risk-neutral identical units it has the same fixed point as the
'operators' objective of dispatch_cells.py up to the linearisation of the
unit's own impact, which is the check to run when the module is changed.

Output has the stage-4 layout (cluster_XX.json with the fleet's bids), so
strategic_social_grid.py evaluates a run of this module unchanged:
    results/{zone}/4_battery_bids/{n}_clusters/{run_tag}/
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace as _dc_replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from central_dispatch import T, load_day_curves, price_response
from derive_battery_bids import (
    BidSchedule, _battery_from_config, combine_and_scale_ladders, derive_bids,
    save_cluster_result,
)
from load_curves_and_drivers import PRE_EUPHEMIA_ZONES
from pipeline_utils import write_stage_params
from reclear_core import load_scheduled_netimp

_G: dict = {}


def _tabulate_day(d_str: str) -> np.ndarray:
    curves = load_day_curves(_G["zone"], datetime.strptime(d_str, "%Y%m%d"),
                             data_root=_G["data_root"],
                             net_import_series=_G["net_import_series"])
    price = np.full((T, _G["x_grid"].size), np.nan)
    for h in range(T):
        if curves[h] is not None:
            price[h] = price_response(curves[h][0], curves[h][1], _G["x_grid"])
    return price


def tabulate_price_response(zone: str, dates: list[str], x_grid: np.ndarray, *,
                            data_root: Path, net_import_series: pd.Series | None,
                            n_workers: int) -> np.ndarray:
    """(n_days, 24, nx) clearing price of each day and hour at every net
    injection in `x_grid`. An hour without curves takes the mean of the hour
    over the other days, so that it carries no information."""
    _G.update({"zone": zone, "data_root": data_root,
               "net_import_series": net_import_series, "x_grid": x_grid})
    if n_workers > 1:
        with mp.get_context("fork").Pool(n_workers) as pool:
            tabs = pool.map(_tabulate_day, dates, chunksize=4)
    else:
        tabs = [_tabulate_day(d) for d in dates]
    price = np.stack(tabs)
    hour_mean = np.nanmean(price, axis=0, keepdims=True)
    return np.where(np.isfinite(price), price, hour_mean)


def price_at(price: np.ndarray, x_grid: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """(S, T) price of every scenario day at the hourly net volume `volume`,
    (T,) for the same volume on all days or (S, T) for one volume per day."""
    if np.ndim(volume) == 2:
        pos = np.clip((volume - x_grid[0]) / (x_grid[1] - x_grid[0]), 0, x_grid.size - 1)
        lo = np.minimum(pos.astype(int), x_grid.size - 2)
        w = pos - lo
        days, hours = np.arange(price.shape[0])[:, None], np.arange(T)[None, :]
        return price[days, hours, lo] * (1.0 - w) + price[days, hours, lo + 1] * w
    pos = np.clip((volume - x_grid[0]) / (x_grid[1] - x_grid[0]), 0, x_grid.size - 1)
    lo = np.minimum(pos.astype(int), x_grid.size - 2)
    w = pos - lo
    hours = np.arange(T)
    return price[:, hours, lo] * (1.0 - w) + price[:, hours, lo + 1] * w


def net_volume(sched: BidSchedule) -> np.ndarray:
    """Hourly net volume offered by a bid schedule (sell minus buy), in MW."""
    return np.array([(sched.sell[t][:, 1].sum() if sched.sell[t].size else 0.0)
                     - (sched.buy[t][:, 1].sum() if sched.buy[t].size else 0.0)
                     for t in range(T)])


def cleared_volume(sched: BidSchedule, scen: np.ndarray) -> np.ndarray:
    """(S, T) net volume of a bid schedule that clears at the scenario prices
    `scen` it was derived on: sell steps priced at or below the price of the
    day, buy steps at or above it. Equals `net_volume` on every day when all
    steps clear on all days."""
    tol = 1e-4
    out = np.zeros(scen.shape)
    for t in range(T):
        if sched.sell[t].size:
            out[:, t] += (sched.sell[t][:, 1] * (sched.sell[t][:, 0] <= scen[:, t, None] + tol)).sum(axis=1)
        if sched.buy[t].size:
            out[:, t] -= (sched.buy[t][:, 1] * (sched.buy[t][:, 0] >= scen[:, t, None] - tol)).sum(axis=1)
    return out


def _init_type_worker(threads: int) -> None:
    import derive_battery_bids as dbb
    dbb.GUROBI_OPTIONS["Threads"] = threads
    dbb.GUROBI_FALLBACK_OPTIONS["Threads"] = threads


def _solve_type(args: tuple) -> BidSchedule:
    scen, batt, solver, k_own = args
    return derive_bids(scen, batt, solver=solver, soc_end_target=batt.soc_initial,
                       k_own_per_hour=k_own)


def iterate_cluster(price: np.ndarray, x_grid: np.ndarray, batts: list, *,
                    fleet_capacity_mw: float, unit_mw: float, n_iter: int, tol: float,
                    gamma0: float, gamma_max: float, slope_cap: float, solver: str,
                    n_workers: int = 1, gamma_min: float = 0.01,
                    volume_per_day: bool = False, max_hours: float = 0.0) -> dict:
    """Iterated best response of the unit types on the scenario days in `price`.

    With n_workers >= 2 the unit types are solved in parallel, one process
    per type, each with n_workers // n_types solver threads.
    """
    pool = None
    if n_workers >= 2:
        threads = max(1, n_workers // len(batts))
        pool = mp.get_context("fork").Pool(min(len(batts), n_workers),
                                           initializer=_init_type_worker,
                                           initargs=(threads,))
    try:
        return _iterate(price, x_grid, batts, pool, fleet_capacity_mw=fleet_capacity_mw,
                        unit_mw=unit_mw, n_iter=n_iter, tol=tol, gamma0=gamma0,
                        gamma_max=gamma_max, slope_cap=slope_cap, solver=solver,
                        gamma_min=gamma_min, volume_per_day=volume_per_day,
                        max_hours=max_hours)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def _iterate(price, x_grid, batts, pool, *, fleet_capacity_mw, unit_mw, n_iter, tol,
             gamma0, gamma_max, slope_cap, solver, gamma_min=0.01,
             volume_per_day=False, max_hours=0.0) -> dict:
    n_types = len(batts)
    n_units = fleet_capacity_mw / n_types / unit_mw      # units per type
    # Unit-scale net volume per type; with volume_per_day one per scenario day,
    # counting only the steps that clear on that day.
    x = np.zeros((n_types, price.shape[0], T) if volume_per_day else (n_types, T))
    gamma = gamma0
    prev_norm = np.inf
    best = None
    stats: list[dict] = []
    residuals: list[float] = []
    residuals_rms: list[float] = []
    converged = False
    t_start = time.perf_counter()
    for it in range(n_iter):
        fleet = n_units * x.sum(axis=0)
        clip_rates = []
        tasks = []
        for i, batt in enumerate(batts):
            others = fleet - x[i]
            scen = price_at(price, x_grid, others)
            k_raw = (price_at(price, x_grid, others - unit_mw)
                     - price_at(price, x_grid, others + unit_mw)) / (2.0 * unit_mw)
            clip_rates.append(float(np.mean(k_raw > slope_cap)))
            tasks.append((scen, batt, solver, np.clip(k_raw, 0.0, slope_cap)))
        scheds: list[BidSchedule] = (pool.map(_solve_type, tasks, chunksize=1)
                                     if pool is not None else [_solve_type(t) for t in tasks])
        for i, (sched, batt) in enumerate(zip(scheds, batts)):
            sched.diagnostics.update({"player_index": i,
                                      "sigma_initial": float(batt.soc_initial)})
        ok = [s.solve_status in ("optimal", "optimal_inaccurate") for s in scheds]
        if not all(ok):
            print(f"    iter {it}: solver status "
                  f"{[s.solve_status for s in scheds]}; failed types keep their volume",
                  flush=True)
        br = np.stack([(cleared_volume(s, tasks[i][0]) if volume_per_day else net_volume(s))
                       if ok[i] else x[i] for i, s in enumerate(scheds)])
        fleet_br = n_units * br.sum(axis=0)
        d_price = (price_at(price, x_grid, fleet_br) - price_at(price, x_grid, fleet)).mean(axis=0)
        res_max = float(np.abs(d_price).max())
        res_rms = float(np.sqrt(np.mean(d_price ** 2)))
        norm = float(np.linalg.norm(fleet_br - fleet))
        residuals.append(res_max)
        residuals_rms.append(res_rms)
        stats.append({
            "iter": it, "gamma_effective": 1.0, "gamma_volume_step": gamma,
            "max_abs_dmcp_shift": res_max, "rms_dmcp_shift": res_rms,
            "volume_residual_mw": float(np.abs(fleet_br - fleet).max()),
            "slope_clip_rate": float(np.mean(clip_rates)),
            "per_player": [s.diagnostics for s in scheds],
        })
        print(f"    iter {it:2d}: residual {res_max:6.2f} EUR/MWh (rms {res_rms:5.2f}), "
              f"volume {np.abs(fleet_br - fleet).max():7.0f} MW, step {gamma:.3f}", flush=True)
        if all(ok) and (best is None or res_max < best["residual"]):
            best = {"residual": res_max, "rms": res_rms, "iter": it, "scheds": scheds,
                    "fleet": fleet.copy(), "fleet_br": fleet_br.copy()}
        if res_max < tol:
            converged = True
            break
        if max_hours > 0 and time.perf_counter() - t_start > 3600.0 * max_hours:
            print(f"    stopped after {max_hours:g} h without meeting the test", flush=True)
            break
        # Step control: halve after a step that moved away, lengthen otherwise.
        # gamma0 is the cautious start for a fleet far from the fixed point;
        # near it the units are held by their energy limits and respond little.
        if norm > prev_norm:
            gamma = max(gamma_min, 0.5 * gamma)
        else:
            gamma = min(gamma_max, 1.25 * gamma)
        prev_norm = norm
        x = x + gamma * (br - x)
    return {"best": best, "stats": stats, "residuals": residuals,
            "residuals_rms": residuals_rms, "converged": converged,
            "n_iter_effective": len(stats)}


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bidding-zone", default="germany")
    p.add_argument("--zone", default="DE")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("config/config.default.yaml"))
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--n-clusters", type=int, default=5)
    p.add_argument("--cluster", type=int, default=None, help="One day type only.")
    p.add_argument("--fleet-capacity-gw", type=float, required=True)
    p.add_argument("--unit-mw", type=float, default=250.0)
    p.add_argument("--duration-h", type=float, default=1.0)
    p.add_argument("--sigma-list", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5],
                   help="State of charge at the start and end of the day, one unit "
                        "type per value; the types hold equal shares of the fleet.")
    p.add_argument("--lambda", dest="lam", type=float, default=0.1,
                   help="Weight on CVaR (0 = risk neutral); theta of Wang and Udell is 1 - lambda.")
    p.add_argument("--alpha", type=float, default=0.95)
    p.add_argument("--n-iter", type=int, default=40)
    p.add_argument("--tol", type=float, default=0.1,
                   help="Stop when the undamped residual is below this (EUR/MWh).")
    p.add_argument("--gamma0", type=float, default=None,
                   help="Step on the volumes; default 2 / (units in the fleet + 2).")
    p.add_argument("--gamma-max", type=float, default=0.5,
                   help="Upper limit of the step when the residual keeps falling.")
    p.add_argument("--gamma-min", type=float, default=0.01,
                   help="Lower limit of the step after halvings. Cells whose price response "
                        "is steep cycle at 0.01 (Germany 8 GW, day type 5) and need less.")
    p.add_argument("--volume-per-day", action="store_true",
                   help="Iterate on the volume that clears on each scenario day instead of "
                        "the offered volume. Differs only where a step does not clear on "
                        "every day (Germany, day type 5, 6 and 8 GW).")
    p.add_argument("--exclude-days", nargs="*", default=[],
                   help="YYYYMMDD member days left out of the scenarios (outliers); they "
                        "stay in the evaluation.")
    p.add_argument("--max-hours", type=float, default=0.0,
                   help="Stop and save the best iterate after this many hours (0 = no limit), "
                        "so that a job does not lose it at the walltime.")
    p.add_argument("--slope-cap", type=float, default=0.5)
    p.add_argument("--volume-step-mw", type=float, default=25.0)
    p.add_argument("--solver", default="auto")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--run-tag", required=True)
    p.add_argument("--scheduled-netimp", type=Path, default=Path(
        "data/scheduled_exchanges/denmark/scheduled_net_position_DK_2025.csv"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    zone_dir = args.results_root / args.bidding_zone
    out_dir = zone_dir / "4_battery_bids" / f"{args.n_clusters}_clusters" / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with (zone_dir / "2_clustering" / f"{args.n_clusters}_clusters" / "member_days.json").open() as fh:
        member_days = {int(k): list(v) for k, v in json.load(fh).items()}
    clusters = [args.cluster] if args.cluster is not None else sorted(member_days)

    net_import_series = None
    if args.zone in PRE_EUPHEMIA_ZONES and args.scheduled_netimp.exists():
        net_import_series = load_scheduled_netimp(args.scheduled_netimp)

    fleet_mw = 1000.0 * args.fleet_capacity_gw
    template = _battery_from_config(cfg, p_mw_override=args.unit_mw,
                                    duration_h_override=args.duration_h,
                                    lam_override=args.lam, alpha_override=args.alpha)
    batts = [_dc_replace(template, soc_initial=float(s)) for s in args.sigma_list]
    n_units_total = fleet_mw / args.unit_mw
    gamma0 = args.gamma0 if args.gamma0 is not None else min(0.5, 2.0 / (n_units_total + 2.0))
    x_max = fleet_mw + args.unit_mw
    x_grid = np.linspace(-x_max, x_max, 2 * int(round(x_max / args.volume_step_mw)) + 1)

    params = {
        "module": "strategic_equilibrium", "fleet_capacity_gw": args.fleet_capacity_gw,
        "per_player_mw": args.unit_mw, "duration_h": args.duration_h,
        "n_players": len(batts), "sigma_list": list(args.sigma_list),
        "lam": args.lam, "alpha": args.alpha, "eta": float(template.eta),
        "n_iter": args.n_iter, "fp_tol": args.tol, "gamma0": gamma0,
        "gamma_max": args.gamma_max, "gamma_min": args.gamma_min,
        "volume_per_day": args.volume_per_day, "exclude_days": list(args.exclude_days),
        "slope_cap": args.slope_cap, "slope_window_mw": args.unit_mw,
        "volume_step_mw": args.volume_step_mw, "soc_constraint": "per_scenario",
        "anticipation": "strategic fleet less own unit, on every scenario day",
        "central_capacity_gw": 0.0,
    }
    for cluster in clusters:
        days = [d for d in member_days[cluster] if str(d) not in set(args.exclude_days)]
        t0 = time.perf_counter()
        price = tabulate_price_response(args.zone, days, x_grid, data_root=args.data_root,
                                        net_import_series=net_import_series,
                                        n_workers=args.n_workers)
        print(f"[strategic_equilibrium] cluster {cluster}: {len(days)} scenario days, "
              f"{args.fleet_capacity_gw:g} GW, step {gamma0:.3f}, tabulated in "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
        res = iterate_cluster(price, x_grid, batts, fleet_capacity_mw=fleet_mw,
                              unit_mw=args.unit_mw, n_iter=args.n_iter, tol=args.tol,
                              gamma0=gamma0, gamma_max=args.gamma_max,
                              slope_cap=args.slope_cap, solver=args.solver,
                              n_workers=args.n_workers, gamma_min=args.gamma_min,
                              volume_per_day=args.volume_per_day,
                              max_hours=args.max_hours)
        best = res["best"]
        if best is None:
            print(f"[strategic_equilibrium] cluster {cluster}: no iteration solved", flush=True)
            return 1
        agg = combine_and_scale_ladders(best["scheds"], per_player_lp_mw=args.unit_mw,
                                        fleet_capacity_mw=fleet_mw)
        base = price_at(price, x_grid, np.zeros(T)).mean(axis=0)[None, :]
        counter = price_at(price, x_grid, best["fleet_br"]).mean(axis=0)[None, :]
        out = out_dir / f"cluster_{cluster:02d}.json"
        save_cluster_result(
            out, aggregate=agg, per_player=best["scheds"],
            convergence=res["residuals"], convergence_rms=res["residuals_rms"],
            solve_stats_by_iter=res["stats"], converged=res["converged"],
            n_iter_effective=res["n_iter_effective"], dates_representative=days,
            baseline_mcp_anticipated=base, counterfactual_mcp_anticipated=counter,
            delta_mcp_anticipated=counter - base,
            stage4_params={**params, "best_iter": best["iter"],
                           "best_residual_eur_mwh": best["residual"],
                           "best_residual_rms_eur_mwh": best["rms"]})
        print(f"[strategic_equilibrium] cluster {cluster}: best iterate {best['iter']}, "
              f"residual {best['residual']:.2f} EUR/MWh (rms {best['rms']:.2f}), "
              f"converged {res['converged']}, {time.perf_counter() - t0:.0f}s -> {out}",
              flush=True)
    name = ("_stage_params.json" if args.cluster is None
            else f"_stage_params_c{args.cluster:02d}.json")
    write_stage_params(out_dir, params, name=name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
