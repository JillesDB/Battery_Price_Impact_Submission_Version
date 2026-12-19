"""
strategic_social_grid.py — capacity x dispatch-share grid (post-processor).

Evaluates every pair (S, Q) on all member days of every cluster:

    S  GW of strategically bidding storage. Its bids are the stage-4 bids
       derived at fleet size S (one existing stage-4 run per S).
    Q  GW of centrally dispatched storage. Its schedule is chosen to
       maximise total surplus on the day's actual curves, given the
       strategic bids that sit in those curves.

Total market-active capacity is C = S + Q and the strategic share is
alpha = S / C, so the grid spans the two main axes of the paper.

Central dispatch
----------------
For each hour t let p_t(x) be the clearing price when the central share
injects a net inelastic volume x (x > 0 discharge, x < 0 charge) into the
curves, strategic bids included. The marginal as-bid surplus of one more MW
is p_t(x), so the central share solves

    max  sum_t  integral_0^{x_t} p_t(u) du
    s.t. soc_{t+1} = soc_t + eta c_t - d_t / eta,   x_t = d_t - c_t
         soc_min E <= soc_t <= soc_max E,  0 <= c_t, d_t <= Q
         soc_0 = soc_T = sigma E

p_t is non-increasing in x, so the objective is concave and the problem is a
linear program after p_t is tabulated on a volume grid. No local-slope
approximation and no slope cap are involved, and the end-of-day state of
charge returns to its initial value, as it does for the strategic bids.

The strategic bids are capped hour by hour by the strategic fleet's state of
charge, which depends on earlier clearing prices and therefore on the central
dispatch. The script alternates `--n-pass` times between (i) re-clearing the
day sequentially and (ii) re-solving the central schedule against the capped
strategic bids of the latest re-clear. Reported outcomes always come from a
final sequential re-clear, so the accounting is exact whatever the pass count.

Differences from strategic_social_mix.py
----------------------------------------
* central dispatch is exact on the step curves (no k q^2 / 2 term, no
  fleet-tiling factor on k, no slope cap);
* end-of-day state of charge is tied to the initial one;
* the central share responds to the strategic bids;
* strategic bids are taken from the stage-4 run of the matching strategic
  fleet size instead of scaling one run by alpha;
* a full (S, Q) grid is produced, on member days.

With --run-tag-template-central the strategic bids of a pair (S, Q) come from
the stage-4 run in which S anticipated Q. A pair without such a run falls back
to the S-only bids; the column bids_anticipate_central marks which was used.

Outputs -> results/{zone}/8_sensitivities/strategic_social_grid/{out_tag}/
    grid_results.csv        one row per (S, Q): annualised welfare split,
                            price-change moments, price volatility, volumes
    grid_by_cluster.csv     the same per cluster (daily means)
    grid_daily.csv.gz       per-day welfare deltas per (S, Q) for intervals
    grid_hourly.npz         hourly baseline price, and per (S, Q) the hourly
                            price and net cleared volume (discharge positive)
                            of the two shares; read by analyze_grid_results.py
    _stage_params.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace as _dc_replace
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from central_dispatch import (
    CentralLP, T, central_schedule, clear_day, load_day_curves,
)
from derive_battery_bids import load_bid_schedule, _battery_from_config
from load_curves_and_drivers import PRE_EUPHEMIA_ZONES
from pipeline_utils import write_stage_params
from reclear_core import load_scheduled_netimp

DAYS_PER_YEAR = 365.25


# ---------------------------------------------------------------------------
# Worker.
# ---------------------------------------------------------------------------
_G: dict = {}


def _init_worker(state: dict) -> None:
    _G.update(state)


def _process_day(task: tuple[int, str]) -> dict:
    cluster, d_str = task
    date = datetime.strptime(d_str, "%Y%m%d")
    curves = load_day_curves(_G["zone"], date, data_root=_G["data_root"],
                             net_import_series=_G["net_import_series"])
    zero = np.zeros(T)
    base = clear_day(curves, None, None, zero, with_surplus=True)
    base_mcp = base["mcp"]
    base_cs, base_cs_ex, base_ps = base["cs"].sum(), base["cs_ex_cap"].sum(), base["ps"].sum()

    rows: list[dict] = []
    for s_gw in _G["strategic_grid"]:
        batt_s = _G["batteries"].get((s_gw, cluster))
        for q_gw in _G["central_grid"]:
            if s_gw + q_gw > _G["max_total_gw"] + 1e-9 or (s_gw == 0 and q_gw == 0):
                continue
            # Bids derived with this central share anticipated, if such a
            # stage-4 run exists; otherwise the bids of the S-only run.
            sched = _G["schedules"].get((s_gw, q_gw, cluster))
            anticipating = sched is not None and q_gw > 0
            if sched is None:
                sched = _G["schedules"].get((s_gw, 0.0, cluster))
            if s_gw > 0 and sched is None:
                continue
            strat_only = None
            if sched is not None:
                strat_only = clear_day(curves, sched, batt_s, zero,
                                       with_surplus=(q_gw == 0))
            if q_gw == 0:
                final = strat_only
                x = zero
            else:
                lp = _G["central_lps"][q_gw]
                cap_b = strat_only["capped_buy"] if strat_only else [np.empty((0, 2))] * T
                cap_s = strat_only["capped_sell"] if strat_only else [np.empty((0, 2))] * T
                x = zero
                final = None
                n_pass = _G["n_pass"] if sched is not None else 1
                for _ in range(n_pass):
                    x = central_schedule(curves, cap_b, cap_s, lp)
                    final = clear_day(curves, sched, batt_s, x, with_surplus=False)
                    cap_b, cap_s = final["capped_buy"], final["capped_sell"]
                final = clear_day(curves, sched, batt_s, x, with_surplus=True)
            mcp = final["mcp"]
            d_cs = final["cs"].sum() - base_cs
            d_cs_ex = final["cs_ex_cap"].sum() - base_cs_ex
            d_ps = final["ps"].sum() - base_ps
            bp_s = final["bp_strat"].sum()
            bp_c = final["bp_central"].sum()
            rows.append({
                "cluster": cluster, "date": d_str,
                "strategic_gw": float(s_gw), "central_gw": float(q_gw),
                "bids_anticipate_central": bool(anticipating),
                "d_cs_eur": d_cs, "d_cs_ex_cap_eur": d_cs_ex, "d_ps_eur": d_ps,
                "bp_strategic_eur": bp_s, "bp_central_eur": bp_c,
                "d_total_surplus_eur": d_cs + d_ps + bp_s + bp_c,
                "dis_strategic_mwh": final["dis_strat"].sum(),
                "dis_central_mwh": final["dis_central"].sum(),
                "mcp": mcp.astype(np.float32),
                "net_strategic_mw": (final["dis_strat"] - final["chg_strat"]).astype(np.float32),
                "net_central_mw": np.asarray(x, dtype=np.float32),
            })
    return {"cluster": cluster, "date": d_str,
            "base_mcp": base_mcp.astype(np.float32), "rows": rows}


# ---------------------------------------------------------------------------
# Aggregation.
# ---------------------------------------------------------------------------
def _moments(base: np.ndarray, counter: np.ndarray) -> dict:
    ok = np.isfinite(base) & np.isfinite(counter)
    b, c = base[ok], counter[ok]
    d = c - b
    if d.size == 0:
        return {}
    b2 = np.where(np.isfinite(base), base, np.nan)
    c2 = np.where(np.isfinite(counter), counter, np.nan)
    return {
        "dmcp_mean": float(d.mean()), "dmcp_median": float(np.median(d)),
        "dmcp_std": float(d.std()),
        "dmcp_p05": float(np.percentile(d, 5)), "dmcp_p95": float(np.percentile(d, 95)),
        "base_price_mean": float(b.mean()), "counter_price_mean": float(c.mean()),
        "base_price_std": float(b.std()), "counter_price_std": float(c.std()),
        "base_daily_spread": float(np.nanmean(np.nanmax(b2, axis=1) - np.nanmin(b2, axis=1))),
        "counter_daily_spread": float(np.nanmean(np.nanmax(c2, axis=1) - np.nanmin(c2, axis=1))),
        "base_neg_hours": int((b < 0).sum()), "counter_neg_hours": int((c < 0).sum()),
        "base_p99": float(np.percentile(b, 99)), "counter_p99": float(np.percentile(c, 99)),
        "n_hours": int(d.size),
    }


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bidding-zone", required=True)
    p.add_argument("--zone", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("config/config.default.yaml"))
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--n-clusters", type=int, default=5)
    p.add_argument("--run-tag-template", required=True,
                   help="Stage-4 run tag with '{gw}' in place of the fleet size, "
                        "e.g. '5p_het_{gw}gw_a95_l50_idmod_n20_pmls_optlo'.")
    p.add_argument("--run-tag-template-central", default=None,
                   help="Stage-4 run tag of bids that anticipate a central share, with "
                        "'{gw}' (strategic) and '{cgw}' (central), e.g. "
                        "'5p_het_{gw}gw_a95_l50_idmod_n20_pmls_optlo_lf_cen{cgw}gw'. "
                        "Used for a pair (S, Q) when the run exists; otherwise the pair "
                        "falls back to the S-only bids and is flagged in the output.")
    p.add_argument("--strategic-grid-gw", type=float, nargs="+",
                   default=[0, 2, 4, 6, 8, 10, 12, 15])
    p.add_argument("--central-grid-gw", type=float, nargs="+",
                   default=[0, 2, 4, 6, 8, 10, 12, 15])
    p.add_argument("--max-total-gw", type=float, default=16.0)
    p.add_argument("--n-segments", type=int, default=40,
                   help="Volume segments per direction for the central price response.")
    p.add_argument("--n-pass", type=int, default=2,
                   help="Alternations between re-clear and central re-solve.")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--max-days-per-cluster", type=int, default=0,
                   help="Smoke-test limit; 0 uses every member day.")
    p.add_argument("--out-tag", default=None)
    p.add_argument("--exclude-days", nargs="*", default=[],
                   help="Member days (YYYYMMDD) left out of the evaluation and the "
                        "annualization, e.g. 20240626 (EPEX decoupled local auction).")
    p.add_argument("--scheduled-netimp", type=Path, default=Path(
        "data/scheduled_exchanges/denmark/scheduled_net_position_DK_2025.csv"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    zone_dir = args.results_root / args.bidding_zone
    n_clusters = args.n_clusters
    out_tag = args.out_tag or args.run_tag_template.replace("{gw}gw_", "")
    out_dir = zone_dir / "8_sensitivities" / "strategic_social_grid" / out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    with (zone_dir / "2_clustering" / f"{n_clusters}_clusters" / "member_days.json").open() as fh:
        member_days = {int(k): v for k, v in json.load(fh).items()}
    if args.exclude_days:
        excl = {str(x) for x in args.exclude_days}
        dropped = [d for v in member_days.values() for d in v if str(d) in excl]
        member_days = {k: [d for d in v if str(d) not in excl] for k, v in member_days.items()}
        print(f"[strategic_social_grid] excluded days: {sorted(dropped)}", flush=True)

    net_import_series = None
    if args.zone in PRE_EUPHEMIA_ZONES and args.scheduled_netimp.exists():
        net_import_series = load_scheduled_netimp(args.scheduled_netimp)

    # Strategic bids: the stage-4 run of the matching strategic size, and, where
    # it exists, the run of that size that anticipates the central share.
    schedules: dict = {}
    batteries: dict = {}
    duration_h = float(cfg.get("battery", {}).get("duration_h", 1.0))
    sigma_central = None
    n_cluster_files = len(member_days)

    def _load_run(tag: str, s_gw: float, q_gw: float) -> bool:
        nonlocal duration_h, sigma_central
        bids_dir = zone_dir / "4_battery_bids" / f"{n_clusters}_clusters" / tag
        files = sorted(bids_dir.glob("cluster_*.json"))
        if len(files) < n_cluster_files:
            return False
        for bf in files:
            cluster = int(bf.stem.split("_")[1])
            raw = json.loads(bf.read_text())
            diag = raw.get("diagnostics", {})
            fleet_mw = float(diag.get("total_capacity_mw", 0.0))
            if abs(fleet_mw - 1000.0 * s_gw) > 1.0:
                raise ValueError(f"{bf}: fleet {fleet_mw} MW does not match {s_gw} GW")
            sigmas = diag.get("sigmas") or []
            sigma_mean = float(np.mean(sigmas)) if sigmas else float(
                cfg.get("battery", {}).get("soc_initial", 0.5))
            sigma_central = sigma_mean if sigma_central is None else sigma_central
            duration_h = float(raw.get("stage4", {}).get("duration_h", duration_h))
            b0_ = _battery_from_config(cfg, duration_h_override=duration_h)
            batteries[(float(s_gw), cluster)] = _dc_replace(
                b0_, p_mw=fleet_mw, e_mwh=fleet_mw * duration_h, soc_initial=sigma_mean)
            schedules[(float(s_gw), float(q_gw), cluster)] = load_bid_schedule(bf)
        return True

    for s_gw in args.strategic_grid_gw:
        if s_gw <= 0:
            continue
        tag = args.run_tag_template.format(gw=f"{s_gw:g}", cgw="0")
        if not _load_run(tag, s_gw, 0.0):
            print(f"[strategic_social_grid] no complete S-only run for {s_gw:g} GW ({tag}); "
                  f"pairs without their own run are skipped.", flush=True)
        if args.run_tag_template_central:
            for q_gw in args.central_grid_gw:
                if q_gw <= 0 or s_gw + q_gw > args.max_total_gw + 1e-9:
                    continue
                tag_c = args.run_tag_template_central.format(gw=f"{s_gw:g}", cgw=f"{q_gw:g}")
                _load_run(tag_c, s_gw, q_gw)
    if sigma_central is None:
        sigma_central = float(cfg.get("battery", {}).get("soc_initial", 0.5))

    b0 = _battery_from_config(cfg, duration_h_override=duration_h)
    central_lps = {}
    for q_gw in args.central_grid_gw:
        if q_gw <= 0:
            continue
        p_mw = 1000.0 * q_gw
        central_lps[q_gw] = CentralLP(p_mw, p_mw * duration_h, float(b0.eta),
                                      float(b0.soc_min), float(b0.soc_max),
                                      sigma_central, args.n_segments)

    tasks: list[tuple[int, str]] = []
    for cluster, days in sorted(member_days.items()):
        days = list(days)
        if args.max_days_per_cluster > 0:
            days = days[:args.max_days_per_cluster]
        tasks += [(cluster, d) for d in days]

    state = {
        "zone": args.zone, "data_root": args.data_root,
        "net_import_series": net_import_series,
        "strategic_grid": [float(s) for s in args.strategic_grid_gw],
        "central_grid": [float(q) for q in args.central_grid_gw],
        "max_total_gw": float(args.max_total_gw),
        "schedules": schedules, "batteries": batteries,
        "central_lps": central_lps, "n_pass": int(args.n_pass),
    }
    t0 = time.perf_counter()
    print(f"[strategic_social_grid] {len(tasks)} days, "
          f"S grid {state['strategic_grid']}, Q grid {state['central_grid']}, "
          f"workers {args.n_workers}", flush=True)
    if args.n_workers > 1:
        with Pool(args.n_workers, initializer=_init_worker, initargs=(state,)) as pool:
            results = pool.map(_process_day, tasks, chunksize=4)
    else:
        _init_worker(state)
        results = [_process_day(t) for t in tasks]
    print(f"[strategic_social_grid] re-cleared in {time.perf_counter() - t0:.0f}s", flush=True)

    # ---- assemble ----
    # Annualisation: mean day x 365.25. (Counting data_quality_*.csv files, as
    # strategic_social_mix.py did, gives 2 for Germany although the sample spans
    # 1,004 days, and overstated annual values by a factor 1.37.)
    n_days_total = sum(len(v) for v in member_days.values())
    daily_rows: list[dict] = []
    price_store: dict = {}
    hourly: dict = {}
    for i_day, res in enumerate(results):
        for r in res["rows"]:
            key = (r["strategic_gw"], r["central_gw"])
            st = price_store.setdefault(key, {"base": [], "counter": [], "cluster": []})
            hr = hourly.setdefault(key, {k: np.full((len(results), T), np.nan, dtype=np.float32)
                                         for k in ("mcp", "net_strategic_mw", "net_central_mw")})
            hr["mcp"][i_day] = r["mcp"]
            hr["net_strategic_mw"][i_day] = r.pop("net_strategic_mw")
            hr["net_central_mw"][i_day] = r.pop("net_central_mw")
            st["base"].append(res["base_mcp"])
            st["counter"].append(r.pop("mcp"))
            st["cluster"].append(res["cluster"])
            daily_rows.append(r)
    daily = pd.DataFrame(daily_rows)
    daily.to_csv(out_dir / "grid_daily.csv.gz", index=False)

    # Hourly arrays, (pair, day, hour); a pair missing on a day stays NaN.
    pairs = sorted(hourly)
    np.savez_compressed(
        out_dir / "grid_hourly.npz",
        dates=np.array([res["date"] for res in results]),
        cluster=np.array([res["cluster"] for res in results], dtype=np.int16),
        base_mcp=np.vstack([res["base_mcp"] for res in results]).astype(np.float32),
        pairs_gw=np.array(pairs, dtype=np.float32).reshape(-1, 2),
        **{k: np.stack([hourly[pr][k] for pr in pairs]) for k in
           ("mcp", "net_strategic_mw", "net_central_mw")})

    value_cols = ["d_cs_eur", "d_cs_ex_cap_eur", "d_ps_eur", "bp_strategic_eur",
                  "bp_central_eur", "d_total_surplus_eur",
                  "dis_strategic_mwh", "dis_central_mwh"]
    # Cluster-weighted annualisation (identical to a plain sum when every
    # member day is evaluated; stays correct under --max-days-per-cluster).
    weights = {c: len(v) for c, v in member_days.items()}
    by_cluster = (daily.groupby(["strategic_gw", "central_gw", "cluster"])[value_cols]
                  .mean().reset_index())
    by_cluster["n_members"] = by_cluster["cluster"].map(weights)
    by_cluster["n_days_used"] = (daily.groupby(["strategic_gw", "central_gw", "cluster"])
                                 .size().to_numpy())
    by_cluster.to_csv(out_dir / "grid_by_cluster.csv", index=False)

    agg_rows: list[dict] = []
    for (s_gw, q_gw), g in by_cluster.groupby(["strategic_gw", "central_gw"]):
        total = s_gw + q_gw
        row = {"strategic_gw": s_gw, "central_gw": q_gw, "total_gw": total,
               "strategic_share": s_gw / total if total > 0 else np.nan,
               "bids_anticipate_central": bool(
                   daily.loc[(daily.strategic_gw == s_gw) & (daily.central_gw == q_gw),
                             "bids_anticipate_central"].all())}
        for col in value_cols:
            daily_mean = float((g[col] * g["n_members"]).sum()) / n_days_total
            row["annual_" + col] = daily_mean * DAYS_PER_YEAR
        st = price_store[(s_gw, q_gw)]
        base = np.vstack(st["base"]).astype(float)
        counter = np.vstack(st["counter"]).astype(float)
        row.update(_moments(base, counter))
        yrs = n_days_total / DAYS_PER_YEAR
        for kk in ("base_neg_hours", "counter_neg_hours"):
            if kk in row:
                row[kk + "_per_year"] = row[kk] / yrs
        row["price_volatility_change_pct"] = (
            100.0 * (row["counter_price_std"] / row["base_price_std"] - 1.0)
            if row.get("base_price_std") else np.nan)
        # equivalent full cycles per day of the two shares
        dur = duration_h
        row["cycles_per_day_strategic"] = (
            row["annual_dis_strategic_mwh"] / DAYS_PER_YEAR / (1000.0 * s_gw * dur)
            if s_gw > 0 else np.nan)
        row["cycles_per_day_central"] = (
            row["annual_dis_central_mwh"] / DAYS_PER_YEAR / (1000.0 * q_gw * dur)
            if q_gw > 0 else np.nan)
        agg_rows.append(row)
    grid = pd.DataFrame(agg_rows).sort_values(["total_gw", "strategic_share"])
    grid.to_csv(out_dir / "grid_results.csv", index=False)

    write_stage_params(out_dir, {
        "bidding_zone": args.bidding_zone, "zone": args.zone,
        "run_tag_template": args.run_tag_template,
        "run_tag_template_central": args.run_tag_template_central,
        "strategic_grid_gw": state["strategic_grid"],
        "central_grid_gw": state["central_grid"],
        "max_total_gw": state["max_total_gw"],
        "n_segments": args.n_segments, "n_pass": args.n_pass,
        "duration_h": duration_h, "sigma_central": sigma_central,
        "max_days_per_cluster": args.max_days_per_cluster,
        "n_days_evaluated": len(tasks), "n_days_sample": n_days_total,
        "days_per_year": DAYS_PER_YEAR,
        "exclude_days": [str(x) for x in args.exclude_days],
    })
    print(f"[strategic_social_grid] wrote -> {out_dir}")
    show = ["strategic_gw", "central_gw", "annual_d_total_surplus_eur",
            "annual_d_cs_eur", "annual_d_ps_eur", "annual_bp_strategic_eur",
            "annual_bp_central_eur", "dmcp_mean", "dmcp_std",
            "price_volatility_change_pct"]
    with pd.option_context("display.width", 220, "display.float_format", "{:,.2f}".format):
        print(grid[show].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
