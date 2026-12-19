"""
analyze_grid_results.py — paper tables from the capacity x dispatch-share grid.

Post-processor of strategic_social_grid.py. Reads one evaluated grid and writes
the tables behind the paper's main results; no re-clearing and no solver.

Inputs  <- results/{zone}/8_sensitivities/strategic_social_grid/{out_tag}/
    grid_results.csv, grid_by_cluster.csv, grid_daily.csv.gz, _stage_params.json,
    grid_hourly.npz (optional), and results/{zone}/0_data_quality/drivers_*.csv
Outputs -> the same folder, subfolder paper_tables/
    price_formation.csv     price-change moments along the all-strategic and the
                            all-central capacity lines
    welfare.csv             per (S, Q): consumers, producers, strategic and
                            central storage, total surplus (MEUR/yr) with a
                            day-bootstrap interval on the total
    profitability.csv       per (S, Q), part and installed cost: day-ahead
                            revenue per MW, annualised cost, annuity, and the
                            remuneration from outside the day-ahead market that
                            break-even would require
    net_welfare.csv         W(S, Q) = phi * dTS - AC * (S + Q) per installed cost
    capacity_optimum.csv    welfare-maximising capacity per strategic share and
                            private break-even capacity per part
    dispatch_wedge.csv      L(alpha; C) = dTS(C all central) - dTS(S, Q)
    convergence.csv         per stage-4 run and cluster: iterations, last damped
                            step and the fixed-point residual it implies; for
                            strategic_equilibrium.py runs the residual of the
                            retained iterate
    sensitivity.csv         each sens_* grid against this grid at shared pairs
                            (eq_sens_* for a grid of the repaired iteration)
    by_year.csv             per (S, Q) and calendar year: surplus by participant
                            and discharged energy, mean day of the year x 365.25
    residual_load.csv       per (S, Q) and residual-load bin: baseline price,
                            price change, net cleared volume of each share
    residual_load_gap.csv   all-strategic against all-central at equal capacity,
                            per residual-load bin

Residual load is the day-ahead load forecast minus the wind and solar forecast
of the stage-0 driver panel; bins are quantiles of the hours in the sample.
The two residual-load tables are descriptive: they show where on the
residual-load axis storage moves prices and how the two dispatch regimes differ
there. They do not test whether actors raise bid prices with residual load
(De Blauwe et al. 2026): the observed curves contain that behaviour without
isolating it, and the storage modelled here bids volumes.

Annual values are rebuilt from the per-cluster daily means (member-day weights,
365.25 days), so a grid written before the 2026-10-12 annualisation fix is read
correctly.

The stage-4 stopping test is on the damped step gamma * |T(x) - x|. With the
adaptive step at its floor (gamma = 0.02) a step below the 0.1 EUR/MWh
tolerance still leaves a residual |T(x) - x| of up to 5 EUR/MWh, so
convergence.csv reports the residual, step / gamma, next to the flag.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_utils import write_stage_params

DAYS_PER_YEAR = 365.25
VALUE_COLS = ["d_cs_eur", "d_cs_ex_cap_eur", "d_ps_eur", "bp_strategic_eur",
              "bp_central_eur", "d_total_surplus_eur",
              "dis_strategic_mwh", "dis_central_mwh"]
PAIR = ["strategic_gw", "central_gw"]


def crf(rate: float, years: int) -> float:
    if rate == 0:
        return 1.0 / years
    g = (1.0 + rate) ** years
    return rate * g / (g - 1.0)


def levelisation(rate: float, years: int, degradation: float) -> float:
    """Ratio of the discounted degrading stream to the discounted flat one."""
    n = np.arange(1, years + 1)
    disc = (1.0 + rate) ** (-n)
    return float(((1.0 - degradation) ** (n - 1) * disc).sum() / disc.sum())


def annualised_cost_per_mw(capex_eur_kwh: float, duration_h: float, rate: float,
                           years: int, fixed_om_share: float) -> float:
    """EUR per MW of power and year for a unit of `duration_h` hours."""
    invest_per_mw = capex_eur_kwh * 1000.0 * duration_h
    return (crf(rate, years) + fixed_om_share) * invest_per_mw


def annualise(by_cluster: pd.DataFrame) -> pd.DataFrame:
    """Member-day-weighted mean day x 365.25 for every (S, Q)."""
    w = by_cluster["n_members"].to_numpy(dtype=float)
    weighted = by_cluster[VALUE_COLS].multiply(w, axis=0)
    weighted[PAIR] = by_cluster[PAIR]
    weighted["_w"] = w
    g = weighted.groupby(PAIR).sum()
    out = g[VALUE_COLS].div(g["_w"], axis=0) * DAYS_PER_YEAR
    out.columns = ["annual_" + c for c in VALUE_COLS]
    return out.reset_index()


def bootstrap_interval(daily: pd.DataFrame, weights: dict[int, int], col: str,
                       n_boot: int, seed: int) -> pd.DataFrame:
    """90 % interval of the annual value of `col`, resampling days within
    clusters. Reflects day-to-day dispersion only, not model uncertainty."""
    rng = np.random.default_rng(seed)
    n_total = float(sum(weights.values()))
    rows = []
    for key, g in daily.groupby(PAIR):
        draws = np.zeros(n_boot)
        for cluster, gc in g.groupby("cluster"):
            v = gc[col].to_numpy(dtype=float)
            idx = rng.integers(0, v.size, size=(n_boot, v.size))
            draws += v[idx].mean(axis=1) * weights[int(cluster)] / n_total
        lo, hi = np.percentile(draws * DAYS_PER_YEAR, [5, 95])
        rows.append({PAIR[0]: key[0], PAIR[1]: key[1],
                     f"annual_{col}_p05": lo, f"annual_{col}_p95": hi})
    return pd.DataFrame(rows)


def zero_crossing(x: np.ndarray, y: np.ndarray) -> float:
    """Largest x at which y is still >= 0, linearly interpolated. 0.0 when y is
    negative at the smallest x; the largest x when y never turns negative."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    if y.size == 0 or y[0] < 0:
        return 0.0
    for i in range(1, y.size):
        if y[i] < 0:
            return float(x[i - 1] + (x[i] - x[i - 1]) * y[i - 1] / (y[i - 1] - y[i]))
    return float(x[-1])


def convergence_table(bids_root: Path, params: dict) -> pd.DataFrame:
    rows = []
    tpl, tpl_c = params.get("run_tag_template"), params.get("run_tag_template_central")
    for s in params.get("strategic_grid_gw", []):
        if s <= 0 or not tpl:
            continue
        for q in params.get("central_grid_gw", []):
            if s + q > params.get("max_total_gw", np.inf) + 1e-9:
                continue
            if q > 0 and not tpl_c:
                continue
            tag = (tpl_c if q > 0 else tpl).format(gw=f"{s:g}", cgw=f"{q:g}")
            for f in sorted((bids_root / tag).glob("cluster_*.json")):
                run = json.loads(f.read_text())
                conv = run.get("convergence", {})
                steps = conv.get("max_abs_dmcp_shift_per_iter") or []
                rms = conv.get("rms_dmcp_shift_per_iter") or []
                gammas = [st.get("gamma_effective") for st in conv.get("solve_stats_by_iter", [])
                          if st.get("iter", 0) > 0]
                gamma = float(gammas[-1]) if gammas and gammas[-1] else np.nan
                step = float(steps[-1]) if steps else np.nan
                residual = step / gamma if gamma else np.nan
                rms_residual = (float(rms[-1]) / gamma) if rms and gamma else np.nan
                # strategic_equilibrium.py retains the iterate with the lowest
                # undamped residual, which need not be the last one.
                stage4 = run.get("stage4", {})
                if "best_residual_eur_mwh" in stage4:
                    residual = float(stage4["best_residual_eur_mwh"])
                    rms_residual = float(stage4.get("best_residual_rms_eur_mwh", np.nan))
                rows.append({
                    "run_tag": tag, PAIR[0]: float(s), PAIR[1]: float(q),
                    "cluster": int(f.stem.split("_")[1]),
                    "converged_flag": bool(conv.get("converged", False)),
                    "n_iter": int(conv.get("n_iter_effective", 0)),
                    "best_iter": stage4.get("best_iter", np.nan),
                    "last_damped_step_eur_mwh": step, "last_gamma": gamma,
                    "fixed_point_residual_eur_mwh": residual,
                    "rms_residual_eur_mwh": rms_residual,
                })
    return pd.DataFrame(rows)


def residual_load_tables(hourly_path: Path, drivers_dir: Path,
                         n_bins: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly outcomes of every pair binned by forecast residual load, and the
    all-strategic against all-central comparison at equal capacity."""
    z = np.load(hourly_path)
    panels = sorted(drivers_dir.glob("drivers_*.csv"), key=lambda f: f.stat().st_size)
    if not panels:
        return pd.DataFrame(), pd.DataFrame()
    drv = pd.read_csv(panels[-1], usecols=lambda c: c in (
        "Time_CET", "Load Forecast", "Total RES", "Solar", "Total Wind"))
    if "Load Forecast" not in drv or not ({"Total RES"} & set(drv.columns)
                                          or {"Solar", "Total Wind"} <= set(drv.columns)):
        return pd.DataFrame(), pd.DataFrame()
    res = drv["Total RES"] if "Total RES" in drv else drv["Solar"] + drv["Total Wind"]
    ts = pd.to_datetime(drv["Time_CET"])
    rl_series = (pd.DataFrame({"date": ts.dt.strftime("%Y%m%d"), "hour": ts.dt.hour,
                               "rl": drv["Load Forecast"] - res})
                 .groupby(["date", "hour"])["rl"].mean())
    dates = [str(d) for d in z["dates"]]
    n_hours = z["base_mcp"].shape[1]
    idx = pd.MultiIndex.from_product([dates, range(n_hours)])
    rl = rl_series.reindex(idx).to_numpy(float).reshape(len(dates), n_hours)
    base = z["base_mcp"].astype(float)
    ok0 = np.isfinite(rl) & np.isfinite(base)
    edges = np.quantile(rl[ok0], np.linspace(0.0, 1.0, n_bins + 1))
    which = np.clip(np.searchsorted(edges, rl, side="right") - 1, 0, n_bins - 1)

    rows = []
    for i, (s_gw, q_gw) in enumerate(z["pairs_gw"].astype(float)):
        mcp = z["mcp"][i].astype(float)
        net_s = z["net_strategic_mw"][i].astype(float)
        net_c = z["net_central_mw"][i].astype(float)
        ok = ok0 & np.isfinite(mcp)
        for b in range(n_bins):
            m = ok & (which == b)
            if not m.any():
                continue
            net_gw = (net_s[m].mean() + net_c[m].mean()) / 1000.0
            dmcp = float((mcp[m] - base[m]).mean())
            rows.append({
                PAIR[0]: s_gw, PAIR[1]: q_gw, "total_gw": s_gw + q_gw,
                "rl_bin": b + 1, "rl_lo_mw": edges[b], "rl_hi_mw": edges[b + 1],
                "rl_mean_mw": float(rl[m].mean()), "n_hours": int(m.sum()),
                "base_price_mean": float(base[m].mean()), "dmcp_mean": dmcp,
                "net_strategic_mw_per_gw": net_s[m].mean() / s_gw if s_gw > 0 else np.nan,
                "net_central_mw_per_gw": net_c[m].mean() / q_gw if q_gw > 0 else np.nan,
                # price change per GW of mean net discharge; undefined where the
                # fleet is close to balanced within the bin
                "dmcp_per_gw_net_discharge": dmcp / net_gw if abs(net_gw) > 0.05 else np.nan})
    table = pd.DataFrame(rows)
    if table.empty:
        return table, pd.DataFrame()
    keep = ["total_gw", "rl_bin", "rl_lo_mw", "rl_hi_mw", "rl_mean_mw", "base_price_mean",
            "dmcp_mean"]
    strat = table[table.central_gw == 0][keep + ["net_strategic_mw_per_gw"]]
    cent = table[table.strategic_gw == 0][["total_gw", "rl_bin", "dmcp_mean",
                                           "net_central_mw_per_gw"]]
    gap = strat.merge(cent, on=["total_gw", "rl_bin"], suffixes=("_all_strategic", "_all_central"))
    if len(gap):
        gap["price_gap_strategic_minus_central"] = (gap.dmcp_mean_all_strategic
                                                    - gap.dmcp_mean_all_central)
        gap["net_volume_gap_mw_per_gw"] = (gap.net_strategic_mw_per_gw
                                           - gap.net_central_mw_per_gw)
    return table, gap


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bidding-zone", default="germany")
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--n-clusters", type=int, default=5)
    p.add_argument("--out-tag", required=True,
                   help="Grid folder under 8_sensitivities/strategic_social_grid/.")
    p.add_argument("--capex-eur-kwh", type=float, nargs="+", default=[75.0, 150.0, 280.0],
                   help="All-in installed cost per kWh of energy capacity.")
    p.add_argument("--discount-rate", type=float, default=0.07)
    p.add_argument("--lifetime-years", type=int, default=20)
    p.add_argument("--degradation-rate", type=float, default=0.02)
    p.add_argument("--fixed-om-share", type=float, default=0.02,
                   help="Fixed O&M per year as a share of the installed cost.")
    p.add_argument("--n-rl-bins", type=int, default=10,
                   help="Residual-load quantile bins for the hourly tables.")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-convergence", action="store_true",
                   help="Do not read the stage-4 cluster files (large).")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    zone_dir = args.results_root / args.bidding_zone
    grid_root = zone_dir / "8_sensitivities" / "strategic_social_grid"
    grid_dir = grid_root / args.out_tag
    params = json.loads((grid_dir / "_stage_params.json").read_text())
    grid = pd.read_csv(grid_dir / "grid_results.csv")
    by_cluster = pd.read_csv(grid_dir / "grid_by_cluster.csv")
    daily = pd.read_csv(grid_dir / "grid_daily.csv.gz")
    out_dir = grid_dir / "paper_tables"
    out_dir.mkdir(exist_ok=True)
    duration_h = float(params.get("duration_h", 1.0))

    annual = annualise(by_cluster)
    moments = grid.drop(columns=[c for c in grid.columns if c.startswith("annual_")])
    table = moments.merge(annual, on=PAIR, how="left")
    if "bids_anticipate_central" not in table:
        table["bids_anticipate_central"] = False
    fallback = table[(table.central_gw > 0) & (table.strategic_gw > 0)
                     & ~table.bids_anticipate_central.astype(bool)]
    if len(fallback):
        print(f"[analyze_grid_results] WARNING: {len(fallback)} mixed pair(s) use strategic "
              f"bids that do not anticipate the central part (S-only fallback): "
              f"{[(s, q) for s, q in fallback[PAIR].itertuples(index=False)]}", flush=True)

    # ---- price formation along the two pure lines ----
    price_cols = [c for c in ["dmcp_mean", "dmcp_median", "dmcp_std", "dmcp_p05", "dmcp_p95",
                              "base_price_std", "counter_price_std",
                              "price_volatility_change_pct", "base_daily_spread",
                              "counter_daily_spread", "base_neg_hours_per_year",
                              "counter_neg_hours_per_year", "base_p99", "counter_p99",
                              "cycles_per_day_strategic", "cycles_per_day_central", "n_hours"]
                  if c in table]
    pure = table[(table.central_gw == 0) | (table.strategic_gw == 0)].copy()
    pure["line"] = np.where(pure.central_gw == 0, "all_strategic", "all_central")
    pure[["line", "total_gw"] + price_cols].sort_values(["line", "total_gw"]).to_csv(
        out_dir / "price_formation.csv", index=False)

    # ---- welfare by participant (MEUR/yr) ----
    weights = {int(c): int(n) for c, n in
               by_cluster.drop_duplicates("cluster")[["cluster", "n_members"]].itertuples(index=False)}
    ci = bootstrap_interval(daily, weights, "d_total_surplus_eur", args.n_boot, args.seed)
    welfare = table[PAIR + ["total_gw", "strategic_share", "bids_anticipate_central"]].copy()
    for src, dst in [("annual_d_cs_eur", "d_cs"), ("annual_d_cs_ex_cap_eur", "d_cs_ex_cap"),
                     ("annual_d_ps_eur", "d_ps"), ("annual_bp_strategic_eur", "profit_strategic"),
                     ("annual_bp_central_eur", "profit_central"),
                     ("annual_d_total_surplus_eur", "d_ts")]:
        welfare[dst + "_meur"] = table[src] / 1e6
    welfare = welfare.merge(ci, on=PAIR, how="left")
    welfare["d_ts_p05_meur"] = welfare.pop("annual_d_total_surplus_eur_p05") / 1e6
    welfare["d_ts_p95_meur"] = welfare.pop("annual_d_total_surplus_eur_p95") / 1e6
    # share of the consumer gain that is a transfer from producers
    welfare["transfer_share_of_d_cs"] = np.where(
        welfare.d_cs_meur > 0, np.minimum(-welfare.d_ps_meur, welfare.d_cs_meur)
        / welfare.d_cs_meur, np.nan)
    welfare.sort_values(["total_gw", "strategic_share"]).to_csv(out_dir / "welfare.csv", index=False)

    # ---- profitability by part, net welfare ----
    phi = levelisation(args.discount_rate, args.lifetime_years, args.degradation_rate)
    prof_rows, net_rows = [], []
    for r in table.itertuples(index=False):
        for capex in args.capex_eur_kwh:
            ac = annualised_cost_per_mw(capex, duration_h, args.discount_rate,
                                        args.lifetime_years, args.fixed_om_share)
            net_rows.append({
                PAIR[0]: r.strategic_gw, PAIR[1]: r.central_gw, "total_gw": r.total_gw,
                "strategic_share": r.strategic_share, "capex_eur_kwh": capex,
                "net_welfare_meur": (phi * r.annual_d_total_surplus_eur
                                     - ac * 1000.0 * r.total_gw) / 1e6})
            for part, gw, profit in (("strategic", r.strategic_gw, r.annual_bp_strategic_eur),
                                     ("central", r.central_gw, r.annual_bp_central_eur)):
                if gw <= 0:
                    continue
                rev = profit / (1000.0 * gw)
                eaa = phi * rev - ac
                prof_rows.append({
                    PAIR[0]: r.strategic_gw, PAIR[1]: r.central_gw, "total_gw": r.total_gw,
                    "part": part, "part_gw": gw, "capex_eur_kwh": capex,
                    "da_revenue_eur_per_mw_yr": rev,
                    "levelised_da_revenue_eur_per_mw_yr": phi * rev,
                    "annualised_cost_eur_per_mw_yr": ac,
                    "annuity_eur_per_mw_yr": eaa,
                    "required_other_remuneration_eur_per_mw_yr": max(-eaa, 0.0),
                    "da_share_of_cost": phi * rev / ac})
    prof = pd.DataFrame(prof_rows)
    net = pd.DataFrame(net_rows)
    prof.to_csv(out_dir / "profitability.csv", index=False)
    net.to_csv(out_dir / "net_welfare.csv", index=False)

    # ---- welfare-maximising capacity per share, private break-even per part ----
    opt_rows = []
    for capex, g in net.groupby("capex_eur_kwh"):
        for share, gs in g.groupby(g.strategic_share.round(3)):
            if len(gs) < 3:      # a share needs three capacities to locate a maximum
                continue
            best = gs.loc[gs.net_welfare_meur.idxmax()]
            at_zero = best.net_welfare_meur <= 0
            opt_rows.append({
                "capex_eur_kwh": capex, "quantity": "welfare_max_capacity_gw",
                "strategic_share": share, "part": "",
                "capacity_gw": 0.0 if at_zero else float(best.total_gw),
                "value_meur": 0.0 if at_zero else float(best.net_welfare_meur),
                "n_grid_points": len(gs),
                "note": "below the smallest grid capacity" if at_zero else ""})
        for part, line in (("strategic", prof[(prof.part == "strategic") & (prof.central_gw == 0)]),
                           ("central", prof[(prof.part == "central") & (prof.strategic_gw == 0)])):
            gl = line[line.capex_eur_kwh == capex]
            if len(gl) < 2:
                continue
            c_pe = zero_crossing(gl.part_gw.to_numpy(float), gl.annuity_eur_per_mw_yr.to_numpy(float))
            opt_rows.append({
                "capex_eur_kwh": capex, "quantity": "private_break_even_capacity_gw",
                "strategic_share": 1.0 if part == "strategic" else 0.0, "part": part,
                "capacity_gw": c_pe, "value_meur": np.nan, "n_grid_points": len(gl),
                "note": ("below the smallest grid capacity" if c_pe == 0.0 else
                         "at or above the largest grid capacity" if c_pe >= gl.part_gw.max() else "")})
    pd.DataFrame(opt_rows).to_csv(out_dir / "capacity_optimum.csv", index=False)

    # ---- surplus forgone relative to all-central dispatch at equal capacity ----
    central_line = table[table.strategic_gw == 0].set_index("total_gw")["annual_d_total_surplus_eur"]
    wedge = table[table.total_gw.isin(central_line.index)][PAIR + ["total_gw", "strategic_share"]].copy()
    wedge["d_ts_meur"] = table.loc[wedge.index, "annual_d_total_surplus_eur"] / 1e6
    wedge["d_ts_all_central_meur"] = wedge.total_gw.map(central_line) / 1e6
    wedge["surplus_forgone_meur"] = wedge.d_ts_all_central_meur - wedge.d_ts_meur
    wedge.sort_values(["total_gw", "strategic_share"]).to_csv(out_dir / "dispatch_wedge.csv", index=False)

    # ---- hourly outcomes against residual load ----
    if (grid_dir / "grid_hourly.npz").exists():
        rl_table, rl_gap = residual_load_tables(
            grid_dir / "grid_hourly.npz", zone_dir / "0_data_quality", args.n_rl_bins)
        if len(rl_table):
            rl_table.to_csv(out_dir / "residual_load.csv", index=False)
            rl_gap.to_csv(out_dir / "residual_load_gap.csv", index=False)
        else:
            print("[analyze_grid_results] no load and renewables forecast in the driver "
                  "panel; residual-load tables skipped.", flush=True)
    else:
        print("[analyze_grid_results] grid_hourly.npz not found (grid evaluated before "
              "2026-10-13); residual-load tables skipped.", flush=True)

    # ---- surplus by calendar year (mean day of the year times 365.25) ----
    year_cols = [c for c in ["d_cs_eur", "d_ps_eur", "bp_strategic_eur", "bp_central_eur",
                             "d_total_surplus_eur", "dis_strategic_mwh", "dis_central_mwh"]
                 if c in daily]
    by_year = daily.assign(year=pd.to_datetime(daily["date"].astype(str)).dt.year)
    by_year = by_year.groupby(PAIR + ["year"])[year_cols].mean().mul(DAYS_PER_YEAR)
    by_year["n_days"] = daily.assign(
        year=pd.to_datetime(daily["date"].astype(str)).dt.year).groupby(PAIR + ["year"]).size()
    by_year.reset_index().to_csv(out_dir / "by_year.csv", index=False)

    # ---- convergence of the stage-4 runs behind the grid ----
    if not args.skip_convergence:
        conv = convergence_table(zone_dir / "4_battery_bids" / f"{args.n_clusters}_clusters", params)
        conv.to_csv(out_dir / "convergence.csv", index=False)
        if len(conv):
            print(f"[analyze_grid_results] stage-4 convergence: {int(conv.converged_flag.sum())}/"
                  f"{len(conv)} cluster runs flagged converged; fixed-point residual median "
                  f"{conv.fixed_point_residual_eur_mwh.median():.2f}, max "
                  f"{conv.fixed_point_residual_eur_mwh.max():.2f} EUR/MWh", flush=True)

    # ---- one-dial sensitivities evaluated as their own grids ----
    keep = ["dmcp_mean", "dmcp_std", "dmcp_p05", "dmcp_p95", "price_volatility_change_pct",
            "annual_d_total_surplus_eur", "annual_d_cs_eur", "annual_d_ps_eur",
            "annual_bp_strategic_eur", "annual_bp_central_eur", "cycles_per_day_strategic"]
    sens_rows = []
    # Grids of the repaired iteration (out tags eq_*) are compared with their
    # own sensitivities eq_sens_*, the earlier grids with sens_*.
    sens_prefix = "eq_sens_" if args.out_tag.startswith("eq_") else "sens_"
    for d in sorted(grid_root.glob(f"{sens_prefix}*")):
        if d.name == args.out_tag or not (d / "grid_by_cluster.csv").exists():
            continue
        g = pd.read_csv(d / "grid_results.csv")
        g = g.drop(columns=[c for c in g.columns if c.startswith("annual_")]).merge(
            annualise(pd.read_csv(d / "grid_by_cluster.csv")), on=PAIR, how="left")
        both = g.merge(table, on=PAIR, suffixes=("", "_headline"))
        for r in both[both.strategic_gw > 0].to_dict("records"):
            row = {"dial": d.name[len(sens_prefix):], PAIR[0]: r[PAIR[0]], PAIR[1]: r[PAIR[1]]}
            for c in keep:
                if c in r and c + "_headline" in r:
                    row[c] = r[c]
                    row[c + "_headline"] = r[c + "_headline"]
            sens_rows.append(row)
    if sens_rows:
        pd.DataFrame(sens_rows).to_csv(out_dir / "sensitivity.csv", index=False)

    write_stage_params(out_dir, {
        "bidding_zone": args.bidding_zone, "out_tag": args.out_tag,
        "capex_eur_kwh": list(args.capex_eur_kwh), "discount_rate": args.discount_rate,
        "lifetime_years": args.lifetime_years, "degradation_rate": args.degradation_rate,
        "fixed_om_share": args.fixed_om_share, "levelisation_factor": phi,
        "duration_h": duration_h, "days_per_year": DAYS_PER_YEAR,
        "n_boot": args.n_boot, "seed": args.seed,
        "n_sensitivity_grids": len({r["dial"] for r in sens_rows}),
    })
    show = welfare[welfare.central_gw == 0][["total_gw", "d_cs_meur", "d_ps_meur",
                                             "profit_strategic_meur", "d_ts_meur",
                                             "d_ts_p05_meur", "d_ts_p95_meur"]]
    with pd.option_context("display.width", 200, "display.float_format", "{:,.1f}".format):
        print(f"[analyze_grid_results] levelisation factor {phi:.3f}; all-strategic line (MEUR/yr):")
        print(show.sort_values("total_gw").to_string(index=False))
    print(f"[analyze_grid_results] wrote -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
