"""
spain_technology_account.py — who pays for the battery fleet's price effect,
by technology, on the Spanish order book.

For a re-cleared day the hourly price P_h and the storage fleet's net
injection X_h (discharge positive) fix every unit's matched volume: sell blocks
priced below P_h and buy blocks priced above it are matched in full; blocks at
P_h share the remainder that balances the hour,

    need_h = D(> P_h) - S(< P_h) - F_h - X_h,

where F_h is the fixed injection of the exchanges and scheduled stops. A
positive need is met pro rata by the sell blocks at P_h, a negative one by the
buy blocks at P_h. The unit's day-ahead revenue is sum_h P_h q_h; its rent is
(1 - tau) * revenue - MC * q with tau the generation tax (IVPEE, 7 %) and MC the
WP4 marginal cost of its technology (thermal units only; zero otherwise, so
for hydro the rent is revenue net of tax and ignores the value of water).

Inputs: the unit tables of omie_curves.py and an evaluation's grid_hourly.npz
(strategic_social_grid.py: base_mcp, mcp, net_strategic_mw, net_central_mw per
(S, Q) pair) or cells_hourly.npz (dispatch_cells.py: mcp and net_mw per cell).

Outputs -> {eval_dir}/paper_tables/
    technology_account.csv   per cell and technology: volume (TWh/yr),
                             revenue and rent (MEUR/yr) at baseline and with
                             storage, and the change
    unit_account.csv.gz      the same per unit for the thermal groups
    dispatch_check.csv       baseline volume by technology: rebuilt from bids
                             at the re-cleared price against OMIE's matched
                             volume

    python3 spain_technology_account.py --eval-dir results/spain/8_sensitivities/strategic_social_grid/eq_a95_l10
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from omie_curves import OmieDay, UNIT_ROOT, load_day
from spain_units import THERMAL_FUEL, technology_table

DAYS_PER_YEAR = 365.25
TAU_GENERATION = 0.07        # IVPEE, tax on the value of electricity generation
MC_NUCLEAR = 10.0            # EUR/MWh, fuel and variable O&M (assumption)
EPS = 1e-3
T = 24


def dispatch_by_unit(od: OmieDay, price: np.ndarray, injection: np.ndarray, *,
                     exclude: set[str] | frozenset = frozenset(),
                     drop_rejected: bool = True, extra_fixed: np.ndarray | None = None) -> pd.DataFrame:
    """Matched volume per unit and hour at `price`, with the storage fleet's
    net injection `injection` (MW, discharge positive). Returns hour, unit,
    side, q (MWh) for the units with a non-zero volume."""
    drop = set(exclude)
    if drop_rejected:
        drop |= set(od.units.loc[od.units["rejected"], "unit"])
    off = od.offers[~od.offers["unit"].isin(drop)] if drop else od.offers
    hrs = od.hours.set_index("hour")
    fixed = (hrs["fr"] + hrs["pt"] + (hrs["stop"] if drop_rejected else 0.0)).reindex(range(T)).fillna(0.0)
    if extra_fixed is not None:
        fixed = fixed + np.asarray(extra_fixed, float)
    h = off["hour"].to_numpy()
    p_b = off["p"].to_numpy(float)
    q_b = off["q"].to_numpy(float)
    sell = (off["side"] == "S").to_numpy()
    P = np.asarray(price, float)
    Ph = P[h]
    valid = np.isfinite(Ph)
    lt, eq, gt = (p_b < Ph - EPS), (np.abs(p_b - Ph) <= EPS), (p_b > Ph + EPS)
    w = np.zeros(len(off))
    w[sell & lt & valid] = 1.0
    w[~sell & gt & valid] = 1.0
    s_lt = np.bincount(h, q_b * (sell & lt), minlength=T)
    s_eq = np.bincount(h, q_b * (sell & eq), minlength=T)
    d_gt = np.bincount(h, q_b * (~sell & gt), minlength=T)
    d_eq = np.bincount(h, q_b * (~sell & eq), minlength=T)
    need = d_gt - s_lt - fixed.to_numpy() - np.nan_to_num(np.asarray(injection, float))
    theta_s = np.where(need > 0, np.clip(need / np.maximum(s_eq, 1e-9), 0, 1), 0.0)
    theta_d = np.where(need < 0, np.clip(-need / np.maximum(d_eq, 1e-9), 0, 1), 0.0)
    w[sell & eq & valid] = theta_s[h[sell & eq & valid]]
    w[~sell & eq & valid] = theta_d[h[~sell & eq & valid]]
    q = q_b * w
    keep = q > 0
    out = pd.DataFrame({"hour": h[keep], "unit": off["unit"].to_numpy()[keep],
                        "side": off["side"].to_numpy()[keep], "q": q[keep]})
    return out.groupby(["hour", "unit", "side"], as_index=False)["q"].sum()


def marginal_cost(groups: pd.Series, mc_panel: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
    """(n_units, 24) marginal cost by unit for one day."""
    rows = mc_panel.loc[(mc_panel.index >= day) & (mc_panel.index < day + pd.Timedelta(days=1))]
    mc = np.zeros((len(groups), T))
    for i, g in enumerate(groups.to_numpy()):
        if g in THERMAL_FUEL and THERMAL_FUEL[g] in rows:
            col = rows[THERMAL_FUEL[g]].to_numpy(float)[:T]
            # monthly marginal cost: constant within the day, so a DST day's
            # 23 or 25 rows are padded or cut by position
            mc[i] = np.pad(col, (0, T - len(col)), mode="edge") if 0 < len(col) < T else col
        elif g == "nuclear":
            mc[i] = MC_NUCLEAR
    return mc


def account_day(od: OmieDay, price: np.ndarray, injection: np.ndarray, tech: pd.DataFrame,
                mc_panel: pd.DataFrame, **kw) -> pd.DataFrame:
    """Per unit: volume, revenue and rent over the day (sell positive; buyers
    carry their cost as negative revenue and no rent)."""
    disp = dispatch_by_unit(od, price, injection, **kw)
    if disp.empty:
        return pd.DataFrame(columns=["unit", "side", "q", "revenue", "cost", "rent"])
    P = np.nan_to_num(np.asarray(price, float))
    disp["revenue"] = disp["q"] * P[disp["hour"].to_numpy()]
    units = disp["unit"].unique()
    grp = tech.set_index("unit")["group"].reindex(units).fillna("other_sell")
    mc = marginal_cost(grp, mc_panel, od.date)
    idx = pd.Series(np.arange(len(units)), index=units)
    sell = disp["side"] == "S"
    disp["cost"] = 0.0
    disp.loc[sell, "cost"] = (disp.loc[sell, "q"].to_numpy()
                              * mc[idx[disp.loc[sell, "unit"]].to_numpy(), disp.loc[sell, "hour"].to_numpy()])
    disp.loc[~sell, "revenue"] *= -1.0
    agg = disp.groupby(["unit", "side"], as_index=False)[["q", "revenue", "cost"]].sum()
    agg["rent"] = np.where(agg["side"] == "S", (1 - TAU_GENERATION) * agg["revenue"] - agg["cost"], 0.0)
    return agg


# ---------------------------------------------------------------------------
_G: dict = {}


def _day_task(i_day: int) -> list[pd.DataFrame]:
    d = _G["dates"][i_day]
    od = load_day(d, _G["unit_root"])
    out = []
    base = account_day(od, _G["base_mcp"][i_day], np.zeros(T), _G["tech"], _G["mc"])
    base["cell"] = -1
    out.append(base)
    for c in range(_G["mcp"].shape[0]):
        acc = account_day(od, _G["mcp"][c, i_day], _G["net"][c, i_day], _G["tech"], _G["mc"])
        acc["cell"] = c
        out.append(acc)
    obs = od.matched.groupby(["unit", "side"], as_index=False)["q"].sum().assign(cell=-2)
    out.append(obs)
    return [o.assign(day=i_day) for o in out]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval-dir", type=Path, required=True,
                    help="Folder with grid_hourly.npz or cells_hourly.npz.")
    ap.add_argument("--drivers", type=Path, default=Path("results/spain/0_data_quality/drivers_2023_2024_2025.csv"))
    ap.add_argument("--unit-root", type=Path, default=UNIT_ROOT)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--max-days", type=int, default=0, help="Smoke test: first N days only.")
    args = ap.parse_args(argv)

    grid = args.eval_dir / "grid_hourly.npz"
    if grid.exists():
        z = np.load(grid, allow_pickle=False)
        cells = pd.DataFrame(z["pairs_gw"], columns=["strategic_gw", "central_gw"])
        net = z["net_strategic_mw"] + z["net_central_mw"]
    else:
        z = np.load(args.eval_dir / "cells_hourly.npz", allow_pickle=False)
        cells = pd.DataFrame({"capacity_gw": z["capacity_gw"], "objective": z["objective"],
                              "information": z["information"]})
        net = z["net_mw"]
    dates = list(z["dates"])
    n = len(dates) if args.max_days <= 0 else min(args.max_days, len(dates))
    mc = pd.read_csv(args.drivers, index_col=0, parse_dates=True)
    mc = mc[[c for c in mc.columns if c.startswith("MC_")]]
    units = pd.concat([load_day(d, args.unit_root).units[["unit", "side", "desc"]] for d in dates[::7]])
    tech = technology_table(units.drop_duplicates("unit"))
    _G.update(dates=dates, base_mcp=z["base_mcp"], mcp=z["mcp"], net=net, tech=tech, mc=mc,
              unit_root=args.unit_root)
    if args.n_workers > 1:
        with mp.Pool(args.n_workers) as pool:
            parts = pool.map(_day_task, range(n), chunksize=4)
    else:
        parts = [_day_task(i) for i in range(n)]
    allrows = pd.concat([p for day in parts for p in day], ignore_index=True)
    allrows = allrows.merge(tech[["unit", "group"]], on="unit", how="left")
    allrows["group"] = allrows["group"].fillna(
        pd.Series(np.where(allrows["side"] == "S", "other_sell", "other_buy"), index=allrows.index))
    scale = DAYS_PER_YEAR / n

    out_dir = args.eval_dir / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Baseline check: rebuilt volume at the re-cleared price vs OMIE's matched volume.
    chk = (allrows[allrows["cell"].isin([-1, -2])].groupby(["cell", "side", "group"])["q"].sum()
           .unstack("cell").rename(columns={-1: "rebuilt_twh", -2: "matched_twh"}) * scale / 1e6)
    chk["ratio"] = chk["rebuilt_twh"] / chk["matched_twh"]
    chk.reset_index().to_csv(out_dir / "dispatch_check.csv", index=False)

    by = (allrows[allrows["cell"] >= -1].groupby(["cell", "side", "group"])[["q", "revenue", "rent"]]
          .sum().reset_index())
    base = by[by["cell"] == -1].drop(columns="cell").rename(
        columns={"q": "q_base", "revenue": "revenue_base", "rent": "rent_base"})
    rows = []
    for c in range(len(cells)):
        x = by[by["cell"] == c].drop(columns="cell").merge(base, on=["side", "group"], how="outer").fillna(0.0)
        for k, v in cells.iloc[c].items():
            x[k] = v
        rows.append(x)
    acc = pd.concat(rows, ignore_index=True)
    acc["volume_base_twh"] = acc.pop("q_base") * scale / 1e6
    acc["volume_twh"] = acc.pop("q") * scale / 1e6
    for k in ("revenue", "rent"):
        acc[f"{k}_base_meur"] = acc.pop(f"{k}_base") * scale / 1e6
        acc[f"{k}_meur"] = acc.pop(k) * scale / 1e6
        acc[f"d_{k}_meur"] = acc[f"{k}_meur"] - acc[f"{k}_base_meur"]
    acc["d_volume_twh"] = acc["volume_twh"] - acc["volume_base_twh"]
    acc.to_csv(out_dir / "technology_account.csv", index=False)

    th = allrows[(allrows["cell"] >= -1) & allrows["group"].isin(list(THERMAL_FUEL) + ["nuclear"])]
    th = th.groupby(["cell", "unit", "group"])[["q", "revenue", "rent"]].sum().reset_index()
    for k in ("q", "revenue", "rent"):
        th[k] *= scale
    th.to_csv(out_dir / "unit_account.csv.gz", index=False)
    print(chk.round(3).to_string())
    print(acc[acc["side"] == "S"].groupby("group")[["d_revenue_meur", "d_rent_meur"]].mean().round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
