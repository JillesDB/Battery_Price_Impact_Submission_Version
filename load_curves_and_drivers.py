"""
load_curves_and_drivers.py — DK1 raw bidding curves + driver panel + realized
day-ahead prices.

Raw EPEX curves stay in place under `--data-root`. Downstream stages call the
reader functions below; they are pure and lazy. The CLI mode filters the
driver panel to the study period, writes it under `results/{bidding_zone}/0_data_quality/`,
emits a per-day manifest with observed MCPs, and runs the reclear gate on a
sample (results routed to results/{bidding_zone}/reclear_gate/).

Source layout (relative to --data-root):
  EPEX Spot Data/{zone_path}/Aggregated curves/{zone_path}_{year}/{zone_bare}_{yyyymmdd}.csv
  EntsoE Driver Data/{zone_path}/Dataset_{zone_path}_full_with_cet.csv

Canonical curve format
----------------------
(N, 2) float array, columns (price, cum_volume), sorted ascending by price.
  - Supply: cum_volume non-decreasing (right-continuous, "at price <= p").
  - Demand: cum_volume non-increasing (left-continuous, "at price >= p").
Duplicate prices are collapsed with MAX aggregation, matching the reference
find_intersection semantics.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from clearing import clear_hour
from pipeline_utils import add_hard_rerun_flag, can_skip_compute, write_stage_params

# Joint-Denmark driver panel — used ONLY for the DK1/DK2 spread diagnostic; the
# main pipeline reads whichever zonal panel `zone_config` selects. This file is
# an output of build_joint_denmark_dataset.py.
DK_JOINT_PANEL_RELPATH = Path("EntsoE Driver Data/denmark/Dataset_denmark_full_with_cet.csv")

DEFAULT_DATA_ROOT = Path("data")

# Per-zone raw-file layout. Germany deviates from the Danish pattern (different
# subdir prefix and file-name prefix). The `driver_dir` key (optional) points
# to the driver-panel folder when it differs from `base_dir` — used for the
# joint DK zone, which reuses the denmark 1 curve files but has its own
# purpose-built driver panel under EntsoE Driver Data/denmark/.
#
# DK (joint denmark 1 + denmark 2) — case study zone.
# The `denmark 1` and `denmark 2` EPEX aggregated-curve folders contain
# byte-identical whole-Denmark curves (header: "Spot Market Auction - denmark").
# They are NOT zonal DK1/DK2 curves. Prior "DK1 re-clear" work re-cleared
# these joint curves against the DK1 price, unwittingly. Register DK here as
# the correct semantic name; DK1 is retained for legacy reference only and
# should NOT be used for re-clearing.
ZONE_CONFIG: dict[str, dict[str, str]] = {
    "DK1": {"base_dir": "denmark 1", "subdir_prefix": "denmark 1", "file_prefix": "denmark"},
    "DK2": {"base_dir": "denmark 2", "subdir_prefix": "denmark 2", "file_prefix": "denmark"},
    "DK":  {"base_dir": "denmark 1", "driver_dir": "denmark",
            "subdir_prefix": "denmark 1", "file_prefix": "denmark"},
    "DE":  {"base_dir": "germany",   "subdir_prefix": "germany_luxembourg", "file_prefix": "germany_luxembourg"},
    "FR":  {"base_dir": "france",    "subdir_prefix": "france", "file_prefix": "france",
            "panel_time": "utc+1"},
    "BE":  {"base_dir": "belgium",   "subdir_prefix": "belgium", "file_prefix": "belgium"},
    # Spain: rebuilt from OMIE bids by unit (omie_curves.py), with the units
    # rejected under complex conditions removed and the exchanges with France
    # and Portugal fixed, as the post-EUPHEMIA curves carry them. omie_curves.py
    # writes them to "EPEX Spot Data/spain" under the data root.
    "ES":  {"base_dir": "spain",     "subdir_prefix": "spain", "file_prefix": "spain"},
}

# Time basis of the driver panel. The auction and its curve files run on local
# time. A panel marked "utc+1" is stamped in winter time all year, so from the
# last Sunday of March to the last Sunday of October its rows sit one hour
# early; load_driver_panel moves them to local time. Without that the French
# re-clear matched the published price within 1 EUR/MWh in 44 % of hours
# instead of 93 %, and the price scenarios of summer days were an hour off.
# The German and Belgian panels are on local time; the Dutch one is "utc+1".
PANEL_LOCAL_TZ = "Europe/Paris"

# Post-EUPHEMIA zones: aggregated curves already include cross-border
# transmission bids from TSOs, so re-clearing raw curves reproduces the
# observed MCP essentially exactly. Pre-EUPHEMIA zones publish local order
# books only; re-clearing produces biased (typically higher) MCPs.
#
# DK (joint denmark) sits between the two: raw curves embed almost no coupling
# position (~0.5 GW at floor vs ~26.6 GW for DE), so raw re-clearing fails
# systematically. With the Denmark-wide scheduled net position injected as
# price-taking bids, DK curves clear to within a few EUR/MWh of the observed
# joint price on non-split hours (see build_joint_denmark_dataset.py). DK is
# therefore listed under PRE_EUPHEMIA for the raw reclear gate; the
# validation script applies the coupling correction separately.
POST_EUPHEMIA_ZONES = {"DE", "FR", "BE", "ES"}
PRE_EUPHEMIA_ZONES = {"DK1", "DK2", "DK"}


def zone_config(zone: str) -> dict[str, str]:
    if zone not in ZONE_CONFIG:
        raise KeyError(f"unknown zone: {zone}. Add it to ZONE_CONFIG.")
    return ZONE_CONFIG[zone]


def zone_to_path(zone: str) -> str:
    """Back-compat alias — returns the base directory name for `zone`."""
    return zone_config(zone)["base_dir"]


def zone_bare(zone_path: str) -> str:
    return re.sub(r"\s\d+$", "", zone_path)


@dataclass(frozen=True)
class DayBundle:
    date: pd.Timestamp
    curves: list[tuple[np.ndarray, np.ndarray]]
    prices: np.ndarray
    drivers_mean: pd.Series


def _raw_curve_path(data_root: Path, zone: str, date: datetime) -> Path:
    cfg = zone_config(zone)
    y = date.strftime("%Y"); ymd = date.strftime("%Y%m%d")
    return (data_root / "EPEX Spot Data" / cfg["base_dir"] / "Aggregated curves"
            / f"{cfg['subdir_prefix']}_{y}" / f"{cfg['file_prefix']}_{ymd}.csv")


def _driver_panel_path(data_root: Path, zone: str) -> Path:
    cfg = zone_config(zone)
    driver_dir = cfg.get("driver_dir", cfg["base_dir"])
    return data_root / "EntsoE Driver Data" / driver_dir / f"Dataset_{driver_dir}_full_with_cet.csv"


def _to_canonical(df: pd.DataFrame, side: str) -> np.ndarray:
    """Reduce a raw hourly slice for one side to the canonical (N, 2) array.

    Duplicate prices are collapsed with MAX aggregation (matches reference
    find_intersection). Monotonicity is enforced defensively.
    """
    out = df[["Price", "Volume"]].copy()
    out["Price"] = pd.to_numeric(out["Price"], errors="coerce")
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce")
    out = out.dropna()
    if out.empty:
        return np.empty((0, 2), dtype=float)
    agg = out.groupby("Price", as_index=False)["Volume"].max()
    agg = agg.sort_values("Price", kind="mergesort")
    p = agg["Price"].to_numpy(dtype=float)
    v = agg["Volume"].to_numpy(dtype=float)
    if side == "supply":
        v = np.maximum.accumulate(v)
    elif side == "demand":
        v = np.minimum.accumulate(v)
    else:
        raise ValueError(f"unknown side: {side}")
    return np.column_stack([p, v])


def _read_raw_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=1)
    df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce").ffill().astype(int)
    return df


def load_hour_curves(
    zone: str,
    date: str | datetime,
    hour: int,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (supply, demand) canonical arrays for one hour. `hour` is 0..23."""
    if isinstance(date, str):
        date = datetime.strptime(date, "%Y-%m-%d")
    path = _raw_curve_path(data_root, zone, date)
    if not path.exists():
        raise FileNotFoundError(f"raw curve file missing: {path}")
    df = _read_raw_day(path)
    hourly = df[df["Hour"] == hour + 1]
    if hourly.empty:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    supply = _to_canonical(hourly[hourly["Sale/Purchase"] == "Sell"], "supply")
    demand = _to_canonical(hourly[hourly["Sale/Purchase"] == "Purchase"], "demand")
    return supply, demand


PRICE_COLUMN_CHOICES = ("joint", "volume_weighted", "dk1", "dk2")

_PRICE_COLUMN_TO_SOURCE = {
    "joint":           "Price",                  # existing default: DK1 where DK1≈DK2, NaN otherwise
    "volume_weighted": "Price_volume_weighted",  # load-weighted mean of DK1/DK2, always defined
    "dk1":             "Price_DK1",              # zonal DK1 price
    "dk2":             "Price_DK2",              # zonal DK2 price
}


def load_driver_panel(
    zone: str,
    years: Iterable[int],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    price_column: str = "joint",
) -> pd.DataFrame:
    """Load the ENTSO-E driver panel for `zone`, filtered to `years`.

    `price_column` selects the source column that becomes the panel's `Price`
    series consumed by downstream stages. Only meaningful for the joint DK
    zone (`zone == "DK"`); for other zones the raw panel has a single `Price`
    column and this argument is silently a no-op.

    Substitution semantics (joint DK only):
      joint            → keep `Price` as-is (DK1 where DK1≈DK2, NaN on splits)
      volume_weighted  → replace `Price` with `Price_volume_weighted`
      dk1              → replace `Price` with `Price_DK1`
      dk2              → replace `Price` with `Price_DK2`

    The substitution happens in-place on the returned DataFrame; the original
    Price / Price_DK1 / Price_DK2 / Price_volume_weighted columns are all
    preserved for downstream diagnostics (stage 6 spread analysis reads them).
    """
    path = _driver_panel_path(data_root, zone)
    if not path.exists():
        raise FileNotFoundError(f"driver panel missing: {path}")
    df = pd.read_csv(path, index_col=0, parse_dates=True, on_bad_lines="skip")
    df = df[~df.index.duplicated(keep="first")]
    if zone_config(zone).get("panel_time") == "utc+1":
        df.index = (df.index.tz_localize("Etc/GMT-1").tz_convert(PANEL_LOCAL_TZ)
                    .tz_localize(None))
        df = df[~df.index.duplicated(keep="first")]
    df.index.name = "Time_CET"
    df = df.loc[df.index.year.isin(list(years))].sort_index()

    if price_column not in PRICE_COLUMN_CHOICES:
        raise ValueError(f"price_column={price_column!r} not in {PRICE_COLUMN_CHOICES}")

    if zone == "DK":
        src = _PRICE_COLUMN_TO_SOURCE[price_column]
        if price_column != "joint":
            if src not in df.columns:
                raise ValueError(
                    f"price_column={price_column!r} requires column {src!r} in joint DK panel; "
                    f"available: {[c for c in df.columns if c.startswith('Price')]}"
                )
            df = df.copy()
            df["Price"] = df[src]
    elif price_column != "joint":
        # Zonal DK1/DK2 and DE have a single Price column already — nothing to substitute.
        print(f"[load_driver_panel] price_column={price_column!r} ignored for zone={zone} "
              f"(only meaningful for joint DK); using the panel's default Price column.")
    return df


def load_day_bundle(
    zone: str,
    date: str | datetime,
    driver_panel: pd.DataFrame,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> DayBundle:
    if isinstance(date, str):
        date = datetime.strptime(date, "%Y-%m-%d")
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    for h in range(24):
        supply, demand = load_hour_curves(zone, date, h, data_root=data_root)
        curves.append((supply, demand))
    day_slice = driver_panel.loc[
        (driver_panel.index >= pd.Timestamp(date))
        & (driver_panel.index < pd.Timestamp(date) + pd.Timedelta(days=1))
    ]
    prices = day_slice["Price"].to_numpy(dtype=float)
    drivers_mean = day_slice.drop(columns=["Price"], errors="ignore").mean(numeric_only=True)
    return DayBundle(date=pd.Timestamp(date), curves=curves,
                     prices=prices, drivers_mean=drivers_mean)


def iter_study_period(
    zone: str,
    years: Iterable[int],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    include_dates: set[str] | None = None,
) -> Iterator[datetime]:
    """Yield datetime days for which a raw curve file exists.

    `include_dates` — optional set of YYYYMMDD strings. When provided, days not
    in the set are skipped. Used to propagate the DK hour-filter selected at
    stage 0 into downstream stages.
    """
    for year in sorted(set(years)):
        d = datetime(year, 1, 1)
        end = datetime(year + 1, 1, 1)
        while d < end:
            if _raw_curve_path(data_root, zone, d).exists():
                if include_dates is None or d.strftime("%Y%m%d") in include_dates:
                    yield d
            d += timedelta(days=1)


def load_included_dates(
    bidding_zone_dir: Path,
    years: Iterable[int],
) -> set[str] | None:
    """Return the YYYYMMDD date set the DK hour-filter kept at stage 0.

    Looks for `0_data_quality/included_dates_{years_tag}.csv`. Returns None
    when the file is absent (no filter active), which downstream stages
    interpret as "use every day the raw curves exist for".
    """
    years_tag = "_".join(map(str, sorted(set(years))))
    p = bidding_zone_dir / "0_data_quality" / f"included_dates_{years_tag}.csv"
    if not p.exists():
        return None
    return set(pd.read_csv(p)["date"].astype(str))


def _build_manifest(zone: str, years: Iterable[int], driver_panel: pd.DataFrame,
                    *, data_root: Path) -> pd.DataFrame:
    rows = []
    for d in iter_study_period(zone, years, data_root=data_root):
        day_slice = driver_panel.loc[
            (driver_panel.index >= pd.Timestamp(d))
            & (driver_panel.index < pd.Timestamp(d) + pd.Timedelta(days=1))
        ]
        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "raw_path": str(_raw_curve_path(data_root, zone, d)),
            "n_price_obs": int(day_slice["Price"].notna().sum()),
            "mean_price": float(day_slice["Price"].mean()) if not day_slice.empty else np.nan,
        })
    return pd.DataFrame(rows)


def _data_quality_sample(
    zone: str,
    manifest: pd.DataFrame,
    driver_panel: pd.DataFrame,
    n_days: int,
    rng: np.random.Generator,
    *,
    data_root: Path,
    tol: float,
) -> pd.DataFrame:
    """Data-quality report.

    Re-clears sampled (day, hour) pairs from the raw curves and compares the
    result to the observed DA-auction MCP. This checks whether the raw
    aggregated curves are post-EUPHEMIA (include cross-border transmission
    bids) or pre-EUPHEMIA (local order book only). It is NOT an engine
    correctness check — validate that separately.

    Expected outcomes (verified 2026-07-07 on real data):
      DE 2024/2025 : ~95% pass at 1 EUR/MWh — curves are post-EUPHEMIA.
      DK1/DK2      : ~2-4% pass at 1 EUR/MWh — curves are pre-EUPHEMIA;
                     absolute MCPs from local reclearing are biased upward.
    """
    if manifest.empty:
        return pd.DataFrame(columns=["date", "hour", "observed_mcp",
                                     "recleared_mcp", "abs_error", "pass"])
    idx = rng.choice(len(manifest), size=min(n_days, len(manifest)), replace=False)
    rows = []
    for i in idx:
        date_str = manifest.iloc[int(i)]["date"]
        d = datetime.strptime(date_str, "%Y-%m-%d")
        hour = int(rng.integers(0, 24))
        try:
            supply, demand = load_hour_curves(zone, d, hour, data_root=data_root)
        except FileNotFoundError:
            continue
        ts = pd.Timestamp(d) + pd.Timedelta(hours=hour)
        if ts not in driver_panel.index:
            continue
        observed = float(driver_panel.at[ts, "Price"])
        recleared, _ = clear_hour(supply, demand)
        err = float(abs(recleared - observed)) if not np.isnan(recleared) else float("nan")
        rows.append({
            "date": date_str, "hour": hour,
            "observed_mcp": observed, "recleared_mcp": recleared,
            "abs_error": err, "pass": bool(err <= tol),
        })
    return pd.DataFrame(rows)


def _apply_hour_filter(
    zone: str,
    hour_filter: str,
    manifest: pd.DataFrame,
    *,
    joint_panel: Path,
) -> pd.DataFrame:
    """Return an `included_dates` frame (single column 'date' in YYYYMMDD form).

    hour_filter='all'         → return every date in the manifest (no-op).
    hour_filter='joint_only'  → require zone ∈ {DK, DK1, DK2} AND joint panel
                                available; keep only dates with zero
                                split_hour==True in the panel.

    On DE (or when the joint panel is missing) the filter is silently a no-op
    so that setting HOUR_FILTER=joint_only in a shared shell script doesn't
    break germany runs.
    """
    all_dates = pd.DataFrame({
        "date": [d.replace("-", "") for d in manifest["date"].astype(str)]
    })
    if hour_filter == "all":
        return all_dates
    if not zone.startswith("DK"):
        print(f"[load_curves_and_drivers] hour_filter='joint_only' ignored for zone {zone} "
              f"(only meaningful for DK zones); keeping all days.")
        return all_dates
    if not joint_panel.exists():
        print(f"[load_curves_and_drivers] hour_filter='joint_only': joint DK panel not found "
              f"at {joint_panel}; keeping all days.")
        return all_dates
    panel = pd.read_csv(joint_panel, index_col=0, parse_dates=True)
    if "split_hour" not in panel.columns:
        print(f"[load_curves_and_drivers] hour_filter='joint_only': joint panel has no "
              f"split_hour column; keeping all days.")
        return all_dates
    day_split = (panel["split_hour"].astype(bool)
                 .groupby(panel.index.strftime("%Y%m%d"))
                 .any())
    keep = [d for d in all_dates["date"] if not bool(day_split.get(d, False))]
    return pd.DataFrame({"date": keep})


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zone", default="DK1")
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--bidding-zone", default="denmark 1",
                    help="Bidding-zone identifier ('denmark 1' or 'germany'). Names the output subfolder "
                         "under results/ and is stored in stage sidecars / run manifests.")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    ap.add_argument("--gate-sample", type=int, default=20)
    ap.add_argument("--gate-tol", type=float, default=1.0,
                    help="Pass tolerance in EUR/MWh (default 1.0).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hour-filter", choices=["all", "joint_only"], default="all",
                    help="DK zones only. 'joint_only' keeps only days with zero DK1≠DK2 "
                         "split hours (based on the joint DK driver panel). Ignored for DE.")
    ap.add_argument("--start-date", default=None,
                    help="Inclusive lower bound on study period (YYYY-MM-DD). Restricts "
                         "the included_dates sidecar; downstream stages inherit the range "
                         "via that sidecar. Omit to use all available data.")
    ap.add_argument("--end-date", default=None,
                    help="Inclusive upper bound on study period (YYYY-MM-DD). "
                         "Omit to use all available data.")
    add_hard_rerun_flag(ap)
    return ap.parse_args(argv)


def _apply_date_range(
    included: pd.DataFrame,
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    """Restrict `included` (single column 'date' in YYYYMMDD form) to [start, end].

    Bounds are inclusive. `None` on either side means unbounded. Bounds are
    parsed with pandas.Timestamp so ISO YYYY-MM-DD is expected.
    """
    if start_date is None and end_date is None:
        return included
    dates = pd.to_datetime(included["date"], format="%Y%m%d")
    mask = pd.Series(True, index=included.index)
    if start_date is not None:
        mask &= dates >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= dates <= pd.Timestamp(end_date)
    return included.loc[mask].reset_index(drop=True)


def _dk_spread_diagnostic(
    joint_panel_path: Path,
    years: Iterable[int],
    stage_dir: Path,
) -> Path | None:
    """Emit the DK1↔DK2 divergence diagnostic (heatmap + monthly summary CSVs).

    Reads Price_DK1, Price_DK2 and split_hour from the joint DK driver panel,
    computes the per-hour |spread|, and writes:
      dk_price_spread_hourly.csv    (hourly long form)
      dk_price_spread_monthly.csv   (monthly summary: median, share_split, etc.)
      dk_price_spread.png           (heatmap + monthly boxplot)

    Returns the PNG path (or None if the joint panel is not on disk).
    """
    from plotting import plot_dk_price_spread  # local import: plotting is a
                                               # display dependency, not a hard
                                               # requirement of the loader.

    if not joint_panel_path.exists():
        print(f"[load_curves_and_drivers] joint DK panel not found at "
              f"{joint_panel_path}; skipping DK price-spread diagnostic.",
              file=sys.stderr)
        return None

    panel = pd.read_csv(joint_panel_path, index_col=0, parse_dates=True)
    panel = panel[~panel.index.duplicated(keep="first")].sort_index()
    years = list(years)
    panel = panel.loc[panel.index.year.isin(years)]

    required = {"Price_DK1", "Price_DK2", "split_hour"}
    missing = required - set(panel.columns)
    if missing:
        print(f"[load_curves_and_drivers] joint DK panel missing columns "
              f"{missing}; skipping DK price-spread diagnostic.", file=sys.stderr)
        return None

    df = pd.DataFrame(index=panel.index)
    df["price_dk1"] = pd.to_numeric(panel["Price_DK1"], errors="coerce")
    df["price_dk2"] = pd.to_numeric(panel["Price_DK2"], errors="coerce")
    df["abs_spread"] = (df["price_dk1"] - df["price_dk2"]).abs()
    df["split_hour"] = panel["split_hour"].astype(bool)
    df = df.dropna(subset=["price_dk1", "price_dk2"])

    hourly_path = stage_dir / "dk_price_spread_hourly.csv"
    df.to_csv(hourly_path)

    # Monthly summary — headline number for the paper table.
    monthly = df.resample("MS").agg(
        n_hours=("abs_spread", "size"),
        share_split=("split_hour", "mean"),
        median_abs_spread_all=("abs_spread", "median"),
        p95_abs_spread_all=("abs_spread", lambda s: float(np.percentile(s, 95))),
    )
    monthly["median_abs_spread_split"] = df[df["split_hour"]].resample("MS")["abs_spread"].median()
    monthly["p95_abs_spread_split"] = df[df["split_hour"]].resample("MS")["abs_spread"].apply(
        lambda s: float(np.percentile(s, 95)) if len(s) else np.nan
    )
    monthly_path = stage_dir / "dk_price_spread_monthly.csv"
    monthly.to_csv(monthly_path)

    plot_path = stage_dir / "dk_price_spread.png"
    plot_dk_price_spread(df, plot_path,
                         title=f"DK1 vs DK2 day-ahead price spread ({', '.join(map(str, years))})")

    total_split = int(df["split_hour"].sum())
    total = len(df)
    print(f"[load_curves_and_drivers] DK price-spread diagnostic: "
          f"{total_split}/{total} hours split ({100*total_split/max(total,1):.1f}%); "
          f"median |spread| on split hours = {df.loc[df['split_hour'], 'abs_spread'].median():.2f} EUR/MWh")
    print(f"[load_curves_and_drivers] → {plot_path}")
    return plot_path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    bidding_zone = args.bidding_zone
    stage_dir = args.results_root / bidding_zone / "0_data_quality"
    stage_dir.mkdir(parents=True, exist_ok=True)

    years_tag = '_'.join(map(str, args.years))
    driver_path = stage_dir / f"drivers_{years_tag}.csv"
    manifest_path = stage_dir / f"manifest_{years_tag}.csv"
    stage_params = {
        "zone": args.zone,
        "years": list(args.years),
        "hour_filter": args.hour_filter,
        "start_date": args.start_date,
        "end_date": args.end_date,
    }

    skip, reason = can_skip_compute(stage_dir, stage_params, [driver_path, manifest_path])
    if not args.hard_rerun and skip:
        print(f"[load_curves_and_drivers] --no-hard-rerun: {reason}; skipping stage 0.")
        return 0
    else:
        if not args.hard_rerun:
            print(f"[load_curves_and_drivers] --no-hard-rerun requested but {reason}; "
                  f"falling through to full recompute.")
        driver_panel = load_driver_panel(args.zone, args.years, data_root=args.data_root)
        driver_panel.to_csv(driver_path)
        print(f"[load_curves_and_drivers] wrote {len(driver_panel)} driver rows → {driver_path}")

        manifest = _build_manifest(args.zone, args.years, driver_panel, data_root=args.data_root)
        manifest.to_csv(manifest_path, index=False)
        print(f"[load_curves_and_drivers] {len(manifest)} raw days → {manifest_path}")

        # Emit the DK hour-filter sidecar. Written on every run so downstream
        # stages know whether a filter is in effect and against which panel.
        included_path = stage_dir / f"included_dates_{years_tag}.csv"
        included = _apply_hour_filter(
            args.zone, args.hour_filter, manifest,
            joint_panel=args.data_root / DK_JOINT_PANEL_RELPATH,
        )
        after_hour_filter = len(included)
        included = _apply_date_range(included, args.start_date, args.end_date)
        included.to_csv(included_path, index=False)
        write_stage_params(stage_dir, stage_params)
        range_note = ""
        if args.start_date is not None or args.end_date is not None:
            lo = args.start_date or "-inf"
            hi = args.end_date or "+inf"
            range_note = f", date range [{lo}, {hi}] kept {len(included)}/{after_hour_filter}"
        print(f"[load_curves_and_drivers] hour_filter='{args.hour_filter}': "
              f"{after_hour_filter}/{len(manifest)} days kept → {included_path}"
              f"{range_note}")

    if args.gate_sample > 0:
        rng = np.random.default_rng(args.seed)
        gate = _data_quality_sample(
            args.zone, manifest, driver_panel, args.gate_sample, rng,
            data_root=args.data_root, tol=args.gate_tol,
        )
        gate_path = stage_dir / f"data_quality_{'_'.join(map(str, args.years))}.csv"
        gate.to_csv(gate_path, index=False)
        n_pass = int(gate["pass"].sum()) if not gate.empty else 0
        median_err = float(gate["abs_error"].median()) if not gate.empty else float("nan")
        post_euphemia = args.zone in POST_EUPHEMIA_ZONES
        expected = "≥ 90% expected (post-EUPHEMIA data)" if post_euphemia \
                   else "< 10% expected (pre-EUPHEMIA local order book)"
        print(
            f"[load_curves_and_drivers] data quality: {n_pass}/{len(gate)} passed "
            f"within {args.gate_tol} EUR/MWh (median error {median_err:.3f}) — {expected}"
        )
        print(f"[load_curves_and_drivers] → {gate_path}")

    # DK zones: DK1↔DK2 divergence diagnostic (independent of raw reclear gate).
    # Runs whenever the zone is Danish and the joint DK panel is available.
    if args.zone in PRE_EUPHEMIA_ZONES and args.zone.startswith("DK"):
        _dk_spread_diagnostic(
            args.data_root / DK_JOINT_PANEL_RELPATH,
            args.years, stage_dir,
        )

    # -----------------------------------------------------------------------
    # Validation figures (Paper 6 Stage 0).
    # Rendered from the driver panel, manifest and reclear-gate CSV; failures
    # in any single plot must not break the stage.
    # -----------------------------------------------------------------------
    try:
        from plotting import (
            plot_driver_timeseries,
            plot_data_quality_reclear_gate,
            plot_hourly_curve_availability,
        )
        zone_tag = f"{args.zone} {', '.join(map(str, args.years))}"
        plot_driver_timeseries(
            driver_panel, stage_dir / f"driver_timeseries_{years_tag}.png",
            title=f"Driver time-series — {zone_tag}",
        )
        plot_hourly_curve_availability(
            manifest, stage_dir / f"curve_availability_{years_tag}.png",
            title=f"Raw curve availability by month — {zone_tag}",
        )
        gate_csv = stage_dir / f"data_quality_{years_tag}.csv"
        if gate_csv.exists():
            gate_df = pd.read_csv(gate_csv)
            plot_data_quality_reclear_gate(
                gate_df, stage_dir / f"reclear_gate_{years_tag}.png",
                title=f"Reclear gate: observed vs recleared MCP — {zone_tag}",
            )
        else:
            print("[load_curves_and_drivers] skipping reclear-gate figure: "
                  f"missing {gate_csv.name}")
    except Exception as e:
        print(f"[load_curves_and_drivers] warning: validation figure render failed: {e}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
