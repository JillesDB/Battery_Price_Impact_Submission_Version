"""
simplify_bidding_curves.py — GMM-weighted simplification of raw bidding curves.

Purpose (locked by CLAUDE.md): simplification exists ONLY to accelerate the
day-sequence clustering in cluster_bidding_days.py. embed_battery_and_reclear
always re-clears raw curves, never simplified ones.

Pipeline
--------
1. Fit one 2-component GMM per hour-of-day (0..23) on pooled bid prices from
   the study period, producing a relevance weight w_h(p) per hour h.
2. For each hour of each day, simplify supply and demand curves to N_STEPS
   breakpoints on PRICE_GRID, allocating steps by GMM density.
3. Preserve total volume (renormalize if reduction shifts it).

CLI
---
python simplify_bidding_curves.py --zone DK1 --years 2025 --bidding-zone "denmark 1" \
                                 --n-steps 100 --data-root <root>

Outputs (results/{bidding_zone}/1_simplified/):
  gmm_weights.npz         — per-hour GMM parameters + PRICE_GRID
  curves/{yyyymmdd}.npz   — one file per day
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.integrate import trapezoid
from sklearn.mixture import GaussianMixture

from load_curves_and_drivers import (
    DEFAULT_DATA_ROOT,
    iter_study_period,
    load_hour_curves,
    load_included_dates,
)
from pipeline_utils import add_hard_rerun_flag, can_skip_compute, write_stage_params

PRICE_GRID_MIN = -500.0
PRICE_GRID_MAX = 4000.0
PRICE_GRID_STEP = 0.5
DEFAULT_N_STEPS = 100
DEFAULT_GMM_COMPONENTS = 2


def build_price_grid(pmin: float = PRICE_GRID_MIN, pmax: float = PRICE_GRID_MAX,
                     step: float = PRICE_GRID_STEP) -> np.ndarray:
    return np.arange(pmin, pmax + step, step, dtype=float)


@dataclass
class HourGMM:
    weights: np.ndarray
    means: np.ndarray
    stds: np.ndarray

    def density(self, prices: np.ndarray) -> np.ndarray:
        p = prices[:, None]
        norm = 1.0 / (np.sqrt(2 * np.pi) * self.stds[None, :])
        expo = np.exp(-0.5 * ((p - self.means[None, :]) / self.stds[None, :]) ** 2)
        return (self.weights[None, :] * norm * expo).sum(axis=1)


def fit_hourly_gmms(
    zone: str,
    years: Iterable[int],
    *,
    n_components: int = DEFAULT_GMM_COMPONENTS,
    data_root: Path = DEFAULT_DATA_ROOT,
    seed: int = 0,
    include_dates: set[str] | None = None,
) -> dict[int, HourGMM]:
    per_hour_prices: dict[int, list[np.ndarray]] = {h: [] for h in range(24)}
    for d in iter_study_period(zone, years, data_root=data_root,
                               include_dates=include_dates):
        for h in range(24):
            try:
                supply, demand = load_hour_curves(zone, d, h, data_root=data_root)
            except FileNotFoundError:
                continue
            if supply.size:
                per_hour_prices[h].append(supply[:, 0])
            if demand.size:
                per_hour_prices[h].append(demand[:, 0])
    result: dict[int, HourGMM] = {}
    rng = np.random.default_rng(seed)
    for h, chunks in per_hour_prices.items():
        if not chunks:
            continue
        x = np.concatenate(chunks)
        x = x[(x > PRICE_GRID_MIN) & (x < PRICE_GRID_MAX)]
        if x.size < 100:
            continue
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="full",
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        gmm.fit(x.reshape(-1, 1))
        result[h] = HourGMM(
            weights=gmm.weights_,
            means=gmm.means_.ravel(),
            stds=np.sqrt(gmm.covariances_.reshape(-1)),
        )
    return result


def allocate_breakpoints(grid: np.ndarray, density: np.ndarray, n_steps: int) -> np.ndarray:
    d = np.clip(density, 1e-12, None)
    cdf = np.cumsum(d)
    cdf /= cdf[-1]
    quantiles = np.linspace(0.0, 1.0, n_steps)
    idx = np.searchsorted(cdf, quantiles, side="left")
    idx = np.clip(idx, 0, grid.size - 1)
    return np.unique(grid[idx])


def _eval_step(curve: np.ndarray, prices: np.ndarray, side: str) -> np.ndarray:
    if curve.size == 0:
        return np.zeros_like(prices)
    if side == "supply":
        idx = np.searchsorted(curve[:, 0], prices, side="right") - 1
        safe = np.clip(idx, 0, None)
        return np.where(idx >= 0, curve[safe, 1], 0.0)
    idx = np.searchsorted(curve[:, 0], prices, side="left")
    safe = np.clip(idx, 0, curve.shape[0] - 1)
    return np.where(idx < curve.shape[0], curve[safe, 1], 0.0)


def simplify_curve(
    curve: np.ndarray,
    side: str,
    breakpoints: np.ndarray,
    *,
    preserve_area: bool = True,
) -> np.ndarray:
    if curve.size == 0:
        return np.empty((0, 2), dtype=float)
    v = _eval_step(curve, breakpoints, side)
    if side == "supply":
        v = np.maximum.accumulate(v)
    else:
        v = np.minimum.accumulate(v)
    if preserve_area and breakpoints.size >= 2:
        raw_grid = np.unique(np.concatenate([curve[:, 0], breakpoints]))
        raw_v = _eval_step(curve, raw_grid, side)
        raw_area = trapezoid(raw_v, raw_grid)
        simp_area = trapezoid(v, breakpoints)
        if abs(simp_area) > 1e-6:
            v = v * (raw_area / simp_area)
    return np.column_stack([breakpoints, v])


def simplify_day(
    zone: str,
    date,
    gmms: dict[int, HourGMM],
    grid: np.ndarray,
    n_steps: int,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for h in range(24):
        try:
            supply, demand = load_hour_curves(zone, date, h, data_root=data_root)
        except FileNotFoundError:
            supply = demand = np.empty((0, 2), dtype=float)
        if h in gmms:
            density = gmms[h].density(grid)
            bp = allocate_breakpoints(grid, density, n_steps)
        else:
            bp = np.linspace(grid[0], grid[-1], n_steps)
        out[f"supply_h{h}"] = simplify_curve(supply, "supply", bp)
        out[f"demand_h{h}"] = simplify_curve(demand, "demand", bp)
    return out


def partition_stability(
    zone: str,
    years: Iterable[int],
    gmms: dict[int, HourGMM],
    grid: np.ndarray,
    n_steps: int,
    n_clusters: int,
    sample_size: int = 60,
    seed: int = 0,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> float:
    """Appendix helper: adjusted Rand index of raw vs simplified clusterings."""
    from sklearn.metrics import adjusted_rand_score
    from cluster_bidding_days import day_distance_matrix, cluster_from_matrix

    dates = list(iter_study_period(zone, years, data_root=data_root))
    rng = np.random.default_rng(seed)
    if len(dates) > sample_size:
        idx = rng.choice(len(dates), size=sample_size, replace=False)
        dates = [dates[i] for i in sorted(idx)]

    def load_day_curves(d, use_gmms):
        curves = []
        for h in range(24):
            try:
                supply, demand = load_hour_curves(zone, d, h, data_root=data_root)
            except FileNotFoundError:
                supply = demand = np.empty((0, 2), dtype=float)
            if use_gmms and h in gmms:
                bp = allocate_breakpoints(grid, gmms[h].density(grid), n_steps)
                supply = simplify_curve(supply, "supply", bp)
                demand = simplify_curve(demand, "demand", bp)
            curves.append((supply, demand))
        return curves

    raw_days = [load_day_curves(d, use_gmms=False) for d in dates]
    simp_days = [load_day_curves(d, use_gmms=True) for d in dates]
    dm_raw = day_distance_matrix(raw_days, gmms=gmms, grid=grid)
    dm_simp = day_distance_matrix(simp_days, gmms=gmms, grid=grid)
    return float(adjusted_rand_score(
        cluster_from_matrix(dm_raw, n_clusters),
        cluster_from_matrix(dm_simp, n_clusters),
    ))


def save_gmms(path: Path, gmms: dict[int, HourGMM], grid: np.ndarray) -> None:
    payload = {"grid": grid}
    for h, g in gmms.items():
        payload[f"h{h}_weights"] = g.weights
        payload[f"h{h}_means"] = g.means
        payload[f"h{h}_stds"] = g.stds
    np.savez_compressed(path, **payload)


def load_gmms(path: Path) -> tuple[dict[int, HourGMM], np.ndarray]:
    npz = np.load(path)
    grid = npz["grid"]
    gmms: dict[int, HourGMM] = {}
    for h in range(24):
        if f"h{h}_weights" in npz.files:
            gmms[h] = HourGMM(
                weights=npz[f"h{h}_weights"],
                means=npz[f"h{h}_means"],
                stds=npz[f"h{h}_stds"],
            )
    return gmms, grid


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zone", default="DK1")
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--bidding-zone", default="denmark 1",
                    help="Bidding-zone identifier ('denmark 1' or 'germany'). Names the output subfolder "
                         "under results/ and is stored in the stage sidecar.")
    ap.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS)
    ap.add_argument("--gmm-components", type=int, default=DEFAULT_GMM_COMPONENTS)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    ap.add_argument("--simplified-root", type=Path, default=None,
                    help="Root for the large per-day simplified curve cache "
                         "(1_simplified/curves/). Defaults to --results-root. "
                         "Set it to a scratch disk to keep the heavy "
                         "binary cache out of the repository.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse-gmms", action="store_true")
    add_hard_rerun_flag(ap)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    bidding_zone = args.bidding_zone
    stage_dir = args.results_root / bidding_zone / "1_simplified"
    stage_dir.mkdir(parents=True, exist_ok=True)
    simplified_root = args.simplified_root if args.simplified_root is not None else args.results_root
    simplified_dir = simplified_root / bidding_zone / "1_simplified" / "curves"
    simplified_dir.mkdir(parents=True, exist_ok=True)

    grid = build_price_grid()
    gmm_path = stage_dir / "gmm_weights.npz"

    include_dates = load_included_dates(args.results_root / bidding_zone, args.years)
    hour_filter_tag = "filtered" if include_dates is not None else "all"
    expected_days = [d.strftime('%Y%m%d') for d in
                     iter_study_period(args.zone, args.years,
                                       data_root=args.data_root,
                                       include_dates=include_dates)]
    stage_params = {
        "zone": args.zone,
        "years": list(args.years),
        "n_steps": args.n_steps,
        "gmm_components": args.gmm_components,
        "seed": args.seed,
        "hour_filter_tag": hour_filter_tag,
        "n_days": len(expected_days),
    }
    required = [gmm_path] + [simplified_dir / f"{d}.npz" for d in expected_days]
    skip, reason = can_skip_compute(stage_dir, stage_params, required)
    if not args.hard_rerun and skip:
        print(f"[simplify_bidding_curves] --no-hard-rerun: {reason}; "
              f"{len(expected_days)} simplified days already present. No figures to render; nothing to do.")
        return 0
    if not args.hard_rerun:
        print(f"[simplify_bidding_curves] --no-hard-rerun requested but {reason}; "
              f"falling through to full recompute.")

    if args.reuse_gmms and gmm_path.exists():
        gmms, grid = load_gmms(gmm_path)
        print(f"[simplify_bidding_curves] reused GMMs from {gmm_path}")
    else:
        print("[simplify_bidding_curves] fitting hourly GMMs …")
        gmms = fit_hourly_gmms(
            args.zone, args.years,
            n_components=args.gmm_components,
            data_root=args.data_root, seed=args.seed,
            include_dates=include_dates,
        )
        save_gmms(gmm_path, gmms, grid)
        print(f"[simplify_bidding_curves] fit {len(gmms)} hourly GMMs → {gmm_path}")

    count = 0
    sample_raw: list[tuple[np.ndarray, np.ndarray]] | None = None
    sample_simplified: list[tuple[np.ndarray, np.ndarray]] | None = None
    sample_date_str: str | None = None
    for d in iter_study_period(args.zone, args.years, data_root=args.data_root,
                               include_dates=include_dates):
        payload = simplify_day(args.zone, d, gmms, grid, args.n_steps,
                                data_root=args.data_root)
        np.savez_compressed(simplified_dir / f"{d.strftime('%Y%m%d')}.npz", **payload)
        count += 1
        # Snapshot the first successfully simplified day for the validation
        # figure. Cheap: 24 raw file reads, done at most once per run.
        if sample_raw is None:
            try:
                raw_day: list[tuple[np.ndarray, np.ndarray]] = []
                for h in range(24):
                    supply, demand = load_hour_curves(
                        args.zone, d, h, data_root=args.data_root)
                    raw_day.append((supply, demand))
                simp_day = [
                    (payload[f"supply_h{h}"], payload[f"demand_h{h}"])
                    for h in range(24)
                ]
                sample_raw = raw_day
                sample_simplified = simp_day
                sample_date_str = d.strftime("%Y-%m-%d")
            except Exception as _e:
                sample_raw = sample_simplified = None
    print(f"[simplify_bidding_curves] wrote {count} simplified days → {simplified_dir}")
    write_stage_params(stage_dir, stage_params)

    # Stage-1 validation figure (rendered in the zhome results tree so it's
    # git-viewable). Silently no-ops when no valid sample day was collected.
    try:
        from plotting import plot_simplification_error
        if sample_raw is not None and sample_simplified is not None:
            plot_simplification_error(
                sample_raw, sample_simplified,
                stage_dir / f"simplification_error_{args.zone}.png",
                title=(f"Simplification error — {args.zone}, sample day "
                       f"{sample_date_str}"),
            )
        else:
            print("[simplify_bidding_curves] skipping simplification_error figure: "
                  "no sample day collected")
    except Exception as e:
        print(f"[simplify_bidding_curves] warning: figure render failed: {e}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
