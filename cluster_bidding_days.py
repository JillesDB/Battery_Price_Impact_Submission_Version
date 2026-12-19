"""
cluster_bidding_days.py — hierarchical clustering of day-sequences of
simplified curves, with automatic K-sensitivity analysis.

Distance
--------
Per-hour distance: Investigating-Bidding-Curves metric — absolute volume
difference at each price point on PRICE_GRID, weighted by the per-hour GMM
density, summed. Day distance is the sum over the 24 calendar-aligned hours
(no DTW).

Clustering
----------
Precomputed condensed distance matrix → partitioning method chosen by
`--linkage-method`. Default `medoid` (Partitioning-Around-Medoids / PAM);
`ward`, `average`, `complete`, `single` route through scipy hierarchical
linkage. PAM is the paper default because it is natively metric-agnostic
(our distance is an ℓ₁ per-hour absolute-volume sum, non-Euclidean) and
because it returns observation-based centres — which the downstream
pipeline already uses as representative days. See
`Appendices/Appendix_Clustering_Sensitivity.tex` for the sensitivity
rationale and the pass criterion vs the {ward, average, complete}
hierarchical alternatives.

Automatic sensitivity analysis
------------------------------
Runs on every invocation. Sweeps K over `--k-grid` (default 4..10) and reports:
  - within-cluster sum of distances (WCSS proxy) — for the elbow method
  - silhouette score (metric="precomputed")
  - per-cluster member counts
Both diagnostic figures (elbow + silhouette twin-axis, cluster member counts
at the chosen K) are stored under results/{bidding_zone}/2_clustering/{n}_clusters/.

Outputs
-------
results/{bidding_zone}/2_clustering/:
  distance_matrix.npz, labels.csv, medoids.csv, member_days.json,
  k_sensitivity.csv
results/{bidding_zone}/2_clustering/{n}_clusters/:
  elbow_silhouette.png, member_counts_K{n}.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from plotting import (
    plot_cluster_calendar,
    plot_cluster_curve_sequence,
    plot_cluster_daily_profile,
    plot_cluster_daily_profile_overlay,
    plot_cluster_series_vs_price_overlay,
    plot_cluster_vre_overlay,
    plot_cluster_member_counts,
    plot_cluster_temporal_distribution,
    plot_elbow_and_silhouette,
)
from simplify_bidding_curves import (
    HourGMM,
    build_price_grid,
    load_gmms,
)
from pipeline_utils import add_hard_rerun_flag, can_skip_compute, write_stage_params


def _eval_step_grid(curve: np.ndarray, grid: np.ndarray, side: str) -> np.ndarray:
    if curve.size == 0:
        return np.zeros_like(grid)
    if side == "supply":
        idx = np.searchsorted(curve[:, 0], grid, side="right") - 1
        safe = np.clip(idx, 0, None)
        return np.where(idx >= 0, curve[safe, 1], 0.0)
    idx = np.searchsorted(curve[:, 0], grid, side="left")
    safe = np.clip(idx, 0, curve.shape[0] - 1)
    return np.where(idx < curve.shape[0], curve[safe, 1], 0.0)


def hour_distance(
    day_a: tuple[np.ndarray, np.ndarray],
    day_b: tuple[np.ndarray, np.ndarray],
    weight: np.ndarray,
    grid: np.ndarray,
) -> float:
    sa, da = day_a
    sb, db = day_b
    va = _eval_step_grid(sa, grid, "supply") - _eval_step_grid(sb, grid, "supply")
    vd = _eval_step_grid(da, grid, "demand") - _eval_step_grid(db, grid, "demand")
    return float((np.abs(va) * weight).sum() + (np.abs(vd) * weight).sum())


def day_distance_matrix(
    days: list[list[tuple[np.ndarray, np.ndarray]]],
    gmms: dict[int, HourGMM],
    grid: np.ndarray,
) -> np.ndarray:
    weights = {
        h: gmms[h].density(grid) if h in gmms else np.ones_like(grid)
        for h in range(24)
    }
    n = len(days)
    dm = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            total = 0.0
            for h in range(24):
                total += hour_distance(days[i][h], days[j][h], weights[h], grid)
            dm[i, j] = dm[j, i] = total
    return dm


HIERARCHICAL_METHODS = {"ward", "average", "complete", "single"}
PARTITION_METHODS = {"medoid"}


def _pam(dm: np.ndarray, n_clusters: int, *, max_iter: int = 100,
         seed: int = 0) -> np.ndarray:
    """Partitioning Around Medoids on a precomputed distance matrix.

    Standard PAM (Kaufman & Rousseeuw 1990): BUILD phase seeds k medoids
    greedily, SWAP phase repeatedly considers replacing each medoid with a
    non-medoid and accepts swaps that reduce the total within-cluster
    distance. Returns 1-indexed labels for consistency with fcluster.
    """
    rng = np.random.default_rng(seed)
    n = dm.shape[0]
    if n_clusters >= n:
        return np.arange(1, n + 1, dtype=int)

    # BUILD: greedy medoid seeding minimising sum of min-distances.
    medoids: list[int] = [int(np.argmin(dm.sum(axis=1)))]
    while len(medoids) < n_clusters:
        current = dm[:, medoids].min(axis=1)
        gains = np.zeros(n)
        for j in range(n):
            if j in medoids:
                continue
            gains[j] = np.maximum(current - dm[:, j], 0.0).sum()
        # small random tiebreak
        gains = gains + rng.uniform(0, 1e-12, size=n)
        medoids.append(int(np.argmax(gains)))

    # SWAP: exhaustive scan; each accepted swap restarts the scan.
    for _ in range(max_iter):
        best_swap = None
        best_delta = 0.0
        min_to_medoid = dm[:, medoids].min(axis=1)
        for mi, m in enumerate(medoids):
            for h in range(n):
                if h in medoids:
                    continue
                trial = medoids.copy()
                trial[mi] = h
                new_min = dm[:, trial].min(axis=1)
                delta = new_min.sum() - min_to_medoid.sum()
                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_swap = (mi, h)
        if best_swap is None:
            break
        medoids[best_swap[0]] = best_swap[1]

    labels = np.argmin(dm[:, medoids], axis=1) + 1
    return labels.astype(int)


def cluster_from_matrix(
    dm: np.ndarray,
    n_clusters: int,
    *,
    linkage_method: str = "medoid",
    cut_criterion: str = "maxclust",
    seed: int = 0,
) -> np.ndarray:
    if linkage_method in PARTITION_METHODS:
        return _pam(dm, n_clusters, seed=seed)
    if linkage_method not in HIERARCHICAL_METHODS:
        raise ValueError(
            f"--linkage-method must be one of "
            f"{sorted(PARTITION_METHODS | HIERARCHICAL_METHODS)}; got {linkage_method!r}"
        )
    condensed = squareform(dm, checks=False)
    Z = linkage(condensed, method=linkage_method)
    labels = fcluster(Z, t=n_clusters, criterion=cut_criterion)
    return labels.astype(int)


def medoid_indices(dm: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    medoids: dict[int, int] = {}
    for c in np.unique(labels):
        members = np.where(labels == c)[0]
        sub = dm[np.ix_(members, members)]
        m = int(members[int(np.argmin(sub.sum(axis=1)))])
        medoids[int(c)] = m
    return medoids


def wcss_proxy(dm: np.ndarray, labels: np.ndarray) -> float:
    """Within-cluster sum of pairwise distances — elbow curve proxy for
    precomputed metric spaces (no coordinates → no Euclidean SSE)."""
    total = 0.0
    for c in np.unique(labels):
        members = np.where(labels == c)[0]
        if members.size < 2:
            continue
        sub = dm[np.ix_(members, members)]
        total += float(sub.sum() / 2.0)  # each pair counted twice
    return total


def k_sensitivity(
    dm: np.ndarray,
    k_grid: list[int],
    *,
    linkage_method: str = "medoid",
    cut_criterion: str = "maxclust",
    seed: int = 0,
) -> pd.DataFrame:
    rows = []
    for k in k_grid:
        labels = cluster_from_matrix(dm, k,
                                     linkage_method=linkage_method,
                                     cut_criterion=cut_criterion,
                                     seed=seed)
        if len(set(labels)) < 2:
            sil = np.nan
        else:
            sil = float(silhouette_score(dm, labels, metric="precomputed"))
        counts = pd.Series(labels).value_counts().sort_index().to_dict()
        rows.append({
            "k": k,
            "wcss_proxy": wcss_proxy(dm, labels),
            "silhouette": sil,
            "min_members": int(min(counts.values())),
            "max_members": int(max(counts.values())),
            "member_counts": json.dumps(counts),
        })
    return pd.DataFrame(rows)


def _load_simplified_day(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    npz = np.load(path)
    return [(npz[f"supply_h{h}"], npz[f"demand_h{h}"]) for h in range(24)]


def _load_driver_panel(zone_dir: Path) -> pd.DataFrame | None:
    """Load the drivers CSV emitted by stage 0. Returns None if missing."""
    matches = sorted((zone_dir / "0_data_quality").glob("drivers_*.csv"))
    if not matches:
        return None
    df = pd.read_csv(matches[-1], index_col=0, parse_dates=True)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


def _build_cluster_profiles(
    dates: list[str],
    labels: np.ndarray,
    medoids: dict[int, int],
    driver_panel: pd.DataFrame,
) -> list[dict]:
    """Assemble per-cluster 24h price + VRE profiles for Figure 2.

    Price is left in EUR/MWh; VRE is Solar + Wind Onshore converted from MW to
    GW so the twin axis reads cleanly. Uses fallback columns when a market only
    exposes Wind Onshore (no separate solar column).
    """
    solar_col = "Solar" if "Solar" in driver_panel.columns else None
    wind_col = ("Wind Onshore" if "Wind Onshore" in driver_panel.columns
                else ("Total Wind" if "Total Wind" in driver_panel.columns else None))
    forecast_col = "Load Forecast" if "Load Forecast" in driver_panel.columns else None

    def _series_slice(day_slice: pd.DataFrame, col: str | None) -> np.ndarray:
        """Return a (24,) GW slice for `col`, or all-NaN if the column is absent."""
        if col is None:
            return np.full(24, np.nan)
        return day_slice[col].to_numpy(dtype=float)[:24] / 1000.0

    date_to_label = dict(zip(dates, labels))
    date_idx = pd.to_datetime(dates, format="%Y%m%d")

    profiles: list[dict] = []
    for cluster in sorted(medoids.keys()):
        member_dates = [d for d, lbl in date_to_label.items() if int(lbl) == cluster]
        if not member_dates:
            continue
        price_stack = []
        vre_stack = []
        wind_stack = []
        solar_stack = []
        forecast_stack = []
        residual_stack = []
        for d in member_dates:
            ts = pd.Timestamp(d)
            day = driver_panel.loc[ts:ts + pd.Timedelta(hours=23)]
            if day.shape[0] < 24 or "Price" not in day.columns:
                continue
            price_stack.append(day["Price"].to_numpy(dtype=float)[:24])
            wind = _series_slice(day, wind_col)
            solar = _series_slice(day, solar_col)
            wind_stack.append(wind)
            solar_stack.append(solar)
            vre = np.nansum(np.vstack([wind, solar]), axis=0)
            # If BOTH series are absent for this day, keep as all-NaN so the
            # nanmean stays honest rather than silently defaulting to 0.
            if np.all(np.isnan(wind)) and np.all(np.isnan(solar)):
                vre = np.full(24, np.nan)
            vre_stack.append(vre)
            forecast = _series_slice(day, forecast_col)
            forecast_stack.append(forecast)
            if np.all(np.isnan(forecast)) or np.all(np.isnan(vre)):
                residual_stack.append(np.full(24, np.nan))
            else:
                residual_stack.append(forecast - vre)
        if not price_stack:
            continue
        price_arr = np.vstack(price_stack)
        vre_arr = np.vstack(vre_stack)
        wind_arr = np.vstack(wind_stack)
        solar_arr = np.vstack(solar_stack)
        forecast_arr = np.vstack(forecast_stack)
        residual_arr = np.vstack(residual_stack)

        medoid_date = dates[medoids[cluster]]
        med_ts = pd.Timestamp(medoid_date)
        med_slice = driver_panel.loc[med_ts:med_ts + pd.Timedelta(hours=23)]
        price_med = (med_slice["Price"].to_numpy(dtype=float)[:24]
                     if med_slice.shape[0] >= 24 else np.nanmean(price_arr, axis=0))
        if med_slice.shape[0] >= 24:
            wind_med = _series_slice(med_slice, wind_col)
            solar_med = _series_slice(med_slice, solar_col)
            forecast_med = _series_slice(med_slice, forecast_col)
            vre_med_day = np.nansum(np.vstack([wind_med, solar_med]), axis=0)
            if np.all(np.isnan(wind_med)) and np.all(np.isnan(solar_med)):
                vre_med_day = np.full(24, np.nan)
            if np.all(np.isnan(forecast_med)) or np.all(np.isnan(vre_med_day)):
                residual_med = np.full(24, np.nan)
            else:
                residual_med = forecast_med - vre_med_day
        else:
            wind_med = np.nanmean(wind_arr, axis=0)
            solar_med = np.nanmean(solar_arr, axis=0)
            forecast_med = np.nanmean(forecast_arr, axis=0)
            residual_med = np.nanmean(residual_arr, axis=0)

        profiles.append({
            "cluster": cluster,
            "price_mean": np.nanmean(price_arr, axis=0),
            "price_p25": np.nanpercentile(price_arr, 25, axis=0),
            "price_p75": np.nanpercentile(price_arr, 75, axis=0),
            "price_medoid": price_med,
            "vre_mean": np.nanmean(vre_arr, axis=0),
            "wind_mean": np.nanmean(wind_arr, axis=0),
            "wind_p25": np.nanpercentile(wind_arr, 25, axis=0),
            "wind_p75": np.nanpercentile(wind_arr, 75, axis=0),
            "wind_medoid": wind_med,
            "solar_mean": np.nanmean(solar_arr, axis=0),
            "solar_p25": np.nanpercentile(solar_arr, 25, axis=0),
            "solar_p75": np.nanpercentile(solar_arr, 75, axis=0),
            "solar_medoid": solar_med,
            "demand_forecast_mean": np.nanmean(forecast_arr, axis=0),
            "demand_forecast_p25": np.nanpercentile(forecast_arr, 25, axis=0),
            "demand_forecast_p75": np.nanpercentile(forecast_arr, 75, axis=0),
            "demand_forecast_medoid": forecast_med,
            "residual_demand_mean": np.nanmean(residual_arr, axis=0),
            "residual_demand_p25": np.nanpercentile(residual_arr, 25, axis=0),
            "residual_demand_p75": np.nanpercentile(residual_arr, 75, axis=0),
            "residual_demand_medoid": residual_med,
            "n_days": len(member_dates),
        })
    _ = date_idx  # kept for clarity; not currently used downstream
    return profiles


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bidding-zone", default="denmark 1",
                    help="Bidding-zone identifier ('denmark 1' or 'germany'). Names the output subfolder "
                         "under results/.")
    ap.add_argument("--n-clusters", type=int, required=True)
    ap.add_argument("--k-grid", type=int, nargs="+", default=list(range(4, 11)))
    ap.add_argument("--linkage-method", default="medoid",
                    choices=sorted(PARTITION_METHODS | HIERARCHICAL_METHODS),
                    help="Clustering method. 'medoid' (default) runs "
                         "Partitioning-Around-Medoids on the precomputed "
                         "distance matrix; the others route through scipy's "
                         "hierarchical linkage. See "
                         "Appendix_Clustering_Sensitivity for the sensitivity "
                         "sweep across methods.")
    ap.add_argument("--cut-criterion", default="maxclust")
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    ap.add_argument("--simplified-root", type=Path, default=None,
                    help="Root used by stage 1 for the per-day curve cache. "
                         "Must match the --simplified-root used during "
                         "simplify_bidding_curves.")
    add_hard_rerun_flag(ap)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    bidding_zone = args.bidding_zone
    zone_dir = args.results_root / bidding_zone
    simplified_root = args.simplified_root if args.simplified_root is not None else args.results_root
    simp_dir = simplified_root / bidding_zone / "1_simplified" / "curves"
    clu_dir = zone_dir / "2_clustering"
    clu_dir.mkdir(parents=True, exist_ok=True)
    result_dir = clu_dir / f"{args.n_clusters}_clusters"
    result_dir.mkdir(parents=True, exist_ok=True)

    dm_path = clu_dir / "distance_matrix.npz"
    labels_path = clu_dir / "labels.csv"
    medoids_path = clu_dir / "medoids.csv"
    member_days_path = clu_dir / "member_days.json"
    sens_path = clu_dir / "k_sensitivity.csv"

    day_files = sorted(simp_dir.glob("*.npz"))
    all_dates = [f.stem for f in day_files]
    stage_params = {
        "bidding_zone": bidding_zone,
        "n_clusters": args.n_clusters,
        "k_grid": list(args.k_grid),
        "linkage_method": args.linkage_method,
        "cut_criterion": args.cut_criterion,
        "n_days": len(all_dates),
        "first_date": all_dates[0] if all_dates else None,
        "last_date": all_dates[-1] if all_dates else None,
    }
    required = [dm_path, labels_path, medoids_path, member_days_path, sens_path]
    skip, reason = can_skip_compute(clu_dir, stage_params, required)

    if not args.hard_rerun and skip:
        print(f"[cluster_bidding_days] --no-hard-rerun: {reason}; "
              f"reusing {dm_path.name}, {labels_path.name}, {sens_path.name}; re-rendering figures.")
        npz = np.load(dm_path, allow_pickle=True)
        dm = npz["dm"]
        dates = list(npz["dates"])
        labels = pd.read_csv(labels_path)["cluster"].to_numpy(dtype=int)
        sens = pd.read_csv(sens_path)
    else:
        if not args.hard_rerun:
            print(f"[cluster_bidding_days] --no-hard-rerun requested but {reason}; "
                  f"falling through to full recompute.")
        if not day_files:
            print(f"[cluster_bidding_days] no simplified days in {simp_dir}", file=sys.stderr)
            return 1
        dates = [f.stem for f in day_files]
        days = [_load_simplified_day(f) for f in day_files]

        gmms, grid = load_gmms(zone_dir / "1_simplified" / "gmm_weights.npz")

        print(f"[cluster_bidding_days] computing distance matrix for {len(days)} days …")
        dm = day_distance_matrix(days, gmms, grid)
        np.savez_compressed(dm_path, dm=dm, dates=np.array(dates))

        print(f"[cluster_bidding_days] K sensitivity over {args.k_grid}")
        sens = k_sensitivity(dm, args.k_grid,
                              linkage_method=args.linkage_method,
                              cut_criterion=args.cut_criterion)
        sens.to_csv(sens_path, index=False)

        labels = cluster_from_matrix(
            dm, args.n_clusters,
            linkage_method=args.linkage_method,
            cut_criterion=args.cut_criterion,
        )
        medoids = medoid_indices(dm, labels)

        pd.DataFrame({"date": dates, "cluster": labels}).to_csv(labels_path, index=False)
        pd.DataFrame(
            [{"cluster": c, "medoid_index": i, "medoid_date": dates[i]} for c, i in medoids.items()]
        ).to_csv(medoids_path, index=False)
        member_days = {int(c): [dates[i] for i in np.where(labels == c)[0]]
                        for c in np.unique(labels)}
        member_days_path.write_text(json.dumps(member_days, indent=2))
        write_stage_params(clu_dir, stage_params)

    # Mirror data files into the per-K subfolder so downstream stages can
    # route by --n-clusters without reading the (potentially stale) top-level.
    # Runs on both the skip and recompute paths — otherwise a re-render-only
    # invocation leaves {n}_clusters/ without labels/medoids/member_days.
    for src in [labels_path, medoids_path, member_days_path]:
        (result_dir / src.name).write_bytes(src.read_bytes())
    write_stage_params(result_dir, stage_params)

    plot_elbow_and_silhouette(
        sens["k"].tolist(), sens["wcss_proxy"].tolist(), sens["silhouette"].tolist(),
        result_dir / "elbow_silhouette.png", chosen_k=args.n_clusters,
    )
    plot_cluster_member_counts(
        labels, result_dir / f"member_counts_K{args.n_clusters}.png",
        title=f"Cluster member counts (K={args.n_clusters})",
    )
    plot_cluster_temporal_distribution(
        dates, labels, result_dir / "cluster_by_week.png",
        title=f"Cluster distribution by week of year (K={args.n_clusters})",
    )
    plot_cluster_calendar(
        dates, labels, result_dir / "cluster_calendar.png",
        title=f"Cluster calendar (K={args.n_clusters})",
    )

    # Figure 1 — per-cluster 24h bidding-curve small-multiples (supply + demand).
    # Figure 2 — per-cluster 24h price profile with VRE overlay.
    day_files = sorted(simp_dir.glob("*.npz"))
    if not day_files:
        print("[cluster_bidding_days] no simplified days; skipping curve-sequence figures.",
              file=sys.stderr)
    else:
        dates_all = [f.stem for f in day_files]
        date_to_idx = {d: i for i, d in enumerate(dates_all)}
        medoid_idx = medoid_indices(dm, labels)
        for cluster in sorted(set(int(c) for c in labels)):
            member_paths = [day_files[date_to_idx[d]]
                            for d in dates_all
                            if labels[date_to_idx[d]] == cluster]
            if not member_paths:
                continue
            member_curves = [_load_simplified_day(p) for p in member_paths]
            medoid_curves = _load_simplified_day(day_files[medoid_idx[cluster]])
            plot_cluster_curve_sequence(
                cluster, member_curves, medoid_curves,
                result_dir / f"curve_sequence_supply_cluster_{cluster:02d}.png",
                side="supply",
            )
            plot_cluster_curve_sequence(
                cluster, member_curves, medoid_curves,
                result_dir / f"curve_sequence_demand_cluster_{cluster:02d}.png",
                side="demand",
            )

        driver_panel = _load_driver_panel(zone_dir)
        if driver_panel is None:
            print("[cluster_bidding_days] drivers_*.csv missing; skipping daily-profile figure.",
                  file=sys.stderr)
        else:
            profiles = _build_cluster_profiles(
                dates_all, labels, medoid_idx, driver_panel,
            )
            if profiles:
                plot_cluster_daily_profile(
                    profiles, result_dir / "daily_profile.png",
                )
                plot_cluster_daily_profile_overlay(
                    profiles, result_dir / "daily_profile_overlay.png",
                )
                plot_cluster_vre_overlay(
                    profiles, result_dir / "daily_vre_overlay.png",
                )
                plot_cluster_series_vs_price_overlay(
                    profiles,
                    result_dir / "daily_residual_demand_overlay.png",
                    series=[("residual_demand", "Residual demand", "GW")],
                    title="Cluster daily residual demand and price: means and medoids",
                )
                plot_cluster_series_vs_price_overlay(
                    profiles,
                    result_dir / "daily_demand_overlay.png",
                    series=[("demand_forecast", "Day-ahead demand forecast", "GW")],
                    title="Cluster daily demand forecast and price: means and medoids",
                )
    print(f"[cluster_bidding_days] clustering artifacts → {clu_dir}")
    print(f"[cluster_bidding_days] figures → {result_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
