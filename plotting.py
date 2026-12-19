"""
plotting.py — publication-style figures for Paper 6 / Topic 2.

Consolidates plotting functionality adapted from
  WP4_Bidding_Analysis/plotting.py
  Bidding_Pattern_Analysis/plot_bidding_curves.py
  Bidding_Pattern_Analysis/plot_spot_prices.py
stripping project-specific arguments and dependencies.

Figure conventions (per CLAUDE.md)
----------------------------------
American English. "EUR" spelled out, not the euro symbol. Short single-line
titles; multi-line captions belong in the paper text, not the figure. All
figures are written to disk with dpi=300 and closed before returning.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    1: (0.050383, 0.029803, 0.527975, 1.0),
    2: (0.735683, 0.253643, 0.415895, 1.0),
    3: (0.988648, 0.809579, 0.145357, 1.0),
    4: (0.152249, 0.615662, 0.472551, 1.0),
    5: (0.90909, 0.434331, 0.211561, 1.0),
    6: (0.305868, 0.066203, 0.633151, 1.0),
    7: (0.533124, 0.125875, 0.574318, 1.0),
    8: (0.978864, 0.692129, 0.047332, 1.0),
    9: (0.940015, 0.975158, 0.131326, 1.0),
    10: (0.737697, 0.845432, 0.168404, 1.0),
}

DEFAULT_DPI = 300


def apply_academic_theme(base_font_size: float = 11) -> dict:
    """Consistent publication style. Returns a small accent-color palette."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": DEFAULT_DPI,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 2,
        "axes.labelsize": base_font_size + 0.5,
        "legend.fontsize": base_font_size - 1,
        "xtick.labelsize": base_font_size - 1,
        "ytick.labelsize": base_font_size - 1,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return {
        "accent_blue": "#1F77B4",
        "accent_red": "#D62728",
        "accent_gold": "#C9A227",
        "accent_teal": "#2A9D8F",
        "accent_green": "#32CD32",
        "neutral": "#2F2F2F",
        "grid": "#BDBDBD",
        "muted_blue": "#A9CCE8",
    }


def _prepare_savepath(savepath: str | Path) -> Path:
    p = Path(savepath)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_elbow_and_silhouette(
    k_values: Sequence[int],
    wcss: Sequence[float],
    silhouettes: Sequence[float],
    savepath: str | Path,
    *,
    chosen_k: int | None = None,
    title: str = "Cluster count selection",
) -> None:
    """Twin-axis figure: WCSS-proxy elbow (left) and silhouette (right)."""
    apply_academic_theme()
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    color_left = PALETTE[1]
    color_right = PALETTE[5]
    ax1.plot(list(k_values), list(wcss), marker="o", color=color_left, label="WCSS proxy")
    ax1.set_xlabel("K (number of clusters)")
    ax1.set_ylabel("Within-cluster sum of distances", color=color_left)
    ax1.tick_params(axis="y", labelcolor=color_left)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(list(k_values), list(silhouettes), marker="s", color=color_right,
             label="Silhouette")
    ax2.set_ylabel("Silhouette score", color=color_right)
    ax2.tick_params(axis="y", labelcolor=color_right)
    ax2.spines["right"].set_visible(True)

    if chosen_k is not None:
        ax1.axvline(chosen_k, color="black", linewidth=0.7, linestyle=":",
                    label=f"Selected K = {chosen_k}")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(_prepare_savepath(savepath))
    plt.close(fig)


def plot_cluster_member_counts(
    labels: np.ndarray,
    savepath: str | Path,
    *,
    title: str = "Cluster member counts",
) -> None:
    apply_academic_theme()
    counts = pd.Series(labels).value_counts().sort_index()
    clusters = counts.index.astype(int).tolist()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(c) for c in clusters], counts.values,
            color=[_cluster_color(c) for c in clusters], edgecolor="white")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Days")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(_prepare_savepath(savepath))
    plt.close(fig)


def plot_cluster_temporal_distribution(
    dates: Sequence[str],
    labels: Sequence[int],
    savepath: str | Path,
    *,
    title: str = "Cluster distribution by week of year",
) -> None:
    """Stacked bar of per-week cluster shares across the calendar year.

    `dates` are yyyymmdd strings; `labels` are aligned integer cluster ids.
    Multi-year inputs are collapsed onto a single 1..53 week axis so
    seasonality reads across years.
    """
    apply_academic_theme()
    ts = pd.to_datetime(list(dates), format="%Y%m%d")
    df = pd.DataFrame({
        "week": ts.isocalendar().week.to_numpy(),
        "cluster": np.asarray(labels, dtype=int),
    })
    counts = (df.groupby(["week", "cluster"]).size()
                .unstack(fill_value=0).sort_index())
    weeks = counts.index.to_numpy()
    clusters = sorted(counts.columns.tolist())

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bottom = np.zeros(len(weeks))
    for c in clusters:
        y = counts[c].to_numpy(dtype=float)
        ax.bar(weeks, y, bottom=bottom,
               color=_cluster_color(int(c)), edgecolor="white", linewidth=0.4,
               label=f"Cluster {int(c)}")
        bottom = bottom + y
    ax.set_xlabel("Week of year")
    ax.set_ylabel("Days")
    ax.set_title(title)
    ax.set_xlim(0.5, weeks.max() + 0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncols=min(len(clusters), 5), frameon=False,
              bbox_to_anchor=(1.0, 1.15))
    fig.tight_layout()
    fig.savefig(_prepare_savepath(savepath))
    plt.close(fig)


def plot_cluster_calendar(
    dates: Sequence[str],
    labels: Sequence[int],
    savepath: str | Path,
    *,
    title: str = "Cluster calendar",
) -> None:
    """GitHub-style year heatmap (weekday × week-of-year), one panel per year,
    each cell colored by its cluster label. Days with no data are left blank.
    """
    apply_academic_theme()
    ts = pd.to_datetime(list(dates), format="%Y%m%d")
    lab = np.asarray(labels, dtype=int)
    years = sorted(set(ts.year.tolist()))
    clusters = sorted(set(int(c) for c in lab))
    cluster_to_row = {c: i for i, c in enumerate(clusters)}
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap([_cluster_color(c) for c in clusters])
    norm = BoundaryNorm(np.arange(len(clusters) + 1) - 0.5, cmap.N)

    fig, axes = plt.subplots(len(years), 1,
                             figsize=(10, 1.6 * len(years) + 0.6),
                             squeeze=False)
    for row, year in enumerate(years):
        ax = axes[row][0]
        mask = ts.year == year
        year_ts = ts[mask]
        year_lab = lab[mask]
        weeks = year_ts.isocalendar().week.to_numpy()
        # Weeks near Jan 1 / Dec 31 can wrap (ISO week 52/53 → next year, or week 1 → prev year).
        # Snap to the correct calendar-year column so the panel doesn't leak.
        weeks = np.where((year_ts.month == 1) & (weeks > 50), 1, weeks)
        weeks = np.where((year_ts.month == 12) & (weeks == 1), 53, weeks)
        wdays = year_ts.weekday
        grid = np.full((7, 53), np.nan)
        for w, d, c in zip(weeks, wdays, year_lab):
            grid[d, w - 1] = cluster_to_row[int(c)]
        ax.imshow(grid, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_yticks(range(7))
        ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_xticks(np.arange(0, 53, 4))
        ax.set_xticklabels([f"W{w+1}" for w in np.arange(0, 53, 4)])
        ax.set_title(f"{year}", loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
    # Shared cluster legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=_cluster_color(c)) for c in clusters]
    fig.legend(handles, [f"Cluster {c}" for c in clusters],
               loc="lower center", ncols=min(len(clusters), 6),
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(_prepare_savepath(savepath), bbox_inches="tight")
    plt.close(fig)


def _cluster_color(cluster: int) -> tuple:
    """Deterministic per-cluster color from PALETTE (1..10 cycle)."""
    key = ((cluster - 1) % 10) + 1
    return PALETTE[key]


def _step_series(curve: np.ndarray, side: str,
                 price_grid: np.ndarray) -> np.ndarray:
    """Evaluate a canonical (price, cum_qty) step curve on a price grid.

    Supply: right-continuous, non-decreasing. Demand: left-continuous,
    non-increasing. Returns zeros where the grid is outside the curve support.
    """
    if curve.size == 0:
        return np.zeros_like(price_grid)
    if side == "supply":
        idx = np.searchsorted(curve[:, 0], price_grid, side="right") - 1
        safe = np.clip(idx, 0, None)
        return np.where(idx >= 0, curve[safe, 1], 0.0)
    idx = np.searchsorted(curve[:, 0], price_grid, side="left")
    safe = np.clip(idx, 0, curve.shape[0] - 1)
    return np.where(idx < curve.shape[0], curve[safe, 1], 0.0)


def plot_cluster_curve_sequence(
    cluster: int,
    member_curves: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]],
    medoid_curves: Sequence[tuple[np.ndarray, np.ndarray]],
    savepath: str | Path,
    *,
    side: str = "supply",
    price_range: tuple[float, float] = (-100, 300),
    title: str | None = None,
    max_members: int = 60,
) -> None:
    """24-hour small-multiples of bidding curves for one cluster.

    `member_curves` is a list of length N_days, each an ordered list of 24
    (supply, demand) pairs. Members are drawn thin/faint; medoid is overlaid in
    the cluster accent color. `side` is "supply" or "demand".
    """
    apply_academic_theme()
    if side not in ("supply", "demand"):
        raise ValueError(f"side must be 'supply' or 'demand', got {side!r}")
    accent = _cluster_color(cluster)
    fig, axes = plt.subplots(4, 6, figsize=(12, 8), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    # Subsample members if there are many, to keep the panel legible.
    members = list(member_curves)
    if len(members) > max_members:
        rng = np.random.default_rng(cluster)
        idx = rng.choice(len(members), size=max_members, replace=False)
        members = [members[i] for i in sorted(idx)]

    for h in range(24):
        ax = axes_flat[h]
        for day in members:
            curve = day[h][0] if side == "supply" else day[h][1]
            if curve.size == 0:
                continue
            ax.step(curve[:, 1], curve[:, 0], where="post",
                    color="0.55", linewidth=0.35, alpha=0.35)
        medoid_curve = medoid_curves[h][0] if side == "supply" else medoid_curves[h][1]
        if medoid_curve.size:
            ax.step(medoid_curve[:, 1], medoid_curve[:, 0], where="post",
                    color=accent, linewidth=1.3)
        ax.set_ylim(*price_range)
        ax.text(0.03, 0.94, f"h{h:02d}", transform=ax.transAxes,
                fontsize=8, va="top", ha="left", color="0.15")
        ax.grid(alpha=0.25, linewidth=0.5)

    for ax in axes[-1, :]:
        ax.set_xlabel("Volume (MWh)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Price (EUR/MWh)")

    resolved_title = title or (
        f"Cluster {cluster} — {side} curves, 24-hour sequence "
        f"(members grey, medoid coloured; N={len(member_curves)})"
    )
    fig.suptitle(resolved_title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(_prepare_savepath(savepath))
    plt.close(fig)


def plot_cluster_daily_profile(
    cluster_profiles: Sequence[dict],
    savepath: str | Path,
    *,
    title: str = "Cluster daily profiles: price and VRE",
    vre_label: str = "VRE (Solar + Wind)",
    ncols: int | None = None,
) -> None:
    """Per-cluster 24h dual-axis panel.

    Each entry of `cluster_profiles` is a dict with:
      cluster (int), price_mean (24,), price_p25 (24,), price_p75 (24,),
      price_medoid (24,), vre_mean (24,), n_days (int)

    Price is shown on the left axis (mean line + IQR band + dashed medoid);
    VRE on the right axis (light filled area, in GW).
    """
    apply_academic_theme()
    n = len(cluster_profiles)
    if n == 0:
        return
    if ncols is None:
        ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.3 * nrows),
                              sharex=True)
    axes = np.atleast_1d(axes).ravel()

    hours = np.arange(24)

    # Shared y-limits across panels so tick markers line up for comparability.
    price_lo = min(float(np.nanmin(np.asarray(p["price_p25"], dtype=float)))
                   for p in cluster_profiles)
    price_hi = max(float(np.nanmax(np.asarray(p["price_p75"], dtype=float)))
                   for p in cluster_profiles)
    price_hi = max(price_hi,
                   max(float(np.nanmax(np.asarray(p["price_medoid"], dtype=float)))
                       for p in cluster_profiles))
    price_lo = min(price_lo,
                   min(float(np.nanmin(np.asarray(p["price_medoid"], dtype=float)))
                       for p in cluster_profiles))
    price_pad = 0.05 * (price_hi - price_lo) if price_hi > price_lo else 1.0
    price_ylim = (price_lo - price_pad, price_hi + price_pad)

    vre_hi = max(float(np.nanmax(np.asarray(p["vre_mean"], dtype=float)))
                 for p in cluster_profiles)
    vre_ylim = (0.0, vre_hi * 1.05 if vre_hi > 0 else 1.0)

    for k, prof in enumerate(cluster_profiles):
        ax_p = axes[k]
        accent = _cluster_color(int(prof["cluster"]))
        ax_v = ax_p.twinx()
        ax_v.spines["right"].set_visible(True)

        vre = np.asarray(prof["vre_mean"], dtype=float)
        ax_v.fill_between(hours, 0.0, vre, color="#8FBF9F", alpha=0.25,
                          linewidth=0)
        ax_v.plot(hours, vre, color="#4A8C63", linewidth=0.8, alpha=0.85,
                  label=vre_label)

        pm = np.asarray(prof["price_mean"], dtype=float)
        pp25 = np.asarray(prof["price_p25"], dtype=float)
        pp75 = np.asarray(prof["price_p75"], dtype=float)
        pmed = np.asarray(prof["price_medoid"], dtype=float)
        ax_p.fill_between(hours, pp25, pp75, color=accent, alpha=0.18,
                          linewidth=0, label="IQR")
        ax_p.plot(hours, pm, color=accent, linewidth=1.4, label="Mean price")
        ax_p.plot(hours, pmed, color=accent, linewidth=1.2, linestyle="--",
                  label="Medoid")

        ax_p.set_title(f"Cluster {int(prof['cluster'])}  (N={int(prof['n_days'])})",
                       fontsize=10)
        ax_p.grid(alpha=0.25)
        ax_p.set_zorder(ax_v.get_zorder() + 1)
        ax_p.patch.set_visible(False)

        ax_p.set_ylim(price_ylim)
        ax_v.set_ylim(vre_ylim)

        if k % ncols == 0:
            ax_p.set_ylabel("Price (EUR/MWh)")
        else:
            ax_p.set_yticklabels([])
        if (k + 1) % ncols == 0 or k == n - 1:
            ax_v.set_ylabel(f"{vre_label} (GW)", color="#4A8C63")
            ax_v.tick_params(axis="y", labelcolor="#4A8C63")
        else:
            ax_v.set_yticklabels([])
        if k // ncols == nrows - 1:
            ax_p.set_xlabel("Hour of day")
        ax_p.set_xticks([0, 6, 12, 18, 23])

    # Blank any unused axes.
    for j in range(n, len(axes)):
        axes[j].axis("off")

    # Combined legend from the first populated pair (price axis + its twin).
    price_ax = axes[0]
    vre_ax = next(a for a in fig.axes if a is not price_ax
                   and a.bbox.bounds == price_ax.bbox.bounds)
    handles, labels = price_ax.get_legend_handles_labels()
    v_handles, v_labels = vre_ax.get_legend_handles_labels()
    fig.legend(handles + v_handles, labels + v_labels,
               loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.985))
    fig.savefig(_prepare_savepath(savepath), bbox_inches="tight")
    plt.close(fig)


def plot_cluster_daily_profile_overlay(
    cluster_profiles: Sequence[dict],
    savepath: str | Path,
    *,
    title: str = "Cluster daily price profiles: means and medoids",
) -> None:
    """Two-panel overlay of all cluster price curves on shared axes.

    Left panel: cluster mean price curves with IQR bands.
    Right panel: cluster medoid price curves.
    Each cluster drawn in its deterministic accent color (matches daily_profile.png).
    """
    apply_academic_theme()
    n = len(cluster_profiles)
    if n == 0:
        return

    hours = np.arange(24)
    fig, (ax_mean, ax_med) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for prof in cluster_profiles:
        c = int(prof["cluster"])
        color = _cluster_color(c)
        label = f"Cluster {c}  (N={int(prof['n_days'])})"

        pm = np.asarray(prof["price_mean"], dtype=float)
        pp25 = np.asarray(prof["price_p25"], dtype=float)
        pp75 = np.asarray(prof["price_p75"], dtype=float)
        pmed = np.asarray(prof["price_medoid"], dtype=float)

        ax_mean.fill_between(hours, pp25, pp75, color=color, alpha=0.15, linewidth=0)
        ax_mean.plot(hours, pm, color=color, linewidth=1.4, label=label)

        ax_med.plot(hours, pmed, color=color, linewidth=1.4, label=label)

    for ax, subtitle in ((ax_mean, "Mean price (with IQR)"), (ax_med, "Medoid price")):
        ax.set_title(subtitle)
        ax.set_xlabel("Hour of day")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.grid(alpha=0.25)

    ax_mean.set_ylabel("Price (EUR/MWh)")

    handles, labels = ax_mean.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(n, 5), frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, y=1.01)
    fig.tight_layout(rect=(0, 0.08, 1, 1.0))
    fig.savefig(_prepare_savepath(savepath), bbox_inches="tight")
    plt.close(fig)


def plot_cluster_vre_overlay(
    cluster_profiles: Sequence[dict],
    savepath: str | Path,
    *,
    title: str = "Cluster daily VRE profiles: means and medoids",
) -> None:
    """2×2 overlay of per-cluster wind + solar generation (GW).

    Layout:
      Row 1 wind:   left = cluster means + IQR bands, right = cluster medoids
      Row 2 solar:  left = cluster means + IQR bands, right = cluster medoids

    Rows are skipped when the corresponding series is entirely NaN (some
    markets have wind-only drivers). Each cluster gets its deterministic
    accent colour, matching daily_profile.png / daily_profile_overlay.png.
    """
    apply_academic_theme()
    n = len(cluster_profiles)
    if n == 0:
        return

    def _series_has_data(key: str) -> bool:
        return any(
            np.asarray(p.get(key), dtype=float).size
            and not np.all(np.isnan(np.asarray(p.get(key), dtype=float)))
            for p in cluster_profiles
        )

    show_wind = _series_has_data("wind_mean")
    show_solar = _series_has_data("solar_mean")
    if not (show_wind or show_solar):
        print("[plotting] plot_cluster_vre_overlay: no wind/solar data; skipping.")
        return

    rows = [("wind", "Wind"), ("solar", "Solar")]
    rows = [r for r in rows if (r[0] == "wind" and show_wind) or (r[0] == "solar" and show_solar)]
    nrows = len(rows)

    hours = np.arange(24)
    fig, axes = plt.subplots(nrows, 2, figsize=(10, 3.6 * nrows),
                              sharex=True, sharey="row")
    axes = np.atleast_2d(axes)

    for r_idx, (key, label) in enumerate(rows):
        ax_mean = axes[r_idx, 0]
        ax_med = axes[r_idx, 1]
        for prof in cluster_profiles:
            c = int(prof["cluster"])
            color = _cluster_color(c)
            leg = f"Cluster {c}  (N={int(prof['n_days'])})"
            mean_arr = np.asarray(prof.get(f"{key}_mean"), dtype=float)
            p25_arr = np.asarray(prof.get(f"{key}_p25"), dtype=float)
            p75_arr = np.asarray(prof.get(f"{key}_p75"), dtype=float)
            med_arr = np.asarray(prof.get(f"{key}_medoid"), dtype=float)
            if mean_arr.size == 24:
                ax_mean.fill_between(hours, p25_arr, p75_arr,
                                     color=color, alpha=0.15, linewidth=0)
                ax_mean.plot(hours, mean_arr, color=color, linewidth=1.4,
                             label=leg)
            if med_arr.size == 24:
                ax_med.plot(hours, med_arr, color=color, linewidth=1.4, label=leg)

        ax_mean.set_title(f"{label} mean (with IQR)")
        ax_med.set_title(f"{label} medoid")
        for ax in (ax_mean, ax_med):
            ax.grid(alpha=0.25)
            ax.set_xticks([0, 6, 12, 18, 23])
            if r_idx == nrows - 1:
                ax.set_xlabel("Hour of day")
        ax_mean.set_ylabel(f"{label} (GW)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(n, 5), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, y=1.005)
    fig.tight_layout(rect=(0, 0.05, 1, 0.995))
    fig.savefig(_prepare_savepath(savepath), bbox_inches="tight")
    plt.close(fig)


def plot_cluster_series_vs_price_overlay(
    cluster_profiles: Sequence[dict],
    savepath: str | Path,
    series: Sequence[tuple[str, str, str]],
    *,
    title: str,
) -> None:
    """Multi-row overlay: one row per series in `series`, plus a bottom price row.

    Each `series` entry is `(key_prefix, panel_label, unit)`, where the profile
    dicts must expose `{key_prefix}_mean`, `_p25`, `_p75`, `_medoid`. Series
    with no data are silently skipped. Columns: mean (with IQR) | medoid. Each
    cluster gets its deterministic accent colour so a given cluster's demand
    shape and price shape sit vertically aligned.
    """
    apply_academic_theme()
    n = len(cluster_profiles)
    if n == 0:
        return

    def _has_data(key: str) -> bool:
        return any(
            np.asarray(p.get(f"{key}_mean"), dtype=float).size == 24
            and not np.all(np.isnan(np.asarray(p.get(f"{key}_mean"), dtype=float)))
            for p in cluster_profiles
        )

    rows = [row for row in series if _has_data(row[0])]
    if not rows:
        print(f"[plotting] plot_cluster_series_vs_price_overlay: no data for "
              f"{[r[0] for r in series]}; skipping {Path(savepath).name}.")
        return
    rows = list(rows) + [("price", "Price", "EUR/MWh")]
    nrows = len(rows)

    hours = np.arange(24)
    fig, axes = plt.subplots(nrows, 2, figsize=(10, 3.4 * nrows),
                              sharex=True, sharey="row")
    axes = np.atleast_2d(axes)

    for r_idx, (key, panel_label, unit) in enumerate(rows):
        ax_mean, ax_med = axes[r_idx, 0], axes[r_idx, 1]
        for prof in cluster_profiles:
            c = int(prof["cluster"])
            color = _cluster_color(c)
            leg = f"Cluster {c}  (N={int(prof['n_days'])})"
            m = np.asarray(prof.get(f"{key}_mean"), dtype=float)
            p25 = np.asarray(prof.get(f"{key}_p25"), dtype=float)
            p75 = np.asarray(prof.get(f"{key}_p75"), dtype=float)
            med = np.asarray(prof.get(f"{key}_medoid"), dtype=float)
            if m.size == 24 and not np.all(np.isnan(m)):
                ax_mean.fill_between(hours, p25, p75, color=color,
                                     alpha=0.15, linewidth=0)
                ax_mean.plot(hours, m, color=color, linewidth=1.4, label=leg)
            if med.size == 24 and not np.all(np.isnan(med)):
                ax_med.plot(hours, med, color=color, linewidth=1.4, label=leg)

        ax_mean.set_title(f"{panel_label} mean (with IQR)")
        ax_med.set_title(f"{panel_label} medoid")
        ax_mean.set_ylabel(f"{panel_label} ({unit})")
        for ax in (ax_mean, ax_med):
            ax.grid(alpha=0.25)
            ax.set_xticks([0, 6, 12, 18, 23])
            if r_idx == nrows - 1:
                ax.set_xlabel("Hour of day")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(n, 5), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, y=1.005)
    fig.tight_layout(rect=(0, 0.05, 1, 0.995))
    fig.savefig(_prepare_savepath(savepath), bbox_inches="tight")
    plt.close(fig)


def plot_dk_price_spread(
    spread_df: pd.DataFrame,
    savepath: str | Path,
    *,
    title: str = "DK1 vs DK2 day-ahead price spread",
    spread_col: str = "abs_spread",
    split_col: str = "split_hour",
) -> None:
    """Two-panel diagnostic of DK zonal price divergence.

    Left panel: day × hour heatmap of |Price_DK1 − Price_DK2| in EUR/MWh.
    Right panel: monthly boxplot of |spread| on split hours only, plus a
    twin-axis line for the split-hour share (fraction of hours per month
    with DK1 ≠ DK2). Zero-clipped at 0.01 EUR/MWh below the identity gate.

    `spread_df` must be a hourly-indexed DataFrame with `abs_spread` (float,
    EUR/MWh) and `split_hour` (bool). Index is a DatetimeIndex.
    """
    apply_academic_theme()
    df = spread_df.copy()
    df["month"] = df.index.month
    df["date"] = df.index.date
    df["hour"] = df.index.hour

    fig, (ax_heat, ax_month) = plt.subplots(
        1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": (2.2, 1.0)},
    )

    # ---------- Left: day × hour heatmap of |spread| ----------
    piv = df.pivot_table(index="date", columns="hour", values=spread_col,
                         aggfunc="first")
    piv = piv.sort_index()
    arr = piv.to_numpy(dtype=float)
    arr = np.where(np.isnan(arr), 0.0, arr)
    vmax = float(np.nanpercentile(arr, 99)) if arr.size else 1.0
    vmax = max(vmax, 1.0)
    im = ax_heat.imshow(arr, aspect="auto", cmap="magma_r",
                        interpolation="nearest", vmin=0, vmax=vmax,
                        extent=(-0.5, 23.5, len(piv), 0))
    ax_heat.set_xlabel("Hour of day")
    ax_heat.set_ylabel("Day (chronological)")
    ax_heat.set_xticks([0, 6, 12, 18, 23])
    ax_heat.set_title("|Price_DK1 − Price_DK2| (EUR/MWh)")
    cb = fig.colorbar(im, ax=ax_heat, pad=0.02)
    cb.set_label("EUR/MWh")

    # ---------- Right: monthly |spread| box + split-hour share ----------
    months = sorted(df["month"].unique().tolist())
    monthly_split = df[df[split_col]].groupby("month")[spread_col].apply(list)
    box_data = [monthly_split.get(m, []) for m in months]
    bp = ax_month.boxplot(
        box_data, positions=months, widths=0.65, showfliers=False,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.0},
        boxprops={"facecolor": PALETTE[2], "alpha": 0.6, "edgecolor": PALETTE[2]},
        whiskerprops={"color": PALETTE[2]},
        capprops={"color": PALETTE[2]},
    )
    ax_month.set_xlabel("Month")
    ax_month.set_ylabel("|spread| on split hours (EUR/MWh)")
    ax_month.set_xticks(months)
    ax_month.set_title("Monthly |spread| and split-hour share")
    ax_month.grid(alpha=0.25)

    ax_share = ax_month.twinx()
    ax_share.spines["right"].set_visible(True)
    share = df.groupby("month")[split_col].mean().reindex(months, fill_value=0.0)
    ax_share.plot(months, share.values * 100, marker="o",
                  color=PALETTE[4], linewidth=1.2, label="Split-hour share")
    ax_share.set_ylabel("Split-hour share (%)", color=PALETTE[4])
    ax_share.tick_params(axis="y", labelcolor=PALETTE[4])
    ax_share.set_ylim(0, 100)

    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(_prepare_savepath(savepath))
    plt.close(fig)


def plot_reclear_fidelity(
    abs_errors: np.ndarray,
    savepath: str | Path,
    *,
    thresholds: Sequence[float] = (1.0, 5.0),
    clip: float = 25.0,
    title: str = "Baseline re-clearing fidelity",
) -> None:
    """Histogram of |recleared − published MCP| (EUR/MWh) over all included hours.

    Errors are clipped to `clip` for display; vertical rules mark the reporting
    thresholds (1 and 5 EUR/MWh by default). This is the headline validation
    figure (comparator: Veenstra & Mulder 2025).
    """
    theme = apply_academic_theme()
    e = np.asarray(abs_errors, dtype=float)
    e = e[np.isfinite(e)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if e.size:
        ax.hist(np.clip(e, 0, clip), bins=60, color=PALETTE[1],
                edgecolor="white", alpha=0.9)
        for thr in thresholds:
            ax.axvline(thr, color=theme["accent_red"], linewidth=1.0,
                       linestyle="--", label=f"{thr:g} EUR/MWh")
        ax.axvline(float(np.mean(e)), color=theme["accent_teal"], linewidth=1.2,
                   label=f"MAD {np.mean(e):.2f}")
        ax.legend()
    ax.set_xlabel(f"|recleared − published MCP| (EUR/MWh, clipped at {clip:g})")
    ax.set_ylabel("Hours")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(_prepare_savepath(savepath))
    plt.close(fig)


# ============================================================================
# Stage 0 — data-quality validation figures
# ============================================================================

_DRIVER_UNIT_HINTS = {
    "price": ("Price", "EUR/MWh"),
    "load": ("Load", "MW"),
    "wind": ("Wind generation", "MW"),
    "solar": ("Solar generation", "MW"),
    "vre": ("VRE generation", "MW"),
    "gas": ("Gas price", "EUR/MWh"),
    "co2": ("CO2 price", "EUR/tCO2"),
}


def _guess_driver_columns(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Return up to 4 (col, pretty, unit) triples for a driver time-series panel."""
    cols = list(df.columns)
    picks: list[tuple[str, str, str]] = []
    used = set()
    for key, (pretty, unit) in _DRIVER_UNIT_HINTS.items():
        for c in cols:
            if c in used:
                continue
            if key in c.lower():
                picks.append((c, pretty, unit))
                used.add(c)
                break
        if len(picks) >= 4:
            break
    return picks[:4]


def plot_driver_timeseries(
    drivers_df: pd.DataFrame,
    out_path: str | Path,
    *,
    title: str = "Driver time-series overview",
) -> None:
    """Small-multiples of MCP, load, wind and solar time-series."""
    apply_academic_theme()
    if drivers_df is None or drivers_df.empty:
        print("[plotting] plot_driver_timeseries: empty drivers frame; skipping.")
        return
    picks = _guess_driver_columns(drivers_df)
    if not picks:
        print("[plotting] plot_driver_timeseries: no recognizable columns; skipping.")
        return
    n = len(picks)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.4 * n + 0.6), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    color = PALETTE[1]
    for ax, (col, pretty, unit) in zip(axes, picks):
        s = pd.to_numeric(drivers_df[col], errors="coerce")
        ax.plot(drivers_df.index, s.to_numpy(), color=color, linewidth=0.6)
        ax.set_ylabel(f"{pretty}\n({unit})")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time")
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(_prepare_savepath(out_path))
    plt.close(fig)


def plot_data_quality_reclear_gate(
    qa_df: pd.DataFrame,
    out_path: str | Path,
    *,
    title: str = "Data-quality reclear gate",
) -> None:
    """Scatter of observed vs recleared MCP with 45-degree reference and MAD."""
    apply_academic_theme()
    if qa_df is None or qa_df.empty:
        print("[plotting] plot_data_quality_reclear_gate: empty; skipping.")
        return
    if "observed_mcp" not in qa_df or "recleared_mcp" not in qa_df:
        print("[plotting] plot_data_quality_reclear_gate: missing observed/recleared columns.")
        return
    o = pd.to_numeric(qa_df["observed_mcp"], errors="coerce").to_numpy()
    r = pd.to_numeric(qa_df["recleared_mcp"], errors="coerce").to_numpy()
    mask = np.isfinite(o) & np.isfinite(r)
    o, r = o[mask], r[mask]
    fig, ax = plt.subplots(figsize=(6, 6))
    if o.size:
        ax.scatter(o, r, s=22, alpha=0.7, color=PALETTE[1], edgecolor="none")
        lo, hi = float(min(o.min(), r.min())), float(max(o.max(), r.max()))
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=0.8, label="Identity")
        median_err = float(np.median(np.abs(r - o)))
        ax.text(0.03, 0.97, f"Median |error| = {median_err:.2f} EUR/MWh\nN = {o.size}",
                transform=ax.transAxes, va="top", ha="left",
                bbox=dict(boxstyle="round", fc="white", ec="0.5", alpha=0.8),
                fontsize=9)
        ax.legend(loc="lower right")
    ax.set_xlabel("Observed MCP (EUR/MWh)")
    ax.set_ylabel("Recleared MCP (EUR/MWh)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(_prepare_savepath(out_path))
    plt.close(fig)


def plot_hourly_curve_availability(
    manifest_df: pd.DataFrame,
    out_path: str | Path,
    *,
    title: str = "Raw curve day availability by month",
) -> None:
    """Bar chart of how many valid days per calendar month."""
    apply_academic_theme()
    if manifest_df is None or manifest_df.empty:
        print("[plotting] plot_hourly_curve_availability: empty manifest; skipping.")
        return
    if "date" not in manifest_df:
        print("[plotting] plot_hourly_curve_availability: missing 'date' column; skipping.")
        return
    d = pd.to_datetime(manifest_df["date"], errors="coerce")
    valid = manifest_df.assign(_date=d).dropna(subset=["_date"])
    if valid.empty:
        print("[plotting] plot_hourly_curve_availability: no parseable dates; skipping.")
        return
    valid["_month"] = valid["_date"].dt.to_period("M").astype(str)
    counts = valid.groupby("_month").size().sort_index()
    periods = pd.PeriodIndex([pd.Period(m, "M") for m in counts.index])
    max_days = np.array([p.days_in_month for p in periods])
    fig, ax = plt.subplots(figsize=(max(6.0, 0.35 * len(counts) + 3), 4.0))
    x = np.arange(len(counts))
    has_gap = counts.values < max_days
    ax.bar(x, counts.values, color=PALETTE[1], edgecolor="white", label="Days with curves")
    # Calendar-day ceiling drawn for EVERY month so the upper reference is always
    # visible; complete months use a dark grey cap, incomplete months are
    # emphasised with a thicker red cap.
    bar_half = 0.42
    for xi, md, gap in zip(x, max_days, has_gap):
        color = "#cc2222" if gap else "#222222"
        lw = 2.5 if gap else 1.8
        ax.hlines(md, xi - bar_half, xi + bar_half, colors=color, linewidths=lw, zorder=5)
    # Legend handles: always show the calendar limit; add the incomplete
    # emphasis only when there is at least one gap month.
    ax.hlines([], [], [], colors="#222222", linewidths=1.8, label="Calendar limit")
    if bool(has_gap.any()):
        ax.hlines([], [], [], colors="#cc2222", linewidths=2.5,
                  label="Incomplete month")
    # Headroom so the top cap line is not clipped by the axis border.
    ax.set_ylim(0, float(max_days.max()) * 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(counts.index, rotation=45, ha="right")
    ax.set_xlabel("Month")
    ax.set_ylabel("Days (count)")
    ax.set_title(title)
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(_prepare_savepath(out_path))
    plt.close(fig)


# ============================================================================
# Stage 1 — simplification error
# ============================================================================


def plot_simplification_error(
    raw_curves: Sequence[tuple[np.ndarray, np.ndarray]],
    simplified_curves: Sequence[tuple[np.ndarray, np.ndarray]],
    out_path: str | Path,
    *,
    title: str = "Curve simplification error",
    price_grid: np.ndarray | None = None,
    sample_hour: int | None = None,
) -> None:
    """Two-panel figure: (a) reconstruction MAE across hours, (b) sample overlay."""
    apply_academic_theme()
    if not raw_curves or not simplified_curves:
        print("[plotting] plot_simplification_error: empty inputs; skipping.")
        return
    if price_grid is None:
        price_grid = np.linspace(-100.0, 300.0, 401)
    n = min(len(raw_curves), len(simplified_curves))
    errors = []
    for h in range(n):
        for side_idx, side in enumerate(("supply", "demand")):
            r = raw_curves[h][side_idx]
            s = simplified_curves[h][side_idx]
            if r.size == 0 or s.size == 0:
                continue
            rv = _step_series(r, side, price_grid)
            sv = _step_series(s, side, price_grid)
            errors.append(float(np.mean(np.abs(rv - sv))))
    fig, (ax_mae, ax_overlay) = plt.subplots(1, 2, figsize=(12, 4.6))
    if errors:
        ax_mae.hist(errors, bins=30, color=PALETTE[1], edgecolor="white", alpha=0.9)
        ax_mae.axvline(float(np.median(errors)), color=PALETTE[5], linewidth=1.2,
                       linestyle="--", label=f"Median = {np.median(errors):.2f}")
        ax_mae.legend()
    ax_mae.set_xlabel("Reconstruction MAE (MWh)")
    ax_mae.set_ylabel("Frequency (hour-side pairs)")
    ax_mae.set_title("Simplification MAE distribution")
    ax_mae.grid(alpha=0.3)

    if sample_hour is None:
        sample_hour = min(12, n - 1)
    raw_s, raw_d = raw_curves[sample_hour]
    sim_s, sim_d = simplified_curves[sample_hour]
    if raw_s.size:
        ax_overlay.step(raw_s[:, 1], raw_s[:, 0], where="post",
                        color=PALETTE[1], linewidth=1.1, label="Raw supply")
    if sim_s.size:
        ax_overlay.step(sim_s[:, 1], sim_s[:, 0], where="post",
                        color=PALETTE[1], linewidth=1.0, linestyle="--",
                        alpha=0.75, label="Simplified supply")
    if raw_d.size:
        ax_overlay.step(raw_d[:, 1], raw_d[:, 0], where="post",
                        color=PALETTE[5], linewidth=1.1, label="Raw demand")
    if sim_d.size:
        ax_overlay.step(sim_d[:, 1], sim_d[:, 0], where="post",
                        color=PALETTE[5], linewidth=1.0, linestyle="--",
                        alpha=0.75, label="Simplified demand")
    ax_overlay.set_xlabel("Volume (MWh)")
    ax_overlay.set_ylabel("Price (EUR/MWh)")
    ax_overlay.set_title(f"Sample overlay (h={sample_hour:02d})")
    ax_overlay.grid(alpha=0.3)
    ax_overlay.legend(fontsize=8, loc="best")
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(_prepare_savepath(out_path))
    plt.close(fig)


# ============================================================================
# Stage 3 — price-scenario cloud / marginals
# ============================================================================


def plot_price_scenario_cloud(
    scenarios_by_cluster: Mapping[int, np.ndarray],
    out_path: str | Path,
    *,
    title: str = "Price scenarios per cluster (p10-p50-p90 fan)",
) -> None:
    """Fan chart of hourly scenarios per cluster (p10/p50/p90 ribbons)."""
    apply_academic_theme()
    items = [(c, np.asarray(s, dtype=float))
             for c, s in scenarios_by_cluster.items()
             if s is not None and np.asarray(s).size]
    n = len(items)
    if n == 0:
        print("[plotting] plot_price_scenario_cloud: no scenarios; skipping.")
        return
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.0 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    axes_flat = axes.ravel()
    hours = np.arange(24)
    for ax, (cluster, arr) in zip(axes_flat, items):
        if arr.ndim != 2 or arr.shape[1] != 24 or arr.shape[0] == 0:
            ax.axis("off")
            continue
        p10 = np.nanpercentile(arr, 10, axis=0)
        p50 = np.nanpercentile(arr, 50, axis=0)
        p90 = np.nanpercentile(arr, 90, axis=0)
        color = _cluster_color(int(cluster))
        ax.fill_between(hours, p10, p90, color=color, alpha=0.25,
                        linewidth=0, label="p10-p90")
        ax.plot(hours, p50, color=color, linewidth=1.4, label="median")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"Cluster {int(cluster)}  (S={arr.shape[0]})", fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_xticks([0, 6, 12, 18, 23])
    for j in range(len(items), len(axes_flat)):
        axes_flat[j].axis("off")
    for ax in axes[-1, :]:
        ax.set_xlabel("Hour of day")
    for ax in axes[:, 0]:
        ax.set_ylabel("Price (EUR/MWh)")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.985))
    fig.savefig(_prepare_savepath(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_price_scenario_cloud_overlay(
    scenarios_by_cluster: Mapping[int, np.ndarray],
    out_path: str | Path,
    *,
    title: str = "Price scenarios: cluster comparison (p10-p90 ranges)",
) -> None:
    """Single-panel overlay comparing p10-p90 bands and medians across all clusters.

    Each cluster is drawn in its deterministic accent color with a semi-transparent
    p10-p90 band and a solid median line, enabling direct cross-cluster comparison.
    """
    apply_academic_theme()
    items = [(c, np.asarray(s, dtype=float))
             for c, s in scenarios_by_cluster.items()
             if s is not None and np.asarray(s).size]
    items = [(c, a) for c, a in items
             if a.ndim == 2 and a.shape[1] == 24 and a.shape[0] > 0]
    if not items:
        print("[plotting] plot_price_scenario_cloud_overlay: no scenarios; skipping.")
        return

    hours = np.arange(24)
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for cluster, arr in items:
        color = _cluster_color(int(cluster))
        p10 = np.nanpercentile(arr, 10, axis=0)
        p50 = np.nanpercentile(arr, 50, axis=0)
        p90 = np.nanpercentile(arr, 90, axis=0)
        ax.fill_between(hours, p10, p90, color=color, alpha=0.15, linewidth=0)
        ax.plot(hours, p50, color=color, linewidth=1.4,
                label=f"Cluster {int(cluster)}  (S={arr.shape[0]})")

    ax.axhline(0, color="black", linewidth=0.5, linestyle="-")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(_prepare_savepath(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_scenario_marginal_hist(
    scenarios_by_cluster: Mapping[int, np.ndarray],
    out_path: str | Path,
    *,
    title: str = "Price marginals per cluster (pooled hours)",
    bins: int = 60,
) -> None:
    """Overlaid density histograms of pooled hourly prices per cluster."""
    apply_academic_theme()
    items = [(c, np.asarray(s, dtype=float).ravel())
             for c, s in scenarios_by_cluster.items()
             if s is not None and np.asarray(s).size]
    items = [(c, a[np.isfinite(a)]) for c, a in items]
    items = [(c, a) for c, a in items if a.size]
    if not items:
        print("[plotting] plot_scenario_marginal_hist: nothing to plot; skipping.")
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    lo = min(a.min() for _c, a in items)
    hi = max(a.max() for _c, a in items)
    edges = np.linspace(lo, hi, bins + 1)
    for cluster, a in items:
        color = _cluster_color(int(cluster))
        ax.hist(a, bins=edges, density=True, alpha=0.35,
                color=color, edgecolor="none", label=f"Cluster {int(cluster)}")
        ax.axvline(float(np.median(a)), color=color, linewidth=1.0,
                   linestyle="--", alpha=0.7)
    ax.set_xlabel("Price (EUR/MWh)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(_prepare_savepath(out_path))
    plt.close(fig)


def plot_widening_vs_baseline_cloud(
    baseline_by_cluster: Mapping[int, np.ndarray],
    widened_by_cluster: Mapping[int, np.ndarray],
    out_path: str | Path,
    *,
    widened_label: str,
    title: str = "Baseline vs widened price scenarios (p10-p90 fan)",
) -> None:
    """Per-cluster fan chart overlaying baseline and widened scenario ribbons.

    Baseline drawn in neutral grey; widened in the deterministic cluster color.
    Enables visual inspection of how much the ID-widening mode stretches the
    hourly p10/p90 envelope relative to the untouched EPEX scenarios.
    """
    apply_academic_theme()
    clusters = sorted(set(baseline_by_cluster) & set(widened_by_cluster))
    items = []
    for c in clusters:
        b = np.asarray(baseline_by_cluster[c], dtype=float)
        w = np.asarray(widened_by_cluster[c], dtype=float)
        if b.ndim == 2 and w.ndim == 2 and b.shape[1] == 24 and w.shape[1] == 24 \
                and b.shape[0] and w.shape[0]:
            items.append((c, b, w))
    if not items:
        print("[plotting] plot_widening_vs_baseline_cloud: no overlap; skipping.")
        return
    n = len(items)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.0 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    axes_flat = axes.ravel()
    hours = np.arange(24)
    for ax, (cluster, b, w) in zip(axes_flat, items):
        b_lo = np.nanpercentile(b, 10, axis=0)
        b_hi = np.nanpercentile(b, 90, axis=0)
        b_med = np.nanpercentile(b, 50, axis=0)
        w_lo = np.nanpercentile(w, 10, axis=0)
        w_hi = np.nanpercentile(w, 90, axis=0)
        w_med = np.nanpercentile(w, 50, axis=0)
        color = _cluster_color(int(cluster))
        ax.fill_between(hours, b_lo, b_hi, color="0.55", alpha=0.30, linewidth=0,
                        label="baseline p10-p90")
        ax.plot(hours, b_med, color="0.25", linewidth=1.2, linestyle="--",
                label="baseline median")
        ax.fill_between(hours, w_lo, w_hi, color=color, alpha=0.28, linewidth=0,
                        label=f"{widened_label} p10-p90")
        ax.plot(hours, w_med, color=color, linewidth=1.4,
                label=f"{widened_label} median")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"Cluster {int(cluster)}  (S={b.shape[0]})", fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_xticks([0, 6, 12, 18, 23])
    for j in range(len(items), len(axes_flat)):
        axes_flat[j].axis("off")
    for ax in axes[-1, :]:
        ax.set_xlabel("Hour of day")
    for ax in axes[:, 0]:
        ax.set_ylabel("Price (EUR/MWh)")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.985))
    fig.savefig(_prepare_savepath(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_widening_vs_baseline_hist(
    baseline_by_cluster: Mapping[int, np.ndarray],
    widened_by_cluster: Mapping[int, np.ndarray],
    out_path: str | Path,
    *,
    widened_label: str,
    title: str = "Baseline vs widened price marginals (pooled hours)",
    bins: int = 60,
) -> None:
    """Per-cluster pooled histograms: baseline vs widened price marginals.

    One subplot per cluster; baseline (grey) and widened (cluster color) are
    overlaid to show tail inflation from the asymmetric quantile shift.
    """
    apply_academic_theme()
    clusters = sorted(set(baseline_by_cluster) & set(widened_by_cluster))
    items = []
    for c in clusters:
        b = np.asarray(baseline_by_cluster[c], dtype=float).ravel()
        w = np.asarray(widened_by_cluster[c], dtype=float).ravel()
        b = b[np.isfinite(b)]
        w = w[np.isfinite(w)]
        if b.size and w.size:
            items.append((c, b, w))
    if not items:
        print("[plotting] plot_widening_vs_baseline_hist: nothing to plot; skipping.")
        return
    n = len(items)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.0 * nrows),
                             sharex=False, sharey=False, squeeze=False)
    axes_flat = axes.ravel()
    for ax, (cluster, b, w) in zip(axes_flat, items):
        color = _cluster_color(int(cluster))
        lo = float(min(b.min(), w.min()))
        hi = float(max(b.max(), w.max()))
        edges = np.linspace(lo, hi, bins + 1)
        ax.hist(b, bins=edges, density=True, alpha=0.45, color="0.55",
                edgecolor="none", label="baseline")
        ax.hist(w, bins=edges, density=True, alpha=0.45, color=color,
                edgecolor="none", label=widened_label)
        ax.axvline(float(np.median(b)), color="0.25", linewidth=1.0, linestyle="--")
        ax.axvline(float(np.median(w)), color=color, linewidth=1.0, linestyle="--")
        ax.set_title(f"Cluster {int(cluster)}", fontsize=10)
        ax.set_xlabel("Price (EUR/MWh)")
        ax.grid(alpha=0.25)
    for j in range(len(items), len(axes_flat)):
        axes_flat[j].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Density")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.985))
    fig.savefig(_prepare_savepath(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_widening_mode_comparison(
    scenarios_by_mode_and_cluster: Mapping[str, Mapping[int, np.ndarray]],
    out_path: str | Path,
    *,
    title: str = "ID-widening mode comparison (per-cluster p10/p50/p90)",
) -> None:
    """Per-cluster panel overlaying p10/p50/p90 across widening modes.

    `scenarios_by_mode_and_cluster` maps `mode_label -> {cluster: [S,24]}`.
    Modes are drawn in insertion order (put 'baseline' first). Medians are
    solid; p10/p90 shown as thin dashed envelopes to avoid ribbon clutter.
    """
    apply_academic_theme()
    mode_labels = [m for m, d in scenarios_by_mode_and_cluster.items() if d]
    if not mode_labels:
        print("[plotting] plot_widening_mode_comparison: no modes; skipping.")
        return
    clusters = sorted({c for d in scenarios_by_mode_and_cluster.values() for c in d})
    if not clusters:
        print("[plotting] plot_widening_mode_comparison: no clusters; skipping.")
        return
    # Deterministic color per mode: neutral grey for baseline, then accent
    # palette for the remaining widening modes.
    mode_colors: dict[str, str] = {}
    accent_cycle = ["#1F77B4", "#D62728", "#2A9D8F", "#C9A227", "#6A3D9A",
                    "#FF7F0E", "#17BECF"]
    i = 0
    for m in mode_labels:
        if m.lower() in {"baseline", "off"}:
            mode_colors[m] = "0.30"
        else:
            mode_colors[m] = accent_cycle[i % len(accent_cycle)]
            i += 1
    n = len(clusters)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.1 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    axes_flat = axes.ravel()
    hours = np.arange(24)
    for ax, cluster in zip(axes_flat, clusters):
        for mode in mode_labels:
            arr = scenarios_by_mode_and_cluster[mode].get(cluster)
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != 24 or arr.shape[0] == 0:
                continue
            p10 = np.nanpercentile(arr, 10, axis=0)
            p50 = np.nanpercentile(arr, 50, axis=0)
            p90 = np.nanpercentile(arr, 90, axis=0)
            color = mode_colors[mode]
            ax.plot(hours, p50, color=color, linewidth=1.5, label=mode)
            ax.plot(hours, p10, color=color, linewidth=0.8, linestyle="--", alpha=0.7)
            ax.plot(hours, p90, color=color, linewidth=0.8, linestyle="--", alpha=0.7)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"Cluster {int(cluster)}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_xticks([0, 6, 12, 18, 23])
    for j in range(len(clusters), len(axes_flat)):
        axes_flat[j].axis("off")
    for ax in axes[-1, :]:
        ax.set_xlabel("Hour of day")
    for ax in axes[:, 0]:
        ax.set_ylabel("Price (EUR/MWh)")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    # Dedup labels while preserving order
    seen: set[str] = set()
    hl = [(h, l) for h, l in zip(handles, labels) if not (l in seen or seen.add(l))]
    if hl:
        fig.legend([h for h, _ in hl], [l for _, l in hl],
                   loc="lower center", ncol=min(len(hl), 5), frameon=False,
                   bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.985))
    fig.savefig(_prepare_savepath(out_path), bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# Stage 5 — dMCP timeseries and MCP scatter
# ============================================================================


# ============================================================================
# Stage 6 — welfare, aggregate PDC, CDF, scarcity
# ============================================================================


# ============================================================================
# Stage 8 — capacity sweep
# ============================================================================


# ============================================================================
# Headline / narrative figures
# ============================================================================


# ============================================================================
# Stage 4 — bid evolution, objective convergence, Wang-Udell-style overlays
# ============================================================================


