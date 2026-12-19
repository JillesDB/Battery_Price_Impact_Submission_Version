"""
information_sets.py — scenario days an operator can condition on at gate closure.

The stage-2 day types are built from the curves of the day itself, which no
operator has when it bids. The information set built here uses only what is
published the day before: the forecasts of load, wind and solar generation, and
the marginal cost of a gas plant. For each day it returns the days whose
forecasts are closest, the day itself excluded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def forecast_features(drivers_dir: Path, dates: list[str], *,
                      fuel_weight: float = 1.0) -> np.ndarray:
    """(n_days, 24 or 25) standardised features: the 24-hour profile of the
    day-ahead residual-load forecast (load minus wind and solar), scaled by one
    common standard deviation so that level and shape both count, and the daily
    mean marginal cost of a gas plant, weighted like `fuel_weight` profiles.
    Missing hours take the sample mean of that hour.
    """
    panels = sorted(drivers_dir.glob("drivers_*.csv"), key=lambda f: f.stat().st_size)
    if not panels:
        raise FileNotFoundError(f"no driver panel in {drivers_dir}")
    drv = pd.read_csv(panels[-1], usecols=lambda c: c in (
        "Time_CET", "Load Forecast", "Total RES", "Solar", "Total Wind", "MC_CCGT"))
    res = drv["Total RES"] if "Total RES" in drv else drv["Solar"] + drv["Total Wind"]
    ts = pd.to_datetime(drv["Time_CET"])
    frame = pd.DataFrame({"date": ts.dt.strftime("%Y%m%d"), "hour": ts.dt.hour,
                          "rl": drv["Load Forecast"] - res})
    rl = (frame.groupby(["date", "hour"])["rl"].mean().unstack("hour")
          .reindex(index=dates, columns=range(24)).to_numpy(float))
    rl = np.where(np.isfinite(rl), rl, np.nanmean(rl, axis=0, keepdims=True))
    feats = [(rl - rl.mean()) / rl.std()]
    if fuel_weight > 0 and "MC_CCGT" in drv:
        frame["mc"] = drv["MC_CCGT"]
        mc = frame.groupby("date")["mc"].mean().reindex(dates).to_numpy(float)
        mc = np.where(np.isfinite(mc), mc, np.nanmean(mc))
        if mc.std() > 0:
            feats.append(np.sqrt(24.0 * fuel_weight) * ((mc - mc.mean()) / mc.std())[:, None])
    return np.hstack(feats)


def forecast_neighbours(drivers_dir: Path, dates: list[str], n_neighbours: int, *,
                        fuel_weight: float = 1.0) -> np.ndarray:
    """(n_days, k) indices into `dates` of the k days closest in forecast
    features (Euclidean), the day itself excluded."""
    f = forecast_features(drivers_dir, dates, fuel_weight=fuel_weight)
    sq = (f ** 2).sum(axis=1)
    dist = sq[:, None] + sq[None, :] - 2.0 * f @ f.T
    np.fill_diagonal(dist, np.inf)
    k = min(int(n_neighbours), len(dates) - 1)
    return np.argsort(dist, axis=1)[:, :k]
