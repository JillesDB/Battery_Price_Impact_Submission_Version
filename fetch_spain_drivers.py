"""
fetch_spain_drivers.py — driver panel of the Spanish zone (ES).

Writes `EntsoE Driver Data/spain/Dataset_spain_full_with_cet.csv` under the data
root, on local (Madrid) clock time like the curve files, with the columns the
pipeline reads:

  Price            published Spanish day-ahead price (OMIE marginalpdbc, fifth field)
  Load Forecast    ENTSO-E day-ahead total load forecast, ES (MW)
  Solar, Wind Onshore, Total Wind, Total RES
                   ENTSO-E day-ahead wind and solar forecast, ES (MW)
  Net Import       fixed exchange of the OMIE curves, France plus Portugal (MW)
  fuel and marginal-cost columns
                   copied from the German panel: gas (TTF), coal, EUA and the
                   WP4 marginal costs. Gas is one European product for this
                   purpose: from 2024-01 to 2025-09 the Spanish day-ahead gas
                   price (MIBGAS PVB) averaged 36.14 EUR/MWh against 36.27 for
                   TTF, with a mean absolute daily gap of 0.92 EUR/MWh.

The ENTSO-E key is read from the environment variable ENTSOE_API_KEY; it is never
printed. Run in an environment with entsoe-py:

    python3 fetch_spain_drivers.py --start 2023-01-01 --end 2025-10-01
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from omie_curves import RAW_ROOT, clock_hour, read_prices

DATA_ROOT = Path("data")
TZ = "Europe/Madrid"
COPY_FROM_GERMANY = ("Brent Crude Oil[EUR/Barrel]", "Carbon Permits [EUR/tCO2]", "TTF NG [EUR/MWh]",
                     "Amsterdam Coal Futures [USD/Ton]")


def _api_key() -> str:
    key = os.environ.get("ENTSOE_API_KEY")
    if not key:
        raise SystemExit("no ENTSO-E key: set ENTSOE_API_KEY")
    return key


def _local_naive(s: pd.Series | pd.DataFrame):
    s = s.tz_convert(TZ)
    s.index = s.index.tz_localize(None)
    return s[~s.index.duplicated(keep="first")]


def fetch_entsoe(start: str, end: str) -> pd.DataFrame:
    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=_api_key())
    frames = []
    t0 = pd.Timestamp(start, tz=TZ)
    t_end = pd.Timestamp(end, tz=TZ)
    while t0 < t_end:
        t1 = min(t0 + pd.DateOffset(months=3), t_end)
        for attempt in range(4):
            try:
                load = client.query_load_forecast("ES", start=t0, end=t1)
                ws = client.query_wind_and_solar_forecast("ES", start=t0, end=t1, psr_type=None)
                break
            except Exception as e:  # network or server error: retry
                print(f"  {t0:%Y-%m-%d}: {type(e).__name__}, retry {attempt + 1}")
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f"ENTSO-E query failed for {t0}")
        load = load.iloc[:, 0] if isinstance(load, pd.DataFrame) else load
        part = pd.concat([load.rename("Load Forecast"), ws], axis=1)
        part = part.resample("1h").mean()
        frames.append(_local_naive(part))
        print(f"  {t0:%Y-%m-%d} .. {t1:%Y-%m-%d}: {len(part)} rows")
        t0 = t1
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.rename(columns={"Wind Onshore": "Wind Onshore", "Wind Offshore": "Wind Offshore"})
    wind = [c for c in df.columns if c.startswith("Wind")]
    df["Total Wind"] = df[wind].sum(axis=1, min_count=1)
    df["Total RES"] = df["Total Wind"] + df.get("Solar", 0.0)
    return df


def omie_prices(start: str, end: str, raw_root: Path, unit_root: Path) -> pd.DataFrame:
    """Spanish price and fixed exchange per local clock hour."""
    rows = []
    d = datetime.strptime(start, "%Y-%m-%d")
    last = datetime.strptime(end, "%Y-%m-%d")
    while d < last:
        try:
            pr = read_prices(d.date(), raw_root)
        except FileNotFoundError:
            d += timedelta(days=1)
            continue
        hrs = clock_hour(pr["period"].to_numpy(), int(pr["period"].max()))
        net = {}
        hours_csv = unit_root / f"{d:%Y}" / f"{d:%Y%m%d}" / "hours.csv"
        if hours_csv.exists():
            hc = pd.read_csv(hours_csv)
            net = dict(zip(hc["hour"], hc["fr"] + hc["pt"]))
        for h, p in zip(hrs, pr["price_es"]):
            if h >= 0:
                rows.append({"Time_CET": d + timedelta(hours=int(h)), "Price": p,
                             "Net Import": net.get(int(h), np.nan)})
        d += timedelta(days=1)
    return pd.DataFrame(rows).set_index("Time_CET")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2025-10-01", help="exclusive")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--unit-root", type=Path, default=Path("data/spain/units"))
    ap.add_argument("--entsoe-cache", type=Path, default=Path("data/spain/raw/entsoe_es.csv"))
    args = ap.parse_args(argv)

    if args.entsoe_cache.exists():
        ent = pd.read_csv(args.entsoe_cache, index_col=0, parse_dates=True)
    else:
        ent = fetch_entsoe(args.start, args.end)
        args.entsoe_cache.parent.mkdir(parents=True, exist_ok=True)
        ent.to_csv(args.entsoe_cache)
    prices = omie_prices(args.start, args.end, args.raw_root, args.unit_root)
    de = pd.read_csv(args.data_root / "EntsoE Driver Data" / "germany" / "Dataset_germany_full_with_cet.csv",
                     index_col=0, parse_dates=True)
    de = de[~de.index.duplicated(keep="first")]
    fuel_cols = [c for c in de.columns if c in COPY_FROM_GERMANY or c.startswith("MC_")]
    fuel = de[fuel_cols].reindex(prices.index.union(ent.index)).ffill()
    panel = pd.concat([prices, ent, fuel], axis=1).sort_index()
    panel = panel.loc[(panel.index >= args.start) & (panel.index < args.end)]
    panel.index.name = "Time_CET"
    out = args.data_root / "EntsoE Driver Data" / "spain" / "Dataset_spain_full_with_cet.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out)
    print(f"wrote {out}: {len(panel)} rows, columns {list(panel.columns)[:8]} ...")
    print(panel[["Price", "Load Forecast", "Solar", "Total Wind"]].describe().round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
