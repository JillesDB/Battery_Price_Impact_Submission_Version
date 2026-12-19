"""
omie_curves.py — Spanish day-ahead curves and bids by unit from OMIE files.

OMIE publishes every day-ahead bid by bid unit (`curva_pbc_uof`): the offered
blocks (O) and the matched blocks (C) of each unit and hour. EPEX publishes
aggregated curves only. This module turns the unit file into

  (1) Spanish aggregated curves in the EPEX file layout, so that stages 0-4 and
      the evaluation read Spain (zone ES) like any other zone, and
  (2) per-day tables of offered and matched blocks by unit, which the account
      by technology (`spain_technology_account.py`) and the exit model
      (`spain_dynamic_exit.py`) re-aggregate with units removed.

The Spanish curve of an hour holds the bids of the units in the Spanish zone,
with two corrections:

  * Units rejected under a complex condition are removed for the whole day.
    OMIE drops a unit whose minimum income condition fails, but its blocks stay
    in the file. Signature: sell blocks priced below the Spanish price in some
    hour and no matched sell volume on the day.
  * Exchanges with France and Portugal are fixed, price-taking volumes. France:
    the matched rows of the interconnection unit MIEU. Portugal: the matched
    rows of MIE/MIP in hours when the Spanish and Portuguese prices split, and
    the net matched position of the Portuguese units in hours when they do not
    (all units are then labelled MI).

Hours are clock hours as in the EPEX files: on the spring DST day hour 3 is
missing, on the autumn day the repeated hour is dropped.

Prices: `marginalpdbc` holds year; month; day; period; Portuguese price;
Spanish price. Quarter-hourly files (from October 2025) are not handled.

    python3 omie_curves.py build --start 2024-01-01 --end 2025-09-30 --n-workers 8
    python3 omie_curves.py fidelity --start 2024-01-01 --end 2025-09-30 --n-workers 8
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from clearing import clear_hour

RAW_ROOT = Path("data/spain/raw/omie")
UNIT_ROOT = Path("data/spain/units")
# EPEX layout under CURVE_ROOT, which is "EPEX Spot Data/spain" under the data root.
CURVE_ROOT = Path("data/EPEX Spot Data/spain")
ZONE_DIR, FILE_PREFIX = "spain", "spain"

FR_FLOW = "MIEU"
PT_FLOW = ("MIE", "MIP")
# Exchanges enter the curves as price-taking blocks at the ends of the price range.
PRICE_FLOOR, PRICE_CAP = -500.0, 4000.0
T = 24


# ---------------------------------------------------------------------------
# Raw files.
# ---------------------------------------------------------------------------
def _num(s: pd.Series) -> pd.Series:
    """Spanish number format: '1.500,25' -> 1500.25."""
    return pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
                         errors="coerce")


def _member(zpath: Path, stem: str) -> bytes:
    """Highest version of `stem`.N inside a monthly zip (names are case-insensitive)."""
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().startswith(stem.lower() + ".")]
        if not names:
            raise FileNotFoundError(f"{stem} not in {zpath}")
        name = max(names, key=lambda n: int(n.rsplit(".", 1)[1]))
        return z.read(name)


def read_bids(day: date, raw_root: Path = RAW_ROOT) -> pd.DataFrame:
    """Offered and matched blocks of one day: period, pais, unit, side (V sell,
    C buy), q (MWh), p (EUR/MWh), oc (O offered, C matched)."""
    zpath = raw_root / "curva_pbc_uof" / f"curva_pbc_uof_{day:%Y%m}.zip"
    raw = _member(zpath, f"curva_pbc_uof_{day:%Y%m%d}")
    df = pd.read_csv(io.BytesIO(raw), sep=";", skiprows=2, encoding="latin1", dtype=str)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    # From 2025-03-19 the header reads Periodo/Potencia and a ninth column gives
    # the bid type; the periods stay hourly until the 15-minute day-ahead
    # market (labels such as H1Q1), which is not handled.
    if not df.columns[0].lower().startswith(("hora", "periodo")):
        raise NotImplementedError(f"{day}: unknown layout ({df.columns[0]})")
    df = df.iloc[:, :8]
    df.columns = ["period", "date", "pais", "unit", "side", "q", "p", "oc"]
    df = df.dropna(subset=["unit"]).drop(columns="date")
    period = pd.to_numeric(df["period"], errors="coerce")
    if period.isna().mean() > 0.5:
        raise NotImplementedError(f"{day}: quarter-hourly periods ({df['period'].iloc[0]}), not handled")
    df["period"] = period
    df = df.dropna(subset=["period"])
    df["period"] = df["period"].astype(int)
    for c in ("q", "p"):
        df[c] = _num(df[c])
    for c in ("pais", "unit", "side", "oc"):
        df[c] = df[c].str.strip()
    return df.dropna(subset=["q", "p"])


# Zone code of a bid header: 1 Spain, 2 Portugal, 3 Morocco border, 4 Andorra
# border, 5 external agents. The border units trade at the Spanish price.
_CAB_ZONE = {"1": "ES", "2": "PT", "3": "ES", "4": "ES", "5": "ES"}
# Field widths after the side flag (column 50): four EUR fields of width 17 and
# 7 interleaved as below, then a blank, the zone code and a time stamp.
_CAB_WIDTHS = (17, 17, 7, 7, 17, 17, 7, 7, 7)


def read_cab(day: date, raw_root: Path = RAW_ROOT) -> pd.DataFrame:
    """Bid headers of one day (fixed width, one line per bid): unit, side,
    description, minimum income condition (fixed term EUR, variable term
    EUR/MWh), maximum power (MW) and zone. The last version of a bid counts."""
    zpath = raw_root / "cab" / f"cab_{day:%Y%m}.zip"
    raw = _member(zpath, f"CAB_{day:%Y%m%d}").decode("latin1")
    rows = []
    for line in raw.splitlines():
        line = line.rstrip("\r")
        if len(line) >= 155 and line[:7].strip().isdigit():
            pos, nums = 50, []
            for w in _CAB_WIDTHS:
                nums.append(float(line[pos:pos + w]))
                pos += w
            code = line[pos + 1]
            rows.append({
                "offer": int(line[:7]), "version": int(line[7:10]),
                "unit": line[10:17].strip(), "desc": line[17:47].strip(),
                "side": line[47], "mic_fixed": nums[4], "mic_var": nums[5],
                "pmax": nums[6], "zone_code": code, "zone": _CAB_ZONE.get(code, "?"),
            })
        elif 90 <= len(line) < 155 and line[:10].strip().isdigit():
            # Layout from 2025-03-19: offer (10), version (5), unit (7),
            # description (30), side, flag, fixed term EUR (17), maximum power
            # MW (7), blank, zone code, time stamp. No variable term.
            code = line[79]
            rows.append({
                "offer": int(line[:10]), "version": int(line[10:15]),
                "unit": line[15:22].strip(), "desc": line[22:52].strip(),
                "side": line[52], "mic_fixed": float(line[54:71]), "mic_var": 0.0,
                "pmax": float(line[71:78]), "zone_code": code, "zone": _CAB_ZONE.get(code, "?"),
            })
    cab = pd.DataFrame(rows)
    if cab.empty:
        return cab
    cab = cab.sort_values(["unit", "side", "version"]).groupby(["unit", "side"], as_index=False).last()
    return cab.drop(columns=["offer", "version"])


def _price_text(day: date, raw_root: Path) -> str:
    d = raw_root / "marginalpdbc"
    daily = sorted(d.glob(f"marginalpdbc_{day:%Y%m%d}.*"), key=lambda p: int(p.suffix[1:]))
    if daily:
        return daily[-1].read_bytes().decode("latin1")
    yearly = d / f"marginalpdbc_{day:%Y}.zip"
    if yearly.exists():
        return _member(yearly, f"marginalpdbc_{day:%Y%m%d}").decode("latin1")
    raise FileNotFoundError(f"no price file for {day}")


def read_prices(day: date, raw_root: Path = RAW_ROOT) -> pd.DataFrame:
    """Published prices per period: price_pt, price_es (EUR/MWh)."""
    rows = []
    for line in _price_text(day, raw_root).splitlines():
        f = line.strip().rstrip(";").split(";")
        if len(f) >= 6 and re.fullmatch(r"\d{4}", f[0]):
            rows.append({"period": int(f[3]), "price_pt": float(f[4]), "price_es": float(f[5])})
    return pd.DataFrame(rows)


def clock_hour(period: np.ndarray, n_periods: int) -> np.ndarray:
    """OMIE period (1-based, 23/24/25 per day) -> clock-hour index 0..23 as in
    the EPEX files; -1 for the repeated hour of the autumn DST day."""
    period = np.asarray(period)
    if n_periods == 24:
        return period - 1
    if n_periods == 23:                      # 02:00-03:00 does not exist
        return np.where(period <= 2, period - 1, period)
    if n_periods == 25:                      # 02:00-03:00 twice; keep the first
        return np.where(period <= 3, period - 1, np.where(period == 4, -1, period - 2))
    raise ValueError(f"unexpected number of periods: {n_periods}")


# ---------------------------------------------------------------------------
# One day: Spanish bids, matched volumes, exchanges, rejected units.
# ---------------------------------------------------------------------------
@dataclass
class OmieDay:
    date: pd.Timestamp
    offers: pd.DataFrame     # hour, unit, side ('S' sell, 'D' buy), p, q; Spanish units
    matched: pd.DataFrame    # hour, unit, side, q; Spanish units, matched volume
    hours: pd.DataFrame      # hour, price_es, price_pt, split, fr, pt, stop (MW into Spain)
    units: pd.DataFrame      # unit, side, desc, zone, mic_fixed, mic_var, pmax, rejected

    def curves(self, *, exclude: set[str] | frozenset = frozenset(),
               drop_rejected: bool = True, with_flows: bool = True) -> list:
        """24 (supply, demand) pairs in the canonical layout; None for a
        missing hour. `exclude` removes further units (exits).

        With `drop_rejected` the units rejected under a complex condition lose
        their blocks and the volume they were still matched on a scheduled
        stop is a fixed injection (column `stop`)."""
        drop = set(exclude)
        if drop_rejected:
            drop |= set(self.units.loc[self.units["rejected"], "unit"])
        off = self.offers[~self.offers["unit"].isin(drop)] if drop else self.offers
        fixed = self.hours.set_index("hour")
        out: list = [None] * T
        for h, g in off.groupby("hour"):
            net = 0.0
            if h in fixed.index:
                if with_flows:
                    net += float(fixed.at[h, "fr"] + fixed.at[h, "pt"])
                if drop_rejected:
                    net += float(fixed.at[h, "stop"])
            out[int(h)] = hour_curves(g, net)
        return out


def hour_curves(off_h: pd.DataFrame, net_import: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Canonical (supply, demand) of one hour from offered blocks; a net import
    (> 0) is a sell block at the price floor, a net export a buy block at the cap."""
    s = off_h.loc[off_h["side"] == "S", ["p", "q"]]
    d = off_h.loc[off_h["side"] == "D", ["p", "q"]]
    if net_import > 0:
        s = pd.concat([s, pd.DataFrame({"p": [PRICE_FLOOR], "q": [net_import]})])
    elif net_import < 0:
        d = pd.concat([d, pd.DataFrame({"p": [PRICE_CAP], "q": [-net_import]})])
    return _supply(s), _demand(d)


def _supply(blocks: pd.DataFrame) -> np.ndarray:
    if blocks.empty:
        return np.empty((0, 2))
    g = blocks.groupby("p")["q"].sum().sort_index()
    return np.column_stack([g.index.to_numpy(float), np.cumsum(g.to_numpy(float))])


def _demand(blocks: pd.DataFrame) -> np.ndarray:
    if blocks.empty:
        return np.empty((0, 2))
    g = blocks.groupby("p")["q"].sum().sort_index()
    return np.column_stack([g.index.to_numpy(float), np.cumsum(g.to_numpy(float)[::-1])[::-1]])


# A unit with a minimum income condition counts as rejected when it was matched
# less than this share of the volume it offered below the Spanish price. A unit
# that is rejected on a scheduled stop is still matched on a falling ramp in
# the first hours of the day, so "nothing sold" misses it.
REJECT_SHARE = 0.5


def build_day(day: date, raw_root: Path = RAW_ROOT) -> OmieDay:
    bids = read_bids(day, raw_root)
    cab = read_cab(day, raw_root)
    prices = read_prices(day, raw_root)
    n_per = int(max(bids["period"].max(), prices["period"].max()))
    zone = dict(zip(cab["unit"], cab["zone"]))
    # Split hours label rows ES/PT; that label overrides the header for the hour.
    zone_of = bids["unit"].map(zone).fillna("ES")
    zone_of = np.where(bids["pais"].isin(["ES", "PT"]), bids["pais"], zone_of)
    bids = bids.assign(zone=zone_of, hour=clock_hour(bids["period"].to_numpy(), n_per))
    bids = bids[bids["hour"] >= 0]
    prices = prices.assign(hour=clock_hour(prices["period"].to_numpy(), n_per))
    prices = prices[prices["hour"] >= 0].set_index("hour")
    split_periods = set(bids.loc[bids["pais"] != "MI", "hour"])

    # Exchanges are matched rows of units without an offer in that hour.
    o_rows = bids["oc"] == "O"
    offered_keys = set(zip(bids.loc[o_rows, "hour"], bids.loc[o_rows, "unit"]))
    is_flow = (~o_rows).to_numpy() & np.array(
        [(h, u) not in offered_keys for h, u in zip(bids["hour"], bids["unit"])], dtype=bool)
    flows_rows = bids[is_flow]
    bids = bids[~is_flow]
    matched_all = bids[bids["oc"] == "C"]

    es = bids[bids["zone"] == "ES"]
    side = es["side"].map({"V": "S", "C": "D"})
    offers = es.loc[es["oc"] == "O", ["hour", "unit", "p", "q"]].assign(side=side[es["oc"] == "O"])
    m_es = es[es["oc"] == "C"].assign(side=side[es["oc"] == "C"])
    matched_tbl = m_es.groupby(["hour", "unit", "side"], as_index=False)["q"].sum()

    # Rejected under a complex condition (see REJECT_SHARE).
    p_es = prices["price_es"]
    s_off = offers[offers["side"] == "S"]
    in_money = s_off[s_off["p"] < s_off["hour"].map(p_es) - 0.01].groupby("unit")["q"].sum()
    sold = matched_tbl[matched_tbl["side"] == "S"].groupby("unit")["q"].sum()
    share = (sold.reindex(in_money.index, fill_value=0.0) / in_money).fillna(1.0)
    complex_units = set(cab.loc[(cab["side"] == "V")
                                & ((cab["mic_fixed"] > 0) | (cab["mic_var"] > 0)), "unit"])
    rejected = set(share.index[(share < REJECT_SHARE) & (share.index.isin(complex_units)
                                                          | (share <= 0.0))])
    stop = (matched_tbl[(matched_tbl["side"] == "S") & matched_tbl["unit"].isin(rejected)]
            .groupby("hour")["q"].sum())

    hours = []
    for h in range(T):
        if h not in prices.index:
            continue
        fr_rows = flows_rows[(flows_rows["hour"] == h) & (flows_rows["unit"] == FR_FLOW)]
        fr = fr_rows.loc[fr_rows["side"] == "V", "q"].sum() - fr_rows.loc[fr_rows["side"] == "C", "q"].sum()
        if h in split_periods:
            pt_rows = flows_rows[(flows_rows["hour"] == h) & flows_rows["unit"].isin(PT_FLOW)
                                 & (flows_rows["pais"] == "ES")]
            pt = pt_rows.loc[pt_rows["side"] == "V", "q"].sum() - pt_rows.loc[pt_rows["side"] == "C", "q"].sum()
        else:
            m_pt = matched_all[(matched_all["hour"] == h) & (matched_all["zone"] == "PT")]
            pt = m_pt.loc[m_pt["side"] == "V", "q"].sum() - m_pt.loc[m_pt["side"] == "C", "q"].sum()
        hours.append({"hour": h, "price_es": prices.at[h, "price_es"],
                      "price_pt": prices.at[h, "price_pt"], "split": h in split_periods,
                      "fr": float(fr), "pt": float(pt), "stop": float(stop.get(h, 0.0))})
    hours = pd.DataFrame(hours)

    units = cab[cab["zone"] == "ES"].copy()
    missing = sorted(set(offers["unit"]) - set(units["unit"]))
    if missing:
        units = pd.concat([units, pd.DataFrame({"unit": missing, "side": "?", "desc": "",
                                                "zone_code": "?", "zone": "ES", "mic_fixed": 0.0,
                                                "mic_var": 0.0, "pmax": np.nan})])
    units["rejected"] = units["unit"].isin(rejected) & (units["side"] != "C")
    return OmieDay(date=pd.Timestamp(day), offers=offers.reset_index(drop=True),
                   matched=matched_tbl, hours=hours, units=units.reset_index(drop=True))


# ---------------------------------------------------------------------------
# Storage.
# ---------------------------------------------------------------------------
def _day_dir(unit_root: Path, day: date) -> Path:
    return unit_root / f"{day:%Y}" / f"{day:%Y%m%d}"


def _to_npz(df: pd.DataFrame, path: Path) -> None:
    np.savez_compressed(path, hour=df["hour"].to_numpy(np.int8), unit=df["unit"].to_numpy(str),
                        side=df["side"].to_numpy(str),
                        p=df["p"].to_numpy(float) if "p" in df else np.empty(0),
                        q=df["q"].to_numpy(float))


def _from_npz(path: Path, with_price: bool) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as z:
        cols = {"hour": z["hour"].astype(int), "unit": z["unit"], "side": z["side"]}
        if with_price:
            cols["p"] = z["p"]
        cols["q"] = z["q"]
    return pd.DataFrame(cols)


def save_day(od: OmieDay, unit_root: Path = UNIT_ROOT) -> None:
    """Per day: offers.npz, matched.npz (numpy only, no parquet engine needed),
    hours.csv and units.csv."""
    out = _day_dir(unit_root, od.date)
    out.mkdir(parents=True, exist_ok=True)
    _to_npz(od.offers, out / "offers.npz")
    _to_npz(od.matched, out / "matched.npz")
    od.hours.to_csv(out / "hours.csv", index=False)
    od.units.to_csv(out / "units.csv", index=False)


def load_day(day: date | str, unit_root: Path = UNIT_ROOT) -> OmieDay:
    if isinstance(day, str):
        day = datetime.strptime(day.replace("-", ""), "%Y%m%d").date()
    d = _day_dir(unit_root, day)
    units = pd.read_csv(d / "units.csv", keep_default_na=False,
                        dtype={"unit": str, "side": str, "desc": str, "zone": str, "zone_code": str})
    units["rejected"] = units["rejected"].astype(str).str.lower() == "true"
    for c in ("mic_fixed", "mic_var", "pmax"):
        units[c] = pd.to_numeric(units[c], errors="coerce")
    return OmieDay(date=pd.Timestamp(day), offers=_from_npz(d / "offers.npz", True),
                   matched=_from_npz(d / "matched.npz", False),
                   hours=pd.read_csv(d / "hours.csv"), units=units)


def write_epex_layout(od: OmieDay, curve_root: Path = CURVE_ROOT) -> Path:
    """Write the corrected Spanish curves as an EPEX aggregated-curve file."""
    day = od.date
    out = curve_root / "Aggregated curves" / f"{FILE_PREFIX}_{day:%Y}" / f"{FILE_PREFIX}_{day:%Y%m%d}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    week, wday = day.isocalendar().week, day.isoweekday()
    parts = []
    for h, pair in enumerate(od.curves()):
        if pair is None:
            continue
        for arr, label in ((pair[0], "Sell"), (pair[1], "Purchase")):
            parts.append(pd.DataFrame({"Date": f"{day:%d/%m/%Y}", "Week": week, "Week Day": wday,
                                       "Hour": h + 1, "Price": np.round(arr[:, 0], 2),
                                       "Volume": np.round(arr[:, 1], 3), "Sale/Purchase": label}))
    body = pd.concat(parts).to_csv(index=False)
    out.write_text(f"# {datetime.now():%d/%m/%Y %H:%M:%S} : Aggregated Curves - OMIE day-ahead - "
                   f"spain (rebuilt from bids by unit: rejected complex bids removed, "
                   f"exchanges with France and Portugal fixed)\n" + body)
    return out


# ---------------------------------------------------------------------------
# Fidelity: re-clear the corrected curves against the published Spanish price.
# ---------------------------------------------------------------------------
def fidelity_rows(od: OmieDay) -> list[dict]:
    variants = {"raw": od.curves(drop_rejected=False, with_flows=False),
                "minus_rejected": od.curves(with_flows=False),
                "corrected": od.curves()}
    hrs = od.hours.set_index("hour")
    rows = []
    for h in hrs.index:
        row = {"date": f"{od.date:%Y-%m-%d}", "hour": int(h), "published": hrs.at[h, "price_es"],
               "split": bool(hrs.at[h, "split"]), "fr": hrs.at[h, "fr"], "pt": hrs.at[h, "pt"]}
        for name, cv in variants.items():
            row[name] = clear_hour(*cv[h])[0] if cv[h] is not None else np.nan
        rows.append(row)
    return rows


def _build_task(d: str) -> dict:
    day = datetime.strptime(d, "%Y-%m-%d").date()
    try:
        od = build_day(day, _ARGS["raw_root"])
    except (FileNotFoundError, NotImplementedError, ValueError, KeyError) as e:
        return {"date": d, "error": f"{type(e).__name__}: {e}"}
    save_day(od, _ARGS["unit_root"])
    write_epex_layout(od, _ARGS["curve_root"])
    rows = fidelity_rows(od)
    n_rej = int(od.units["rejected"].sum())
    return {"date": d, "rows": rows, "n_rejected": n_rej}


_ARGS: dict = {}


def _dates(start: str, end: str) -> list[str]:
    d0, d1 = datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d")
    return [(d0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range((d1 - d0).days + 1)]


def summarise_fidelity(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ("raw", "minus_rejected", "corrected"):
        err = (t[name] - t["published"]).abs()
        for subset, mask in (("all", np.ones(len(t), bool)), ("joint", ~t["split"]), ("split", t["split"])):
            e = err[mask]
            rows.append({"curves": name, "hours": subset, "n": int(e.notna().sum()),
                         "mean_abs_err": e.mean(), "median_abs_err": e.median(),
                         "share_within_1": (e <= 1.0).mean(), "share_within_5": (e <= 5.0).mean()})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["build", "fidelity"])
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2025-09-30")
    p.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    p.add_argument("--unit-root", type=Path, default=UNIT_ROOT)
    p.add_argument("--curve-root", type=Path, default=CURVE_ROOT)
    p.add_argument("--out-dir", type=Path, default=Path("results/spain/0.omie_build"))
    p.add_argument("--n-workers", type=int, default=1)
    args = p.parse_args(argv)
    _ARGS.update(raw_root=args.raw_root, unit_root=args.unit_root, curve_root=args.curve_root)
    dates = _dates(args.start, args.end)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "build":
        if args.n_workers > 1:
            with mp.Pool(args.n_workers) as pool:
                res = pool.map(_build_task, dates, chunksize=4)
        else:
            res = [_build_task(d) for d in dates]
        errors = [r for r in res if "error" in r]
        rows = [row for r in res if "rows" in r for row in r["rows"]]
        t = pd.DataFrame(rows)
        tag = f"{args.start}_{args.end}"
        t.to_csv(args.out_dir / f"fidelity_hourly_{tag}.csv.gz", index=False)
        s = summarise_fidelity(t)
        s.to_csv(args.out_dir / f"fidelity_summary_{tag}.csv", index=False)
        (args.out_dir / f"build_log_{tag}.json").write_text(json.dumps(
            {"n_days": len(dates), "n_built": len(res) - len(errors), "errors": errors,
             "n_rejected_mean": float(np.mean([r["n_rejected"] for r in res if "n_rejected" in r]))
             if len(res) > len(errors) else None}, indent=1))
        print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(f"{len(res) - len(errors)} of {len(dates)} days built; {len(errors)} errors")
        for e in errors[:10]:
            print("  ", e["date"], e["error"])
    else:
        rows = []
        for d in dates:
            try:
                rows += fidelity_rows(load_day(d, args.unit_root))
            except FileNotFoundError:
                continue
        t = pd.DataFrame(rows)
        print(summarise_fidelity(t).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
