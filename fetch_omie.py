"""Download OMIE day-ahead files for the Iberian (Spanish) zone.

Families (OMIE folder names):
  curva_pbc_uof   monthly zip, offered (O) and matched (C) bids per bid unit and
                  period; hourly until 2025-09, quarter-hourly from 2025-10, with a
                  bid-type column (S simple, C01/C02/C04 complex, Imp/Exp FR)
  cab             monthly zip, bid headers: complex conditions per unit (minimum
                  income condition fixed term EUR and variable term EUR/MWh,
                  load gradients, maximum power)
  det             monthly zip, bid details (blocks per period)
  marginalpdbc    published day-ahead price, Spain (yearly zip, daily files after)
  marginalpdbcpt  published day-ahead price, Portugal
  capacidad_inter_pbc  interconnector capacity and occupation after the auction
  pdbf            monthly zip, base operating schedule per unit (day-ahead plus
                  bilateral contracts), before the system operator's constraints
  pdvd            monthly zip, viable schedule per unit after the technical
                  constraints; pdvd - pdbf is the constraint redispatch
  pibci           monthly zip, incremental schedule per unit and intraday auction
  marginalpibc    intraday auction prices, one file per day and session
  units           LISTA_UNIDADES.XLS, current bid units with technology and owner

Daily and per-session families are taken from OMIE's file listing, so revised
versions (.2) and session numbers need no guessing.

Files that exist are skipped; a zip is kept only if it opens. Downloads are raw
input and are read by the loader with pathlib, never executed.

    python3 fetch_omie.py --families curva_pbc_uof cab --start 2018-01 --end 2026-07
"""
from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

BASE = "https://www.omie.es/en/file-download?parents={parent}&filename={name}"
UNITS_URL = "https://www.omie.es/sites/default/files/dados/listados/LISTA_UNIDADES.XLS"
LIST_URL = "https://www.omie.es/en/file-access-list?realdir={family}"
MONTHLY = {"curva_pbc_uof", "cab", "det", "pdbf", "pdvd", "pibci"}
DAILY = {"marginalpdbc", "marginalpdbcpt", "capacidad_inter_pbc", "marginalpibc"}
DEFAULT_ROOT = Path("data/spain/raw/omie")


def _months(start: str, end: str):
    y, m = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    while (y, m) <= (y1, m1):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _get(url: str, dest: Path, pause: float) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=300) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        print(f"  {dest.name}: HTTP {e.code}")
        return False
    finally:
        time.sleep(pause)
    if len(body) < 200 or body[:15].lower().startswith(b"<!doctype html"):
        print(f"  {dest.name}: not a data file ({len(body)} bytes)")
        return False
    tmp.write_bytes(body)
    if dest.suffix == ".zip":
        try:
            with zipfile.ZipFile(tmp) as z:
                bad = z.testzip()
            if bad is not None:
                raise zipfile.BadZipFile(bad)
        except zipfile.BadZipFile as e:
            print(f"  {dest.name}: corrupt zip ({e})")
            tmp.unlink()
            return False
    tmp.rename(dest)
    print(f"  {dest.name}: {len(body) / 1e6:.1f} MB")
    return True


def fetch_monthly(family: str, root: Path, start: str, end: str, pause: float) -> None:
    out = root / family
    out.mkdir(parents=True, exist_ok=True)
    for y, m in _months(start, end):
        name = f"{family}_{y}{m:02d}.zip"
        if (out / name).exists():
            continue
        _get(BASE.format(parent=family, name=name), out / name, pause)


def _listed_names(family: str) -> list[str]:
    with urllib.request.urlopen(LIST_URL.format(family=family), timeout=300) as r:
        page = r.read().decode("utf-8", "replace")
    return sorted(set(re.findall(rf"filename=({re.escape(family)}_[0-9]+(?:\.zip|\.[0-9]+))", page)))


def fetch_daily(family: str, root: Path, start: str, end: str, pause: float) -> None:
    """Every listed file of `family` whose year or day falls in [start, end]:
    yearly zips for the early years, then daily or per-session files. Where a
    day has several versions, only the highest is kept."""
    out = root / family
    out.mkdir(parents=True, exist_ok=True)
    first, last = start.replace("-", ""), end.replace("-", "") + "99"
    newest: dict[str, str] = {}
    for name in _listed_names(family):
        stem, ext = name.rsplit(".", 1)
        stamp = stem.split("_")[-1]
        if not (first[:len(stamp)] <= stamp <= last[:len(stamp)]):
            continue
        if ext == "zip" or stem not in newest or int(ext) > int(newest[stem].rsplit(".", 1)[1]):
            newest[stem] = name
    for name in sorted(newest.values()):
        if not (out / name).exists():
            _get(BASE.format(parent=family, name=name), out / name, pause)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=["units", "curva_pbc_uof", "cab", "marginalpdbc"])
    ap.add_argument("--start", default="2018-01", help="first month, YYYY-MM")
    ap.add_argument("--end", default="2026-07", help="last month, YYYY-MM")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between requests")
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for fam in args.families:
        print(f"[{fam}]")
        if fam == "units":
            dest = args.root / "units" / f"LISTA_UNIDADES_{date.today():%Y%m%d}.XLS"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                _get(UNITS_URL, dest, args.pause)
        elif fam in MONTHLY:
            fetch_monthly(fam, args.root, args.start, args.end, args.pause)
        elif fam in DAILY:
            fetch_daily(fam, args.root, args.start, args.end, args.pause)
        else:
            raise SystemExit(f"unknown family {fam}")


if __name__ == "__main__":
    main()
