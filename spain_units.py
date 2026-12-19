"""
spain_units.py — technology of each Spanish bid unit.

Source, in order:
  1. OMIE's unit list (LISTA_UNIDADES, converted to CSV by fetch_omie.py's
     download and a one-off read with xlrd), which holds the current units with
     their technology class;
  2. keywords in the bid-header description (cab files), for units that closed
     or were renamed before the list was downloaded (e.g., "C.T. ABOÑO 2",
     "C.C. CAMPO DE GIBRALTAR 20", "P.E. ...", "FV. ...");
  3. "other_sell" / "other_buy" for portfolio and representative units whose
     technology the files do not reveal.

Groups (sell side unless noted): ccgt, coal, gas_steam, nuclear, hydro,
pumped_hydro (generation), wind, solar_pv, solar_thermal, cogeneration
(non-renewable thermal under the specific regime, mostly gas CHP), biomass,
storage (batteries), hybrid, imports, other_sell; buy side: retail,
direct_consumer, last_resort, pumping, storage_charge, exports, auxiliary,
other_buy.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

UNIT_LIST = Path("data/spain/raw/omie/units/LISTA_UNIDADES_20261014.csv")

TECH_GROUP = {
    "Ciclo Combinado": "ccgt",
    "Hulla Antracita": "coal", "Carbón de Importación": "coal", "Lignito Negro": "coal",
    "Lignito Pardo": "coal", "Hulla+Antracita": "coal",
    "Gas": "gas_steam", "Fuel": "gas_steam", "Fuel-Gas": "gas_steam",
    "Nuclear": "nuclear",
    "Hidráulica Generación": "hydro", "RE Mercado Hidráulica": "hydro", "RE Tar. CUR Hidráulica": "hydro",
    "Hidráulica de Bombeo Puro": "pumped_hydro",
    "RE Mercado Eólica": "wind", "RE Mercado Eólica Marina": "wind", "RE Tar. CUR Eólica": "wind",
    "RE Mercado Solar Fotovoltáica": "solar_pv", "RE Tar. CUR Solar Fotovoltáica": "solar_pv",
    "RE Mercado Solar Térmica": "solar_thermal", "RE Tar. CUR Solar Térmica": "solar_thermal",
    "RE Mercado Térmica no Renovab.": "cogeneration", "RE Tar. CUR Térmica no Renov.": "cogeneration",
    "RE Mercado Térmica Renovable": "biomass", "RE Tar. CUR Térmica Renovable": "biomass",
    "RE Mercado Geotérmica": "biomass",
    "Almacenamiento Venta": "storage", "Híbrida Renov.-Almacenamiento": "hybrid",
    "Híbrida Renovable": "hybrid", "Híbrida Renov.-Térmica": "hybrid",
    "Import. de agentes externos": "imports", "Import. de comercializadoras": "imports",
    # buy side
    "Comercializador": "retail", "Compras Comercialización": "retail",
    "Comercializador no residente": "retail", "Compra Comercializador Balance": "retail",
    "Compras Consumo Directo": "direct_consumer", "Consumidor directo": "direct_consumer",
    "Compras Cons. Directo Balance": "direct_consumer", "Rep. de consumidores directos": "direct_consumer",
    "Comercializador ultimo recurso": "last_resort", "RE Tarifa CUR (uof)": "last_resort",
    "Consumo de bombeo": "pumping", "Consumo Bombeo Mixto": "pumping", "Consumo Bombeo Puro": "pumping",
    "Almacenamiento Compra": "storage_charge",
    "Consumo de productores": "auxiliary", "Compras Consumos Auxiliares": "auxiliary",
    "Rep. Consumos Auxiliares": "auxiliary",
}

# Keyword rules on the bid-header description, tried in order.
_KEYWORDS = [
    (r"\bC\.?\s?C\.?\s|CICLO COMB|COMBINED CYCLE", "ccgt"),
    (r"\bC\.?\s?T\.?\s|CARB[OÓ]N|TERMICA DE CARBON", "coal"),
    (r"\bC\.?\s?N\.?\s|NUCLEAR", "nuclear"),
    (r"BOMBEO", "pumped_hydro"),
    (r"TERMOSOLAR|SOLAR T[EÉ]RMICA|\bCSP\b|SOLAR TERM", "solar_thermal"),
    (r"\bFV\b|FV\.|FOTOVOLT|\bCSF\b|\bPSF\b|SOLAR", "solar_pv"),
    (r"\bP\.?\s?E\.?\s|E[OÓ]LIC|PARQUE E", "wind"),
    (r"\bC\.?\s?H\.?\s|HIDR|SALTO|MINIHID", "hydro"),
    (r"COGEN", "cogeneration"),
    (r"BIOMASA|BIOGAS|RESIDUO|PURINES", "biomass"),
    (r"BATER|ALMACEN|STORAGE|BESS", "storage"),
]


def keyword_group(desc: str) -> str | None:
    d = str(desc).upper()
    for pat, grp in _KEYWORDS:
        if re.search(pat, d):
            return grp
    return None


def technology_table(units: pd.DataFrame, unit_list: Path = UNIT_LIST) -> pd.DataFrame:
    """unit -> group, source. `units` holds unit, side ('V'/'C'/'?') and desc."""
    ul = pd.read_csv(unit_list)
    by_list = dict(zip(ul["unit"], ul["tech"].map(TECH_GROUP)))
    rows = []
    for r in units.drop_duplicates("unit").itertuples():
        grp, src = by_list.get(r.unit), "list"
        if not isinstance(grp, str):
            grp, src = keyword_group(r.desc), "keyword"
        if grp is None:
            grp, src = ("other_buy" if r.side == "C" else "other_sell"), "unknown"
        rows.append({"unit": r.unit, "group": grp, "source": src, "desc": r.desc})
    return pd.DataFrame(rows)


# Groups whose units can leave the market in the exit model, and the group's
# fuel for the marginal cost (WP4 parameters, German panel columns).
THERMAL_FUEL = {"ccgt": "MC_CCGT_1_monthly", "gas_steam": "MC_OCGT_1_monthly",
                "coal": "MC_Coal_Baseline_1_monthly"}
