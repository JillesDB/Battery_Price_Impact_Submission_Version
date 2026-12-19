# Battery storage in the Spanish day-ahead market: self-bidding vs centrally scheduled

Code behind the Spanish results of

> De Blauwe, J., X. Zhang, and D. Keles. *How Battery Storage Changes Prices and Surplus in
> Day-Ahead Markets: Self-Bidding vs Centrally Scheduled.* Working paper, Technical University
> of Denmark.

The code embeds a fleet of battery storage in the observed bidding curves of the Spanish
day-ahead auction (OMIE, 1 January 2023 to 17 March 2025, 806 days) and re-clears the
auction. It compares a self-bidding fleet, whose risk-averse operators derive their bids by
iterated best responses, with storage that the central auction schedules to maximize total
surplus, and every combination of the two. The German and French results of the paper rest on
licensed EPEX SPOT curves and are not part of this repository.

## Requirements

Python 3.12 and the packages in `requirements.txt`. The paper's runs used cvxpy 1.9.2 with
Gurobi 13.0.2 (selected automatically when `gurobipy` and a licence are installed); other
solvers reach the same optimum, but the iterates, and thus the stopping iteration, may differ.

## Inputs

All inputs go under `data/`, the data root of the scripts.

| Input | Source | Path |
|---|---|---|
| OMIE bids by unit (`curva_pbc_uof`), bid headers (`cab`), published prices (`marginalpdbc`) | public, downloaded by `fetch_omie.py` | `data/spain/raw/omie/` |
| OMIE unit list of 14 October 2026, with the technology of each unit | public; included | `data/spain/raw/omie/units/` |
| ENTSO-E day-ahead load, wind, and solar forecasts for Spain | ENTSO-E Transparency Platform; needs an API key in `ENTSOE_API_KEY` | fetched by `fetch_spain_drivers.py` |
| Fuel and CO2 prices and marginal costs by technology (`MC_*` columns) | driver panel of De Blauwe et al. (2027, Energy Policy 220, 115620); not included | `data/EntsoE Driver Data/germany/Dataset_germany_full_with_cet.csv` |

`omie_curves.py` rebuilds the aggregated supply and demand curves from the bids by unit,
removes the units whose complex conditions were not met, and fixes the exchanges with France
and Portugal; it writes them to `data/EPEX Spot Data/spain/` in the layout the pipeline reads.
`fetch_spain_drivers.py` writes the driver panel to
`data/EntsoE Driver Data/spain/Dataset_spain_full_with_cet.csv`. The marginal costs enter
only the account by technology (Appendix E) and the forecast information set (Appendix G.1).

## Running

    N_WORKERS=16 bash run_spain.sh            # all steps
    N_WORKERS=16 bash run_spain.sh 4 5        # selected steps

| Step | Script | Output under `results/spain/` | Paper |
|---|---|---|---|
| 1 | `fetch_omie.py`, `omie_curves.py`, `fetch_spain_drivers.py` | `0.omie_build/` | Section 3.1, Appendix A.1 |
| 2 | `load_curves_and_drivers.py` | `0_data_quality/` | sample of Appendix A.1 |
| 3 | `simplify_bidding_curves.py`, `cluster_bidding_days.py` | `1_simplified/`, `2_clustering/` | day types, Appendix B |
| 4 | `strategic_equilibrium.py` (with `derive_battery_bids.py`) | `4_battery_bids/` | bids of the self-bidding fleet, Section 2.3, Appendix C |
| 5 | `strategic_social_grid.py` (with `central_dispatch.py`, `reclear_core.py`) | `8_sensitivities/strategic_social_grid/` | Sections 3.2-3.4, Appendix G |
| 6 | `dispatch_cells.py` (with `information_sets.py`) | `8_sensitivities/dispatch_cells/` | Appendix G.1 |
| 7 | `analyze_grid_results.py`, `spain_technology_account.py` | `.../{out_tag}/paper_tables/` | tables of Section 3, Appendices C, E, G |

Step 4 is the expensive one: one run per capacity (2, 4, 6, 8 GW) and day type, from minutes
to about a day each, stopping when the price forecasts change by less than 0.01 EUR/MWh.
On a cluster, submit the runs of step 4 as independent jobs. Run tags encode the settings:
`eq_{S}gw_a95_l10_d2h_u100_t001` is a fleet of S GW with CVaR level 0.95, CVaR weight 0.1,
two-hour storage, and units of 100 MW; `u50`/`u250`, `d1h`, `l00`-`l30`, `cyc5`/`cyc10`
(cycling cost in EUR/MWh, set through `CYCLING_COST_EUR_MWH`), and `eqhom` (identical units)
are the sensitivities of Appendix G. Model parameters not set on the command line are in
`config/config.default.yaml`.

## Licence

MIT, see `LICENSE`.
