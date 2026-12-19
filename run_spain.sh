#!/usr/bin/env bash
# Spanish results of the paper, from the raw OMIE files to the result tables.
# Every step writes to results/spain/; inputs are expected under data/ (see README.md).
# The steps are sequential here; on a cluster, the runs of step 4 are independent
# jobs (one per capacity and day type) and take from minutes to about a day each.
#
#   N_WORKERS=16 bash run_spain.sh [step ...]      e.g.  bash run_spain.sh 4 5
set -euo pipefail
cd "$(dirname "$0")"
W="${N_WORKERS:-8}"
STEPS="${*:-1 2 3 4 5 6 7}"
CAPS="2 4 6 8"
K5="1 2 3 4 5"

eq() {   # bids of the self-bidding fleet; $1 GW, $2 day type, $3 tag, $4 K, rest: extra options
    local gw="$1" c="$2" tag="$3" k="$4"; shift 4
    python3 strategic_equilibrium.py --bidding-zone spain --zone ES --data-root data \
        --config config/config.default.yaml --n-clusters "$k" --cluster "$c" \
        --fleet-capacity-gw "$gw" --unit-mw 100 --duration-h 2 --sigma-list 0.1 0.2 0.3 0.4 0.5 \
        --lambda 0.1 --alpha 0.95 --n-iter 10000 --tol 0.01 --slope-cap 0.67 --gamma-min 0.0005 \
        --volume-per-day --max-hours 70 --n-workers "$W" --run-tag "$tag" "$@"
}
combine() {   # evaluation of each combination of self-bidding (S) and centrally scheduled (Q) capacity
    local template="$1" s_grid="$2" q_grid="$3" max_total="$4" out_tag="$5" k="${6:-5}"
    python3 strategic_social_grid.py --bidding-zone spain --zone ES --data-root data \
        --config config/config.default.yaml --n-clusters "$k" --run-tag-template "$template" \
        --strategic-grid-gw $s_grid --central-grid-gw $q_grid --max-total-gw "$max_total" \
        --n-segments 40 --n-pass 2 --max-days-per-cluster 0 --n-workers "$W" --out-tag "$out_tag"
}

for step in $STEPS; do case "$step" in
1)  # OMIE bids by unit -> aggregated curves in EPEX layout; driver panel
    python3 fetch_omie.py --families curva_pbc_uof cab marginalpdbc --start 2023-01 --end 2025-03
    python3 omie_curves.py build --start 2023-01-01 --end 2025-03-17 --n-workers "$W" \
        --out-dir results/spain/0.omie_build
    python3 fetch_spain_drivers.py --start 2023-01-01 --end 2025-03-18 ;;
2)  # stage 0: sample of 806 days, re-clearing check against the published price
    python3 load_curves_and_drivers.py --zone ES --bidding-zone spain --years 2023 2024 2025 \
        --data-root data --gate-sample 20 --gate-tol 1.0 --seed 0 --hour-filter all \
        --start-date 2023-01-01 --end-date 2025-03-17 --hard-rerun ;;
3)  # stages 1-2: simplified curves and day types (K = 5; K = 4 for Appendix G)
    python3 simplify_bidding_curves.py --zone ES --bidding-zone spain --years 2023 2024 2025 \
        --n-steps 100 --gmm-components 2 --data-root data --seed 0 --hard-rerun
    for k in 5 4; do
        python3 cluster_bidding_days.py --bidding-zone spain --n-clusters "$k" --k-grid 3 4 5 6 7 8 9 10 \
            --linkage-method medoid --cut-criterion maxclust --hard-rerun
    done ;;
4)  # bids of the self-bidding fleet, main results and sensitivities
    for g in $CAPS; do
        for c in $K5; do
            eq "$g" "$c" "eq_${g}gw_a95_l10_d2h_u100_t001" 5                                   # main results
            eq "$g" "$c" "eq_${g}gw_a95_l10_d2h_u50_t001" 5 --unit-mw 50                       # unit power and energy
            eq "$g" "$c" "eq_${g}gw_a95_l10_d2h_u250_t001" 5 --unit-mw 250
            eq "$g" "$c" "eq_${g}gw_a95_l10_d1h_u100_t001" 5 --duration-h 1                    # duration
            for l in 00 05 20 30; do                                                           # risk aversion
                eq "$g" "$c" "eq_${g}gw_a95_l${l}_d2h_u100_t001" 5 --lambda "$((10#$l))e-2"
            done
        done
        for c in 1 2 3 4; do eq "$g" "$c" "eq_${g}gw_a95_l10_d2h_u100_t001" 4; done             # K = 4
    done
    for c in $K5; do
        eq 6 "$c" eqhom_6gw_a95_l00_d2h_u100_t001 5 --lambda 0 --sigma-list 0.3                # identical units
        for cyc in 5 10; do                                                                    # cycling cost
            CYCLING_COST_EUR_MWH="$cyc" eq 6 "$c" "eq_6gw_a95_l10_d2h_u100_cyc${cyc}_t001" 5
        done
    done ;;
5)  # evaluation of each combination on all 806 member days
    combine 'eq_{gw}gw_a95_l10_d2h_u100_t001' "0 2 4 6 8" "0 2 4 6 8" 8 eq_a95_l10_d2h_u100_t001
    combine 'eq_{gw}gw_a95_l10_d2h_u50_t001'  "0 2 4 6 8" "0 2 4 6 8" 8 eq_a95_l10_d2h_u50_t001
    combine 'eq_{gw}gw_a95_l10_d2h_u250_t001' "0 2 4 6 8" "0 2 4 6 8" 8 eq_a95_l10_d2h_u250_t001
    combine 'eq_{gw}gw_a95_l10_d1h_u100_t001' "0 2 4 6 8" "0 2 4 6 8" 8 eq_a95_l10_d1h_u100_t001
    combine 'eq_{gw}gw_a95_l10_d2h_u100_t001' "0 2 4 6 8" "0 2 4 6 8" 8 eq_a95_l10_d2h_u100_k4_t001 4
    for l in 00 05 20 30; do
        combine "eq_{gw}gw_a95_l${l}_d2h_u100_t001" "2 4 6 8" 0 8 "eq_sens_l${l}_d2h_u100_2to8gw_t001"
    done
    for cyc in 5 10; do
        combine "eq_{gw}gw_a95_l10_d2h_u100_cyc${cyc}_t001" 6 0 8 "eq_a95_l10_d2h_u100_cyc${cyc}_t001"
    done
    combine 'eqhom_{gw}gw_a95_l00_d2h_u100_t001' 6 0 16 eq_check_homogeneous_l00_d2h_u100_t001 ;;
6)  # benchmark schedules by information and objective (Appendix G.1)
    python3 dispatch_cells.py --bidding-zone spain --zone ES --data-root data \
        --config config/config.default.yaml --n-clusters 5 --capacity-grid-gw 2 4 6 8 \
        --objectives planner operators monopolist --information own_day day_type forecast \
        --operator-mw 100 --duration-h 2 --degradation-cost 0 --n-neighbours 50 --fuel-weight 1 \
        --max-days-per-cluster 0 --n-workers "$W" --out-tag dur2h_u100 ;;
7)  # result tables (paper_tables/) and the account by technology (Appendix E)
    G=results/spain/8_sensitivities/strategic_social_grid
    for t in $(ls "$G" | grep '_t001$'); do
        python3 analyze_grid_results.py --bidding-zone spain --out-tag "$t"
    done
    python3 spain_technology_account.py --eval-dir "$G/eq_a95_l10_d2h_u100_t001" --n-workers "$W" ;;
*)  echo "unknown step $step" >&2; exit 1 ;;
esac; done
