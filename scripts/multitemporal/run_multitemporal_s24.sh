#!/usr/bin/env bash
# PLAN-multitemporal S2.4: yearly maps 2018-2025 of the GATE S2.4 set and their HMM smoothing.
#   AOIs: the S1.5 representative set (5 culture-10 test cities + the largest urban test-B AOI
#   per region); the full ~1,250-AOI mapping stays on hold (user, 2026-10-28).
#   MODEL=r2|r4b picks the seed ensemble (with its own temperature; r2 = GATE S2.4 decision).
#   infer_roi writes the per-year model output as <stem>_<year>_raw*; temporal_maps.py then
#   writes the smoothed <stem>_<year>_hmm* (STAY, MOVES and MIN_CHANGE_HA: the growth setting
#   of the second S2.4 map check; FINE=1 also smooths the 10 m maps). The smoothing step only
#   reads the saved probabilities, so it can be re-run with other settings in seconds.
#   AOI_LIST=<tsv> (name, bbox[, note]) maps other AOIs into the same folder instead, leaving
#   aoi_list.tsv (the GATE S2.4 set that s24_maps.py scores) alone: the S2.5 change-sample extras.
# A map whose raw GeoTIFF exists is skipped. Usage: MODEL=r4b FINE=0 bash scripts/multitemporal/run_multitemporal_s24.sh
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export NUMPY_MADVISE_HUGEPAGE=0
MODEL=${MODEL:-r2}
STAY=${STAY:-0.6}
MOVES=${MOVES:-growth}
MIN_CHANGE_HA=${MIN_CHANGE_HA:-9}
FINE=${FINE:-1}
RUNS=$DATA_DIR/output/lcz_multitemporal/seg_runs
case $MODEL in
  r2)  SEEDS="$RUNS/s13b-r2-unet-small-s0 $RUNS/s13b-r2-unet-small-s1 $RUNS/s13b-r2-unet-small-s2"; CAL=s14-r2-ens3-calib ;;
  r4b) SEEDS="$RUNS/s23v2-r4b0.1-unet-small-s0 $RUNS/s23v2-r4b0.1-unet-small-s1 $RUNS/s23v2-r4b0.1-unet-small-s2"; CAL=s23v2-r4b0.1-ens3-calib ;;
  *) echo "MODEL must be r2 or r4b"; exit 1 ;;
esac
T=$(python -c "import json; print(json.load(open('$RUNS/$CAL/temperature.json'))['temperature'])")
OUT=$DATA_DIR/output/lcz_multitemporal/maps/stage2/$MODEL
mkdir -p "$OUT"
LIST=${AOI_LIST:-$OUT/aoi_list.tsv}
[ -n "${AOI_LIST:-}" ] || cut -f1,3 $DATA_DIR/output/lcz_multitemporal/maps/stage1_halo/map_list.tsv | sort -u > "$LIST"
echo "== $MODEL (T=$T), stay $STAY, $MOVES moves, change >= $MIN_CHANGE_HA ha, $(wc -l < "$LIST") AOIs x 2018-2025"
while IFS=$'\t' read -r name bbox _; do
  stem="$OUT/${name//[:\/]/_}"
  for year in 2018 2019 2020 2021 2022 2023 2024 2025; do
    [ -f "${stem}_${year}_raw.tif" ] && continue
    t0=$(date +%s)
    for try in 1 2 3; do                   # the store sometimes times out (HTTP body timeout)
    python src/infer_roi.py --seed-runs $SEEDS --temperature "$T" \
      --embedding-name tesserav1.1_dclimate --embedding-dir "$DATA_DIR/input/GeoTessera/v1.1-dclimate_cache" \
      --year "$year" --bbox="$bbox" --city-name "$name $year" --output "${stem}_${year}_raw.tif" \
      --target-res 100 --aggregate gaussian --save-probs --save-confidence --batch-size 16 > "${stem}_${year}.log" 2>&1
      rc=$?; [ $rc = 0 ] && break
    done
    echo "== $(date -Is) $name $year rc=$rc try=$try $(( $(date +%s) - t0 )) s"
  done
  python src/temporal_maps.py --stem "$stem" --years 2018-2025 --stay "$STAY" --moves "$MOVES" \
    --min-change-ha "$MIN_CHANGE_HA" $([ "$FINE" = 1 ] && echo --fine)
done < "$LIST"
echo "== S2.4 maps done"
