#!/usr/bin/env bash
# PLAN-multitemporal S2.4: yearly maps 2018-2025 of the GATE S2.4 set and their HMM smoothing.
#   AOIs: the S1.5 representative set (5 culture-10 test cities + the largest urban test-B AOI
#   per region); the full ~1,250-AOI mapping stays on hold (user, 2026-10-28).
#   MODEL=r2|r4b picks the seed ensemble (with its own temperature); STAY the HMM stay prob,
#   CLEARING=1 also allows built -> bare (the S2.4 sweep's pick). The HMM step only reads the
#   saved probabilities, so it can be re-run with another stay in seconds.
# A map whose GeoTIFF exists is skipped. Usage: MODEL=r4b STAY=0.5 bash run_multitemporal_s24.sh
set -uo pipefail
cd "$(dirname "$0")"
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export NUMPY_MADVISE_HUGEPAGE=0
MODEL=${MODEL:-r4b}
STAY=${STAY:-0.5}
CLEARING=${CLEARING:-1}
RUNS=$DATA_DIR/output/lcz_multitemporal/seg_runs
case $MODEL in
  r2)  SEEDS="$RUNS/s13b-r2-unet-small-s0 $RUNS/s13b-r2-unet-small-s1 $RUNS/s13b-r2-unet-small-s2"; CAL=s14-r2-ens3-calib ;;
  r4b) SEEDS="$RUNS/s23v2-r4b0.1-unet-small-s0 $RUNS/s23v2-r4b0.1-unet-small-s1 $RUNS/s23v2-r4b0.1-unet-small-s2"; CAL=s23v2-r4b0.1-ens3-calib ;;
  *) echo "MODEL must be r2 or r4b"; exit 1 ;;
esac
T=$(python -c "import json; print(json.load(open('$RUNS/$CAL/temperature.json'))['temperature'])")
OUT=$DATA_DIR/output/lcz_multitemporal/maps/stage2/$MODEL
mkdir -p "$OUT"
cut -f1,3 $DATA_DIR/output/lcz_multitemporal/maps/stage1_halo/map_list.tsv | sort -u > "$OUT/aoi_list.tsv"
echo "== $MODEL (T=$T), stay $STAY clearing $CLEARING, $(wc -l < "$OUT/aoi_list.tsv") AOIs x 2018-2025"
while IFS=$'\t' read -r name bbox; do
  stem="$OUT/${name//[:\/]/_}"
  for year in 2018 2019 2020 2021 2022 2023 2024 2025; do
    [ -f "${stem}_${year}.tif" ] && continue
    t0=$(date +%s)
    for try in 1 2 3; do                   # the store sometimes times out (HTTP body timeout)
    python src/infer_roi.py --seed-runs $SEEDS --temperature "$T" \
      --embedding-name tesserav1.1_dclimate --embedding-dir "$DATA_DIR/input/GeoTessera/v1.1-dclimate_cache" \
      --year "$year" --bbox="$bbox" --city-name "$name $year" --output "${stem}_${year}.tif" \
      --target-res 100 --aggregate gaussian --save-probs --save-confidence --batch-size 16 > "${stem}_${year}.log" 2>&1
      rc=$?; [ $rc = 0 ] && break
    done
    echo "== $(date -Is) $name $year rc=$rc try=$try $(( $(date +%s) - t0 )) s"
  done
  python src/temporal_maps.py --stem "$stem" --years 2018-2025 --stay "$STAY" $([ "$CLEARING" = 1 ] && echo --clearing)
done < "$OUT/aoi_list.tsv"
echo "== S2.4 maps done"
