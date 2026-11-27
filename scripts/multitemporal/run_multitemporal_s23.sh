#!/usr/bin/env bash
# PLAN-multitemporal S2.3: temporal training rungs on top of the stage-1 recipe (R2).
#   R4   stability-extended windows: label_index_ext (stage-1 train + ext_* windows, anchors
#        weighted 1/years so a unit keeps its mass, spread over its S2.1 valid years), 3 seeds
#   R4b  R4 + temporal-consistency loss (--consistency-lambda 0.3), 3 seeds
# then each rung's 3-seed ensemble on test A / test B, and the stable-site flip rate of
# R2 / R4 / R4b on the SAME OSM-stable val/test units (never trained on in other years).
# Keep rule (plan): as stage 1 (test A, test B), and judged on the flip rate.
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export NUMPY_MADVISE_HUGEPAGE=0
OUT=$DATA_DIR/output/lcz_multitemporal/seg_runs
IDX=$DATA_DIR/output/lcz_multitemporal/label_index_ext
R2="--family unet --preset small --sources so2sat wudapt --source-mix 0.45 0.55 --lr 1e-3 --class-weight-power 0"

run() {   # run <name> <args...>
  local name=$1; shift
  if [ -f "$OUT/$name/metrics.json" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $(date -Is) start $name"
  python src/train_multisource_seg.py --output-dir "$OUT" --run-name "$name" "$@"
  echo "== $(date -Is) end $name rc=$?"
}

for s in 0 1 2; do run "s23-r4-unet-small-s$s" $R2 --index-dir "$IDX" --seed "$s"; done
for s in 0 1 2; do run "s23-r4b-unet-small-s$s" $R2 --index-dir "$IDX" --consistency-lambda 0.3 --seed "$s"; done

for rung in r4 r4b; do
  [ -f "$OUT/s23-$rung-ens3/metrics.json" ] || python src/train_multisource_seg.py --output-dir "$OUT" \
    --run-name "s23-$rung-ens3" --ensemble "$OUT"/s23-$rung-unet-small-s{0,1,2}
done

declare -A RUNS=([r2]=s13b-r2 [r4]=s23-r4 [r4b]=s23-r4b)
for rung in r2 r4 r4b; do
  d=diagnostics/multitemporal_s23/flips_$rung
  [ -f "$d/report.md" ] && continue
  python src/diagnostics/s22_drift.py --runs "$OUT"/${RUNS[$rung]}-unet-small-s{0,1,2} \
    --splits val test_B test_A --mitigations none --per-region 400 --out "$d"
done
python src/diagnostics/s23_report.py
echo "== S2.3 done"
