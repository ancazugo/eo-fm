#!/usr/bin/env bash
# PLAN-multitemporal S2.3, round 2: the rungs again on the rules tightened at GATE S2.1
# (user decision 2026-10-31): R1 + embedding veto at p95, R2 on LCZ 1-8, R3 park/cemetery/
# aerodrome only. No download: the tightened set is a subset of the fetched ext windows.
#   data   stability_v2 -> veto -> labels_ext_v2 -> label_index_ext_v2
#   runs   R4 v2, R4b v2 at lambda 0.1 and 0.03 (0.3 cost test A 0.067), 3 seeds each
#   then   ensembles, flip rate on the same OSM-stable val/test units as round 1, report
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export NUMPY_MADVISE_HUGEPAGE=0
MT=$DATA_DIR/output/lcz_multitemporal
OUT=$MT/seg_runs
ST=$MT/labels/stability_v2.parquet
IDX=$MT/label_index_ext_v2
R2="--family unet --preset small --sources so2sat wudapt --source-mix 0.45 0.55 --lr 1e-3 --class-weight-power 0"

if [ ! -f "$IDX/train/anchors.parquet" ]; then
  python src/osm_history.py stability --out "$ST" --workers 24 || exit 1
  python src/stability_veto.py --stability "$ST" --workers 24 || exit 1
  python src/build_extended_labels.py --stability "$ST" --out "$MT/labels_ext_v2" --workers 32 || exit 1
  python src/datasets/multisource_seg.py build-index-ext --ext-labels-root "$MT/labels_ext_v2" \
    --out "$IDX" --workers 32 || exit 1
fi

run() {   # run <name> <args...>
  local name=$1; shift
  if [ -f "$OUT/$name/metrics.json" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $(date -Is) start $name"
  python src/train_multisource_seg.py --output-dir "$OUT" --run-name "$name" "$@"
  echo "== $(date -Is) end $name rc=$?"
}
for s in 0 1 2; do run "s23v2-r4-unet-small-s$s" $R2 --index-dir "$IDX" --seed "$s"; done
for lam in 0.1 0.03; do
  for s in 0 1 2; do run "s23v2-r4b$lam-unet-small-s$s" $R2 --index-dir "$IDX" --consistency-lambda "$lam" --seed "$s"; done
done

for rung in r4 r4b0.1 r4b0.03; do
  [ -f "$OUT/s23v2-$rung-ens3/metrics.json" ] || python src/train_multisource_seg.py --output-dir "$OUT" \
    --run-name "s23v2-$rung-ens3" --ensemble "$OUT"/s23v2-$rung-unet-small-s{0,1,2}
  d=diagnostics/multitemporal_s23/flips_v2_$rung
  [ -f "$d/report.md" ] || python src/diagnostics/s22_drift.py --runs "$OUT"/s23v2-$rung-unet-small-s{0,1,2} \
    --splits val test_B test_A --mitigations none --per-region 400 --out "$d"
done
python src/diagnostics/s23_report.py
echo "== S2.3 v2 done"
