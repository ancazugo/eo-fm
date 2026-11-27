#!/usr/bin/env bash
# PLAN-multitemporal S1.4 (docs/multitemporal_stage1_gates.md, "S1.4 - evaluation: pre-registration"):
#   1. the stage-1 recipe (R2) as a 3-seed softmax ensemble, scored like a single run
#   2. LORO: R2 recipe, seed 0, one run per region with >= 17 test-B AOIs
#   3. LOKO: R2 recipe, seed 0, one run per Koppen main group A-D
# A run whose metrics.json exists is skipped, so the chain resumes where it stopped.
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export NUMPY_MADVISE_HUGEPAGE=0

OUT=${OUT:-$DATA_DIR/output/lcz_multitemporal/seg_runs}
R2="--family unet --preset small --sources so2sat wudapt --source-mix 0.45 0.55 --lr 1e-3 --class-weight-power 0"

run() {   # run <name> <args...>
  local name=$1; shift
  if [ -f "$OUT/$name/metrics.json" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $(date -Is) start $name"
  python src/train_multisource_seg.py --output-dir "$OUT" --run-name "$name" "$@"
  echo "== $(date -Is) end $name rc=$?"
}

# 1. ensemble
run s14-r2-ens3 --ensemble "$OUT"/s13b-r2-unet-small-s{0,1,2}

# 2. LORO
for r in Africa America-North America-South Asia-East Asia-South Asia-Southeast Asia-West Europe; do
  run "s14-loro-${r}-unet-small-s0" $R2 --holdout-region "$r" --seed 0
done

# 3. LOKO
for k in A B C D; do
  run "s14-loko-${k}-unet-small-s0" $R2 --holdout-koppen "$k" --seed 0
done
echo "== S1.4 chain done"
