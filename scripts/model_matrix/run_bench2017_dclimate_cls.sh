#!/usr/bin/env bash
# Same-year benchmark at 2017, classification part.
#
# Pre-registered in RESULTS.md, "Pre-registration: same-year benchmark at 2017 with Tessera
# v1.1 dClimate" (2026-12-17). Tessera v1.1 (dClimate run) is trained at 2017 with the recipe
# of the stored Tessera v2 and AlphaEarth runs (scripts/model_matrix/run_tesserav2_splits_chain.sh),
# on the common patch list: members of patch_manifest_v1 with at most 25% of their pixels
# missing in the dClimate run at 2017.
#
# Steps
#   1. audit the 2017 dClimate patches (share of missing pixels per patch)
#   2. write the common manifest
#   3. train the seven Tessera v1.1 models, seed 0
#   4. train the same seven models on raw Sentinel-1/2 patches (input written by
#      src/extract_so2sat_sentinel.py, tmux window so2sat_sentinel12), same list
#   5. control C1: Tessera v2 MobileNet small retrained on the same list
#
# Scoring on the common list is a separate step: ensemble_eval.py caches per-patch
# probabilities for the three products together, and per-city scores come from those.
#
# Safe to re-run: finished steps and finished runs are skipped.

set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source ./scripts/lib/run_phase2_gpu_gate.sh
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0
export EO_FM_STATS_CACHE_DIR=${EO_FM_STATS_CACHE_DIR:-/maps/acz25/cache/channel_stats}

D=${DATA_DIR:-/maps/acz25/phd-thesis-data}
S=$D/input/So2Sat-LCZ42/v4
OUT=${OUT_ROOT:-$D/output/lcz-classification/dl}
LOGS=$OUT/_experiment_logs
mkdir -p "$LOGS" "$EO_FM_STATS_CACHE_DIR" diagnostics/dclimate

BASE=diagnostics/patch_manifest_v1.parquet
AUDIT=diagnostics/dclimate/so2sat_2017_invalid_fraction.parquet
MANIFEST=diagnostics/patch_manifest_v1_dclimate2017.parquet
[[ -f $BASE ]] || { echo "FATAL: base manifest not found at $BASE"; exit 1; }

# ── 1. audit ────────────────────────────────────────────────────────────────
# Explicit output paths on purpose: the default diagnostics/invalid_fraction.parquet is
# read by other training runs and must not be overwritten.
if [[ ! -f $AUDIT ]]; then
  echo "=== $(date -Is) audit of Tessera v1.1 dClimate 2017 patches ==="
  python src/diagnostics/nodata_population.py \
    --families tesserav1.1_dclimate --year 2017 --workers 32 \
    --output-json diagnostics/dclimate/so2sat_2017_coverage.json \
    --output-md diagnostics/dclimate/so2sat_2017_coverage.md \
    --output-parquet "$AUDIT" || { echo "FATAL: audit failed"; exit 1; }
fi
n_audit=$(python -c "import pandas as pd; print(len(pd.read_parquet('$AUDIT', columns=['patch_id'])))")
echo "=== $(date -Is) audit rows: $n_audit ==="
(( n_audit >= 400000 )) || { echo "FATAL: audit has $n_audit rows, expected about 400,673"; exit 1; }

# ── 2. common manifest ──────────────────────────────────────────────────────
if [[ ! -f $MANIFEST ]]; then
  python src/diagnostics/derive_common_manifest.py --base "$BASE" --audit "$AUDIT" \
    --family tesserav1.1_dclimate --tag tesserav1.1_dclimate_2017 --max-invalid-frac 0.25 \
    --output "$MANIFEST" | tee diagnostics/dclimate/patch_manifest_v1_dclimate2017.txt \
    || { echo "FATAL: manifest step failed"; exit 1; }
fi
n_train=$(python -c "
import pandas as pd
m = pd.read_parquet('$MANIFEST', columns=['dataset', 'in_manifest'])
print(int(m[m.dataset.astype(str) == 'training'].in_manifest.sum()))")
echo "=== $(date -Is) common list: $n_train training patches ==="
(( n_train >= 100000 )) || { echo "FATAL: only $n_train training patches in the common list"; exit 1; }

# ── 3 and 4. runs ───────────────────────────────────────────────────────────
COMMON=(
  --so2sat-dir "$S" --cities-dir "$S/cities"
  --year 2017 --patch-size 32 --num-workers 8 --batch-size 256
  --lr 5e-4 --warmup-epochs 3 --weight-decay 1e-3 --mixup-alpha 0.4
  --label-smoothing 0.1 --class-weights sqrt_inv_freq --monitor val_kappa --tta
  --max-epochs 50 --early-stopping-patience 10 --seed 0
  --patch-manifest "$MANIFEST"
  --global-split --global-gpkg "$S/patches_reference_rxr.gpkg"
  --output-dir "$OUT"
  --no-inference
)
DCLIM=(--output-name GeoTessera_v1.1_dClimate --embedding-name tesserav1.1_dclimate
       --embedding-dir "$D/input/GeoTessera/v1.1-dclimate_cache")
SEN=(--output-name Sentinel12 --embedding-name sentinel12 --embedding-dir "$S")
V2=(--output-name GeoTessera_v2 --embedding-name tesserav2
    --embedding-dir /tessera/v2/large_student)

RAN=0
run () {
  local name=$1 family=$2 preset=$3 need=$4; shift 4
  local log="$LOGS/$name.log"
  if already_complete "$log"; then
    echo "=== $(date -Is) skipping $name (already finished) ==="; return 0
  fi
  GPU_NEED_MIB=$need wait_for_gpu "$name"
  if ! have_disk "$LOGS"; then
    echo "=== $(date -Is) ABORT $name: under ${DISK_NEED_MIB} MiB free on $LOGS ==="; exit 1
  fi
  RAN=$((RAN+1))
  echo "=== $(date -Is) starting $name ($family/$preset) ==="
  python src/patch_classification.py "${COMMON[@]}" "$@" \
    --family "$family" --preset "$preset" --run-name "$name" > "$log" 2>&1
  local rc=$?
  echo "=== $(date -Is) finished $name (exit $rc) ==="
  if (( rc != 0 )); then
    tail -15 "$log"
    if (( RAN == 1 )); then
      echo "=== $(date -Is) ABORT: the first run failed, which points at the setup, not the data ==="
      exit 1
    fi
  fi
  return 0
}

LADDER=(
  "shallow_cnn  nano  2000"
  "shallow_cnn  small 2000"
  "mobilenet    nano  2500"
  "mobilenet    small 3000"
  "linear_probe nano  1500"
  "resnet       nano  3000"
  "resnet       small 4000"
)
for row in "${LADDER[@]}"; do
  read -r family preset need <<< "$row"
  run "bench2017-dclim-$family-$preset" "$family" "$preset" "$need" "${DCLIM[@]}"
done

# Raw Sentinel-1/2 baseline, only once the conversion is complete in every split.
sen_ready=1
for pair in "training 352366" "validation 24119" "testing 24188"; do
  read -r sp want <<< "$pair"
  have=$(ls -f "$S/$sp/Sentinel12/2017" 2>/dev/null | grep -c '\.npy$')
  if (( have != want )); then
    echo "=== $(date -Is) Sentinel12 $sp has $have of $want files: Sentinel runs skipped (re-run this script later) ==="
    sen_ready=0
  fi
done
if (( sen_ready )); then
  for row in "${LADDER[@]}"; do
    read -r family preset need <<< "$row"
    run "bench2017-sen12-$family-$preset" "$family" "$preset" "$need" "${SEN[@]}"
  done
fi

# Control C1: what the smaller training set costs, measured on Tessera v2.
run "bench2017-v2-commonlist-mobilenet-small" mobilenet small 3000 "${V2[@]}"

echo "=== $(date -Is) classification chain complete ==="
