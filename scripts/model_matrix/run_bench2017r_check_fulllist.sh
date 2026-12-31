#!/usr/bin/env bash
# One-off check after the replication's stop rule fired (RESULTS.md, "Pre-registration: is the
# stop-rule gap the training list or the code?", 2026-12-23): retrain Tessera v2 shallow CNN
# small, seed 0, with today's code and the replication recipe, on the saved model's training
# list (patch_manifest_v1) instead of list L, and score it on population own_L beside the saved
# model and the replication run. Output: diagnostics/bench2017r_check/.
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source ./scripts/lib/run_phase2_gpu_gate.sh
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0
export EO_FM_STATS_CACHE_DIR=${EO_FM_STATS_CACHE_DIR:-/maps/acz25/cache/channel_stats}

D=${DATA_DIR:-/maps/acz25/phd-thesis-data}
S=$D/input/So2Sat-LCZ42/v4
CLS=$D/output/lcz-classification/dl
SC=/scratch/acz25/eo_fm/output
RS=$SC/bench2017_rescore
RSR=$SC/bench2017r_rescore
NAME=bench2017r-check-v2-shallow_cnn-small-v1list-s0
CK=$CLS/$NAME/shallow_cnn_small_GeoTessera_v2_global-best.pt
mkdir -p "$CLS/_experiment_logs" "$RSR/_logs"

GPU_NEED_MIB=2000 wait_for_gpu "$NAME"
echo "=== $(date -Is) training $NAME ==="
python src/patch_classification.py \
  --so2sat-dir "$S" --cities-dir "$S/cities" \
  --year 2017 --patch-size 32 --num-workers 8 --batch-size 256 \
  --lr 5e-4 --warmup-epochs 3 --weight-decay 1e-3 --mixup-alpha 0.4 \
  --label-smoothing 0.1 --class-weights sqrt_inv_freq --monitor val_kappa --tta \
  --max-epochs 50 --early-stopping-patience 10 \
  --patch-manifest diagnostics/patch_manifest_v1.parquet \
  --global-split --global-gpkg "$S/patches_reference_rxr.gpkg" \
  --output-dir "$CLS" --no-inference \
  --output-name GeoTessera_v2 --embedding-name tesserav2 --embedding-dir /tessera/v2/large_student \
  --family shallow_cnn --preset small --seed 0 --run-name "$NAME" \
  > "$CLS/_experiment_logs/$NAME.log" 2>&1 || { tail -15 "$CLS/_experiment_logs/$NAME.log"; exit 1; }

echo "=== $(date -Is) scoring pass ==="
python src/ensemble_eval.py --so2sat-dir "$S" --year 2017 \
  --global-gpkg "$S/patches_reference_rxr.gpkg" --split test --tta \
  --batch-size 512 --num-workers 8 --output-dir "$RSR/$NAME" \
  --model "GeoTessera_v2,tesserav2,$CK,shallow_cnn,small" \
  > "$RSR/_logs/$NAME.log" 2>&1 || { tail -15 "$RSR/_logs/$NAME.log"; exit 1; }

echo "=== $(date -Is) scoring on own_L ==="
python -W ignore src/diagnostics/bench2017_score.py \
  --run "Tessera v2, saved|classification|shallow_cnn-small|$RS/tesserav2/ensemble_7models_test/probs.npz|shallow_cnn-small-GeoTessera_v2" \
  --run "Tessera v2, replication on L|classification|shallow_cnn-small|$RSR/bench2017r-v2-shallow_cnn-small-s0/ensemble_1models_test/probs.npz|shallow_cnn-small-GeoTessera_v2" \
  --run "Tessera v2, check on v1 list|classification|shallow_cnn-small|$RSR/$NAME/ensemble_1models_test/probs.npz|shallow_cnn-small-GeoTessera_v2" \
  --base-manifest diagnostics/patch_manifest_v1.parquet \
  --common-manifest diagnostics/patch_manifest_v1_dclimate2017.parquet \
  --output-dir diagnostics/bench2017r_check
python - <<'PY'
import pandas as pd
d = pd.read_csv("diagnostics/bench2017r_check/bench2017_scores.csv")
print(d[d.population == "own_L"][["product", "arch", "kappa", "n"]].to_string(index=False))
PY
echo "=== $(date -Is) done ==="
