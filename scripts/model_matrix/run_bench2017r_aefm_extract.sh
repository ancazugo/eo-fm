#!/usr/bin/env bash
# AlphaEarth check (RESULTS.md, "Pre-registration: AlphaEarth from the current mosaic",
# 2026-12-24, the author's decision): extract the 2017 So2Sat patches and the valid city grid
# tiles from the streamed mosaic (registry key aef_mosaic, output name AEF_Mosaic), the product
# that replaced the deleted source.coop tiles (alpha_earth_coop / AlphaEarthCoop).
#
# Each part is marked ready for the replication queue (run_bench2017_replicate.sh skips the
# mosaic jobs until its marker exists) only if it passes two checks against the old copy:
# at least 99% as many files, and on a sample the same array shapes with at least 99% of
# pixels finite.
#
# Usage: bash scripts/model_matrix/run_bench2017r_aefm_extract.sh     (WORKERS=32 by default)
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0
D=${DATA_DIR:-/maps/acz25/phd-thesis-data}
S=$D/input/So2Sat-LCZ42/v4
CACHE=$D/input/Google/AlphaEarth/aef_mosaic_cache
Q=/scratch/acz25/eo_fm/output/bench2017r_queue
W=${WORKERS:-32}
mkdir -p "$CACHE" "$Q"

sample_check () {   # $1 glob of new files  -> exit 0 if shapes match the old copy and pixels are finite
  python - "$1" <<'PY'
import glob, random, sys
import numpy as np
files = glob.glob(sys.argv[1], recursive=True)
random.Random(0).shuffle(files)
bad_shape = n = 0
finite = []
for f in files[:300]:
    a = np.load(f)
    old = f.replace("AEF_Mosaic", "AlphaEarthCoop")
    try:
        if np.load(old, mmap_mode="r").shape != a.shape:
            bad_shape += 1
    except FileNotFoundError:
        pass
    finite.append(np.isfinite(a).all(axis=0).mean())
    n += 1
frac = float(np.mean(finite)) if n else 0.0
print(f"sample of {n}: {bad_shape} shape mismatches against the old copy, {frac:.4f} of pixels finite")
sys.exit(0 if n and bad_shape == 0 and frac >= 0.99 else 1)
PY
}

echo "=== $(date -Is) patches ==="
python src/extract_so2sat_embeddings.py --so2sat-dir "$S" --embedding-dir "$CACHE" \
  --embedding-name aef_mosaic --output-name AEF_Mosaic --year 2017 \
  --workers "$W" --skip-existing || { echo "=== patch extraction failed ==="; exit 1; }
ok=1
for sp in training validation testing; do
  new=$(ls -U "$S/$sp/AEF_Mosaic/2017" | wc -l); old=$(ls -U "$S/$sp/AlphaEarthCoop/2017" | wc -l)
  echo "$sp: mosaic $new files, old copy $old"
  (( new * 100 >= old * 99 )) || ok=0
done
sample_check "$S/testing/AEF_Mosaic/2017/*.npy" || ok=0
if (( ok )); then date -Is > "$Q/ready_aefm_cls"; echo "=== $(date -Is) patches marked ready ==="
else echo "=== $(date -Is) patches NOT marked ready (counts or sample check) ==="; fi

echo "=== $(date -Is) grids ==="
python src/extract_grid_embeddings.py --cities-dir "$S/cities" --embedding-dir "$CACHE" \
  --embedding-name aef_mosaic --output-name AEF_Mosaic --year 2017 --only-valid \
  --workers "$W" --skip-existing || { echo "=== grid extraction failed ==="; exit 1; }
new=$(find "$S"/cities/*/AEF_Mosaic/2017 -name '*.npy' | wc -l)
old=$(find "$S"/cities/*/AlphaEarthCoop/2017 -name '*.npy' | wc -l)
echo "grids: mosaic $new files, old copy $old"
ok=1; (( new * 100 >= old * 99 )) || ok=0
sample_check "$S/cities/*/AEF_Mosaic/2017/*/*.npy" || ok=0
if (( ok )); then date -Is > "$Q/ready_aefm_seg"; echo "=== $(date -Is) grids marked ready ==="
else echo "=== $(date -Is) grids NOT marked ready (counts or sample check) ==="; fi
echo "=== $(date -Is) done ==="
