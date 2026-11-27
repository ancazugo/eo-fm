#!/usr/bin/env bash
# PLAN-multitemporal S1.5: single-year maps of the stage-1 recipe (R2, 3-seed ensemble,
# temperature from s14-r2-ens3-calib/temperature.json), for GATE S1:
#   * in So2Sat: 5 culture-10 test cities (one per continent) at 2018 (test A's year) and 2024,
#     over the extent of each city's testing patches
#   * outside So2Sat: per region, the urban test-B AOI (not rural:*) with most test-B polygons, 2024
# A few representative cities, not every AOI (user, 2026-10-28: full 2024 mapping on hold).
# Pooling and resolution come from the S1.5.1 bake-off (RES / AGG below). A map whose
# GeoTIFF exists is skipped. Usage: RES=100 AGG=soft bash scripts/multitemporal/run_multitemporal_s15.sh
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export NUMPY_MADVISE_HUGEPAGE=0

RES=${RES:-100}
AGG=${AGG:-soft}
RUNS=$DATA_DIR/output/lcz_multitemporal/seg_runs
OUT=${OUT:-$DATA_DIR/output/lcz_multitemporal/maps/stage1}
T=$(python -c "import json; print(json.load(open('$RUNS/s14-r2-ens3-calib/temperature.json'))['temperature'])")
mkdir -p "$OUT"
echo "== maps at ${RES} m, aggregate ${AGG}, temperature ${T}"

python - "$OUT/map_list.tsv" <<'PY'
import sys
import geopandas as gpd
import pandas as pd

fp = gpd.read_parquet("/maps/acz25/phd-thesis-data/input/GeoTessera/v1.1-dclimate_windows/footprints.parquet").to_crs(4326)
aoi = pd.read_parquet("data/global_split_design/aoi_table.parquet", columns=["aoi", "region"])
rows = []
ta = fp[(fp.source == "so2sat") & fp.label_key.str.startswith("testing/")]
for city in ["Nairobi", "Munich", "Mumbai", "Jakarta", "Santiago"]:
    g = ta[ta.aoi == f"so2sat:{city}"]
    for year in (2018, 2024):
        rows.append((city, year, *g.total_bounds))
tb = fp[(fp.source == "wudapt") & (fp.split == "test_B") & ~fp.aoi.str.startswith("rural:")].merge(aoi, on="aoi")
top = tb.groupby(["region", "aoi"]).size().rename("n").reset_index().sort_values(["region", "n"], ascending=[True, False])
for a in top.groupby("region").head(1).aoi:
    rows.append((a, 2024, *tb[tb.aoi == a].total_bounds))
pad = 0.01                                          # ~1 km of context around the labelled extent
with open(sys.argv[1], "w") as f:
    for name, year, w, s, e, n in rows:
        f.write(f"{name}\t{year}\t{w - pad:.5f},{s - pad:.5f},{e + pad:.5f},{n + pad:.5f}\n")
print(f"{len(rows)} maps listed")
PY

while IFS=$'\t' read -r name year bbox; do
  stem="$OUT/${name//[:\/]/_}_${year}"
  if [ -f "${stem}.tif" ]; then echo "== skip $name $year"; continue; fi
  echo "== $(date -Is) map $name $year"
  python src/infer_roi.py --seed-runs "$RUNS"/s13b-r2-unet-small-s{0,1,2} --temperature "$T" \
    --embedding-name tesserav1.1_dclimate --embedding-dir "$DATA_DIR/input/GeoTessera/v1.1-dclimate_cache" \
    --year "$year" --bbox="$bbox" --city-name "$name $year" --output "${stem}.tif" \
    --target-res "$RES" --aggregate "$AGG" --save-probs --save-confidence --batch-size 16
  echo "== $(date -Is) end $name $year rc=$?"
done < "$OUT/map_list.tsv"
echo "== S1.5 maps done"
