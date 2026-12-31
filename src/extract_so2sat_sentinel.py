"""Convert the So2Sat LCZ42 Sentinel-1/2 patches into the patch layout the pipelines read.

So2Sat ships each patch as two GeoTIFFs, ``{split}/sentinel1/sen1_patch_{id}.tif`` (8 bands)
and ``{split}/sentinel2/sen2_patch_{id}.tif`` (10 bands), 32 x 32 pixels at 10 m. The
training code reads ``{split}/{output_name}/{year}/patch_{id}.npy`` with shape (C, H, W).
This script stacks the two files into one (18, 32, 32) float32 array per patch, Sentinel-1
bands first, and writes it under ``--output-name`` (default ``Sentinel12``) and ``--year``.

Preprocessing, fixed before any run (RESULTS.md, pre-registration of the same-year benchmark):
each band is clipped to its 0.1st and 99.9th percentiles over a random sample of training
patches. Sentinel-1 bands 5-8 are extremely heavy-tailed (skewness 560-1138), so without the
clip a handful of pixels would set the per-channel standardisation that training applies
afterwards. The bounds are written to ``<so2sat-dir>/<output-name>_clip_bounds.json`` and
reused on every later call, so all splits get the same bounds.

Example:
    python src/extract_so2sat_sentinel.py --so2sat-dir ${DATA_DIR}/input/So2Sat-LCZ42/v4 \\
        --year 2017 --workers 16 --skip-existing
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from tqdm import tqdm

S1_BANDS, S2_BANDS = 8, 10
SPLITS = ("training", "validation", "testing")


def patch_ids(so2sat_dir: Path, split: str) -> list[str]:
    d = so2sat_dir / split / "sentinel2"
    ids = sorted(n[len("sen2_patch_"):-len(".tif")] for n in os.listdir(d)
                 if n.startswith("sen2_patch_") and n.endswith(".tif"))
    s1 = so2sat_dir / split / "sentinel1"
    missing = [i for i in ids if not (s1 / f"sen1_patch_{i}.tif").exists()]
    if missing:
        raise SystemExit(f"{split}: {len(missing)} Sentinel-2 patches have no Sentinel-1 file, "
                         f"e.g. {missing[:3]}")
    return ids


def read_stack(so2sat_dir: Path, split: str, pid: str) -> np.ndarray:
    with rasterio.open(so2sat_dir / split / "sentinel1" / f"sen1_patch_{pid}.tif") as r:
        s1 = r.read()
    with rasterio.open(so2sat_dir / split / "sentinel2" / f"sen2_patch_{pid}.tif") as r:
        s2 = r.read()
    if s1.shape[0] != S1_BANDS or s2.shape[0] != S2_BANDS or s1.shape[1:] != s2.shape[1:]:
        raise ValueError(f"{split}/{pid}: unexpected shapes {s1.shape} and {s2.shape}")
    return np.concatenate([s1, s2], axis=0).astype(np.float32)


def fit_bounds(so2sat_dir: Path, n: int, seed: int) -> dict:
    ids = patch_ids(so2sat_dir, "training")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ids), size=min(n, len(ids)), replace=False)
    stack = np.stack([read_stack(so2sat_dir, "training", ids[i])
                      for i in tqdm(sorted(pick), desc="clip bounds")])
    flat = stack.transpose(1, 0, 2, 3).reshape(stack.shape[1], -1)
    lo = np.percentile(flat, 0.1, axis=1)
    hi = np.percentile(flat, 99.9, axis=1)
    return {"bands": [f"S1_{i + 1}" for i in range(S1_BANDS)] + [f"S2_{i + 1}" for i in range(S2_BANDS)],
            "lo": lo.tolist(), "hi": hi.tolist(), "n_patches": int(len(pick)), "seed": seed,
            "rule": "clip each band to its 0.1st and 99.9th percentile over a random sample of training patches"}


def _convert(job: tuple) -> int:
    so2sat_dir, split, pid, out_dir, lo, hi, skip = job
    out = out_dir / f"patch_{pid}.npy"
    if skip and out.exists():
        return 0
    arr = read_stack(so2sat_dir, split, pid)
    np.clip(arr, lo[:, None, None], hi[:, None, None], out=arr)
    tmp = out.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, out)
    return 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--so2sat-dir", type=Path, required=True)
    ap.add_argument("--output-name", default="Sentinel12")
    ap.add_argument("--year", default="2017")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bound-sample", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    bounds_path = args.so2sat_dir / f"{args.output_name}_clip_bounds.json"
    if bounds_path.exists():
        bounds = json.loads(bounds_path.read_text())
    else:
        bounds = fit_bounds(args.so2sat_dir, args.bound_sample, args.seed)
        bounds_path.write_text(json.dumps(bounds, indent=2) + "\n")
    lo = np.asarray(bounds["lo"], dtype=np.float32)
    hi = np.asarray(bounds["hi"], dtype=np.float32)
    print("clip bounds:", {b: (round(float(a), 4), round(float(c), 4))
                           for b, a, c in zip(bounds["bands"], lo, hi)})

    for split in args.splits:
        ids = patch_ids(args.so2sat_dir, split)
        out_dir = args.so2sat_dir / split / args.output_name / args.year
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(args.so2sat_dir, split, pid, out_dir, lo, hi, args.skip_existing) for pid in ids]
        written = 0
        with ProcessPoolExecutor(args.workers) as ex:
            for w in tqdm(ex.map(_convert, jobs, chunksize=256), total=len(jobs), desc=split):
                written += w
        n_files = sum(1 for n in os.listdir(out_dir) if n.endswith(".npy"))
        print(f"== {split}: {len(ids)} patches, {written} written now, {n_files} files on disk")
        if n_files != len(ids):
            raise SystemExit(f"{split}: {n_files} files for {len(ids)} patches")


if __name__ == "__main__":
    main()
