"""S1.4 comparator: the dClimate patch classifier scored on the WUDAPT polygons of a split.

PLAN-multitemporal GATE S1, criterion 1: the segmentation recipe's test-B mean city
kappa against the v1.1 patch classifier's *on the same polygons*. For every polygon
footprint of ``--split`` (test B by default), 33 x 33 px patches are cut at the pole
of inaccessibility plus up to ``--points``-1 random interior points, from the label
window of the polygon's own (clipped) label year, and scored through the classifier's
exact training input path with dihedral TTA (``score_wudapt_teacher.Teacher``). The
polygon prediction is the argmax of the mean probability over its usable patches
(>= 50% valid pixels); a polygon without one is unscored (pred 0).

Each checkpoint is one seed. Writes, per seed and for the seed-mean ensemble, a
``<out-dir>/<name>-s<k>/<split>_units.parquet`` (+ ``_cities.csv``, ``metrics.json``)
in the segmentation runs' unit format (``pid, aoi, year, y, pred, p01..p17``), so the
S1.4 report treats both models alike.

Example::

    python src/diagnostics/patch_clf_on_polygons.py \\
        --checkpoints ${DATA_DIR}/output/lcz-classification/dl/dclimate2018-v1.1-mobilenet-small-s{0,1,2}/*-best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from score_wudapt_teacher import Teacher, iter_patches  # noqa: E402
from training.polygon_eval import score_units  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
N_LCZ = 17


def polygon_units(pids: np.ndarray, probs: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Mean probability per polygon over its patches -> one unit row per polygon of ``meta``
    (``pid, aoi, year, y``); polygons with no scored patch get pred 0 and zero probabilities."""
    p = pd.DataFrame(probs, columns=[f"p{c + 1:02d}" for c in range(N_LCZ)]).assign(pid=pids)
    mean = p.groupby("pid").mean()
    out = meta.merge(mean, left_on="pid", right_index=True, how="left")
    pc = [f"p{c + 1:02d}" for c in range(N_LCZ)]
    scored = out[pc[0]].notna()
    out[pc] = out[pc].fillna(0.0)
    out["pred"] = np.where(scored, out[pc].to_numpy().argmax(1) + 1, 0)
    out["n_patches"] = out.pid.map(pd.Series(pids).value_counts()).fillna(0).astype(int)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True, help="one per seed")
    ap.add_argument("--family", default="mobilenet")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--patch-size", type=int, default=32)
    ap.add_argument("--embedding-name", default="tesserav1.1_dclimate")
    ap.add_argument("--windows-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    ap.add_argument("--split", default="test_B")
    ap.add_argument("--points", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--min-city-n", type=int, default=10)
    ap.add_argument("--name", default="s14-patchclf")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "output/lcz_multitemporal/seg_runs")
    args = ap.parse_args()

    fp = gpd.read_parquet(args.windows_root / "footprints.parquet")
    fp = fp[(fp.source == "wudapt") & (fp.split == args.split)]
    meta = (fp.drop_duplicates("pid")[["pid", "aoi", "year", "class"]]
            .rename(columns={"class": "y"}).astype({"y": int}).reset_index(drop=True))
    win = pd.read_parquet(args.windows_root / "windows.parquet")
    teachers = [Teacher(SimpleNamespace(teacher_checkpoint=c, family=args.family, preset=args.preset,
                                        patch_size=args.patch_size, embedding_name=args.embedding_name))
                for c in args.checkpoints]
    cls = meta.set_index("pid")["y"]
    pids_all, probs_all = [], [[] for _ in teachers]
    for arrays, keys, pids in iter_patches(fp, win, args.windows_root, args.points, args.seed, args.chunk):
        labels = cls.loc[pids].to_numpy() - 1
        for k, t in enumerate(teachers):
            probs_all[k].append(t.predict(keys, arrays, labels))
        pids_all.append(pids)
        logger.info(f"  scored {sum(len(x) for x in pids_all):,} patches")
    pids = np.concatenate(pids_all)
    seed_probs = [np.concatenate(p) for p in probs_all]

    runs = {f"{args.name}-s{k}": p for k, p in enumerate(seed_probs)}
    runs[f"{args.name}-ens{len(seed_probs)}"] = np.mean(seed_probs, axis=0)
    for name, probs in runs.items():
        df = polygon_units(pids, probs, meta)
        m, cities = score_units(df, args.split, args.min_city_n)
        d = args.out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / f"{args.split}_units.parquet", index=False)
        cities.to_csv(d / f"{args.split}_cities.csv", index=False)
        old = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        (d / "metrics.json").write_text(json.dumps({**old, **m, "checkpoints": [str(c) for c in args.checkpoints],
                                                    "points": args.points}, indent=2))
        logger.info(f"{name}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()
                                          if k.endswith(("_kappa", "_kappa_w", "city_kappa"))))
        logger.info(f"{name}: {int((df.pred == 0).sum()):,} of {len(df):,} polygons unscored (no usable patch)")


if __name__ == "__main__":
    main()
