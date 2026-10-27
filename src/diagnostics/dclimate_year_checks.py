"""PLAN-multitemporal S1.0.5 / S1.0.6 -- year samples and the coarse drift readout.

``samples``  writes two small patch gpkgs for ``extract_so2sat_embeddings.py
             --patches-file`` (so only these patches are downloaded for the
             non-label years):
               * ``basis_sample.gpkg``  -- N training patches, stratified by city
                 (2017/2018 come from the label windows; 2021/2024 are extracted);
               * ``g_sample.gpkg``     -- up to K LCZ-G (water) patches per city,
                 for the drift curve over every year.
``drift``    per year: cosine and L2 distance of each G patch to its own 2017
             embedding (valid pixels in both years), and the L2-norm
             distribution. Writes ``g_drift.csv`` and ``g_drift.md``.

Example::

    python src/diagnostics/dclimate_year_checks.py samples --out-dir diagnostics/dclimate
    python src/diagnostics/dclimate_year_checks.py drift --out-dir diagnostics/dclimate
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
SUBDIR = "GeoTessera_v1.1_dClimate"
YEARS = list(range(2017, 2026))


def city_of_patches(cities_dir: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in cities_dir.iterdir() if p.is_dir()):
        f = d / f"patches_reference_{d.name}_split.gpkg"
        if f.exists():
            g = pd.DataFrame(gpd.read_file(f, columns=["patch_id", "dataset", "LCZ_class"], ignore_geometry=True))
            rows.append(g.assign(city=d.name))
    return pd.concat(rows, ignore_index=True)


def cmd_samples(args) -> None:
    so2sat = args.so2sat_dir
    geo = gpd.read_file(so2sat / "patches_reference_rxr.gpkg")
    meta = city_of_patches(so2sat / "cities")
    g = geo.merge(meta[["patch_id", "dataset", "city"]], on=["patch_id", "dataset"], how="inner")

    train = g[g.dataset == "training"]
    per_city = max(1, args.n_basis // train.city.nunique())
    basis = train.sample(frac=1.0, random_state=args.seed).groupby("city").head(per_city)
    basis = basis.sample(min(len(basis), args.n_basis), random_state=args.seed)
    water = g[g.LCZ_class == 17]
    gs = water.sample(frac=1.0, random_state=args.seed).groupby("city").head(args.g_per_city)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in (("basis_sample", basis), ("g_sample", gs)):
        gpd.GeoDataFrame(df[["patch_id", "dataset", "LCZ_class", "city", "geometry"]], crs=geo.crs).to_file(
            args.out_dir / f"{name}.gpkg", driver="GPKG")
        logger.info(f"{name}: {len(df):,} patches over {df.city.nunique()} cities "
                    f"({df.dataset.value_counts().to_dict()})")


def _load(so2sat: Path, dataset: str, year: int, pid: str) -> np.ndarray | None:
    p = so2sat / dataset / SUBDIR / str(year) / f"patch_{pid}.npy"
    return np.load(p).astype(np.float32) if p.exists() else None


def cmd_drift(args) -> None:
    so2sat = args.so2sat_dir
    gs = gpd.read_file(args.out_dir / "g_sample.gpkg", ignore_geometry=True)
    rows = []
    for r in gs.itertuples(index=False):
        base = _load(so2sat, r.dataset, 2017, r.patch_id)
        if base is None:
            continue
        b = base.reshape(base.shape[0], -1)
        bv = np.isfinite(b).all(0) & (b != 0).any(0)
        for year in YEARS:
            a = _load(so2sat, r.dataset, year, r.patch_id)
            if a is None or a.shape != base.shape:
                continue
            a = a.reshape(a.shape[0], -1)
            av = np.isfinite(a).all(0) & (a != 0).any(0)
            m = av & bv
            rec = {"city": r.city, "dataset": r.dataset, "patch_id": r.patch_id, "year": year,
                   "valid_frac": float(av.mean()), "n_both": int(m.sum())}
            if av.any():
                rec["norm_median"] = float(np.median(np.linalg.norm(a[:, av], axis=0)))
            if m.any():
                x, y = a[:, m], b[:, m]
                cos = (x * y).sum(0) / np.maximum(np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0), 1e-12)
                rec["cos_dist"] = float(np.median(1.0 - cos))
                rec["l2_dist"] = float(np.median(np.linalg.norm(x - y, axis=0)))
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "g_drift.csv", index=False)
    q = lambda s: f"{s.quantile(0.1):.3f} / {s.median():.3f} / {s.quantile(0.9):.3f}"  # noqa: E731
    tab = df.groupby("year").agg(
        patches=("patch_id", "size"), cities=("city", "nunique"),
        valid=("valid_frac", "mean"),
        cos_dist=("cos_dist", q), l2_dist=("l2_dist", q), norm=("norm_median", q))
    md = ["### S1.0.6 -- LCZ G drift against 2017 (downloaded v1.1, So2Sat G patches)", "",
          "Per patch: median over pixels valid in both years; columns give p10 / median / p90 across patches.", "",
          tab.to_markdown(), ""]
    (args.out_dir / "g_drift.md").write_text("\n".join(md))
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["samples", "drift"])
    ap.add_argument("--so2sat-dir", type=Path, default=DATA_DIR / "input/So2Sat-LCZ42/v4")
    ap.add_argument("--out-dir", type=Path, default=Path("diagnostics/dclimate"))
    ap.add_argument("--n-basis", type=int, default=2000)
    ap.add_argument("--g-per-city", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"samples": cmd_samples, "drift": cmd_drift}[args.cmd](args)


if __name__ == "__main__":
    main()
