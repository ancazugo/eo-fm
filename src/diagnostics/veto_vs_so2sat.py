"""Does the E3 teacher veto catch WUDAPT label errors? A check against So2Sat val.

The veto drops ~65% of WUDAPT LCZ 7 / 15 training polygons under either tau
(``score_wudapt_teacher.py``). That is either label noise (good to drop) or a
So2Sat-vs-WUDAPT difference in what those classes look like (bad to drop). This
separates the two where an independent label exists: every filtered WUDAPT
polygon (core) that overlaps So2Sat **validation** patches -- the val half of the
culture-10 cities, which the teacher never trained on and which already set tau.

For each such polygon:

* ``agree_frac`` -- the share of the overlap where So2Sat's class equals
  WUDAPT's; ``agrees`` = ``agree_frac >= 0.5``;
* ``p_label`` -- the teacher's mean p(WUDAPT class) over up to ``--points``
  33 x 33 px patches sampled inside the overlap, from the 2018 So2Sat windows
  (the same input path as the veto);
* ``vetoed_global`` / ``vetoed_class`` under the two taus of the veto parquets.

If the veto catches noise, disagreeing polygons are vetoed far more often than
agreeing ones (AUC of 1 - p_label for "disagrees" well above 0.5). If agreeing
LCZ 7 / 15 polygons are vetoed about as often as disagreeing ones, the veto is
removing a WUDAPT-vs-So2Sat style difference, not errors. Caveats: So2Sat has
its own label noise, and WUDAPT label years are mostly 2020-22 against 2018
embeddings and 2016-17 So2Sat labels, so real change counts as disagreement.

Example::

    python src/diagnostics/veto_vs_so2sat.py \\
        --teacher-checkpoint <run>/mobilenet_small_...-best.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC.parent))

from datasets.label_windows import zone_epsg  # noqa: E402
from score_wudapt_teacher import Teacher, iter_patches  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
V = DATA_DIR / "output/lcz_multitemporal"


def overlaps(cores: gpd.GeoDataFrame, val: gpd.GeoDataFrame, min_km2: float) -> pd.DataFrame:
    """Per WUDAPT core: overlap with So2Sat val patches, agreement, and the overlap geometry."""
    rows = []
    for zone, v in val.groupby("zone"):
        crs = zone_epsg(zone)
        vz = v.to_crs(crs)
        cz = cores[cores.intersects(v.union_all())].to_crs(crs)
        if cz.empty:
            continue
        x = gpd.overlay(cz[["pid", "class", "geometry"]],
                        vz[["s2s_class", "window_id", "geometry"]], how="intersection", keep_geom_type=True)
        if x.empty:
            continue
        x["km2"] = x.area / 1e6
        x["same"] = x["class"] == x["s2s_class"]
        for pid, g in x.groupby("pid"):
            tot = g.km2.sum()
            if tot < min_km2:
                continue
            by_cls = g.groupby("s2s_class").km2.sum()
            rows.append({
                "pid": pid, "class": int(g["class"].iloc[0]), "zone": zone,
                "overlap_km2": tot, "agree_frac": g.loc[g.same, "km2"].sum() / tot,
                "s2s_major": int(by_cls.idxmax()),
                "window_id": g.groupby("window_id").km2.sum().idxmax(),
                "geometry": gpd.GeoSeries([g.union_all()], crs=crs).to_crs(4326).iloc[0],
            })
    if not rows:
        raise SystemExit("no WUDAPT core overlaps a So2Sat val patch")
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)


def auc(score: np.ndarray, pos: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties counted half."""
    if pos.all() or (~pos).all():
        return float("nan")
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls, g in [*d.groupby("class"), ("all", d)]:
        a, n = g[g.agrees], g[~g.agrees]
        rows.append({
            "class": cls, "n_agree": len(a), "n_disagree": len(n),
            "veto_global_agree": a.vetoed_global.mean(), "veto_global_disagree": n.vetoed_global.mean(),
            "veto_class_agree": a.vetoed_class.mean(), "veto_class_disagree": n.vetoed_class.mean(),
            "p_med_agree": a.p_label.median(), "p_med_disagree": n.p_label.median(),
            "auc_disagree": auc(-g.p_label.to_numpy(), ~g.agrees.to_numpy()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-checkpoint", type=Path, required=True)
    ap.add_argument("--family", default="mobilenet")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--patch-size", type=int, default=32)
    ap.add_argument("--embedding-name", default="tesserav1.1_dclimate")
    ap.add_argument("--windows-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    ap.add_argument("--wudapt-clean", type=Path,
                    default=DATA_DIR / "output/lcz_wudapt/wudapt_clean_af539f4873b4.parquet")
    ap.add_argument("--veto-global", type=Path, default=V / "wudapt_teacher_veto.parquet")
    ap.add_argument("--veto-class", type=Path, default=V / "wudapt_teacher_veto_perclass.parquet")
    ap.add_argument("--min-overlap-km2", type=float, default=0.05)
    ap.add_argument("--points", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("diagnostics/multitemporal_labels"))
    ap.add_argument("--polygons-out", type=Path, default=V / "veto_vs_so2sat.parquet")
    args = ap.parse_args()

    from lcz_wudapt.multitemporal import HardFilters, core_reduce, filter_polygons

    fp = gpd.read_parquet(args.windows_root / "footprints.parquet")
    # So2Sat footprints carry their val / test half in label_key ("validation/<patch_id>")
    val = fp[(fp.source == "so2sat") & fp.label_key.str.startswith("validation/")]
    val = val.rename(columns={"class": "s2s_class"})
    if val.empty:
        raise SystemExit("no So2Sat validation footprints in the manifest")
    logger.info(f"So2Sat val patches: {len(val):,} in {val.aoi.nunique()} cities")

    kept, _ = filter_polygons(gpd.read_parquet(args.wudapt_clean))
    kept = kept[kept.intersects(val.union_all())].copy()
    kept["geometry"] = core_reduce(kept, HardFilters()).values
    ov = overlaps(kept, val, args.min_overlap_km2)
    logger.info(f"{len(ov):,} WUDAPT cores overlap So2Sat val by >= {args.min_overlap_km2} km2; "
                f"agree {(ov.agree_frac >= 0.5).mean():.3f}")

    teacher = Teacher(args)
    win = pd.read_parquet(args.windows_root / "windows.parquet")
    pts = ov.assign(year=2018)
    parts = []
    for arrays, keys, pids in iter_patches(pts, win, args.windows_root, args.points, args.seed, 20000):
        labels = ov.set_index("pid").loc[pids, "class"].to_numpy() - 1
        probs = teacher.predict(keys, arrays, labels)
        parts.append(pd.DataFrame({"pid": pids, "p": probs[np.arange(len(pids)), labels]}))
    sc = pd.concat(parts).groupby("pid").agg(p_label=("p", "mean"), n_patches=("p", "size")).reset_index()

    tau_g = float(pd.read_parquet(args.veto_global).tau.iloc[0])
    tau_c = pd.read_parquet(args.veto_class).groupby("class").tau.first()
    d = pd.DataFrame(ov.drop(columns="geometry")).merge(sc, on="pid")
    d["agrees"] = d.agree_frac >= 0.5
    d["vetoed_global"] = d.p_label < tau_g
    d["vetoed_class"] = d.p_label < d["class"].map(tau_c)
    logger.info(f"scored {len(d):,} / {len(ov):,} overlapping polygons (rest: no usable patch)")

    args.polygons_out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(args.polygons_out, index=False)
    s = summarise(d)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s.to_csv(args.out_dir / "veto_vs_so2sat.csv", index=False)
    conf = (d[~d.agrees].groupby(["class", "s2s_major"]).size().rename("n").reset_index()
            .sort_values(["class", "n"], ascending=[True, False]).groupby("class").head(3))
    md = ["# E3 veto vs So2Sat validation labels", "",
          f"WUDAPT cores overlapping So2Sat val patches by >= {args.min_overlap_km2} km2, scored at 2018. "
          f"tau global {tau_g:.4f}; per-class tau from `{args.veto_class.name}`. "
          "`auc_disagree`: how well low p_label picks out polygons that disagree with So2Sat (0.5 = not at all).", "",
          s.round(3).to_markdown(index=False), "",
          "## What So2Sat says where they disagree (top 3 per WUDAPT class)", "",
          conf.to_markdown(index=False), ""]
    (args.out_dir / "veto_vs_so2sat.md").write_text("\n".join(md))
    logger.info("\n" + s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
