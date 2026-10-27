"""GATE S1.2 tables for the stage-1 label build (PLAN-multitemporal S1.2.1, S1.2.4).

* **attrition** -- WUDAPT polygons and km2 per class x region after every step:
  the hard filters (``filter_attrition.csv`` from the split design), then test-A
  blocks, the 20 km held-out buffer, So2Sat-city exclusion, and the label build.
* **inventory** -- labelled pixels per source x class x region x label-year bin
  (hard pixels, plus set pixels counted 1/|S| per member), and polygon km2 by
  original label year so the <= 2016 -> 2017 clip is visible.
* **consensus** -- hard / set / unlabelled WUDAPT pixels at each similarity
  threshold (open decision 5), overall and per region.
* **agreement** -- So2Sat vs WUDAPT where they overlap, per So2Sat city and per
  WUDAPT annotator, area-weighted. A diagnostic of WUDAPT quality only: it
  never feeds back into the weights, and in stage 1 it includes real change
  between 2017 and the WUDAPT label year (so it bounds disagreement from above).

Example::

    python src/report_multitemporal_labels.py --tag v1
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

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
for p in (str(SRC), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
N_LCZ = 17
YBIN = {2017: "2017-18", 2018: "2017-18", 2019: "2019-21", 2020: "2019-21", 2021: "2019-21"}


def ybin(y) -> str:
    return YBIN.get(int(y), ">=2022" if int(y) >= 2022 else "<=2016")


def attrition(split_dir: Path, windows_root: Path, labels: pd.DataFrame) -> pd.DataFrame:
    hard = pd.read_csv(split_dir / "filter_attrition.csv")
    poly = pd.read_parquet(split_dir / "polygon_split.parquet")
    # Region of the polygon's (snapped) AOI from the split design, whose ISO is
    # inferred for rural cells; the hard-filter rows above use the polygon's own
    # ISO, which rural polygons lack (they show as "Unknown" there).
    aoi = pd.read_parquet(split_dir / "aoi_table.parquet", columns=["aoi", "region"]).drop_duplicates("aoi")
    poly["region"] = poly.aoi.map(aoi.set_index("aoi").region).fillna("Unknown")
    fp = pd.read_parquet(windows_root / "footprints.parquet", columns=["source", "pid"])
    final = set(fp.loc[fp.source == "wudapt", "pid"])
    steps = [("split joined", np.ones(len(poly), bool)),
             ("minus test-A blocks", (poly.split != "test_A").to_numpy()),
             ("minus 20 km held-out buffer", ~poly.buffer_drop.astype(bool).to_numpy()),
             ("minus non-sparse So2Sat cities / no label year", poly.pid.isin(final).to_numpy())]
    keep = np.ones(len(poly), bool)
    rows = [hard]
    for name, m in steps:
        keep &= m
        s = poly[keep].groupby(["class", "region"]).agg(polygons=("pid", "size"), km2=("area_km2", "sum"))
        rows.append(s.reset_index().assign(step=name))
    return pd.concat(rows, ignore_index=True)[["step", "class", "region", "polygons", "km2"]]


def inventory(labels: pd.DataFrame, aoi_region: pd.Series) -> pd.DataFrame:
    df = labels.copy()
    df["region"] = df.aoi.map(aoi_region).fillna("Unknown")
    df["ybin"] = [ybin(y) for y in df.year]
    long = []
    for c in range(1, N_LCZ + 1):
        long.append(df[["source", "region", "ybin", "year", "split"]].assign(
            lcz=c, hard_px=df[f"hard_{c}"], set_px=df[f"set_{c}"]))
    return pd.concat(long, ignore_index=True)


def agreement(windows_root: Path, so2sat_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """So2Sat vs (filtered, any split) WUDAPT, area-weighted, per city and per annotator."""
    from lcz_wudapt.multitemporal import filter_polygons, utm_epsg

    clean = gpd.read_parquet(DATA_DIR / "output/lcz_wudapt/wudapt_clean_af539f4873b4.parquet")
    wud, _ = filter_polygons(clean)
    wud = wud[["pid", "class", "annotator_id", "label_year", "geometry"]]
    rows = []
    for d in sorted(p for p in (so2sat_dir / "cities").iterdir() if p.is_dir()):
        f = d / f"patches_reference_{d.name}_split.gpkg"
        if not f.exists():
            continue
        s2s = gpd.read_file(f, columns=["LCZ_class"]).to_crs(4326)
        bb = s2s.total_bounds
        w = wud.cx[bb[0]:bb[2], bb[1]:bb[3]]
        if w.empty:
            continue
        lon, lat = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        crs = int(utm_epsg(np.array([lon]), np.array([lat]))[0])
        inter = gpd.overlay(s2s.to_crs(crs), w.to_crs(crs), how="intersection", keep_geom_type=True)
        if inter.empty:
            continue
        inter["area_km2"] = inter.area / 1e6
        inter["agree"] = inter["LCZ_class"].astype(int) == inter["class"].astype(int)
        inter["city"] = d.name
        rows.append(inter.drop(columns="geometry"))
    ov = pd.concat(rows, ignore_index=True)
    def summ(g):
        return pd.Series({"overlap_km2": g.area_km2.sum(), "agreement": (g.area_km2 * g.agree).sum() / g.area_km2.sum(),
                          "polygons": g.pid.nunique(), "median_label_year": g.label_year.median()})
    by_city = ov.groupby("city").apply(summ, include_groups=False).reset_index()
    by_author = ov.groupby(["city", "annotator_id"]).apply(summ, include_groups=False).reset_index()
    return by_city, by_author


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-root", type=Path, default=DATA_DIR / "output/lcz_multitemporal/labels")
    ap.add_argument("--windows-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    ap.add_argument("--split-dir", type=Path, default=REPO / "data/global_split_design")
    ap.add_argument("--so2sat-dir", type=Path, default=DATA_DIR / "input/So2Sat-LCZ42/v4")
    ap.add_argument("--out-dir", type=Path, default=REPO / "diagnostics/multitemporal_labels")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--skip-agreement", action="store_true")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    labels = pd.read_parquet(args.labels_root / "reports" / f"windows_{args.tag}.parquet")
    aoi = pd.read_parquet(args.split_dir / "aoi_table.parquet", columns=["aoi", "region"])
    aoi_region = aoi.drop_duplicates("aoi").set_index("aoi").region

    att = attrition(args.split_dir, args.windows_root, labels)
    att.to_csv(out / "attrition.csv", index=False)
    inv = inventory(labels, aoi_region)
    inv.to_parquet(out / f"inventory_{args.tag}.parquet", index=False)

    md = [f"# Stage-1 label build `{args.tag}` (GATE S1.2)", ""]
    a = att.groupby("step", sort=False).agg(polygons=("polygons", "sum"), km2=("km2", "sum"))
    md += ["## WUDAPT attrition", "", a.round(0).astype(int).to_markdown(), ""]
    ac = att.pivot_table(index="class", columns="step", values="polygons", aggfunc="sum", sort=False).fillna(0)
    md += ["### polygons per class after each step", "", ac.astype(int).to_markdown(), ""]
    ar = att.pivot_table(index="region", columns="step", values="km2", aggfunc="sum", sort=False).fillna(0)
    md += ["### km2 per region after each step", "", ar.round(0).astype(int).to_markdown(), ""]

    inv["px"] = inv.hard_px + inv.set_px
    t = inv.pivot_table(index="lcz", columns="source", values="px", aggfunc="sum").fillna(0) / 1e6
    md += ["## Label inventory (M px; hard + set split 1/|S|)", "", t.round(2).to_markdown(), ""]
    t = inv.pivot_table(index="region", columns=["source", "ybin"], values="px", aggfunc="sum").fillna(0) / 1e6
    md += ["### by region x label-year bin (M px)", "", t.round(2).to_markdown(), ""]
    t = inv[inv.source == "wudapt"].pivot_table(index="lcz", columns="region", values="px", aggfunc="sum").fillna(0) / 1e6
    md += ["### WUDAPT by class x region (M px)", "", t.round(3).to_markdown(), ""]
    fp = gpd.read_parquet(args.windows_root / "footprints.parquet", columns=["source", "clipped_from", "class", "geometry"])
    fpw = fp[fp.source == "wudapt"].copy()
    fpw["km2"] = fpw.to_crs("EPSG:6933").area / 1e6
    clip = fpw.groupby(fpw.clipped_from.astype(int)).km2.sum()
    md += ["### WUDAPT core km2 by ORIGINAL label year (<= 2016 is clipped to 2017)", "",
           clip.round(1).to_frame().T.to_markdown(index=False), ""]

    wl = labels[labels.source == "wudapt"]
    sims = sorted({c.rsplit("_", 1)[0] for c in wl.columns if c.startswith("sim_")},
                  key=lambda s: -1 if s.endswith("off") else float(s.split("_")[1]))
    cs = []
    for s in sims:
        h, st, u = wl[f"{s}_hard"].sum(), wl[f"{s}_set"].sum(), wl[f"{s}_unlab"].sum()
        tot = h + st + u
        cs.append({"threshold": s.replace("sim_", ""), "hard": h / tot, "set": st / tot, "unlabelled": u / tot,
                   "voted_Mpx": tot / 1e6})
    md += ["## WUDAPT consensus shares by set-similarity threshold (voted pixels)", "",
           pd.DataFrame(cs).round(3).to_markdown(index=False), "",
           f"Pixels under So2Sat patches cleared from WUDAPT windows: {int(wl.cleared_by_so2sat.sum()):,}.", ""]
    wl = wl.assign(region=wl.aoi.map(aoi_region).fillna("Unknown"))
    reg = wl.groupby("region")[["sim_off_set", "sim_0.67_set", "sim_0.67_unlab", "sim_off_unlab", "sim_0.67_hard"]].sum()
    reg["moved_set_to_unlab_frac"] = (reg["sim_off_set"] - reg["sim_0.67_set"]) / (reg.sum(axis=1) - reg["sim_off_set"] - reg["sim_off_unlab"]).clip(lower=1)
    md += ["### per region at 0.67", "", (reg / 1e6).round(3).assign(
        moved_set_to_unlab_frac=reg.moved_set_to_unlab_frac.round(3)).to_markdown(), ""]

    if not args.skip_agreement:
        by_city, by_author = agreement(args.windows_root, args.so2sat_dir)
        by_city.to_csv(out / "agreement_city.csv", index=False)
        by_author.to_csv(out / "agreement_author.csv", index=False)
        md += ["## So2Sat vs WUDAPT agreement where they overlap (diagnostic only)", "",
               "Area-weighted share of overlap where the WUDAPT class equals the So2Sat class. Includes real change "
               "between 2017 and the WUDAPT label year, so it is an upper bound on disagreement.", "",
               by_city.sort_values("overlap_km2", ascending=False).round(3).to_markdown(index=False), "",
               f"Per-annotator table: `agreement_author.csv` ({len(by_author):,} city x annotator rows).", ""]
    (out / f"report_{args.tag}.md").write_text("\n".join(md))
    logger.info(f"wrote {out / f'report_{args.tag}.md'}")


if __name__ == "__main__":
    main()
