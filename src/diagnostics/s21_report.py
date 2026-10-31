"""S2.1 report: the OSM-history stability rule over every label unit (PLAN-multitemporal S2.1).

Reads ``labels/stability.parquet`` (``src/osm_history.py stability``) and writes, into
``diagnostics/multitemporal_s21/``:

1. how often each rule fires / abstains, per source, region and class group;
2. the ``valid_years`` histogram and the propagated area per region x year (area made
   valid beyond the source years);
3. the R2 area-ratio sweep (0.85-1.00), recomputed from the stored rule inputs;
4. revisit-pair agreement (S1.1 pairs: the same ground labelled in two years), split by
   whether the rule calls the early polygon valid in the late year, against the
   same-year inter-annotator agreement of 0.71;
5. the manual-check sample (~200 sites, rule x region strata, >= 10 per stratum where
   the units exist) as ``manual_sample.csv`` + ``.kml`` for Google Earth historical
   imagery, with an empty ``verdict`` column (unchanged / changed / can't tell).

``--precision manual_sample.csv`` reads a labelled sample back and adds rule precision
with Wilson 95% CIs.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path.insert(0, str(REPO))

from lcz_labels.config import ChangeMaskParams  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
STABILITY = DATA_DIR / "output/lcz_multitemporal/labels/stability.parquet"
FOOTPRINTS = DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows/footprints.parquet"
OUT = REPO / "diagnostics/multitemporal_s21"
LCZ_NAMES = {1: "1 compact high-rise", 2: "2 compact mid-rise", 3: "3 compact low-rise", 4: "4 open high-rise",
             5: "5 open mid-rise", 6: "6 open low-rise", 7: "7 lightweight low-rise", 8: "8 large low-rise",
             9: "9 sparsely built", 10: "10 heavy industry", 11: "A dense trees", 12: "B scattered trees",
             13: "C bush, scrub", 14: "D low plants", 15: "E bare rock or paved", 16: "F bare soil or sand",
             17: "G water"}
CHECK = {   # what "changed" means for the rule that fired, 2017 vs 2024 historical imagery
    "R1": "Still open water over (almost) the whole polygon in both years? changed = drained, filled, "
          "reclaimed, built on, or the shoreline moved across a sizeable part of it.",
    "R2": "Same buildings in both years? changed = any building demolished, new building, extension, "
          "or a building visibly taller (redevelopment on the same footprint).",
    "R3": "Same park / cemetery / airport / industrial land in both years? changed = new buildings or "
          "paving, demolition, cleared trees, or a different land use over part of it.",
}
SAME_YEAR_AGREEMENT = 0.71      # WUDAPT inter-annotator agreement, pooled by area (S1.2)
P = ChangeMaskParams()
YEARS = np.arange(P.first_year, P.last_year + 1)


def class_group(c) -> pd.Series:
    return pd.Series(np.select([c <= 10, c <= 16], ["built", "natural"], "water"), index=c.index)


def bits(v: pd.Series) -> np.ndarray:
    """``(n, n_years)`` bool of a ``valid_years`` / ``source_years`` mask."""
    return ((v.to_numpy(int)[:, None] >> np.arange(len(YEARS))) & 1).astype(bool)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    return df.to_markdown(floatfmt=floatfmt)


def r2_sweep(st: pd.DataFrame) -> pd.DataFrame:
    """Built units that pass R2 at each area ratio, from the stored inputs."""
    built = st[st.cls <= 10]
    abstain = (built.cell_n1 > 0) & (built.cell_n0 < P.r4_count_ratio * built.cell_n1)
    base = ~abstain & (built.n_bld0 >= P.r2_min_buildings) & (built.n_deleted == 0) & (built.bld_area1 > 0)
    rows = []
    for t in (0.85, 0.90, 0.95, 0.98, 1.00):
        ratio = np.where(built.boosted, min(t, P.r2_area_ratio_boosted), t)
        ok = base & (built.bld_area0 >= ratio * built.bld_area1)
        rows.append({"ratio": t, "units": int(ok.sum()), "share_of_built": ok.mean(),
                     "km2": built.area_m2[ok].sum() / 1e6})
    return pd.DataFrame(rows).set_index("ratio")


def revisits(st: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rp = pd.read_parquet(REPO / "data/global_split_design/revisit_pairs.parquet")
    w = st[st.source == "wudapt"].set_index("pid")
    rp = rp[rp.pid_early.isin(w.index) & rp.pid_late.isin(w.index)].copy()
    early, late = w.loc[rp.pid_early], w.loc[rp.pid_late]
    rp["rule"] = early.rule.to_numpy()
    y_late = late.label_year.to_numpy()
    rp["valid_in_late_year"] = ((early.valid_years.to_numpy() >> (y_late - P.first_year)) & 1).astype(bool)
    rp["same_label_year"] = early.label_year.to_numpy() == y_late
    rp["agree"] = rp.class_early == rp.class_late
    rp["region"] = early.region.to_numpy()
    rp = rp[~rp.same_label_year]              # both clipped onto one year: no temporal question
    by = (rp.groupby(["valid_in_late_year", "rule"])
          .agg(pairs=("agree", "size"), agreement=("agree", "mean")))
    reg = (rp.groupby(["region", "valid_in_late_year"]).agree.agg(["size", "mean"])
           .unstack("valid_in_late_year"))
    return by, reg


def manual_sample(st: pd.DataFrame, total: int, per_cell: int, seed: int) -> gpd.GeoDataFrame:
    """Rule x region strata, >= ``per_cell`` each where available, the rest by size;
    within a stratum, proportional to class group."""
    rng = np.random.default_rng(seed)
    fired = st[st.rule.isin(["R1", "R2", "R3"])]
    cells = fired.groupby(["rule", "region"]).size()
    alloc = np.minimum(cells, per_cell)
    spare = total - int(alloc.sum())
    if spare > 0:
        room = cells - alloc
        extra = np.floor(spare * room / max(room.sum(), 1)).astype(int)
        alloc = alloc + np.minimum(extra, room)
    picks = []
    for (rule, region), k in alloc.items():
        g = fired[(fired.rule == rule) & (fired.region == region)]
        grp = class_group(g.cls)
        share = grp.value_counts(normalize=True)
        for cg, frac in share.items():
            sub = g[grp == cg]
            m = min(len(sub), max(1, round(k * frac)))
            picks.append(sub.iloc[rng.choice(len(sub), m, replace=False)])
    s = pd.concat(picks)
    fp = gpd.read_parquet(FOOTPRINTS, columns=["geometry"]).iloc[s.fp_row.to_numpy()]
    s = gpd.GeoDataFrame(s.reset_index(drop=True), geometry=fp.geometry.to_numpy(), crs=fp.crs)
    pt = s.geometry.representative_point()
    s["lon"], s["lat"] = pt.x.round(6), pt.y.round(6)
    s["site_id"] = [f"s21-{i:03d}" for i in range(len(s))]
    s["google_maps"] = [f"https://www.google.com/maps/@{y},{x},400m/data=!3m1!1e3" for x, y in zip(s.lon, s.lat)]
    s["lcz"] = s.cls.map(LCZ_NAMES)
    s["check"] = s.rule.map(CHECK)
    s["verdict"] = ""            # unchanged / changed / cant_tell, 2017 vs 2024 historical imagery
    s["imagery_years"] = ""      # the two image dates actually compared, e.g. 2017-03/2024-08
    s["notes"] = ""
    return s[["site_id", "rule", "region", "aoi", "lcz", "label_year", "lon", "lat", "google_maps",
              "check", "verdict", "imagery_years", "notes", "fp_row", "geometry"]]


def write_kml(s: gpd.GeoDataFrame, path: Path) -> None:
    from xml.sax.saxutils import escape

    def ring(coords):
        return " ".join(f"{x:.6f},{y:.6f},0" for x, y in coords)

    marks = []
    for r in s.itertuples():
        polys = getattr(r.geometry, "geoms", [r.geometry])
        geo = "".join(f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{ring(p.exterior.coords)}"
                      "</coordinates></LinearRing></outerBoundaryIs></Polygon>" for p in polys)
        desc = escape(f"{r.site_id} | rule {r.rule} | LCZ {r.lcz} | {r.aoi}. {r.check}")
        marks.append(f"<Placemark><name>{r.site_id}</name><description>{desc}</description>"
                     f"<MultiGeometry><Point><coordinates>{r.lon},{r.lat},0</coordinates></Point>{geo}"
                     "</MultiGeometry></Placemark>")
    path.write_text('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2">'
                    f"<Document><name>S2.1 stability check</name>{''.join(marks)}</Document></kml>")


def precision(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path)
    s["verdict"] = s.verdict.astype(str).str.strip().str.lower()
    s = s[s.verdict.isin(["unchanged", "changed"])]
    rows = []
    for key, g in [*s.groupby("rule"), ("all", s)]:
        k, n = int((g.verdict == "unchanged").sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"rule": key, "n": n, "precision": k / n if n else np.nan, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows).set_index("rule")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stability", type=Path, default=STABILITY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--sample-total", type=int, default=200)
    ap.add_argument("--sample-per-cell", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", type=Path, default=None, help="a labelled manual_sample.csv")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    st = pd.read_parquet(args.stability)
    aoi = pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet", columns=["aoi", "region"])
    st = st.merge(aoi, on="aoi", how="left")
    st["region"] = st.region.fillna("unknown")
    st["group"] = class_group(st.cls)
    st["rule_"] = st.rule.replace("", "none")
    km2 = st.area_m2 / 1e6
    lines = ["# S2.1 — OSM-history stability rule", "",
             f"{len(st):,} label units ({', '.join(f'{k} {v:,}' for k, v in st.source.value_counts().items())}), "
             f"snapshots 1 Jan {P.first_year} vs 1 Jan {P.last_year}. Rules and thresholds: "
             "`lcz_labels/change_mask.py`, `ChangeMaskParams`. `none` = no rule fired and no "
             "abstention (no evidence either way); `R4` = abstained (incomplete 2017 buildings).", ""]

    t = pd.crosstab([st.source, st.group], st.rule_, normalize="index")
    t["units"] = st.groupby(["source", "group"]).size()
    lines += ["## 1. Rule outcome by source and class group (share of units)", "", md(t), ""]
    t = pd.crosstab(st.region, st.rule_, values=km2, aggfunc="sum", normalize="index")
    t["km2"] = km2.groupby(st.region).sum()
    lines += ["## 2. Rule outcome by region (share of labelled area)", "", md(t), ""]
    g = st[st.rule.isin(["R2", "R3"])]
    lines += [f"Height guard: {g.height_guard.mean():.1%} of R2/R3 units ({int(g.height_guard.sum()):,}) "
              f"limited to label year ±{P.height_guard_years}.", ""]

    valid, src = bits(st.valid_years), bits(st.source_years)
    n_valid = pd.Series(valid.sum(1)).value_counts().sort_index()
    lines += ["## 3. Valid years per unit", "", md(n_valid.rename("units").to_frame(), ".0f"), ""]
    prop = pd.DataFrame(((valid & ~src) * km2.to_numpy()[:, None]), columns=YEARS).groupby(st.region.to_numpy()).sum()
    prop.loc["all"] = prop.sum()
    lines += ["## 4. Propagated area (km², valid beyond the source years) by region × year", "",
              md(prop, ".1f"), ""]
    share = pd.DataFrame(valid, columns=YEARS).groupby(st.group.to_numpy()).mean()
    lines += ["Share of units valid per year, by class group:", "", md(share), ""]

    lines += ["## 5. R2 area-ratio sweep (built units passing R2)", "", md(r2_sweep(st)), ""]

    by, reg = revisits(st)
    lines += ["## 6. Revisit pairs (val/test AOIs, different label years)", "",
              f"Two-year label agreement where the rule calls the early polygon valid in the late "
              f"year, against where it does not. Same-year inter-annotator agreement: "
              f"{SAME_YEAR_AGREEMENT:.2f}.", "", md(by), "", "By region (size / agreement):", "", md(reg), ""]

    sample = manual_sample(st, args.sample_total, args.sample_per_cell, args.seed)
    csv = args.out / "manual_sample.csv"
    labelled = csv.exists() and pd.read_csv(csv).verdict.notna().any()
    if labelled or args.precision:
        # never overwrite a sheet someone has labelled (this once wiped a finished check)
        print(f"kept {csv}: it holds verdicts or --precision was given")
    else:
        sample.drop(columns="geometry").to_csv(csv, index=False)
        write_kml(sample, args.out / "manual_sample.kml")
    lines += ["## 7. Manual-check sample", "",
              f"{len(sample)} sites in `manual_sample.csv` / `.kml` (rule × region strata, ≥ "
              f"{args.sample_per_cell} each where units exist). Label each in Google Earth historical "
              "imagery, 2017 against 2024: `unchanged` / `changed` / `cant_tell`. Targets: precision "
              "≥ 0.95 (R1), ≥ 0.90 (R2, R3).", "",
              md(sample.groupby(["rule", "region"]).size().unstack("rule").fillna(0), ".0f"), ""]
    if args.precision:
        lines += ["### Precision (Wilson 95% CI)", "", md(precision(args.precision)), ""]
    (args.out / "report.md").write_text("\n".join(lines))
    print(f"wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
