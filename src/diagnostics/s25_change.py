"""S2.5: the yearly maps over time, and the change sample (PLAN-multitemporal S2.5).

Three steps, on the maps of ``run_multitemporal_s24.sh`` (``maps/stage2/<model>``):

``checks`` -- what needs no new labels, on the GATE S2.4 set (15 AOIs, R2 and R4b):

1. per-year accuracy: test-B polygons by label year, each on its own year's map, and the
   paired check of ``s24_maps.paired`` (S2.1-stable units, label-year map vs year-y map);
2. the per-AOI spread of label-year kappa;
3. spurious change: the flip rate per cell-year inside units S2.1 calls stable in both
   years, raw and HMM, per year pair (2021 -> 22 is the year the embeddings shift, S2.2);
4. revisit pairs (S1.1) inside the AOIs: how often the map changes between the two label
   years where the labels differ and S2.1 does not call the early polygon stable, against
   where the labels agree (a weak reference: same-year annotators agree only 0.71);
5. So2Sat vs WUDAPT agreement (S1.2), split by whether S2.1 calls the So2Sat patch
   unchanged from 2018 (its label year) to the WUDAPT polygon's label year.

``sample`` -- the stratified change sample (Olofsson et al. 2014) on the R2 maps, over two
populations: ``representative`` = the 15 GATE S2.4 AOIs, and ``enriched`` = AOIs picked for
documented change since 2018 (``extra_aois.tsv``; user, 2026-11-03), reported apart because
they were chosen for their change. Strata come from each 100 m cell's 2018-2025 HMM path:
natural -> built, built -> bare, water change, other change; ``held back`` (the path never
changes, but the raw maps agree on one class in 2018-19 and on another in 2024-25 over at
least 9 ha: the change the smoother removed); ``buffer`` (stable, within 300 m of change);
stable built / natural / water. Cells within 500 m of a training label are left out (the
model has seen them). Within a stratum the sites are spread evenly over the AOIs and drawn
at random, at least 500 m apart; each carries the design weight N / n of its AOI x stratum.
Writes the blind sheet ``change_sample.csv`` + ``.kml`` (no map classes in either), the map
side ``change_sample_key.csv`` and ``sample_design.csv``, and never overwrites a sheet that
holds verdicts.

``estimate`` -- reads the labelled sheet back: the share of real change per stratum (Wilson
95% CI), then per population the user's and producer's accuracy of change and the change
area (ratio estimator per stratum, bootstrap 95% CI), and the to-class agreement on real
changes.

Example::

    python src/diagnostics/s25_change.py checks
    python src/diagnostics/s25_change.py sample
    python src/diagnostics/s25_change.py estimate diagnostics/multitemporal_s25/change_sample.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import diagnostics.s24_maps as sm  # noqa: E402
from diagnostics.s21_report import md, wilson  # noqa: E402

OUT = REPO / "diagnostics/multitemporal_s25"
EXTRA = OUT / "extra_aois.tsv"
YEARS = sm.YEARS
CODE = {**{c: str(c) for c in range(1, 11)}, **{11 + i: ch for i, ch in enumerate("ABCDEFG")}}
WATER, BARE = 17, (15, 16)
STRATA = ["natural>built", "built>bare", "water change", "other change", "held back", "buffer",
          "stable built", "stable natural", "stable water"]
CHANGE = STRATA[:4]
ALLOC = {  # sites per stratum: representative, enriched (~300 in all)
    "natural>built": (25, 25), "built>bare": (15, 20), "water change": (15, 20),
    "other change": (20, 15), "held back": (25, 25), "buffer": (15, 10),
    "stable built": (25, 10), "stable natural": (20, 5), "stable water": (7, 3),
}
MIN_CHANGE_CELLS = 9         # 9 ha at 100 m, the maps' minimum change patch
BUFFER_CELLS = 3             # 300 m
SPACING_CELLS = 5            # 500 m between sites of one AOI
TRAIN_BUFFER_M = 500
CHECK = ("Compare the 300 m square (outer box) in the earliest imagery of 2018, or the latest "
         "before it, with the newest (2025 or the latest available). Judge the LCZ that covers most "
         "of the square; the inner box is the map cell. same = the same LCZ in both (new or removed "
         "buildings are fine if the class holds); changed = a different LCZ now: put the 2018 class "
         "in from_lcz and the new one in to_lcz (1-10, A-G), and the year it happened in change_year "
         "if the imagery shows it; cant_tell = no usable imagery, or in between two classes.")


# ---------------------------------------------------------------- shared

def aoi_table() -> pd.DataFrame:
    rep = pd.read_csv(sm.MAPS / "r2/aoi_list.tsv", sep="\t", header=None, names=["aoi", "bbox"])
    reg = (pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet", columns=["aoi", "region"])
           .drop_duplicates("aoi").set_index("aoi").region)
    rep["region"] = [reg.get(a, reg.get(f"so2sat:{a}", "unknown")) for a in rep.aoi]
    ext = pd.read_csv(EXTRA, sep="\t", header=None, names=["aoi", "bbox", "region", "why"])
    return pd.concat([rep.assign(population="representative"),
                      ext[["aoi", "bbox", "region"]].assign(population="enriched")], ignore_index=True)


def stem_of(model: str, aoi: str) -> Path:
    return sm.MAPS / model / re.sub(r"[:/]", "_", aoi)


def read_stack(stem: Path, kind: str, years=YEARS) -> tuple[np.ndarray, rasterio.Affine, object]:
    arrs = []
    for y in years:
        with rasterio.open(f"{stem}_{y}_{kind}.tif") as d:
            arrs.append(d.read(1))
            tr, crs = d.transform, d.crs
    return np.stack(arrs), tr, crs


# ---------------------------------------------------------------- checks

def label_year_accuracy(un: pd.DataFrame) -> pd.DataFrame:
    """Test-B polygons grouped by label year, each scored on its own year's map."""
    rows = []
    tb = un[un.aoi.map(sm.group_of) == "test B"]
    for (model, kind, ey), g in tb.groupby(["model", "kind", "eval_year"]):
        k, oa, n = sm._kappa(g["class"].to_numpy(), g.lookup_eval.to_numpy())
        rows.append({"model": model, "kind": kind, "year": ey, "kappa": k, "n": n, "aois": g.aoi.nunique()})
    return pd.DataFrame(rows)


def paired_all(un: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, kind), g in un.groupby(["model", "kind"]):
        for grp, gg in g.groupby(g.aoi.map(sm.group_of)):
            out.append(sm.paired(gg).assign(model=model, kind=kind, group=grp))
    return pd.concat(out, ignore_index=True)


def aoi_spread(un: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, kind, aoi), g in un.groupby(["model", "kind", "aoi"]):
        k, oa, n = sm._kappa(g["class"].to_numpy(), g.lookup_eval.to_numpy())
        rows.append({"model": model, "kind": kind, "aoi": aoi, "group": sm.group_of(aoi), "kappa": k, "n": n})
    per = pd.DataFrame(rows)
    summ = (per.groupby(["model", "kind", "group"]).kappa
            .agg(["mean", "std", "min", "max", "count"]).rename(columns={"count": "aois"}))
    return per, summ


def stable_flips(names: list[str], models: list[str], fp, stab) -> pd.DataFrame:
    """Flips per year pair over the map cells inside units S2.1 calls stable in both years."""
    rows = []
    for name in names:
        units = sm.aoi_units(name, fp, stab)
        for model in models:
            stem = stem_of(model, name)
            for kind in ("raw", "hmm"):
                stack, tr, crs = read_stack(stem, kind)
                g = units.to_crs(crs)
                vy = g.valid_years.to_numpy()
                masks = []
                for y in YEARS:
                    on = (vy >> (y - 2017)) & 1 == 1
                    masks.append(rasterio.features.rasterize(
                        ((geom, 1) for geom in g.geometry[on]), out_shape=stack.shape[1:], transform=tr,
                        fill=0, dtype="uint8").astype(bool) if on.any() else np.zeros(stack.shape[1:], bool))
                for t in range(len(YEARS) - 1):
                    ok = masks[t] & masks[t + 1] & (stack[t] > 0) & (stack[t + 1] > 0)
                    rows.append({"aoi": name, "group": sm.group_of(name), "model": model, "kind": kind,
                                 "pair": f"{YEARS[t]}-{YEARS[t + 1]}", "cells": int(ok.sum()),
                                 "flips": int((ok & (stack[t] != stack[t + 1])).sum())})
        print(f"stable flips: {name}", flush=True)
    return pd.DataFrame(rows)


def revisit_change(names_bbox: pd.DataFrame, models: list[str], fp, st_w) -> pd.DataFrame:
    """Map change between the two label years of each revisit pair inside an AOI's bbox."""
    rp = pd.read_parquet(REPO / "data/global_split_design/revisit_pairs.parquet")
    geo = fp[fp.source == "wudapt"].drop_duplicates("pid").set_index("pid").geometry
    rp = rp[rp.pid_early.isin(geo.index) & rp.pid_late.isin(geo.index)].copy()
    rp["y0"], rp["y1"] = rp.year_early.clip(YEARS[0], YEARS[-1]), rp.year_late.clip(YEARS[0], YEARS[-1])
    rp = rp[rp.y0 != rp.y1]
    vy = st_w.reindex(rp.pid_early).to_numpy()
    rp["stable"] = np.where(np.isnan(vy), False, (np.nan_to_num(vy).astype(int) >> (rp.year_late.to_numpy() - 2017)) & 1 == 1)
    rp["labels"] = np.where(rp.class_early == rp.class_late, "agree",
                            np.where(rp.stable, "differ, S2.1 stable", "differ, not stable"))
    rows = []
    for r in names_bbox.itertuples():
        sub = rp[geo.loc[rp.pid_early].intersects(box(*map(float, r.bbox.split(",")))).to_numpy()]
        if sub.empty:
            continue
        ov = gpd.GeoDataFrame(sub.reset_index(drop=True), crs=fp.crs,
                              geometry=[geo[a].intersection(geo[b]) for a, b in zip(sub.pid_early, sub.pid_late)])
        ov = ov[~ov.geometry.is_empty]
        for model in models:
            stem = stem_of(model, r.aoi)
            for kind in ("raw", "hmm"):
                by_year = {y: sm.unit_classes(ov, Path(f"{stem}_{y}_{kind}.tif")) for y in sorted(set(ov.y0) | set(ov.y1))}
                i = np.arange(len(ov))
                c0 = np.array([by_year[y][j] for y, j in zip(ov.y0, i)])
                c1 = np.array([by_year[y][j] for y, j in zip(ov.y1, i)])
                ok = (c0 > 0) & (c1 > 0)
                rows.append(pd.DataFrame({"aoi": r.aoi, "model": model, "kind": kind, "labels": ov.labels[ok],
                                          "map_changed": (c0 != c1)[ok]}))
    df = pd.concat(rows, ignore_index=True)
    return df.groupby(["model", "kind", "labels"]).map_changed.agg(["size", "mean"]).unstack("labels")


def so2sat_wudapt_stable(fp: gpd.GeoDataFrame, stab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """So2Sat patches (label year 2018, the S1 gap decision) x filtered WUDAPT polygons, split
    by whether S2.1 calls the patch unchanged up to the polygon's label year. (The WUDAPT
    polygons in So2Sat cities were never label units, so S2.1 has no verdict on them.)"""
    from lcz_wudapt.multitemporal import filter_polygons, utm_epsg

    wud, _ = filter_polygons(gpd.read_parquet(sm.DATA / "output/lcz_wudapt/wudapt_clean_af539f4873b4.parquet"))
    wud = wud[["pid", "class", "annotator_id", "label_year", "geometry"]].rename(columns={"class": "class_w"})
    s2s = fp[(fp.source == "so2sat") & (fp.year == 2018)][["aoi", "class", "geometry"]].join(stab.valid_years)
    rows = []
    for city, g in s2s.groupby("aoi"):
        bb = g.total_bounds
        w = wud.cx[bb[0]:bb[2], bb[1]:bb[3]]
        if w.empty:
            continue
        crs = int(utm_epsg(np.array([(bb[0] + bb[2]) / 2]), np.array([(bb[1] + bb[3]) / 2]))[0])
        inter = gpd.overlay(g.to_crs(crs), w.to_crs(crs), how="intersection", keep_geom_type=True)
        if inter.empty:
            continue
        inter["area_km2"] = inter.area / 1e6
        rows.append(inter.drop(columns="geometry").assign(city=city.removeprefix("so2sat:")))
    ov = pd.concat(rows, ignore_index=True)
    ov["agree"] = ov["class"].astype(int) == ov.class_w.astype(int)
    vy = ov.valid_years.fillna(0).astype(int).to_numpy()
    wy = ov.label_year.clip(2018, 2025).astype(int).to_numpy()
    ov["so2sat_patch"] = np.where(ov.label_year <= 2018, "WUDAPT year <= 2018",
                                  np.where((vy >> (wy - 2017)) & 1 == 1, "stable to the WUDAPT year", "not shown stable"))

    def summ(g):
        return pd.Series({"overlap_km2": g.area_km2.sum(),
                          "agreement": (g.area_km2 * g.agree).sum() / g.area_km2.sum(),
                          "polygons": g.pid.nunique()})
    pooled = ov.groupby("so2sat_patch").apply(summ, include_groups=False)
    by_city = ov.groupby(["city", "so2sat_patch"]).apply(summ, include_groups=False).agreement.unstack("so2sat_patch")
    by_city["overlap_km2"] = ov.groupby("city").area_km2.sum()
    return pooled, by_city.sort_values("overlap_km2", ascending=False)


def run_checks(args) -> None:
    models = ["r2", "r4b"]
    un = pd.read_parquet(sm.OUT / "maps_units.parquet")
    fp = gpd.read_parquet(sm.FOOTPRINTS)
    stab = pd.read_parquet(sm.STABILITY, columns=["fp_row", "valid_years", "rule"]).drop_duplicates("fp_row").set_index("fp_row")
    st = pd.read_parquet(sm.STABILITY, columns=["source", "pid", "valid_years"])
    st_w = st[st.source == "wudapt"].drop_duplicates("pid").set_index("pid").valid_years.astype(float)
    aois = aoi_table()
    rep = aois[aois.population == "representative"]

    ly = label_year_accuracy(un)
    pa = paired_all(un)
    per, spread = aoi_spread(un)
    fl = stable_flips(rep.aoi.tolist(), models, fp, stab)
    rv = revisit_change(rep, models, fp, st_w)
    for df, f in ((ly, "checks_label_year.csv"), (pa, "checks_paired.csv"), (per, "checks_aoi_kappa.csv"),
                  (fl, "checks_stable_flips.csv")):
        df.to_csv(OUT / f, index=False)
    rv.to_csv(OUT / "checks_revisits.csv")

    lines = ["## 1. Per-year accuracy", "",
             "Test-B polygons grouped by label year, each on its own year's map (different polygons "
             "each year, so read the trend loosely):", "",
             md(ly.pivot_table(index="year", columns=["model", "kind"], values="kappa")), "",
             md(ly[(ly.model == "r2") & (ly.kind == "hmm")].set_index("year")[["n", "aois"]], ".0f"), "",
             "Paired check (units S2.1 calls stable in their label year and in year y; label-year map "
             "vs year-y map), delta in kappa. Target: no year more than 0.03 below:", "",
             md(pa.pivot_table(index="year", columns=["group", "model", "kind"], values="delta")), "",
             "## 2. Per-AOI spread (label-year kappa)", "", md(spread), "",
             md(per[(per.model == "r2") & (per.kind == "hmm")].set_index("aoi")[["group", "kappa", "n"]]), ""]
    f = fl.groupby(["pair", "model", "kind"])[["cells", "flips"]].sum()
    f["flip_rate"] = f.flips / f.cells
    lines += ["## 3. Spurious change on S2.1-stable cells (flip rate per cell-year)", "",
              "Cells inside units S2.1 calls stable in both years of the pair; 2021-2022 is the "
              "year the embeddings shift (S2.2).", "",
              md(f.flip_rate.unstack(["model", "kind"]), ".4f"), "",
              md(f.cells.unstack(["model", "kind"]).iloc[:, :1], ".0f"), ""]
    lines += ["## 4. Revisit pairs inside the AOIs", "",
              "Share of pairs whose overlap changes class on the map between the two label years "
              "(clipped to 2018-2025). `differ, not stable` = the labelled change; `agree` = no "
              "labelled change. Same-year annotators agree only 0.71, so most labelled differences "
              "are not change.", "", md(rv), ""]
    if not args.skip_agreement:
        pooled, by_city = so2sat_wudapt_stable(fp, stab)
        pooled.to_csv(OUT / "checks_so2sat_wudapt.csv")
        by_city.to_csv(OUT / "checks_so2sat_wudapt_city.csv")
        lines += ["## 5. So2Sat vs WUDAPT, by S2.1 stability of the So2Sat patch", "",
                  "Area-weighted class agreement where So2Sat patches (label year 2018) and filtered "
                  "WUDAPT polygons overlap. `stable to the WUDAPT year` = S2.1 calls the patch unchanged "
                  "up to the polygon's label year, so disagreement there is between the sources, not "
                  "change; `WUDAPT year <= 2018` has no gap S2.1 can measure. Same-year WUDAPT "
                  "inter-annotator agreement: 0.71.", "", md(pooled), "",
                  md(by_city.head(20)), ""]
    (OUT / "report_checks.md").write_text("# S2.5 — checks without new labels\n\n" + "\n".join(lines))
    print(f"wrote {OUT / 'report_checks.md'}")


# ---------------------------------------------------------------- sample

def classify_cells(hmm: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``hmm`` ``(T, H, W)`` smoothed classes (1-based, 0 = nodata), ``raw`` ``(4, H, W)`` the
    raw maps of 2018, 2019, 2024, 2025 -> (stratum index per cell, -1 = no data; year of the
    first change, 0 = none)."""
    ok = (hmm > 0).all(0) & (raw > 0).all(0)
    first, last = hmm[0], hmm[-1]
    steps = np.diff(hmm, axis=0) != 0
    moves = steps.any(0) & ok
    nat = (first >= 11) & (first <= 16)
    built0, built1 = first <= 10, last <= 10
    s = np.full(first.shape, -1, np.int8)
    s[moves & (first != last) & ((first == WATER) | (last == WATER))] = STRATA.index("water change")
    s[moves & (s < 0) & nat & built1] = STRATA.index("natural>built")
    s[moves & (s < 0) & built0 & np.isin(last, BARE)] = STRATA.index("built>bare")
    s[moves & (s < 0)] = STRATA.index("other change")
    stable = ok & ~moves
    held = stable & (raw[0] == raw[1]) & (raw[2] == raw[3]) & (raw[0] != raw[2])
    lab, n = ndimage.label(held, structure=np.ones((3, 3)))
    if n:
        size = ndimage.sum(held, lab, index=np.arange(1, n + 1))
        held &= np.isin(lab, 1 + np.flatnonzero(size >= MIN_CHANGE_CELLS))
    s[held] = STRATA.index("held back")
    near = ndimage.binary_dilation(moves, structure=np.ones((2 * BUFFER_CELLS + 1,) * 2))
    s[stable & ~held & near] = STRATA.index("buffer")
    rest = stable & (s < 0)
    s[rest & (first <= 10)] = STRATA.index("stable built")
    s[rest & nat] = STRATA.index("stable natural")
    s[rest & (first == WATER)] = STRATA.index("stable water")
    year = np.where(moves, np.asarray(YEARS)[steps.argmax(0) + 1], 0)
    return s, year


def allocate(avail: pd.Series, n: int, rng: np.random.Generator) -> pd.Series:
    """Spread ``n`` sites evenly over the AOIs, none above its ``avail``; round-robin in a
    random order, so a leftover site lands on a random AOI."""
    out = pd.Series(0, index=avail.index)
    order = [a for a in rng.permutation(avail.index.to_numpy()) if avail[a] > 0]
    while n > 0 and order:
        for a in list(order):
            if n == 0:
                break
            if out[a] < avail[a]:
                out[a] += 1
                n -= 1
            else:
                order.remove(a)
    return out


def draw(cells: np.ndarray, k: int, taken: list[tuple[int, int]], rng: np.random.Generator,
         shape: tuple[int, int]) -> list[int]:
    """Up to ``k`` random flat cell indices, each >= SPACING_CELLS (Chebyshev) from ``taken``
    (updated in place)."""
    out = []
    for i in rng.permutation(cells)[: 200 * k]:
        r, c = divmod(int(i), shape[1])
        if all(max(abs(r - r0), abs(c - c0)) >= SPACING_CELLS for r0, c0 in taken):
            taken.append((r, c))
            out.append(int(i))
            if len(out) == k:
                break
    return out


def train_mask(fp_train: gpd.GeoDataFrame, bbox: str, shape, tr, crs) -> np.ndarray:
    x0, y0, x1, y1 = map(float, bbox.split(","))
    g = fp_train.cx[x0 - 0.01:x1 + 0.01, y0 - 0.01:y1 + 0.01]
    if g.empty:
        return np.zeros(shape, bool)
    geoms = g.to_crs(crs).buffer(TRAIN_BUFFER_M)
    return rasterio.features.rasterize(((geom, 1) for geom in geoms), out_shape=shape, transform=tr,
                                       fill=0, dtype="uint8").astype(bool)


def square(tr, crs, r: int, c: int, half: float):
    """A square around the centre of cell (r, c), ``half`` cells to each side, in lon/lat."""
    x, y = tr * (c + 0.5, r + 0.5)
    d = half * tr.a
    t = Transformer.from_crs(crs, 4326, always_xy=True)
    xs, ys = t.transform([x - d, x + d, x + d, x - d, x - d], [y - d, y - d, y + d, y + d, y - d])
    return list(zip(xs, ys))


def write_kml(sheet: pd.DataFrame, rings: dict, path: Path) -> None:
    from xml.sax.saxutils import escape

    def poly(coords):
        return ("<Polygon><outerBoundaryIs><LinearRing><coordinates>"
                + " ".join(f"{x:.6f},{y:.6f},0" for x, y in coords)
                + "</coordinates></LinearRing></outerBoundaryIs></Polygon>")
    marks = []
    for r in sheet.itertuples():
        outer, inner = rings[r.site_id]
        desc = escape(f"{r.site_id} | {r.aoi}. {CHECK}")
        marks.append(f"<Placemark><name>{r.site_id}</name><description>{desc}</description>"
                     f"<MultiGeometry><Point><coordinates>{r.lon},{r.lat},0</coordinates></Point>"
                     f"{poly(outer)}{poly(inner)}</MultiGeometry></Placemark>")
    path.write_text('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2">'
                    f"<Document><name>S2.5 change sample</name>{''.join(marks)}</Document></kml>")


def run_sample(args) -> None:
    sheet_path = OUT / "change_sample.csv"
    if sheet_path.exists() and pd.read_csv(sheet_path, dtype=str).verdict.notna().any():
        # never overwrite a sheet someone has labelled (S2.1 once lost a finished check this way)
        sys.exit(f"{sheet_path} holds verdicts: not overwritten. Move it away to draw a new sample.")
    rng = np.random.default_rng(args.seed)
    aois = aoi_table()
    fp = gpd.read_parquet(sm.FOOTPRINTS, columns=["split", "geometry"])
    fp_train = fp[fp.split == "train"]
    grids, design = {}, []
    for a in aois.itertuples():
        stem = stem_of("r2", a.aoi)
        hmm, tr, crs = read_stack(stem, "hmm")
        raw, _, _ = read_stack(stem, "raw", (2018, 2019, 2024, 2025))
        s, year = classify_cells(hmm, raw)
        excl = train_mask(fp_train, a.bbox, s.shape, tr, crs) & (s >= 0)
        s_all = s.copy()
        s[excl] = -1
        grids[a.aoi] = dict(s=s, year=year, first=hmm[0], last=hmm[-1], raw=raw, tr=tr, crs=crs, taken=[])
        for h, name in enumerate(STRATA):
            design.append({"population": a.population, "aoi": a.aoi, "region": a.region, "stratum": name,
                           "cells": int((s == h).sum()), "excluded_near_train": int((excl & (s_all == h)).sum())})
        print(f"strata: {a.aoi}", flush=True)
    design = pd.DataFrame(design)

    sites = []
    for (pop, name), g in design.groupby(["population", "stratum"], sort=False):
        n = ALLOC[name][0 if pop == "representative" else 1]
        g = g.set_index("aoi")
        avail = np.ceil(g.cells / SPACING_CELLS ** 2).astype(int)       # about one site per 500 m square
        for aoi, k in allocate(avail, n, rng).items():
            if k == 0:
                continue
            G = grids[aoi]
            cells = np.flatnonzero(G["s"].ravel() == STRATA.index(name))
            for i in draw(cells, k, G["taken"], rng, G["s"].shape):
                sites.append({"population": pop, "aoi": aoi, "stratum": name, "flat": i})
    sites = pd.DataFrame(sites)
    n_ah = sites.groupby(["aoi", "stratum"]).size().rename("sites")
    design = design.merge(n_ah, on=["aoi", "stratum"], how="left").fillna({"sites": 0})
    design["target"] = [ALLOC[s][0 if p == "representative" else 1] for p, s in zip(design.population, design.stratum)]

    key, rings = [], {}
    sites = sites.merge(design[["aoi", "stratum", "cells", "sites"]], on=["aoi", "stratum"])
    sites = sites.merge(aois[["aoi", "region"]], on="aoi")
    sites = sites.sample(frac=1, random_state=args.seed).sort_values("aoi", kind="stable").reset_index(drop=True)
    sites["site_id"] = [f"s25-{i:03d}" for i in range(len(sites))]
    for r in sites.itertuples():
        G = grids[r.aoi]
        row, col = divmod(r.flat, G["s"].shape[1])
        x, y = G["tr"] * (col + 0.5, row + 0.5)
        lon, lat = Transformer.from_crs(G["crs"], 4326, always_xy=True).transform(x, y)
        rings[r.site_id] = (square(G["tr"], G["crs"], row, col, 1.5), square(G["tr"], G["crs"], row, col, 0.5))
        raw = G["raw"][:, row, col]
        key.append({"site_id": r.site_id, "population": r.population, "aoi": r.aoi, "region": r.region,
                    "stratum": r.stratum, "map_from": CODE[int(G["first"][row, col])],
                    "map_to": CODE[int(G["last"][row, col])], "map_change_year": int(G["year"][row, col]),
                    "raw_2018_19": CODE[int(raw[0])], "raw_2024_25": CODE[int(raw[2])],
                    "weight": r.cells / r.sites, "row": row, "col": col, "lon": round(lon, 6), "lat": round(lat, 6)})
    key = pd.DataFrame(key)
    sheet = key[["site_id", "aoi", "region", "lon", "lat"]].copy()
    sheet["google_maps"] = [f"https://www.google.com/maps/@{y},{x},600m/data=!3m1!1e3" for x, y in zip(sheet.lon, sheet.lat)]
    for col in ("verdict", "from_lcz", "to_lcz", "change_year", "imagery_years", "notes"):
        sheet[col] = ""
    sheet.to_csv(sheet_path, index=False)
    write_kml(sheet, rings, OUT / "change_sample.kml")
    key.to_csv(OUT / "change_sample_key.csv", index=False)
    design.to_csv(OUT / "sample_design.csv", index=False)

    t = design.pivot_table(index="stratum", columns="population", values=["cells", "sites"], aggfunc="sum").reindex(STRATA)
    lines = ["# S2.5 — the change sample", "",
             f"{len(sheet)} sites in `change_sample.csv` / `.kml`, R2 maps with the growth HMM, 2018 vs 2025. "
             "Strata and design: `src/diagnostics/s25_change.py`; cells within "
             f"{TRAIN_BUFFER_M} m of a training label are left out. Cells are 1 ha.", "",
             md(t, ".0f"), "", "Sites per AOI:", "",
             md(design.pivot_table(index=["population", "aoi"], columns="stratum", values="sites",
                                   aggfunc="sum")[STRATA], ".0f"), "",
             "## How to label", "", CHECK, "",
             "The sheet is blind: it shows no map classes (those are in `change_sample_key.csv`, "
             "which `estimate` joins back). Fill `imagery_years` with the two image dates compared, "
             "e.g. `2018-03/2025-06`.", ""]
    (OUT / "report_sample.md").write_text("\n".join(lines))
    print(f"wrote {sheet_path} ({len(sheet)} sites) and {OUT / 'report_sample.md'}")


# ---------------------------------------------------------------- estimate

def stratum_rates(lab: pd.DataFrame) -> pd.DataFrame:
    """Per population x stratum: the weighted share of real change (ratio estimator) and the
    plain share with its Wilson CI."""
    rows = []
    for (pop, name), g in lab.groupby(["population", "stratum"]):
        k, n = int(g.ref.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"population": pop, "stratum": name, "n": n, "changed": k, "share": k / n,
                     "ci_lo": lo, "ci_hi": hi, "weighted": float(np.average(g.ref, weights=g.w))})
    return pd.DataFrame(rows)


def population_estimate(lab: pd.DataFrame, cells: pd.Series) -> dict:
    """``lab``: one population's labelled sites (stratum, ref, w); ``cells``: map cells per stratum.
    -> map change area, estimated real change area (ha), user's and producer's accuracy of change."""
    p = lab.groupby("stratum").apply(lambda g: np.average(g.ref, weights=g.w), include_groups=False)
    p = p.reindex(cells.index)
    real = (cells * p).fillna(0)
    ch = [s for s in CHANGE if s in cells.index]
    mapped = cells[ch].sum()
    hit = real[ch].sum()
    return {"map_change_ha": float(mapped), "real_change_ha": float(real.sum()),
            "users_acc": float(hit / mapped) if mapped else np.nan,
            "producers_acc": float(hit / real.sum()) if real.sum() else np.nan,
            "real_change_share": float(real.sum() / cells.sum())}


def bootstrap(lab: pd.DataFrame, cells: pd.Series, rng, n_boot: int = 2000) -> pd.DataFrame:
    groups = [g for _, g in lab.groupby("stratum")]
    out = []
    for _ in range(n_boot):
        res = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        out.append(population_estimate(res, cells))
    return pd.DataFrame(out).quantile([0.025, 0.975])


def run_estimate(args) -> None:
    from training.lcz_metrics import load_similarity_matrix   # lazy: the training package imports torch

    s = pd.read_csv(args.sheet, dtype=str).merge(pd.read_csv(OUT / "change_sample_key.csv", dtype={"map_from": str, "map_to": str}),
                                                 on=["site_id", "aoi"], suffixes=("", "_key"))
    design = pd.read_csv(OUT / "sample_design.csv")
    v = s.verdict.fillna("").str.strip().str.lower().replace({"unchanged": "same", "can't tell": "cant_tell"})
    s["ref"] = v.map({"same": 0.0, "changed": 1.0})
    lab = s[s.ref.notna()].copy()
    n_lab = lab.groupby(["aoi", "stratum"]).size().rename("n_lab")
    lab = lab.merge(n_lab, on=["aoi", "stratum"]).merge(design[["aoi", "stratum", "cells"]], on=["aoi", "stratum"])
    lab["w"] = lab.cells / lab.n_lab
    lines = ["# S2.5 — change sample estimates", "",
             f"{len(s)} sites: {len(lab)} labelled same/changed, {int((v == 'cant_tell').sum())} can't tell, "
             f"{int((v == '').sum())} blank.", ""]
    rates = stratum_rates(lab)
    rates.to_csv(OUT / "estimate_strata.csv", index=False)
    lines += ["## Share of real change per stratum (Wilson 95% CI; `weighted` = design-weighted)", "",
              md(rates.set_index(["population", "stratum"])), ""]
    rng = np.random.default_rng(0)
    est = []
    for pop, g in lab.groupby("population"):
        cells = design[design.population == pop].groupby("stratum").cells.sum().reindex(STRATA).dropna()
        e = population_estimate(g, cells)
        ci = bootstrap(g, cells, rng)
        est.append({"population": pop, **{k: e[k] for k in e},
                    **{f"{k}_ci": f"{ci[k].iloc[0]:.3g}-{ci[k].iloc[1]:.3g}" for k in e}})
    est = pd.DataFrame(est).set_index("population")
    est.to_csv(OUT / "estimate_population.csv")
    lines += ["## Per population (ratio estimator per stratum, bootstrap 95% CI)", "",
              "`users_acc` = share of the mapped change that is real; `producers_acc` = share of the "
              "real change the map shows; areas in ha (one cell = 1 ha).", "", md(est.T, ".3g"), ""]
    ch = lab[lab.stratum.isin(CHANGE) & (lab.ref == 1)]
    sim = load_similarity_matrix()
    idx = {v: k for k, v in CODE.items()}
    to = ch.to_lcz.fillna("").str.strip().str.upper()
    ok = to.isin(idx.keys())
    if ok.any():
        a = np.array([idx[x] for x in to[ok]]) - 1
        b = np.array([idx[x] for x in ch.map_to[ok]]) - 1
        lines += [f"To-class on real mapped changes ({int(ok.sum())} with `to_lcz`): exact "
                  f"{(a == b).mean():.2f}, Bechtel-similar (>= 0.67) {(sim[a, b] >= 0.67).mean():.2f}.", ""]
    missed = lab[~lab.stratum.isin(CHANGE) & (lab.ref == 1)]
    if len(missed):
        lines += ["Real change outside the mapped change (omissions), by stratum and `from -> to`:", "",
                  md(missed.groupby(["stratum", missed.from_lcz.fillna("?") + " -> " + missed.to_lcz.fillna("?")])
                     .size().rename("sites").to_frame(), ".0f"), ""]
    (OUT / "report_estimate.md").write_text("\n".join(lines))
    print(f"wrote {OUT / 'report_estimate.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("checks")
    c.add_argument("--skip-agreement", action="store_true", help="skip the So2Sat x WUDAPT overlay (slow)")
    s = sub.add_parser("sample")
    s.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("estimate")
    e.add_argument("sheet", type=Path)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"checks": run_checks, "sample": run_sample, "estimate": run_estimate}[args.cmd](args)


if __name__ == "__main__":
    main()
