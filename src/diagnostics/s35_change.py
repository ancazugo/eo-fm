"""S3.5 item 3: the global change sample, designed per audit B3 (Olofsson et al. 2014; Stehman 2014).

D12: the sample is for evaluation only. It answers "how much LCZ change, 2018-2025, and how
well does the released v1.0 change layer find it", for the whole v1.0 domain.

**Population.** Every 100 m cell of the released v1.0 series that is mapped in all eight
years, more than 500 m from any training or validation label (the model has seen those; PLAN
S3.5). The excluded area is reported, and the estimates are for the remaining population.

**Strata** come straight from the released layer, so map classes and strata agree (audit B3.1;
Stehman 2014). From each cell's released 2018-2025 path:

- the four map-change strata, as in S2.5: ``natural>built``, ``built>bare`` (to LCZ E or F),
  ``water change`` (G at either end), ``other change``. The first three are the changes the
  layer claims (D10);
- ``held back``: the path never changes, but the raw maps agree on one class in 2018-19 and
  on another in 2024-25 over >= 9 ha (the change the smoothing removed);
- ``buffer``: no change, within 300 m of a mapped change;
- ``stable built`` / ``stable natural`` / ``stable water``.

**Allocation** (audit B3.2): one global allocation, not per area. The released change strata
get >= 40 sites each, enough for a user's accuracy near 0.8 to +-0.12; the rest follow
Neyman allocation for the area of change (n_h proportional to N_h * S_h, with S_h from the
S2.5 per-stratum rates of real change), with a floor of 25 sites per stratum. ~300 sites, the
effort of S2.5.

**Selection** (audit B3.2-3): within a stratum, equal-probability systematic sampling over the
stratum's cells ordered by region, then tile, then a random order within each tile. Every cell
of stratum h has inclusion probability exactly n_h / N_h (design weight N_h / n_h), and the
sites spread over regions in proportion to each region's share of the stratum (implicit
stratification). Spacing applies only within a stratum (>= 500 m, by re-drawing inside the
same tile), so no stratum is pushed away from another (the S2.5 bias, B3.3).

**Response design.** The sheet is blind (no map classes) and keeps the layout the author used
in S2.5: one column per year 2017-2026 with the LCZ seen in that year's imagery (``NA`` where
there is none), ``change_year`` and ``notes``. The site is the 100 m cell; the 300 m square
around it is context.

**Estimation** (``estimate``; audit B3.4): per site, reference change between the start class
(2018, or 2017 where 2018 has no imagery) and the end class (2025, or 2026 where 2025 has
none); a class seen only in between is an excursion, not change. Sensitivity: start in 2017
wherever it is observed. A mapped change is right for the *claimed* layer only if the ground
changed in the same kind (expansion / clearing / water), and right as *any LCZ change* if the
ground changed at all. User's and producer's accuracy and the area of change use the
stratified estimators of Olofsson et al. (2014) with the ratio-estimator variance of Stehman
(2014), closed form. Sites that cannot be told (< 2 observed years) are dropped within their
stratum for the main figures, and bounded both ways (all wrong / all right for the map).

    python src/diagnostics/s35_change.py strata              # stratum sizes over the domain (parallel)
    python src/diagnostics/s35_change.py sample              # draw the sites, write the blind sheet
    python src/diagnostics/s35_change.py estimate <sheet>    # after labelling
"""

from __future__ import annotations

import argparse
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from pyproj import Transformer
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import global_maps as gm  # noqa: E402

OUT = REPO / "diagnostics/multitemporal_s35"
YEARS = gm.YEARS
SHEET_YEARS = list(range(2017, 2027))
CODE = {**{c: str(c) for c in range(1, 11)}, **{11 + i: ch for i, ch in enumerate("ABCDEFG")}}
LCZ = {v: k for k, v in CODE.items()}
WATER, BARE = 17, (15, 16)
STRATA = ["natural>built", "built>bare", "water change", "other change", "held back", "buffer",
          "stable built", "stable natural", "stable water"]
CHANGE = STRATA[:4]                     # the map says "changed"
CLAIMED = STRATA[:3]                    # the kinds the layer claims (D10)
KIND = {"natural>built": "expansion", "built>bare": "clearing", "water change": "water"}
# S2.5 representative per-stratum share of real LCZ change (report_candidates.md), for Neyman S_h
S25_RATE = {"natural>built": 0.80, "built>bare": 0.53, "water change": 0.73, "other change": 0.55,
            "held back": 0.12, "buffer": 0.33, "stable built": 0.04, "stable natural": 0.05, "stable water": 0.14}
N_TOTAL = 300
MIN_CLAIMED = 40
MIN_STRATUM = 25
MIN_CHANGE_CELLS = 9
BUFFER_CELLS = 3
SPACING_CELLS = 5
TRAIN_BUFFER_M = 500
CHECK = ("The site is the inner 100 m box; the outer 300 m box is context. For each year 2017-2026 "
         "with usable imagery (Google Earth historical imagery), write the LCZ that covers most of the "
         "inner box (1-10, A-G); write NA for a year without usable imagery. Put the month of a visible "
         "change in change_year (YYYY-MM) if the imagery shows it, and anything unusual in notes.")
_G: dict = {}


# ---------------------------------------------------------------- strata

def classify(path: np.ndarray, raw4: np.ndarray) -> np.ndarray:
    """``path`` (T, H, W) released classes (0 = nodata), ``raw4`` raw maps of 2018, 2019, 2024,
    2025 -> stratum index per cell (-1 = not in the population: not mapped in every year)."""
    ok = (path > 0).all(0)
    first, last = path[0], path[-1]
    moves = (np.diff(path, axis=0) != 0).any(0) & ok
    nat = (first >= 11) & (first <= 16)
    s = np.full(first.shape, -1, np.int8)
    s[moves & (first != last) & ((first == WATER) | (last == WATER))] = STRATA.index("water change")
    s[moves & (s < 0) & nat & (last <= 10)] = STRATA.index("natural>built")
    s[moves & (s < 0) & (first <= 10) & np.isin(last, BARE)] = STRATA.index("built>bare")
    s[moves & (s < 0)] = STRATA.index("other change")
    stable = ok & ~moves
    held = stable & (raw4 > 0).all(0) & (raw4[0] == raw4[1]) & (raw4[2] == raw4[3]) & (raw4[0] != raw4[2])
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
    return s


def init(out: Path) -> None:
    import geopandas as gpd

    fp = gpd.read_parquet(gm.FOOTPRINTS, columns=["split", "geometry"])
    fp = fp[fp.split.isin(["train", "val"])].to_crs(4326)
    _G.update(out=out, fp=fp, tiles=gm.load_tiles(out).set_index("tile", drop=False))


def tile_strata(tile: str) -> tuple[np.ndarray, np.ndarray, rasterio.Affine, str]:
    """(stratum per cell with near-training cells set to -2, released path, transform, crs)."""
    out, t = _G["out"], _G["tiles"].loc[tile]
    d = out / "tiles" / tile
    with rasterio.open(d / f"{tile}_lcz_{YEARS[0]}-{YEARS[-1]}.tif") as src:
        path, tr, crs = src.read(), src.transform, src.crs
    raw4 = np.stack([rasterio.open(d / f"{tile}_{y}_raw.tif").read(1) for y in (2018, 2019, 2024, 2025)])
    s = classify(path, raw4)
    x0, y0, x1, y1 = map(float, t.bbox.split(","))
    fp = _G["fp"]
    g = fp.iloc[fp.sindex.query(__import__("shapely").box(x0 - 0.01, y0 - 0.01, x1 + 0.01, y1 + 0.01))]
    if len(g):
        geoms = g.to_crs(crs).buffer(TRAIN_BUFFER_M)
        near = rasterio.features.rasterize(((geom, 1) for geom in geoms), out_shape=s.shape, transform=tr,
                                           fill=0, dtype="uint8").astype(bool)
        s[near & (s >= 0)] = -2
    return s, path, tr, str(crs)


def count_tile(tile: str) -> dict:
    s, _, _, _ = tile_strata(tile)
    s_all = s.copy()
    rec = {"tile": tile, "region": _G["tiles"].loc[tile].region, "near_train": int((s == -2).sum())}
    rec.update({name: int((s == h).sum()) for h, name in enumerate(STRATA)})
    return rec


def run_strata(args) -> None:
    tiles = gm.load_tiles(args.out)
    with Pool(args.workers, initializer=init, initargs=(args.out,)) as pool:
        rows = pool.map(count_tile, tiles.tile.tolist(), chunksize=4)
    C = pd.DataFrame(rows)
    (args.out / "scoring").mkdir(exist_ok=True)
    C.to_parquet(args.out / "scoring" / "change_strata.parquet")
    print(C[STRATA + ["near_train"]].sum().to_string())


# ---------------------------------------------------------------- allocation and draw

def allocate(N: pd.Series, total: int = N_TOTAL) -> pd.Series:
    """Claimed-change strata >= MIN_CLAIMED, every stratum >= MIN_STRATUM (or all its cells),
    the rest by Neyman allocation for the area of change (N_h * S_h)."""
    S = pd.Series({h: np.sqrt(S25_RATE[h] * (1 - S25_RATE[h])) for h in N.index})
    floor = pd.Series({h: min(N[h], MIN_CLAIMED if h in CLAIMED else MIN_STRATUM) for h in N.index})
    n = floor.copy()
    left = total - n.sum()
    for _ in range(50):                                     # Neyman on the remainder, capped at N_h
        if left <= 0:
            break
        room = (N - n).clip(lower=0)
        w = (N * S).where(room > 0, 0)
        if w.sum() == 0:
            break
        add = np.floor(left * w / w.sum()).astype(int).clip(upper=room)
        if add.sum() == 0:
            add[w.idxmax()] = 1
        n += add
        left = total - n.sum()
    return n.astype(int)


def systematic(cum: np.ndarray, k: int, rng) -> np.ndarray:
    """``k`` equal-probability systematic positions in [0, cum[-1])."""
    step = cum[-1] / k
    return np.floor(rng.uniform(0, step) + step * np.arange(k)).astype(np.int64)


def pick_cells(job: tuple) -> list[dict]:
    """Sites of one tile: ``job`` = (tile, [(stratum, rank within the tile's stratum cells), ...], seed)."""
    tile, wants, seed = job
    s, path, tr, crs = tile_strata(tile)
    rng = np.random.default_rng(seed)
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
    sites, taken = [], {}
    for h, rank in wants:
        cells = np.flatnonzero(s.ravel() == STRATA.index(h))
        order = rng.permutation(cells)            # the random within-tile order of the systematic draw
        i = int(order[rank])
        r, c = divmod(i, s.shape[1])
        for j in [rank, *rng.permutation(len(order))]:     # spacing: within the stratum only
            i = int(order[j])
            r, c = divmod(i, s.shape[1])
            if all(max(abs(r - r0), abs(c - c0)) >= SPACING_CELLS for r0, c0 in taken.get(h, [])):
                break
        taken.setdefault(h, []).append((r, c))
        x, y = tr * (c + 0.5, r + 0.5)
        lon, lat = to_ll.transform(x, y)
        p = path[:, r, c]
        steps = np.flatnonzero(np.diff(p) != 0)
        rings = []
        for half in (1.5, 0.5):
            d = half * tr.a
            xs, ys = to_ll.transform([x - d, x + d, x + d, x - d, x - d], [y - d, y - d, y + d, y + d, y - d])
            rings.append(list(zip(xs, ys)))
        sites.append({"tile": tile, "stratum": h, "row": r, "col": c, "lon": round(lon, 6), "lat": round(lat, 6),
                      "map_from": CODE[int(p[0])], "map_to": CODE[int(p[-1])],
                      "map_change_year": int(YEARS[steps[0] + 1]) if len(steps) else 0,
                      "map_path": "".join(CODE[int(v)] + "," for v in p).rstrip(","), "rings": rings})
    return sites


def write_kml(sheet: pd.DataFrame, rings: dict, path: Path) -> None:
    from xml.sax.saxutils import escape

    def poly(coords):
        return ("<Polygon><outerBoundaryIs><LinearRing><coordinates>"
                + " ".join(f"{x:.6f},{y:.6f},0" for x, y in coords) + "</coordinates></LinearRing></outerBoundaryIs></Polygon>")
    marks = [f"<Placemark><name>{r.site_id}</name><description>{escape(r.site_id + ' | ' + r.region + '. ' + CHECK)}"
             f"</description><MultiGeometry><Point><coordinates>{r.lon},{r.lat},0</coordinates></Point>"
             f"{poly(rings[r.site_id][0])}{poly(rings[r.site_id][1])}</MultiGeometry></Placemark>"
             for r in sheet.itertuples()]
    path.write_text('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2">'
                    f"<Document><name>S3.5 change sample</name>{''.join(marks)}</Document></kml>")


def run_sample(args) -> None:
    sheet_path = OUT / "change_sample.csv"
    if sheet_path.exists():
        lab = pd.read_csv(sheet_path, dtype=str)
        if lab[[c for c in lab.columns if c.isdigit()]].notna().any().any():
            sys.exit(f"{sheet_path} holds labels: not overwritten. Move it away to draw a new sample.")
    rng = np.random.default_rng(args.seed)
    C = pd.read_parquet(args.out / "scoring" / "change_strata.parquet")
    N = C[STRATA].sum()
    n = allocate(N)
    jobs: dict[str, list] = {}
    for h in STRATA:
        if n[h] == 0:
            continue
        g = C[C[h] > 0].sort_values(["region", "tile"])
        cum = np.cumsum(g[h].to_numpy())
        pos = systematic(cum, int(n[h]), rng)
        ti = np.searchsorted(cum, pos, side="right")
        start = np.r_[0, cum[:-1]]
        for k, j in zip(ti, pos):
            jobs.setdefault(g.tile.iloc[k], []).append((h, int(j - start[k])))
    job_list = [(t, w, int(rng.integers(2**31))) for t, w in sorted(jobs.items())]
    with Pool(args.workers, initializer=init, initargs=(args.out,)) as pool:
        sites = [s for ss in pool.map(pick_cells, job_list) for s in ss]
    S = pd.DataFrame(sites)
    S = S.merge(C[["tile", "region"]], on="tile")
    S["weight"] = [N[h] / n[h] for h in S.stratum]
    S = S.sample(frac=1, random_state=args.seed).sort_values("region", kind="stable").reset_index(drop=True)
    S["site_id"] = [f"s35-{i:03d}" for i in range(len(S))]
    rings = dict(zip(S.site_id, S.rings))
    sheet = S[["site_id", "region", "lon", "lat"]].copy()
    sheet["google_maps"] = [f"https://www.google.com/maps/@{y},{x},600m/data=!3m1!1e3" for x, y in zip(sheet.lon, sheet.lat)]
    for col in [*map(str, SHEET_YEARS), "change_year", "notes"]:
        sheet[col] = ""
    sheet.to_csv(sheet_path, index=False)
    write_kml(sheet, rings, OUT / "change_sample.kml")
    S.drop(columns="rings").to_csv(OUT / "change_sample_key.csv", index=False)
    design = pd.DataFrame({"stratum": STRATA, "cells_N": N.values, "share_of_population": (N / N.sum()).values,
                           "sites_n": n.values, "weight_N_over_n": (N / n.replace(0, np.nan)).values,
                           "s25_rate": [S25_RATE[h] for h in STRATA]})
    design.to_csv(OUT / "change_sample_design.csv", index=False)
    by_region = S.pivot_table(index="region", columns="stratum", values="site_id", aggfunc="count").reindex(columns=STRATA).fillna(0)
    excl = int(C.near_train.sum())
    L = ["# S3.5 — the global change sample (design per audit B3)", "",
         f"`src/diagnostics/s35_change.py sample` (seed {args.seed}) on `{args.out}`. {len(S)} sites in "
         "`change_sample.csv` / `.kml` (blind); map side in `change_sample_key.csv`.", "",
         f"Population: {N.sum():,} cells of 1 ha mapped in all eight years, > {TRAIN_BUFFER_M} m from a training or "
         f"validation label ({excl:,} cells, {excl / (excl + N.sum()):.1%} of the mapped domain, are left out for that).", "",
         "| stratum | cells N_h | share | sites n_h | weight N_h/n_h | S2.5 rate of real change (for Neyman) |",
         "|---|---|---|---|---|---|"]
    L += [f"| {r.stratum} | {r.cells_N:,} | {r.share_of_population:.3%} | {r.sites_n} | {r.weight_N_over_n:,.0f} | "
          f"{r.s25_rate:.2f} |" for r in design.itertuples()]
    L += ["", "Allocation: claimed change strata (natural>built, built>bare, water change) ≥ "
          f"{MIN_CLAIMED} sites; every stratum ≥ {MIN_STRATUM}; the rest by Neyman allocation for the area of change. "
          "Within a stratum: equal-probability systematic sampling over cells ordered by region and tile "
          "(implicit stratification by region); spacing ≥ 500 m within a stratum only.", "",
          "Sites per region:", "", by_region.astype(int).to_markdown(), "",
          "## How to label", "", CHECK, "",
          "The sheet shows no map classes. Columns 2017–2026: the LCZ per year (NA = no usable imagery).", ""]
    (OUT / "change_sample.md").write_text("\n".join(L))
    print("\n".join(L))


# ---------------------------------------------------------------- estimate

def parse_lcz(v) -> int | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    m = re.search(r"\b(10|[1-9]|[A-Ga-g])\b", str(v).replace("LCZ", " ").replace("lcz_", " ").replace("_", " "))
    return LCZ[m.group(1).upper()] if m else None


def kind(a: int, b: int) -> str:
    if a == b:
        return "none"
    if a == WATER or b == WATER:
        return "water"
    if 11 <= a <= 16 and b <= 10:
        return "expansion"
    if a <= 10 and b in BARE:
        return "clearing"
    return "other"


def reference(row: pd.Series, start_2017: bool = False) -> dict:
    """Reference change from the per-year columns: start class (2018, else 2017; or 2017 first
    when ``start_2017``), end class (2025, else 2026), change interval, can't tell."""
    obs = {y: parse_lcz(row.get(str(y))) for y in SHEET_YEARS}
    seen = {y: c for y, c in obs.items() if c is not None}
    order = (2017, 2018) if start_2017 else (2018, 2017)
    start = next((seen[y] for y in order if y in seen), None)
    end = next((seen[y] for y in (2025, 2026) if y in seen), None)
    if start is None or end is None:
        early = [y for y in seen if y <= 2019]
        late = [y for y in seen if y >= 2024]
        start = seen[min(early)] if start is None and early else start
        end = seen[max(late)] if end is None and late else end
    if start is None or end is None or len(seen) < 2:
        return {"cant_tell": True, "ref_change": np.nan, "ref_kind": None, "year_lo": np.nan, "year_hi": np.nan}
    k = kind(start, end)
    lo = hi = np.nan
    if k != "none":
        ys = sorted(seen)
        # the change happened after the last year seen as the start class that precedes the end class's final run
        tail = [y for y in ys if all(seen[z] == end for z in ys if z >= y)]
        hi = min(tail)
        before = [y for y in ys if y < hi and seen[y] == start]
        lo = max(before) if before else min(ys)
    return {"cant_tell": False, "ref_change": float(k != "none"), "ref_kind": k, "year_lo": lo, "year_hi": hi}


def strat_ratio(df: pd.DataFrame, y: np.ndarray, x: np.ndarray, Nh: pd.Series) -> tuple[float, float]:
    """Stratified ratio estimate R = Y/X and its standard error (Stehman 2014, eq. 27-28)."""
    Y = X = 0.0
    parts = []
    for h, g in df.groupby("stratum"):
        idx = g.index.to_numpy()
        n_h, N_h = len(idx), Nh[h]
        yh, xh = y[idx], x[idx]
        Y += N_h * yh.mean()
        X += N_h * xh.mean()
        parts.append((N_h, n_h, yh, xh))
    if X == 0:
        return np.nan, np.nan
    R = Y / X
    v = 0.0
    for N_h, n_h, yh, xh in parts:
        if n_h < 2:
            continue
        s_y, s_x = yh.var(ddof=1), xh.var(ddof=1)
        s_xy = np.cov(yh, xh, ddof=1)[0, 1]
        v += N_h ** 2 * (1 - n_h / N_h) * (s_y + R ** 2 * s_x - 2 * R * s_xy) / n_h
    return R, float(np.sqrt(max(v, 0.0)) / X)


def strat_total(df: pd.DataFrame, y: np.ndarray, Nh: pd.Series) -> tuple[float, float]:
    """Stratified estimate of a population total and its standard error (Olofsson et al. 2014)."""
    T, v = 0.0, 0.0
    for h, g in df.groupby("stratum"):
        yh = y[g.index.to_numpy()]
        n_h, N_h = len(yh), Nh[h]
        T += N_h * yh.mean()
        if n_h > 1:
            v += N_h ** 2 * (1 - n_h / N_h) * yh.var(ddof=1) / n_h
    return T, float(np.sqrt(v))


def accuracy_rows(d: pd.DataFrame, Nh: pd.Series, label: str) -> list[dict]:
    d = d.reset_index(drop=True)
    map_any = d.stratum.isin(CHANGE).to_numpy().astype(float)
    map_claim = d.stratum.isin(CLAIMED).to_numpy().astype(float)
    ref_any = d.ref_change.to_numpy()
    same_kind = np.array([KIND.get(s) == k for s, k in zip(d.stratum, d.ref_kind)], float)
    ref_claim = d.ref_kind.isin(["expansion", "clearing", "water"]).to_numpy().astype(float)
    rows = []
    for what, m, r, both in (("any LCZ change", map_any, ref_any, map_any * ref_any),
                             ("claimed kinds (D10), kind must match", map_claim, ref_claim, map_claim * same_kind)):
        ua, ua_se = strat_ratio(d, both, m, Nh)
        pa, pa_se = strat_ratio(d, both, r, Nh)
        area, area_se = strat_total(d, r, Nh)
        mapped, _ = strat_total(d, m, Nh)
        rows.append({"cant_tell": label, "change": what, "sites": len(d), "users_acc": ua, "ua_ci": 1.96 * ua_se,
                     "producers_acc": pa, "pa_ci": 1.96 * pa_se, "real_change_ha": area, "area_ci_ha": 1.96 * area_se,
                     "mapped_change_ha": mapped, "real_change_share": area / Nh.sum()})
    return rows


def run_estimate(args) -> None:
    from s21_report import wilson

    key = pd.read_csv(OUT / "change_sample_key.csv")
    design = pd.read_csv(OUT / "change_sample_design.csv").set_index("stratum")
    Nh = design.cells_N
    lab = pd.read_csv(args.sheet, dtype=str)
    out = []
    for start_2017 in (False, True):
        ref = pd.DataFrame([{"site_id": r.site_id, **reference(r, start_2017)} for _, r in lab.iterrows()])
        d = key.merge(ref, on="site_id")
        known = d[~d.cant_tell]
        tag = "start 2017" if start_2017 else "main"
        out += [dict(r, reference=tag) for r in accuracy_rows(known, Nh, "dropped within stratum")]
        if not start_2017 and d.cant_tell.any():
            ct = d[d.cant_tell].copy()
            mapped = ct.stratum.isin(CHANGE).to_numpy()
            # worst case: every unreadable site contradicts the map; best case: every one agrees with it
            worst = ct.assign(ref_change=np.where(mapped, 0.0, 1.0),
                              ref_kind=np.where(mapped, "none", "other"))
            best = ct.assign(ref_change=np.where(mapped, 1.0, 0.0),
                             ref_kind=[KIND.get(s, "other") if m else "none" for s, m in zip(ct.stratum, mapped)])
            for bound, fill in (("all against the map", worst), ("all with the map", best)):
                out += [dict(r, reference=tag) for r in accuracy_rows(pd.concat([known, fill]), Nh, bound)]
        if not start_2017:
            rates = []
            for h, g in known.groupby("stratum"):
                k = int(g.ref_change.sum())
                lo, hi = wilson(k, len(g))
                rates.append({"stratum": h, "sites": len(g), "cant_tell": int(d[(d.stratum == h)].cant_tell.sum()),
                              "real_change": k / len(g), "lo": lo, "hi": hi})
            rates = pd.DataFrame(rates)
            yrs = known[known.stratum.isin(CHANGE) & (known.ref_change == 1) & (known.map_change_year > 0)]
            hit = ((yrs.map_change_year >= yrs.year_lo) & (yrs.map_change_year <= yrs.year_hi + 1))
            w = yrs.weight
            year_ok = float((hit * w).sum() / w.sum()) if len(yrs) else np.nan
    A = pd.DataFrame(out)
    A.to_csv(OUT / "change_estimate.csv", index=False)
    rates.to_csv(OUT / "change_estimate_strata.csv", index=False)
    L = ["# S3.5 — change estimates from the labelled sample", "",
         f"Sheet `{args.sheet}`. Stratified estimators (Olofsson et al. 2014), ratio-estimator standard errors "
         "(Stehman 2014); ± = 95% CI. Areas in ha of the sampled population (cells of 1 ha).", "",
         "| reference | can't tell | change | sites | user's acc | producer's acc | real change, ha | mapped change, ha | real change, share |",
         "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.reference} | {r.cant_tell} | {r.change} | {r.sites} | {r.users_acc:.2f} ± {r.ua_ci:.2f} | "
          f"{r.producers_acc:.2f} ± {r.pa_ci:.2f} | {r.real_change_ha:,.0f} ± {r.area_ci_ha:,.0f} | {r.mapped_change_ha:,.0f} | "
          f"{r.real_change_share:.2%} |" for r in A.itertuples()]
    L += ["", "Per stratum (Wilson 95%):", "", rates.to_markdown(index=False, floatfmt=".2f"), "",
          f"Change year (map's first change within the reference interval, +1 year; design-weighted, mapped and real "
          f"changes): {year_ok:.2f}.", ""]
    (OUT / "change_estimate.md").write_text("\n".join(L))
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=gm.DEFAULT_OUT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("strata")
    s.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("sample")
    s.add_argument("--seed", type=int, default=35)
    s.add_argument("--workers", type=int, default=16)
    e = sub.add_parser("estimate")
    e.add_argument("sheet", type=Path)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"strata": run_strata, "sample": run_sample, "estimate": run_estimate}[args.cmd](args)


if __name__ == "__main__":
    main()
