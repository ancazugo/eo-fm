"""Stage 7 — temporal stability from OSM history (PLAN-multitemporal S2.1).

Decides, per label zone (So2Sat patch, WUDAPT polygon or ``lcz_labels`` block), in
which years 2017-2025 its label may be reused, from two OSM snapshots at 1 January
of ``first_year`` and ``last_year`` (``src/osm_history.py features``). No AI change
product enters the decision (D5).

OSM proves that an object existed by a date *if it was mapped by then*; it never
proves absence, and an edit after 2017 can be mapping or construction. So the rules
only ever read stable, early-mapped objects as "no change" and abstain everywhere
else -- mapping growth is still not urban growth, and is never read as change:

* **R1 water** -- water covers the zone in both snapshots with geometry IoU >= 0.9;
  recent reservoirs, intermittent, seasonal and tidal water never count. LCZ G
  zones only; the label is valid 2017-2025, eroded by ``r1_erode_px``.
* **R2 old fabric** -- first-year building area >= 0.95 (0.90 when boosted by a
  heritage tag/area or ``start_date`` < 2000) x last-year area, no building
  deleted, and at least ``r2_min_buildings`` mapped in the first year. Classes
  ``r2_classes`` only (LCZ 1-8: 9 sparsely built and 10 heavy industry failed the
  GATE S2.1 manual check, 0.79 / 0.71).
* **R3 stable large land use** -- the zone lies in a polygon of ``r3_kinds`` (park,
  cemetery, aerodrome; industrial failed the check at 0.875) of >= 10 ha whose
  geometry kept IoU >= 0.9, with no building added or deleted in the zone.
* **R4 abstain** -- in the surrounding ~1 km cell the first year has < 0.8 x the
  last year's buildings: OSM was not complete, so R2/R3 cannot be read. R1 does
  not depend on building completeness and is not affected.
* **Height guard** -- a redevelopment on the same footprint is invisible to
  footprints, so R2/R3 on classes 1-6 extend at most +-3 years from the label
  year unless the buildings carry unchanged ``building:levels``/``height`` tags
  or a heritage tag.

``valid_years`` is a bitmask over ``first_year..last_year`` (bit ``y - first_year``).
It always holds the zone's source years, and only a rule that fires extends it.
Graceful degrade: no OSM evidence -> source years only.

The Google Open Buildings Temporal sampler (``google_temporal_comparator``) is kept
only as the S2.5 comparator; it never decides stability.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from loguru import logger

from .config import ChangeMaskParams, LczLabelConfig

BUILT = np.arange(1, 11)
HEIGHT_GUARDED = np.arange(1, 7)
WATER = 17
RULES = ("R1", "R2", "R3")


# ── OSM layers ───────────────────────────────────────────────────────────────

def _col(f: pd.DataFrame, name: str) -> pd.Series:
    return f[name] if name in f.columns else pd.Series(None, index=f.index, dtype=object)


def _start_year(s: pd.Series) -> pd.Series:
    """Leading 4-digit year of an OSM ``start_date`` (``~1890``, ``1890-05``; ``C19`` -> NaN)."""
    year = pd.to_numeric(s.astype("string").str.extract(r"(\d{4})", expand=False), errors="coerce")
    return year.astype("float64")      # NaN, not <NA>: comparisons stay plain bool


def osm_layers(f: gpd.GeoDataFrame, params: ChangeMaskParams) -> dict[str, gpd.GeoDataFrame]:
    """Split one snapshot's features (``osm_history.py features``) into the rules' layers.

    ``f`` is in a metric CRS with ``osm_type``/``osm_id`` and the raw tags. Returns
    ``buildings`` (with ``key``, ``hkey`` = levels|height, ``heritage``, ``old``),
    ``water`` (exclusions applied), ``landuse`` (``kind``, ``key``) and ``heritage``
    areas. Buildings never count as water, land use or heritage areas.
    """
    f = f.assign(geometry=shapely.make_valid(f.geometry.values)).reset_index(drop=True)
    f = f[f.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
    key = _col(f, "osm_type").astype(str).str[0] + _col(f, "osm_id").astype(str)
    b = _col(f, "building")
    is_b = b.notna() & (b != "no")
    start = _start_year(_col(f, "start_date"))
    heritage_tag = _col(f, "heritage").notna() | _col(f, "historic").notna()

    levels, height = _col(f, "building:levels"), _col(f, "height")
    hkey = levels.astype("string").fillna("") + "|" + height.astype("string").fillna("")
    buildings = f[is_b].assign(
        key=key[is_b], hkey=hkey[is_b].where((levels.notna() | height.notna())[is_b]),
        heritage=heritage_tag[is_b], old=(start < params.r2_old_before)[is_b])

    water_tag, landuse = _col(f, "water"), _col(f, "landuse")
    is_w = ((_col(f, "natural") == "water") | (_col(f, "waterway") == "riverbank")
            | landuse.isin(["reservoir", "basin"]) | water_tag.notna())
    recent_reservoir = (((water_tag == "reservoir") | (landuse == "reservoir"))
                        & (start >= params.r1_reservoir_since))
    ephemeral = ((_col(f, "intermittent") == "yes") | (_col(f, "seasonal") == "yes")
                 | (_col(f, "tidal") == "yes") | water_tag.isin(["intermittent", "tidal"]))
    water = f[is_w & ~is_b & ~recent_reservoir & ~ephemeral]

    kind = pd.Series(None, index=f.index, dtype=object)
    kind[_col(f, "leisure") == "park"] = "park"
    kind[landuse == "cemetery"] = "cemetery"
    kind[_col(f, "aeroway") == "aerodrome"] = "aerodrome"
    kind[landuse == "industrial"] = "industrial"
    lu = kind.notna() & ~is_b
    landuse_ = f[lu].assign(kind=kind[lu], key=key[lu])

    her = (_col(f, "heritage").notna() | (_col(f, "historic") == "district")
           | ((_col(f, "boundary") == "protected_area") & (_col(f, "protect_class") == "22")))
    return {"buildings": buildings, "water": water, "landuse": landuse_, "heritage": f[her & ~is_b]}


def _geoms(gdf: gpd.GeoDataFrame) -> np.ndarray:
    return np.asarray(gdf.geometry.values, dtype=object)


def _pairs(g: np.ndarray, geoms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(zone index, feature index, intersection area)`` of every overlapping pair."""
    if len(g) == 0 or len(geoms) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    ui, fi = shapely.STRtree(geoms).query(g, predicate="intersects")
    a = shapely.area(shapely.intersection(g[ui], geoms[fi]))
    keep = a > 0
    return ui[keep], fi[keep], a[keep]


def _union_in_zone(g: np.ndarray, geoms: np.ndarray) -> np.ndarray:
    """Per zone, the union of ``geoms`` clipped to it (None where nothing overlaps)."""
    out = np.full(len(g), None, dtype=object)
    ui, fi, _ = _pairs(g, geoms)
    if len(ui):
        clipped = shapely.intersection(g[ui], geoms[fi])
        order = np.argsort(ui, kind="stable")
        ui, clipped = ui[order], clipped[order]
        starts = np.flatnonzero(np.r_[True, ui[1:] != ui[:-1]])
        for s, e in zip(starts, np.r_[starts[1:], len(ui)]):
            out[ui[s]] = shapely.union_all(clipped[s:e])
    return out


def _count_in(cells: np.ndarray, geoms: np.ndarray) -> np.ndarray:
    if len(geoms) == 0:
        return np.zeros(len(cells), int)
    ci, _ = shapely.STRtree(shapely.point_on_surface(geoms)).query(cells, predicate="contains")
    return np.bincount(ci, minlength=len(cells))


# ── The rules ────────────────────────────────────────────────────────────────

def year_bits(years, first_year: int) -> int:
    """Bitmask of ``years`` over ``first_year..`` (bit ``y - first_year``)."""
    return int(sum(1 << (int(y) - first_year) for y in set(years)))


def osm_stability(units: gpd.GeoDataFrame, first: gpd.GeoDataFrame | None,
                  last: gpd.GeoDataFrame | None, params: ChangeMaskParams) -> pd.DataFrame:
    """Per-zone stability from two OSM snapshots, one row per zone in ``units`` order.

    ``units``: metric CRS; ``label_year`` (int); optional ``cls`` (LCZ 1-17 -- without
    it every rule is tried and the height guard covers every R2/R3 zone) and
    ``source_years`` (bitmask, default the label year's bit). ``first``/``last``: the
    snapshots' features in the same CRS, or None for no OSM evidence (source years
    only). Columns: ``valid_years``, ``rule`` (R1/R2/R3 fired, R4 abstained, ''
    nothing fired), ``height_guard``, ``erode_px`` and every input a rule read.
    """
    p = params
    n = len(units)
    span = p.last_year - p.first_year + 1
    ly = units["label_year"].to_numpy(int)
    src = (units["source_years"].to_numpy(int) if "source_years" in units
           else 1 << np.clip(ly - p.first_year, 0, span - 1))
    if first is None or last is None:
        return pd.DataFrame({"valid_years": src, "rule": "", "height_guard": False,
                             "erode_px": 0}, index=units.index)
    cls = units["cls"].to_numpy() if "cls" in units else None
    g = np.asarray(units.geometry.values, dtype=object)
    area = shapely.area(g)
    k0, k1 = osm_layers(first, p), osm_layers(last, p)

    # buildings: area, count, deletions/additions by id, height-tag history
    b0, b1 = k0["buildings"], k1["buildings"]
    u0, i0, a0 = _pairs(g, _geoms(b0))
    u1, i1, a1 = _pairs(g, _geoms(b1))
    bld_area0, bld_area1 = np.bincount(u0, a0, n), np.bincount(u1, a1, n)
    n_bld0, n_bld1 = np.bincount(u0, minlength=n), np.bincount(u1, minlength=n)
    deleted = ~pd.Index(b0.key.to_numpy()[i0]).isin(b1.key)
    added = ~pd.Index(b1.key.to_numpy()[i1]).isin(b0.key)
    n_deleted, n_added = np.bincount(u0, deleted, n).astype(int), np.bincount(u1, added, n).astype(int)
    h_last = b1.dropna(subset=["hkey"]).drop_duplicates("key").set_index("key")["hkey"]
    h_same = (b0.key.map(h_last) == b0.hkey).fillna(False).to_numpy(bool)
    tagged_frac = np.bincount(u0, a0 * h_same[i0], n) / np.maximum(bld_area0, 1e-9)
    bld_heritage = np.bincount(u0, b0.heritage.to_numpy(bool)[i0], n) > 0
    bld_old = np.bincount(u0, b0.old.to_numpy(bool)[i0], n) > 0
    uh, _, ah = _pairs(g, _geoms(k0["heritage"]))
    heritage_cover = np.minimum(np.bincount(uh, ah, n) / area, 1.0)
    heritage = bld_heritage | (heritage_cover >= p.r2_heritage_cover_min)
    boosted = heritage | bld_old

    # R4: building completeness in the surrounding cell (point-on-surface counts)
    c = shapely.centroid(g)
    cx, cy, bx, h = shapely.get_x(c), shapely.get_y(c), shapely.bounds(g), p.r4_cell_m / 2
    cells = shapely.box(np.minimum(cx - h, bx[:, 0]), np.minimum(cy - h, bx[:, 1]),
                        np.maximum(cx + h, bx[:, 2]), np.maximum(cy + h, bx[:, 3]))
    cell_n0, cell_n1 = _count_in(cells, _geoms(b0)), _count_in(cells, _geoms(b1))
    abstain = (cell_n1 > 0) & (cell_n0 < p.r4_count_ratio * cell_n1)

    # R1: water in the zone, both snapshots
    w0, w1 = _union_in_zone(g, _geoms(k0["water"])), _union_in_zone(g, _geoms(k1["water"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        water_cover0 = np.nan_to_num(shapely.area(w0) / area)
        water_cover1 = np.nan_to_num(shapely.area(w1) / area)
        both = np.array([a is not None and b is not None for a, b in zip(w0, w1)])
        water_iou = np.zeros(n)
        if both.any():
            water_iou[both] = (shapely.area(shapely.intersection(w0[both], w1[both]))
                               / shapely.area(shapely.union(w0[both], w1[both])))

    # R3: the last-year land-use polygon holding most of the zone, matched by id
    lu1 = k1["landuse"][(k1["landuse"].area >= p.r3_min_ha * 1e4) & k1["landuse"].kind.isin(p.r3_kinds)]
    lu0 = k0["landuse"].drop_duplicates("key").set_index("key")
    lu_kind = np.full(n, "", dtype=object)
    lu_cover, lu_ha, lu_iou = np.zeros(n), np.zeros(n), np.zeros(n)
    ul, fl, al = _pairs(g, _geoms(lu1))
    if len(ul):
        best = (pd.DataFrame({"u": ul, "f": fl, "cover": al / area[ul]})
                .sort_values("cover", ascending=False).drop_duplicates("u"))
        u, f = best.u.to_numpy(), best.f.to_numpy()
        geom1 = _geoms(lu1)[f]
        lu_kind[u], lu_cover[u], lu_ha[u] = lu1.kind.to_numpy()[f], best.cover.to_numpy(), shapely.area(geom1) / 1e4
        keys = lu1.key.to_numpy()[f]
        has0 = pd.Index(keys).isin(lu0.index)
        if has0.any():
            geom0 = np.asarray(lu0.geometry.reindex(keys[has0]).values, dtype=object)
            lu_iou[u[has0]] = (shapely.area(shapely.intersection(geom0, geom1[has0]))
                               / shapely.area(shapely.union(geom0, geom1[has0])))

    is_water = cls == WATER if cls is not None else np.ones(n, bool)
    is_built = np.isin(cls, p.r2_classes) if cls is not None else np.ones(n, bool)
    ratio = np.where(boosted, p.r2_area_ratio_boosted, p.r2_area_ratio)
    r1 = (is_water & (water_cover0 >= p.r1_cover_min) & (water_cover1 >= p.r1_cover_min)
          & (water_iou >= p.r1_iou_min))
    r2 = (is_built & ~abstain & (n_bld0 >= p.r2_min_buildings) & (n_deleted == 0)
          & (bld_area1 > 0) & (bld_area0 >= ratio * bld_area1))
    r3 = (~abstain & (lu_cover >= p.r3_cover_min) & (lu_iou >= p.r3_iou_min)
          & (n_added == 0) & (n_deleted == 0))
    rule = np.select([r1, r2, r3, abstain], ["R1", "R2", "R3", "R4"], "")

    guarded = np.isin(cls, HEIGHT_GUARDED) if cls is not None else np.ones(n, bool)
    height_hist = heritage | (tagged_frac >= p.height_tag_frac)
    guard = np.isin(rule, ["R2", "R3"]) & guarded & ~height_hist
    years = np.arange(p.first_year, p.last_year + 1)
    near = (np.abs(years[None, :] - ly[:, None]) <= p.height_guard_years).astype(int) << np.arange(span)
    ext = np.where(np.isin(rule, RULES), np.where(guard, near.sum(1), (1 << span) - 1), 0)

    return pd.DataFrame({
        "valid_years": src | ext, "rule": rule, "height_guard": guard,
        "erode_px": np.where(rule == "R1", p.r1_erode_px, 0),
        "bld_area0": bld_area0, "bld_area1": bld_area1, "n_bld0": n_bld0, "n_bld1": n_bld1,
        "n_deleted": n_deleted, "n_added": n_added, "boosted": boosted, "heritage": heritage,
        "height_tagged_frac": tagged_frac, "cell_n0": cell_n0, "cell_n1": cell_n1,
        "water_cover0": water_cover0, "water_cover1": water_cover1, "water_iou": water_iou,
        "lu_kind": lu_kind, "lu_cover": lu_cover, "lu_ha": lu_ha, "lu_iou": lu_iou,
    }, index=units.index)


# ── Feature loading (osm_history.py layout) ──────────────────────────────────

def load_osm_features(history_dir: Path, bbox_4326, year: int) -> gpd.GeoDataFrame | None:
    """Features of ``year`` from every cluster whose extent meets ``bbox_4326``.

    Layout: ``{history_dir}/extracts/extents/<cluster>.geojson`` and
    ``{history_dir}/features/<cluster>/<year>.parquet``. None if no cluster covers
    the box or a covering cluster lacks the year (no evidence -> degrade).
    """
    box = shapely.box(*bbox_4326)
    parts = []
    for ext in sorted((Path(history_dir) / "extracts" / "extents").glob("c*.geojson")):
        geom = shapely.geometry.shape(json.loads(ext.read_text())["geometry"])
        if not geom.intersects(box):
            continue
        f = Path(history_dir) / "features" / ext.stem / f"{year}.parquet"
        if not f.exists():
            return None
        parts.append(gpd.read_parquet(f))
    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True)
    return gpd.GeoDataFrame(out.drop_duplicates(["osm_type", "osm_id"]), crs=parts[0].crs)


def compute_change_mask(
    grid: gpd.GeoDataFrame, config: LczLabelConfig, aoi_name: str, *, force: bool = False
) -> pd.DataFrame:
    """Per-zone stability table (cached parquet) for the ``lcz_labels`` pipeline.

    ``grid`` is the block table (``block_id`` column, keyed on it) or the legacy
    320 m patch grid (``patch_id``/``dataset``). Zones carry no class here, so every
    rule is tried and the height guard covers every R2/R3 zone. The source year is
    ``config.label_year``. ``stable_2017_to_label_year`` = both years valid;
    ``change_score`` = the last-year building area mapped after the first year
    (1 - area0/area1; NaN without buildings or evidence).
    """
    block_mode = "block_id" in grid.columns
    stem = "change_blocks" if block_mode else "change"
    cache = config.cache_dir / aoi_name / f"{stem}_{config.config_hash}.parquet"
    if cache.exists() and not force:
        logger.info(f"[{aoi_name}] change-mask cache hit: {cache.name}")
        return pd.read_parquet(cache)

    p = config.change
    hdir = config.rasters.osm_history_dir
    first = last = None
    if hdir is not None and Path(hdir).is_dir():
        bbox = tuple(grid.to_crs(4326).total_bounds)
        first = load_osm_features(Path(hdir), bbox, p.first_year)
        last = load_osm_features(Path(hdir), bbox, p.last_year)
    if first is None or last is None:
        logger.warning(f"[{aoi_name}] no OSM history ({hdir}) — every zone keeps its source year")
    units = grid[["geometry"]].copy()
    units = units.to_crs(units.estimate_utm_crs()) if units.crs.is_geographic else units
    units["label_year"] = config.label_year
    if first is not None and last is not None:
        first, last = first.to_crs(units.crs), last.to_crs(units.crs)
    st = osm_stability(units, first, last, p)

    bit = lambda y: (st.valid_years.to_numpy() >> (y - p.first_year)) & 1  # noqa: E731
    score = np.full(len(st), np.nan)
    if "bld_area1" in st:
        with np.errstate(invalid="ignore", divide="ignore"):
            score = 1.0 - st.bld_area0.to_numpy() / st.bld_area1.to_numpy()
    if block_mode:
        ids = {"block_id": grid["block_id"].to_numpy()}
    else:
        ids = {"patch_id": grid["patch_id"].astype(str).to_numpy(),
               "dataset": grid.get("dataset", pd.Series(["unlabeled"] * len(grid))).to_numpy()}
    out = pd.DataFrame({**ids,
                        "stable_2017_to_label_year": (bit(2017) & bit(config.label_year)).astype(bool),
                        "change_score": score,
                        "valid_years": st.valid_years.to_numpy(), "rule": st.rule.to_numpy()})
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    logger.info(f"[{aoi_name}] change-mask: {int(out.stable_2017_to_label_year.sum())}/{len(out)} stable")
    return out


# ── S2.5 comparator: Google Open Buildings Temporal (never decides stability) ─

def export_google_temporal_ee(aoi_bbox, out_dir, years) -> str:
    """Documentation helper: the Earth Engine export for the temporal product.

    Not executed here (Earth Engine auth + long-running export). Run this snippet
    in an authenticated ``earthengine`` / ``geemap`` session to populate
    ``{out_dir}/{year}/built.tif`` used by :func:`google_temporal_comparator`::

        import ee; ee.Initialize()
        col = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1')
        region = ee.Geometry.Rectangle(list(aoi_bbox))
        for year in years:
            img = (col.filterDate(f'{year}-01-01', f'{year}-12-31')
                      .filterBounds(region).mosaic()
                      .select(['building_fractional_count', 'building_height']))
            ee.batch.Export.image.toDrive(
                image=img.clip(region), description=f'obt_{year}',
                folder='obt', scale=4, region=region, maxPixels=1e10).start()

    Coverage: Africa, South/SE Asia, Latin America (~2016-present).
    """
    return (f"See docstring: export {list(years)} of Google Open Buildings "
            f"Temporal for bbox {aoi_bbox} to {out_dir}")


def _height_class(h: float, config: LczLabelConfig) -> str:
    t = config.classification
    if not np.isfinite(h):
        return "none"
    if h >= t.height_high_min:
        return "high"
    if h >= t.height_mid_min:
        return "mid"
    if h > 0:
        return "low"
    return "nonbuilt"


def _sample_year(grid_ll: gpd.GeoDataFrame, year_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per-zone (built_fraction, mean_height) from a year's GeoTIFF(s).

    Returns NaN arrays if the directory is absent or has no readable tiles.
    """
    n = len(grid_ll)
    built = np.full(n, np.nan)
    height = np.full(n, np.nan)
    if year_dir is None or not Path(year_dir).is_dir():
        return built, height
    tifs = sorted(Path(year_dir).glob("*.tif"))
    if not tifs:
        return built, height
    for tif in tifs:
        with rasterio.open(tif) as src:
            sub = grid_ll.to_crs(src.crs)
            bands = src.read().astype(np.float64)
            if src.nodata is not None:
                bands[bands == src.nodata] = np.nan
            inv = ~src.transform
            h, w = bands.shape[1], bands.shape[2]
            nb = bands.shape[0]
            for i, geom in enumerate(sub.geometry):
                minx, miny, maxx, maxy = geom.bounds
                ca, ra = inv * (minx, miny)
                cb, rb = inv * (maxx, maxy)
                r0, r1 = int(np.floor(min(ra, rb))), int(np.ceil(max(ra, rb)))
                c0, c1 = int(np.floor(min(ca, cb))), int(np.ceil(max(ca, cb)))
                r0, r1, c0, c1 = max(r0, 0), min(r1, h), max(c0, 0), min(c1, w)
                if r1 <= r0 or c1 <= c0:
                    continue
                win = bands[:, r0:r1, c0:c1]
                b0 = win[0][np.isfinite(win[0])]
                if b0.size and np.isnan(built[i]):
                    built[i] = float(b0.mean())
                if nb > 1:
                    b1 = win[1][np.isfinite(win[1])]
                    if b1.size and np.isnan(height[i]):
                        height[i] = float(b1.mean())
    return built, height


def google_temporal_comparator(grid: gpd.GeoDataFrame, config: LczLabelConfig,
                               year0: int, year1: int) -> pd.DataFrame:
    """S2.5 comparator: built fraction / height class change between two years of the
    Google temporal product (``rasters.google_temporal_dir``). NaN without coverage.
    ``obt_stable`` iff |delta built| < ``built_delta_max`` and the height class held."""
    grid_ll = grid.to_crs("EPSG:4326")
    tdir = config.rasters.google_temporal_dir
    tdir = Path(tdir) if tdir is not None else None
    built0, h0 = _sample_year(grid_ll, tdir / str(year0) if tdir else None)
    built1, h1 = _sample_year(grid_ll, tdir / str(year1) if tdir else None)
    delta = np.abs(built1 - built0)
    same_h = np.array([_height_class(a, config) == _height_class(b, config) for a, b in zip(h0, h1)])
    with np.errstate(invalid="ignore"):
        stable = (delta < config.change.built_delta_max) & same_h
    return pd.DataFrame({"built0": built0, "built1": built1, "height0": h0, "height1": h1,
                         "obt_delta_built": delta, "obt_stable": stable}, index=grid.index)
