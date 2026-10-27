"""WUDAPT polygons for the multitemporal map (PLAN-multitemporal.md, S1.2.1).

Shared by the split designer (``src/design_global_splits.py``) and the stage-1
label build, so both see exactly the same polygons:

* :func:`filter_polygons` applies the hard filters of the "WUDAPT polygon
  filtering" table: Generator QC step 1 re-derived on true metric geometry
  (area >= 4 ha and shape < 3), area <= 100 km2, submission ``oa`` >= 0.50, and
  the quarantine list. ``qc_step2/3`` stay soft (weights, not filters). Every
  step is recorded in an attrition table per class x region.
* :func:`core_reduce` shrinks polygons > 1.5 km2 to a ~350 m-radius core around
  their pole of inaccessibility, as the LCZ Generator does before classifying.

Unlike :mod:`lcz_wudapt.qc` this works on the WHOLE cleaned corpus, ``_rural``
polygons included, and projects each polygon to its own UTM zone rather than
one zone per AOI (rural polygons span the globe). ``pid`` is the row position
in the cleaned parquet, so every downstream table joins back to it.
"""

from __future__ import annotations

import functools
import importlib.util
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger
from shapely.ops import polylabel

from .config import QcRules
from .qc import shape_index, submission_gates
from .splits import region_for


@dataclass(frozen=True)
class HardFilters:
    min_area_km2: float = 0.04       # Generator QC step 1 (4 ha)
    max_shape: float = 3.0           # Generator QC step 1
    max_area_km2: float = 100.0      # removes city-scale boxes only
    min_oa: float = 0.50             # Bechtel et al. 2019 floor
    quarantine: tuple[str, ...] = ("tehran",)   # AOI-key substrings
    core_min_km2: float = 1.5        # polygons above this are reduced to a core
    core_radius_m: float = 350.0


def utm_epsg(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """WGS84 / UTM EPSG code of each point (326xx north, 327xx south)."""
    zone = np.clip(np.floor((np.asarray(lon) + 180.0) / 6.0).astype(int) + 1, 1, 60)
    return np.where(np.asarray(lat) >= 0, 32600, 32700) + zone


def _per_utm(gdf: gpd.GeoDataFrame, fn) -> pd.DataFrame:
    """Apply ``fn(projected_gdf) -> DataFrame`` per local UTM zone, re-indexed like gdf."""
    pts = gdf.geometry.representative_point()
    epsg = utm_epsg(pts.x.to_numpy(), pts.y.to_numpy())
    frames = []
    for code in np.unique(epsg):
        sub = gdf[epsg == code].to_crs(int(code))
        bad = ~sub.geometry.is_valid
        if bool(bad.any()):
            sub.loc[bad, "geometry"] = shapely.make_valid(sub.loc[bad, "geometry"].values)
        frames.append(fn(sub))
    return pd.concat(frames).reindex(gdf.index)


def metric_geometry(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """``area_km2_utm``, ``perimeter_m``, ``shape_utm`` in each polygon's own UTM zone."""
    def fn(p):
        area, per = p.geometry.area.to_numpy(), p.geometry.length.to_numpy()
        return pd.DataFrame({"area_km2_utm": area / 1e6, "perimeter_m": per,
                             "shape_utm": shape_index(area, per)}, index=p.index)
    return _per_utm(gdf, fn)


def core_reduce(gdf: gpd.GeoDataFrame, rules: HardFilters = HardFilters()) -> gpd.GeoSeries:
    """Geometry with polygons > ``core_min_km2`` cut to ``polygon ∩ disc(polylabel, r)``.

    Small polygons pass through unchanged. Returned in the input CRS (EPSG:4326).
    """
    area = gdf["area_km2_utm"] if "area_km2_utm" in gdf else metric_geometry(gdf)["area_km2_utm"]
    big = (area > rules.core_min_km2).to_numpy()
    out = gdf.geometry.copy()
    if not big.any():
        return out

    def fn(p):
        cores = []
        for g in p.geometry.values:
            parts = list(g.geoms) if hasattr(g, "geoms") else [g]
            poly = max(parts, key=lambda q: q.area)   # pole of the largest part
            centre = polylabel(poly, tolerance=10.0)
            cores.append(g.intersection(centre.buffer(rules.core_radius_m)))
        reduced = gpd.GeoSeries(cores, index=p.index, crs=p.crs).to_crs(gdf.crs)
        return pd.DataFrame({"geometry": reduced.values}, index=p.index)

    reduced = _per_utm(gdf[big], fn)
    out.loc[big] = reduced["geometry"].values
    logger.info(f"core reduction: {int(big.sum()):,} polygons > {rules.core_min_km2} km2 "
                f"cut to a {rules.core_radius_m:g} m core")
    return out


def filter_polygons(clean: gpd.GeoDataFrame, rules: HardFilters = HardFilters(),
                    ) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Apply the stage-1 hard filters. Returns ``(kept, attrition)``.

    ``kept`` carries ``pid`` (row position in ``clean``), ``region``, the metric
    columns, ``qc1`` and ``gate_oa``. ``attrition`` is long format: step, class,
    region, polygons, km2 -- the survivors after each step.
    """
    gdf = clean.reset_index(drop=True).copy()
    gdf["pid"] = np.arange(len(gdf), dtype="int64")
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    gdf = gdf[gdf["class"].between(1, 17) & gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf = pd.concat([gdf, metric_geometry(gdf)], axis=1)
    gdf["region"] = [region_for(i) for i in gdf["iso"]]
    qc_rules = QcRules(min_area_km2=rules.min_area_km2, max_shape=rules.max_shape, min_oa=rules.min_oa)
    gdf = pd.concat([gdf, submission_gates(gdf, qc_rules)[["acc", "class_f1", "gate_oa"]]], axis=1)
    gdf["qc1"] = (gdf["area_km2_utm"] >= rules.min_area_km2) & (gdf["shape_utm"] < rules.max_shape)

    pats = [q.lower() for q in rules.quarantine]
    quarantined = gdf["aoi"].astype(str).str.lower().apply(lambda a: any(q in a for q in pats))
    steps = [
        ("input", np.ones(len(gdf), bool)),
        ("qc1: area>=4ha & shape<3", gdf["qc1"].to_numpy(bool)),
        (f"area<={rules.max_area_km2:g}km2", (gdf["area_km2_utm"] <= rules.max_area_km2).to_numpy()),
        (f"oa>={rules.min_oa:g}", gdf["gate_oa"].to_numpy(bool)),
        ("quarantine", ~quarantined.to_numpy()),
    ]
    keep = np.ones(len(gdf), bool)
    rows = []
    for name, m in steps:
        keep &= m
        s = gdf[keep].groupby(["class", "region"]).agg(polygons=("pid", "size"), km2=("area_km2_utm", "sum"))
        rows.append(s.reset_index().assign(step=name))
        logger.info(f"filter {name:<28} keeps {int(keep.sum()):>8,} polygons "
                    f"({gdf.loc[keep, 'area_km2_utm'].sum():,.0f} km2)")
    attrition = pd.concat(rows, ignore_index=True)[["step", "class", "region", "polygons", "km2"]]
    return gpd.GeoDataFrame(gdf[keep], geometry="geometry", crs=4326), attrition


@functools.lru_cache(maxsize=1)
def similarity_matrix() -> np.ndarray:
    """Bechtel et al. (2020) 17x17 LCZ similarity, via ``src/training/lcz_metrics.py``.

    Loaded by file path: importing the ``training`` package would pull in torch.
    """
    path = Path(__file__).resolve().parents[1] / "src" / "training" / "lcz_metrics.py"
    spec = importlib.util.spec_from_file_location("_lcz_metrics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_similarity_matrix()


def set_min_similarity(order: np.ndarray, set_size: np.ndarray, sim: np.ndarray) -> np.ndarray:
    """Minimum pairwise similarity within each pixel's set (1.0 for hard labels).

    ``order`` is ``(k, n)`` 0-based classes, best first; the set is the first
    ``set_size`` rows of each column.
    """
    k, n = order.shape
    out = np.ones(n, dtype=np.float32)
    for i in range(k):
        for j in range(i + 1, k):
            both = (set_size > j)
            if both.any():
                s = sim[order[i, both], order[j, both]].astype(np.float32)
                out[both] = np.minimum(out[both], s)
    return out
