"""PLAN-multitemporal stage 3: the global LCZ map series, 2018-2025.

Subcommands (each writes under ``--out``, default ``${DATA_DIR}/output/lcz_multitemporal/global/v1.0``)::

    global_maps.py freeze                   # S3.0.1 -> release.json (model, settings, code, store)
    global_maps.py domain [--min-pop 1e5 --buffer-km 5]
                                            # S3.2.1 -> domain.parquet, tiles.parquet, domain_report.md

**Grid (S3.1.2).** One 100 m grid per UTM zone, in the store's own zone CRS (EPSG:326zz,
used for both hemispheres, as the store does), with cell edges at multiples of 100 m: they
fall on the store's 10 m lattice lines (x0 = 163,840 m), so every 100 m cell is exactly
10 x 10 embedding pixels and the 9 ha rule and every area are exact. The grid is cut into
tiles of ``TILE_CELLS`` x ``TILE_CELLS`` cells (51.2 km); tile ``z32_+0003_+0105`` has its
upper-left corner at x = 3 x 51,200 m, y = 106 x 51,200 m. A location belongs to the zone
whose nominal 6° slab holds its longitude, so tiles of neighbouring zones never map the
same ground twice.

**Domain (S3.2, D11).** GUPPD v1 urban centres (``SMOD_LEVEL`` 30) with at least
``--min-pop`` people in 2020, buffered by ``--buffer-km`` in EPSG:6933; plus every val /
test-A / test-B label unit (buffered 1 km) and the 27 areas already mapped. GUPPD derives
from GHSL: it decides *where* to map, never a label or a prediction (D5, D11).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))
from utils.paths import DATA_DIR  # noqa: E402

MT = Path(DATA_DIR) / "output/lcz_multitemporal"
DEFAULT_OUT = MT / "global/v1.0"
GUPPD = Path(DATA_DIR) / "input/NASA/GUPPD/urbanspatial-guppd-v1-gpkg.gpkg"
FOOTPRINTS = Path(DATA_DIR) / "input/GeoTessera/v1.1-dclimate_windows/footprints.parquet"
MAPPED = [MT / "maps/stage2/r2/aoi_list.tsv", REPO / "diagnostics/multitemporal_s25/extra_aois.tsv"]
SEEDS = [MT / f"seg_runs/s13b-r2-unet-small-s{i}" for i in range(3)]
CALIB = MT / "seg_runs/s14-r2-ens3-calib/temperature.json"
CELL_M = 100.0
TILE_CELLS = 512
TILE_M = CELL_M * TILE_CELLS
EQUAL_AREA = "EPSG:6933"
BLEND_DEG = 0.5            # infer_roi.TileProbSource.zone_blend_deg
GPU_KM2_YEARS_PER_HOUR = 21_000.0   # whole-cell bbox runs on one T4 (12 S2.5 areas); superseded by:
SECONDS_PER_CELL = 7.2              # measured, masked reads, idle T4 (S3.1.5); ~15 on the busy T4 or a CPU worker
READ_BLOCK_PX = 64                  # masked-read block (10 m px), a multiple of the store's 32 px chunks
WINDOW_M = 1_280.0                  # one 128 px window of context around the domain


def masked_read_km2(geom, tile_box) -> float:
    """Area streamed for a tile's domain part with domain-masked reads (S3.1.5): every
    ``READ_BLOCK_PX`` lattice block within one window of the domain. Tiles are a whole
    number of blocks, so the block grid is the tile's own. (Cells near a zone boundary read
    one ramp more and twice over; ``domain_tiles`` scales by the boundary share.)"""
    import rasterio.features
    import shapely
    from rasterio.transform import from_origin

    blk = READ_BLOCK_PX * 10.0
    n = int(round(TILE_M / blk))
    minx, _, _, maxy = tile_box.bounds
    g = shapely.intersection(shapely.buffer(geom, WINDOW_M, quad_segs=4), tile_box)
    if g.is_empty:
        return 0.0
    hit = rasterio.features.rasterize([(g, 1)], out_shape=(n, n), transform=from_origin(minx, maxy, blk, blk),
                                      fill=0, all_touched=True, dtype="uint8")
    return float(hit.sum() * blk * blk / 1e6)


def zone_crs(zone: int) -> str:
    return f"EPSG:{32600 + zone}"


def tile_id(zone: int, ix: int, iy: int) -> str:
    return f"z{zone:02d}_{ix:+05d}_{iy:+05d}"


def tile_bounds(ix: int, iy: int) -> tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy) of a tile in its zone CRS; iy counts tiles down from y = iy * TILE_M."""
    return ix * TILE_M, (iy - 1) * TILE_M, (ix + 1) * TILE_M, iy * TILE_M


def zone_slab(zone: int):
    from shapely.geometry import box

    w = -180.0 + 6.0 * (zone - 1)
    return box(w, -84.0, w + 6.0, 84.0)


# ── embedding sidecar basis (user, 2026-11-23: "sidecar yes") ─────────────────

EMBED_K = 32                         # principal components per 100 m cell: 88% of the variance of
                                     # cell means (16: 73%); ~20 GB for the v1 domain, 8 years
WINDOWS = Path(DATA_DIR) / "input/GeoTessera/v1.1-dclimate_windows"


def load_basis(out: Path) -> dict | None:
    f = out / "embed_basis.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}


def cmd_basis(args) -> None:
    """Fit the sidecar's PCA basis once, on 100 m cell means of real embeddings.

    Cells are 10 x 10 blocks of the stored label windows (all splits, unsupervised: no label
    is read), ``--per-year`` windows for each year 2018-2025, ``--cells`` blocks each. The
    basis is fixed for a release; its SHA-256 goes into ``release.json``."""
    from datasets.label_windows import Window, dequantise, load_manifest, open_window

    rng = np.random.default_rng(args.seed)
    # the label windows plus the extra-year windows of S2.1 (balanced over 2018-2025)
    man = pd.concat([load_manifest(WINDOWS), pd.read_parquet(WINDOWS / "windows_extend.parquet")], ignore_index=True)
    man = man[(man.height >= 20) & (man.width >= 20)]
    vecs = []
    for y in YEARS:
        cand = man[man.year == y]
        pick = cand.iloc[rng.permutation(len(cand))[: args.per_year]]
        for r in pick.itertuples():
            w = Window.from_row(r)
            if not w.is_complete(WINDOWS):
                continue
            emb, scales = open_window(w, WINDOWS)
            for _ in range(args.cells):
                i, j = rng.integers(0, w.height - 10), rng.integers(0, w.width - 10)
                blk = dequantise(emb[i:i + 10, j:j + 10], scales[i:i + 10, j:j + 10])     # (128, 10, 10)
                if np.isfinite(blk).all():
                    vecs.append(blk.reshape(blk.shape[0], -1).mean(1))
        print(f"basis: {y} -> {len(vecs):,} cells", flush=True)
    X = np.stack(vecs).astype(np.float64)
    mean = X.mean(0)
    _, sv, vt = np.linalg.svd(X - mean, full_matrices=False)
    k = args.components
    comps = vt[:k]
    var = sv ** 2 / (len(X) - 1)
    cum = np.cumsum(var) / var.sum()
    print("cumulative variance: " + ", ".join(f"{n}: {cum[n - 1]:.1%}" for n in (8, 16, 24, 32, 48, 64)))
    pcs = (X - mean) @ comps.T
    scale = np.quantile(np.abs(pcs), 0.999, axis=0) / 127.0          # int8, clipped beyond q99.9
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "embed_basis.npz", mean=mean.astype(np.float32), comps=comps.astype(np.float32),
             scale=scale.astype(np.float32), explained=(var[:k] / var.sum()).astype(np.float32),
             n_cells=np.array(len(X)))
    print(f"{len(X):,} cells; {k} components explain {var[:k].sum() / var.sum():.1%} of the variance "
          f"of 100 m cell means; first five {np.round(var[:5] / var.sum(), 3).tolist()}")


# ── freeze (S3.0.1) ──────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_freeze(args) -> None:
    import urllib.request

    from geotessera.registry import zarr_store_url
    import geotessera

    args.out.mkdir(parents=True, exist_ok=True)
    rec = {"release": args.out.name, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    rec["model"] = {"name": "R2 U-Net small, 3-seed ensemble (GATE S1.3, GATE S2.4)",
                    "members": [{"run": s.name, "checkpoint": str(next(s.glob("*-best.pt"))),
                                 "sha256": _sha256(next(s.glob("*-best.pt")))} for s in SEEDS],
                    "temperature": json.loads(CALIB.read_text())["temperature"]}
    rec["inference"] = {"embedding": "tesserav1.1_dclimate", "years": list(range(2018, 2026)),
                        "target_res_m": CELL_M, "aggregate": "gaussian", "window_px": 128,
                        "cell_halo_px": "one window", "zone_blend": True, "zone_blend_deg": BLEND_DEG}
    rec["smoothing"] = {"moves": "growth", "bar": 3.0, "stay": None, "min_change_ha": 9.0,
                        "status": "GATE S2.5 (2026-11-23): bar 3 by the pre-registered rule, user's accuracy "
                                  "of change 0.90 [0.75, 0.98] on the 15 representative areas"}
    basis = args.out / "embed_basis.npz"
    rec["embed_sidecar"] = ({"file": basis.name, "sha256": _sha256(basis),
                             "components": int(len(load_basis(args.out)["comps"])),
                             "explained": float(load_basis(args.out)["explained"].sum()),
                             "output": f"<tile>_<year>_emb{len(load_basis(args.out)['comps'])}.tif, int8 x scale, nodata -128"}
                            if basis.exists() else None)
    rec["grid"] = {"crs": "EPSG:326zz per UTM zone (the store's zone CRS)", "cell_m": CELL_M,
                   "tile_cells": TILE_CELLS, "origin": "cell edges at multiples of 100 m"}
    url = zarr_store_url("v1.1", "dclimate")
    store = {"url": url, "geotessera": geotessera.__version__}
    try:
        r = urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/zarr.json", method="HEAD"), timeout=30)
        store |= {"zarr_json_etag": r.headers.get("ETag"), "zarr_json_last_modified": r.headers.get("Last-Modified")}
    except Exception as e:  # noqa: BLE001 — recorded, not fatal
        store["etag_error"] = str(e)
    rec["store"] = store
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()  # noqa: E731
    rec["code"] = {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                   "dirty_paths": [line[3:] for line in git("status", "--porcelain").splitlines()
                                   if line[3:].startswith(("src/", "lcz_", "tests/"))]}
    (args.out / "release.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))


# ── domain (S3.2.1) ──────────────────────────────────────────────────────────

def _mapped_areas():
    import geopandas as gpd
    from shapely.geometry import box

    rows = []
    for f in MAPPED:
        for line in f.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].count(",") == 3:
                rows.append({"name": parts[0], "geometry": box(*map(float, parts[1].split(",")))})
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


PILOT_EXTRA = [REPO / "diagnostics/multitemporal_s31/seam_cities.tsv"]
PILOT_DENSE = {"Rhine_Ruhr": (6.40, 51.00, 7.80, 51.75)}     # dense, overlapping buffers, crosses 6°E


def _bbox_rows(files, extra=None):
    import geopandas as gpd
    from shapely.geometry import box

    rows = [{"name": k, "geometry": box(*v)} for k, v in (extra or {}).items()]
    for f in files:
        for line in f.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].count(",") == 3:
                rows.append({"name": parts[0], "geometry": box(*map(float, parts[1].split(",")))})
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def build_domain(min_pop: float, buffer_km: float, pilot: bool = False):
    """Dissolved domain parts in EPSG:4326, with the GUPPD ISO/region of their largest urban centre.

    ``pilot`` (S3.3): only the test-A / test-B units (+300 m), the S3.1.1 zone-boundary cities and
    one dense region. Per-cell predictions do not depend on the domain's extent (masked reads
    are exact inside it), so the pilot scores what the full run will produce there."""
    import geopandas as gpd
    import pyogrio
    import shapely

    from lcz_wudapt.splits import ISO_TO_REGION

    g = pyogrio.read_dataframe(GUPPD, layer="urbanspatial_guppd_v1_polygons",
                               columns=["SMOD_LEVEL", "SMOD_ID", "ISO", "JRC_NAME_MAIN", "GHSPOP_R23_2020"])
    g = g[(g.SMOD_LEVEL.astype(int) == 30) & (g.GHSPOP_R23_2020 >= min_pop)].to_crs(EQUAL_AREA)
    centres = g.copy()
    fp = gpd.read_parquet(FOOTPRINTS, columns=["split", "geometry"])
    fp = fp[fp.split.isin(["test_A", "test_B"] if pilot else ["val", "test_A", "test_B"])].to_crs(EQUAL_AREA)
    parts = [shapely.buffer(fp.geometry.values, 300.0 if pilot else 1000.0, quad_segs=2)]
    if pilot:
        parts.append(_bbox_rows(PILOT_EXTRA, PILOT_DENSE).to_crs(EQUAL_AREA).geometry.values)
    else:
        parts.append(shapely.buffer(shapely.simplify(g.geometry.values, 100.0), buffer_km * 1000.0, quad_segs=4))
        parts.append(_mapped_areas().to_crs(EQUAL_AREA).geometry.values)
    union = shapely.union_all(np.concatenate(parts))
    d = gpd.GeoDataFrame(geometry=list(shapely.get_parts(union)), crs=EQUAL_AREA)
    # what each part holds: evaluation units (run first, S3.3) and urban population (run order, S3.4)
    ev = gpd.GeoDataFrame(geometry=fp.geometry.values, crs=EQUAL_AREA)
    d["eval"] = d.index.isin(gpd.sjoin(d, ev, predicate="intersects").index)
    pts = gpd.GeoDataFrame({"pop": centres.GHSPOP_R23_2020.values},
                           geometry=centres.geometry.representative_point().values, crs=EQUAL_AREA)
    d["pop"] = gpd.sjoin(pts, d[["geometry"]], predicate="within").groupby("index_right")["pop"].sum() \
        .reindex(d.index).fillna(0.0).values
    d["km2"] = d.area / 1e6
    # each part's country/region: that of the most populous urban centre inside it (else the nearest)
    j = gpd.sjoin_nearest(d, centres[["ISO", "JRC_NAME_MAIN", "GHSPOP_R23_2020", "geometry"]], how="left")
    j = j.sort_values("GHSPOP_R23_2020", ascending=False).groupby(level=0).first()
    d["iso"], d["main_city"] = j.ISO.reindex(d.index).values, j.JRC_NAME_MAIN.reindex(d.index).values
    d["region"] = d.iso.map(ISO_TO_REGION).fillna("Unknown")
    return d.to_crs("EPSG:4326"), len(centres)


def domain_tiles(domain_4326):
    """Tiles of the per-zone 100 m grids that the domain touches, with the area they hold."""
    import geopandas as gpd
    import shapely
    from shapely.geometry import box

    rows = []
    geoms = domain_4326.geometry.values
    region = domain_4326.region.values
    is_eval, pop = domain_4326["eval"].values, domain_4326["pop"].values
    for zone in range(1, 61):
        slab = zone_slab(zone)
        sel = shapely.intersects(geoms, slab)
        if not sel.any():
            continue
        part = gpd.GeoDataFrame({"region": region[sel], "eval": is_eval[sel], "pop": pop[sel]},
                                geometry=shapely.intersection(geoms[sel], slab), crs="EPSG:4326").to_crs(zone_crs(zone))
        part = part[~part.is_empty]
        minx, miny, maxx, maxy = part.total_bounds
        tree = shapely.STRtree(part.geometry.values)
        for ix in range(math.floor(minx / TILE_M), math.floor(maxx / TILE_M) + 1):
            for iy in range(math.floor(miny / TILE_M) + 1, math.floor(maxy / TILE_M) + 2):
                tb = box(*tile_bounds(ix, iy))
                hit = tree.query(tb, predicate="intersects")
                if not len(hit):
                    continue
                inter = shapely.intersection(part.geometry.values[hit], tb)
                areas = shapely.area(inter)
                if areas.sum() <= 0:
                    continue
                reg = pd.Series(areas, index=part.region.values[hit]).groupby(level=0).sum().idxmax()
                # a part's population, shared over its tiles by area
                share = areas / shapely.area(part.geometry.values[hit])
                u = shapely.union_all(inter)
                masked = masked_read_km2(u, tb)
                ll = gpd.GeoSeries([u], crs=zone_crs(zone)).to_crs("EPSG:4326")
                rows.append({"tile": tile_id(zone, ix, iy), "zone": zone, "ix": ix, "iy": iy,
                             "domain_km2": float(areas.sum() / 1e6), "masked_km2": masked, "region": reg,
                             "eval": bool(part["eval"].values[hit][areas > 0].any()),
                             "pop": float((part["pop"].values[hit] * share).sum()),
                             "bbox": ",".join(f"{v:.5f}" for v in ll.total_bounds), "geometry": ll.iloc[0]})
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def read_cells(tiles) -> pd.DataFrame:
    """The 0.1° store cells each tile's domain part touches: what inference actually reads."""
    import shapely
    from shapely.geometry import box

    out = []
    for t in tiles.itertuples():
        g = t.geometry
        w, s, e, n = g.bounds
        cols = range(math.floor(w * 10), math.floor(e * 10) + 1)
        rows_ = range(math.floor(s * 10), math.floor(n * 10) + 1)
        boxes = [box(c / 10, r / 10, (c + 1) / 10, (r + 1) / 10) for c in cols for r in rows_]
        hit = shapely.intersects(np.array(boxes, dtype=object), g)
        for b, h in zip(boxes, hit):
            if h:
                lon = b.centroid.x
                west = -180.0 + 6.0 * (t.zone - 1)
                near = min(lon - 0.05 - west, west + 6.0 - (lon + 0.05)) < BLEND_DEG - 1e-9
                out.append({"tile": t.tile, "lon": lon, "lat": b.centroid.y, "blend": near})
    c = pd.DataFrame(out)
    c["km2"] = (0.1 * 111.32 * np.cos(np.radians(c.lat))) * (0.1 * 110.57)      # a 0.1° cell
    return c


def cmd_domain(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    dom, n_centres = build_domain(args.min_pop, args.buffer_km, args.pilot)
    dom.to_parquet(args.out / "domain.parquet")
    tiles = domain_tiles(dom)
    cells = read_cells(tiles)
    per = cells.groupby("tile").agg(cells=("km2", "size"), cell_km2=("km2", "sum"),
                                    blend_cells=("blend", "sum"))
    blend_km2 = cells[cells.blend].groupby("tile").km2.sum()
    tiles = tiles.join(per, on="tile")
    tiles["blend_km2"] = blend_km2.reindex(tiles.tile).fillna(0.0).values
    tiles["read_km2"] = tiles.cell_km2 + tiles.blend_km2           # boundary cells are read from both zones
    tiles["gpu_h_8y"] = tiles.read_km2 * 8 / GPU_KM2_YEARS_PER_HOUR
    blend_frac = (tiles.blend_km2 / tiles.cell_km2).fillna(0.0)
    tiles["masked_read_km2"] = tiles.masked_km2 * (1 + blend_frac)
    tiles["gpu_h_8y_masked"] = (tiles.cells + tiles.blend_cells) * SECONDS_PER_CELL * 8 / 3600
    tiles.to_parquet(args.out / "tiles.parquet")
    by = tiles.groupby("region").agg(tiles=("tile", "size"), domain_km2=("domain_km2", "sum"),
                                     read_km2=("read_km2", "sum"), gpu_h=("gpu_h_8y", "sum"),
                                     gpu_hm=("gpu_h_8y_masked", "sum")).sort_values("domain_km2", ascending=False)
    tot = tiles[["domain_km2", "cell_km2", "blend_km2", "read_km2", "gpu_h_8y", "masked_read_km2",
                 "gpu_h_8y_masked"]].sum()
    cells_100m = tot.domain_km2 * 100
    what = ("the S3.3 pilot: every test-A / test-B label unit (+300 m), the S3.1.1 zone-boundary "
            f"cities and {', '.join(PILOT_DENSE)}" if args.pilot else
            f"GUPPD v1 urban centres (SMOD 30) with ≥ {args.min_pop:,.0f} people in 2020 ({n_centres:,} centres), "
            f"buffered {args.buffer_km:g} km; plus every val / test-A / test-B label unit (+1 km) and the 27 mapped areas")
    L = [f"# S3.2.1 — map domain and budget ({args.out.name})", "",
         f"`src/global_maps.py --out {args.out.name} domain" + (" --pilot" if args.pilot else
                                                              f" --min-pop {args.min_pop:g} --buffer-km {args.buffer_km:g}") +
         f"`: {what}. Grid: 100 m per UTM zone, tiles of {TILE_CELLS} × {TILE_CELLS} cells ({TILE_M / 1000:.1f} km).", "",
         "| | value |", "|---|---|",
         f"| domain parts (dissolved) | {len(dom):,} |",
         f"| domain area | {tot.domain_km2:,.0f} km² ({cells_100m / 1e6:,.0f} M cells of 100 m per year) |",
         f"| tiles | {len(tiles):,} in {tiles.zone.nunique()} zones |",
         f"| 0.1° store cells read | {int(tiles.cells.sum()):,} ({tot.cell_km2:,.0f} km²) |",
         f"| of which read twice (within {BLEND_DEG}° of a zone boundary) | {int(tiles.blend_cells.sum()):,} "
         f"({tot.blend_km2:,.0f} km², +{tot.blend_km2 / tot.cell_km2:.0%}) |",
         f"| **GPU time, 8 years, one T4**, whole cells, at {GPU_KM2_YEARS_PER_HOUR:,.0f} km²-years/h | "
         f"**{tot.gpu_h_8y:,.0f} h = {tot.gpu_h_8y / 24:,.1f} days** |",
         f"| read with domain-masked blocks ({READ_BLOCK_PX} px blocks within one window, ×boundary share) | "
         f"{tot.masked_read_km2:,.0f} km² |",
         f"| **GPU time, 8 years, one idle T4, masked reads** ({SECONDS_PER_CELL:g} s per cell read, measured S3.1.5; "
         f"about 2x on a busy GPU or per CPU worker) | "
         f"**{tot.gpu_h_8y_masked:,.0f} h = {tot.gpu_h_8y_masked / 24:,.1f} days** |",
         f"| probability volumes, 17 × uint8, 8 years (uncompressed) | {cells_100m * 17 * 8 / 1e9:,.0f} GB |",
         "", "## By region", "",
         "| region | tiles | domain km² | read km², whole cells | GPU days, whole cells | GPU days, masked |",
         "|---|---|---|---|---|---|"]
    L += [f"| {r} | {int(v.tiles):,} | {v.domain_km2:,.0f} | {v.read_km2:,.0f} | {v.gpu_h / 24:,.1f} | "
          f"{v.gpu_hm / 24:,.1f} |" for r, v in by.iterrows()]
    L += ["", "The cost counts the 0.1° cells read, not the domain area: inference reads every cell the "
          "domain touches. Cells near a zone boundary are read twice (cross-zone blend, S3.1.1).", ""]
    (args.out / "domain_report.md").write_text("\n".join(L))
    print("\n".join(L))


# ── run (S3.1.3, S3.3, S3.4) ─────────────────────────────────────────────────

YEARS = list(range(2018, 2026))
EMB_CACHE = Path(DATA_DIR) / "input/GeoTessera/v1.1-dclimate_cache"


def load_tiles(out: Path):
    import geopandas as gpd

    return gpd.read_parquet(out / "tiles.parquet")


def run_order(tiles) -> list[str]:
    """Evaluation tiles first, then the rest by region in rotation, most populous first."""
    t = tiles.copy()
    t["rank"] = t.groupby(["eval", "region"])["pop"].rank(ascending=False, method="first")
    return t.sort_values(["eval", "rank", "region"], ascending=[False, True, True]).tile.tolist()


def read_manifest(out: Path) -> pd.DataFrame:
    """Latest record per (tile, year) from the append-only ``manifest.jsonl``."""
    empty = pd.DataFrame(columns=["tile", "year", "status"])
    files = [f for f in [out / "manifest.jsonl", *sorted(out.glob("manifest.*.jsonl"))]
             if f.exists() and f.stat().st_size > 0]
    if not files:
        return empty
    m = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    if not len(m):
        return empty
    # a tile-year done anywhere is done; otherwise the latest record wins
    m["_done"] = m.status == "done"
    return m.sort_values("_done", kind="stable").groupby(["tile", "year"], as_index=False).last().drop(columns="_done")


def tile_grid(zone: int, ix: int, iy: int):
    from rasterio.transform import from_origin

    minx, _, _, maxy = tile_bounds(ix, iy)
    return from_origin(minx, maxy, CELL_M, CELL_M), TILE_CELLS, TILE_CELLS


def domain_mask(geom_4326, zone: int, transform, shape) -> np.ndarray:
    """Cells of a tile grid whose centre lies in the tile's domain part (its zone slab only)."""
    import rasterio.features
    from pyproj import Transformer
    from shapely.ops import transform as shapely_transform

    g = shapely_transform(Transformer.from_crs("EPSG:4326", zone_crs(zone), always_xy=True).transform, geom_4326)
    return rasterio.features.rasterize([(g, 1)], out_shape=shape, transform=transform, fill=0,
                                       dtype="uint8").astype(bool)


def _rewrite(path: Path, arr: np.ndarray, profile: dict) -> str:
    import rasterio

    prof = {**profile, "count": arr.shape[0], "compress": "deflate", "tiled": True,
            "blockxsize": 256, "blockysize": 256}
    with rasterio.open(path, "w", **prof) as d:
        d.write(arr)
    return _sha256(path)


def run_tile_year(model, device, t, year: int, out: Path, fine: bool, mask: bool = True,
                  basis: dict | None = None) -> dict:
    """One tile-year: inference on the tile's exact grid, then masked to its domain part."""
    import rasterio

    from infer_roi import infer_roi

    transform, H, W = tile_grid(t.zone, t.ix, t.iy)
    d = out / "tiles" / t.tile
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{t.tile}_{year}_raw.tif"
    infer_roi(model, "unet", "tesserav1.1_dclimate", EMB_CACHE, tuple(map(float, t.bbox.split(","))), f,
              patch_size=128, overlap=64, batch_size=16, device=device, out_crs=zone_crs(t.zone),
              year=str(year), city_name=t.tile, target_res_m=CELL_M, aggregate="gaussian",
              write_native=fine, save_probs=True, roi_geom_4326=t.geometry,
              read_geom_4326=t.geometry if mask else None,
              out_grid=(transform, H, W), write_png=False,
              embed_basis=basis, embed_out=(d / f"{t.tile}_{year}_emb{len(basis['comps'])}.tif") if basis else None)
    m = domain_mask(t.geometry, t.zone, transform, (H, W))
    if basis:
        fe = d / f"{t.tile}_{year}_emb{len(basis['comps'])}.tif"
        with rasterio.open(fe) as src:
            emb, eprof = src.read(), src.profile
        emb[:, ~m] = -128
        _rewrite(fe, emb, eprof)
    fp = f.with_name(f.stem + "_probs.tif")
    with rasterio.open(f) as src:
        cls, prof = src.read(), src.profile
    with rasterio.open(fp) as src:
        probs, pprof = src.read(), src.profile
    cls[:, ~m], probs[:, ~m] = 0, 0
    _rewrite(f, cls, prof)
    sha = _rewrite(fp, probs, pprof)
    return {"cells": int(m.sum()), "valid_share": float((cls[0][m] > 0).mean()) if m.any() else 0.0,
            "probs_sha256": sha}


def claim(claim_dir: Path, tile: str, year: int) -> bool:
    """Take one tile-year for this worker (atomic create); False if another worker has it.

    Workers sharing a claim directory walk the same run order and each runs what it claims
    first, so they stay balanced to the end. A claim outlives a crash: run once more without
    ``--claim-dir`` (or with a fresh one) to pick up anything claimed but not done.
    """
    try:
        fd = os.open(claim_dir / f"{tile}_{year}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
    os.close(fd)
    return True


def cmd_run(args) -> None:
    import time

    import torch
    from loguru import logger

    from infer_roi import load_seed_runs
    from utils.runtime import resolve_device

    tiles = load_tiles(args.out).set_index("tile", drop=False)
    order = args.tiles or run_order(tiles[tiles["eval"]] if args.eval_only else tiles)
    if args.limit:
        order = order[: args.limit]
    shard_i, shard_n = (int(x) for x in args.shard.split("/")) if args.shard else (0, 1)
    order = order[shard_i::shard_n]
    years = args.years or YEARS
    man = read_manifest(args.out)
    done = set(map(tuple, man[man.status == "done"][["tile", "year"]].values)) if len(man) else set()
    todo = [(tl, y) for tl in order for y in years if (tl, y) not in done]
    logger.info(f"{len(todo)} tile-years to run ({len(done)} done) over {len(order)} tiles")
    if not todo:
        return
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    T = json.loads(CALIB.read_text())["temperature"]
    model, _ = load_seed_runs(SEEDS, "tesserav1.1_dclimate", device, T)
    basis = load_basis(args.out)                 # the embedding sidecar is written when a basis is there
    logger.info(f"embedding sidecar: {len(basis['comps'])} components" if basis else "no embedding sidecar")
    if args.worker:
        name = f"manifest.{args.worker}.jsonl"
    else:
        name = "manifest.jsonl" if shard_n == 1 else f"manifest.shard{shard_i}of{shard_n}.jsonl"
    log = open(args.out / name, "a")
    if args.claim_dir:
        args.claim_dir.mkdir(parents=True, exist_ok=True)
    for k, (tl, year) in enumerate(todo):
        if args.claim_dir and not claim(args.claim_dir, tl, year):
            continue
        t = tiles.loc[tl]
        rec = {"tile": tl, "year": year, "zone": int(t.zone), "region": t.region, "masked": not args.no_mask,
               "device": device.type,
               "read_km2": float(t.masked_read_km2 if not args.no_mask else t.read_km2),
               "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        t0 = time.time()
        for attempt in range(1, 4):            # the store sometimes times out (S2.4)
            try:
                rec |= run_tile_year(model, device, t, year, args.out, args.fine, not args.no_mask, basis)
                rec |= {"status": "done", "tries": attempt}
                break
            except Exception as e:  # noqa: BLE001 — recorded in the manifest, then retried
                rec |= {"status": "failed", "tries": attempt, "error": f"{type(e).__name__}: {e}"[:500]}
                logger.warning(f"{tl} {year} attempt {attempt}: {rec['error']}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        rec["seconds"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        logger.info(f"[{k + 1}/{len(todo)}] {tl} {year} {rec['status']} {rec['seconds']} s")
    log.close()


# ── smooth (S3.1.2 cross-tile 9 ha rule, S3.1.4 QA layer) ─────────────────────

def _neighbour_strip(out: Path, tiles, zone: int, ix: int, iy: int, dx: int, dy: int, m: int,
                     years: list[int]) -> np.ndarray | None:
    """The ``m``-cell strip of a same-zone neighbour tile that borders (ix, iy); None if unmapped."""
    import rasterio
    from rasterio.windows import Window

    nb = tile_id(zone, ix + dx, iy - dy)          # dy = +1 is the tile below (south)
    if nb not in tiles.index:
        return None
    rows = slice(0, TILE_CELLS) if dy == 0 else (slice(0, m) if dy == 1 else slice(TILE_CELLS - m, TILE_CELLS))
    cols = slice(0, TILE_CELLS) if dx == 0 else (slice(0, m) if dx == 1 else slice(TILE_CELLS - m, TILE_CELLS))
    win = Window(cols.start, rows.start, cols.stop - cols.start, rows.stop - rows.start)
    vols = []
    for y in years:
        f = out / "tiles" / nb / f"{nb}_{y}_raw_probs.tif"
        if not f.exists():
            raise FileNotFoundError(f)
        with rasterio.open(f) as d:
            vols.append(d.read(window=win))
    return np.stack(vols)


def smooth_tile(out: Path, tiles, t, years: list[int], settings: dict) -> dict:
    import rasterio

    from temporal_maps import FLOOR, drop_small_changes
    from utils.lcz_temporal import MOVES, viterbi

    min_cells = int(round(settings["min_change_ha"] * 1e4 / CELL_M ** 2))
    m = max(min_cells, 1)       # a patch reaching past an m-cell ring already has >= m cells: exact
    N, T = TILE_CELLS, len(years)
    vol = np.zeros((T, 17, N + 2 * m, N + 2 * m), np.uint8)
    for k, y in enumerate(years):
        with rasterio.open(out / "tiles" / t.tile / f"{t.tile}_{y}_raw_probs.tif") as d:
            vol[k, :, m:m + N, m:m + N] = d.read()
            prof = d.profile
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            s = _neighbour_strip(out, tiles, t.zone, t.ix, t.iy, dx, dy, m, years)
            if s is None:
                continue
            r0 = 0 if dy == -1 else (m if dy == 0 else m + N)
            c0 = 0 if dx == -1 else (m if dx == 0 else m + N)
            vol[:, :, r0:r0 + s.shape[2], c0:c0 + s.shape[3]] = s
    have = vol.sum(1) > 0                                         # (T, H, W): year observed
    any_year = have.any(0)
    Hb = Wb = N + 2 * m
    path = np.zeros((T, Hb, Wb), np.uint8)
    const = np.zeros((Hb, Wb), np.uint8)
    kw = MOVES[settings["moves"]]
    for r0 in range(0, Hb, 64):
        r1 = min(Hb, r0 + 64)
        p = vol[:, :, r0:r1].astype(np.float32) / 255.0
        if settings.get("bar") is not None:
            dec = viterbi(p.reshape(T, 17, -1), bar=settings["bar"], **kw)
        else:
            dec = viterbi(p.reshape(T, 17, -1), settings["stay"], **kw)
        path[:, r0:r1] = dec.reshape(T, r1 - r0, Wb) + 1
        const[r0:r1] = np.log(np.maximum(p, FLOOR)).sum(0).argmax(0) + 1
    path[:, ~any_year] = 0
    const[~any_year] = 0
    reverted = drop_small_changes(path, const, min_cells)
    path, have = path[:, m:m + N, m:m + N], have[:, m:m + N, m:m + N]
    path[:, ~have.any(0)] = 0
    diff = np.diff(path.astype(np.int16), axis=0) != 0
    n_changes = diff.sum(0).astype(np.uint8)
    first = np.where(diff.any(0), np.array(years[1:])[diff.argmax(0)] - 2000, 0).astype(np.uint8)
    n_valid = have.sum(0).astype(np.uint8)
    bits = (have.astype(np.uint16) << np.arange(T, dtype=np.uint16)[:, None, None]).sum(0).astype(np.uint8)
    d = out / "tiles" / t.tile
    base = {k: v for k, v in prof.items() if k not in ("count", "dtype", "nodata")}
    _rewrite(d / f"{t.tile}_lcz_{years[0]}-{years[-1]}.tif", path, {**base, "dtype": "uint8", "nodata": 0})
    _rewrite(d / f"{t.tile}_change.tif",
             np.stack([n_changes, first, path[0], path[-1]]), {**base, "dtype": "uint8", "nodata": None})
    _rewrite(d / f"{t.tile}_qa.tif", np.stack([n_valid, bits]), {**base, "dtype": "uint8", "nodata": None})
    mapped = path[0] > 0
    return {"tile": t.tile, "cells": int(mapped.sum()), "reverted": int(reverted),
            "changed_share": float((n_changes[mapped] > 0).mean()) if mapped.any() else 0.0,
            "filled_share": float((n_valid[mapped] < T).mean()) if mapped.any() else 0.0,
            "few_years_share": float((n_valid[mapped] < 4).mean()) if mapped.any() else 0.0}


def cmd_smooth(args) -> None:
    from loguru import logger

    tiles = load_tiles(args.out).set_index("tile", drop=False)
    man = read_manifest(args.out)
    years = YEARS
    ok = man[man.status == "done"].groupby("tile").year.nunique()
    complete = set(ok[ok == len(years)].index)
    rel = json.loads((args.out / "release.json").read_text())
    settings = {"moves": rel["smoothing"]["moves"], "stay": rel["smoothing"]["stay"],
                "min_change_ha": rel["smoothing"]["min_change_ha"], "bar": rel["smoothing"].get("bar")}
    shard_i, shard_n = (int(x) for x in args.shard.split("/")) if args.shard else (0, 1)
    rows = []
    for tl in (args.tiles or sorted(complete))[shard_i::shard_n]:
        t = tiles.loc[tl]
        nbs = [tile_id(t.zone, t.ix + dx, t.iy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        if tl not in complete or any(n in tiles.index and n not in complete for n in nbs):
            logger.info(f"{tl}: waiting for itself or a neighbour")
            continue
        rows.append(smooth_tile(args.out, tiles, t, years, settings))
        logger.info(f"smoothed {tl}: {rows[-1]}")
    if rows:
        # parallel shards each keep their own table (merge them afterwards); one process writes smooth.csv
        f = args.out / ("smooth.csv" if shard_n == 1 else f"smooth.shard{shard_i}of{shard_n}.csv")
        df = pd.DataFrame(rows)
        if f.exists():
            df = pd.concat([pd.read_csv(f), df]).drop_duplicates("tile", keep="last")
        df.to_csv(f, index=False)


def cmd_status(args) -> None:
    tiles = load_tiles(args.out)
    man = read_manifest(args.out)
    total = len(tiles) * len(YEARS)
    if man.empty:
        print(f"0 / {total:,} tile-years")
        return
    done = man[man.status == "done"]
    print(f"{len(done):,} / {total:,} tile-years done, {int((man.status == 'failed').sum())} failed")
    if len(done):
        rate = done.read_km2.sum() / (done.seconds.sum() / 3600)
        left = (tiles.read_km2.sum() * len(YEARS) - done.read_km2.sum()) / rate
        print(f"throughput {rate:,.0f} km²-years read per hour; ~{left / 24:,.1f} days left at that rate")
        print(done.groupby("region").agg(tile_years=("tile", "size"), hours=("seconds", lambda s: s.sum() / 3600),
                                          valid=("valid_share", "mean")).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    bs = sub.add_parser("basis")
    bs.add_argument("--per-year", type=int, default=60)
    bs.add_argument("--components", type=int, default=EMBED_K)
    bs.add_argument("--cells", type=int, default=300)
    bs.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("domain")
    d.add_argument("--min-pop", type=float, default=1e5)
    d.add_argument("--buffer-km", type=float, default=5.0)
    d.add_argument("--pilot", action="store_true",
                   help="the S3.3 pilot domain: val/test units, zone-boundary cities, one dense region")
    r = sub.add_parser("run")
    r.add_argument("--tiles", nargs="+", default=None)
    r.add_argument("--years", type=int, nargs="+", default=None)
    r.add_argument("--eval-only", action="store_true", help="only tiles holding val/test units (the S3.3 pilot)")
    r.add_argument("--limit", type=int, default=None, help="first N tiles of the run order")
    r.add_argument("--fine", action="store_true", help="also write the 10 m sidecar")
    r.add_argument("--device", default="auto", help="auto | cuda | cpu (a CPU worker can share the run)")
    r.add_argument("--threads", type=int, default=32, help="torch threads for a CPU worker")
    r.add_argument("--shard", default=None, help="I/N: run every N-th tile of the run order from I "
                   "(several workers, each with its own manifest.shardIofN.jsonl)")
    r.add_argument("--claim-dir", type=Path, default=None,
                   help="shared queue: workers given the same directory each run the tile-years they claim "
                        "first (use instead of --shard; give each worker its own --worker)")
    r.add_argument("--worker", default=None,
                   help="worker name: writes manifest.<name>.jsonl, so concurrent workers never share a file")
    r.add_argument("--no-mask", action="store_true",
                   help="read whole 0.1° cells, not domain-masked blocks (throughput comparison, S3.1.5)")
    s = sub.add_parser("smooth")
    s.add_argument("--tiles", nargs="+", default=None)
    s.add_argument("--shard", default=None, help="I/N: smooth every N-th tile from I (parallel processes; "
                   "each writes smooth.shardIofN.csv)")
    sub.add_parser("status")
    args = ap.parse_args()
    {"freeze": cmd_freeze, "basis": cmd_basis, "domain": cmd_domain, "run": cmd_run, "smooth": cmd_smooth,
     "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
