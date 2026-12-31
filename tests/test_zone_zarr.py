"""Offline tests for the streamed per-UTM-zone zarr sources (datasets/zone_zarr.py).

Small synthetic Zarr v3 stores under tmp_path mimic the published layouts —
one ``utm37`` group with int8 ``embeddings [time, band, y, x]``, ``time`` and
the ``proj:code``/``spatial:transform`` attrs — selected through each source's
store env var:

* dClimate (``TESSERA_DCLIMATE_STORE``): plus float32 ``scales [time, y, x]``.
  Four bands keep it small; the dClimate reader is given a 4-band source.
* OlmoEarth (``OLMOEARTH_STORE``): no scales, -128 = nodata, 128 bands over a
  small area; coverage from a synthetic ``windows/{year}.parquet`` selected
  through ``OLMOEARTH_PROVENANCE``.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datasets import zone_zarr  # noqa: E402
from datasets.registry import (  # noqa: E402
    EMBEDDING_REGISTRY, PRODUCTS, SOURCES, VERSIONS, available_embeddings, is_comparable,
)
from datasets.tiles import build_tile_index, crop_patch, open_tile, tile_index_name  # noqa: E402

CRS = "EPSG:32637"
PX = 10.0
N_BANDS = 4
YEARS = [2017, 2018]
# Region lon 36.8-37.0, lat -1.3--1.2: cell grid_36.85_-1.25 and its east
# neighbour grid_36.95_-1.25, both in UTM zone 37.
REGION = (36.78, -1.32, 37.02, -1.18)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    import zarr
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    minx, miny, maxx, maxy = t.transform_bounds(*REGION, densify_pts=21)
    x0, y0 = math.floor(minx / PX) * PX, math.ceil(maxy / PX) * PX
    w, h = math.ceil((maxx - x0) / PX), math.ceil((y0 - miny) / PX)

    rng = np.random.default_rng(0)
    emb = rng.integers(-127, 128, size=(len(YEARS), N_BANDS, h, w), dtype=np.int8)
    scales = rng.uniform(0.01, 0.1, size=(len(YEARS), h, w)).astype(np.float32)
    scales[:, 100:120, 200:230] = np.nan  # an unembedded gap

    path = tmp_path_factory.mktemp("dclimate") / "store.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update({"geotessera:mask_source": "source_nodata"})
    zone = root.create_group("utm37")
    zone.attrs.update({
        "proj:code": CRS,
        "spatial:transform": [PX, 0, x0, 0, -PX, y0],
    })
    zone.create_array("embeddings", data=emb, chunks=(1, N_BANDS, 256, 256))
    zone.create_array("scales", data=scales, chunks=(1, 256, 256))
    zone.create_array("time", data=np.array(YEARS, dtype=np.int32))
    return {"path": path, "emb": emb, "scales": scales, "x0": x0, "y0": y0}


def _clear_caches():
    zone_zarr._root.cache_clear()
    zone_zarr._zone.cache_clear()


@pytest.fixture
def env(store, monkeypatch, tmp_path):
    monkeypatch.setenv("TESSERA_DCLIMATE_STORE", str(store["path"]))
    # The real dClimate source reads 128 bands; the synthetic store has 4.
    src = zone_zarr.SOURCES["tesserav1.1_dclimate"]
    monkeypatch.setitem(zone_zarr.SOURCES, src.key, dataclasses.replace(src, n_bands=N_BANDS))
    monkeypatch.setitem(zone_zarr._BY_DIRNAME, src.cell_dirname, zone_zarr.SOURCES[src.key])
    _clear_caches()
    yield tmp_path / "cache"
    _clear_caches()


def _dequantised(store, ti):
    s = store["scales"][ti]
    out = store["emb"][ti].astype(np.float32) * np.where(np.isfinite(s), s, 0)
    out[:, ~np.isfinite(s)] = np.nan
    return out


# ── Registry ─────────────────────────────────────────────────────────────────

def test_registry_entry():
    meta = EMBEDDING_REGISTRY["tesserav1.1_dclimate"]
    assert meta["source"] in SOURCES
    assert meta["status"] == "canonical"
    assert meta["in_channels"] == 128
    assert meta["nodata_all_channels_eq"] == 0.0
    assert "tesserav1.1_dclimate" in available_embeddings()


def test_not_comparable_to_global_archive():
    # Same product/version/channels, different inference run.
    assert not is_comparable("tesserav1.1_dclimate", "tesserav1.1_cambridge")
    assert is_comparable("tesserav1.1_dclimate", "tesserav1.1_dclimate")


# ── Index ────────────────────────────────────────────────────────────────────

def test_build_tile_index_needs_year(tmp_path):
    with pytest.raises(ValueError, match="--year"):
        build_tile_index(tmp_path, "tesserav1.1_dclimate", None)


def test_cell_paths_round_trip(tmp_path):
    paths, tree = build_tile_index(tmp_path, "tesserav1.1_dclimate", "2017")
    idx = tree.query(box(36.86, -1.24, 36.87, -1.23))
    assert len(idx) == 1
    p = paths[idx[0]]
    assert p.name == "grid_36.85_-1.25"
    assert tile_index_name(p) == "grid_36.85_-1.25"  # Path.stem would truncate
    src, root, year, lon, lat = zone_zarr.parse_cell_path(p)
    assert (src.key, root, year, lon, lat) == ("tesserav1.1_dclimate", tmp_path, 2017, 36.85, -1.25)
    assert tree.geometries[idx[0]].equals(box(36.8, -1.3, 36.9, -1.2))


def test_query_matches_brute_force():
    tree = zone_zarr.CellGrid()
    geom = box(36.83, -1.27, 37.01, -1.11).buffer(0.02)
    got = set(tree.query(geom, predicate="intersects").tolist())
    cand = tree.query(geom)  # bounds candidates, as STRtree returns
    brute = {i for i in cand if geom.intersects(zone_zarr._cell_box(i))}
    assert got == brute and len(got) >= 6
    # Batched form: (2, n) [input, cell] pairs.
    pairs = tree.query(np.array([geom, box(0.01, 0.01, 0.02, 0.02)]), predicate="intersects")
    assert pairs.shape[0] == 2
    assert set(pairs[1][pairs[0] == 0].tolist()) == brute
    assert len(pairs[1][pairs[0] == 1]) == 1
    geoms = tree.geometries[np.array(sorted(brute))]
    assert all(g.intersects(geom) for g in geoms)


# ── Lazy cell reads ──────────────────────────────────────────────────────────

def test_open_tile_is_lazy_and_exact(store, env, monkeypatch):
    paths, tree = build_tile_index(env, "tesserav1.1_dclimate", "2018")
    cell = paths[tree.query(box(36.86, -1.24, 36.87, -1.23))[0]]

    reads = []
    real_read = zone_zarr._CellBackend._read
    monkeypatch.setattr(zone_zarr._CellBackend, "_read",
                        lambda self, key: reads.append(key) or real_read(self, key))

    da = open_tile(cell)
    assert da.dims == ("band", "y", "x") and da.rio.crs.to_string() == CRS
    assert float(da.y[0]) > float(da.y[-1])  # north-up
    assert not reads

    clipped = da.rio.clip_box(float(da.x[10]), float(da.y[60]), float(da.x[50]), float(da.y[20]))
    assert not reads
    vals = clipped.values
    assert len(reads) == 1

    full = _dequantised(store, ti=1)
    c = round((float(clipped.x[0]) - store["x0"]) / PX - 0.5)
    r = round((store["y0"] - float(clipped.y[0])) / PX - 0.5)
    np.testing.assert_array_equal(vals, full[:, r:r + vals.shape[1], c:c + vals.shape[2]])


def test_nan_scales_read_as_nan(store, env):
    from pyproj import Transformer

    # Pixel-centre coords of the synthetic gap (rows 100-120, cols 200-230).
    gx = store["x0"] + (np.array([200, 229]) + 0.5) * PX
    gy = store["y0"] - (np.array([100, 119]) + 0.5) * PX
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(gx.mean(), gy.mean())
    paths, tree = build_tile_index(env, "tesserav1.1_dclimate", "2017")
    da = open_tile(paths[tree.query(box(lon, lat, lon, lat))[0]])
    gap = da.sel(x=slice(gx[0], gx[1]), y=slice(gy[0], gy[1])).values
    assert gap.size and np.isnan(gap).all()
    assert np.isfinite(da.isel(x=slice(0, 5), y=slice(0, 5)).values).all()


def test_unknown_year_raises(store, env):
    paths, tree = build_tile_index(env, "tesserav1.1_dclimate", "2024")
    with pytest.raises(ValueError, match="2024"):
        open_tile(paths[tree.query(box(36.86, -1.24, 36.87, -1.23))[0]])


def test_crop_patch_across_two_cells(store, env, tmp_path):
    """A patch straddling lon 36.9 matches one direct window read."""
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform

    e, n = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(36.9, -1.25)
    c = round((e - store["x0"]) / PX) - 16
    r = round((store["y0"] - n) / PX) - 16
    left, top = store["x0"] + c * PX, store["y0"] - r * PX
    patch = box(left, top - 32 * PX, left + 32 * PX, top)

    paths, tree = build_tile_index(env, "tesserav1.1_dclimate", "2017")
    to_4326 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    idx = tree.query(shp_transform(to_4326.transform, patch), predicate="intersects")
    matched = [paths[i] for i in idx]
    assert {p.name for p in matched} >= {"grid_36.85_-1.25", "grid_36.95_-1.25"}

    out = tmp_path / "patch.npy"
    assert crop_patch(patch, CRS, matched, out)
    arr = np.load(out)
    np.testing.assert_array_equal(arr, _dequantised(store, ti=0)[:, r:r + 32, c:c + 32])


# ── Cell halo (seamless inference across 0.1° cells) ─────────────────────────

def _offset(store, da) -> tuple[int, int]:
    """(row, col) of a DataArray's top-left pixel in the synthetic store."""
    return (round((store["y0"] - float(da.y[0])) / PX - 0.5),
            round((float(da.x[0]) - store["x0"]) / PX - 0.5))


def test_open_cell_halo_reads_the_neighbours(store, env):
    cell = zone_zarr.cell_path(zone_zarr.SOURCES["tesserav1.1_dclimate"], env, 2017, 2168, 887)
    assert cell.name == "grid_36.85_-1.25"
    alone, padded = open_tile(cell), open_tile(cell, halo_px=8)
    (r, c), (rp, cp) = _offset(store, alone), _offset(store, padded)
    assert (r - rp, c - cp) == (8, 8)
    assert padded.shape[1:] == (alone.shape[1] + 16, alone.shape[2] + 16)
    full = _dequantised(store, ti=0)
    np.testing.assert_array_equal(padded.values, full[:, rp:rp + padded.shape[1], cp:cp + padded.shape[2]])


def test_cell_cores_partition_the_lattice(store, env):
    """Two neighbouring cells' cores share no pixel and leave no gap between them."""
    from rasterio.transform import from_origin

    src = zone_zarr.SOURCES["tesserav1.1_dclimate"]
    shape = store["emb"].shape[2:]
    t = from_origin(store["x0"], store["y0"], PX, PX)
    west = zone_zarr.cell_core_mask(zone_zarr.cell_path(src, env, 2017, 2168, 887), CRS, t, shape)
    east = zone_zarr.cell_core_mask(zone_zarr.cell_path(src, env, 2017, 2169, 887), CRS, t, shape)
    assert west.any() and east.any() and not (west & east).any()
    row = shape[0] // 2
    assert np.flatnonzero(west[row]).max() + 1 == np.flatnonzero(east[row]).min()


def test_aligned_starts_cover_the_core_on_a_shared_lattice():
    from infer_roi import _aligned_starts

    a = _aligned_starts(300, 64, 32, offset=5, core=(64, 236))
    assert all((x + 5) % 32 == 0 for x in a)                   # on the lattice: no edge windows needed
    assert a[0] <= 64 and a[-1] + 64 >= 236
    b = _aligned_starts(300, 64, 32, offset=5, core=(0, 300))   # core at the array edge -> edge windows
    assert b[0] == 0 and b[-1] == 300 - 64


def test_tile_prob_source_is_seamless_across_cells(store, env):
    """Lattice-aligned windows + a one-window halo: every core pixel equals one pass over
    the whole grid on the same lattice, at the cell edge as everywhere else."""
    import torch
    from pyproj import Transformer

    from infer_roi import TileProbSource, _sliding_window_seg

    torch.manual_seed(0)
    model = torch.nn.Conv2d(N_BANDS, 17, 7, padding=3, bias=False)   # a local, shift-equivariant model
    full = np.nan_to_num(_dequantised(store, ti=0))
    align = (int(round(-store["y0"] / PX)), int(round(store["x0"] / PX)))
    ref = _sliding_window_seg(model, full, 64, 32, torch.device("cpu"), 17, 64, align=align)

    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    e, _ = to_utm.transform(36.9, -1.25)
    edge = round((e - store["x0"]) / PX)                    # store column of lon 36.9
    roi = (36.81, -1.29, 36.99, -1.21)
    x0, y0, x1, y1 = to_utm.transform_bounds(*roi)
    # compare >= 100 px inside the ROI: at its border the clip cuts the halo (ROI-edge effect, not a seam)
    rc_lo = (round((store["y0"] - y1) / PX) + 100, round((x0 - store["x0"]) / PX) + 100)
    rc_hi = (round((store["y0"] - y0) / PX) - 100, round((x1 - store["x0"]) / PX) - 100)

    def errors(halo):
        src = TileProbSource(model, "unet", "tesserav1.1_dclimate", env, roi,
                             year="2017", patch_size=64, overlap=32, batch_size=64,
                             device=torch.device("cpu"), margin_m=0.0, cell_halo_px=halo)
        err_edge = err_all = 0.0
        owners = np.zeros(store["emb"].shape[2:], int)
        for probs, _, t, core in src:
            r0, c0 = round((store["y0"] - t.f) / PX), round((t.c - store["x0"]) / PX)
            h, w = probs.shape[1:]
            ok = (probs.sum(0) > 0) & (core if core is not None else True)
            owners[r0:r0 + h, c0:c0 + w] += ok
            rr, cc = np.arange(r0, r0 + h)[:, None], np.arange(c0, c0 + w)[None, :]
            inner = (rr >= rc_lo[0]) & (rr < rc_hi[0]) & (cc >= rc_lo[1]) & (cc < rc_hi[1])
            band = np.broadcast_to(np.abs(cc - edge) < 4, ok.shape)              # store columns at lon 36.9
            d = np.abs(probs - ref[:, r0:r0 + h, c0:c0 + w]).max(0)
            err_all = max(err_all, float(d[ok & inner].max(initial=0)))
            err_edge = max(err_edge, float(d[ok & inner & band].max(initial=0)))
        return err_edge, err_all, owners

    err_edge, err_all, owners = errors(None)
    alone_edge, _, _ = errors(0)
    assert owners.max() == 1                                # each pixel predicted by one cell only
    assert err_edge < 1e-5 and err_all < 1e-5               # exact, up to float summation
    assert alone_edge > 0.5                                 # a cell read alone is far off at its edge


def test_domain_masked_read_is_exact_inside_the_domain(store, env, monkeypatch):
    """Streaming only the blocks near a geometry (global_maps.py, S3.1.5) predicts every
    pixel inside it exactly as the full read does, and reads less."""
    import torch
    from pyproj import Transformer
    from shapely.geometry import Point

    import infer_roi as ir
    from datasets import tiles

    torch.manual_seed(0)
    model = torch.nn.Conv2d(N_BANDS, 17, 7, padding=3, bias=False)
    roi = (36.81, -1.29, 36.99, -1.21)
    blob = Point(36.86, -1.25).buffer(0.012)          # ~1.3 km radius, inside cell grid_36.85
    read = []
    orig = tiles._read_masked

    def spy(*a, **k):
        arr, unread = orig(*a, **k)
        read.append(1 - unread.mean())
        return arr, unread

    monkeypatch.setattr(tiles, "_read_masked", spy)

    def run(geom):
        src = ir.TileProbSource(model, "unet", "tesserav1.1_dclimate", env, roi, year="2017",
                                patch_size=64, overlap=32, batch_size=64, device=torch.device("cpu"),
                                margin_m=0.0, read_geom_4326=geom)
        return list(src)

    full, masked = run(None), run(blob)
    assert read and max(read) < 0.6                   # far less than the whole window is streamed
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    checked = 0
    for (pf, _, tf, cf), (pm, _, tm, cm) in zip(full, masked):
        assert tf == tm
        inside = ir._rasterize_4326(blob, CRS, tf, pf.shape[1:]) & cf
        if inside.any():
            assert np.abs(pf[:, inside] - pm[:, inside]).max() < 1e-5
            checked += int(inside.sum())
    assert checked > 10_000


def test_embedding_sidecar_fallback_matches_the_fast_path(store, env, tmp_path, monkeypatch):
    """The reprojection path (grids that do not nest) gives the block-sum path's answer on a
    nested grid, to within one quantisation step."""
    import rasterio
    import torch
    from pyproj import Transformer
    from rasterio.transform import from_origin

    import infer_roi as ir

    roi = (36.81, -1.29, 36.99, -1.21)
    minx, _, _, maxy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform_bounds(*roi)
    left, top = math.ceil(minx / 100) * 100 + 2000, math.floor(maxy / 100) * 100 - 2000
    basis = {"comps": np.eye(N_BANDS, dtype=np.float32)[:2], "mean": np.zeros(N_BANDS, np.float32),
             "scale": np.array([0.02, 0.05], np.float32)}

    def run(name):
        ir.infer_roi(torch.nn.Conv2d(N_BANDS, 17, 1), "unet", "tesserav1.1_dclimate", env, roi, tmp_path / f"{name}.tif",
                     year="2017", patch_size=64, overlap=32, batch_size=64, device=torch.device("cpu"), out_crs=CRS,
                     target_res_m=100, aggregate="soft", write_native=False, write_png=False,
                     out_grid=(from_origin(left, top, 100, 100), 30, 30), embed_basis=basis,
                     embed_out=tmp_path / f"{name}_e.tif")
        with rasterio.open(tmp_path / f"{name}_e.tif") as d:
            return d.read().astype(int)

    fast = run("fast")
    monkeypatch.setattr(ir, "_embed_blocks", lambda *a, **k: False)
    slow = run("slow")
    both = (fast != -128) & (slow != -128)
    assert both.mean() > 0.9 and np.abs(fast - slow)[both].max() <= 1


def test_embedding_sidecar_is_the_cell_mean_of_the_projection(store, env, tmp_path):
    """global_maps.py sidecar: each 100 m cell holds the PCA projection of the mean embedding of
    its 10 x 10 pixels (projection is linear, so mean of projections = projection of mean)."""
    import rasterio
    import torch
    from pyproj import Transformer
    from rasterio.transform import from_origin

    from infer_roi import infer_roi

    roi = (36.81, -1.29, 36.99, -1.21)
    minx, miny, maxx, maxy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform_bounds(*roi)
    left, top = math.ceil(minx / 100) * 100 + 2000, math.floor(maxy / 100) * 100 - 2000
    n = 40
    basis = {"comps": np.eye(N_BANDS, dtype=np.float32)[:2], "mean": np.full(N_BANDS, 0.5, np.float32),
             "scale": np.array([0.02, 0.05], np.float32)}
    out = tmp_path / "m.tif"
    infer_roi(torch.nn.Conv2d(N_BANDS, 17, 1), "unet", "tesserav1.1_dclimate", env, roi, out, year="2017",
              patch_size=64, overlap=32, batch_size=64, device=torch.device("cpu"), out_crs=CRS,
              target_res_m=100, aggregate="soft", write_native=False, write_png=False,
              out_grid=(from_origin(left, top, 100, 100), n, n), embed_basis=basis, embed_out=tmp_path / "e.tif")
    with rasterio.open(tmp_path / "e.tif") as d:
        q = d.read()
    full = _dequantised(store, 0)
    r0, c0 = round((store["y0"] - top) / PX), round((left - store["x0"]) / PX)
    checked = 0
    for i in range(n):
        for j in range(n):
            blk = full[:, r0 + 10 * i:r0 + 10 * i + 10, c0 + 10 * j:c0 + 10 * j + 10].reshape(N_BANDS, -1)
            fin = np.isfinite(blk).all(0)
            if fin.sum() < 50:
                assert (q[:, i, j] == -128).all()                       # too little data: nodata
                continue
            want = np.clip(np.rint((blk[:2, fin].mean(1) - 0.5) / basis["scale"]), -127, 127)
            assert np.abs(q[:, i, j] - want).max() <= 1
            checked += 1
    assert checked > 1000


# ── Cross-zone blend (PLAN S3.1.1) ───────────────────────────────────────────

# Two zones meeting at 36°E, as in the real store: each zone's array reaches past its
# nominal edge, with real data for 0.1° beyond it and NaN further out. The zones are
# separate inference runs, so they disagree everywhere by a fixed offset in band 0.
TZ_REGION = (35.55, -1.30, 36.45, -1.20)
TZ_DATA = {36: (None, 36.10), 37: (35.90, None)}      # lon limits of finite data


@pytest.fixture(scope="module")
def two_zone_store(tmp_path_factory):
    import zarr
    from pyproj import Transformer

    path = tmp_path_factory.mktemp("two_zone") / "store.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    for z, band0 in ((36, 0), (37, 100)):
        crs = f"EPSG:{32600 + z}"
        t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        minx, miny, maxx, maxy = t.transform_bounds(*TZ_REGION, densify_pts=21)
        x0, y0 = math.floor(minx / PX) * PX, math.ceil(maxy / PX) * PX
        w, h = math.ceil((maxx - x0) / PX), math.ceil((y0 - miny) / PX)
        # bands 1-3 vary (the model ignores them): equal bands read as nodata for this product
        emb = np.random.default_rng(z).integers(-127, 128, (len(YEARS), N_BANDS, h, w)).astype(np.int8)
        emb[:, 0] = band0
        xs, ys = x0 + (np.arange(w) + 0.5) * PX, y0 - (np.arange(h) + 0.5) * PX
        lon, _ = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(*np.meshgrid(xs, ys))
        lo, hi = TZ_DATA[z]
        ok = np.ones((h, w), bool)
        if lo is not None:
            ok &= lon >= lo
        if hi is not None:
            ok &= lon <= hi
        scales = np.where(ok, 0.01, np.nan).astype(np.float32)[None].repeat(len(YEARS), 0)
        g = root.create_group(f"utm{z:02d}")
        g.attrs.update({"proj:code": crs, "spatial:transform": [PX, 0, x0, 0, -PX, y0]})
        g.create_array("embeddings", data=emb, chunks=(1, N_BANDS, 512, 512))
        g.create_array("scales", data=scales, chunks=(1, 512, 512))
        g.create_array("time", data=np.array(YEARS, dtype=np.int32))
    return path


def test_zone_paths_and_neighbours():
    p = Path("/e/dclimate_cells/2018/grid_35.95_-1.25")
    assert zone_zarr.cell_zone(p) == 36
    q = zone_zarr.with_zone(p, 37)
    assert q.name == "grid_35.95_-1.25@utm37" and zone_zarr.cell_zone(q) == 37
    assert zone_zarr.boundary_neighbour(p, 0.3) == 37
    assert zone_zarr.boundary_neighbour(p.with_name("grid_30.05_-1.25"), 0.3) == 35
    assert zone_zarr.boundary_neighbour(p.with_name("grid_33.55_-1.25"), 0.3) is None
    assert zone_zarr.boundary_neighbour(q, 0.3) is None             # an override is never re-paired
    assert zone_zarr.boundary_neighbour(p.with_name("grid_179.95_0.05"), 0.3) == 1   # wraps
    assert zone_zarr.zone_boundary_lon(p, 37) == 36.0
    assert zone_zarr.zone_boundary_lon(p.with_name("grid_36.05_-1.25"), 36) == 36.0


def test_zone_blend_removes_the_boundary_step(two_zone_store, monkeypatch, tmp_path):
    import rasterio
    import torch
    from pyproj import Transformer

    from infer_roi import infer_roi

    monkeypatch.setenv("TESSERA_DCLIMATE_STORE", str(two_zone_store))
    src = zone_zarr.SOURCES["tesserav1.1_dclimate"]
    monkeypatch.setitem(zone_zarr.SOURCES, src.key, dataclasses.replace(src, n_bands=N_BANDS))
    monkeypatch.setitem(zone_zarr._BY_DIRNAME, src.cell_dirname, zone_zarr.SOURCES[src.key])
    _clear_caches()
    model = torch.nn.Conv2d(N_BANDS, 17, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
        model.weight[0, 0] = 3.0                      # p(class 1) = 0.059 in zone 36, 0.556 in zone 37
    p36, p37 = 1 / 17, math.exp(3) / (math.exp(3) + 16)

    def profile(blend):
        out = tmp_path / f"blend{int(blend)}.tif"
        infer_roi(model, "unet", "tesserav1.1_dclimate", tmp_path / "cache", (35.6, -1.27, 36.4, -1.23), out,
                  year="2017", patch_size=64, overlap=32, batch_size=64, device=torch.device("cpu"),
                  out_crs="EPSG:32737", target_res_m=100, aggregate="soft", write_native=False,
                  save_probs=True, zone_blend=blend)
        with rasterio.open(out.with_name(out.stem + "_probs.tif")) as d:
            p1, t = d.read(1).astype(float) / 255, d.transform
        row = p1[p1.shape[0] // 2]
        xs = t.c + (np.arange(len(row)) + 0.5) * t.a
        lon, _ = Transformer.from_crs("EPSG:32737", "EPSG:4326", always_xy=True).transform(
            xs, np.full(len(xs), t.f + (p1.shape[0] // 2 + 0.5) * t.e))
        keep = (lon > 35.62) & (lon < 36.38)
        return lon[keep], row[keep]

    try:
        lon, cut = profile(False)
        lon_b, blend = profile(True)
    finally:
        _clear_caches()
    step = p37 - p36
    two = lambda v: np.abs(v[2:] - v[:-2]).max()                    # noqa: E731 — change over 200 m
    assert two(cut) > 0.9 * step                                    # a cut steps at 36°E (one mixed cell)
    assert np.abs(cut[lon < 35.99] - p36).max() < 0.01 and np.abs(cut[lon > 36.01] - p37).max() < 0.01
    assert two(blend) < 0.3 * step                                  # the blend spreads it out
    assert (blend > p36 - 0.01).all() and (blend < p37 + 0.01).all()  # a convex mix, nothing else
    far = (lon_b < 35.85) | (lon_b > 36.15)                          # outside the overlap: one zone only
    assert np.abs(blend[far] - np.where(lon_b[far] < 36, p36, p37)).max() < 0.01


# ── OlmoEarth ────────────────────────────────────────────────────────────────

OLMO_BANDS = 128
# A small grid at the west edge of cell grid_36.85_-1.25 (lon 36.80-36.90).
OLMO_LONLAT = (36.805, -1.245)
OLMO_SIZE = 200


@pytest.fixture(scope="module")
def olmo_store(tmp_path_factory):
    import zarr
    from pyproj import Transformer

    e, n = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(*OLMO_LONLAT)
    x0, y0 = math.floor(e / PX) * PX, math.ceil(n / PX) * PX
    rng = np.random.default_rng(1)
    emb = rng.integers(-127, 128, size=(len(YEARS), OLMO_BANDS, OLMO_SIZE, OLMO_SIZE), dtype=np.int8)
    emb[:, :, 50:60, 70:90] = -128  # nodata

    path = tmp_path_factory.mktemp("olmo") / "embeddings.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    zone = root.create_group("utm37")
    zone.attrs.update({"proj:code": CRS, "spatial:transform": [PX, 0, x0, 0, -PX, y0]})
    zone.create_array("embeddings", data=emb, chunks=(1, 64, 128, 128), fill_value=-128)
    zone.create_array("time", data=np.array(YEARS, dtype=np.int32))
    return {"path": path, "emb": emb, "x0": x0, "y0": y0}


def _windows(path: Path, boxes_written: list, boxes_unwritten: list) -> None:
    import geopandas as gpd

    gdf = gpd.GeoDataFrame(
        {"written": [True] * len(boxes_written) + [False] * len(boxes_unwritten)},
        geometry=list(boxes_written) + list(boxes_unwritten), crs="OGC:CRS84",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path)


@pytest.fixture
def olmo_env(olmo_store, monkeypatch, tmp_path):
    prov = tmp_path / "prov"
    # Written: a window over the synthetic grid. Unwritten: one over Paris.
    _windows(prov / "windows" / "2017.parquet", [box(36.80, -1.30, 36.95, -1.15)], [box(2.2, 48.8, 2.5, 49.0)])
    monkeypatch.setenv("OLMOEARTH_STORE", str(olmo_store["path"]))
    monkeypatch.setenv("OLMOEARTH_PROVENANCE", str(prov))
    _clear_caches()
    yield tmp_path / "cache", prov
    _clear_caches()


def test_olmoearth_registry():
    a, b = EMBEDDING_REGISTRY["olmoearth_v1.3"], EMBEDDING_REGISTRY["olmoearth_v1.3_d64"]
    assert (a["in_channels"], b["in_channels"]) == (128, 64)
    for m in (a, b):
        assert m["product"] in PRODUCTS and m["version"] in VERSIONS and m["source"] in SOURCES
        assert m["nodata_all_channels_eq"] == 0.0
    assert {"olmoearth_v1.3", "olmoearth_v1.3_d64"} <= set(available_embeddings())
    assert not is_comparable("olmoearth_v1.3", "tesserav1.1_dclimate")


def test_olmoearth_coverage_masks_index(olmo_env):
    cache, _ = olmo_env
    paths, tree = build_tile_index(cache, "olmoearth_v1.3", "2017")
    assert len(tree.query(box(36.86, -1.24, 36.87, -1.23))) == 1   # covered
    assert len(tree.query(box(2.30, 48.85, 2.31, 48.86))) == 0     # unwritten window
    assert len(tree.query(box(10.0, 10.0, 10.01, 10.01))) == 0     # never computed
    # Batched predicate form honours the mask too.
    pairs = tree.query(np.array([box(36.86, -1.24, 36.87, -1.23), box(2.3, 48.85, 2.31, 48.86)]),
                       predicate="intersects")
    assert set(pairs[0].tolist()) == {0}
    # Compact index: paths/geometries/len only span covered cells, and agree.
    i = tree.query(box(36.86, -1.24, 36.87, -1.23))[0]
    assert paths[i].name == "grid_36.85_-1.25"
    assert tree.geometries[i].equals(box(36.8, -1.3, 36.9, -1.2))
    assert len(paths) == int(zone_zarr._olmoearth_coverage(cache, 2017).sum()) < 6_480_000
    assert all(paths[j].name.startswith("grid_36.") for j in range(len(paths)))


def test_olmoearth_coverage_refreshes_when_provenance_changes(olmo_env):
    import os
    import time

    cache, prov = olmo_env
    mask = zone_zarr._olmoearth_coverage(cache, 2017)
    assert not zone_zarr.CellGrid(mask).query(box(2.30, 48.85, 2.31, 48.86)).size
    # The "backfill" lands: Paris is now written. The stand-in for the ETag
    # (mtime for a local file) changes, so the cached mask must be rebuilt.
    time.sleep(0.01)
    _windows(prov / "windows" / "2017.parquet",
             [box(36.80, -1.30, 36.95, -1.15), box(2.2, 48.8, 2.5, 49.0)], [])
    os.utime(prov / "windows" / "2017.parquet")
    mask = zone_zarr._olmoearth_coverage(cache, 2017)
    assert zone_zarr.CellGrid(mask).query(box(2.30, 48.85, 2.31, 48.86)).size == 1


def _olmo_cell(cache, key):
    paths, tree = build_tile_index(cache, key, "2017")
    return open_tile(paths[tree.query(box(36.86, -1.24, 36.87, -1.23))[0]])


def test_olmoearth_reads_dequantised_with_nodata(olmo_store, olmo_env):
    from dequantize_embeddings import dequantize_alphaearth_embeddings

    cache, _ = olmo_env
    da = _olmo_cell(cache, "olmoearth_v1.3")
    assert da.shape[0] == 128 and da.rio.crs.to_string() == CRS
    # The synthetic grid starts at its own origin inside the cell window.
    gx = olmo_store["x0"] + (np.arange(OLMO_SIZE) + 0.5) * PX
    gy = olmo_store["y0"] - (np.arange(OLMO_SIZE) + 0.5) * PX
    got = da.sel(x=gx, y=gy).values
    q = olmo_store["emb"][0]
    want = dequantize_alphaearth_embeddings(q.astype(np.float32))
    want[q == -128] = np.nan
    np.testing.assert_array_equal(got, want)
    assert np.isnan(got[:, 50:60, 70:90]).all()


def test_olmoearth_d64_is_first_64_bands(olmo_store, olmo_env):
    cache, _ = olmo_env
    full, d64 = _olmo_cell(cache, "olmoearth_v1.3"), _olmo_cell(cache, "olmoearth_v1.3_d64")
    assert d64.shape[0] == 64
    gx = olmo_store["x0"] + (np.arange(0, OLMO_SIZE, 7) + 0.5) * PX
    gy = olmo_store["y0"] - (np.arange(0, OLMO_SIZE, 7) + 0.5) * PX
    np.testing.assert_array_equal(d64.sel(x=gx, y=gy).values, full.sel(x=gx, y=gy).values[:64])


def test_extract_chunksize():
    assert zone_zarr.extract_chunksize("tesserav1.1_dclimate") == 16
    assert zone_zarr.extract_chunksize("olmoearth_v1.3") == 64
    assert zone_zarr.extract_chunksize("tesserav2", default=256) == 256


def test_olmoearth_block_cache_reuses_and_matches(olmo_store, olmo_env, monkeypatch):
    """A second read inside the same blocks makes no zarr call, and windows
    spanning several blocks (128² in the synthetic store) assemble exactly."""
    cache, _ = olmo_env
    zone_zarr._blocks.clear()
    da = _olmo_cell(cache, "olmoearth_v1.3")
    gx = olmo_store["x0"] + (np.arange(OLMO_SIZE) + 0.5) * PX
    gy = olmo_store["y0"] - (np.arange(OLMO_SIZE) + 0.5) * PX
    sub = da.sel(x=gx, y=gy)
    first = sub.isel(x=slice(100, 160), y=slice(110, 150)).values  # crosses the 128 block edge

    calls = []
    import zarr.core.array as za
    orig = za.Array.__getitem__
    monkeypatch.setattr(za.Array, "__getitem__", lambda self, k: calls.append(k) or orig(self, k))
    again = sub.isel(x=slice(105, 150), y=slice(115, 140)).values
    assert not calls
    np.testing.assert_array_equal(again, first[:, 5:30, 5:50])


# ── AEF mosaic (one global EPSG:4326 array) ──────────────────────────────────

AEF_PX = 8.983111749910169e-05   # the published mosaic's pixel size, in degrees
AEF_BANDS = 64
# (west, north) origin and size in mosaic pixels for two small stores: one at
# the equator, one at 51.5°N where a mosaic pixel is ~6 x 10 m.
AEF_SITES = {
    "nairobi": {"origin": (36.80, -1.24), "size": (334, 334), "cell": (36.815, -1.255), "zone": 37},
    "london": {"origin": (-0.13, 51.52), "size": (223, 334), "cell": (-0.115, 51.51), "zone": 30},
}


def _aef_store(root_dir: Path, site: dict) -> dict:
    import zarr

    (w, n), (h, wd) = site["origin"], site["size"]
    rng = np.random.default_rng(2)
    emb = rng.integers(-127, 128, size=(len(YEARS), AEF_BANDS, h, wd), dtype=np.int8)
    emb[:, :, 40:60, 100:140] = -128
    path = root_dir / "aef.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update({"proj:code": "EPSG:4326", "spatial:transform": [AEF_PX, 0, w, 0, -AEF_PX, n]})
    root.create_array("embeddings", data=emb, chunks=(1, AEF_BANDS, 128, 128), fill_value=-128)
    root.create_array("time", data=np.array(YEARS, dtype=np.int32))
    return {"path": path, "emb": emb, "origin": (w, n)}


def _stac(path: Path, footprints_by_year: dict) -> None:
    import geopandas as gpd
    import pandas as pd

    rows = [(pd.Timestamp(f"{y}-01-01", tz="UTC"), g) for y, gs in footprints_by_year.items() for g in gs]
    gdf = gpd.GeoDataFrame({"datetime": [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=4326)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path)


@pytest.fixture(params=sorted(AEF_SITES))
def aef_env(request, tmp_path_factory, monkeypatch, tmp_path):
    site = AEF_SITES[request.param]
    store = _aef_store(tmp_path_factory.mktemp(f"aef_{request.param}"), site)
    stac = tmp_path / "stac.parquet"
    w, n = site["origin"]
    # 2017: a footprint over the store. 2018: nothing written there yet.
    _stac(stac, {2017: [box(w - 0.1, n - 0.1, w + 0.1, n + 0.1)], 2018: [box(100, 10, 101, 11)]})
    monkeypatch.setenv("AEF_MOSAIC_STORE", str(store["path"]))
    monkeypatch.setenv("AEF_STAC_INDEX", str(stac))
    _clear_caches()
    zone_zarr._blocks.clear()
    yield tmp_path / "cache", site, store
    _clear_caches()
    zone_zarr._blocks.clear()


def _aef_cell(cache, site, year="2017"):
    paths, tree = build_tile_index(cache, "aef_mosaic", year)
    lon, lat = site["cell"]
    return open_tile(paths[tree.query(box(lon, lat, lon, lat))[0]])


def _manual_sample(store, da, ti=0):
    """Nearest mosaic pixel at each of the DataArray's UTM pixel centres."""
    from dequantize_embeddings import dequantize_alphaearth_embeddings
    from pyproj import Transformer

    xx, yy = np.meshgrid(da.x.values, da.y.values)
    lon, lat = Transformer.from_crs(da.rio.crs, "EPSG:4326", always_xy=True).transform(xx, yy)
    w, n = store["origin"]
    r = np.floor((n - lat) / AEF_PX).astype(int)
    c = np.floor((lon - w) / AEF_PX).astype(int)
    h, wd = store["emb"].shape[2:]
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < wd)
    q = np.full((AEF_BANDS, *r.shape), -128, dtype=np.int8)
    q[:, inside] = store["emb"][ti][:, r[inside], c[inside]]
    v = dequantize_alphaearth_embeddings(q.astype(np.float32))
    v[q == -128] = np.nan
    return v, inside


def test_aef_mosaic_reads_a_square_10m_utm_grid(aef_env):
    cache, site, store = aef_env
    da = _aef_cell(cache, site)
    assert da.shape[0] == AEF_BANDS
    assert da.rio.crs.to_string() == f"EPSG:{32600 + site['zone']}"
    assert np.allclose(np.diff(da.x.values), 10) and np.allclose(np.diff(da.y.values), -10)


def test_aef_mosaic_values_are_nearest_mosaic_pixels(aef_env):
    cache, site, store = aef_env
    from pyproj import Transformer

    da = _aef_cell(cache, site)
    # The store's footprint plus a margin outside it, clipped like crop_patch does.
    (w, n), (h, wd) = store["origin"], store["emb"].shape[2:]
    t = Transformer.from_crs("EPSG:4326", da.rio.crs, always_xy=True)
    sub = da.rio.clip_box(*t.transform_bounds(w - 0.003, n - h * AEF_PX - 0.003,
                                              w + wd * AEF_PX + 0.003, n + 0.003))
    want, inside = _manual_sample(store, sub)
    got = sub.values
    assert 0.5 < inside.mean() < 1.0
    np.testing.assert_array_equal(got, want)
    assert np.isnan(got[:, ~inside]).all()      # outside the store: nodata
    assert np.isnan(want).any()                 # the -128 block came through as NaN


def test_aef_mosaic_coverage_follows_stac_footprints(aef_env):
    cache, site, _ = aef_env
    lon, lat = site["cell"]
    probe = box(lon, lat, lon, lat)
    assert len(build_tile_index(cache, "aef_mosaic", "2017")[1].query(probe)) == 1
    assert len(build_tile_index(cache, "aef_mosaic", "2018")[1].query(probe)) == 0


def test_aef_mosaic_registry():
    m = EMBEDDING_REGISTRY["aef_mosaic"]
    assert (m["in_channels"], m["product"], m["version"], m["status"]) == (64, "alphaearth", "v1", "supported")
    assert m["product"] in PRODUCTS and m["version"] in VERSIONS and m["source"] in SOURCES
    assert "aef_mosaic" in available_embeddings()
    assert "alpha_earth_coop" not in available_embeddings()       # deprecated
    assert not is_comparable("aef_mosaic", "alpha_earth_coop")     # regridded values
    assert not is_comparable("aef_mosaic", "alpha_earth")          # GEE zarr
    assert zone_zarr.extract_chunksize("aef_mosaic") == 64
