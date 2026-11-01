"""Download only the embedding pixels the labels need (PLAN-multitemporal S1.0.1).

Three steps, each resumable:

``plan``   (no network beyond ~60 zone-metadata reads)
    Builds the label footprints -- every So2Sat patch of every city, and every
    WUDAPT polygon that survives the stage-1 hard filters and the split design
    (cores for polygons > 1.5 km2, buffer-dropped and test-A polygons left out,
    none inside a non-sparse So2Sat city) -- buffers them by the crop context
    they need, unions them per (source, AOI, year, UTM zone) and covers each
    connected component with a rectangle on the zone lattice, merging
    rectangles whose union wastes little. Writes ``footprints.parquet``,
    ``windows.parquet`` and the size estimate.

    Years: So2Sat 2017 for all cities and 2018 for training cities; WUDAPT
    ``clip(label_year, 2017, 2025)``. Context: 480 m (half a 96 px crop) for
    So2Sat training cities, 340 m (half a 64 px crop + 2 px) for WUDAPT
    training polygons, 640 m for anything evaluated (culture-10, val, test B),
    which needs sliding-window inference context.

``fetch``
    Streams raw int8 embeddings + raw scales for each window, in 1024 px
    blocks over a process pool, into memmaps under ``--out-root/<year>/``.
    A window's JSON sidecar is written last, with finite / NaN / +inf / -inf
    pixel counts; ``--skip-existing`` skips windows that have one.

``plan-extend``  (stage 2, after ``osm_history.py stability``)
    For every unit whose stability rule extended its ``valid_years`` (S2.1), plans
    tight windows around just those units for each extra year (2018-2025; 2017 is
    gappy in this product). Ids are prefixed ``ext_`` so they never collide with a
    stage-1 window of the same AOI and year. Writes ``windows_extend.parquet`` and
    ``footprints_extend.parquet`` (``fp_row`` = the unit's row in ``footprints.parquet``);
    ``fetch --manifest windows_extend.parquet`` downloads them.

``plan-years``  (stage 2, S2.4)
    The same tight windows for any set of units (``--units``: a parquet with
    ``fp_row``) in every year of ``--years`` they lack, under the id prefix
    ``<tag>_`` -> ``windows_<tag>.parquet`` / ``footprints_<tag>.parquet``. S2.4
    uses it for the revisit-pair polygons (change detection by the HMM).

``report``
    Valid-pixel coverage per AOI x year (whole window and labelled pixels),
    NaN vs +inf inside LCZ G labels, and labelled pixels near a zone edge.

Example::

    python src/extract_label_windows.py plan \\
        --split-dir data/global_split_design \\
        --out-root ${DATA_DIR}/input/GeoTessera/v1.1-dclimate_windows
    python src/extract_label_windows.py fetch --workers 24 --skip-existing \\
        --out-root ${DATA_DIR}/input/GeoTessera/v1.1-dclimate_windows --source so2sat --years 2017
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
for p in (str(SRC), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datasets.label_windows import (  # noqa: E402
    ZONE_PX, ZONE_X0, ZONE_Y0, Window, bounds_to_lattice, create_npy, ensure_header, open_window,
    pwrite_block, slug, write_sidecar, zone_epsg, zone_of_lon,
)

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
EMBEDDING = "tesserav1.1_dclimate"
CULTURE10 = ("Santiago", "San_Jose", "Tehran", "Nairobi", "Sydney",
             "Moscow", "Jakarta", "Munich", "Mumbai", "Guangzhou")
YEARS = range(2017, 2026)
CHUNK = 32            # store inner chunk (px); windows snap to it
BLOCK = 1024          # fetch unit (px)
MERGE_SLACK = 1.25    # merge two rectangles if their union box <= this x their summed area
BYTES_PER_PX = 128 + 4

BUFFER_M = {("so2sat", "train"): 480.0, ("so2sat", "eval"): 640.0,
            ("wudapt", "train"): 340.0, ("wudapt", "eval"): 640.0}


# ── footprints ───────────────────────────────────────────────────────────────

def so2sat_footprints(cities_dir: Path, years: dict | None = None) -> gpd.GeoDataFrame:
    """One row per So2Sat patch and year, EPSG:4326."""
    frames = []
    for d in sorted(p for p in cities_dir.iterdir() if p.is_dir()):
        f = d / f"patches_reference_{d.name}_split.gpkg"
        if not f.exists():
            logger.warning(f"{d.name}: no {f.name}")
            continue
        g = gpd.read_file(f, columns=["patch_id", "dataset", "LCZ_class"]).to_crs(4326)
        role = "eval" if d.name in CULTURE10 else "train"
        g = g.rename(columns={"LCZ_class": "class"})
        g["label_key"] = g["dataset"] + "/" + g["patch_id"].astype(str)
        g["aoi"] = f"so2sat:{d.name}"
        g["role"] = role
        years = years or {"eval": (2017,), "train": (2017, 2018)}
        for year in years[role]:
            frames.append(g.assign(year=year))
    out = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)
    out["source"] = "so2sat"
    out["pid"] = -1
    out["split"] = np.where(out.role == "eval", "test_A", "train")
    logger.info(f"So2Sat: {out.label_key.nunique():,} patch keys over "
                f"{out.aoi.nunique()} cities -> {len(out):,} patch-years")
    return out[["source", "aoi", "year", "role", "split", "class", "pid", "label_key", "geometry"]]


def wudapt_footprints(clean_path: Path, split_dir: Path, so2sat_dir: Path,
                      min_year: int = min(YEARS)) -> gpd.GeoDataFrame:
    """Filtered WUDAPT polygons (cores), at their clipped label year, EPSG:4326."""
    from lcz_wudapt.config import WudaptConfig
    from lcz_wudapt.leakage import assert_no_test_city_admitted, city_label_inventory, sparse_cities
    from lcz_wudapt.multitemporal import HardFilters, core_reduce, filter_polygons

    clean = gpd.read_parquet(clean_path)
    kept, _ = filter_polygons(clean)
    split = pd.read_parquet(split_dir / "polygon_split.parquet",
                            columns=["pid", "aoi", "split", "buffer_drop"])
    g = kept.drop(columns=["aoi"]).merge(split, on="pid", how="inner")
    n0 = len(g)
    g = g[(g.split != "test_A") & ~g.buffer_drop.astype(bool)]
    logger.info(f"WUDAPT: {n0:,} filtered polygons -> {len(g):,} after dropping test-A "
                f"blocks and buffer drops")

    # So2Sat is authoritative inside its cities; WUDAPT only where it is sparse.
    cfg = WudaptConfig()
    cfg.labels.so2sat_dir = str(so2sat_dir)
    admitted = sparse_cities(city_label_inventory(cfg), cfg)
    assert_no_test_city_admitted(admitted)
    bounds = gpd.read_file(so2sat_dir / "so2sat_guppd_bounds.gpkg")[["JRC_NAME_MAIN", "geometry"]]
    blocked = bounds[~bounds.JRC_NAME_MAIN.isin(admitted)]
    pts = gpd.GeoDataFrame(geometry=g.geometry.representative_point(), crs=4326)
    inside = gpd.sjoin(pts, blocked.to_crs(4326), predicate="within", how="inner").index.unique()
    g = g[~g.index.isin(inside)]
    logger.info(f"WUDAPT: {len(inside):,} polygons inside non-sparse So2Sat cities dropped "
                f"(sparse cities admitted: {sorted(admitted)}) -> {len(g):,}")

    ly = pd.to_numeric(g["label_year"], errors="coerce")
    if ly.isna().any():
        logger.warning(f"WUDAPT: {int(ly.isna().sum()):,} polygons without a label year dropped")
    g = g[ly.notna()].copy()
    g["year"] = ly[ly.notna()].clip(min_year, max(YEARS)).astype(int)
    g["clipped_from"] = ly[ly.notna()].astype(int)
    g["geometry"] = core_reduce(g, HardFilters()).values
    g["role"] = np.where(g.split == "train", "train", "eval")
    g["source"] = "wudapt"
    g["label_key"] = "wudapt/" + g["pid"].astype(str)
    return gpd.GeoDataFrame(
        g[["source", "aoi", "year", "role", "split", "class", "pid", "label_key", "clipped_from", "geometry"]],
        geometry="geometry", crs=4326)


# ── windows ──────────────────────────────────────────────────────────────────

def merge_boxes(boxes: np.ndarray, slack: float = MERGE_SLACK) -> np.ndarray:
    """Greedily merge ``(r0, r1, c0, c1)`` rectangles while the union box costs little.

    Two boxes merge when the box around both is at most ``slack`` x the sum of
    their areas (so overlapping or abutting boxes always merge, distant ones
    never do). Repeats until stable.
    """
    b = [tuple(map(int, x)) for x in boxes]
    changed = True
    while changed and len(b) > 1:
        changed = False
        arr = np.array(b, dtype=np.int64)
        area = (arr[:, 1] - arr[:, 0]) * (arr[:, 3] - arr[:, 2])
        used = np.zeros(len(b), bool)
        out = []
        for i in np.argsort(-area):
            if used[i]:
                continue
            cur = arr[i].copy()
            cur_area = area[i]
            used[i] = True
            while True:
                r0 = np.minimum(arr[:, 0], cur[0]); r1 = np.maximum(arr[:, 1], cur[1])
                c0 = np.minimum(arr[:, 2], cur[2]); c1 = np.maximum(arr[:, 3], cur[3])
                ok = (~used) & ((r1 - r0) * (c1 - c0) <= slack * (area + cur_area))
                if not ok.any():
                    break
                j = int(np.flatnonzero(ok)[0])
                cur = np.array([r0[j], r1[j], c0[j], c1[j]])
                cur_area = (cur[1] - cur[0]) * (cur[3] - cur[2])
                used[j] = True
                changed = True
            out.append(tuple(int(v) for v in cur))
        b = out
    return np.array(b, dtype=np.int64).reshape(-1, 4)


def plan_windows(fp: gpd.GeoDataFrame) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Cover each (source, aoi, year, zone) footprint set with merged lattice rectangles."""
    fp = fp.copy()
    fp["zone"] = zone_of_lon(fp.geometry.representative_point().x.to_numpy())
    fp["buffer_m"] = [BUFFER_M[(s, r)] for s, r in zip(fp.source, fp.role)]
    fp["window_id"] = ""
    rows = []
    for (source, aoi, year, zone), g in fp.groupby(["source", "aoi", "year", "zone"], sort=True):
        gz = g.geometry.to_crs(zone_epsg(zone))
        buffered = shapely.buffer(gz.values, g.buffer_m.to_numpy())
        parts = shapely.get_parts(shapely.union_all(buffered))
        bnds = shapely.bounds(parts)
        boxes = np.array([bounds_to_lattice(*b) for b in bnds], dtype=np.int64)
        # snap outward to the store's chunk lattice: partial chunks cost a whole chunk anyway
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] // CHUNK) * CHUNK
        boxes[:, [1, 3]] = -((-boxes[:, [1, 3]]) // CHUNK) * CHUNK
        boxes = merge_boxes(boxes)
        pts = shapely.get_coordinates(shapely.point_on_surface(gz.values))
        col = (pts[:, 0] - ZONE_X0) / ZONE_PX
        row = (ZONE_Y0 - pts[:, 1]) / ZONE_PX
        ids = np.full(len(g), "", dtype=object)
        for k, (r0, r1, c0, c1) in enumerate(boxes):
            wid = f"{source}_{slug(aoi.replace('so2sat:', ''))}_{year}_z{zone:02d}_{k:03d}"
            inside = (row >= r0) & (row < r1) & (col >= c0) & (col < c1) & (ids == "")
            ids[inside] = wid
            sub = g[inside]
            rows.append({"window_id": wid, "source": source, "aoi": aoi, "year": int(year),
                         "zone": int(zone), "row0": int(r0), "col0": int(c0),
                         "height": int(r1 - r0), "width": int(c1 - c0),
                         "n_footprints": int(inside.sum()),
                         "label_km2": float(gz[inside].area.sum() / 1e6),
                         "split": ",".join(sorted(sub.split.unique()))})
        if (ids == "").any():
            raise RuntimeError(f"{source}/{aoi}/{year}/z{zone}: {int((ids == '').sum())} "
                               "footprints fell outside every window")
        fp.loc[g.index, "window_id"] = ids
    win = pd.DataFrame(rows)
    win["n_px"] = win.height.astype(np.int64) * win.width
    win["bytes"] = win.n_px * BYTES_PER_PX
    return win, fp


def cmd_plan(args) -> None:
    for spec in args.buffer_m or []:            # e.g. wudapt:eval=340
        key, val = spec.split("=")
        BUFFER_M[tuple(key.split(":"))] = float(val)
    logger.info(f"context buffers (m): {BUFFER_M}")
    out = args.out_root
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    if "so2sat" in args.source:
        yrs = args.so2sat_years
        parts.append(so2sat_footprints(args.cities_dir, {"eval": yrs, "train": yrs} if yrs else None))
    if "wudapt" in args.source:
        parts.append(wudapt_footprints(args.wudapt_clean, args.split_dir, args.so2sat_dir,
                                       min_year=args.min_label_year))
    fp = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
    win, fp = plan_windows(fp)
    fp.to_parquet(out / "footprints.parquet")
    win.to_parquet(out / "windows.parquet", index=False)

    tb = 1e12
    by = win.groupby(["source", "year"]).agg(windows=("window_id", "size"), aois=("aoi", "nunique"),
                                             gpx=("n_px", lambda s: s.sum() / 1e9),
                                             label_km2=("label_km2", "sum"), TB=("bytes", lambda s: s.sum() / tb))
    lines = ["# Label-window download estimate", "",
             f"{len(win):,} windows, {win.aoi.nunique():,} AOIs, {win.n_px.sum() / 1e9:.2f} Gpx, "
             f"**{win.bytes.sum() / tb:.3f} TB** at {BYTES_PER_PX} B/px (int8 embeddings + float32 scales).",
             f"Labelled area {win.label_km2.sum():,.0f} km2 -> window area {win.n_px.sum() * 1e-4:,.0f} km2 "
             f"(context + rectangle overhead x{win.n_px.sum() * 1e-4 / max(win.label_km2.sum(), 1e-9):.1f}).", "",
             by.round(3).to_markdown(), ""]
    (out / "plan_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def cmd_plan_extend(args) -> None:
    out = args.out_root
    st = pd.read_parquet(args.stability, columns=["fp_row", "rule", "valid_years", "source_years"])
    st = st[st.rule.isin(["R1", "R2", "R3"])]
    years = np.asarray(args.years or list(range(2018, 2026)))
    bit = lambda v: ((v.to_numpy(np.int64)[:, None] >> (years - min(YEARS))) & 1).astype(bool)  # noqa: E731
    extra = bit(st.valid_years) & ~bit(st.source_years)
    fp = gpd.read_parquet(out / "footprints.parquet").iloc[st.fp_row.to_numpy()]
    fp = fp.drop(columns=["window_id", "zone", "buffer_m"]).assign(fp_row=st.fp_row.to_numpy())
    wins, fps = [], []
    for k, y in enumerate(years):
        if not extra[:, k].any():
            continue
        win, f = plan_windows(fp[extra[:, k]].assign(year=int(y)))
        win["window_id"], f["window_id"] = "ext_" + win.window_id, "ext_" + f.window_id
        wins.append(win)
        fps.append(f)
    win = pd.concat(wins, ignore_index=True)
    fpx = gpd.GeoDataFrame(pd.concat(fps, ignore_index=True), crs=4326)
    win.to_parquet(out / "windows_extend.parquet", index=False)
    fpx.to_parquet(out / "footprints_extend.parquet")
    by = win.groupby("year").agg(windows=("window_id", "size"), GB=("bytes", lambda s: s.sum() / 1e9))
    logger.info(f"{len(st):,} extended units -> {len(win):,} window-years, {win.bytes.sum() / 1e12:.3f} TB\n"
                + by.round(1).to_string())


def cmd_plan_years(args) -> None:
    out = args.out_root
    rows = pd.read_parquet(args.units, columns=["fp_row"]).fp_row.unique()
    fp = gpd.read_parquet(out / "footprints.parquet").iloc[rows]
    fp = fp.drop(columns=["window_id", "zone", "buffer_m"]).assign(fp_row=rows)
    wins, fps = [], []
    for y in args.years or list(range(2018, 2026)):
        g = fp[fp.year != y]                       # the unit's own label year is a stage-1 window
        if g.empty:
            continue
        win, f = plan_windows(g.assign(year=int(y)))
        win["window_id"], f["window_id"] = f"{args.tag}_" + win.window_id, f"{args.tag}_" + f.window_id
        wins.append(win)
        fps.append(f)
    win = pd.concat(wins, ignore_index=True)
    win.to_parquet(out / f"windows_{args.tag}.parquet", index=False)
    gpd.GeoDataFrame(pd.concat(fps, ignore_index=True), crs=4326).to_parquet(out / f"footprints_{args.tag}.parquet")
    logger.info(f"{len(rows):,} units -> {len(win):,} window-years, {win.bytes.sum() / 1e12:.3f} TB "
                f"-> windows_{args.tag}.parquet")


# ── fetch ────────────────────────────────────────────────────────────────────

_BULK_CONFIG = {"async.concurrency": 32}   # coalescing ON: windows read whole runs of chunks


def _fetch_block(task) -> tuple[str, int, dict, int]:
    """Read one block of one window from the store into the window's memmaps."""
    import zarr

    from datasets import zone_zarr as zz

    wrow, root, cache_dir, r, c, h, wd, off_e, off_s = task
    w = Window.from_row(wrow)
    # off_s is None: a single-block window this worker owns end to end
    # (create, write, header check, sidecar), so the main process does no
    # per-file metadata I/O -- on CephFS that was ~0.85 s per window.
    solo = off_s is None
    scales_only = off_e is None if not solo else wrow.get("_scales_only", False)
    if solo:
        p = w.paths(root)
        p["emb.npy"].parent.mkdir(parents=True, exist_ok=True)
        off_s = create_npy(p["scales.npy"], np.float32, (w.height, w.width))
        off_e = None if scales_only else create_npy(p["emb.npy"], np.int8, (w.height, w.width, 128))
    src = zz.SOURCES[EMBEDDING]
    zone = zz._zone(src.store_location(), cache_dir, os.getpid(), w.zone)
    if (zone["x0"], zone["y0"], zone["px"]) != (ZONE_X0, ZONE_Y0, ZONE_PX):
        raise RuntimeError(f"utm{w.zone:02d} lattice {zone['x0'], zone['y0'], zone['px']} "
                           "differs from label_windows' constants")
    ti = zone["years"].index(w.year)
    n_rows, n_cols = zone["shape"]
    R0, C0 = w.row0 + r, w.col0 + c                       # zone-lattice block origin
    rr0, rr1 = max(R0, 0), min(R0 + h, n_rows)
    cc0, cc1 = max(C0, 0), min(C0 + wd, n_cols)

    scales = np.full((h, wd), np.nan, np.float32)
    emb = None if off_e is None else np.zeros((h, wd, src.n_bands), np.int8)   # None: scales only
    if rr1 > rr0 and cc1 > cc0:
        with zarr.config.set(_BULK_CONFIG):
            if emb is not None:
                e = zone["embeddings"][ti, :, rr0:rr1, cc0:cc1]
                emb[rr0 - R0:rr1 - R0, cc0 - C0:cc1 - C0] = np.moveaxis(e, 0, -1)
            scales[rr0 - R0:rr1 - R0, cc0 - C0:cc1 - C0] = zone["group"]["scales"][ti, rr0:rr1, cc0:cc1]

    p = w.paths(root)
    if emb is not None:
        pwrite_block(p["emb.npy"], off_e, (w.height, w.width, src.n_bands), emb, r, c)
    pwrite_block(p["scales.npy"], off_s, (w.height, w.width), scales, r, c)
    stats = {"n_px": int(scales.size), "n_finite": int(np.isfinite(scales).sum()),
             "n_nan": int(np.isnan(scales).sum()), "n_posinf": int(np.isposinf(scales).sum()),
             "n_neginf": int(np.isneginf(scales).sum())}
    if solo:
        _finalize(w, root, stats, scales_only)
        stats = dict(stats, _finalized=True)
    return w.window_id, w.year, stats, (0 if emb is None else emb.nbytes) + scales.nbytes


def _finalize(w: Window, root, stats: dict, scales_only: bool) -> bool:
    """Check (repair) the headers of a fully written window, then write its sidecar."""
    p = w.paths(root)
    intact = ensure_header(p["scales.npy"], np.float32, (w.height, w.width))
    if not scales_only:
        intact &= ensure_header(p["emb.npy"], np.int8, (w.height, w.width, 128))
    if not intact:
        logger.warning(f"{w.window_id}: header was damaged and has been rewritten")
    write_sidecar(w, root, dict(stats) | {"header_rewritten": not intact},
                  kind="scales.json" if scales_only else "json")
    return intact


def select_windows(win: pd.DataFrame, args) -> pd.DataFrame:
    sel = win
    if args.source:
        sel = sel[sel.source.isin(args.source)]
    if args.years:
        sel = sel[sel.year.isin(args.years)]
    if args.aoi:
        sel = sel[sel.aoi.isin(args.aoi)]
    if args.window_id:
        sel = sel[sel.window_id.isin(args.window_id)]
    return sel


def cmd_fetch(args) -> None:
    root = args.out_root
    win = select_windows(pd.read_parquet(root / getattr(args, "manifest", "windows.parquet")), args)
    todo = [Window.from_row(r) for r in win.itertuples(index=False)]
    scales_only = getattr(args, "scales_only", False)
    if args.skip_existing:
        done = (lambda w: w.has_scales(root)) if scales_only else (lambda w: w.is_complete(root))
        todo = [w for w in todo if not done(w)]
    total_px = sum(w.height * w.width for w in todo)
    bpp = 4 if scales_only else BYTES_PER_PX
    logger.info(f"fetch{' (scales only)' if scales_only else ''}: {len(todo):,} windows to do "
                f"({len(win) - len(todo):,} done), {total_px / 1e9:.3f} Gpx, {total_px * bpp / 1e9:,.1f} GB")
    if not todo:
        return

    todo.sort(key=lambda w: (w.year, w.zone, w.row0, w.col0))
    tasks, remaining = [], {}
    for w in todo:
        row = {k: getattr(w, k) for k in ("window_id", "year", "zone", "row0", "col0", "height", "width")}
        if w.height <= BLOCK and w.width <= BLOCK:      # the worker owns it end to end
            row["_scales_only"] = scales_only
            tasks.append((row, str(root), str(args.cache_dir), 0, 0, w.height, w.width, None, None))
            remaining[(w.window_id, w.year)] = 1
            continue
        p = w.paths(root)
        p["emb.npy"].parent.mkdir(parents=True, exist_ok=True)
        p["json"].unlink(missing_ok=True)
        p["scales.json"].unlink(missing_ok=True)
        off_e = None if scales_only else create_npy(p["emb.npy"], np.int8, (w.height, w.width, 128))
        off_s = create_npy(p["scales.npy"], np.float32, (w.height, w.width))
        n = 0
        for r in range(0, w.height, BLOCK):
            for c in range(0, w.width, BLOCK):
                tasks.append((row, str(root), str(args.cache_dir), r, c,
                              min(BLOCK, w.height - r), min(BLOCK, w.width - c), off_e, off_s))
                n += 1
        remaining[(w.window_id, w.year)] = n
    by_key = {(w.window_id, w.year): w for w in todo}
    acc: dict = defaultdict(lambda: defaultdict(int))

    t0, done_bytes, done_blocks, failed = time.time(), 0, 0, 0
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        futs = {pool.submit(_fetch_block, t): t for t in tasks}
        for fut in as_completed(futs):
            try:
                wid, year, stats, nbytes = fut.result()
            except Exception as exc:  # the window stays incomplete; --skip-existing retries it
                failed += 1
                t = futs[fut]
                logger.warning(f"block failed {t[0]['window_id']} ({t[3]},{t[4]}): {exc}")
                continue
            finalized = stats.pop("_finalized", False)
            for k, v in stats.items():
                acc[(wid, year)][k] += v
            done_bytes += nbytes
            done_blocks += 1
            remaining[(wid, year)] -= 1
            if remaining[(wid, year)] == 0 and not finalized:
                _finalize(by_key[(wid, year)], root, dict(acc[(wid, year)]), scales_only)
            if done_blocks % (50 if len(tasks) < 5000 else 1000) == 0 or done_blocks == len(tasks):
                dt = time.time() - t0
                logger.info(f"  {done_blocks:,}/{len(tasks):,} blocks | {done_bytes / 1e9:,.1f} GB "
                            f"| {done_bytes / 1e6 / dt:,.1f} MB/s | eta "
                            f"{(len(tasks) - done_blocks) * dt / done_blocks / 3600:.2f} h")
    n_ok = sum(1 for k, v in remaining.items() if v == 0)
    logger.info(f"fetch done: {n_ok:,}/{len(todo):,} windows complete, {failed} failed blocks, "
                f"{(time.time() - t0) / 60:.1f} min")


# ── verify ───────────────────────────────────────────────────────────────────

def _verify_window(task) -> dict:
    """Compare k random chunk-sized tiles of a stored window with a fresh store read."""
    import zarr

    from datasets import zone_zarr as zz

    wrow, root, cache_dir, k, seed = task
    w = Window.from_row(wrow)
    src = zz.SOURCES[EMBEDDING]
    zone = zz._zone(src.store_location(), cache_dir, os.getpid(), w.zone)
    ti = zone["years"].index(w.year)
    rng = np.random.default_rng(seed)
    try:
        em, sm = open_window(w, root)
    except Exception as exc:
        return {"window_id": w.window_id, "year": w.year, "ok": False, "error": str(exc)[:200]}
    bad = 0
    # (0, 0) always: the first rows share an object with the .npy header, which
    # this CephFS mount has been seen to zero (headers are repaired on completion).
    starts = [(0, 0)] + [(int(rng.integers(0, max(w.height - CHUNK, 0) + 1)),
                          int(rng.integers(0, max(w.width - CHUNK, 0) + 1))) for _ in range(k)]
    for r, c in starts:
        h, wd = min(CHUNK, w.height - r), min(CHUNK, w.width - c)
        R, C = w.row0 + r, w.col0 + c
        if R < 0 or C < 0 or R + h > zone["shape"][0] or C + wd > zone["shape"][1]:
            continue
        with zarr.config.set(_BULK_CONFIG):
            e = np.moveaxis(zone["embeddings"][ti, :, R:R + h, C:C + wd], 0, -1)
            s = zone["group"]["scales"][ti, R:R + h, C:C + wd]
        same = (np.array_equal(em[r:r + h, c:c + wd], e)
                and np.array_equal(sm[r:r + h, c:c + wd], s, equal_nan=True))
        bad += not same
    return {"window_id": w.window_id, "year": w.year, "ok": bad == 0, "bad_tiles": bad}


def cmd_verify(args) -> None:
    root = args.out_root
    win = select_windows(pd.read_parquet(root / "windows.parquet"), args)
    done = [r for r in win.itertuples(index=False) if Window.from_row(r).is_complete(root)]
    tasks = [({k: getattr(r, k) for k in ("window_id", "year", "zone", "row0", "col0", "height", "width")},
              str(root), str(args.cache_dir), args.tiles, i) for i, r in enumerate(done)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        res = pd.DataFrame(list(pool.map(_verify_window, tasks)))
    res.to_parquet(root / f"verify_{args.tag}.parquet", index=False)
    bad = res[~res.ok]
    print(f"verified {len(res):,} complete windows x {args.tiles} tiles: {len(bad):,} with mismatches")
    if len(bad):
        print(bad.head(20).to_string())
    if args.invalidate and len(bad):
        for r in bad.itertuples():
            row = win[(win.window_id == r.window_id) & (win.year == r.year)].iloc[0]
            Window.from_row(row).paths(root)["json"].unlink(missing_ok=True)
        print(f"invalidated {len(bad):,} windows (their sidecars removed; --skip-existing refetches them)")


# ── report ───────────────────────────────────────────────────────────────────

_RG: dict = {}   # fork-inherited footprints for the report pool


def _report_window(wrow: dict) -> dict | None:
    """Coverage, LCZ-G validity and zone-edge exposure of one stored window (scales only)."""
    import json

    import rasterio.features
    from pyproj import Transformer

    root = _RG["root"]
    w = Window.from_row(wrow)
    p = w.paths(root)
    side_p = p["json"] if p["json"].exists() else p["scales.json"]
    if not side_p.exists():
        return None
    side = json.loads(side_p.read_text())
    scales = np.load(p["scales.npy"], mmap_mode="r")
    idx = _RG["groups"].get((w.window_id, w.year))
    sub = _RG["fp"].loc[idx] if idx is not None else _RG["fp"].iloc[:0]
    geoms = gpd.GeoSeries(sub.geometry.values, crs=4326).to_crs(w.epsg)
    rec = {k: wrow[k] for k in ("window_id", "source", "aoi", "year", "zone", "split")}
    rec.update({k: side[k] for k in ("n_px", "n_finite", "n_nan", "n_posinf", "n_neginf")})
    lab = (rasterio.features.rasterize(((g, int(c)) for g, c in zip(geoms.values, sub["class"])),
                                       out_shape=(w.height, w.width), transform=w.transform, fill=0,
                                       dtype="uint8") if len(sub) else np.zeros((w.height, w.width), np.uint8))
    s = np.asarray(scales)
    for tag, m in (("label", lab > 0), ("G", lab == 17)):
        v = s[m]
        rec[f"{tag}_px"] = int(m.sum())
        rec[f"{tag}_finite"] = int(np.isfinite(v).sum())
        rec[f"{tag}_nan"] = int(np.isnan(v).sum())
        rec[f"{tag}_posinf"] = int(np.isposinf(v).sum())
    rec["label_px_near_zone_edge"] = rec["label_px_outside_zone"] = 0
    if rec["label_px"]:
        rr, cc = np.nonzero(lab > 0)
        xs = w.transform.c + (cc + 0.5) * ZONE_PX
        ys = w.transform.f - (rr + 0.5) * ZONE_PX
        lon, lat = Transformer.from_crs(w.epsg, 4326, always_xy=True).transform(xs, ys)
        west = -180.0 + (w.zone - 1) * 6.0
        dist_deg = np.minimum(lon - west, west + 6.0 - lon)
        near = dist_deg * 111_320.0 * np.cos(np.radians(lat)) < 480.0   # half a 96 px crop
        rec["label_px_near_zone_edge"] = int(near.sum())
        rec["label_px_outside_zone"] = int((dist_deg < 0).sum())
    return rec


def cmd_report(args) -> None:
    """Coverage per AOI x year from stored scales, LCZ G validity, zone-edge exposure (S1.0.2/3)."""
    root = args.out_root
    win = select_windows(pd.read_parquet(root / "windows.parquet"), args)
    fp = gpd.read_parquet(root / "footprints.parquet", columns=["window_id", "year", "class", "geometry"])
    fp = fp[fp.window_id.isin(win.window_id)].reset_index(drop=True)
    _RG.update(root=root, fp=fp, groups=fp.groupby(["window_id", "year"]).groups)
    rows_in = [r._asdict() for r in win.itertuples(index=False)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        rows = [r for r in pool.map(_report_window, rows_in, chunksize=16) if r is not None]
    df = pd.DataFrame(rows)
    df["valid_frac"] = df.n_finite / df.n_px
    df["label_valid_frac"] = df.label_finite / df.label_px.clip(lower=1)
    df.to_parquet(root / f"coverage_{args.tag}.parquet", index=False)
    aoi = df.groupby(["source", "aoi", "year"]).agg(
        windows=("window_id", "size"), split=("split", "first"), n_px=("n_px", "sum"),
        n_finite=("n_finite", "sum"), label_px=("label_px", "sum"), label_finite=("label_finite", "sum"))
    aoi["valid_frac"] = aoi.n_finite / aoi.n_px
    aoi["label_valid_frac"] = aoi.label_finite / aoi.label_px.clip(lower=1)
    aoi.reset_index().to_parquet(root / f"coverage_aoi_{args.tag}.parquet", index=False)
    print(f"{len(df):,} of {len(win):,} windows stored | AOI-years {len(aoi):,} | labelled px valid "
          f"{df.label_finite.sum() / max(df.label_px.sum(), 1):.4f} | AOI-years < 75% labelled-valid: "
          f"{int((aoi.label_valid_frac < 0.75).sum()):,}")
    print(f"G px {df.G_px.sum():,}: finite {df.G_finite.sum():,} NaN {df.G_nan.sum():,} "
          f"+inf {df.G_posinf.sum():,}")
    print(f"labelled px: NaN {df.label_nan.sum():,} +inf {df.label_posinf.sum():,} | within 480 m of a "
          f"zone edge {df.label_px_near_zone_edge.sum():,} | beyond the zone {df.label_px_outside_zone.sum():,}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan-extend")
    p.add_argument("--out-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    p.add_argument("--stability", type=Path,
                   default=DATA_DIR / "output/lcz_multitemporal/labels/stability.parquet")
    p.add_argument("--years", type=int, nargs="*", help="extra years to plan (default 2018-2025)")
    p = sub.add_parser("plan-years")
    p.add_argument("--out-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    p.add_argument("--units", type=Path, required=True, help="parquet with an fp_row column")
    p.add_argument("--tag", required=True, help="window id prefix and manifest suffix, e.g. rev")
    p.add_argument("--years", type=int, nargs="*", help="default 2018-2025")
    for name in ("plan", "fetch", "report", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--out-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
        p.add_argument("--source", nargs="*", default=["so2sat", "wudapt"], choices=["so2sat", "wudapt"])
        if name == "plan":
            p.add_argument("--so2sat-dir", type=Path, default=DATA_DIR / "input/So2Sat-LCZ42/v4")
            p.add_argument("--cities-dir", type=Path, default=DATA_DIR / "input/So2Sat-LCZ42/v4/cities")
            p.add_argument("--wudapt-clean", type=Path,
                           default=DATA_DIR / "output/lcz_wudapt/wudapt_clean_af539f4873b4.parquet")
            p.add_argument("--split-dir", type=Path, default=REPO / "data/global_split_design")
            p.add_argument("--so2sat-years", type=int, nargs="*",
                           help="So2Sat years for every city (default: 2017 all + 2018 training cities)")
            p.add_argument("--min-label-year", type=int, default=min(YEARS),
                           help="WUDAPT label years below this are clipped up to it (default 2017)")
            p.add_argument("--buffer-m", nargs="*", metavar="SOURCE:ROLE=M",
                           help="override a context buffer, e.g. wudapt:eval=340")
        else:
            p.add_argument("--years", type=int, nargs="*")
            p.add_argument("--aoi", nargs="*")
            p.add_argument("--window-id", nargs="*")
        if name in ("fetch", "verify", "report"):
            p.add_argument("--workers", type=int, default=24)
            p.add_argument("--cache-dir", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_cache")
        if name == "fetch":
            p.add_argument("--manifest", default="windows.parquet",
                           help="window table under --out-root (windows_extend.parquet: stage-2 years)")
            p.add_argument("--skip-existing", action="store_true")
            p.add_argument("--scales-only", action="store_true",
                           help="store only the scales (4 B/px): enough for coverage / water / seam checks")
        if name == "verify":
            p.add_argument("--tiles", type=int, default=4, help="random 32 px tiles checked per window")
            p.add_argument("--invalidate", action="store_true", help="remove sidecars of mismatching windows")
        if name in ("report", "verify"):
            p.add_argument("--tag", default="all")
    args = ap.parse_args()
    {"plan": cmd_plan, "plan-extend": cmd_plan_extend, "plan-years": cmd_plan_years, "fetch": cmd_fetch,
     "report": cmd_report, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
