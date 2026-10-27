"""Label-footprint windows of a per-UTM-zone embedding store (PLAN-multitemporal S1.0.1).

A *window* is a rectangle on one zone's native 10 m lattice, cut around the
labelled footprints of one (source, AOI, year) plus a context buffer, and
stored exactly as the store holds it -- raw int8 embeddings ``(H, W, B)`` and
raw float32 scales ``(H, W)`` -- so nothing is warped and nothing is lost:

    <root>/<year>/<window_id>.emb.npy      int8    (H, W, B)
    <root>/<year>/<window_id>.scales.npy   float32 (H, W)   NaN / +inf kept as stored
    <root>/<year>/<window_id>.json         written last; its presence means "complete"

``windows.parquet`` beside the year dirs is the manifest (one row per
window-year). Crops never cross a window, so they never cross a UTM zone: a
zone-straddling footprint becomes one window per zone, and the multi-CRS
merge (``tiles.merge_multi_crs``, PLAN-v3 revC B4) is never on this path.

This module is torch-free: the planner, the fetcher and the dataset all use it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from affine import Affine

# Every zone group of the dClimate and OlmoEarth stores shares one lattice
# (asserted against the store attrs by the fetcher, never assumed silently).
ZONE_X0 = 163_840.0
ZONE_Y0 = 9_338_880.0
ZONE_PX = 10.0


def zone_epsg(zone: int) -> int:
    """The store's zone CRS: northern UTM for both hemispheres (negative northings south)."""
    return 32600 + int(zone)


def zone_of_lon(lon) -> np.ndarray:
    return np.clip(np.floor((np.asarray(lon, float) + 180.0) / 6.0).astype(int) + 1, 1, 60)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-")


@dataclass(frozen=True)
class Window:
    window_id: str
    year: int
    zone: int
    row0: int      # zone-lattice offsets of the window's top-left pixel
    col0: int
    height: int
    width: int

    @property
    def epsg(self) -> int:
        return zone_epsg(self.zone)

    @property
    def transform(self) -> Affine:
        return Affine(ZONE_PX, 0.0, ZONE_X0 + self.col0 * ZONE_PX,
                      0.0, -ZONE_PX, ZONE_Y0 - self.row0 * ZONE_PX)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        t = self.transform
        return (t.c, t.f - self.height * ZONE_PX, t.c + self.width * ZONE_PX, t.f)

    def paths(self, root: Path) -> dict[str, Path]:
        d = Path(root) / str(self.year)
        return {k: d / f"{self.window_id}.{k}" for k in ("emb.npy", "scales.npy", "json", "scales.json")}

    def is_complete(self, root: Path) -> bool:
        """Embeddings AND scales stored (the full sidecar exists)."""
        return self.paths(root)["json"].exists()

    def has_scales(self, root: Path) -> bool:
        """Scales stored, by a full fetch or a ``--scales-only`` one."""
        p = self.paths(root)
        return p["json"].exists() or p["scales.json"].exists()

    @classmethod
    def from_row(cls, row) -> "Window":
        get = row.get if isinstance(row, dict) else (lambda k: getattr(row, k))
        return cls(str(get("window_id")), int(get("year")), int(get("zone")), int(get("row0")),
                   int(get("col0")), int(get("height")), int(get("width")))


def bounds_to_lattice(minx: float, miny: float, maxx: float, maxy: float) -> tuple[int, int, int, int]:
    """``(row0, row1, col0, col1)`` of the zone-lattice pixels touching the bounds."""
    col0 = int(np.floor((minx - ZONE_X0) / ZONE_PX))
    col1 = int(np.ceil((maxx - ZONE_X0) / ZONE_PX))
    row0 = int(np.floor((ZONE_Y0 - maxy) / ZONE_PX))
    row1 = int(np.ceil((ZONE_Y0 - miny) / ZONE_PX))
    return row0, row1, col0, col1


def open_window(w: Window, root: Path, mode: str = "r") -> tuple[np.ndarray, np.ndarray]:
    """Memory-mapped ``(emb int8 (H,W,B), scales float32 (H,W))`` of a stored window."""
    p = w.paths(root)
    return np.load(p["emb.npy"], mmap_mode=mode), np.load(p["scales.npy"], mmap_mode=mode)


def dequantise(emb: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """``(H,W,B)`` int8 + ``(H,W)`` scales -> ``(B,H,W)`` float32, NaN where scales are non-finite.

    Same arithmetic as ``geotessera.store.TesseraAccessor.dequantise`` (which
    the streamed extractors use), so window crops equal extracted patches.
    """
    scales = np.asarray(scales, np.float32)
    valid = np.isfinite(scales)
    out = np.asarray(emb).astype(np.float32) * np.where(valid, scales, 0.0)[..., None]
    out[~valid] = np.nan
    return out.transpose(2, 0, 1)


def read_crop(w: Window, root: Path, row: int, col: int, h: int, wd: int) -> np.ndarray:
    """Dequantised ``(B,h,wd)`` crop at window-local ``(row, col)``; outside the window is NaN."""
    emb, scales = open_window(w, root)
    out = np.full((emb.shape[2], h, wd), np.nan, np.float32)
    r0, c0 = max(row, 0), max(col, 0)
    r1, c1 = min(row + h, w.height), min(col + wd, w.width)
    if r1 > r0 and c1 > c0:
        out[:, r0 - row:r1 - row, c0 - col:c1 - col] = dequantise(emb[r0:r1, c0:c1], scales[r0:r1, c0:c1])
    return out


def load_manifest(root: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(root) / "windows.parquet")


def write_sidecar(w: Window, root: Path, stats: dict, kind: str = "json") -> None:
    """``kind`` "json" marks a full window, "scales.json" a scales-only one."""
    p = w.paths(root)[kind]
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"window_id": w.window_id, "year": w.year, "zone": w.zone,
                               "row0": w.row0, "col0": w.col0, "height": w.height,
                               "width": w.width, **stats}, indent=1))
    tmp.replace(p)


# ── mmap-free writing ────────────────────────────────────────────────────────
# Writers never memory-map: several processes holding writable mappings of one
# freshly created file on CephFS zeroed .npy headers (2026-10-23, 177 of 206
# windows). Files are created with an explicit header + ftruncate, written with
# pwrite at computed offsets, and their headers re-checked when complete.

def npy_header(dtype, shape) -> bytes:
    """The exact .npy (v1.0) header bytes ``np.save`` would write for this array."""
    import io
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf, {"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)), "fortran_order": False,
              "shape": tuple(int(s) for s in shape)})
    return buf.getvalue()


def create_npy(path: Path, dtype, shape, sync: bool = False) -> int:
    """Create a full-size, zero-filled (sparse) .npy; returns the data offset.

    No fsync by default: on CephFS it costs ~0.4 s per file, which dominates a
    28k-window fetch, and headers are checked (and repaired) on completion anyway.
    """
    import os
    head = npy_header(dtype, shape)
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
    try:
        os.pwrite(fd, head, 0)
        os.ftruncate(fd, len(head) + nbytes)
        if sync:
            os.fsync(fd)
    finally:
        os.close(fd)
    return len(head)


def pwrite_block(path: Path, offset: int, full_shape: tuple, arr: np.ndarray, row: int, col: int) -> None:
    """Write ``arr`` (h, w, ...) at (row, col) of a C-ordered on-disk array, row segment by row segment."""
    import os
    arr = np.ascontiguousarray(arr)
    inner = int(np.prod(full_shape[2:])) if len(full_shape) > 2 else 1
    item = arr.dtype.itemsize
    stride = full_shape[1] * inner * item
    seg = arr.shape[1] * inner * item
    fd = os.open(path, os.O_WRONLY)
    try:
        flat = arr.reshape(arr.shape[0], -1).view(np.uint8).reshape(arr.shape[0], seg)
        for i in range(arr.shape[0]):
            os.pwrite(fd, flat[i].data, offset + (row + i) * stride + col * inner * item)
    finally:
        os.close(fd)


def ensure_header(path: Path, dtype, shape) -> bool:
    """Rewrite the header if it is not the expected one; returns True if it was intact."""
    import os
    head = npy_header(dtype, shape)
    with open(path, "rb") as f:
        ok = f.read(len(head)) == head
    if not ok:
        fd = os.open(path, os.O_WRONLY)
        try:
            os.pwrite(fd, head, 0)
            os.fsync(fd)
        finally:
            os.close(fd)
    return ok
