"""Multi-source segmentation crops on the stage-1 label windows (PLAN-multitemporal S1.3).

Labels live in ``<labels>/<year>/<window_id>.labels.npz`` (``build_multitemporal_labels.py``),
pixel-aligned with the embedding windows of ``extract_label_windows.py``. Training
cuts crops from both on the fly; nothing is pre-tiled.

**Label index** (``build_index``, once per label build). The label rasters are a
few percent labelled, so each split's labelled pixels are flattened into one
sparse table, memory-mapped by every loader worker:

    <index>/<split>/{idx int32 (row-major flat pixel), bitmask uint32, weight float16,
                     pid int32, source uint8, eroded bool}.npy
    <index>/<split>/windows.parquet   window geometry + [off0, off1) into the arrays
    <index>/<split>/polygons.parquet  one row per pid: centre pixel, pixel counts
    <index>/train/anchors.parquet     anchor pixels for the crop sampler

``eroded`` = labelled and all four neighbours carry the same bitmask (a 1 px
erosion of every uniform label region). The loss sees only eroded, finite,
non-zero-weight pixels. Anchors are eroded, weighted pixels: up to
``ANCHORS_PER_PID`` per WUDAPT polygon or So2Sat patch.

**Sampling** (``HierBatchSampler``, S1.3.4): each batch holds one source (so one
crop size) drawn from ``source_mix``; each crop draws an AOI with p ∝
(labelled px)^alpha, then a class present there with p ∝ freq^-beta (global
train frequency), then a uniform anchor of that class. No pid is drawn more than
``pid_cap`` times per epoch. The sampler runs in the main process, so the cap is
exact; the loader workers only read crops.

**Crops** (``CropDataset``): ``crop_px[source]`` square, the anchor placed with up
to a quarter-crop of jitter from the centre, clamped into the window. A crop is
rejected (None) unless it has >= ``min_label_px`` loss pixels and >= ``min_valid``
finite embedding pixels. Raw int8 + scales are returned; dequantising and
normalising happen on the GPU (``training/multisource.py``).

**Stage-2 extended index** (``build-index-ext``, S2.3 rung R4): the stage-1 train
windows plus the ``ext_*`` windows of ``build_extended_labels.py`` (the same unit's
labels in the other years its S2.1 rule makes valid), with val / test linked from the
stage-1 index. Each anchor carries ``w`` = 1 / (windows of its pid), so a unit keeps its
stage-1 sampling mass, spread uniformly over its valid years (year jitter).

**Eval crops** (``EvalCrops``): one crop per polygon / patch centred on it,
built once into an on-disk cache and memory-mapped by every run.

Example::

    python src/datasets/multisource_seg.py build-index --workers 32
"""

from __future__ import annotations

import argparse
import os
import zlib
from collections import OrderedDict, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import Dataset

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
WINDOWS_ROOT = DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows"
LABELS_ROOT = DATA_DIR / "output/lcz_multitemporal/labels"
INDEX_ROOT = DATA_DIR / "output/lcz_multitemporal/label_index"
N_LCZ = 17
SOURCES = {"so2sat": 1, "wudapt": 2}
ARRAYS = {"idx": np.int32, "bitmask": np.uint32, "weight": np.float16, "pid": np.int32,
          "source": np.uint8, "eroded": np.bool_}
ANCHORS_PER_PID = {1: 2, 2: 20}       # So2Sat patch, WUDAPT polygon


# ── sparse label index ───────────────────────────────────────────────────────

def eroded_mask(bitmask: np.ndarray) -> np.ndarray:
    """Labelled pixels whose four neighbours carry the same bitmask (window edges never)."""
    er = np.zeros(bitmask.shape, bool)
    b = bitmask[1:-1, 1:-1]
    er[1:-1, 1:-1] = ((b > 0) & (b == bitmask[:-2, 1:-1]) & (b == bitmask[2:, 1:-1])
                      & (b == bitmask[1:-1, :-2]) & (b == bitmask[1:-1, 2:]))
    return er


def _sparse_window(task) -> dict:
    """One window's labelled pixels, its polygon centres and (train) its anchors."""
    path, width, want_anchors, key = task
    z = np.load(path)
    bm = z["bitmask"]
    flat = np.flatnonzero(bm > 0)
    out = {"idx": flat.astype(np.int32), "bitmask": bm.ravel()[flat],
           "weight": z["weight"].ravel()[flat], "pid": z["pid"].ravel()[flat],
           "source": z["source"].ravel()[flat], "eroded": eroded_mask(bm).ravel()[flat]}
    r, c = np.divmod(flat, width)
    df = pd.DataFrame({"pid": out["pid"], "r": r, "c": c, "er": out["eroded"]})
    df = df[df.pid != 0]
    g = df.groupby("pid")
    stats = g.agg(n_px=("r", "size"), n_eroded=("er", "sum"), rm=("r", "mean"), cm=("c", "mean"))
    # centre = the polygon's own pixel nearest its mean (a concave polygon's mean may lie outside it)
    df = df.join(stats[["rm", "cm"]], on="pid")
    df["d"] = (df.r - df.rm) ** 2 + (df.c - df.cm) ** 2
    centre = df.loc[df.groupby("pid").d.idxmin(), ["pid", "r", "c"]].set_index("pid")
    polys = stats[["n_px", "n_eroded"]].join(centre).reset_index()
    res = {"arrays": out, "polys": polys}
    if want_anchors:
        ok = out["eroded"] & (out["weight"] > 0) & (out["pid"] != 0)
        a = pd.DataFrame({"r": r[ok], "c": c[ok], "pid": out["pid"][ok], "bitmask": out["bitmask"][ok],
                          "source": out["source"][ok]})
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        a = a.iloc[rng.permutation(len(a))]
        k = a.source.map(ANCHORS_PER_PID).fillna(1).astype(int)
        a = a[a.groupby("pid").cumcount() < k]
        res["anchors"] = a
    return res


def lowest_class(bitmask: np.ndarray) -> np.ndarray:
    """LCZ code (1-17) of the lowest set bit; 0 for an empty mask."""
    bm = np.asarray(bitmask, np.int64)
    low = bm & -bm
    return np.where(bm > 0, np.log2(np.maximum(low, 1)).astype(np.int64) + 1, 0)


def build_index(split: str, windows: pd.DataFrame, labels_root: Path, out_dir: Path,
                wudapt_class: pd.Series, workers: int) -> None:
    """Write the sparse index of one split (see module docstring). A ``labels_root``
    column in ``windows`` overrides ``labels_root`` per window."""
    win = windows[windows.split == split].copy()
    roots = win.labels_root if "labels_root" in win else pd.Series(str(labels_root), index=win.index)
    win["path"] = [Path(r) / str(y) / f"{w}.labels.npz" for r, w, y in zip(roots, win.window_id, win.year)]
    missing = ~win.path.map(Path.exists)
    if missing.any():
        logger.warning(f"{split}: {int(missing.sum())} windows have no labels file; skipped")
    win = win[~missing].reset_index(drop=True)
    tasks = [(str(p), int(w), split == "train", f"{i}:{y}")
             for p, w, i, y in zip(win.path, win.width, win.window_id, win.year)]
    parts = {k: [] for k in ARRAYS}
    polys, anchors, offs = [], [], [0]
    with get_context("fork").Pool(workers) as pool:
        for i, res in enumerate(pool.imap(_sparse_window, tasks, chunksize=4)):
            for k in ARRAYS:
                parts[k].append(res["arrays"][k].astype(ARRAYS[k], copy=False))
            offs.append(offs[-1] + len(res["arrays"]["idx"]))
            polys.append(res["polys"].assign(win=i))
            if "anchors" in res:
                anchors.append(res["anchors"].assign(win=i))
            if (i + 1) % 2000 == 0:
                logger.info(f"  {split}: {i + 1:,}/{len(tasks):,} windows, {offs[-1] / 1e6:,.0f} M px")
    d = out_dir / split
    d.mkdir(parents=True, exist_ok=True)
    for k in ARRAYS:
        np.save(d / f"{k}.npy", np.concatenate(parts[k]) if parts[k] else np.zeros(0, ARRAYS[k]))
        parts[k] = None
    win["off0"], win["off1"] = offs[:-1], offs[1:]
    win.drop(columns=[c for c in ("path", "labels_root") if c in win]).to_parquet(d / "windows.parquet",
                                                                                 index=False)
    pol = pd.concat(polys, ignore_index=True)
    pol.to_parquet(d / "polygons.parquet", index=False)
    if anchors:
        a = pd.concat(anchors, ignore_index=True)
        a["cls"] = np.where(a.source == SOURCES["wudapt"],
                            a.pid.map(wudapt_class).fillna(0).astype(int), lowest_class(a.bitmask.to_numpy()))
        a["aoi"] = win.aoi.to_numpy()[a.win.to_numpy()]
        a = a[a.cls > 0].drop(columns="bitmask").reset_index(drop=True)
        a["w"] = 1.0 / a.groupby("pid").win.transform("nunique")      # 1 in stage 1: one window per pid
        a.to_parquet(d / "anchors.parquet", index=False)
        logger.info(f"{split}: {len(a):,} anchors over {a.pid.nunique():,} pids")
    logger.info(f"{split}: {len(win):,} windows, {offs[-1] / 1e6:,.1f} M labelled px, {len(pol):,} pids -> {d}")


class LabelIndex:
    """Memory-mapped sparse labels of one split; ``crop`` densifies a rectangle."""

    def __init__(self, index_dir: Path, split: str):
        d = Path(index_dir) / split
        self.split = split
        self.windows = pd.read_parquet(d / "windows.parquet")
        self.polygons = pd.read_parquet(d / "polygons.parquet")
        self.arr = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
        self.off0 = self.windows.off0.to_numpy(np.int64)
        self.off1 = self.windows.off1.to_numpy(np.int64)
        self.height = self.windows.height.to_numpy(np.int64)
        self.width = self.windows.width.to_numpy(np.int64)
        self.anchors_path = d / "anchors.parquet"

    def crop(self, wi: int, r0: int, c0: int, h: int, w: int) -> dict[str, np.ndarray]:
        out = {k: np.zeros((h, w), dt) for k, dt in ARRAYS.items() if k != "idx"}
        H, W = self.height[wi], self.width[wi]
        ra, rb, ca, cb = max(r0, 0), min(r0 + h, H), max(c0, 0), min(c0 + w, W)
        if rb <= ra or cb <= ca:
            return out
        a, b = self.off0[wi], self.off1[wi]
        seg = self.arr["idx"][a:b]
        rows = np.arange(ra, rb, dtype=np.int64)
        s = np.searchsorted(seg, rows * W + ca)
        e = np.searchsorted(seg, rows * W + cb)
        n = e - s
        if n.sum() == 0:
            return out
        sel = np.repeat(s - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        flat = np.asarray(seg[sel], np.int64)
        rr, cc = flat // W - r0, flat % W - c0
        for k in out:
            out[k][rr, cc] = self.arr[k][a:b][sel]
        return out

    def class_frequency(self, sources: list[int]) -> np.ndarray:
        """Labelled px per class over the given sources; a set pixel counts 1/|S| per member."""
        freq = np.zeros(N_LCZ)
        bm, src, wt = self.arr["bitmask"], self.arr["source"], self.arr["weight"]
        step = 5_000_000
        for i in range(0, len(bm), step):
            b = np.asarray(bm[i:i + step])
            keep = np.isin(np.asarray(src[i:i + step]), sources) & (np.asarray(wt[i:i + step]) > 0)
            b, cnt = np.unique(b[keep], return_counts=True)
            bits = ((b[:, None] >> np.arange(N_LCZ, dtype=np.uint32)) & 1).astype(np.float64)
            freq += (bits * (cnt / bits.sum(1))[:, None]).sum(0)
        return freq


# ── sampling ─────────────────────────────────────────────────────────────────

class HierBatchSampler:
    """Batches of anchor rows: source -> AOI ∝ px^alpha -> class ∝ freq^-beta -> anchor
    (uniform, or ∝ the anchors' ``w`` column when present)."""

    def __init__(self, anchors: pd.DataFrame, aoi_px: pd.Series, class_freq: np.ndarray,
                 source_mix: dict[int, float], alpha: float, beta: float, batch_size: int,
                 n_batches: int, pid_cap: int, seed: int):
        self.batch_size, self.n_batches, self.pid_cap = batch_size, n_batches, pid_cap
        self.rng = np.random.default_rng(seed)
        self.pid = anchors.pid.to_numpy()
        wt = anchors.w.to_numpy(float) if "w" in anchors else None
        srcs = [s for s in source_mix if (anchors.source == s).any()]
        p = np.array([source_mix[s] for s in srcs], float)
        self.sources, self.p_source = srcs, p / p.sum()
        cw = np.where(class_freq > 0, class_freq, np.inf) ** (-beta)
        self.tables = {}
        for s in srcs:
            a = anchors[anchors.source == s]
            rows = a.index.to_numpy()
            by_aoi = defaultdict(dict)
            for (x, c), pos in a.groupby(["aoi", "cls"]).indices.items():
                by_aoi[x][int(c)] = rows[pos]
            aois = sorted(by_aoi)
            px = np.array([max(float(aoi_px.get(x, 0.0)), 1.0) for x in aois]) ** alpha
            per_aoi = []
            for x in aois:
                cls = np.array(sorted(by_aoi[x]))
                pc = cw[cls - 1]
                members = [by_aoi[x][c] for c in cls]
                cum_w = None if wt is None else [np.cumsum(wt[m]) / wt[m].sum() for m in members]
                per_aoi.append((cls, np.cumsum(pc / pc.sum()), members, cum_w))
            self.tables[s] = (np.cumsum(px / px.sum()), per_aoi)

    def __len__(self) -> int:
        return self.n_batches

    def _draw(self, s: int) -> int:
        cum_aoi, per_aoi = self.tables[s]
        i = min(int(np.searchsorted(cum_aoi, self.rng.random())), len(per_aoi) - 1)
        cls, cum_cls, members, cum_w = per_aoi[i]
        j = min(int(np.searchsorted(cum_cls, self.rng.random())), len(cls) - 1)
        m = members[j]
        if cum_w is None:
            return int(m[self.rng.integers(len(m))])
        return int(m[min(int(np.searchsorted(cum_w[j], self.rng.random())), len(m) - 1)])

    def __iter__(self):
        used = defaultdict(int)
        for _ in range(self.n_batches):
            s = self.sources[int(self.rng.choice(len(self.sources), p=self.p_source))]
            batch = []
            tries = 0
            while len(batch) < self.batch_size:
                a = self._draw(s)
                tries += 1
                if used[self.pid[a]] >= self.pid_cap and tries < 50 * self.batch_size:
                    continue
                used[self.pid[a]] += 1
                batch.append(a)
            yield batch


# ── crops ────────────────────────────────────────────────────────────────────

class _WindowCache:
    """Per-process LRU of memory-mapped (emb, scales) window files."""

    def __init__(self, size: int = 128):
        self.size, self.d = size, OrderedDict()

    def get(self, emb_path: Path, scales_path: Path):
        key = str(emb_path)
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        v = (np.load(emb_path, mmap_mode="r"), np.load(scales_path, mmap_mode="r"))
        self.d[key] = v
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return v


def read_raw(cache: _WindowCache, emb_path: Path, scales_path: Path, H: int, W: int,
             r0: int, c0: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """``(size,size,B) int8, (size,size) float32`` at window-local (r0, c0); outside = 0 / NaN."""
    emb, sc = cache.get(emb_path, scales_path)
    x = np.zeros((size, size, emb.shape[2]), np.int8)
    s = np.full((size, size), np.nan, np.float32)
    ra, rb, ca, cb = max(r0, 0), min(r0 + size, H), max(c0, 0), min(c0 + size, W)
    if rb > ra and cb > ca:
        x[ra - r0:rb - r0, ca - c0:cb - c0] = emb[ra:rb, ca:cb]
        s[ra - r0:rb - r0, ca - c0:cb - c0] = sc[ra:rb, ca:cb]
    return x, s


def window_paths(index: LabelIndex, roots: dict[int, tuple[Path, int]] | None = None) -> list[tuple[Path, Path]]:
    """Embedding file paths per index window; ``roots`` overrides (root, year) per window (A1)."""
    out = []
    for i, (wid, y) in enumerate(zip(index.windows.window_id, index.windows.year)):
        root, year = (roots or {}).get(i, (WINDOWS_ROOT, int(y)))
        d = Path(root) / str(year)
        out.append((d / f"{wid}.emb.npy", d / f"{wid}.scales.npy"))
    return out


def place(anchor: int, size: int, extent: int, rng: np.random.Generator) -> int:
    """Crop origin along one axis: anchor near the centre (up to size/4 jitter), always
    inside the crop, and the crop inside the window whenever the window is big enough."""
    j = size // 4
    o = anchor - size // 2 + int(rng.integers(-j, j + 1))
    o = min(max(o, anchor - size + 1), anchor)
    if extent >= size:
        o = min(max(o, 0), extent - size)
    return o


class CropDataset(Dataset):
    """Map-style: anchor row -> training crop dict, or None when the crop is rejected."""

    def __init__(self, index: LabelIndex, anchors: pd.DataFrame, paths: list[tuple[Path, Path]],
                 crop_px: dict[int, int], min_label_px: int = 200, min_valid: float = 0.75,
                 region_code: dict[str, int] | None = None, year_of_window: np.ndarray | None = None,
                 pairs: dict[int, np.ndarray] | None = None):
        """``pairs`` (S2.3 R4b): pid -> index windows holding it in other years. When given,
        every crop also carries ``x2``/``s2`` (the same lattice crop in another year of its
        pid, or all-NaN) and ``cons`` (the stable pids' labelled px, finite in both)."""
        self.index, self.paths, self.crop_px = index, paths, crop_px
        self.pairs, self.pid = pairs, anchors.pid.to_numpy()
        self.stable_pids = np.fromiter(pairs, np.int64) if pairs else None
        self.row0, self.col0 = index.windows.row0.to_numpy(), index.windows.col0.to_numpy()
        self.min_label_px, self.min_valid = min_label_px, min_valid
        self.win = anchors.win.to_numpy()
        self.r, self.c = anchors.r.to_numpy(), anchors.c.to_numpy()
        self.src, self.cls = anchors.source.to_numpy(), anchors.cls.to_numpy()
        rc = region_code or {}
        self.region = anchors.aoi.map(lambda a: rc.get(a, 0)).to_numpy()
        self.year = (year_of_window if year_of_window is not None
                     else index.windows.year.to_numpy())[self.win]
        self._cache = None
        self._rng = None

    def __len__(self) -> int:
        return len(self.win)

    def __getitem__(self, a: int):
        if self._cache is None:
            self._cache = _WindowCache()
            self._rng = np.random.default_rng(torch.initial_seed() % 2**63)
        wi, src = int(self.win[a]), int(self.src[a])
        S = self.crop_px[src]
        H, W = int(self.index.height[wi]), int(self.index.width[wi])
        r0 = place(int(self.r[a]), S, H, self._rng)
        c0 = place(int(self.c[a]), S, W, self._rng)
        lab = self.index.crop(wi, r0, c0, S, S)
        ep, sp = self.paths[wi]
        x, s = read_raw(self._cache, ep, sp, H, W, r0, c0, S)
        finite = np.isfinite(s)
        valid = lab["eroded"] & (lab["weight"] > 0) & finite
        if valid.sum() < self.min_label_px or finite.mean() < self.min_valid:
            return None
        out = {"x": x, "s": s, "bitmask": lab["bitmask"].astype(np.int32),
               "weight": lab["weight"].astype(np.float32), "valid": valid,
               "meta": np.array([src, int(self.cls[a]), int(self.year[a]), int(self.region[a])], np.int32)}
        if self.pairs is not None:
            others = self.pairs.get(int(self.pid[a]))
            others = others[others != wi] if others is not None else None
            if others is not None and len(others):
                w2 = int(others[self._rng.integers(len(others))])
                ep2, sp2 = self.paths[w2]
                x2, s2 = read_raw(self._cache, ep2, sp2, int(self.index.height[w2]), int(self.index.width[w2]),
                                  r0 + int(self.row0[wi] - self.row0[w2]), c0 + int(self.col0[wi] - self.col0[w2]),
                                  S)
                cons = np.isin(lab["pid"], self.stable_pids) & (lab["bitmask"] > 0) & finite & np.isfinite(s2)
            else:
                x2, s2, cons = np.zeros_like(x), np.full_like(s, np.nan), np.zeros(s.shape, bool)
            out.update({"x2": x2, "s2": s2, "cons": cons})
        return out


def collate_crops(items):
    kept = [it for it in items if it is not None]
    out = {"n_rejected": len(items) - len(kept)}
    if kept:
        out.update({k: torch.from_numpy(np.stack([it[k] for it in kept])) for k in kept[0]})
    return out


# ── eval crops ───────────────────────────────────────────────────────────────

_EV: dict = {}                      # fork-inherited state of an EvalCrops build


def _fill_eval(rng: tuple[int, int]) -> np.ndarray:
    """Worker: fill rows [a, b) of the eval memmaps; returns their set masks."""
    index, items, paths, size, erode, d = (_EV[k] for k in ("index", "items", "paths", "size", "erode", "dir"))
    x = np.load(d / "x.npy", mmap_mode="r+")
    s = np.load(d / "s.npy", mmap_mode="r+")
    mask = np.load(d / "mask.npy", mmap_mode="r+")
    cache = _WindowCache(16)
    box = "br0" in items
    out = np.zeros(rng[1] - rng[0], np.int64)
    for j, i in enumerate(range(*rng)):
        t = items.iloc[i]
        wi = int(t.win)
        H, W = int(index.height[wi]), int(index.width[wi])
        r0, c0 = int(t.r) - size // 2, int(t.c) - size // 2
        x[i], s[i] = read_raw(cache, *paths[wi], H, W, r0, c0, size)
        lab = index.crop(wi, r0, c0, size, size)
        if box:      # a So2Sat patch: its own footprint (overlapping patches share pixels)
            m = np.zeros((size, size), bool)
            m[max(int(t.br0) - r0, 0):max(int(t.br1) - r0, 0), max(int(t.bc0) - c0, 0):max(int(t.bc1) - c0, 0)] = True
        else:
            m = lab["pid"] == int(t.pid)
        er = m.copy()
        er[1:-1, 1:-1] &= m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        er[[0, -1], :] = False
        er[:, [0, -1]] = False
        mask[i] = er if (erode and er.any()) else m
        bms, cnt = np.unique(lab["bitmask"][m & (lab["bitmask"] > 0)], return_counts=True)
        out[j] = int(bms[np.argmax(cnt)]) if len(bms) else 0
    x.flush(), s.flush(), mask.flush()
    return out


class EvalCrops:
    """One centred crop per polygon / patch: int8 + scales + the unit's scored mask.

    Built once per (split, unit list, size, erode) with a process pool into an
    on-disk cache (``build``), then memory-mapped by every run (``load``): threads
    reading window memmaps serialise on the GIL, so preloading in-process took
    minutes per run.

    ``items`` needs ``win, pid, r, c``. The scored mask is the unit's pid pixels in
    the crop, or with ``br0, br1, bc0, bc1`` (window-local) its box -- So2Sat
    patches overlap, so the pid raster keeps only one of two overlapping patches.
    It is 1 px eroded when ``erode`` and when that leaves any pixel.
    """

    def __init__(self, d: Path):
        self.dir = Path(d)
        self.items = pd.read_parquet(self.dir / "items.parquet")
        self.size = int(np.load(self.dir / "mask.npy", mmap_mode="r").shape[1])
        self.x = np.load(self.dir / "x.npy", mmap_mode="r")
        self.s = np.load(self.dir / "s.npy", mmap_mode="r")
        self.mask = np.load(self.dir / "mask.npy", mmap_mode="r")
        self.setmask = np.load(self.dir / "setmask.npy")

    @classmethod
    def build(cls, index: LabelIndex, items: pd.DataFrame, d: Path, size: int = 96, erode: bool = True,
              workers: int = 32, paths: list[tuple[Path, Path]] | None = None) -> "EvalCrops":
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        items = items.reset_index(drop=True)
        n = len(items)
        paths = paths or window_paths(index)
        bands = np.load(paths[int(items.win.iloc[0])][0], mmap_mode="r").shape[2]
        np.lib.format.open_memmap(d / "x.npy", "w+", np.int8, (n, size, size, bands)).flush()
        np.lib.format.open_memmap(d / "s.npy", "w+", np.float32, (n, size, size)).flush()
        np.lib.format.open_memmap(d / "mask.npy", "w+", np.bool_, (n, size, size)).flush()
        _EV.update(index=index, items=items, paths=paths, size=size, erode=erode, dir=d)
        step = max(1, -(-n // (workers * 8)))
        with get_context("fork").Pool(workers) as pool:
            parts = pool.map(_fill_eval, [(i, min(i + step, n)) for i in range(0, n, step)])
        _EV.clear()
        np.save(d / "setmask.npy", np.concatenate(parts))
        items.to_parquet(d / "items.parquet", index=False)      # written last: marks the cache complete
        return cls(d)

    @classmethod
    def cached(cls, index: LabelIndex, items: pd.DataFrame, d: Path, **kw) -> "EvalCrops":
        d = Path(d)
        if (d / "items.parquet").exists():
            old = pd.read_parquet(d / "items.parquet", columns=["win", "pid"])
            if len(old) == len(items) and (old.pid.to_numpy() == items.pid.to_numpy()).all() \
                    and (old.win.to_numpy() == items.win.to_numpy()).all():
                return cls(d)
            logger.warning(f"{d}: cached units differ from the requested ones; rebuilding")
            (d / "items.parquet").unlink()
        logger.info(f"building eval crops for {len(items):,} units -> {d}")
        return cls.build(index, items, d, **kw)

    def batches(self, batch_size: int):
        for i in range(0, len(self.items), batch_size):
            sl = slice(i, i + batch_size)
            yield {"x": torch.from_numpy(np.ascontiguousarray(self.x[sl])),
                   "s": torch.from_numpy(np.ascontiguousarray(self.s[sl])),
                   "mask": torch.from_numpy(np.ascontiguousarray(self.mask[sl])),
                   "i": torch.arange(i, min(i + batch_size, len(self.items)))}


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-index")
    b.add_argument("--windows-root", type=Path, default=WINDOWS_ROOT)
    b.add_argument("--labels-root", type=Path, default=LABELS_ROOT)
    b.add_argument("--out", type=Path, default=INDEX_ROOT)
    b.add_argument("--splits", nargs="*", default=["train", "val", "test_B", "test_A"])
    b.add_argument("--workers", type=int, default=32)
    e = sub.add_parser("build-index-ext", help="stage-1 train + stability-extended windows (S2.3 R4)")
    e.add_argument("--windows-root", type=Path, default=WINDOWS_ROOT)
    e.add_argument("--labels-root", type=Path, default=LABELS_ROOT)
    e.add_argument("--ext-labels-root", type=Path, default=LABELS_ROOT.parent / "labels_ext")
    e.add_argument("--stage1-index", type=Path, default=INDEX_ROOT)
    e.add_argument("--out", type=Path, default=INDEX_ROOT.parent / "label_index_ext")
    e.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    win = pd.read_parquet(args.windows_root / "windows.parquet")
    fp = pd.read_parquet(args.windows_root / "footprints.parquet", columns=["source", "pid", "class"])
    wclass = fp[fp.source == "wudapt"].drop_duplicates("pid").set_index("pid")["class"]
    if args.cmd == "build-index":
        for split in args.splits:
            build_index(split, win, args.labels_root, args.out, wclass, args.workers)
        return
    ext = pd.read_parquet(args.windows_root / "windows_extend.parquet")
    have = [(args.ext_labels_root / str(y) / f"{w}.labels.npz").exists() for w, y in zip(ext.window_id, ext.year)]
    ext = ext[have].assign(split="train", labels_root=str(args.ext_labels_root))
    both = pd.concat([win.assign(labels_root=str(args.labels_root)), ext], ignore_index=True)
    build_index("train", both, args.labels_root, args.out, wclass, args.workers)
    for f in (args.stage1_index / "train").glob("class_freq_*.npy"):     # stage-1 frequencies, not inflated
        (args.out / "train" / f.name).write_bytes(f.read_bytes())
    for split in ("val", "test_A", "test_B"):
        link = args.out / split
        if not link.exists():
            link.symlink_to(args.stage1_index / split, target_is_directory=True)
    logger.info(f"{len(ext):,} ext windows added to train; val/test linked to {args.stage1_index}")


if __name__ == "__main__":
    main()
