"""Audit item B2.8 (2026-11-27): is the 2022 peak in mapped change real, or made by the decoder?

The v1.0 change layer places more first changes in 2022 than in other years. Two causes are
possible, and they predict different things:

- **position in the series** (mechanical): bar decoding needs evidence on both sides of a
  change, so changes may pile up where the series has most years on each side;
- **a step in the input** (data): Sentinel-1B stopped on 23 December 2021, so the 2022+
  embeddings see about half the radar acquisitions; S2.2 already saw the embeddings shift
  between 2021 and 2022.

Tests, on a random sample of smoothed tiles (and the released layer for the whole domain):

1. **Released layer, whole domain:** share of mapped cells whose smoothed class changes at
   each year step (y-1 -> y), and the first-change year.
2. **Shorter windows:** the same tiles decoded again exactly as the release (bar 3, ``growth``
   moves, 9 ha rule, neighbour strips) on 2018-2023 and on 2020-2025. In 2018-2023 the
   2021 -> 22 step is near the end; in 2020-2025 it is near the start. If the step's change
   rate stays the same in all three windows, it is not the position; if it follows the middle
   of each window, it is.
3. **Raw maps:** the share of cells whose raw (unsmoothed) class differs between y-1 and y,
   and the mean change of the probability vector (half the L1 distance), on cells observed in
   both years. A step at 2021 -> 22 in the raw input points at the data.

Reversed decoding is not run: the ``growth`` moves are directional (natural -> built is never
penalised, built -> natural is), so a reversed series is a different model, not a mirror.

    python src/diagnostics/s35_change_peak.py [--tiles 240 --workers 16]
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import global_maps as gm  # noqa: E402

OUT = REPO / "diagnostics/multitemporal_s35"
YEARS = gm.YEARS
WINDOWS = {"2018–2025 (release)": YEARS, "2018–2023": YEARS[:6], "2020–2025": YEARS[2:]}
STEPS = [f"{y - 1}→{y}" for y in YEARS[1:]]
_G: dict = {}


def decode(out: Path, tiles, t, years: list[int], settings: dict) -> tuple[np.ndarray, np.ndarray]:
    """``global_maps.smooth_tile`` without writing: (interior path (T, N, N) 1-based, have (T, N, N))."""
    from temporal_maps import FLOOR, drop_small_changes
    from utils.lcz_temporal import MOVES, viterbi

    min_cells = int(round(settings["min_change_ha"] * 1e4 / gm.CELL_M ** 2))
    m = max(min_cells, 1)
    N, T = gm.TILE_CELLS, len(years)
    vol = np.zeros((T, 17, N + 2 * m, N + 2 * m), np.uint8)
    for k, y in enumerate(years):
        with rasterio.open(out / "tiles" / t.tile / f"{t.tile}_{y}_raw_probs.tif") as d:
            vol[k, :, m:m + N, m:m + N] = d.read()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            s = gm._neighbour_strip(out, tiles, t.zone, t.ix, t.iy, dx, dy, m, years)
            if s is None:
                continue
            r0 = 0 if dy == -1 else (m if dy == 0 else m + N)
            c0 = 0 if dx == -1 else (m if dx == 0 else m + N)
            vol[:, :, r0:r0 + s.shape[2], c0:c0 + s.shape[3]] = s
    have = vol.sum(1) > 0
    any_year = have.any(0)
    Hb = N + 2 * m
    path = np.zeros((T, Hb, Hb), np.uint8)
    const = np.zeros((Hb, Hb), np.uint8)
    kw = MOVES[settings["moves"]]
    for r0 in range(0, Hb, 64):
        r1 = min(Hb, r0 + 64)
        p = vol[:, :, r0:r1].astype(np.float32) / 255.0
        dec = viterbi(p.reshape(T, 17, -1), bar=settings["bar"], **kw)
        path[:, r0:r1] = dec.reshape(T, r1 - r0, Hb) + 1
        const[r0:r1] = np.log(np.maximum(p, FLOOR)).sum(0).argmax(0) + 1
    path[:, ~any_year] = 0
    const[~any_year] = 0
    drop_small_changes(path, const, min_cells)
    path, have = path[:, m:m + N, m:m + N], have[:, m:m + N, m:m + N]
    path[:, ~have.any(0)] = 0
    return path, have


def step_changes(path: np.ndarray, years: list[int]) -> dict:
    """Cells changing at each year step, over cells mapped in every year of ``path``."""
    mapped = (path > 0).all(0)
    d = np.diff(path.astype(np.int16), axis=0) != 0
    return {"mapped": int(mapped.sum()),
            **{f"{years[i]}→{years[i + 1]}": int((d[i] & mapped).sum()) for i in range(len(years) - 1)}}


def released(tile: str) -> dict:
    out = _G["out"]
    with rasterio.open(out / "tiles" / tile / f"{tile}_lcz_{YEARS[0]}-{YEARS[-1]}.tif") as d:
        path = d.read()
    with rasterio.open(out / "tiles" / tile / f"{tile}_change.tif") as d:
        first = d.read(2)
    rec = {"tile": tile, **step_changes(path, YEARS)}
    mapped = (path > 0).all(0)
    for y in YEARS[1:]:
        rec[f"first_{y}"] = int(((first == y - 2000) & mapped).sum())
    return rec


def experiment(tile: str) -> list[dict]:
    out, tiles, settings = _G["out"], _G["tiles"], _G["settings"]
    t = tiles.loc[tile]
    rows = []
    for name, years in WINDOWS.items():
        path, have = decode(out, tiles, t, years, settings)
        rows.append({"tile": tile, "kind": f"smoothed {name}", **step_changes(path, years)})
        if name.endswith("(release)"):
            with rasterio.open(out / "tiles" / tile / f"{tile}_lcz_{YEARS[0]}-{YEARS[-1]}.tif") as d:
                rows[-1]["reproduces_release"] = float((d.read() == path).mean())
    prev = None
    for y in YEARS:
        with rasterio.open(out / "tiles" / tile / f"{tile}_{y}_raw_probs.tif") as d:
            p = d.read().astype(np.float32)
        ok = p.sum(0) > 0
        p[:, ok] /= p[:, ok].sum(0)
        cls = np.where(ok, p.argmax(0) + 1, 0)
        if prev is not None:
            pp, pc, pok = prev
            both = ok & pok
            rows.append({"tile": tile, "kind": "raw", "step": f"{y - 1}→{y}", "cells": int(both.sum()),
                         "flipped": int(((cls != pc) & both).sum()),
                         "tv_sum": float((0.5 * np.abs(p - pp).sum(0))[both].sum())})
        prev = (p, cls, ok)
    return rows


def init(out: Path, settings: dict) -> None:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    _G.update(out=out, settings=settings, tiles=gm.load_tiles(out).set_index("tile", drop=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=gm.DEFAULT_OUT)
    ap.add_argument("--tiles", type=int, default=240)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rel = json.loads((args.out / "release.json").read_text())["smoothing"]
    settings = {"moves": rel["moves"], "bar": rel["bar"], "min_change_ha": rel["min_change_ha"]}
    sm = pd.read_csv(args.out / "smooth.csv")
    all_tiles = sm.tile.tolist()
    pool_tiles = sm[sm.cells >= 2000].tile.to_numpy()
    sample = sorted(np.random.default_rng(args.seed).choice(pool_tiles, min(args.tiles, len(pool_tiles)), replace=False))

    with Pool(args.workers, initializer=init, initargs=(args.out, settings)) as pool:
        rel_rows = pool.map(released, all_tiles, chunksize=8)
        exp_rows = [r for rows in pool.imap_unordered(experiment, sample) for r in rows]
    R = pd.DataFrame(rel_rows)
    E = pd.DataFrame(exp_rows)
    R.to_csv(OUT / "change_peak_released.csv", index=False)
    E.to_csv(OUT / "change_peak_sample.csv", index=False)

    # 1. released, whole domain
    n = R.mapped.sum()
    t1 = pd.DataFrame({"step": STEPS, "changing_share": [R[s].sum() / n for s in STEPS],
                       "first_change_share": [R[f"first_{y}"].sum() / n for y in YEARS[1:]]})
    # 2. windows on the sample
    sm_rows = E[E.kind.str.startswith("smoothed")]
    t2 = []
    for kind, g in sm_rows.groupby("kind", sort=False):
        nn = g.mapped.sum()
        t2.append({"decode": kind.replace("smoothed ", ""), **{s: g[s].sum() / nn if s in g and g[s].notna().all() else np.nan
                                                               for s in STEPS}})
    t2 = pd.DataFrame(t2)
    # 3. raw maps on the sample
    raw = E[E.kind == "raw"].groupby("step", sort=False)[["cells", "flipped", "tv_sum"]].sum()
    t3 = pd.DataFrame({"step": raw.index, "raw_flip_share": raw.flipped / raw.cells, "mean_prob_change": raw.tv_sum / raw.cells})
    repro = sm_rows.reproduces_release.dropna()
    for name, df in (("change_peak_steps", t1), ("change_peak_windows", t2), ("change_peak_raw", t3)):
        df.to_csv(OUT / f"{name}.csv", index=False)

    pct = lambda v: "–" if not np.isfinite(v) else f"{v:.3%}"  # noqa: E731
    L = ["# Audit B2.8 — the 2022 peak in mapped change", "",
         f"`src/diagnostics/s35_change_peak.py` on `{args.out}`. Released settings: bar {settings['bar']:g} nats, "
         f"`{settings['moves']}` moves, {settings['min_change_ha']:g} ha rule.", "",
         f"## 1. Released change layer, whole domain ({len(R):,} tiles, {n:,} cells mapped in every year)", "",
         "| year step | cells changing at this step | cells whose first change is at this step |", "|---|---|---|"]
    L += [f"| {r.step} | {pct(r.changing_share)} | {pct(r.first_change_share)} |" for r in t1.itertuples()]
    L += ["", f"## 2. Decoded again on shorter windows ({len(sample)} random tiles with ≥ 2,000 mapped cells, seed {args.seed})", "",
          f"Re-decoding the full window reproduces the released series on {repro.min():.2%}–{repro.max():.2%} of cells "
          f"(mean {repro.mean():.3%}).", "",
          "Share of cells (mapped in every year of the window) changing at each step:", "",
          "| decode | " + " | ".join(STEPS) + " |", "|---|" + "---|" * len(STEPS)]
    L += [f"| {r['decode']} | " + " | ".join(pct(r[s]) for s in STEPS) + " |" for _, r in t2.iterrows()]
    L += ["", "## 3. Raw maps on the same tiles (cells observed in both years)", "",
          "| year step | raw class differs | mean change of the probability vector (½·L1) |", "|---|---|---|"]
    L += [f"| {r.step} | {r.raw_flip_share:.2%} | {r.mean_prob_change:.3f} |" for r in t3.itertuples()]
    L += [""]
    (OUT / "change_peak.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
