"""Audit item B1 (docs/audit_remediation_plan_2026-11-27.md): does the HMM's probability floor
matter for the smoothed maps, before v1.0 is smoothed?

The per-year probabilities are stored as uint8 (p x 255). 33-42% of the class entries are 0,
which the decoder floors at 1e-6 (log = -13.8 nats), while 1/255 costs only -5.5 nats. The
GATE S2.5 bar (3 nats) was chosen on these same uint8 maps for the labelled change sample, but
its false-change rate on stable ground came from averaged unit series, which are almost never
exactly 0. Three variants, each at the GATE S2.5 candidates (stay 0.6; bars 1, 2, 3; ``growth``
moves; 9 ha rule):

- ``A`` floor 1e-6: what production does now;
- ``B`` floor 0.5/255: the largest value a stored 0 can stand for;
- ``C`` per-cell renormalisation (sum to 1), then floor 0.5/255. Renormalising alone cannot
  change a decoded path (every class of a year is scaled alike); it only moves entries
  relative to the floor.

Three readouts:

1. the labelled change sample (300 sites, GATE S2.5 scorer and design weights): user's and
   producer's accuracy of change;
2. false change on stable ground (GATE S2.5 null): the uint8 map cells of the 15 areas, and
   the series + verified pool that ``STABLE_FALSE`` came from. Before the 9 ha rule, as in
   the calibration;
3. the 27 areas wall to wall: share of cells that change, and of cells with a one-year blip
   (a class held for one year only, between two years of another).

    python src/diagnostics/s34_floor_check.py        # -> diagnostics/multitemporal_s34/
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import s25_candidates as cand                                             # noqa: E402
import s25_change as sc                                                   # noqa: E402
import s25_hmm_calibration as hc                                          # noqa: E402
from temporal_maps import drop_small_changes                              # noqa: E402
from utils.lcz_temporal import MOVES, viterbi                             # noqa: E402

OUT = REPO / "diagnostics/multitemporal_s34"
SHEET = REPO / "diagnostics/multitemporal_s25/change_sample_labelled.csv"
YEARS = cand.YEARS
VARIANTS = {"A": (1e-6, False), "B": (0.5 / 255, False), "C": (0.5 / 255, True)}
LABEL = {"A": "A floor 1e-6 (now)", "B": "B floor 0.5/255", "C": "C renormalised + floor 0.5/255"}
WORKERS = 8


def prep(p: np.ndarray, renorm: bool) -> np.ndarray:
    """``(T, 17, N)`` probabilities, renormalised per observed cell-year if asked."""
    if not renorm:
        return p
    s = p.sum(1, keepdims=True)
    return np.where(s > 0, p / np.where(s > 0, s, 1.0), 0.0).astype(np.float32)


def decode(p: np.ndarray, kw: dict, floor: float, chunk: int = 50000) -> np.ndarray:
    out = np.zeros((p.shape[0], p.shape[2]), np.uint8)
    for i in range(0, p.shape[2], chunk):
        out[:, i:i + chunk] = viterbi(p[:, :, i:i + chunk], floor=floor, **kw, **MOVES["growth"])
    return out


def const_class(p: np.ndarray, floor: float) -> np.ndarray:
    return np.log(np.maximum(p, floor)).sum(0).argmax(0) + 1


# ---------------------------------------------------------------- 1. labelled sites

def decode_sites(key: pd.DataFrame, floor: float, renorm: bool) -> pd.DataFrame:
    """``s25_candidates.decode_sites`` with the floor and renormalisation as parameters."""
    out = []
    for aoi, g in key.groupby("aoi"):
        stem = sc.stem_of("r2", aoi)
        with rasterio.open(f"{stem}_{YEARS[0]}_raw_probs.tif") as d:
            H, W = d.height, d.width
        for r in g.itertuples():
            r0, c0 = max(0, r.row - cand.HALF), max(0, r.col - cand.HALF)
            r1, c1 = min(H, r.row + cand.HALF + 1), min(W, r.col + cand.HALF + 1)
            win = Window(c0, r0, c1 - c0, r1 - r0)
            vol = []
            for y in YEARS:
                with rasterio.open(f"{stem}_{y}_raw_probs.tif") as d:
                    vol.append(d.read(window=win))
            p = np.stack(vol).astype(np.float32) / 255.0
            T, _, h, w = p.shape
            flat = prep(p.reshape(T, 17, -1), renorm)
            have = flat.sum(1) > 0
            const = const_class(flat, floor).reshape(h, w)
            rr, cc = r.row - r0, r.col - c0
            for name, kw in cand.CANDIDATES.items():
                path = decode(flat, kw, floor).astype(np.int64).reshape(T, h, w) + 1
                path[:, ~have.any(0).reshape(h, w)] = 0
                drop_small_changes(path, const, cand.MIN_CELLS)
                s = path[:, rr, cc]
                steps = np.flatnonzero(np.diff(s.astype(int)) != 0)
                out.append({"site_id": r.site_id, "candidate": name, "map_changed": float(len(steps) > 0),
                            "map_from": sc.CODE.get(int(s[0])), "map_to": sc.CODE.get(int(s[-1])),
                            "map_year": YEARS[steps[0] + 1] if len(steps) else 0})
    return pd.DataFrame(out)


def _sites_job(v):
    floor, renorm = VARIANTS[v]
    key = pd.read_csv(sc.OUT / "change_sample_key.csv", dtype={"map_from": str, "map_to": str})
    return v, decode_sites(key, floor, renorm)


# ---------------------------------------------------------------- 2. stable ground

def null_false_change() -> pd.DataFrame:
    meta = pd.read_parquet(hc.OUT / "null_obs.parquet")
    p = np.load(hc.OUT / "null_p.npy").transpose(1, 2, 0).astype(np.float32)        # (T, 17, N)
    groups = {
        "map cells, v2 (uint8)": (meta.source == "map") & (meta["null"] == "v2") & (meta.land != "water"),
        "map cells, v1-only (uint8)": (meta.source == "map") & (meta["null"] == "v1-only") & (meta.land != "water"),
        "series v2 + verified unchanged (averaged; GATE S2.5 figure)":
            meta.source.isin(["series", "verified"]) & meta["null"].isin(["v2", "verified unchanged"])
            & (meta.land != "water"),
    }
    rows = []
    for v, (floor, renorm) in VARIANTS.items():
        q = prep(p, renorm)
        for name, kw in cand.CANDIDATES.items():
            changed = (np.diff(decode(q, kw, floor).astype(int), axis=0) != 0).any(0)
            for g, m in groups.items():
                m = m.to_numpy()
                rows.append({"variant": v, "candidate": name, "null": g, "units": int(meta[m].fp_row.nunique()),
                             "false_change": float(np.average(changed[m], weights=meta.w[m]))})
        print(f"null: {v}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. whole areas

def _area_job(job):
    aoi, population = job
    vol, tr, _, _ = hc.read_probs(aoi)
    T, K, H, W = vol.shape
    raw = vol.reshape(T, K, -1).astype(np.float32) / 255.0
    have = (vol.sum(1) > 0)
    valid = have.all(0)
    min_cells = int(round(hc.MIN_CHANGE_HA * 1e4 / abs(tr.a * tr.e)))
    zeros = float((raw == 0)[:, :, valid.ravel()].mean())
    rows = []
    for v, (floor, renorm) in VARIANTS.items():
        flat = prep(raw, renorm)
        const = const_class(flat, floor).reshape(H, W)
        for name, kw in cand.CANDIDATES.items():
            path = decode(flat, kw, floor).astype(np.int64).reshape(T, H, W) + 1
            drop_small_changes(path, const, min_cells)
            path = np.where(have, path, 0)
            d = np.diff(path, axis=0) != 0
            ever = d.any(0) & valid
            blip = ((path[1:-1] != path[:-2]) & (path[2:] == path[:-2])).any(0) & valid
            rows.append({"aoi": aoi, "population": population, "variant": v, "candidate": name,
                         "cells": int(valid.sum()), "zero_entries": zeros,
                         "changed": float(ever[valid].mean()), "blip": float(blip[valid].mean()),
                         "changes_per_changed_cell": float(d.sum(0)[ever].mean()) if ever.any() else 0.0})
    print(f"area: {aoi}", flush=True)
    return rows


# ---------------------------------------------------------------- report

def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        site_jobs = ex.map(_sites_job, list(VARIANTS))
        area_jobs = ex.map(_area_job, list(hc.aois()[["aoi", "population"]].itertuples(index=False, name=None)))
        null = null_false_change()
        sites = dict(site_jobs)
        areas = pd.DataFrame([r for rows in area_jobs for r in rows])

    # sanity: variant A must reproduce the GATE S2.5 decode exactly
    saved = pd.read_csv(sc.OUT / "estimate_candidates_sites.csv")
    a = sites["A"].merge(saved, on=["site_id", "candidate"], suffixes=("", "_saved"))
    same = float((a.map_changed == a.map_changed_saved).mean())
    print(f"variant A vs GATE S2.5 site decode: {same:.4f} identical over {len(a)} site-candidates", flush=True)

    ref, _ = cand.read_reference(SHEET)
    key = pd.read_csv(sc.OUT / "change_sample_key.csv", dtype={"map_from": str, "map_to": str})
    design = pd.read_csv(sc.OUT / "sample_design.csv")
    lab = key[["site_id", "aoi", "population", "stratum"]].merge(ref, on="site_id")
    tables = []
    for v, maps in sites.items():
        t = cand.score(lab, maps, design, "ref", np.random.default_rng(0))
        tables.append(t.assign(variant=v))
    acc = pd.concat(tables, ignore_index=True)
    sites_all = pd.concat([m.assign(variant=v) for v, m in sites.items()])

    acc.to_csv(OUT / "floor_check_accuracy.csv", index=False)
    null.to_csv(OUT / "floor_check_stable.csv", index=False)
    areas.to_csv(OUT / "floor_check_areas.csv", index=False)
    sites_all.to_csv(OUT / "floor_check_sites.csv", index=False)

    # flips between A and B/C on the labelled sites
    piv = sites_all.pivot_table(index=["site_id", "candidate"], columns="variant", values="map_changed")
    flips = {f"A→{v}": int((piv["A"] != piv[v]).sum()) for v in ("B", "C")}

    rep = acc[acc.population == "representative"].copy()
    rep["user's acc [95% CI]"] = rep.apply(lambda r: f"{r.users_acc:.2f} [{r.users_lo:.2f}, {r.users_hi:.2f}]", axis=1)
    rep["producer's acc [95% CI]"] = rep.apply(
        lambda r: f"{r.producers_acc:.2f} [{r.producers_lo:.2f}, {r.producers_hi:.2f}]", axis=1)
    rep["mapped change ha"] = rep.map_change_ha.map(lambda x: f"{x:,.0f}")
    t1 = rep[["variant", "candidate", "sites", "user's acc [95% CI]", "producer's acc [95% CI]", "mapped change ha"]]
    enr = acc[acc.population == "enriched"][["variant", "candidate", "sites", "users_acc", "producers_acc"]].round(2)
    t2 = null.pivot_table(index=["null", "candidate"], columns="variant", values="false_change") \
        .map(lambda x: f"{x:.2%}").reset_index()
    ar = areas.assign(w=areas.cells)
    agg = ar.groupby(["population", "variant", "candidate"]).apply(
        lambda g: pd.Series({"changed": np.average(g.changed, weights=g.w), "blip": np.average(g.blip, weights=g.w)}),
        include_groups=False).reset_index()
    t3 = agg.pivot_table(index=["population", "candidate"], columns="variant", values=["changed", "blip"])
    t3.columns = [f"{m} {v}" for m, v in t3.columns]
    t3 = t3.map(lambda x: f"{x:.2%}").reset_index()

    L = ["# Audit B1 — the HMM probability floor, before v1.0 is smoothed", "",
         f"Script `src/diagnostics/s34_floor_check.py`. Variants: " + "; ".join(LABEL.values()) + ". "
         f"Candidates as GATE S2.5 (`growth` moves, 9 ha rule). Stored zeros: "
         f"{areas.zero_entries.mean():.0%} of class entries over the 27 areas.", "",
         f"Sanity: variant A reproduces the GATE S2.5 site decode on {same:.2%} of {len(a)} site × candidate pairs.",
         f"Labelled sites whose mapped change flips: " + ", ".join(f"{k} {n}" for k, n in flips.items())
         + f" (of {len(piv)} site × candidate pairs).", "",
         "## 1. Labelled change sample, representative areas (primary)", "", md(t1), "",
         "Enriched areas:", "", md(enr), "",
         "## 2. False change on stable ground (before the 9 ha rule, as in the calibration)", "", md(t2), "",
         "## 3. The 27 areas wall to wall (cell-weighted; after the 9 ha rule)", "",
         "`changed` = share of cells whose class changes at least once 2018–2025; `blip` = share with a "
         "class held for one year only between two years of another.", "", md(t3), ""]
    (OUT / "floor_check.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
