"""GATE S2.4: score the yearly maps 2018-2025, raw and HMM-smoothed (PLAN-multitemporal S2.4).

Reads the maps of ``run_multitemporal_s24.sh`` (``maps/stage2/<model>/<stem>_<year>_raw.tif`` =
per-year argmax, ``_hmm.tif`` = the smoothed path of ``temporal_maps.py``, ``_raw_probs.tif`` =
calibrated probabilities, ``_temporal.json``) and scores them against the test labels inside
each AOI:

- the 5 culture-10 cities: So2Sat test-A patches (label year 2017, scored at 2018, the
  first dClimate year with full coverage);
- the 10 test-B AOIs: WUDAPT test-B polygons at ``clip(label_year, 2018, 2025)``.

A unit's predicted class is the mode of the 100 m cells under it (its centroid cell if it
covers none). Per AOI x model x year x {raw, hmm}: kappa and OA over all units, and over
the units S2.1 (stability_v2) calls stable in that year; plus kappa at the label year.
The paired per-year check scores the same units twice: the units S2.1 calls stable both in
their evaluation year and in year y, on the evaluation-year map and on the year-y map, pooled
per group (per-AOI stable sets are too small). Its delta is the plan's per-year accuracy check.
The stay sensitivity re-decodes a cell subsample (every 3rd row and column) from the
saved probabilities at several stays, for the clearing, conservative and growth move sets (before
the minimum change patch, which needs the full map). Runtime per AOI-year comes from the chain logs.

Writes ``diagnostics/multitemporal_s24/maps_{scores,flips,stays,runtime}.csv``, the per-unit
predictions ``maps_units.parquet`` and ``maps_report.md``.

Example::

    python src/diagnostics/s24_maps.py --models r4b r2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from utils.lcz_temporal import MOVES, viterbi  # noqa: E402

DATA = Path("/maps/acz25/phd-thesis-data")
MT = DATA / "output/lcz_multitemporal"
MAPS = MT / "maps/stage2"
FOOTPRINTS = DATA / "input/GeoTessera/v1.1-dclimate_windows/footprints.parquet"
STABILITY = MT / "labels/stability_v2.parquet"
LOGS = Path("/maps/acz25/logs/multitemporal")
OUT = REPO / "diagnostics/multitemporal_s24"
YEARS = list(range(2018, 2026))
CULTURE10 = ["Nairobi", "Munich", "Mumbai", "Jakarta", "Santiago"]
STAYS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
CURVE_MOVES = ("clearing", "conservative", "growth")


def aoi_units(name: str, fp: gpd.GeoDataFrame, stab: pd.DataFrame) -> gpd.GeoDataFrame:
    if name in CULTURE10:
        u = fp[(fp.aoi == f"so2sat:{name}") & (fp.split == "test_A")].copy()
        u["eval_year"] = 2018
    else:
        u = fp[(fp.aoi == name) & (fp.split == "test_B")].copy()
        u["eval_year"] = u.year.clip(YEARS[0], YEARS[-1])
    u = u.join(stab, how="left")
    u["valid_years"] = u.valid_years.fillna(0).astype(int)
    return u


def unit_classes(units: gpd.GeoDataFrame, path: Path) -> np.ndarray:
    """Mode of the map cells under each unit (0 = no data)."""
    with rasterio.open(path) as d:
        arr, tr, crs = d.read(1), d.transform, d.crs
    g = units.to_crs(crs)
    ids = rasterio.features.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)),
                                      out_shape=arr.shape, transform=tr, fill=0, dtype="int32")
    out = np.zeros(len(g), np.int64)
    m = (ids > 0) & (arr > 0)
    if m.any():
        tab = np.zeros((len(g) + 1, 18), np.int64)
        np.add.at(tab, (ids[m], arr[m]), 1)
        has = tab[1:].sum(1) > 0
        out[has] = tab[1:][has].argmax(1)
    miss = np.flatnonzero(out == 0)
    if len(miss):
        c = g.geometry.iloc[miss].representative_point()
        rows, cols = rasterio.transform.rowcol(tr, c.x.to_numpy(), c.y.to_numpy())
        rows, cols = np.asarray(rows), np.asarray(cols)
        ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
        out[miss[ok]] = arr[rows[ok], cols[ok]]
    return out


def _kappa(y: np.ndarray, p: np.ndarray) -> tuple[float, float, int]:
    ok = p > 0
    if ok.sum() < 10:
        return np.nan, np.nan, int(ok.sum())
    y, p = y[ok], p[ok]
    k = cohen_kappa_score(y, p) if len(np.union1d(y, p)) > 1 else np.nan
    return float(k), float((y == p).mean()), int(ok.sum())


def group_of(aoi: str) -> str:
    return "culture-10 (test A)" if aoi in CULTURE10 else "test B"


def paired(units: pd.DataFrame) -> pd.DataFrame:
    """Kappa on the evaluation-year map vs the year-y map, on units stable in both years."""
    vy, ey = units.valid_years.to_numpy(), units.eval_year.to_numpy()
    at_eval = units.lookup_eval.to_numpy()
    rows = []
    for yr in YEARS:
        both = ((vy >> (ey - 2017)) & 1 == 1) & ((vy >> (yr - 2017)) & 1 == 1)
        p_y = units[f"p{yr}"].to_numpy()
        both &= (at_eval > 0) & (p_y > 0)
        y = units["class"].to_numpy()[both]
        k0, oa0, n = _kappa(y, at_eval[both])
        k1, oa1, _ = _kappa(y, p_y[both])
        rows.append({"year": yr, "n": n, "aois": units.aoi[both].nunique(),
                     "kappa_eval": k0, "kappa_year": k1, "delta": k1 - k0})
    return pd.DataFrame(rows)


def stay_curve(stem: Path, step: int = 3) -> list[dict]:
    vol = []
    for y in YEARS:
        with rasterio.open(f"{stem}_{y}_raw_probs.tif") as d:
            vol.append(d.read()[:, ::step, ::step].reshape(17, -1))
    vol = np.stack(vol).astype(np.float32) / 255.0
    have = (vol.sum(1) > 0).all(0)
    vol = vol[:, :, have]
    rows = []
    raw = vol.argmax(1)
    rows.append({"stay": "raw", "any_change": float((np.diff(raw, axis=0) != 0).any(0).mean())})
    for moves in CURVE_MOVES:
        for s in STAYS:
            p = viterbi(vol, s, **MOVES[moves])
            rows.append({"stay": s, "moves": moves,
                         "any_change": float((np.diff(p, axis=0) != 0).any(0).mean()),
                         "net_change": float((p[0] != p[-1]).mean())})
    return rows


def runtimes(model: str) -> pd.DataFrame:
    """The last logged run per AOI-year, over the chain log and any re-run logs."""
    rx = re.compile(r"== \S+ (\S+) (\d{4}) rc=(\d+)(?: try=\d+)? (\d+) s")
    rows = [m.groups() for f in sorted(LOGS.glob(f"s24_maps_{model}*.log"))
            for m in map(rx.match, f.read_text().splitlines()) if m]
    df = pd.DataFrame(rows, columns=["aoi", "year", "rc", "seconds"]).astype({"year": int, "rc": int, "seconds": int})
    return df.drop_duplicates(["aoi", "year"], keep="last")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["r4b", "r2"])
    args = ap.parse_args()
    fp = gpd.read_parquet(FOOTPRINTS)
    stab = pd.read_parquet(STABILITY, columns=["fp_row", "valid_years", "rule"]).drop_duplicates("fp_row").set_index("fp_row")
    names = pd.read_csv(MAPS / args.models[0] / "aoi_list.tsv", sep="\t", header=None)[0].tolist()
    scores, flips, stays, unit_rows = [], [], [], []
    for name in names:
        units = aoi_units(name, fp, stab)
        stem_name = re.sub(r"[:/]", "_", name)
        for model in args.models:
            stem = MAPS / model / stem_name
            preds = {kind: np.stack([unit_classes(units, Path(f"{stem}_{y}_{kind}.tif"))
                                     for y in YEARS]) for kind in ("raw", "hmm")}
            y = units["class"].to_numpy()
            ey = np.searchsorted(YEARS, units.eval_year.to_numpy())
            for kind, P in preds.items():
                unit_rows.append(pd.DataFrame({"aoi": name, "model": model, "kind": kind, "class": y,
                                               "eval_year": units.eval_year.to_numpy(),
                                               "valid_years": units.valid_years.to_numpy(),
                                               "lookup_eval": P[ey, np.arange(len(units))],
                                               **{f"p{yr}": P[t] for t, yr in enumerate(YEARS)}}))
                k, oa, n = _kappa(y, P[ey, np.arange(len(units))])
                scores.append({"aoi": name, "model": model, "kind": kind, "year": "label", "kappa": k, "oa": oa, "n": n})
                for t, yr in enumerate(YEARS):
                    k, oa, n = _kappa(y, P[t])
                    st = (units.valid_years.to_numpy() >> (yr - 2017)) & 1 == 1
                    ks, oas, ns = _kappa(y[st], P[t][st])
                    scores.append({"aoi": name, "model": model, "kind": kind, "year": yr, "kappa": k, "oa": oa, "n": n,
                                   "kappa_stable": ks, "oa_stable": oas, "n_stable": ns})
                ch = (np.diff(P, axis=0) != 0) & (P[1:] > 0) & (P[:-1] > 0)
                scores[-1]["unit_any_change"] = float(ch.any(0).mean())
            t = json.loads(Path(f"{stem}_temporal.json").read_text())
            flips.append({"aoi": name, "model": model, "cells": t["cells"],
                          **{f"{kind}_{k}": v for kind in ("raw", "hmm", "raw_10m", "hmm_10m") for k, v in t.get(kind, {}).items()}})
            settings = {k: t.get(k) for k in ("stay", "moves", "min_change_ha")}
            for r in stay_curve(stem):
                stays.append({"aoi": name, "model": model, **r})
        print(f"{name}: {len(units)} units", flush=True)
    sc, fl, sy = pd.DataFrame(scores), pd.DataFrame(flips), pd.DataFrame(stays)
    rt = pd.concat([runtimes(m).assign(model=m) for m in args.models])
    un = pd.concat(unit_rows, ignore_index=True)
    un.to_parquet(OUT / "maps_units.parquet", index=False)
    for df, f in ((sc, "maps_scores.csv"), (fl, "maps_flips.csv"), (sy, "maps_stays.csv"), (rt, "maps_runtime.csv")):
        df.to_csv(OUT / f, index=False)
    report(sc, fl, sy, rt, un, args.models, settings)


def report(sc, fl, sy, rt, un, models, settings) -> None:
    sc["group"] = sc.aoi.map(group_of)
    L = [f"# GATE S2.4 — yearly maps 2018-2025, raw vs HMM ({settings['moves']} moves, stay "
         f"{settings['stay']}, change patches >= {settings['min_change_ha']} ha)", "",
         "Units: So2Sat test-A patches (culture-10, label 2017, scored at 2018) and WUDAPT test-B "
         "polygons (scored at clip(label year, 2018, 2025)); a unit's class = mode of the 100 m "
         "cells under it. 'stable' = units S2.1 (stability_v2) marks valid in that year.", ""]
    lab = sc[sc.year == "label"].pivot_table(index=["group", "aoi"], columns=["model", "kind"], values="kappa")
    L += ["## Kappa at the label year, per AOI", "", lab.to_markdown(floatfmt=".3f"), ""]
    m = lab.groupby(level=0).mean()
    L += ["Mean over AOIs:", "", m.to_markdown(floatfmt=".3f"), ""]
    yr = sc[sc.year != "label"].copy()
    yr["year"] = yr.year.astype(int)
    t = yr.pivot_table(index=["group", "model", "kind"], columns="year", values="kappa", aggfunc="mean")
    L += ["## Mean AOI kappa per map year, all units", "",
          "Labels are fixed, so this curve mixes model drift with real change.", "",
          t.to_markdown(floatfmt=".3f"), ""]
    pr = pd.concat([paired(g).assign(group=k[0], model=k[1], kind=k[2])
                    for k, g in un.assign(group=un.aoi.map(group_of)).groupby(["group", "model", "kind"])])
    pr.to_csv(OUT / "maps_paired.csv", index=False)
    L += ["## Paired per-year check (plan target: delta >= -0.03)", "",
          "Units S2.1 marks stable in both their evaluation year and year y, pooled per group; "
          "kappa on the evaluation-year map vs on the year-y map, same units.", "",
          pr.pivot_table(index=["group", "model", "kind"], columns="year", values="delta").to_markdown(floatfmt="+.3f"), "",
          "Units (n) and AOIs behind each column:", "",
          pr[(pr.kind == "raw")].pivot_table(index=["group", "model"], columns="year", values=["n", "aois"]).to_markdown(floatfmt=".0f"), ""]
    ch = sc[sc.year == 2025][["aoi", "model", "kind", "unit_any_change"]].pivot_table(
        index="aoi", columns=["model", "kind"], values="unit_any_change")
    L += ["## Units whose class ever changes 2018-2025", "", ch.to_markdown(floatfmt=".3f"), ""]
    cols = ["cells", "raw_mean_flip_rate", "hmm_mean_flip_rate", "raw_2021-2022", "hmm_2021-2022",
            "raw_any_change", "hmm_any_change", "raw_10m_any_change", "hmm_10m_any_change"]
    f = fl.set_index(["aoi", "model"])[[c for c in cols if c in fl]]
    L += ["## Map cells: flip rate per year pair and share ever changing", "", f.to_markdown(floatfmt=".4f"), ""]
    s = sy.copy()
    s["moves"] = np.where(s.stay.astype(str) == "raw", "-", s.moves)
    s = s.pivot_table(index=["moves", "stay"], columns="model", values="any_change", aggfunc="median")
    L += ["## Stay sensitivity: median over AOIs of the share of cells ever changing (1/9 cell subsample)",
          "", s.to_markdown(floatfmt=".4f"), ""]
    r = rt.groupby("model").seconds.agg(["count", "median", "mean", "sum"])
    r["sum"] = r["sum"] / 3600
    L += ["## Runtime per AOI-year (both models concurrently on one GPU)", "",
          r.rename(columns={"count": "maps", "median": "median s", "mean": "mean s", "sum": "total h"}).to_markdown(floatfmt=".0f"),
          "", rt.groupby("aoi").seconds.median().div(60).rename("median min").to_frame().to_markdown(floatfmt=".1f"), ""]
    (OUT / "maps_report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
