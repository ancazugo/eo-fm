"""GATE S2.5: score the smoothing candidates on the labelled change sample, and pick one.

The user changed the sheet while labelling (2026-11-09): one column per year with the LCZ
seen in that year's imagery, ``NA`` where there is none. ``read_reference`` reads that
layout, detecting the year columns by name (any column naming a year 2018-2025, other than
``imagery_years`` / ``change_year``); it falls back to the original ``verdict`` /
``from_lcz`` / ``to_lcz`` layout. Per site:

- **changed** if two observed years differ, **same** if every observed year agrees, and
  **can't tell** with fewer than two observed years;
- the change year is an interval: after the last year seen as the first class, at or before
  the first year seen as another. ``NA`` years are missing, never "same".

Candidates (fixed in the plan before any verdict, GATE S2.5): the current setting (stay 0.6)
and bar decoding at 1, 2 and 3 nats, all with ``growth`` moves and the 9 ha rule. Each is
re-decoded at every site from the saved R2 probabilities, on a 21 x 21-cell window: a change
patch reaching past 10 cells from the site already holds >= 9 cells, so the 9 ha rule is
exact there. The sites describe the ground, so every candidate is scored on the same sites
with the design weights of the draw (cells / sites per area x stratum): unbiased, only
noisier for candidates whose change differs from the strata.

Per candidate and population: user's and producer's accuracy of change and the change area
(ratio estimators, stratified bootstrap 95% CI), and change-year agreement. The choice rule
is the plan's: the highest representative user's accuracy among candidates whose false change
on S2.1-stable ground (``report_calibration.md``) is <= 1%; ties within the CIs go to the
higher bar.

    python src/diagnostics/s25_candidates.py <labelled sheet.csv>
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import s25_change as sc  # noqa: E402

YEARS = sc.YEARS
LCZ = {v: k for k, v in sc.CODE.items()}            # "1".."10", "A".."G" -> 1..17
CANDIDATES = {"current": {"stay": 0.6}, "bar 1": {"bar": 1.0}, "bar 2": {"bar": 2.0}, "bar 3": {"bar": 3.0}}
# false change on verified-stable ground (series v2 + verified unchanged, built + natural;
# diagnostics/multitemporal_s25/report_calibration.md)
STABLE_FALSE = {"current": 0.0037, "bar 1": 0.0074, "bar 2": 0.0025, "bar 3": 0.0}
HALF = 10                                            # window half-size, cells (> 9 ha rule)
MIN_CELLS = 9


def parse_lcz(v) -> int | None:
    """An LCZ code as written in the sheet ('6', 'LCZ 6', 'A', 'lcz_g', ...) -> 1..17, else None."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().upper().replace("LCZ", "").strip(" _-")
    if s in ("", "NA", "N/A", "NAN", "NONE", "?", "-"):
        return None
    return LCZ.get(s.lstrip("0") or s)


def year_columns(cols) -> dict[int, str]:
    out = {}
    for c in cols:
        if c.lower() in ("imagery_years", "change_year", "map_change_year"):
            continue
        m = re.search(r"(?<!\d)(20(?:1[89]|2[0-5]))(?!\d)", c)
        if m:
            out.setdefault(int(m.group(1)), c)
    return dict(sorted(out.items()))


def read_reference(sheet: Path) -> tuple[pd.DataFrame, str]:
    """Per site: ref (1 changed / 0 same / NaN can't tell), ref_from, ref_to, change interval."""
    s = pd.read_csv(sheet, dtype=str)
    yc = year_columns(s.columns)
    rows = []
    if len(yc) >= 2:
        mode = f"per-year columns {', '.join(f'{y}={c}' for y, c in yc.items())}"
        for r in s.itertuples(index=False):
            d = r._asdict()
            seen = [(y, parse_lcz(d[c])) for y, c in yc.items()]
            seen = [(y, k) for y, k in seen if k is not None]
            rec = {"site_id": d["site_id"], "n_seen": len(seen)}
            if len(seen) < 2:
                rec |= {"ref": np.nan}
            else:
                first = seen[0][1]
                diff = [y for y, k in seen if k != first]
                rec |= {"ref": float(bool(diff)), "ref_from": sc.CODE[first], "ref_to": sc.CODE[seen[-1][1]]}
                if diff:
                    before = max(y for y, k in seen if k == first and y < diff[0])
                    rec |= {"year_lo": before + 1, "year_hi": diff[0]}
            rows.append(rec)
    else:
        mode = "verdict column"
        v = s.verdict.fillna("").str.strip().str.lower().replace({"unchanged": "same", "can't tell": "cant_tell"})
        for r, vv in zip(s.itertuples(index=False), v):
            d = r._asdict()
            rec = {"site_id": d["site_id"], "ref": {"same": 0.0, "changed": 1.0}.get(vv, np.nan),
                   "ref_from": d.get("from_lcz"), "ref_to": d.get("to_lcz")}
            cy = pd.to_numeric(d.get("change_year"), errors="coerce")
            if np.isfinite(cy):
                rec |= {"year_lo": int(cy), "year_hi": int(cy)}
            rows.append(rec)
    return pd.DataFrame(rows), mode


def decode_sites(key: pd.DataFrame) -> pd.DataFrame:
    """Each candidate's map side at every site: changed?, first class, last class, change year."""
    from temporal_maps import FLOOR, drop_small_changes
    from utils.lcz_temporal import MOVES, viterbi

    out = []
    for aoi, g in key.groupby("aoi"):
        stem = sc.stem_of("r2", aoi)
        with rasterio.open(f"{stem}_{YEARS[0]}_raw_probs.tif") as d:
            H, W = d.height, d.width
        for r in g.itertuples():
            r0, c0 = max(0, r.row - HALF), max(0, r.col - HALF)
            r1, c1 = min(H, r.row + HALF + 1), min(W, r.col + HALF + 1)
            win = Window(c0, r0, c1 - c0, r1 - r0)
            vol = []
            for y in YEARS:
                with rasterio.open(f"{stem}_{y}_raw_probs.tif") as d:
                    vol.append(d.read(window=win))
            p = np.stack(vol).astype(np.float32) / 255.0                     # (T, 17, h, w)
            T, _, h, w = p.shape
            flat = p.reshape(T, 17, -1)
            have = flat.sum(1) > 0
            const = np.log(np.maximum(flat, FLOOR)).sum(0).argmax(0).reshape(h, w) + 1
            rr, cc = r.row - r0, r.col - c0
            for name, kw in CANDIDATES.items():
                path = viterbi(flat, **kw, **MOVES["growth"]).reshape(T, h, w) + 1
                path[:, ~have.any(0).reshape(h, w)] = 0
                drop_small_changes(path, const, MIN_CELLS)
                s = path[:, rr, cc]
                steps = np.flatnonzero(np.diff(s.astype(int)) != 0)
                out.append({"site_id": r.site_id, "candidate": name, "map_changed": float(len(steps) > 0),
                            "map_from": sc.CODE.get(int(s[0])), "map_to": sc.CODE.get(int(s[-1])),
                            "map_year": YEARS[steps[0] + 1] if len(steps) else 0})
        print(f"decoded: {aoi} ({len(g)} sites)", flush=True)
    return pd.DataFrame(out)


def estimate(lab: pd.DataFrame, cells: pd.Series) -> dict:
    """Stratified ratio estimates for one population and candidate. ``lab``: stratum, ref,
    map_changed, w (cells / sites of its area x stratum); ``cells``: cells per stratum."""
    tot = {}
    for col in ("ref", "map", "hit"):
        v = {"ref": lab.ref, "map": lab.map_changed, "hit": lab.ref * lab.map_changed}[col]
        per = (v * lab.w).groupby(lab.stratum).sum() / lab.w.groupby(lab.stratum).sum()
        tot[col] = float((per.reindex(cells.index).fillna(0.0) * cells).sum())
    return {"real_change_ha": tot["ref"], "map_change_ha": tot["map"],
            "users_acc": tot["hit"] / tot["map"] if tot["map"] else np.nan,
            "producers_acc": tot["hit"] / tot["ref"] if tot["ref"] else np.nan}


def boot(lab: pd.DataFrame, cells: pd.Series, rng, n: int = 2000) -> pd.DataFrame:
    groups = [g for _, g in lab.groupby("stratum")]
    res = [estimate(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups]), cells) for _ in range(n)]
    return pd.DataFrame(res).quantile([0.025, 0.975])


def choose(table: pd.DataFrame) -> tuple[str, str]:
    """The plan's GATE S2.5 rule on the representative population."""
    rep = table[(table.population == "representative") & (table.stable_false <= 0.01)].copy()
    if rep.empty or rep.users_acc.isna().all():
        return "", "no candidate has a representative user's accuracy"
    best = rep.loc[rep.users_acc.idxmax()]
    tied = rep[rep.users_hi >= best.users_acc]                   # within the best one's CI reach
    bars = {"current": 0.0, "bar 1": 1.0, "bar 2": 2.0, "bar 3": 3.0}
    pick = max(tied.candidate, key=lambda c: (bars[c], rep.set_index("candidate").users_acc[c]))
    why = (f"highest user's accuracy {best.candidate} ({best.users_acc:.2f}); tied within its CI: "
           f"{', '.join(tied.candidate)}; the higher bar wins ties")
    return pick, why


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", type=Path)
    args = ap.parse_args()
    ref, mode = read_reference(args.sheet)
    key = pd.read_csv(sc.OUT / "change_sample_key.csv", dtype={"map_from": str, "map_to": str})
    design = pd.read_csv(sc.OUT / "sample_design.csv")
    maps = decode_sites(key)
    cur = maps[maps.candidate == "current"].merge(key[["site_id", "stratum"]], on="site_id")
    agree = float(((cur.map_changed == 1) == cur.stratum.isin(sc.CHANGE)).mean())
    lab = key[["site_id", "aoi", "population", "stratum"]].merge(ref, on="site_id")
    n_ah = lab[lab.ref.notna()].groupby(["aoi", "stratum"]).size().rename("n_lab")
    rows, rng = [], np.random.default_rng(0)
    for name in CANDIDATES:
        m = lab.merge(maps[maps.candidate == name], on="site_id")
        m = m[m.ref.notna()].merge(n_ah, on=["aoi", "stratum"]).merge(design[["aoi", "stratum", "cells"]],
                                                                       on=["aoi", "stratum"])
        m["w"] = m.cells / m.n_lab
        for pop, g in m.groupby("population"):
            cells = design[design.population == pop].groupby("stratum").cells.sum()
            e = estimate(g, cells)
            ci = boot(g, cells, rng) if pop == "representative" else None
            real = g[(g.ref == 1) & (g.map_changed == 1) & g.year_lo.notna()]
            yr_ok = ((real.map_year >= real.year_lo - 1) & (real.map_year <= real.year_hi + 1)).mean() \
                if len(real) else np.nan
            rows.append({"candidate": name, "population": pop, "sites": len(g), **e,
                         "users_lo": ci.users_acc.iloc[0] if ci is not None else np.nan,
                         "users_hi": ci.users_acc.iloc[1] if ci is not None else np.nan,
                         "producers_lo": ci.producers_acc.iloc[0] if ci is not None else np.nan,
                         "producers_hi": ci.producers_acc.iloc[1] if ci is not None else np.nan,
                         "change_year_ok": yr_ok, "stable_false": STABLE_FALSE[name]})
    table = pd.DataFrame(rows)
    table.to_csv(sc.OUT / "estimate_candidates.csv", index=False)
    maps.to_csv(sc.OUT / "estimate_candidates_sites.csv", index=False)
    pick, why = choose(table)
    cant = int(ref.ref.isna().sum())
    L = ["# GATE S2.5 — smoothing candidates on the change sample", "",
         f"Sheet `{args.sheet}` read as **{mode}**: {len(ref)} sites, {int((ref.ref == 1).sum())} changed, "
         f"{int((ref.ref == 0).sum())} same, {cant} can't tell (fewer than two observed years). "
         f"Re-decoding the current setting reproduces the drawn strata on {agree:.0%} of sites.", "",
         "| candidate | population | sites | user's acc [95% CI] | producer's acc [95% CI] | mapped change ha | "
         "real change ha | change year ±1 | false change, stable ground |", "|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        ci_u = f" [{r.users_lo:.2f}, {r.users_hi:.2f}]" if np.isfinite(r.users_lo) else ""
        ci_p = f" [{r.producers_lo:.2f}, {r.producers_hi:.2f}]" if np.isfinite(r.producers_lo) else ""
        L.append(f"| {r.candidate} | {r.population} | {r.sites} | {r.users_acc:.2f}{ci_u} | "
                 f"{r.producers_acc:.2f}{ci_p} | {r.map_change_ha:,.0f} | {r.real_change_ha:,.0f} | "
                 f"{r.change_year_ok:.2f} | {r.stable_false:.2%} |")
    L += ["", f"**Rule (PLAN GATE S2.5): {pick or 'none'}** — {why}.", "",
          "Accuracies for a candidate chosen on this sample are optimistic; the independent numbers "
          "come from the S3.5 sample (D12). The release thresholds (0.70 / 0.50) apply to the chosen "
          "candidate's representative user's accuracy.", ""]
    (sc.OUT / "report_candidates.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
