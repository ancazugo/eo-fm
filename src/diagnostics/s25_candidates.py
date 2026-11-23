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
    """Columns naming a single year 2017-2026 (the sheet's LCZ-per-year columns)."""
    out = {}
    for c in cols:
        if c.lower() in ("imagery_years", "change_year", "map_change_year"):
            continue
        m = re.fullmatch(r"\D*(20(?:1[7-9]|2[0-6]))\D*", c)
        if m:
            out.setdefault(int(m.group(1)), c)
    return dict(sorted(out.items()))


IN_SCOPE = ("expansion", "clearing", "water")           # what the change layer claims (D10)


def change_kind(a: int, b: int) -> str:
    """Kind of a net LCZ change, 1-based classes (17 = water, 15/16 = bare)."""
    if a == b:
        return "none"
    if a == 17 or b == 17:
        return "water"
    if a >= 11 and b <= 10:
        return "expansion"
    if a <= 10 and b in (15, 16):
        return "clearing"
    if a <= 10 and b <= 10:
        return "built-built"
    if a >= 11 and b >= 11:
        return "natural-natural"
    return "built-vegetated"


def lcz_series(seen: dict[int, int]) -> list[tuple[int, int]]:
    """The observed LCZs that the 2018-2025 maps can be compared with: the start is 2018, or
    the latest year before it when 2018 has no imagery (the labelling instruction: the
    earliest 2018 image, or the latest before it); then every observed year to 2025. Years
    after 2025 are outside the maps."""
    start = [y for y in sorted(seen) if y <= 2018]
    out = [(start[-1], seen[start[-1]])] if start else []
    out += [(y, seen[y]) for y in sorted(seen) if 2019 <= y <= 2025]
    return out


def read_reference(sheet: Path) -> tuple[pd.DataFrame, str]:
    """Per site: ``ref`` (1 LCZ changed / 0 same / NaN can't tell), ``ref_from``/``ref_to``,
    the change-year interval [``year_lo``, ``year_hi``], and ``visible`` (the sheet's
    ``verdict``: 1 changed / 0 same / NaN, any visible change, LCZ or not)."""
    s = pd.read_csv(sheet, dtype=str)
    yc = year_columns(s.columns)
    rows = []
    if len(yc) >= 2:
        mode = f"per-year columns {min(yc)}-{max(yc)} (maps compared over 2018-2025)"
        for r in s.to_dict("records"):
            seen = {y: parse_lcz(r.get(c)) for y, c in yc.items()}
            seq = lcz_series({y: k for y, k in seen.items() if k is not None})
            rec = {"site_id": r["site_id"], "n_seen": len(seq)}
            if len(seq) < 2:
                rec["ref"] = np.nan
            else:
                first, last = seq[0][1], seq[-1][1]
                diff = [y for y, k in seq if k != first]
                # net change, start vs end (the labelling instruction; Olofsson et al. 2014);
                # a class seen in between and gone again is an excursion, kept apart
                rec |= {"ref": float(first != last), "excursion": float(first == last and bool(diff)),
                        "ref_from": sc.CODE[first], "ref_to": sc.CODE[last],
                        "kind": change_kind(first, last)}
                if first != last:
                    before = max(y for y, k in seq if k == first and y < diff[0])
                    rec |= {"year_lo": before + 1, "year_hi": diff[0]}
            v = str(r.get("verdict") or "").strip().lower()
            rec["visible"] = {"same": 0.0, "unchanged": 0.0, "changed": 1.0}.get(v, np.nan)
            rows.append(rec)
    else:
        mode = "verdict column"
        for r in s.to_dict("records"):
            v = str(r.get("verdict") or "").strip().lower()
            ref = {"same": 0.0, "unchanged": 0.0, "changed": 1.0}.get(v, np.nan)
            rec = {"site_id": r["site_id"], "ref": ref, "visible": ref,
                   "ref_from": r.get("from_lcz"), "ref_to": r.get("to_lcz")}
            cy = pd.to_numeric(str(r.get("change_year") or "")[:4], errors="coerce")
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


def score(lab: pd.DataFrame, maps: pd.DataFrame, design: pd.DataFrame, refcol: str, rng) -> pd.DataFrame:
    """Per candidate x population, against the reference column ``refcol``."""
    lab = lab.assign(ref=lab[refcol])
    n_ah = lab[lab.ref.notna()].groupby(["aoi", "stratum"]).size().rename("n_lab")
    rows = []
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
            rows.append({"reference": refcol, "candidate": name, "population": pop, "sites": len(g), **e,
                         "users_lo": ci.users_acc.iloc[0] if ci is not None else np.nan,
                         "users_hi": ci.users_acc.iloc[1] if ci is not None else np.nan,
                         "producers_lo": ci.producers_acc.iloc[0] if ci is not None else np.nan,
                         "producers_hi": ci.producers_acc.iloc[1] if ci is not None else np.nan,
                         "change_year_ok": yr_ok, "stable_false": STABLE_FALSE[name]})
    return pd.DataFrame(rows)


def table_lines(table: pd.DataFrame) -> list[str]:
    L = ["| candidate | population | sites | user's acc [95% CI] | producer's acc [95% CI] | mapped change ha | "
         "real change ha | change year ±1 | false change, stable ground |", "|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        ci_u = f" [{r.users_lo:.2f}, {r.users_hi:.2f}]" if np.isfinite(r.users_lo) else ""
        ci_p = f" [{r.producers_lo:.2f}, {r.producers_hi:.2f}]" if np.isfinite(r.producers_lo) else ""
        L.append(f"| {r.candidate} | {r.population} | {r.sites} | {r.users_acc:.2f}{ci_u} | "
                 f"{r.producers_acc:.2f}{ci_p} | {r.map_change_ha:,.0f} | {r.real_change_ha:,.0f} | "
                 f"{r.change_year_ok:.2f} | {r.stable_false:.2%} |")
    return L


def strata_lines(lab: pd.DataFrame, maps: pd.DataFrame, cand: str) -> list[str]:
    """Per drawn stratum and population: real LCZ change (Wilson CI), visible change, can't tell,
    and the candidate's user's accuracy on the sites it maps as changed there."""
    m = lab.merge(maps[maps.candidate == cand], on="site_id")
    L = ["| population | stratum | sites | LCZ changed [Wilson 95%] | visible change | can't tell | "
         f"{cand}: mapped changed / of which real |", "|---|---|---|---|---|---|---|"]
    for (pop, st), g in m.groupby(["population", "stratum"], sort=False):
        k = g.ref.dropna()
        lo, hi = sc.wilson(int(k.sum()), len(k)) if len(k) else (np.nan, np.nan)
        mc = g[(g.map_changed == 1) & g.ref.notna()]
        L.append(f"| {pop} | {st} | {len(g)} | {k.mean():.2f} [{lo:.2f}, {hi:.2f}] | {g.visible.mean():.2f} | "
                 f"{g.ref.isna().mean():.0%} | {len(mc)} / {int(mc.ref.sum())} |")
    return L


def main() -> None:
    from training.lcz_metrics import load_similarity_matrix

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
    rng = np.random.default_rng(0)
    lab["ref_scope"] = np.where(lab.ref.isna(), np.nan, lab.kind.isin(IN_SCOPE).astype(float))
    table = score(lab, maps, design, "ref", rng)
    scope = score(lab, maps, design, "ref_scope", rng)
    vis = score(lab, maps, design, "visible", rng)
    pd.concat([table, scope, vis]).to_csv(sc.OUT / "estimate_candidates.csv", index=False)
    # design-weighted net change area by kind, representative population
    # (the same weights as ``estimate``: cells / labelled sites of each area x stratum)
    rep = lab[(lab.population == "representative") & lab.ref.notna()]
    rep = rep.merge(rep.groupby(["aoi", "stratum"]).size().rename("n_lab"), on=["aoi", "stratum"]) \
        .merge(design[["aoi", "stratum", "cells"]], on=["aoi", "stratum"])
    rep["w"] = rep.cells / rep.n_lab
    cells = design[design.population == "representative"].groupby("stratum").cells.sum()
    by_kind = {k: estimate(rep.assign(ref=(rep.kind == k).astype(float), map_changed=0.0), cells)["real_change_ha"]
               for k in rep.kind.dropna().unique() if k != "none"}
    maps.to_csv(sc.OUT / "estimate_candidates_sites.csv", index=False)
    ref.to_csv(sc.OUT / "estimate_reference.csv", index=False)
    pick, why = choose(table)

    both = ref.dropna(subset=["ref", "visible"])
    conc = pd.crosstab(both.visible.map({0: "verdict same", 1: "verdict changed"}),
                       both.ref.map({0: "LCZ same", 1: "LCZ changed"}))
    rep = table[(table.population == "representative") & (table.candidate == pick)]
    held = lab[lab.stratum == "held back"].groupby("population").ref.mean()
    # to-class on real changes the chosen candidate maps
    sim = load_similarity_matrix()
    mm = lab.merge(maps[maps.candidate == (pick or "current")], on="site_id")
    rc = mm[(mm.ref == 1) & (mm.map_changed == 1)].dropna(subset=["ref_to", "map_to"])
    a = np.array([LCZ[x] for x in rc.ref_to]) - 1
    b = np.array([LCZ[x] for x in rc.map_to]) - 1
    L = ["# GATE S2.5 — smoothing candidates on the change sample", "",
         f"Sheet `{args.sheet}` read as **{mode}**. {len(ref)} sites: {int((ref.ref == 1).sum())} with an "
         f"LCZ change in 2018–2025, {int((ref.ref == 0).sum())} without, {int(ref.ref.isna().sum())} can't tell "
         f"(fewer than two observed years). Re-decoding the current setting reproduces the drawn strata "
         f"on {agree:.0%} of sites.", "",
         "**Two references.** *LCZ change* (primary) compares the per-year LCZ codes, 2018 (or the latest "
         "earlier image) to 2025; the maps claim LCZ changes only. *Visible change* is the sheet's "
         "`verdict` (any change seen, within a class or not).", "",
         "Concordance (sites with both):", "", sc.md(conc, ".0f"), "",
         f"Excursions (a class seen in between, gone by the end; not counted as change): "
         f"{int(ref.excursion.sum())} sites.", "",
         "Net LCZ change by kind (sites; design-weighted area in the representative areas, ha): "
         + ", ".join(f"{k} {int((ref.kind == k).sum())} ({by_kind.get(k, 0):,.0f})"
                     for k in ("expansion", "clearing", "water", "built-built", "natural-natural", "built-vegetated")),
         "",
         "## Against net LCZ change (primary)", ""] + table_lines(table) + [
         "", f"**Rule (PLAN GATE S2.5): {pick or 'none'}** — {why}.", ""]
    if len(rep):
        u = float(rep.users_acc.iloc[0])
        verdict = ("≥ 0.70: the change layer is released as it is" if u >= 0.70 else
                   "0.50–0.70: only change strata that reach 0.70 on their own are released" if u >= 0.50 else
                   "< 0.50: no change layer in v1")
        L += [f"Representative user's accuracy of the chosen candidate: **{u:.2f}** → {verdict} (pre-registered "
              "thresholds).", ""]
    L += [f"Held back (smoothing removed a durable raw change): real LCZ change on "
          + ", ".join(f"{k} {v:.0%}" for k, v in held.items()) + " of sites (pre-registered: ≥ 30% = recorded "
          "as a known omission, by move type).", "",
          f"To-class on real changes that {pick or 'current'} maps ({len(rc)} sites): exact {np.mean(a == b):.2f}, "
          f"Bechtel-similar (≥ 0.67) {np.mean(sim[a, b] >= 0.67):.2f}." if len(rc) else "", "",
          f"## Per stratum ({pick or 'current'})", ""] + strata_lines(lab, maps, pick or "current") + [
          "", "## Against in-scope change only (expansion, clearing, water: what the layer claims, D10)", "",
          "User's accuracy here counts a mapped change as right only if the ground changed in one of "
          "these kinds; producer's accuracy is the share of in-scope change the map shows.", ""]
    L += table_lines(scope) + [
          "", "## Against visible change (secondary)", ""] + table_lines(vis) + [
          "", "Accuracies for a candidate chosen on this sample are optimistic; the independent numbers "
          "come from the S3.5 sample (D12).", ""]
    (sc.OUT / "report_candidates.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
