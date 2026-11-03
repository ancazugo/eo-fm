"""S2.4 study on label units: yearly probability series and the HMM stay-probability sweep.

Two unit sets, both outside training in other years:

* **stable**: the OSM-stable val/test units of the S2.2/S2.3 flip-rate study (same
  sampler and seed). Every year-to-year change on them is spurious.
* **revisit**: WUDAPT val/test revisit pairs (S1.1; the same ground labelled in two
  years). The unit is the later polygon, read in every year 2018-2025 (``windows_rev``
  from ``extract_label_windows.py plan-years``). Two kinds:
  - changed pairs the S2.1 rule does not call stable (detection of labelled change);
  - a sample of unchanged pairs (false change between the two label years).

Subcommands::

    s24_hmm.py units                       # -> revisit_units.parquet / revisit_pairs.parquet
    s24_hmm.py series --tag r2 --runs ... --temperature T    # -> series_<tag>.parquet
    s24_hmm.py sweep --tags r2 r4b         # -> report.md

``series`` stores, per unit and year, the mean calibrated probability over up to 32 unit
pixels (``p01``-``p17``). ``sweep`` decodes each unit's series with
``utils.lcz_temporal.viterbi`` at each stay probability and scores:
- the stable flip rate, any-change share and accuracy;
- the revisit change recall (and correct-change rate) and false-change rate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from loguru import logger

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent
for p in (str(SRC), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from diagnostics.s22_drift import WROOT, YEARS, read_unit, stable_units  # noqa: E402
from utils.lcz_temporal import MOVES, viterbi  # noqa: E402

DATA_DIR = WROOT.parents[2]
OUT = REPO / "diagnostics/multitemporal_s24"
STAB_V2 = DATA_DIR / "output/lcz_multitemporal/labels/stability_v2.parquet"
STAYS = (0.30, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
SWEEP_MOVES = ("plan", "clearing", "conservative", "growth")
# The user's S2.1 manual check (2026-10-31): 294 sites compared in imagery ~2016-17 vs
# 2025-26, 21 changed / 273 unchanged -- the only verified change reference here.
VERIFIED = OUT / "verified_sites.parquet"


def cmd_units(args) -> None:
    rp = pd.read_parquet(REPO / "data/global_split_design/revisit_pairs.parquet")
    fp = pd.read_parquet(WROOT / "footprints.parquet", columns=["source", "pid", "year", "split"])
    w = fp[fp.source == "wudapt"].reset_index().rename(columns={"index": "fp_row"}).set_index("pid")
    rp = rp[rp.pid_early.isin(w.index) & rp.pid_late.isin(w.index)].copy()
    rp["fp_early"], rp["fp_late"] = w.loc[rp.pid_early, "fp_row"].values, w.loc[rp.pid_late, "fp_row"].values
    rp["y_early"], rp["y_late"] = w.loc[rp.pid_early, "year"].values, w.loc[rp.pid_late, "year"].values
    rp = rp[rp.y_early != rp.y_late]
    rule = pd.read_parquet(STAB_V2, columns=["fp_row", "rule"]).set_index("fp_row").rule
    rp["rule_early"] = rule.loc[rp.fp_early].values
    changed = rp[rp.changed & ~rp.rule_early.isin(["R1", "R2", "R3"])].assign(kind="changed")
    same = rp[~rp.changed].sample(min(int((~rp.changed).sum()), args.unchanged), random_state=0)
    pairs = pd.concat([changed, same.assign(kind="unchanged")], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(OUT / "revisit_pairs.parquet", index=False)
    pd.DataFrame({"fp_row": pairs.fp_late.unique()}).to_parquet(OUT / "revisit_units.parquet", index=False)
    logger.info(f"{len(changed):,} changed + {len(same):,} unchanged pairs, {pairs.fp_late.nunique():,} units")


def _windows() -> pd.DataFrame:
    parts = [pd.read_parquet(WROOT / f) for f in ("windows.parquet", "windows_extend.parquet", "windows_rev.parquet")
             if (WROOT / f).exists()]
    return pd.concat(parts).drop_duplicates(["window_id", "year"]).set_index(["window_id", "year"])


def _unit_years(fp_rows: np.ndarray, fp: gpd.GeoDataFrame, extra: list[str]) -> pd.DataFrame:
    rows = [pd.DataFrame({"fp_row": fp_rows, "year": fp.year.to_numpy()[fp_rows],
                          "window_id": fp.window_id.to_numpy()[fp_rows]})]
    for f in extra:
        if (WROOT / f).exists():
            e = pd.read_parquet(WROOT / f, columns=["fp_row", "year", "window_id"])
            rows.append(e[e.fp_row.isin(fp_rows)])
    uy = pd.concat(rows).drop_duplicates(["fp_row", "year"])
    return uy[uy.year.isin(YEARS)]


def cmd_series(args) -> None:
    from training.multisource import load_seed_ensemble

    fp = gpd.read_parquet(WROOT / "footprints.parquet", columns=["year", "window_id", "class", "geometry"])
    win = _windows()
    st, _, _ = stable_units(400, 0, ["val", "test_B", "test_A"])                  # the S2.3 flip-rate units
    rev = pd.read_parquet(OUT / "revisit_units.parquet").fp_row.to_numpy()
    sets = [("stable", st.fp_row.to_numpy(), ["footprints_extend.parquet"]),
            ("revisit", rev, ["footprints_rev.parquet"]),
            ("verified", pd.read_parquet(VERIFIED).fp_row.to_numpy(), ["footprints_extend.parquet"])]
    sets = [x for x in sets if x[0] in args.sets]
    model, _ = load_seed_ensemble(args.runs, args.temperature)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    rng = np.random.default_rng(0)
    out = []
    for name, rows, extra in sets:
        uy = _unit_years(rows, fp, extra)
        on_disk = np.array([(w, y) in win.index for w, y in zip(uy.window_id, uy.year)], bool)
        uy = uy[on_disk]
        groups = dict(tuple(uy.groupby("fp_row")))
        for s in range(0, len(rows), args.chunk):
            items = []
            for r in rows[s:s + args.chunk]:
                if r not in groups:
                    continue
                unit = type("Unit", (), {"geometry": fp.geometry.iloc[r]})()
                d = read_unit(unit, groups[r].sort_values("year"), win, 32, rng)
                if d:
                    items.append((r, d))
            for y in YEARS:
                have = [(r, d) for r, d in items if y in d]
                for b in range(0, len(have), args.batch):
                    chunk = have[b:b + args.batch]
                    x = torch.from_numpy(np.stack([d[y] for _, d in chunk])).to(dev)
                    with torch.no_grad():
                        p = torch.softmax(model(x), 1).cpu().numpy()
                    for (r, d), pj, xj in zip(chunk, p, x.cpu().numpy()):
                        rr, cc = d["pix"]
                        ok = np.isfinite(xj[0][rr, cc])
                        if ok.any():
                            out.append({"set": name, "fp_row": int(r), "year": y,
                                        **{f"p{c + 1:02d}": float(v) for c, v in
                                           enumerate(pj[:, rr[ok], cc[ok]].mean(1))}})
            logger.info(f"  {name}: {min(s + args.chunk, len(rows)):,} / {len(rows):,} units")
    df = pd.DataFrame(out)
    df.to_parquet(OUT / f"series_{args.tag}{_suffix(args.sets)}.parquet", index=False)
    logger.info(f"series_{args.tag}: {df.fp_row.nunique():,} units, {len(df):,} unit-years")


def _suffix(sets) -> str:
    return "" if set(sets) == {"stable", "revisit"} else "_" + "_".join(sets)


def _paths(series: pd.DataFrame, stay: float | None, moves: str = "plan") -> pd.DataFrame:
    """Class per unit-year (1-based): argmax (stay None) or the Viterbi path."""
    pcols = [f"p{c:02d}" for c in range(1, 18)]
    units = np.sort(series.fp_row.unique())
    vol = np.zeros((len(YEARS), 17, len(units)))
    ui = np.searchsorted(units, series.fp_row.to_numpy())
    yi = np.searchsorted(YEARS, series.year.to_numpy())
    vol[yi, :, ui] = series[pcols].to_numpy()
    cls = (vol.argmax(1) if stay is None else viterbi(vol, stay, **MOVES[moves])) + 1
    have = vol.sum(1) > 0
    return pd.DataFrame(np.where(have, cls, 0), index=YEARS, columns=units).T


def score(series: pd.DataFrame, pairs: pd.DataFrame, labels: pd.Series, stay: float | None,
          moves: str = "plan") -> dict:
    st, rv = series[series.set == "stable"], series[series.set == "revisit"]
    ps = _paths(st, stay, moves)
    a, b = ps.iloc[:, :-1].to_numpy(), ps.iloc[:, 1:].to_numpy()
    ok = (a > 0) & (b > 0)
    flips = (a != b)[ok].mean()
    lab = labels.loc[ps.index].to_numpy()[:, None]
    acc = ((ps.to_numpy() == lab) & (ps.to_numpy() > 0)).sum() / max((ps.to_numpy() > 0).sum(), 1)
    pr = _paths(rv, stay, moves)
    res = {"stay": "raw" if stay is None else stay, "stable_flip_rate": flips,
           "stable_any_change": float(((ps.nunique(axis=1) > 1)).mean()), "stable_acc": acc}
    for kind, g in pairs[pairs.fp_late.isin(pr.index)].groupby("kind"):
        e = pr.loc[g.fp_late].to_numpy()
        ce = e[np.arange(len(g)), np.searchsorted(YEARS, g.y_early.clip(min(YEARS)).to_numpy())]
        cl = e[np.arange(len(g)), np.searchsorted(YEARS, g.y_late.to_numpy())]
        valid = (ce > 0) & (cl > 0)
        moved = (ce != cl)[valid].mean()
        if kind == "changed":
            res["change_recall"] = moved
            res["change_correct"] = ((ce == g.class_early.to_numpy()) & (cl == g.class_late.to_numpy()))[valid].mean()
            res["n_changed"] = int(valid.sum())
        else:
            res["false_change"] = moved
            res["n_unchanged"] = int(valid.sum())
    vs = series[series.set == "verified"]
    if len(vs):
        pv = _paths(vs, stay, moves)
        ver = pd.read_parquet(VERIFIED).drop_duplicates("fp_row").set_index("fp_row").ok
        moved = pd.Series([(r[r > 0][0] != r[r > 0][-1]) if (r > 0).sum() >= 2 else np.nan
                           for r in pv.to_numpy()], index=pv.index)
        ok = ver.reindex(pv.index)
        res["verified_recall"] = float(moved[ok == 0].mean())       # changed on the ground, path moved
        res["verified_false"] = float(moved[ok == 1].mean())        # unchanged on the ground, path moved
    return res


def cmd_sweep(args) -> None:
    pairs = pd.read_parquet(OUT / "revisit_pairs.parquet")
    labels = pd.read_parquet(WROOT / "footprints.parquet", columns=["class"])["class"]
    rows = []
    for tag in args.tags:
        s = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob(f"series_{tag}*.parquet"))])
        rows.append({"model": tag, "moves": "-", **score(s, pairs, labels, None)})
        for moves in SWEEP_MOVES:
            for stay in STAYS:
                rows.append({"model": tag, "moves": moves, **score(s, pairs, labels, stay, moves)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hmm_sweep.csv", index=False)
    lines = ["# S2.4 — HMM stay-probability sweep on label units", "",
             "Stable = OSM-stable val/test units (any change is spurious); revisit = WUDAPT val/test pairs "
             "labelled in two years (later polygon read 2018-2025). `change_recall` = the path changes "
             "class between the two label years on changed pairs; `change_correct` = and matches both "
             "labels; `false_change` = it changes on unchanged pairs. `verified_recall` / "
             "`verified_false` = the path differs between its first and last year on the 21 changed / "
             "273 unchanged sites of the user's S2.1 imagery check. raw = per-year argmax. moves: "
             "plan = the plan's plausible moves; clearing = + built -> bare (E, F); conservative = "
             "clearing without natural <-> natural swaps (water kept) and without moves between "
             "classes >= 0.67 Bechtel-similar; growth = conservative, but natural -> built is never "
             "similarity-gated (`utils.lcz_temporal.MOVES`).", "",
             df.set_index(["model", "moves", "stay"]).to_markdown(floatfmt=".3f"), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("--unchanged", type=int, default=2000)
    s = sub.add_parser("series")
    s.add_argument("--tag", required=True)
    s.add_argument("--sets", nargs="+", default=["stable", "revisit"], choices=["stable", "revisit", "verified"])
    s.add_argument("--runs", type=Path, nargs="+", required=True)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--chunk", type=int, default=128)
    s.add_argument("--batch", type=int, default=64)
    w = sub.add_parser("sweep")
    w.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    {"units": cmd_units, "series": cmd_series, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    main()
