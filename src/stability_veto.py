"""Embedding veto on the S2.1 water rule (PLAN-multitemporal S2.1, optional physical veto).

OSM keeps a lake's polygon when its level moves, so R1 cannot see a water body that was
drained, filled or reclaimed: those were the R1 failures of the GATE S2.1 manual check
(precision 0.930, target 0.95). The plan's embedding veto can see them.
- For every R1 unit, take the median cosine distance between its label-year embedding
  and each other year's, on the same up-to-32 lattice pixels, and keep the maximum over
  years.
- Units above the ``--quantile`` (p95) of that statistic over all R1 units are vetoed:
  rule ``R1x``, and ``valid_years`` falls back to the source years.
- Checked on the manual sample with a threshold from other units: it vetoes 5% of R1 and
  catches 4 of the 7 failures, giving precision 0.968.

Writes ``emb_max_cos`` and ``veto_embedding`` into the stability table, in place. A veto
can only remove stability, never add it.

Example::

    python src/osm_history.py stability --out ${DATA_DIR}/output/lcz_multitemporal/labels/stability_v2.parquet
    python src/stability_veto.py --stability ${DATA_DIR}/output/lcz_multitemporal/labels/stability_v2.parquet
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnostics.s22_drift import WROOT, YEARS, read_unit  # noqa: E402

_G: dict = {}


def _init(win, fp_geom, fp_window, ext):
    _G.update(win=win, geom=fp_geom, window=fp_window, ext=ext)


def _stat(job) -> tuple[int, float]:
    fp_row, label_year = job
    uy = pd.concat([pd.DataFrame({"fp_row": [fp_row], "year": [label_year], "window_id": [_G["window"][fp_row]]}),
                    _G["ext"].get(fp_row, pd.DataFrame(columns=["fp_row", "year", "window_id"]))])
    uy = uy.drop_duplicates("year")
    on_disk = np.array([(w, y) in _G["win"].index for w, y in zip(uy.window_id, uy.year)], bool)
    uy = uy[uy.year.isin(YEARS).to_numpy() & on_disk]
    unit = type("Unit", (), {"geometry": _G["geom"][fp_row]})()
    d = read_unit(unit, uy.sort_values("year"), _G["win"], 32, np.random.default_rng(fp_row))
    if not d or label_year not in d:
        return fp_row, np.nan
    rr, cc = d.pop("pix")
    base = d[label_year][:, rr, cc].T
    dist = []
    for y, x in d.items():
        if y == label_year:
            continue
        v = x[:, rr, cc].T
        ok = np.isfinite(v).all(1) & np.isfinite(base).all(1)
        if ok.sum() >= 5:
            a, b = v[ok], base[ok]
            dist.append(np.median(1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))
    return fp_row, (max(dist) if dist else np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stability", type=Path, required=True)
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    st = pd.read_parquet(args.stability)
    r1 = st[st.rule == "R1"]
    fp = gpd.read_parquet(WROOT / "footprints.parquet", columns=["window_id", "geometry"])
    ext = pd.read_parquet(WROOT / "footprints_extend.parquet", columns=["fp_row", "year", "window_id"])
    ext = {k: g for k, g in ext[ext.fp_row.isin(r1.fp_row)].groupby("fp_row")}
    win = pd.concat([pd.read_parquet(WROOT / "windows.parquet"), pd.read_parquet(WROOT / "windows_extend.parquet")])
    win = win.drop_duplicates(["window_id", "year"]).set_index(["window_id", "year"])
    jobs = list(zip(r1.fp_row, r1.label_year))
    logger.info(f"{len(jobs):,} R1 units, {args.workers} workers")
    stat = {}
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(win, fp.geometry.to_numpy(), fp.window_id.to_numpy(), ext)) as ex:
        for i, (k, v) in enumerate(ex.map(_stat, jobs, chunksize=32)):
            stat[k] = v
            if (i + 1) % 2000 == 0:
                logger.info(f"  {i + 1:,} / {len(jobs):,}")
    st["emb_max_cos"] = st.fp_row.map(stat)
    t = float(st.emb_max_cos.quantile(args.quantile))
    veto = (st.rule == "R1") & (st.emb_max_cos > t)
    st["veto_embedding"] = veto
    st.loc[veto, "rule"] = "R1x"
    st.loc[veto, "valid_years"] = st.loc[veto, "source_years"]
    st.loc[veto, "erode_px"] = 0
    st.to_parquet(args.stability, index=False)
    logger.info(f"threshold p{args.quantile * 100:.0f} = {t:.3f}: vetoed {int(veto.sum()):,} of {len(r1):,} R1 units "
                f"({veto.sum() / max(len(r1), 1):.1%}); no statistic for {int(st.emb_max_cos[st.rule.isin(['R1', 'R1x'])].isna().sum())}")


if __name__ == "__main__":
    main()
