"""Recompute the paper review's exploratory comparisons from saved pilot predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "diagnostics/multitemporal_s33"
SITES = ROOT / "diagnostics/multitemporal_s25"


def map_agreement():
    units = pd.read_parquet(PILOT / "units.parquet")
    with np.load(PILOT / "histograms.npz") as cache:
        maps = []
        for name, column in [("hr", "raw"), ("hs", "series")]:
            counts = cache[name]
            counts[..., 0] = 0
            modes = np.where(counts.sum(-1) > 0, counts.argmax(-1), 0)
            at_label = modes[np.arange(len(units)), units.eval_year.to_numpy() - 2018]
            np.testing.assert_array_equal(at_label, units[column])
            maps.append(modes[:, 0])
    units["raw_2018"], units["series_2018"] = maps
    areas = pd.read_parquet(ROOT / "data/global_split_design/aoi_table.parquet")
    units = units.merge(areas[["aoi", "block"]], on="aoi", how="left", validate="many_to_one")
    blocks = areas.loc[areas.aoi.isin([
        "so2sat:Chicago", "so2sat:Philadelphia", "so2sat:Caracas", "so2sat:Buenos_Aires"
    ]), "block"].unique()
    assert len(blocks) == 4
    a = units.query("test == 'A' and series > 0")
    b = units.query("test == 'B' and series > 0")
    assert b.block.notna().all()
    for name, rows in [("A", a), ("B", b), ("B excluding four blocks", b[~b.block.isin(blocks)])]:
        kappas = [cohen_kappa_score(g.y, g.series) for _, g in rows.groupby("aoi")
                  if len(g) >= 10 and g.y.nunique() > 1]
        print(f"{name}, n={len(rows)}, eligible areas={len(kappas)}, "
              f"mean area kappa={np.mean(kappas):.4f}, pooled kappa={cohen_kappa_score(rows.y, rows.series):.4f}, "
              f"overall accuracy={accuracy_score(rows.y, rows.series):.4f}, "
              f"macro-F1={f1_score(rows.y, rows.series, average='macro'):.4f}")
    later = b.query("eval_year > 2018 and raw_2018 > 0 and raw > 0 and series_2018 > 0")
    for column in ["raw_2018", "raw", "series", "series_2018"]:
        print(f"Later labels, n={len(later)}, {column} pooled kappa="
              f"{cohen_kappa_score(later.y, later[column]):.4f}")
    print("Later polygons with a different smoothed majority since 2018:",
          int(later.series.ne(later.series_2018).sum()))


def mapped_kind(start, end):
    # Same endpoint precedence as the calibration scorer, using its published LCZ codes.
    if start == end:
        return "none"
    if "G" in (start, end):
        return "water"
    if start.isalpha() and end.isdigit():
        return "expansion"
    if start.isdigit() and end in ("E", "F"):
        return "clearing"
    return "other"


def change_agreement():
    key = pd.read_csv(SITES / "change_sample_key.csv").query("population == 'representative'")
    ref = pd.read_csv(SITES / "estimate_reference.csv").dropna(subset=["ref"])
    maps = pd.read_csv(SITES / "estimate_candidates_sites.csv").query("candidate == 'bar 3'")
    design = pd.read_csv(SITES / "sample_design.csv").query("population == 'representative'")
    rows = key[["site_id", "aoi", "stratum"]].merge(ref, on="site_id", validate="one_to_one")
    rows = rows.merge(maps, on="site_id", validate="one_to_one")
    rows = rows.merge(design[["aoi", "stratum", "cells"]], on=["aoi", "stratum"], validate="many_to_one")
    # Reproduce the scorer's area-by-stratum weights and rescale to each stratum total.
    w = rows.cells / rows.groupby(["aoi", "stratum"]).site_id.transform("size")
    stratum_area = rows.stratum.map(design.groupby("stratum").cells.sum())
    w = w * stratum_area / w.groupby(rows.stratum).transform("sum")
    scope = ["expansion", "clearing", "water"]
    kind = pd.Series([mapped_kind(a, b) for a, b in zip(rows.map_from, rows.map_to)], index=rows.index)
    flags = rows.map_changed.eq(1)
    typed_flags = flags & kind.isin(scope)
    reference_in_scope = rows.kind.isin(scope)
    print(f"Calibration, {len(rows)} evaluable sites")
    for label, mapped, correct in [
        ("Any net change", flags, rows.ref.eq(1)),
        ("Any in-scope reference change", flags, reference_in_scope),
        ("Matching in-scope kind / all flags", flags, reference_in_scope & rows.kind.eq(kind)),
        ("Matching in-scope kind / typed flags", typed_flags, rows.kind.eq(kind)),
    ]:
        hits = mapped & correct
        print(f"{label}: {hits.sum()}/{mapped.sum()}, weighted share={w[hits].sum()/w[mapped].sum():.4f}")
    print("Producer's accuracy, any net change:", round(w[flags & rows.ref.eq(1)].sum()/w[rows.ref.eq(1)].sum(), 4))
    print("Producer's accuracy, matching in-scope kind:",
          round(w[typed_flags & rows.kind.eq(kind)].sum()/w[reference_in_scope].sum(), 4))


if __name__ == "__main__":
    map_agreement()
    change_agreement()
