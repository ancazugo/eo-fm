"""S2.3 report: temporal training rungs R4 / R4b against the stage-1 recipe R2.

Reads each run's ``metrics.json`` (3 seeds per rung + the 3-seed ensemble) and the
stable-site flip outputs of ``run_multitemporal_s23.sh`` (``s22_drift.py`` on the same
OSM-stable val/test units for every rung), and writes
``diagnostics/multitemporal_s23/report.md``. Keep rule (PLAN S2.3): as stage 1 (test A,
test B), and judged on the stable-site flip rate; a rung may be kept for temporal
stability at equal accuracy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
RUNS = DATA_DIR / "output/lcz_multitemporal/seg_runs"
OUT = REPO / "diagnostics/multitemporal_s23"
# rung: (seed-run prefix, ensemble run, flips dir). v2 = rules tightened at GATE S2.1 (R1 + embedding
# veto, R2 on LCZ 1-8, R3 without industrial); R4b λ in the name (0.3 for the first round).
RUNGS = {"R2": ("s13b-r2", "s14-r2-ens3", "r2"), "R4": ("s23-r4", "s23-r4-ens3", "r4"),
         "R4b λ0.3": ("s23-r4b", "s23-r4b-ens3", "r4b"),
         "R4 v2": ("s23v2-r4", "s23v2-r4-ens3", "v2_r4"),
         "R4b v2 λ0.1": ("s23v2-r4b0.1", "s23v2-r4b0.1-ens3", "v2_r4b0.1"),
         "R4b v2 λ0.03": ("s23v2-r4b0.03", "s23v2-r4b0.03-ens3", "v2_r4b0.03")}
KEYS = ["test_B_city_kappa", "test_B_kappa", "test_A_kappa", "val_tta_kappa_w", "val_A_kappa_w"]


def metrics(name: str) -> dict:
    f = RUNS / name / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


def flips(tag: str) -> dict:
    d = OUT / f"flips_{tag}"
    if not (d / "flips.csv").exists():
        return {}
    f = pd.read_csv(d / "flips.csv")
    f = f[f.how == "none"]
    pr = pd.read_parquet(d / "unit_year_preds.parquet")
    pr = pr[(pr.how == "none") & (pr.pred > 0)]
    wide = pr.pivot_table(index="fp_row", columns="year", values="pred")
    w = f.units.to_numpy()
    return {"flip_rate": float(np.average(f.flip_rate, weights=w)),
            "flip_2021_22": float(np.average(f[f.pair == "2021-2022"].flip_rate, weights=f[f.pair == "2021-2022"].units)),
            "any_change": float((wide.nunique(axis=1) > 1).mean()),
            "stable_acc": float((pr.pred == pr.cls).mean()), "units": int(wide.shape[0])}


def main() -> None:
    rows = []
    for rung, (prefix, ens, tag) in RUNGS.items():
        seeds = [metrics(f"{prefix}-unet-small-s{s}") for s in range(3)]
        seeds = [m for m in seeds if m]
        row = {"rung": rung, "seeds": len(seeds)}
        for k in KEYS:
            v = [m[k] for m in seeds if k in m]
            row[f"{k} (mean)"] = np.mean(v) if v else np.nan
            row[f"{k} (sd)"] = np.std(v, ddof=1) if len(v) > 1 else np.nan
        e = metrics(ens)
        row["ens test_B_city_kappa"] = e.get("test_B_city_kappa", np.nan)
        row["ens test_A_kappa"] = e.get("test_A_kappa", np.nan)
        row.update({f"ens {k}": v for k, v in flips(tag).items()})
        rows.append(row)
    df = pd.DataFrame(rows).set_index("rung")
    acc = df[[c for c in df if not c.startswith("ens ") and c != "seeds"]]
    ens = df[[c for c in df if c.startswith("ens ")]]
    lines = ["# S2.3 — temporal training rungs", "",
             "R2 = stage-1 recipe (`s13b-r2-*`, ensemble `s14-r2-ens3`); R4 = + stability-extended "
             "windows (year jitter over S2.1 valid years); R4b = R4 + temporal-consistency loss "
             "(λ 0.3). Seeds 0–2 each. Flip rate: the 3-seed ensemble on the same OSM-stable "
             "val/test units (2018–2025, majority class per unit, consecutive years; units weighted).", "",
             "## Accuracy (3 seeds, mean / sd)", "", acc.to_markdown(floatfmt=".4f"), "",
             "## Ensembles: accuracy and stable-site temporal stability", "", ens.to_markdown(floatfmt=".4f"), ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
