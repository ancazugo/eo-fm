"""PLAN-multitemporal S3.0.2: where is the map model weak, and does it matter for change?

The change layer is natural -> built, built -> bare and water (D10), so it rests on telling
built (LCZ 1-10) from natural (A-G), not on telling LCZ 3 from LCZ 7. From the existing
R2 3-seed ensemble predictions (``seg_runs/s14-r2-ens3/test_{A,B}_units.parquet``, no new
runs), per region and Koppen main group:

- polygons, cities (>= ``--min-city-n`` units), mean city kappa, pooled kappa;
- **built-versus-natural accuracy** (pooled, and mean over cities), with built recall and
  natural recall, since a region that is 90% built can reach 0.90 by calling everything built;
- the errors split into similar classes (Bechtel 2020 similarity >= 0.67, same side),
  built <-> natural, and the rest.

Pre-registered (PLAN S3.0.2, threshold proposed): built-versus-natural accuracy >= 0.90 in
every region with >= 3 test-B cities; a region below that gets its change layer flagged.

    python src/diagnostics/s30_audit.py      # -> diagnostics/multitemporal_s30/audit.md + csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from training.lcz_metrics import load_similarity_matrix  # noqa: E402
from utils.paths import DATA_DIR  # noqa: E402

RUN = Path(DATA_DIR) / "output/lcz_multitemporal/seg_runs/s14-r2-ens3"
OUT = REPO / "diagnostics/multitemporal_s30"
SIMILAR = 0.67
TARGET = 0.90


def built(c: np.ndarray) -> np.ndarray:
    return np.asarray(c) <= 10


def city_stats(d: pd.DataFrame, min_n: int) -> pd.DataFrame:
    rows = []
    for aoi, g in d.groupby("aoi"):
        if len(g) < min_n:
            continue
        yb, pb = built(g.y), built(g.pred)
        rows.append({"aoi": aoi, "n": len(g),
                     "kappa": cohen_kappa_score(g.y, g.pred) if g.y.nunique() > 1 else np.nan,
                     "bn_acc": float((yb == pb).mean())})
    return pd.DataFrame(rows)


def boot_mean(x: np.ndarray, rng, n: int = 2000) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    b = rng.choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def summarise(d: pd.DataFrame, by: str, sim: np.ndarray, min_n: int, rng) -> pd.DataFrame:
    rows = []
    groups = list(d.groupby(by)) + [("all", d)]
    for key, g in groups:
        y, p = g.y.to_numpy(), g.pred.to_numpy()
        yb, pb = built(y), built(p)
        err = y != p
        cross = err & (yb != pb)
        similar = err & ~cross & (sim[y - 1, p - 1] >= SIMILAR)
        c = city_stats(g, min_n)
        lo, hi = boot_mean(c.bn_acc.to_numpy(), rng) if len(c) else (np.nan, np.nan)
        rows.append({
            by: key, "polygons": len(g), "cities": len(c),
            "mean_city_kappa": c.kappa.mean() if len(c) else np.nan,
            "pooled_kappa": cohen_kappa_score(y, p),
            "built_share": yb.mean(),
            "bn_acc": (yb == pb).mean(),
            "bn_acc_city_mean": c.bn_acc.mean() if len(c) else np.nan,
            "bn_acc_city_lo": lo, "bn_acc_city_hi": hi,
            "built_recall": (pb[yb]).mean() if yb.any() else np.nan,
            "natural_recall": (~pb[~yb]).mean() if (~yb).any() else np.nan,
            "error_rate": err.mean(),
            "err_similar": similar.sum() / max(err.sum(), 1),
            "err_built_natural": cross.sum() / max(err.sum(), 1),
            "err_other": (err & ~cross & ~similar).sum() / max(err.sum(), 1),
        })
    return pd.DataFrame(rows)


def table(df: pd.DataFrame, by: str, gate: bool) -> list[str]:
    head = (f"| {by} | polygons | cities | mean city κ | built share | built-vs-natural acc "
            f"(pooled / city mean [95% CI]) | built recall | natural recall | errors: similar / "
            f"built↔natural / other |" + (" ≥ 0.90? |" if gate else ""))
    L = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in df.itertuples():
        ci = f"[{r.bn_acc_city_lo:.3f}, {r.bn_acc_city_hi:.3f}]" if np.isfinite(r.bn_acc_city_lo) else ""
        line = (f"| {getattr(r, by)} | {r.polygons:,} | {r.cities} | {r.mean_city_kappa:.3f} | {r.built_share:.2f} | "
                f"{r.bn_acc:.3f} / {r.bn_acc_city_mean:.3f} {ci} | {r.built_recall:.3f} | {r.natural_recall:.3f} | "
                f"{r.err_similar:.0%} / {r.err_built_natural:.0%} / {r.err_other:.0%} |")
        if gate:
            ok = "–" if (r.cities < 3 or getattr(r, by) == "all") else ("yes" if r.bn_acc >= TARGET else "**no**")
            line += f" {ok} |"
        L.append(line)
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-city-n", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sim = load_similarity_matrix()
    aoi = pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet", columns=["aoi", "region", "koppen"])
    aoi["koppen_group"] = aoi.koppen.astype(str).str[0]
    b = pd.read_parquet(RUN / "test_B_units.parquet", columns=["aoi", "y", "pred"]).merge(aoi, on="aoi", how="left")
    a = pd.read_parquet(RUN / "test_A_units.parquet", columns=["aoi", "y", "pred"])
    a["city"] = a.aoi.str.replace("so2sat:", "", regex=False)
    b, a = b[b.pred > 0], a[a.pred > 0]

    reg = summarise(b, "region", sim, args.min_city_n, rng)
    kg = summarise(b, "koppen_group", sim, args.min_city_n, rng)
    ta = summarise(a.assign(aoi=a.city), "city", sim, 1, rng)
    for name, df in (("region", reg), ("koppen", kg), ("test_A_city", ta)):
        df.to_csv(OUT / f"audit_{name}.csv", index=False)

    gated = reg[(reg.region != "all") & (reg.cities >= 3)]
    fail = gated[gated.bn_acc < TARGET].region.tolist()
    L = ["# S3.0.2 — regional audit of the map model (R2 3-seed ensemble)", "",
         f"`src/diagnostics/s30_audit.py`, from `{RUN.name}/test_{{A,B}}_units.parquet` (no new runs). "
         "Built = LCZ 1–10, natural = A–G (water included). Errors are split into similar classes "
         f"(Bechtel 2020 ≥ {SIMILAR}, same side of built/natural), built ↔ natural, and the rest. "
         f"Cities need ≥ {args.min_city_n} polygons; city CIs are a city bootstrap.", "",
         f"**Pre-registration (S3.0.2): built-versus-natural accuracy ≥ {TARGET:.2f} (pooled) in every region "
         f"with ≥ 3 test-B cities.** Result: " +
         ("all pass." if not fail else f"**{len(fail)} of {len(gated)} regions below**: {', '.join(fail)}."), "",
         "## Test B by region", ""] + table(reg, "region", True) + [
         "", "## Test B by Köppen main group", ""] + table(kg, "koppen_group", False) + [
         "", "## Test A (So2Sat culture-10) by city", ""] + table(ta, "city", False) + [""]
    (OUT / "audit.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
