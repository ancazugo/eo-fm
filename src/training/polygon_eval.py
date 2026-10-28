"""Polygon / patch-level scoring for the stage-1 segmentation ladder (PLAN-multitemporal S1.4).

A segmentation model is scored per labelled unit, not per pixel, so large
polygons and dense cities do not dominate:

* **test B / val** (WUDAPT): a polygon's prediction is the majority class of its
  pixels after 1 px erosion; scored against the polygon's hard class, and as
  set-correct (prediction inside the consensus set of those pixels);
* **test A** (So2Sat culture-10): the softmax is averaged over a patch's pixels
  and argmaxed, which is directly comparable to the patch classifier.

Headline = mean per-city kappa with a city-bootstrap 95% CI; pooled kappa, OA and
the Bechtel et al. (2020) suite are reported alongside.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from training.lcz_metrics import lcz_metrics_from_cm

N_LCZ = 17


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Dense 17 x 17 confusion matrix, ``cm[true-1, pred-1]``."""
    cm = np.zeros((N_LCZ, N_LCZ), np.int64)
    np.add.at(cm, (np.asarray(y) - 1, np.asarray(pred) - 1), 1)
    return cm


def kappa_from_cm(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def city_kappas(df: pd.DataFrame, min_n: int) -> pd.DataFrame:
    rows = []
    for aoi, g in df.groupby("aoi"):
        k = kappa_from_cm(confusion(g.y, g.pred)) if len(g) >= min_n else float("nan")
        rows.append({"aoi": aoi, "n": len(g), "kappa": k, "oa": float((g.y == g.pred).mean())})
    return pd.DataFrame(rows, columns=["aoi", "n", "kappa", "oa"])


def bootstrap_mean(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def score_units(df: pd.DataFrame, prefix: str, min_city_n: int = 10) -> tuple[dict, pd.DataFrame]:
    """``df``: one row per unit with ``aoi``, ``y`` and ``pred`` (LCZ 1-17), optional ``set_ok``.

    Returns ``(metrics, per_city)``. Units without a prediction (pred 0) are dropped
    and counted in ``<prefix>_n_unscored``.
    """
    scored = df[df.pred > 0]
    cm = confusion(scored.y, scored.pred)
    out = {
        f"{prefix}_n": int(len(scored)),
        f"{prefix}_n_unscored": int(len(df) - len(scored)),
        f"{prefix}_kappa": kappa_from_cm(cm),
        f"{prefix}_acc": float(np.trace(cm) / max(cm.sum(), 1)),
    }
    out.update(lcz_metrics_from_cm(cm, prefix=prefix))
    if "set_ok" in scored:
        out[f"{prefix}_set_acc"] = float(scored.set_ok.mean())
    cities = city_kappas(scored, min_city_n)
    k = cities.kappa.to_numpy(dtype=float)
    out[f"{prefix}_city_kappa"] = float(np.nanmean(k)) if np.isfinite(k).any() else float("nan")
    out[f"{prefix}_city_kappa_lo"], out[f"{prefix}_city_kappa_hi"] = bootstrap_mean(k)
    out[f"{prefix}_n_cities"] = int(np.isfinite(k).sum())
    return out, cities
