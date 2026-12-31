"""Score the same-year benchmark (2017) from cached per-patch probabilities.

Pre-registered in RESULTS.md, "Pre-registration: same-year benchmark at 2017 with
Tessera v1.1 dClimate" (2026-12-17). Every model, trained here or stored, has been
run once over the So2Sat test patches and its class probabilities saved:

* patch classifiers by ``src/ensemble_eval.py`` (``probs.npz``: ``labels``,
  ``patch_ids``, one array per model);
* segmentation models by ``src/semantic_segmentation.py --full-patch-eval``
  (``probs_patch_exact.npz``: ``labels``, ``patch_ids``, ``cities``, ``datasets``,
  one array).

This script only reads those files, so every number in the benchmark table comes
from one place and every population is a choice made here, not in the runs.

Populations (``population`` column):

``common``      test patches in the common list L (``--common-manifest``) that every
                patch-classification run holds -- the paper's classification table.
``common_seg``  ``common`` restricted further to the patches every segmentation run
                scored (the full-patch pass reaches about 84% of test patches) --
                where classification and segmentation are read side by side.
``own_L``       L restricted to the patches this run holds (reproduces the logged
                score of the runs trained on L).
``full``        the base manifest (``--base-manifest``) restricted to the patches
                this run holds (reproduces the logged score of the stored runs).

Metrics: pooled Cohen's kappa (primary), similarity-weighted kappa and overall
accuracy, built-versus-natural overall accuracy, macro-F1 (over the classes
present), overall accuracy; mean and spread of per-city kappa with a city
bootstrap; and for each architecture, the paired difference in pooled kappa
between every two inputs with a city bootstrap interval.

Seeds (the three-seed replication, pre-registered 2026-12-22): a run may carry a
sixth field, its seed. Paired differences are then taken only between runs of the
same seed, and two more files are written: ``bench2017_seed_means.csv`` (mean and
standard deviation over seeds of every metric, per input and model) and
``bench2017_seed_pairs.csv`` (difference of the seed means between two inputs for
the same model, with a two-level bootstrap interval: each draw resamples the test
cities, then each input's seeds, with replacement).

Usage:
    python src/diagnostics/bench2017_score.py \\
        --run "Tessera v1.1|classification|mobilenet-small|<dir>/probs.npz|<key>" ... \\
        --base-manifest diagnostics/patch_manifest_v1.parquet \\
        --common-manifest diagnostics/patch_manifest_v1_dclimate2017.parquet \\
        --output-dir diagnostics/bench2017
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.lcz_metrics import lcz_metrics_from_cm, load_similarity_matrix  # noqa: E402

NUM_CLASSES = 17
META_KEYS = {"labels", "patch_ids", "cities", "datasets"}


@dataclass
class Run:
    product: str
    pipeline: str          # classification | segmentation
    arch: str
    npz: Path
    key: str | None
    seed: str | None = None
    probs: pd.DataFrame | None = None   # index patch_id, columns 0..16, plus "label"


def parse_run(spec: str) -> Run:
    parts = spec.split("|")
    if len(parts) not in (4, 5, 6):
        raise argparse.ArgumentTypeError(
            f"--run needs PRODUCT|PIPELINE|ARCH|NPZ[|KEY[|SEED]], got {spec!r}")
    key = parts[4] if len(parts) >= 5 and parts[4] else None
    seed = parts[5] if len(parts) == 6 and parts[5] else None
    return Run(parts[0], parts[1], parts[2], Path(parts[3]), key, seed)


def load_probs(run: Run) -> pd.DataFrame:
    z = np.load(run.npz, allow_pickle=False)
    keys = [k for k in z.files if k not in META_KEYS]
    key = run.key
    if key is None:
        if len(keys) != 1:
            raise SystemExit(f"{run.npz}: several model arrays {keys}; give KEY")
        key = keys[0]
    if key not in z.files:
        raise SystemExit(f"{run.npz}: no array {key!r}; has {keys}")
    probs = z[key]
    pids = z["patch_ids"].astype(str)
    labels = z["labels"].astype(int)
    keep = np.ones(len(pids), bool)
    if "datasets" in z.files:                  # segmentation: test patches only
        keep &= z["datasets"].astype(str) == "testing"
    if len(set(pids[keep])) != int(keep.sum()):
        raise SystemExit(f"{run.npz}: duplicate patch ids among test patches")
    df = pd.DataFrame(probs[keep], index=pd.Index(pids[keep], name="patch_id"))
    df["label"] = labels[keep]
    return df


def test_rows(manifest: Path) -> pd.DataFrame:
    m = pd.read_parquet(manifest, columns=["dataset", "patch_id", "city", "lcz", "in_manifest"])
    m = m[m["dataset"].astype(str) == "testing"].copy()
    m["patch_id"] = m["patch_id"].astype(str)
    return m.set_index("patch_id")


def fill_missing_cities(city: pd.Series, gpkg: Path) -> pd.Series:
    """Name the city of the few test patches the manifest leaves blank.

    27 So2Sat test patches (Guangzhou and Santiago) fall just outside the city
    boundary polygons used to build the manifest. Each takes the city of the
    nearest named test patch; the cities are thousands of kilometres apart, so
    the nearest neighbour in longitude/latitude cannot be wrong.
    """
    missing = city.index[city.isna()]
    if len(missing) == 0:
        return city.astype(str)
    import geopandas as gpd
    g = gpd.read_file(gpkg)
    g = g[g["dataset"] == "testing"].copy()
    g["patch_id"] = g["patch_id"].astype(str)
    xy = g.set_index("patch_id").geometry
    xy = pd.DataFrame({"x": xy.x if xy.geom_type.eq("Point").all() else xy.centroid.x,
                       "y": xy.y if xy.geom_type.eq("Point").all() else xy.centroid.y})
    known = city.dropna()
    kx = xy.loc[known.index].to_numpy()
    out = city.copy()
    for pid in missing:
        d = ((kx - xy.loc[pid].to_numpy()) ** 2).sum(axis=1)
        out.loc[pid] = known.iloc[int(d.argmin())]
    print(f"city filled for {len(missing)} test patches: "
          f"{out.loc[missing].astype(str).value_counts().to_dict()}")
    return out.astype(str)


def score(labels: np.ndarray, preds: np.ndarray, w: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
    lcz = lcz_metrics_from_cm(cm, w)
    return {
        "n": int(len(labels)),
        "kappa": float(cohen_kappa_score(labels, preds)),
        "kappa_w": lcz["test_kappa_w"],
        "oa": float(accuracy_score(labels, preds)),
        "oa_w": lcz["test_oaw"],
        "oa_built_natural": lcz["test_oabu"],
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def city_kappas(labels, preds, cities) -> dict[str, float]:
    out = {}
    for c in np.unique(cities):
        sel = cities == c
        # kappa is undefined when one class fills both columns; such a city
        # has no chance-corrected score and is left out, as in per_city_metrics.
        if len(np.unique(np.concatenate([labels[sel], preds[sel]]))) < 2:
            continue
        out[str(c)] = float(cohen_kappa_score(labels[sel], preds[sel]))
    return out


def city_bootstrap_mean(kappas: dict[str, float], rng, n_boot: int) -> tuple[float, float]:
    v = np.array(list(kappas.values()))
    if len(v) < 2:
        return float("nan"), float("nan")
    draws = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def kappa_from_cms(cms: np.ndarray) -> np.ndarray:
    """Cohen's kappa of each summed confusion matrix in a (B, K, K) stack."""
    n = cms.sum(axis=(1, 2))
    po = np.trace(cms, axis1=1, axis2=2) / n
    pe = (cms.sum(axis=2) * cms.sum(axis=1)).sum(axis=1) / n ** 2
    return (po - pe) / (1 - pe)


def city_cms(labels, preds, cities, ucity) -> np.ndarray:
    return np.stack([confusion_matrix(labels[cities == c], preds[cities == c],
                                      labels=range(NUM_CLASSES)) for c in ucity])


def paired_city_bootstrap(labels, pa, pb, cities, rng, n_boot):
    """Pooled-kappa difference a - b, resampling whole cities (clusters).

    Pooled kappa of a resample is the kappa of the summed per-city confusion
    matrices, so each draw is a weighted sum, not a pass over the patches.
    """
    ucity = np.unique(cities)
    ca, cb = city_cms(labels, pa, cities, ucity), city_cms(labels, pb, cities, ucity)
    counts = np.stack([np.bincount(rng.choice(len(ucity), len(ucity)), minlength=len(ucity))
                       for _ in range(n_boot)]).astype(float)          # (B, n_city)
    diffs = (kappa_from_cms(np.einsum("bc,cij->bij", counts, ca))
             - kappa_from_cms(np.einsum("bc,cij->bij", counts, cb)))
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def city_draws(n_city: int, rng, n_boot: int) -> np.ndarray:
    """(n_boot, n_city) multiplicities of a resample of cities with replacement."""
    return np.stack([np.bincount(rng.choice(n_city, n_city), minlength=n_city)
                     for _ in range(n_boot)]).astype(float)


def seed_mean_draws(cms_by_seed: list[np.ndarray], counts: np.ndarray, rng) -> np.ndarray:
    """Bootstrap draws of the seed-mean pooled kappa of one input.

    ``cms_by_seed``: one (n_city, K, K) stack of per-city confusion matrices per
    seed, cities in the same order as the columns of ``counts``. Each draw takes
    the cities of ``counts`` (shared by the inputs being compared, so the city
    resampling is paired), then resamples this input's seeds with replacement and
    averages their pooled kappas.
    """
    k = np.stack([kappa_from_cms(np.einsum("bc,cij->bij", counts, cms))
                  for cms in cms_by_seed], axis=1)                       # (B, S)
    pick = rng.integers(0, k.shape[1], size=k.shape)
    return np.take_along_axis(k, pick, axis=1).mean(axis=1)


def seed_pair_interval(cms_a: list[np.ndarray], cms_b: list[np.ndarray], rng,
                       n_boot: int) -> tuple[float, float]:
    """95% interval of mean-over-seeds kappa(a) - kappa(b), two-level bootstrap."""
    counts = city_draws(cms_a[0].shape[0], rng, n_boot)
    d = seed_mean_draws(cms_a, counts, rng) - seed_mean_draws(cms_b, counts, rng)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def seed_tables(scores: pd.DataFrame, preds_by: dict, pops_shared: dict, rng,
                n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seed means per (population, product, pipeline, arch) and paired seed-mean gaps."""
    group = ["population", "product", "pipeline", "arch"]
    metrics = [c for c in scores.columns
               if c not in group + ["npz", "seed"] and pd.api.types.is_numeric_dtype(scores[c])]
    g = scores.groupby(group, sort=True)
    means = g[metrics].mean().add_suffix("_mean")
    sds = g[metrics].std(ddof=1).add_suffix("_sd")
    means = pd.concat([g.size().rename("n_seeds"), means, sds], axis=1).reset_index()

    by_cell: dict[tuple, list] = {}
    for (pop, prod, pipe, arch, _seed), v in preds_by.items():
        by_cell.setdefault((pop, prod, pipe, arch), []).append(v)
    rows = []
    for pop in pops_shared:
        cells = sorted(k for k in by_cell if k[0] == pop)
        for (_, prod_a, pipe_a, arch_a) in cells:
            for (_, prod_b, pipe_b, arch_b) in cells:
                if (pipe_a, arch_a) != (pipe_b, arch_b) or prod_a >= prod_b:
                    continue
                va, vb = by_cell[(pop, prod_a, pipe_a, arch_a)], by_cell[(pop, prod_b, pipe_b, arch_b)]
                labels, _, cities = va[0]
                ucity = np.unique(cities)
                ca = [city_cms(labels, p, cities, ucity) for _, p, _ in va]
                cb = [city_cms(labels, p, cities, ucity) for _, p, _ in vb]
                ka = [cohen_kappa_score(labels, p) for _, p, _ in va]
                kb = [cohen_kappa_score(labels, p) for _, p, _ in vb]
                lo, hi = seed_pair_interval(ca, cb, rng, n_boot)
                rows.append(dict(population=pop, pipeline=pipe_a, arch=arch_a,
                                 product_a=prod_a, product_b=prod_b,
                                 n_seeds_a=len(ka), n_seeds_b=len(kb),
                                 kappa_a=float(np.mean(ka)), kappa_b=float(np.mean(kb)),
                                 diff=float(np.mean(ka) - np.mean(kb)),
                                 diff_lo=lo, diff_hi=hi, n=len(labels)))
    return means, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, type=parse_run,
                    help="PRODUCT|PIPELINE|ARCH|NPZ[|KEY[|SEED]]; repeatable.")
    ap.add_argument("--base-manifest", type=Path, required=True)
    ap.add_argument("--common-manifest", type=Path, required=True)
    ap.add_argument("--global-gpkg", type=Path,
                    default=Path("/maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4/"
                                 "patches_reference_rxr.gpkg"),
                    help="Patch geometries, used only to name the city of the test "
                         "patches the manifest leaves blank.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    w = load_similarity_matrix()

    base = test_rows(args.base_manifest)
    common = test_rows(args.common_manifest)
    in_L = set(common.index[common["in_manifest"].astype(bool)])
    in_base = set(base.index[base["in_manifest"].astype(bool)])
    city_of = fill_missing_cities(common["city"], args.global_gpkg)
    lab_of = common["lcz"].astype(int) - 1

    runs: list[Run] = args.run
    for r in runs:
        r.probs = load_probs(r)
        # The cached labels must be the manifest's labels, or the two files
        # disagree about which patch an id names.
        lab = lab_of.reindex(r.probs.index)
        if lab.isna().any():
            raise SystemExit(f"{r.npz}: {int(lab.isna().sum())} patch ids not in the manifest")
        bad = int((lab.to_numpy() != r.probs["label"].to_numpy()).sum())
        if bad:
            raise SystemExit(f"{r.npz}: {bad} labels differ from the manifest")

    cls = [r for r in runs if r.pipeline == "classification"]
    seg = [r for r in runs if r.pipeline == "segmentation"]
    pop_common = set(in_L)
    for r in cls:
        pop_common &= set(r.probs.index)
    pop_common_seg = set(pop_common)
    for r in seg:
        pop_common_seg &= set(r.probs.index)
    pops_shared = {"common": sorted(pop_common), "common_seg": sorted(pop_common_seg)}

    rows, city_rows = [], []
    preds_by = {}   # (population, product, pipeline, arch) -> preds aligned to population
    for r in runs:
        own = set(r.probs.index)
        pops = dict(pops_shared)
        pops["own_L"] = sorted(in_L & own)
        pops["full"] = sorted(in_base & own)
        for pop, ids in pops.items():
            if pop == "common" and r.pipeline == "segmentation":
                ids = sorted(set(ids) & own)   # seg runs do not hold all of common
                pop = "common_segcover"
            if not ids:
                continue
            sub = r.probs.loc[ids]
            labels = sub["label"].to_numpy()
            preds = sub[list(range(NUM_CLASSES))].to_numpy().argmax(axis=1)
            cities = city_of.loc[ids].to_numpy()
            met = score(labels, preds, w)
            ck = city_kappas(labels, preds, cities)
            lo, hi = city_bootstrap_mean(ck, rng, args.n_boot)
            met.update(city_kappa_mean=float(np.mean(list(ck.values()))) if ck else float("nan"),
                       city_kappa_std=float(np.std(list(ck.values()))) if ck else float("nan"),
                       city_kappa_mean_lo=lo, city_kappa_mean_hi=hi, n_cities=len(ck))
            rows.append(dict(population=pop, product=r.product, pipeline=r.pipeline,
                             arch=r.arch, seed=r.seed, npz=str(r.npz), **met))
            for c, k in ck.items():
                city_rows.append(dict(population=pop, product=r.product, pipeline=r.pipeline,
                                      arch=r.arch, seed=r.seed, city=c, kappa=k,
                                      n=int((cities == c).sum())))
            if pop in pops_shared:
                cell = (pop, r.product, r.pipeline, r.arch, r.seed)
                if cell in preds_by:
                    raise SystemExit(f"two runs for {cell}: give each its own seed")
                preds_by[cell] = (labels, preds, cities)

    scores = pd.DataFrame(rows)
    scores.to_csv(args.output_dir / "bench2017_scores.csv", index=False)
    pd.DataFrame(city_rows).to_csv(args.output_dir / "bench2017_per_city.csv", index=False)

    pair_rows = []
    for pop in pops_shared:
        keys = [k for k in preds_by if k[0] == pop]
        for (p0, prod_a, pipe_a, arch_a, seed_a) in keys:
            for (p1, prod_b, pipe_b, arch_b, seed_b) in keys:
                if ((pipe_a, arch_a, seed_a) != (pipe_b, arch_b, seed_b)
                        or prod_a >= prod_b):
                    continue
                la, pa, ca = preds_by[(pop, prod_a, pipe_a, arch_a, seed_a)]
                lb, pb, _ = preds_by[(pop, prod_b, pipe_b, arch_b, seed_b)]
                assert np.array_equal(la, lb)
                lo, hi = paired_city_bootstrap(la, pa, pb, ca, rng, args.n_boot)
                pair_rows.append(dict(
                    population=pop, pipeline=pipe_a, arch=arch_a, seed=seed_a,
                    product_a=prod_a, product_b=prod_b,
                    kappa_a=cohen_kappa_score(la, pa), kappa_b=cohen_kappa_score(lb, pb),
                    diff=cohen_kappa_score(la, pa) - cohen_kappa_score(lb, pb),
                    diff_lo=lo, diff_hi=hi, n=len(la)))
    pd.DataFrame(pair_rows).to_csv(args.output_dir / "bench2017_pairs.csv", index=False)

    seeded = any(r.seed is not None for r in runs)
    if seeded:
        means, seed_pairs = seed_tables(scores, preds_by, pops_shared, rng, args.n_boot)
        means.to_csv(args.output_dir / "bench2017_seed_means.csv", index=False)
        seed_pairs.to_csv(args.output_dir / "bench2017_seed_pairs.csv", index=False)

    with open(args.output_dir / "bench2017_scores.md", "w") as f:
        f.write("# Same-year benchmark 2017: scores from cached probabilities\n\n")
        f.write(f"Written by `src/diagnostics/bench2017_score.py`. Populations: common "
                f"{len(pop_common):,} test patches, common_seg {len(pop_common_seg):,}.\n\n")
        for pop in ["common", "common_seg", "common_segcover", "own_L", "full"]:
            s = scores[scores.population == pop]
            if s.empty:
                continue
            if seeded:
                m = means[means.population == pop]
                piv = m.pivot_table(index=["pipeline", "arch"], columns="product",
                                    values="kappa_mean").round(3)
                f.write(f"## {pop}: pooled kappa, mean over seeds\n\n{piv.to_markdown()}\n\n")
                piv = m.pivot_table(index=["pipeline", "arch"], columns="product",
                                    values="n_seeds")
                f.write(f"## {pop}: seeds per cell\n\n{piv.to_markdown()}\n\n")
            else:
                piv = s.pivot_table(index=["pipeline", "arch"], columns="product",
                                    values="kappa").round(3)
                f.write(f"## {pop}: pooled kappa\n\n{piv.to_markdown()}\n\n")
    print(scores[scores.population.isin(["common", "common_seg"])]
          .pivot_table(index=["population", "pipeline", "arch"], columns="product",
                       values="kappa").round(3).to_string())
    print(f"common {len(pop_common)}  common_seg {len(pop_common_seg)}")


if __name__ == "__main__":
    main()
