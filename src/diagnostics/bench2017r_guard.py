"""Stop rule of the three-seed replication of the 2017 benchmark.

Pre-registered in RESULTS.md, "Pre-registration: replication of the 2017 benchmark
over three seeds, one recipe for every input" (2026-12-22): the queue stops if a
seed-0 cell of Tessera v2 or AlphaEarth under the new recipe (classification on
list L; segmentation with gaps masked) differs from the saved model of the same
input and model by more than 0.04 in pooled kappa. A gap that large points at a
recipe problem, not at the change of recipe, and the author decides.

Both sides are read on population ``own_L`` (list L restricted to the patches the
run holds), the one population defined the same way in the single-seed scores
(``diagnostics/bench2017``) and the replication's (``diagnostics/bench2017r``).

A cell the author has already looked at can be listed in ``--accepted`` (one
``product|pipeline|arch`` per line, ``#`` comments allowed): it is still printed, marked
``accepted``, but no longer stops the queue. Added 2026-12-23 after the first stop
(Tessera v2 shallow CNN small, traced to the smaller training list, RESULTS.md).

``--stop-pipelines`` limits which pipelines can stop the queue. Since 2026-12-28 (the
author's decision, RESULTS.md) the launcher passes ``classification`` only: a segmentation
rerun with the same seed and data differed from its saved model by 0.067 (Tessera v2 U-Net
nano), run-to-run variation that the 0.04 limit, set from classifiers, cannot tell from a
fault. Segmentation cells over the limit are still printed, marked ``report_only``.

Exit status: 0 = within the rule (or nothing to compare yet), 3 = rule broken.

Usage:
    python src/diagnostics/bench2017r_guard.py \\
        --new diagnostics/bench2017r/bench2017_scores.csv \\
        --saved diagnostics/bench2017/bench2017_scores.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PRODUCTS = ("Tessera v2", "AlphaEarth")


def read_accepted(path: Path | None) -> set[tuple[str, str, str]]:
    if path is None or not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            product, pipeline, arch = (x.strip() for x in line.split("|"))
            out.add((product, pipeline, arch))
    return out


def compare(new: pd.DataFrame, saved: pd.DataFrame, limit: float,
            accepted: set[tuple[str, str, str]] = frozenset(),
            stop_pipelines: tuple[str, ...] = ("classification", "segmentation")) -> pd.DataFrame:
    n = new[(new.population == "own_L") & (new["seed"].astype(str) == "0")
            & new["product"].isin(PRODUCTS)]
    s = saved[(saved.population == "own_L") & saved["product"].isin(PRODUCTS)]
    m = n.merge(s, on=["product", "pipeline", "arch"], suffixes=("_new", "_saved"))
    m = m[["product", "pipeline", "arch", "kappa_new", "kappa_saved", "n_new", "n_saved"]].copy()
    m["diff"] = m["kappa_new"] - m["kappa_saved"]
    m["accepted"] = [(a, b, c) in accepted for a, b, c in zip(m["product"], m["pipeline"], m["arch"])]
    over = m["diff"].abs() > limit
    m["report_only"] = over & ~m["pipeline"].isin(stop_pipelines)
    m["broken"] = over & ~m["accepted"] & ~m["report_only"]
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--saved", type=Path, required=True)
    ap.add_argument("--limit", type=float, default=0.04)
    ap.add_argument("--stop-pipelines", nargs="+", default=["classification", "segmentation"],
                    choices=["classification", "segmentation"],
                    help="pipelines whose cells can stop the queue; the others are reported only")
    ap.add_argument("--accepted", type=Path, default=None,
                    help="cells already diagnosed by the author (product|pipeline|arch per line)")
    args = ap.parse_args()
    if not args.new.exists():
        print("guard: no replication scores yet")
        return 0
    m = compare(pd.read_csv(args.new, dtype={"seed": str}), pd.read_csv(args.saved), args.limit,
                read_accepted(args.accepted), tuple(args.stop_pipelines))
    if m.empty:
        print("guard: no seed-0 Tessera v2 / AlphaEarth cell scored yet")
        return 0
    print(m.round(4).to_string(index=False))
    if m["broken"].any():
        print(f"guard: RULE BROKEN, |diff| > {args.limit} for "
              f"{int(m['broken'].sum())} cell(s); the queue stops for the author's decision")
        return 3
    n_acc = int((m["accepted"] & (m["diff"].abs() > args.limit)).sum())
    n_rep = int((m["report_only"] & ~m["accepted"]).sum())
    notes = ([f"{n_acc} over it, accepted by the author"] if n_acc else []) \
        + ([f"{n_rep} over it in a report-only pipeline"] if n_rep else [])
    print(f"guard: no stopping cell among {len(m)} seed-0 cells (limit {args.limit})"
          + (f" ({'; '.join(notes)})" if notes else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
