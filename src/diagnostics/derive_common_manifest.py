"""Restrict a common patch manifest to the patches one more embedding product covers.

The base manifest (``src/diagnostics/patch_manifest.py``) marks the So2Sat patches that every
product in scope at the time holds (``in_manifest``). A product added later can have gaps of
its own: Tessera v1.1 dClimate at 2017 has embeddings for about three quarters of the patches.
This script ANDs ``in_manifest`` with "at most ``--max-invalid-frac`` of the pixels are
missing in that product", using the per-patch audit written by
``src/diagnostics/nodata_population.py``. The result has the base manifest's columns plus
``invalid_frac_<tag>`` and ``in_base_manifest``, so it can be passed as ``--patch-manifest``
to every run of a comparison and all of them see one patch list.

A patch that is missing from the audit is treated as not covered.

Example:
    python src/diagnostics/derive_common_manifest.py \\
        --base diagnostics/patch_manifest_v1.parquet \\
        --audit diagnostics/dclimate/so2sat_2017_invalid_fraction.parquet \\
        --family tesserav1.1_dclimate --tag tesserav1.1_dclimate_2017 \\
        --max-invalid-frac 0.25 \\
        --output diagnostics/patch_manifest_v1_dclimate2017.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def derive(base: pd.DataFrame, audit: pd.DataFrame, family: str, tag: str,
           max_invalid_frac: float) -> pd.DataFrame:
    a = audit[audit["family"].astype(str) == family]
    if a.empty:
        raise SystemExit(f"audit has no rows for family {family!r}: "
                         f"{sorted(audit['family'].astype(str).unique())}")
    frac = (a.assign(dataset=a["dataset"].astype(str), patch_id=a["patch_id"].astype(str))
             .groupby(["dataset", "patch_id"])["invalid_frac"].max()
             .rename(f"invalid_frac_{tag}").reset_index())
    out = base.copy()
    out["dataset"] = out["dataset"].astype(str)
    out["patch_id"] = out["patch_id"].astype(str)
    out = out.merge(frac, on=["dataset", "patch_id"], how="left", validate="one_to_one")
    covered = out[f"invalid_frac_{tag}"].le(max_invalid_frac)      # NaN (not audited) -> False
    out["in_base_manifest"] = out["in_manifest"].to_numpy()
    out["in_manifest"] = out["in_base_manifest"] & covered
    return out


def report(out: pd.DataFrame) -> str:
    lines = []
    by = out.groupby("dataset", observed=True).agg(
        patches=("in_manifest", "size"), base=("in_base_manifest", "sum"),
        kept=("in_manifest", "sum"))
    by["kept_share_of_base"] = (by["kept"] / by["base"]).round(3)
    lines.append(by.to_string())
    for ds in ("testing", "validation", "training"):
        d = out[(out["dataset"] == ds) & out["in_base_manifest"]]
        if d.empty:
            continue
        c = d.groupby("city", observed=True)["in_manifest"].agg(["size", "sum"])
        c["share"] = (c["sum"] / c["size"]).round(3)
        c = c.sort_values("share")
        n_low = int((c["share"] < 0.5).sum())
        lines.append(f"\n{ds}: {len(c)} cities, {n_low} with under half of their patches kept")
        lines.append(c.head(12).to_string() if ds == "training" else c.to_string())
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--family", required=True, help="family value in the audit parquet")
    ap.add_argument("--tag", required=True, help="suffix of the invalid_frac column written")
    ap.add_argument("--max-invalid-frac", type=float, default=0.25)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    base = pd.read_parquet(args.base)
    audit = pd.read_parquet(args.audit, columns=["family", "dataset", "patch_id", "invalid_frac"])
    out = derive(base, audit, args.family, args.tag, args.max_invalid_frac)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(report(out))
    print(f"\nwrote {args.output} ({len(out)} rows, {int(out['in_manifest'].sum())} members)")


if __name__ == "__main__":
    main()
