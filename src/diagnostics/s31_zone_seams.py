"""PLAN-multitemporal S3.1.1: is there still a seam at UTM-zone boundaries?

For each city in ``diagnostics/multitemporal_s31/seam_cities.tsv`` (name, bbox, boundary
longitude), the 2024 maps written by ``s31_seams_body.sh`` with the cross-zone blend
(``blend/``) and without it (``cut/``, ``--no-zone-blend``) are compared at the boundary
meridian and at control meridians 0.02-0.20° either side of it:

- **class change:** share of rows whose two 100 m cells either side of the meridian differ;
- **probability jump:** mean total-variation distance between those two cells' saved
  probabilities (``_raw_probs.tif``), far less noisy than the class change.

The seam ratio is the boundary value over the median of the control lines. Pre-registered
(PLAN S3.1.1): with the blend, the boundary sits inside the p10-p90 scatter of the control
lines on >= 5 cities.

    python src/diagnostics/s31_zone_seams.py     # -> diagnostics/multitemporal_s31/seams.{md,csv}
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from utils.paths import DATA_DIR  # noqa: E402

MAPS = Path(DATA_DIR) / "output/lcz_multitemporal/maps/s31_zone_seams"
OUT = REPO / "diagnostics/multitemporal_s31"
OFFSETS = [round(k * 0.02, 2) for k in range(-10, 11) if k != 0]


def crossings(probs: np.ndarray, cls: np.ndarray, transform, crs, line_lon: float):
    """Per row, the two cells either side of ``line_lon``: (tv distance, class differs)."""
    h, w = cls.shape
    xs = transform.c + (np.arange(w) + 0.5) * transform.a
    tv, ch = [], []
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    for r in range(h):
        y = transform.f + (r + 0.5) * transform.e
        lon, _ = to_ll.transform(xs, np.full(w, y))
        j = int(np.searchsorted(lon, line_lon))
        if j < 1 or j >= w:
            continue
        a, b = j - 1, j
        if cls[r, a] == 0 or cls[r, b] == 0:
            continue
        pa, pb = probs[:, r, a], probs[:, r, b]
        tv.append(0.5 * np.abs(pa - pb).sum())
        ch.append(cls[r, a] != cls[r, b])
    return np.array(tv), np.array(ch, float)


def score(name: str, boundary: float, mode: str) -> list[dict]:
    stem = MAPS / mode / f"{name}_2024_raw"
    with rasterio.open(f"{stem}.tif") as d:
        cls, transform, crs = d.read(1), d.transform, d.crs
    with rasterio.open(f"{stem}_probs.tif") as d:
        probs = d.read().astype(np.float32) / 255.0
    rows = []
    for off in [0.0] + OFFSETS:
        tv, ch = crossings(probs, cls, transform, crs, boundary + off)
        if len(tv):
            rows.append({"city": name, "mode": mode, "offset": off, "rows": len(tv),
                         "tv": float(tv.mean()), "change": float(ch.mean())})
    return rows


def main() -> None:
    cities = pd.read_csv(OUT / "seam_cities.tsv", sep="\t", header=None, names=["name", "bbox", "boundary"])
    rows = []
    for c in cities.itertuples():
        for mode in ("cut", "blend"):
            if (MAPS / mode / f"{c.name}_2024_raw_probs.tif").exists():
                rows += score(c.name, float(c.boundary), mode)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seams_lines.csv", index=False)
    summ = []
    for (city, mode), g in df.groupby(["city", "mode"], sort=False):
        b, ctl = g[g.offset == 0].iloc[0], g[g.offset != 0]
        rec = {"city": city, "mode": mode, "rows": int(b.rows)}
        for m in ("tv", "change"):
            lo, med, hi = np.percentile(ctl[m], [10, 50, 90])
            rec |= {f"{m}_boundary": b[m], f"{m}_ctl_p10": lo, f"{m}_ctl_med": med, f"{m}_ctl_p90": hi,
                    f"{m}_ratio": b[m] / med if med > 0 else np.nan, f"{m}_inside": bool(lo <= b[m] <= hi) or b[m] < lo}
        summ.append(rec)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "seams.csv", index=False)
    blend = s[s["mode"] == "blend"]
    n_ok = int((blend.tv_inside & blend.change_inside).sum())
    L = ["# S3.1.1 — UTM-zone seams, with and without the cross-zone blend (2024 maps)", "",
         "`src/diagnostics/s31_zone_seams.py`. Per city, the 100 m cells either side of the zone-boundary "
         "meridian are compared row by row, and the same at 20 control meridians 0.02–0.20° either side. "
         "**Seam ratio** = boundary / median of the controls (1 = no seam). *inside* = the boundary value is at or "
         "below the controls' p90.", "",
         f"**Pre-registration: with the blend, the boundary is inside the control scatter on ≥ 5 cities. "
         f"Result: {n_ok} of {len(blend)} cities "
         f"({'PASS' if n_ok >= 5 else 'FAIL'}).**", "",
         "| city | rows | probability jump: cut → blend (ratio) | inside, blend | class change: cut → blend (ratio) | inside, blend |",
         "|---|---|---|---|---|---|"]
    for city in s.city.unique():
        c = s[(s.city == city) & (s["mode"] == "cut")]
        b = s[(s.city == city) & (s["mode"] == "blend")]
        if c.empty or b.empty:
            continue
        c, b = c.iloc[0], b.iloc[0]
        L.append(f"| {city} | {b.rows} | {c.tv_boundary:.3f} ({c.tv_ratio:.2f}) → {b.tv_boundary:.3f} ({b.tv_ratio:.2f}) | "
                 f"{'yes' if b.tv_inside else '**no**'} | {c.change_boundary:.3f} ({c.change_ratio:.2f}) → "
                 f"{b.change_boundary:.3f} ({b.change_ratio:.2f}) | {'yes' if b.change_inside else '**no**'} |")
    (OUT / "seams.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    figure(df)


def figure(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cities = list(dict.fromkeys(df.city))
    fig, axes = plt.subplots(1, len(cities), figsize=(2.6 * len(cities), 3.0), sharey=True, squeeze=False)
    for ax, city in zip(axes[0], cities):
        for mode, colour in (("cut", "#c0392b"), ("blend", "#2471a3")):
            g = df[(df.city == city) & (df["mode"] == mode)].sort_values("offset")
            ax.plot(g.offset, g.tv, "o-", ms=3, lw=1, color=colour, label=mode)
        ax.axvline(0, color="0.6", lw=0.8, ls=":")
        ax.set_title(city.replace("_", " "), fontsize=9)
        ax.set_xlabel("offset from zone boundary (°)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("mean probability jump\nbetween neighbouring cells", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "seams_profile.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
