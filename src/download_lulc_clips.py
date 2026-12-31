"""Clip ESA WorldCover and Google Dynamic World to a city box, on one shared grid.

    python src/download_lulc_clips.py --city Nairobi \
        --bbox 36.683801,-1.442602,37.063133,-1.206025 --year 2021

Writes ``<out-dir>/<city>_worldcover_<year>.tif`` and
``<out-dir>/<city>_dynamicworld_<year>.tif``, both EPSG:4326 on WorldCover's own
1/12000-degree (~10 m) lattice, so the two land-cover legends can be drawn over
exactly the same cells (R/lulc_raster.R).

WorldCover is read straight from its public cloud-optimised GeoTIFFs; only the
window under the box is fetched. Dynamic World is the per-pixel MODE of the
``label`` band over the calendar year -- the usual way to turn its per-image
predictions into one annual map -- computed on Earth Engine and downloaded in
blocks, because a single request is capped at a few tens of MB. Dynamic World's
label 0 is water, so its nodata is 255, not 0.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin

from utils.constants import GEE_PROJECT_NAME

WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/{year}/map/"
                  "ESA_WorldCover_10m_{year}_v200_{tile}_Map.tif")
WORLDCOVER_YEARS = {2020: "v100", 2021: "v200"}
PIXEL_DEG = 1.0 / 12000.0          # WorldCover's lattice
DW_NODATA = 255
DW_BLOCK = 2000                    # px per side of one Earth Engine request


def worldcover_tiles(west, south, east, north):
    """Names of the 3x3-degree WorldCover tiles a box touches (SW-corner named)."""
    names = []
    for lat in range(math.floor(south / 3) * 3, math.ceil(north / 3) * 3, 3):
        for lon in range(math.floor(west / 3) * 3, math.ceil(east / 3) * 3, 3):
            ns = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            ew = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            names.append(ns + ew)
    return names


def grid_for(bbox):
    """Snap the box outward to the WorldCover lattice: (transform, width, height)."""
    west, south, east, north = bbox
    x0 = math.floor(west / PIXEL_DEG) * PIXEL_DEG
    y0 = math.ceil(north / PIXEL_DEG) * PIXEL_DEG
    width = math.ceil((east - x0) / PIXEL_DEG)
    height = math.ceil((y0 - south) / PIXEL_DEG)
    return from_origin(x0, y0, PIXEL_DEG, PIXEL_DEG), width, height


def write_tif(path, arr, transform, nodata):
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                   dtype="uint8", crs="EPSG:4326", transform=transform, nodata=nodata,
                   compress="deflate", tiled=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


def fetch_worldcover(bbox, year, out_path):
    if year not in WORLDCOVER_YEARS:
        raise SystemExit(f"WorldCover exists for {sorted(WORLDCOVER_YEARS)} only, not {year}.")
    transform, width, height = grid_for(bbox)
    west, north = transform.c, transform.f
    bounds = (west, north - height * PIXEL_DEG, west + width * PIXEL_DEG, north)
    urls = ["/vsicurl/" + WORLDCOVER_URL.format(year=year, tile=t).replace(
            "/v200/", f"/{WORLDCOVER_YEARS[year]}/") for t in worldcover_tiles(*bbox)]
    srcs = [rasterio.open(u) for u in urls]
    try:
        arr, tr = merge(srcs, bounds=bounds, res=PIXEL_DEG, nodata=0)
    finally:
        for s in srcs:
            s.close()
    write_tif(out_path, arr[0], tr, nodata=0)
    print(f"wrote {out_path} {arr.shape[2]}x{arr.shape[1]} from {len(urls)} tile(s)")


def fetch_dynamicworld(bbox, year, out_path):
    import ee  # slow to import on /maps; only pay for it when needed

    ee.Initialize(project=GEE_PROJECT_NAME)
    transform, width, height = grid_for(bbox)
    region = ee.Geometry.Rectangle(list(bbox), geodesic=False)
    image = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
             .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
             .filterBounds(region)
             .select("label")
             .mode()
             .unmask(DW_NODATA)
             .toUint8())

    out = np.full((height, width), DW_NODATA, dtype=np.uint8)
    for r0 in range(0, height, DW_BLOCK):
        for c0 in range(0, width, DW_BLOCK):
            h, w = min(DW_BLOCK, height - r0), min(DW_BLOCK, width - c0)
            x0 = transform.c + c0 * PIXEL_DEG
            y0 = transform.f - r0 * PIXEL_DEG
            url = image.getDownloadURL({
                "format": "GEO_TIFF", "crs": "EPSG:4326",
                "crs_transform": [PIXEL_DEG, 0, x0, 0, -PIXEL_DEG, y0],
                "dimensions": [w, h],
            })
            with urllib.request.urlopen(url, timeout=600) as resp:
                blob = resp.read()
            with rasterio.MemoryFile(io.BytesIO(blob)) as mem, mem.open() as src:
                out[r0:r0 + h, c0:c0 + w] = src.read(1)
            print(f"  block r{r0} c{c0} ({w}x{h}) done", flush=True)
    write_tif(out_path, out, transform, nodata=DW_NODATA)
    print(f"wrote {out_path} {width}x{height}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--city", required=True)
    ap.add_argument("--bbox", required=True, help="west,south,east,north in degrees")
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(os.environ.get("DATA_DIR", "data")) / "input" / "LULC_clips")
    ap.add_argument("--products", nargs="+", default=["worldcover", "dynamicworld"],
                    choices=["worldcover", "dynamicworld"])
    args = ap.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / args.city.lower()
    if "worldcover" in args.products:
        fetch_worldcover(bbox, args.year, f"{stem}_worldcover_{args.year}.tif")
    if "dynamicworld" in args.products:
        fetch_dynamicworld(bbox, args.year, f"{stem}_dynamicworld_{args.year}.tif")


if __name__ == "__main__":
    main()
