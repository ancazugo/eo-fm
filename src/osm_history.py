"""OSM full history cut to the stage-1 label footprints (PLAN-multitemporal S2.1 prep).

The S2.1 stability rule reads OSM history only where labels exist: every So2Sat /
WUDAPT footprint of the label windows, plus 1.5 km of context (the rule's R4
completeness check looks at the surrounding 1 km cell). So the global full-history
planet (``history-YYMMDD.osm.pbf``, downloaded once, user decision 2026-10-28) is cut
into one history extract per **cluster** -- the footprints of AOIs whose padded
bounding boxes overlap, buffered and unioned in the cluster's own UTM zone -- and each
extract is then frozen into yearly snapshots at 1 January 2017-2025.

``osmium extract`` tests every object against every extract of a pass on one core and
keeps ~2 GB of id sets per extract, so 1,105 extracts straight off the planet would
take days. The cut is hierarchical instead: planet -> the union of all extents
(``labelled_areas.osh.pbf``, one polygon) -> ~24 regional files (k-means on the
cluster centroids) -> chunks of <= 40 clusters per regional file, run in parallel.

Then, for the S2.1 stability rule (``lcz_labels/change_mask.py``), each snapshot's
buildings, water, large land use and heritage areas are exported with their ids and
the tags the rules read, and the rule is run over every label unit of the windows.

Subcommands (osmium-tool lives in its own conda env, ``OSMIUM``)::

    python src/osm_history.py plan        # extents, regions, osmium configs; no OSM read
    python src/osm_history.py extract     # planet -> labelled areas -> regions -> clusters
    python src/osm_history.py snapshots   # osmium time-filter -> <cluster>/<year>.osm.pbf
    python src/osm_history.py features    # -> features/<cluster>/<year>.parquet (2017, 2025)
    python src/osm_history.py stability   # -> labels/stability.parquet, one row per label unit

Every step skips outputs that already exist, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
OSM_ROOT = DATA_DIR / "input/OSM/history"
FOOTPRINTS = DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows/footprints.parquet"
OSMIUM = "/maps/acz25/miniconda3/envs/osm-env/bin/osmium"
YEARS = range(2017, 2026)
STABILITY = DATA_DIR / "output/lcz_multitemporal/labels/stability.parquet"
# What the S2.1 rules read: areas only, with these tags (osmium export include_tags).
FEATURE_FILTER = ["a/building", "a/natural=water", "a/waterway=riverbank", "a/water",
                  "a/landuse=reservoir,basin,cemetery,industrial", "a/leisure=park",
                  "a/aeroway=aerodrome", "a/heritage", "a/historic", "a/boundary=protected_area"]
FEATURE_TAGS = ["building", "building:levels", "height", "start_date", "historic", "heritage",
                "natural", "water", "waterway", "landuse", "leisure", "aeroway", "boundary",
                "protect_class", "intermittent", "seasonal", "tidal"]


def clusters(fp: gpd.GeoDataFrame, bbox_pad: float) -> pd.Series:
    """Cluster id per AOI: AOIs whose ``bbox_pad``-padded bounding boxes overlap share one."""
    b = fp.groupby("aoi").geometry.agg(lambda g: g.total_bounds.tolist())
    boxes = shapely.box(*[[x[i] - bbox_pad if i < 2 else x[i] + bbox_pad for x in b] for i in range(4)])
    tree = shapely.STRtree(boxes)
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    a, c = tree.query(boxes, predicate="intersects")
    for i, j in zip(a, c):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(len(boxes))]
    ids = {r: k for k, r in enumerate(sorted(set(roots)))}
    return pd.Series([ids[r] for r in roots], index=b.index, name="cluster")


def plan(args) -> None:
    fp = gpd.read_parquet(FOOTPRINTS, columns=["aoi", "geometry"]).to_crs(4326)
    cl = clusters(fp, args.bbox_pad)
    fp = fp.merge(cl, left_on="aoi", right_index=True)
    out = args.root / "extracts"
    (out / "extents").mkdir(parents=True, exist_ok=True)
    rows = []
    for k, g in fp.groupby("cluster"):
        utm = g.estimate_utm_crs()
        geom = g.to_crs(utm).buffer(args.buffer_m).union_all().simplify(args.simplify_m)
        geom = gpd.GeoSeries([geom], crs=utm).to_crs(4326).iloc[0]
        name = f"c{k:04d}"
        (out / "extents" / f"{name}.geojson").write_text(json.dumps(
            {"type": "Feature", "properties": {"name": name}, "geometry": shapely.geometry.mapping(geom)}))
        rows.append({"cluster": name, "n_aoi": g.aoi.nunique(), "aois": ";".join(sorted(g.aoi.unique())),
                     "km2": gpd.GeoSeries([geom], crs=4326).to_crs(utm).area.iloc[0] / 1e6,
                     "n_vertices": shapely.get_num_coordinates(geom)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "clusters.csv", index=False)
    # regions: k-means on the centroids (unit vectors, so the antimeridian is not an edge)
    from sklearn.cluster import KMeans

    cent = [shapely.geometry.shape(json.loads((out / "extents" / f"{n}.geojson").read_text())["geometry"])
            .centroid for n in df.cluster]
    lon, lat = np.radians([c.x for c in cent]), np.radians([c.y for c in cent])
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    df["region"] = KMeans(args.regions, n_init=10, random_state=0).fit_predict(xyz)
    df.to_csv(out / "clusters.csv", index=False)
    (out / "regions").mkdir(exist_ok=True)
    extracts = []
    for r, g in df.groupby("region"):
        geom = shapely.union_all([shapely.geometry.shape(json.loads((out / "extents" / f"{n}.geojson").read_text())
                                                         ["geometry"]) for n in g.cluster])
        f = out / "regions" / f"r{r:02d}.geojson"
        f.write_text(json.dumps({"type": "Feature", "properties": {"name": f.stem},
                                 "geometry": shapely.geometry.mapping(geom)}))
        extracts.append({"output": f"r{r:02d}.osh.pbf", "polygon": {"file_name": str(f), "file_type": "geojson"}})
    (out / "regions.json").write_text(json.dumps({"directory": str(out / "regions"), "extracts": extracts}, indent=1))
    logger.info(f"{len(df):,} clusters over {fp.aoi.nunique():,} AOIs, {df.km2.sum():,.0f} km2, "
                f"{df.n_vertices.sum():,} vertices; {args.regions} regions of "
                f"{df.groupby('region').size().min()}-{df.groupby('region').size().max()} clusters")


def _osmium_extract(args_: list[str], src: Path) -> None:
    subprocess.run([OSMIUM, "extract", "--with-history", "-s", "complete_ways", *args_, "--overwrite",
                    "--fsync", str(src)], check=True)


def _extract_chunk(out: Path, region: int, names: list[str]) -> str:
    """Cut ``names`` from regional file ``region`` into a scratch dir, then move them into pbf/."""
    tmp = out / "tmp" / f"r{region:02d}_{names[0]}"
    tmp.mkdir(parents=True, exist_ok=True)
    cfg = tmp / "config.json"
    cfg.write_text(json.dumps({"directory": str(tmp), "extracts": [
        {"output": f"{n}.osh.pbf", "polygon": {"file_name": str(out / "extents" / f"{n}.geojson"),
                                                "file_type": "geojson"}} for n in names]}))
    _osmium_extract(["-c", str(cfg)], out / "regions" / f"r{region:02d}.osh.pbf")
    for n in names:
        (tmp / f"{n}.osh.pbf").rename(out / "pbf" / f"{n}.osh.pbf")
    cfg.unlink()
    tmp.rmdir()
    return f"r{region:02d}: {len(names)} clusters"


def extract(args) -> None:
    out = args.root / "extracts"
    (out / "pbf").mkdir(parents=True, exist_ok=True)
    clusters_ = pd.read_csv(out / "clusters.csv").cluster
    if all((out / "pbf" / f"{n}.osh.pbf").exists() for n in clusters_):
        # the planet and the intermediate cuts may be deleted once every cluster is cut
        logger.info(f"all {len(clusters_):,} cluster extracts exist; nothing to cut")
        return
    labelled = out / "labelled_areas.osh.pbf"
    if not labelled.exists():
        geoms = [shapely.geometry.shape(json.loads(f.read_text())["geometry"])
                 for f in sorted((out / "extents").glob("c*.geojson"))]
        union = out / "labelled_areas.geojson"
        union.write_text(json.dumps({"type": "Feature", "properties": {"name": "labelled_areas"},
                                     "geometry": shapely.geometry.mapping(shapely.union_all(geoms))}))
        part = out / "labelled_areas.part.osh.pbf"
        logger.info(f"{len(geoms):,} cluster extents -> {labelled.name} from {args.planet.name}")
        _osmium_extract(["-p", str(union), "-o", str(part)], args.planet)
        part.rename(labelled)
    done = out / "regions" / ".done"
    if not done.exists():
        logger.info(f"{labelled.name} -> regional files")
        _osmium_extract(["-c", str(out / "regions.json")], labelled)
        done.touch()
    df = pd.read_csv(out / "clusters.csv")
    df = df[~df.cluster.map(lambda n: (out / "pbf" / f"{n}.osh.pbf").exists())]
    jobs = [(r, list(g.cluster[i:i + args.chunk])) for r, g in df.groupby("region")
            for i in range(0, len(g), args.chunk)]
    logger.info(f"{len(df):,} clusters to cut in {len(jobs)} chunks, {args.workers} at a time")
    with ThreadPoolExecutor(args.workers) as ex:
        for msg in ex.map(lambda j: _extract_chunk(out, *j), jobs):
            logger.info(f"  {msg}")


def snapshots(args) -> None:
    pbf = args.root / "extracts" / "pbf"
    snap = args.root / "snapshots"
    jobs = []
    for f in sorted(pbf.glob("c*.osh.pbf")):
        name = f.name.split(".")[0]
        (snap / name).mkdir(parents=True, exist_ok=True)
        for y in YEARS:
            dst = snap / name / f"{y}.osm.pbf"
            if not dst.exists():
                jobs.append([OSMIUM, "time-filter", str(f), f"{y}-01-01T00:00:00Z", "-o", str(dst), "--overwrite"])
    logger.info(f"{len(jobs):,} snapshots to write")
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(lambda c: subprocess.run(c, capture_output=True, text=True), jobs)):
            if r.returncode:
                logger.error(f"{r.args[-3]}: {r.stderr.strip()[:300]}")
            if (i + 1) % 500 == 0:
                logger.info(f"  {i + 1:,} / {len(jobs):,}")


def _features_one(src: Path, dst: Path) -> str:
    """One snapshot -> GeoParquet of its rule features (EPSG:4326, ``osm_type``/``osm_id``)."""
    import pyogrio

    tmp = dst.parent / f".{dst.stem}.tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    flt, seq, cfg = tmp / "f.osm.pbf", tmp / "f.geojsonseq", tmp / "export.json"
    cfg.write_text(json.dumps({"attributes": {"type": True, "id": True}, "include_tags": FEATURE_TAGS}))
    subprocess.run([OSMIUM, "tags-filter", str(src), *FEATURE_FILTER, "-o", str(flt), "--overwrite"],
                   check=True, capture_output=True)
    subprocess.run([OSMIUM, "export", str(flt), "-c", str(cfg), "-f", "geojsonseq",
                    "--geometry-types=polygon", "-o", str(seq), "--overwrite"], check=True, capture_output=True)
    with open(seq, "rb") as fh:
        has_features = b"{" in fh.read(4096)      # a snapshot with none exports a bare newline
    if has_features:
        gdf = pyogrio.read_dataframe(seq).rename(columns={"@type": "osm_type", "@id": "osm_id"})
    else:
        gdf = gpd.GeoDataFrame({"osm_type": [], "osm_id": []}, geometry=[], crs=4326)
    gdf = gdf[[c for c in ["osm_type", "osm_id", *FEATURE_TAGS] if c in gdf] + ["geometry"]]
    gdf.to_parquet(dst.with_suffix(".part"))
    dst.with_suffix(".part").rename(dst)
    for f in (flt, seq, cfg):
        f.unlink()
    tmp.rmdir()
    return f"{dst.parent.name}/{dst.name}: {len(gdf):,}"


def features(args) -> None:
    snap, feat = args.root / "snapshots", args.root / "features"
    jobs = [(snap / c / f"{y}.osm.pbf", feat / c / f"{y}.parquet")
            for c in sorted(p.name for p in snap.glob("c*")) for y in args.years]
    jobs = [(s_, d) for s_, d in jobs if s_.exists() and not d.exists()]
    jobs.sort(key=lambda j: -j[0].stat().st_size)          # big clusters first
    logger.info(f"{len(jobs):,} snapshots to export, {args.workers} at a time")
    for _, d in jobs:
        d.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for i, msg in enumerate(ex.map(lambda j: _features_one(*j), jobs)):
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                logger.info(f"  {i + 1:,} / {len(jobs):,} ({msg})")


def _stability_one(job) -> pd.DataFrame:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lcz_labels.change_mask import osm_stability
    from lcz_labels.config import ChangeMaskParams

    cluster, units, root, params = job
    params = ChangeMaskParams(**params)
    utm = units.estimate_utm_crs()
    units = units.to_crs(utm)
    snap = [root / "features" / cluster / f"{y}.parquet" for y in (params.first_year, params.last_year)]
    first, last = ((gpd.read_parquet(snap[0]).to_crs(utm), gpd.read_parquet(snap[1]).to_crs(utm))
                   if all(f.exists() for f in snap) else (None, None))
    st = osm_stability(units, first, last, params)
    return pd.concat([units.drop(columns="geometry"), st, pd.Series(units.area.to_numpy(), index=units.index,
                                                                    name="area_m2")], axis=1)


def stability(args) -> None:
    """Run the S2.1 rules over every label unit of the windows (footprints.parquet)."""
    import sys
    from concurrent.futures import ProcessPoolExecutor

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lcz_labels.change_mask import year_bits
    from lcz_labels.config import ChangeMaskParams

    params = ChangeMaskParams(**({"r2_area_ratio": args.r2_ratio} if args.r2_ratio else {}))
    fp = gpd.read_parquet(FOOTPRINTS, columns=["source", "aoi", "year", "role", "split", "class", "pid",
                                               "label_key", "clipped_from", "window_id", "geometry"])
    fp = fp.rename(columns={"class": "cls", "year": "label_year"})
    first = params.first_year
    so2sat = year_bits([2017, 2018], first)     # D3: So2Sat labels describe 2017-18
    clip = fp.clipped_from.where(fp.clipped_from.between(first, params.last_year))
    own = np.left_shift(1, fp.label_year.to_numpy(int) - first)
    orig = np.where(clip.notna(), np.left_shift(1, clip.fillna(first).to_numpy(int) - first), 0)
    fp["source_years"] = np.where(fp.source == "so2sat", so2sat, own | orig)
    cl = pd.read_csv(args.root / "extracts" / "clusters.csv")
    aoi_cluster = {a: c for c, aois in zip(cl.cluster, cl.aois) for a in aois.split(";")}
    fp["cluster"] = fp.aoi.map(aoi_cluster)
    if fp.cluster.isna().any():
        logger.warning(f"{int(fp.cluster.isna().sum()):,} units in no cluster: source years only")
    fp["cluster"] = fp.cluster.fillna("none")
    sizes = {c: sum(f.stat().st_size for f in (args.root / "features" / c).glob("*.parquet"))
             for c in fp.cluster.unique() if (args.root / "features" / c).is_dir()}
    groups = sorted(fp.groupby("cluster"), key=lambda kv: -sizes.get(kv[0], 0))
    jobs = [(c, g, args.root, params.model_dump()) for c, g in groups]
    logger.info(f"{len(fp):,} units in {len(jobs):,} clusters, {args.workers} at a time")
    parts = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, df in enumerate(ex.map(_stability_one, jobs)):
            parts.append(df)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                logger.info(f"  {i + 1:,} / {len(jobs):,} clusters")
    out = pd.concat(parts).sort_index().rename_axis("fp_row").reset_index()   # row in footprints.parquet
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    fired = out.rule.isin(["R1", "R2", "R3"])
    logger.info(f"{args.out}: {len(out):,} units; " + ", ".join(
        f"{r or 'none'} {n:,}" for r, n in out.rule.value_counts().items()) + f"; extended {fired.mean():.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=OSM_ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--buffer-m", type=float, default=1500.0)
    p.add_argument("--simplify-m", type=float, default=100.0)
    p.add_argument("--bbox-pad", type=float, default=0.015, help="degrees; AOIs closer than this share a cluster")
    p.add_argument("--regions", type=int, default=24)
    e = sub.add_parser("extract")
    e.add_argument("--planet", type=Path, default=OSM_ROOT / "history-261019.osm.pbf")
    e.add_argument("--chunk", type=int, default=40, help="clusters per osmium pass (~2 GB of id sets each)")
    e.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("snapshots")
    s.add_argument("--workers", type=int, default=16)
    f = sub.add_parser("features")
    f.add_argument("--years", type=int, nargs="+", default=[2017, 2025])
    f.add_argument("--workers", type=int, default=16)
    st = sub.add_parser("stability")
    st.add_argument("--out", type=Path, default=STABILITY)
    st.add_argument("--r2-ratio", type=float, default=None, help="override r2_area_ratio (sweep)")
    st.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    {"plan": plan, "extract": extract, "snapshots": snapshots, "features": features,
     "stability": stability}[args.cmd](args)


if __name__ == "__main__":
    main()
