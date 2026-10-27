import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from lcz_wudapt.multitemporal import HardFilters, core_reduce, filter_polygons, metric_geometry, utm_epsg


def _square(lon, lat, side_m):
    """Axis-aligned ~side_m square at (lon, lat), in EPSG:4326."""
    dlat = side_m / 111_320.0
    dlon = side_m / (111_320.0 * np.cos(np.radians(lat)))
    return box(lon, lat, lon + dlon, lat + dlat)


def _frame(rows):
    df = pd.DataFrame(rows)
    df["iso"] = df["iso"].fillna("KEN") if "iso" in df else "KEN"
    df["oa"] = df["oa"].fillna(0.8) if "oa" in df else 0.8
    df["oau"] = np.nan
    for c in range(1, 18):
        df[f"f1_{c}"] = np.nan
    return gpd.GeoDataFrame(df, geometry="geometry", crs=4326)


def test_utm_epsg_hemispheres():
    assert list(utm_epsg(np.array([36.8, -0.1, 179.9]), np.array([-1.3, 51.5, 10]))) == [32737, 32630, 32660]


def test_metric_area_is_true_area_at_high_latitude():
    gdf = _frame([{"aoi": "a", "class": 2, "geometry": _square(10.0, 60.0, 300.0)},
                  {"aoi": "a", "class": 2, "geometry": _square(36.8, -1.3, 300.0)}])
    m = metric_geometry(gdf)
    np.testing.assert_allclose(m["area_km2_utm"], 0.09, rtol=0.02)
    np.testing.assert_allclose(m["shape_utm"], 4 / np.pi, rtol=0.02)


def test_filters_steps_and_pid_are_stable():
    gdf = _frame([
        {"aoi": "nairobi__1", "class": 2, "geometry": _square(36.8, -1.3, 300.0)},     # keep
        {"aoi": "nairobi__1", "class": 2, "geometry": _square(36.81, -1.3, 150.0)},    # 2.25 ha < 4 ha
        {"aoi": "nairobi__1", "class": 11, "geometry": _square(36.82, -1.3, 12_000.0)},  # 144 km2 > 100
        {"aoi": "nairobi__1", "class": 6, "oa": 0.3, "geometry": _square(36.83, -1.3, 300.0)},  # oa
        {"aoi": "tehran__9", "class": 6, "iso": "IRN", "geometry": _square(51.4, 35.7, 300.0)},  # quarantine
        {"aoi": "x", "class": 6, "geometry": box(36.84, -1.3, 36.87, -1.2999)},         # shape >= 3
    ])
    kept, att = filter_polygons(gdf)
    assert kept["pid"].tolist() == [0]
    assert kept["region"].iloc[0] != "Unknown"
    totals = att.groupby("step", sort=False).polygons.sum()
    assert totals.tolist() == [6, 4, 3, 2, 1]
    assert (np.diff(totals.to_numpy()) <= 0).all()


def test_core_reduce_only_large_polygons():
    gdf = _frame([{"aoi": "a", "class": 14, "geometry": _square(36.8, -1.3, 3000.0)},
                  {"aoi": "a", "class": 2, "geometry": _square(36.9, -1.3, 300.0)}])
    gdf = pd.concat([gdf, metric_geometry(gdf)], axis=1)
    cores = gpd.GeoDataFrame(geometry=core_reduce(gdf, HardFilters()), crs=4326)
    a = metric_geometry(cores)["area_km2_utm"].to_numpy()
    assert a[0] < np.pi * 0.35 ** 2 * 1.01 and a[0] > np.pi * 0.35 ** 2 * 0.95   # a full disc inside
    np.testing.assert_allclose(a[1], 0.09, rtol=0.02)                             # untouched
    assert cores.geometry.iloc[0].within(gdf.geometry.iloc[0].buffer(1e-9))
