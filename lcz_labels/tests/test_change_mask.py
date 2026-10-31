"""OSM-history stability rules (change_mask.osm_stability) on synthetic histories."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from lcz_labels.change_mask import osm_stability, year_bits
from lcz_labels.config import ChangeMaskParams

CRS = "EPSG:32637"
P = ChangeMaskParams()
ALL = (1 << 9) - 1
ZONE = box(0, 0, 300, 300)


def feats(*rows) -> gpd.GeoDataFrame:
    """``rows``: (geometry, osm_id, tags); osm_type is way."""
    recs = [{"osm_type": "way", "osm_id": i, **tags, "geometry": g} for g, i, tags in rows]
    df = pd.DataFrame(recs) if recs else pd.DataFrame({"osm_type": [], "osm_id": [], "geometry": []})
    return gpd.GeoDataFrame(df, geometry="geometry", crs=CRS)


def houses(n, x0=10, y0=10, size=20, start_id=1, **tags):
    """``n`` square buildings in a row-major grid inside ZONE."""
    return [(box(x0 + 40 * (k % 7), y0 + 40 * (k // 7), x0 + 40 * (k % 7) + size, y0 + 40 * (k // 7) + size),
             start_id + k, {"building": "yes", **tags}) for k in range(n)]


def zone(cls, label_year=2021, geom=ZONE):
    return gpd.GeoDataFrame({"cls": [cls], "label_year": [label_year]}, geometry=[geom], crs=CRS)


def run(z, first, last, params=P):
    return osm_stability(z, feats(*first) if first is not None else None,
                         feats(*last) if last is not None else None, params).iloc[0]


def test_no_evidence_keeps_the_source_year():
    r = run(zone(6), None, None)
    assert r.valid_years == year_bits([2021], 2017) and r.rule == ""


def test_old_fabric_propagates_within_the_height_guard():
    r = run(zone(6), houses(6), houses(6))
    assert r.rule == "R2" and r.height_guard
    assert r.valid_years == year_bits(range(2018, 2025), 2017)      # 2021 +- 3


def test_height_tag_history_lifts_the_guard():
    r = run(zone(6), houses(6, **{"building:levels": "2"}), houses(6, **{"building:levels": "2"}))
    assert r.rule == "R2" and not r.height_guard and r.valid_years == ALL


def test_changed_levels_keep_the_guard():
    r = run(zone(6), houses(6, **{"building:levels": "2"}), houses(6, **{"building:levels": "9"}))
    assert r.rule == "R2" and r.height_guard


def test_mapped_late_building_does_not_propagate():
    late = houses(6) + houses(2, x0=10, y0=200, size=35, start_id=100)
    r = run(zone(6), houses(6), late)
    assert r.rule != "R2" and r.valid_years == year_bits([2021], 2017)


def test_deleted_building_blocks_old_fabric():
    r = run(zone(8), houses(7), houses(6))
    assert r.n_deleted == 1 and r.rule != "R2"


def test_completeness_floor():
    r = run(zone(8), houses(4), houses(4))
    assert r.rule == "" and r.valid_years == year_bits([2021], 2017)


@pytest.mark.parametrize("tags,fires", [({"heritage": "2"}, True), ({}, False)])
def test_heritage_relaxes_the_area_ratio(tags, fires):
    # the zone's last-year area is ~1/0.92 of the first: between 0.90 and 0.95
    first = houses(6, **tags)
    last = houses(6, **tags) + [(box(260, 260, 280, 270.9), 99, {"building": "yes"})]
    p = P.model_copy(update={"r4_count_ratio": 0.0})
    r = run(zone(8), first, last, p)
    assert (r.rule == "R2") is fires


def test_incomplete_surroundings_abstain():
    nearby = houses(6)
    late_outside = [(box(400 + 30 * k, 400, 420 + 30 * k, 420), 500 + k, {"building": "yes"}) for k in range(10)]
    r = run(zone(8), nearby, nearby + late_outside)
    assert r.rule == "R4" and r.valid_years == year_bits([2021], 2017)


LAKE = box(-50, -50, 350, 350)


def test_water_propagates_with_erosion():
    r = run(zone(17), [(LAKE, 1, {"natural": "water"})], [(LAKE, 1, {"natural": "water"})])
    assert r.rule == "R1" and r.valid_years == ALL and r.erode_px == P.r1_erode_px


@pytest.mark.parametrize("tags", [
    {"natural": "water", "water": "reservoir", "start_date": "2016"},
    {"landuse": "reservoir", "start_date": "2018-03"},
    {"natural": "water", "intermittent": "yes"},
    {"natural": "water", "tidal": "yes"},
])
def test_new_reservoirs_and_ephemeral_water_do_not_propagate(tags):
    r = run(zone(17), [(LAKE, 1, tags)], [(LAKE, 1, tags)])
    assert r.rule == "" and r.valid_years == year_bits([2021], 2017)


def test_an_old_reservoir_is_water():
    tags = {"natural": "water", "water": "reservoir", "start_date": "1962"}
    assert run(zone(17), [(LAKE, 1, tags)], [(LAKE, 1, tags)]).rule == "R1"


def test_water_mapped_late_does_not_propagate():
    r = run(zone(17), [], [(LAKE, 1, {"natural": "water"})])
    assert r.rule == "" and r.water_cover0 == 0


def test_water_rule_needs_a_water_label():
    assert run(zone(14), [(LAKE, 1, {"natural": "water"})], [(LAKE, 1, {"natural": "water"})]).rule == ""


PARK = box(-200, -200, 400, 400)        # 36 ha


def test_stable_large_park_propagates():
    r = run(zone(11), [(PARK, 7, {"leisure": "park"})], [(PARK, 7, {"leisure": "park"})])
    assert r.rule == "R3" and r.lu_kind == "park" and r.valid_years == ALL


def test_small_or_reshaped_park_does_not():
    small = box(-10, -10, 310, 310)     # 10.2 ha: large enough, but it grows 6x by 2025
    tiny = box(-5, -5, 305, 305)        # 9.6 ha: below r3_min_ha
    assert run(zone(11), [(tiny, 7, {"leisure": "park"})], [(tiny, 7, {"leisure": "park"})]).rule == ""
    grown = box(-200, -200, 900, 400)
    r = run(zone(11), [(small, 7, {"leisure": "park"})], [(grown, 7, {"leisure": "park"})])
    assert r.rule == "" and r.lu_iou < P.r3_iou_min


def test_buildings_added_in_a_park_block_it():
    r = run(zone(11), [(PARK, 7, {"leisure": "park"})],
            [(PARK, 7, {"leisure": "park"}), (box(100, 100, 120, 120), 8, {"building": "yes"})])
    assert r.n_added == 1 and r.rule != "R3"


def test_source_years_are_always_kept():
    z = zone(6).assign(source_years=year_bits([2017, 2018], 2017))
    r = osm_stability(z, None, None, P).iloc[0]
    assert r.valid_years == year_bits([2017, 2018], 2017)


def test_r2_skips_sparse_and_industrial_classes():
    assert run(zone(9), houses(6), houses(6)).rule == ""
    assert run(zone(10), houses(6), houses(6)).rule == ""
    assert run(zone(8), houses(6), houses(6)).rule == "R2"


def test_industrial_land_use_does_not_propagate():
    r = run(zone(8), [(PARK, 7, {"landuse": "industrial"})], [(PARK, 7, {"landuse": "industrial"})])
    assert r.rule != "R3" and r.lu_kind == ""
