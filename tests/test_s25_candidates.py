"""Offline tests for src/diagnostics/s25_candidates.py: the per-year sheet reader, the
stratified estimator and the GATE S2.5 choice rule (no maps needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("src", "src/diagnostics")]

import s25_candidates as c  # noqa: E402


def test_parse_lcz_codes():
    assert c.parse_lcz("6") == 6 and c.parse_lcz("LCZ 6") == 6 and c.parse_lcz("lcz_10") == 10
    assert c.parse_lcz("A") == 11 and c.parse_lcz("g") == 17 and c.parse_lcz("06") == 6
    for v in ("NA", "na", "", None, float("nan"), "?"):
        assert c.parse_lcz(v) is None


def test_year_columns_skip_imagery_and_change_year():
    cols = ["site_id", "lcz_2018", "2019", "LCZ2020", "2017", "2026", "imagery_years", "change_year", "notes",
            "2018-03/2025-06"]
    assert c.year_columns(cols) == {2017: "2017", 2018: "lcz_2018", 2019: "2019", 2020: "LCZ2020", 2026: "2026"}


def test_read_reference_per_year(tmp_path):
    f = tmp_path / "sheet.csv"
    pd.DataFrame({
        "site_id": ["a", "b", "c", "d"],
        "lcz_2018": ["D", "6", "NA", "8"],
        "lcz_2020": ["NA", "6", "3", "8"],
        "lcz_2022": ["9", "6", "NA", "NA"],
        "lcz_2025": ["9", "6", "NA", "10"],
    }).to_csv(f, index=False)
    ref, mode = c.read_reference(f)
    ref = ref.set_index("site_id")
    assert mode.startswith("per-year")
    assert ref.loc["a", "ref"] == 1 and ref.loc["a", "ref_from"] == "D" and ref.loc["a", "ref_to"] == "9"
    # D seen in 2018, 2020 not seen, 9 first seen 2022: the change is in (2018, 2022]
    assert (ref.loc["a", "year_lo"], ref.loc["a", "year_hi"]) == (2019, 2022)
    assert ref.loc["b", "ref"] == 0
    assert np.isnan(ref.loc["c", "ref"])                         # one observed year: can't tell
    assert ref.loc["d", "ref"] == 1 and (ref.loc["d", "year_lo"], ref.loc["d", "year_hi"]) == (2021, 2025)


def test_read_reference_window_2018_2025(tmp_path):
    """2017 stands in for a missing 2018; 2026 is after the maps; the verdict is kept apart."""
    f = tmp_path / "sheet.csv"
    pd.DataFrame({
        "site_id": ["e", "f", "g"], "verdict": ["changed", "changed", "same"],
        "2017": ["D", "9", "A"], "2018": ["N/A", "6", "A"], "2019": ["D", "6", "N/A"],
        "2025": ["9", "6", "A"], "2026": ["9", "F", "B"], "change_year": ["2024-03", "2026-01", ""],
    }).to_csv(f, index=False)
    ref, _ = c.read_reference(f)
    ref = ref.set_index("site_id")
    assert ref.loc["e", "ref"] == 1 and ref.loc["e", "ref_from"] == "D"           # 2017 D as the start
    assert (ref.loc["e", "year_lo"], ref.loc["e", "year_hi"]) == (2020, 2025)
    assert ref.loc["f", "ref"] == 0 and ref.loc["f", "visible"] == 1               # 9 -> 6 before 2018; F only in 2026
    assert ref.loc["e", "kind"] == "expansion"
    assert ref.loc["g", "ref"] == 0 and ref.loc["g", "visible"] == 0


def test_excursion_is_not_net_change(tmp_path):
    f = tmp_path / "sheet.csv"
    pd.DataFrame({"site_id": ["x"], "2018": ["F"], "2020": ["G"], "2025": ["F"]}).to_csv(f, index=False)
    ref, _ = c.read_reference(f)
    assert ref.ref.iloc[0] == 0 and ref.excursion.iloc[0] == 1


def test_change_kinds():
    assert c.change_kind(14, 9) == "expansion" and c.change_kind(6, 15) == "clearing"
    assert c.change_kind(17, 14) == "water" and c.change_kind(14, 16) == "natural-natural"
    assert c.change_kind(6, 3) == "built-built" and c.change_kind(6, 11) == "built-vegetated"


def test_read_reference_verdict_fallback(tmp_path):
    f = tmp_path / "sheet.csv"
    pd.DataFrame({"site_id": ["a", "b", "c"], "verdict": ["changed", "same", "cant_tell"],
                  "from_lcz": ["D", "", ""], "to_lcz": ["9", "", ""], "change_year": ["2021", "", ""],
                  "imagery_years": ["2018-03/2025-06", "", ""]}).to_csv(f, index=False)
    ref, mode = c.read_reference(f)
    ref = ref.set_index("site_id")
    assert mode == "verdict column"
    assert ref.loc["a", "ref"] == 1 and ref.loc["a", "year_lo"] == 2021
    assert ref.loc["b", "ref"] == 0 and np.isnan(ref.loc["c", "ref"])


def test_estimate_recovers_known_totals():
    # stratum X (mapped change): 100 cells, 3 of 4 sites real; stratum Y (stable): 1000 cells, 1 of 4 real
    lab = pd.DataFrame({"stratum": ["X"] * 4 + ["Y"] * 4, "ref": [1, 1, 1, 0, 1, 0, 0, 0],
                        "map_changed": [1, 1, 1, 1, 0, 0, 0, 0], "w": [25.0] * 4 + [250.0] * 4})
    cells = pd.Series({"X": 100, "Y": 1000})
    e = c.estimate(lab, cells)
    assert e["map_change_ha"] == pytest.approx(100)
    assert e["real_change_ha"] == pytest.approx(75 + 250)
    assert e["users_acc"] == pytest.approx(0.75)
    assert e["producers_acc"] == pytest.approx(75 / 325)


def test_choose_prefers_the_higher_bar_on_a_tie_and_respects_false_change():
    t = pd.DataFrame([
        {"candidate": "current", "population": "representative", "users_acc": 0.70, "users_hi": 0.85, "stable_false": 0.004},
        {"candidate": "bar 1", "population": "representative", "users_acc": 0.90, "users_hi": 0.95, "stable_false": 0.02},
        {"candidate": "bar 2", "population": "representative", "users_acc": 0.72, "users_hi": 0.84, "stable_false": 0.003},
        {"candidate": "bar 3", "population": "representative", "users_acc": 0.55, "users_hi": 0.65, "stable_false": 0.0},
    ])
    pick, _ = c.choose(t)
    assert pick == "bar 2"            # bar 1 fails the 1% false-change cap; current ties bar 2; bar 3 is out
