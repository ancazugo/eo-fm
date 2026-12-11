"""S3.5 change sample: reference reading (audit B3.4) and the stratified estimators."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("src", "src/diagnostics")]
import s35_change as sc  # noqa: E402


def row(**years):
    return pd.Series({str(y): years.get(f"y{y}", "NA") for y in range(2017, 2027)})


def test_reference_start_end_and_interval():
    r = sc.reference(row(y2018="D", y2019="D", y2020="D", y2021="8", y2022="8", y2025="8"))
    assert r["ref_kind"] == "expansion" and r["year_lo"] == 2020 and r["year_hi"] == 2021


def test_excursion_is_not_change():
    r = sc.reference(row(y2018="6", y2020="F", y2025="6"))
    assert r["ref_change"] == 0 and r["ref_kind"] == "none"


def test_interval_ignores_a_temporary_excursion_to_the_end_class():
    # seen as the end class once, back, then for good: the change is the final run
    r = sc.reference(row(y2018="D", y2019="8", y2020="D", y2023="8", y2025="8"))
    assert r["year_lo"] == 2020 and r["year_hi"] == 2023


def test_missing_2018_falls_back_to_2017_and_start_2017_option():
    assert sc.reference(row(y2017="D", y2025="8"))["ref_kind"] == "expansion"
    early = row(y2017="D", y2018="8", y2025="8")
    assert sc.reference(early)["ref_change"] == 0
    assert sc.reference(early, start_2017=True)["ref_kind"] == "expansion"


def test_cant_tell_with_one_year():
    assert sc.reference(row(y2021="6"))["cant_tell"]


def test_kind_rules():
    assert sc.kind(12, 3) == "expansion" and sc.kind(3, 16) == "clearing"
    assert sc.kind(17, 4) == "water" and sc.kind(3, 6) == "other" and sc.kind(4, 4) == "none"


def test_stratified_total_and_ratio_match_hand_values():
    df = pd.DataFrame({"stratum": ["a"] * 4 + ["b"] * 4})
    Nh = pd.Series({"a": 100, "b": 900})
    y = np.array([1, 1, 0, 0, 0, 0, 0, 1], float)
    T, se = sc.strat_total(df, y, Nh)
    assert np.isclose(T, 100 * 0.5 + 900 * 0.25)
    v = 100 ** 2 * (1 - 4 / 100) * np.var(y[:4], ddof=1) / 4 + 900 ** 2 * (1 - 4 / 900) * np.var(y[4:], ddof=1) / 4
    assert np.isclose(se, np.sqrt(v))
    x = np.ones(8)
    R, _ = sc.strat_ratio(df, y, x, Nh)
    assert np.isclose(R, T / 1000)


def test_allocation_floors_and_total():
    N = pd.Series({h: n for h, n in zip(sc.STRATA, [4e5, 4e4, 1e5, 6e4, 3e6, 2e6, 2.7e7, 3e7, 7e6])})
    n = sc.allocate(N)
    assert n.sum() == sc.N_TOTAL
    assert all(n[h] >= sc.MIN_CLAIMED for h in sc.CLAIMED) and (n >= sc.MIN_STRATUM).all()


def test_systematic_is_equal_probability():
    rng = np.random.default_rng(0)
    cum = np.cumsum([5, 1, 10, 4])
    hits = np.zeros(20)
    for _ in range(20000):
        np.add.at(hits, sc.systematic(cum, 4, rng), 1)
    assert np.allclose(hits / 20000, 4 / 20, atol=0.01)
