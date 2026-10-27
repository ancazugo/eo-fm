import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from score_wudapt_teacher import class_taus  # noqa: E402


def test_class_taus_per_class_and_fallback():
    rng = np.random.default_rng(0)
    y = np.r_[np.full(1000, 7), np.full(1000, 8), np.full(10, 1)]
    p = np.r_[rng.uniform(0, 0.2, 1000), rng.uniform(0.5, 1, 1000), rng.uniform(0, 1, 10)]
    tau, taus = class_taus(p, y, 0.1, "per_class", min_n=50)
    assert np.isclose(tau, np.quantile(p, 0.1))
    assert np.isclose(taus[7], np.quantile(p[y == 7], 0.1))
    assert np.isclose(taus[8], np.quantile(p[y == 8], 0.1))
    assert taus[1] == tau and taus[2] == tau          # too few / no val patches -> global
    # each class loses ~10% of its own val patches, not ~0% / ~20%
    for c in (7, 8):
        assert abs((p[y == c] < taus[c]).mean() - 0.1) < 0.01


def test_class_taus_global_mode():
    p = np.linspace(0, 1, 200)
    y = np.repeat(np.arange(1, 5), 50)
    tau, taus = class_taus(p, y, 0.1, "global", min_n=1)
    assert set(taus.values()) == {tau}
