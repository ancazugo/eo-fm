"""Offline tests for the stage-1 multi-source segmentation data path and scoring."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.multisource_seg import (  # noqa: E402
    CropDataset, EvalCrops, HierBatchSampler, LabelIndex, build_index, collate_crops, eroded_mask,
    lowest_class, place, window_paths,
)
from training.multisource import MultiSourceSegTask, dihedral, polygon_frame  # noqa: E402
from training.polygon_eval import confusion, kappa_from_cm, score_units  # noqa: E402


def _fake_windows(root: Path, labels: Path):
    """Two windows: a So2Sat one (one hard patch) and a WUDAPT one (two polygons, one set)."""
    rows = []
    rng = np.random.default_rng(0)
    for wid, src, aoi, year, (H, W) in [("s2s_a", "so2sat", "so2sat:A", 2018, (128, 160)),
                                         ("wud_b", "wudapt", "B__1", 2021, (100, 90))]:
        d = root / str(year)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{wid}.emb.npy", rng.integers(-100, 100, (H, W, 4), dtype=np.int8))
        sc = np.full((H, W), 0.5, np.float32)
        sc[:5] = np.nan                                     # nodata strip
        np.save(d / f"{wid}.scales.npy", sc)
        (d / f"{wid}.json").write_text("{}")
        bm = np.zeros((H, W), np.uint32)
        pid = np.zeros((H, W), np.int32)
        if src == "so2sat":
            bm[40:72, 50:82] = 1 << 7                       # LCZ 8
            pid[40:72, 50:82] = -5
        else:
            bm[20:60, 10:50] = 1 << 13                      # LCZ 14
            pid[20:60, 10:50] = 3
            bm[60:95, 50:85] = (1 << 1) | (1 << 2)          # set {2, 3}
            pid[60:95, 50:85] = 4
        ld = labels / str(year)
        ld.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ld / f"{wid}.labels.npz", bitmask=bm, weight=(bm > 0).astype(np.float16),
                            source=np.where(bm > 0, 1 if src == "so2sat" else 2, 0).astype(np.uint8), pid=pid)
        rows.append({"window_id": wid, "source": src, "aoi": aoi, "year": year, "zone": 31, "row0": 0,
                     "col0": 0, "height": H, "width": W, "split": "train"})
    return pd.DataFrame(rows)


@pytest.fixture
def index(tmp_path, monkeypatch):
    root, labels, out = tmp_path / "win", tmp_path / "labels", tmp_path / "idx"
    win = _fake_windows(root, labels)
    build_index("train", win, labels, out, pd.Series({3: 14, 4: 2}), workers=1)
    monkeypatch.setattr("datasets.multisource_seg.WINDOWS_ROOT", root)
    return LabelIndex(out, "train")


def test_eroded_mask_and_lowest_class():
    bm = np.zeros((6, 6), np.uint32)
    bm[1:5, 1:5] = 4
    er = eroded_mask(bm)
    assert er.sum() == 4 and er[2:4, 2:4].all()
    assert list(lowest_class(np.array([0, 1, 6, 1 << 16]))) == [0, 1, 2, 17]


def test_index_crop_matches_dense(index):
    z = np.load(Path(index.anchors_path).parents[2] / "labels/2021/wud_b.labels.npz")
    wi = int(np.flatnonzero(index.windows.window_id == "wud_b")[0])
    for r0, c0 in [(0, 0), (30, 40), (-10, -7), (80, 70)]:
        c = index.crop(wi, r0, c0, 32, 32)
        ref = np.zeros((32, 32), np.uint32)
        ra, ca = max(r0, 0), max(c0, 0)
        sub = z["bitmask"][ra:r0 + 32, ca:c0 + 32]
        ref[ra - r0:ra - r0 + sub.shape[0], ca - c0:ca - c0 + sub.shape[1]] = sub
        assert np.array_equal(c["bitmask"], ref)
    pol = index.polygons.set_index("pid")
    assert pol.loc[-5, "n_px"] == 32 * 32 and pol.loc[3, "n_px"] == 40 * 40


def test_anchors_classes_and_caps(index):
    a = pd.read_parquet(index.anchors_path)
    assert set(a[a.source == 1].pid) == {-5} and (a[a.source == 1].cls == 8).all()
    assert (a.groupby("pid").size() <= a.groupby("pid").source.first().map({1: 2, 2: 20})).all()
    assert set(a[a.pid == 4].cls) == {2}                    # the polygon's class, not the set
    assert set(a[a.pid == 3].cls) == {14}


@pytest.mark.parametrize("extent", [50, 200])
def test_place_keeps_anchor_and_window(extent):
    rng = np.random.default_rng(0)
    for anchor in range(extent):
        o = place(anchor, 64, extent, rng)
        assert o <= anchor < o + 64
        if extent >= 64:
            assert 0 <= o <= extent - 64


def test_sampler_and_crops(index):
    a = pd.read_parquet(index.anchors_path)
    ds = CropDataset(index, a, window_paths(index), {1: 48, 2: 32}, min_label_px=50)
    freq = np.ones(17)
    s = HierBatchSampler(a, pd.Series({"so2sat:A": 1000, "B__1": 3000}), freq, {1: 0.5, 2: 0.5},
                         0.4, 0.5, batch_size=4, n_batches=6, pid_cap=3, seed=0)
    batches = list(s)
    assert len(batches) == 6 and all(len(set(a.source.iloc[b])) == 1 for b in batches)
    used = pd.Series(a.pid.to_numpy()[np.concatenate(batches)]).value_counts()
    assert used.max() <= 3 or len(a.pid.unique()) * 3 < 24   # cap holds while it can
    out = collate_crops([ds[i] for i in batches[0]])
    assert out["x"].dtype == torch.int8 and out["valid"].dtype == torch.bool
    assert np.isfinite(out["s"].numpy()[out["valid"].numpy()]).all()
    assert (out["bitmask"].numpy()[out["valid"].numpy()] > 0).all()


def test_eval_crops_mask_and_set(index, tmp_path):
    items = index.polygons[index.polygons.pid > 0].reset_index(drop=True)
    ec = EvalCrops.cached(index, items, tmp_path / "ev", size=48, workers=2)
    assert EvalCrops.cached(index, items, tmp_path / "ev", size=48).dir == ec.dir      # reused
    i4 = int(np.flatnonzero(items.pid == 4)[0])
    assert ec.setmask[i4] == 6 and ec.mask[i4].sum() > 0
    counts = np.zeros((len(items), 17), int)
    counts[:, 2] = 5                                        # predicts LCZ 3 everywhere
    df = polygon_frame(items.assign(y=[14 if p == 3 else 2 for p in items.pid], aoi="B__1"), counts, ec.setmask)
    assert df.set_index("pid").loc[4, "set_ok"] and not df.set_index("pid").loc[3, "set_ok"]


def test_dihedral_inverse():
    t = torch.arange(2 * 3 * 4 * 4).view(2, 3, 4, 4)
    for k in range(8):
        assert torch.equal(dihedral(dihedral(t, k), k, inverse=True), t)


def test_task_loss_cost_term_zero_on_perfect_hard():
    model = torch.nn.Conv2d(4, 17, 1)
    task = MultiSourceSegTask(model, lr=1e-3, weight_decay=0, mean=np.zeros(4), std=np.ones(4),
                              class_weights=np.ones(17), cost_lambda=1.0, similarity=np.eye(17))
    logits = torch.full((1, 17, 4, 4), -50.0)
    logits[:, 2] = 50.0
    bm = torch.full((1, 4, 4), 1 << 2, dtype=torch.int32)
    loss = task.loss(logits, bm, torch.ones(1, 4, 4), torch.ones(1, 4, 4, dtype=torch.bool))
    assert loss.item() < 1e-6


def test_kappa_and_score_units():
    y = np.array([1, 1, 2, 2, 3, 3] * 5)
    assert kappa_from_cm(confusion(y, y)) == pytest.approx(1.0)
    df = pd.DataFrame({"aoi": np.repeat(["a", "b", "c"], 10), "y": y, "pred": y})
    df.loc[0, "pred"] = 0                                    # unscored
    m, cities = score_units(df, "t", min_city_n=5)
    assert m["t_n_unscored"] == 1 and m["t_kappa"] == pytest.approx(1.0)
    assert m["t_n_cities"] == 3 and m["t_city_kappa"] == pytest.approx(1.0)


def test_eval_crops_box_mask(index, tmp_path):
    wi = int(np.flatnonzero(index.windows.window_id == "s2s_a")[0])
    items = pd.DataFrame({"win": [wi], "pid": [-1], "r": [56], "c": [66],
                          "br0": [40], "br1": [72], "bc0": [50], "bc1": [82]})
    ec = EvalCrops.build(index, items, tmp_path / "box", size=48, erode=False, workers=1)
    assert ec.mask[0].sum() == 32 * 32 and ec.setmask[0] == 1 << 7


def test_seed_ensemble_matches_members_and_masks_nodata():
    from training.multisource import SeedEnsemble

    torch.manual_seed(0)
    ms = [torch.nn.Conv2d(4, 17, 1) for _ in range(2)]
    means, stds = [np.arange(4.0), np.ones(4)], [np.full(4, 2.0), np.full(4, 0.5)]
    ens = SeedEnsemble(ms, means, stds)
    x = torch.randn(2, 4, 5, 5)
    x[0, :, 0, 0] = float("nan")
    ref = 0
    for m, mu, sd in zip(ms, means, stds):
        z = (x - torch.tensor(mu, dtype=torch.float32).view(1, -1, 1, 1)) / torch.tensor(sd, dtype=torch.float32).view(1, -1, 1, 1)
        ref = ref + torch.softmax(m(torch.nan_to_num(z, nan=0.0)), 1)
    out = torch.softmax(ens(x), 1)
    assert torch.allclose(out, ref / 2, atol=1e-5) and torch.isfinite(out).all()


def test_raw_prep_marks_nodata_nan():
    task = MultiSourceSegTask(torch.nn.Identity(), lr=0, weight_decay=0, mean=np.zeros(3), std=np.ones(3),
                              class_weights=np.ones(17), normalise=False)
    x = torch.ones(1, 2, 2, 3, dtype=torch.int8)
    s = torch.tensor([[[0.5, float("nan")], [2.0, 1.0]]])
    out = task.prep(x, s)
    assert torch.isnan(out[0, :, 0, 1]).all() and out[0, 0, 1, 0] == 2.0


def test_sampler_anchor_weights_spread_a_unit_over_its_years():
    """One pid in 4 year-windows with w = 1/4 is drawn as often as a pid in one window."""
    a = pd.DataFrame({"pid": [1, 1, 1, 1, 2], "win": [0, 1, 2, 3, 4], "source": 2, "cls": 6, "aoi": "A",
                      "r": 0, "c": 0, "w": [0.25, 0.25, 0.25, 0.25, 1.0]})
    s = HierBatchSampler(a, pd.Series({"A": 1}), np.ones(17), {2: 1.0}, 0.4, 0.5, 100, 40, 10 ** 6, 0)
    draws = np.concatenate(list(s))
    pid = a.pid.to_numpy()[draws]
    assert abs((pid == 1).mean() - 0.5) < 0.05                 # unit mass kept, not 4x
    years = np.bincount(a.win.to_numpy()[draws][pid == 1], minlength=4)
    assert years.min() > 0.6 * years.mean()                    # spread over its years
