"""Task module for the stage-1 multi-source segmentation ladder (PLAN-multitemporal S1.3).

Plugs into ``training/loop.py::run_training_loop`` like ``LCZUNetModule``, but:

* batches carry raw int8 embeddings + scales (``datasets/multisource_seg.py``);
  dequantising and channel normalisation run here, on the GPU, and nodata pixels
  are zeroed after normalisation and never scored;
* the loss is ``marginalized_ce`` over 17-bit label sets with sqrt-inverse-frequency
  class weights and the per-pixel source x polygon weight (S1.3.3); optional
  adjacency smoothing (R5a, ``smoothing_eps``) or the expected-cost term (R5b,
  ``cost_lambda``: lambda * sum_c p_c (1 - S[y, c]), S = Bechtel 2020 similarity,
  max over the set for set labels);
* validation is polygon-level (``training/polygon_eval.py``) on preloaded val
  crops; the monitor is pooled val kappa_w (``val_keep`` restricts it to a subset,
  e.g. outside a held-out region).

``SeedEnsemble`` averages the softmax of several seed checkpoints, each behind its
own channel normalisation; a task built with ``normalise=False`` feeds it.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from lcz_train.losses import bitmask_to_target, marginalized_ce
from training.polygon_eval import score_units

N_LCZ = 17


def dihedral(t: torch.Tensor, k: int, inverse: bool = False) -> torch.Tensor:
    """One of the 8 dihedral transforms on the last two dims (k = rot90 count + 4 * flip)."""
    rot, flip = k % 4, k >= 4
    if not inverse:
        if flip:
            t = t.flip(-1)
        return torch.rot90(t, rot, dims=(-2, -1))
    t = torch.rot90(t, -rot, dims=(-2, -1))
    return t.flip(-1) if flip else t


class SeedEnsemble(nn.Module):
    """Mean softmax of seed models, returned as log-probabilities (so a softmax of the
    output is the mean). Input is dequantised ``(B,C,h,w)`` with NaN at nodata; each
    member sees it through its own channel stats, nodata zeroed, as in training.

    ``temperature`` divides the returned log-probabilities (a softmax of them is then
    the temperature-scaled mean). ``accepts_nan`` tells ``infer_roi`` to hand it raw
    dequantised tiles with NaN left in place."""

    accepts_nan = True

    def __init__(self, models: list[nn.Module], means: list, stds: list, temperature: float = 1.0):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.temperature = float(temperature)
        self.register_buffer("means", torch.stack([torch.as_tensor(m, dtype=torch.float32) for m in means]))
        self.register_buffer("stds", torch.stack([torch.as_tensor(s, dtype=torch.float32) for s in stds])
                             .clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nodata = torch.isnan(x[:, :1])
        p = 0
        for model, mean, std in zip(self.models, self.means, self.stds):
            z = (x - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
            p = p + torch.softmax(model(torch.where(nodata, torch.zeros_like(z), z)), 1)
        return torch.log((p / len(self.models)).clamp_min(1e-12)) / self.temperature


def load_member(run_dir: Path) -> tuple[dict, nn.Module, torch.Tensor, torch.Tensor]:
    """A finished ``train_multisource_seg.py`` run: (config, model, channel mean, channel std)."""
    import json

    from models import build_model

    cfg = json.loads((run_dir / "config.json").read_text())
    ck = torch.load(next(run_dir.glob("*-best.pt")), map_location="cpu")
    model = build_model(cfg["family"], cfg["preset"], in_channels=len(ck["channel_mean"]), num_classes=N_LCZ)
    model.load_state_dict(ck["model_state_dict"])
    return cfg, model, torch.as_tensor(ck["channel_mean"]), torch.as_tensor(ck["channel_std"])


def load_seed_ensemble(run_dirs: list[Path], temperature: float = 1.0) -> tuple[SeedEnsemble, dict]:
    """The ``SeedEnsemble`` of finished runs (all one family/preset) and the first run's config."""
    members = [load_member(Path(d)) for d in run_dirs]
    fams = {(m[0]["family"], m[0]["preset"]) for m in members}
    if len(fams) > 1:
        raise ValueError(f"seed runs mix architectures: {sorted(fams)}")
    ens = SeedEnsemble([m[1] for m in members], [m[2] for m in members], [m[3] for m in members], temperature)
    return ens.eval(), members[0][0]


class MultiSourceSegTask(nn.Module):
    monitor = "val_kappa_w"

    def __init__(self, model: nn.Module, *, lr: float, weight_decay: float, mean: np.ndarray,
                 std: np.ndarray, class_weights: np.ndarray, smoothing_eps: float = 0.0,
                 cost_lambda: float = 0.0, similarity: np.ndarray | None = None,
                 val_crops=None, val_items: pd.DataFrame | None = None, eval_batch: int = 64,
                 code_names: dict | None = None, val_keep: np.ndarray | None = None,
                 normalise: bool = True, consistency_lambda: float = 0.0):
        super().__init__()
        self.model = model
        self.normalise, self.val_keep = normalise, val_keep
        self.lr, self.weight_decay = lr, weight_decay
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))
        self.register_buffer("cw", torch.as_tensor(class_weights, dtype=torch.float32))
        sim = similarity if similarity is not None else np.eye(N_LCZ)
        self.register_buffer("sim", torch.as_tensor(sim, dtype=torch.float32))
        self.smoothing_eps, self.cost_lambda = smoothing_eps, cost_lambda
        self.consistency_lambda = consistency_lambda
        self.val_crops, self.val_items, self.eval_batch = val_crops, val_items, eval_batch
        self.code_names = code_names or {}
        self.history: list[dict] = []
        self.reset_train_metrics()
        self.reset_val_metrics()

    # ── input ────────────────────────────────────────────────────────────────

    def prep(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """``(B,h,w,C)`` int8 + ``(B,h,w)`` scales -> normalised ``(B,C,h,w)``; nodata = 0.

        With ``normalise=False``: dequantised only, nodata = NaN (``SeedEnsemble`` input)."""
        finite = torch.isfinite(s)
        xs = x.float() * torch.where(finite, s, torch.zeros_like(s)).unsqueeze(-1)
        if self.normalise:
            xs = (xs - self.mean) / self.std
        fill = torch.zeros_like(xs) if self.normalise else torch.full_like(xs, float("nan"))
        xs = torch.where(finite.unsqueeze(-1), xs, fill)
        return xs.permute(0, 3, 1, 2).contiguous()

    # ── train ────────────────────────────────────────────────────────────────

    def reset_train_metrics(self) -> None:
        self._loss_sum, self._n_batches, self._n_crops, self._n_rejected = 0.0, 0, 0, 0
        self._counts = {k: Counter() for k in ("src", "cls", "year", "region")}

    def loss(self, logits, bitmask, weight, valid):
        target = bitmask_to_target(bitmask).permute(0, 3, 1, 2)
        loss = marginalized_ce(logits, target, valid=valid, class_weights=self.cw,
                               smoothing_eps=self.smoothing_eps, conf=weight, gamma=1.0)
        if self.cost_lambda > 0:
            p = torch.softmax(logits, 1)
            # S_set[c] = max_{y in S} S[y, c]; target (B,17y,h,w) x sim (17y,17c)
            s_set = (target.unsqueeze(2).float() * self.sim.view(1, N_LCZ, N_LCZ, 1, 1)).amax(1)
            cost = (p * (1 - s_set)).sum(1)
            w = weight * valid
            loss = loss + self.cost_lambda * (cost * w).sum() / w.sum().clamp_min(1e-12)
        return loss

    def train_step(self, batch: dict, device: torch.device):
        self._n_rejected += int(batch.get("n_rejected", 0))
        if "x" not in batch:
            return None
        x = self.prep(batch["x"].to(device, non_blocking=True), batch["s"].to(device, non_blocking=True))
        bm = batch["bitmask"].to(device)
        w = batch["weight"].to(device)
        v = batch["valid"].to(device)
        # one random dihedral transform per sample, applied to input and labels alike
        pair = self.consistency_lambda > 0 and "x2" in batch
        if pair:
            x2 = self.prep(batch["x2"].to(device, non_blocking=True), batch["s2"].to(device, non_blocking=True))
            cons = batch["cons"].to(device)
        ks = torch.randint(0, 8, (x.shape[0],))
        for k in ks.unique().tolist():
            i = (ks == k).nonzero().squeeze(1).to(device)
            x[i] = dihedral(x[i], k)
            bm[i], w[i], v[i] = dihedral(bm[i], k), dihedral(w[i], k), dihedral(v[i], k)
            if pair:
                x2[i], cons[i] = dihedral(x2[i], k), dihedral(cons[i], k)
        logits = self.model(x)
        loss = self.loss(logits, bm, w, v)
        if pair and cons.any():
            # S2.3 R4b: symmetric KL between the two years' predictions on stable pixels (label-free)
            lp1, lp2 = torch.log_softmax(logits, 1), torch.log_softmax(self.model(x2), 1)
            skl = 0.5 * ((lp1.exp() * (lp1 - lp2)).sum(1) + (lp2.exp() * (lp2 - lp1)).sum(1))
            c = cons.float()
            loss = loss + self.consistency_lambda * (skl * c).sum() / c.sum()
        if not torch.isfinite(loss):
            return None
        self._loss_sum += loss.item()
        self._n_batches += 1
        meta = batch["meta"].numpy()
        self._n_crops += len(meta)
        for j, k in enumerate(("src", "cls", "year", "region")):
            self._counts[k].update(meta[:, j].tolist())
        return loss

    def compute_train_logs(self) -> dict:
        n = max(self._n_crops, 1)
        logs = {"train_loss": self._loss_sum / max(self._n_batches, 1),
                "train_crops": self._n_crops,
                "train_reject_rate": self._n_rejected / max(self._n_crops + self._n_rejected, 1)}
        for k, cnt in self._counts.items():
            names = self.code_names.get(k, {})
            for code, c in sorted(cnt.items()):
                logs[f"train_frac_{k}_{names.get(code, code)}"] = c / n
        self.history.append(logs)
        return logs

    # ── eval ─────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict_crops(self, crops, device, tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Per crop: (argmax pixel counts over its mask (n,17), mean softmax over its mask (n,17))."""
        n = len(crops.items)
        counts = np.zeros((n, N_LCZ), np.int64)
        meanp = np.zeros((n, N_LCZ), np.float32)
        for b in crops.batches(self.eval_batch):
            x = self.prep(b["x"].to(device), b["s"].to(device))
            ks = range(8) if tta else (0,)
            prob = sum(dihedral(torch.softmax(self.model(dihedral(x, k)), 1), k, inverse=True) for k in ks) / len(ks)
            m = b["mask"].to(device).unsqueeze(1).float()
            msum = m.sum((2, 3)).clamp_min(1)
            meanp[b["i"].numpy()] = ((prob * m).sum((2, 3)) / msum).cpu().numpy()
            onehot = torch.nn.functional.one_hot(prob.argmax(1), N_LCZ).permute(0, 3, 1, 2).float()
            counts[b["i"].numpy()] = (onehot * m).sum((2, 3)).long().cpu().numpy()
        return counts, meanp

    def reset_val_metrics(self) -> None:
        self._val_done = False

    def val_step(self, batch, device) -> None:
        # the whole val set is scored in compute_val_logs (it needs every polygon at once)
        self._device = device

    def compute_val_logs(self) -> dict:
        counts, _ = self.predict_crops(self.val_crops, self._device, tta=False)
        df = polygon_frame(self.val_items, counts, self.val_crops.setmask)
        if self.val_keep is not None:
            df = df[self.val_keep]
        m, _ = score_units(df, "val")
        return m


def polygon_frame(items: pd.DataFrame, counts: np.ndarray, setmask: np.ndarray) -> pd.DataFrame:
    """Majority-of-pixels prediction per polygon (0 when the polygon has no pixel in its crop)."""
    pred = np.where(counts.sum(1) > 0, counts.argmax(1) + 1, 0)
    set_ok = (np.asarray(setmask, np.int64) >> np.maximum(pred - 1, 0)) & 1
    return items.assign(pred=pred, set_ok=(set_ok > 0) & (pred > 0))


def patch_frame(items: pd.DataFrame, meanp: np.ndarray, counts: np.ndarray) -> pd.DataFrame:
    """Soft-mean prediction per So2Sat patch (0 when the patch has no pixel in its crop)."""
    pred = np.where(counts.sum(1) > 0, meanp.argmax(1) + 1, 0)
    return items.assign(pred=pred)
