# RESULTS

Running log of every result. Two tracks write here:

- **The benchmark track** (Phases 0–2 below): produced by `PLAN.md` (Phases 0–1),
  `PLAN-V2.md` (Phase 1.5), `PLAN-V3.md` (Phase 1.75 onward) and
  `PLAN-v3-phase2-revA.md`, which replaced `PLAN-V3.md`'s Phase 2 section in full.
  Those six plan files were consolidated on 2026-11-27 into
  `docs/benchmark_backlog.md`, which keeps their phase and task numbers; their
  original text is in git (`git show c3213de:PLAN-V3.md`). The track is paused.
- **The map track** (the `PLAN-multitemporal` sections at the end): summaries of
  the gate reports in `docs/multitemporal_stage{1,2,3}_gates.md`.

Diagnostics get a section per task; training runs get one table row each (phase,
run name, W&B id, embedding, split, model, seed, OA, macro-F1, kappa, and the one
factor that changed).

**Naming.** `tesserav1.1_global` below is the `/tessera/v1.1` "cambridge" archive. Its
registry key was renamed to `tesserav1.1_cambridge` on 2026-11-27 (commit `0c1dc3f`); the
old name still resolves as an alias and is left as written in this log. It is not the
complete global v1.1 run, which is `tesserav1.1_dclimate`.

From `PLAN-V3.md` onward the benchmark scope is three families only —
`tesserav1.1_global`, `alpha_earth_coop`, `seamless`. Rows above that point may
name others; see Task 1.75.0.

---

## Phase 0 — Diagnostics (measure only)

Both scripts are measure-only: nothing under `src/training/`, `src/models/` or
`src/datasets/` was touched, and `git status` after the runs shows only new files.

Reproduce:

```bash
python src/diagnostics/embedding_stats.py --n-sample 5000 --seed 0
python src/diagnostics/embedding_stats.py --families tesserav1.1 --n-sample 5000 --seed 0 \
    --output-md diagnostics/embedding_stats_tesserav11_51city.md
python src/diagnostics/verify_alphaearth_dequant.py --n-sample 5000 --seed 0 \
    --gee-dir ${DATA_DIR}/input/Google/AlphaEarth/2017 --gee-n 200
```

Artefacts: `diagnostics/embedding_stats.json`, `diagnostics/alphaearth_dequant.json`
(+ the `.md` fragments reproduced below). Both runs were executed twice and produced
identical numbers.

### Task 0.1 — Embedding scale audit

Cultural-split **training** set (the original So2Sat `training/` dir *is* the culture-10
train set: 352,366 patches), 5000 patches sampled **paired** across families (intersection
342,297; seed 0). Measured after the exact training-path transform — `np.nan_to_num` →
the `utils.runtime.resolve_dequantize` function → bilinear resize to 32×32 — verified
bit-identical to `datasets.so2sat.PatchDataset.__getitem__` on sample patches.

| family | C | per-channel std (median) | std min | std max | L2 norm p1 / p50 / p99 | frac zero (raw) | frac NaN (raw) | all-zero px | **`0.05 / median_std`** |
|---|---|---|---|---|---|---|---|---|---|
| `alpha_earth_coop` | 64 | **0.1054** | 0.0735 | 0.1493 | 0.986 / 0.998 / 1.003 | 0.01% | 0.00% | 0.00% | **0.474** |
| `tesserav1.1_global` | 128 | **1.1408** | 0.7217 | 1.7900 | 7.979 / 15.126 / 36.132 | 0.89% | 0.00% | 0.00% | **0.044** |
| `seamless` | 72 | **0.5260** | 0.4192 | 0.7486 | 3.767 / 4.987 / 6.621 | 0.02% | 0.00% | 0.00% | **0.095** |
| `sentinel1` | 8 | **0.5909** | 0.1767 | 7.0227 | 0.052 / 0.341 / 3.366 | 1.03% | 0.00% | 0.00% | **0.085** |
| `sentinel2` | 10 | **0.0816** | 0.0408 | 0.0988 | 0.102 / 0.470 / 1.165 | 0.00% | 0.00% | 0.00% | **0.613** |
| `tesserav1.1` (51-city subset) | 128 | **0.7975** | 0.4203 | 1.5295 | 6.490 / 12.553 / 22.586 | 0.92% | 0.00% | 0.00% | **0.063** |

Median vs RMS per-channel std (the RMS is the scale-free summary; the median is what
the ratio above uses):

| family | median std | RMS std | std p10 | std p90 | ratio (median) | ratio (RMS) |
|---|---|---|---|---|---|---|
| `alpha_earth_coop` | 0.1054 | 0.1104 | 0.0904 | 0.1329 | 0.474 | 0.453 |
| `tesserav1.1_global` | 1.1408 | 1.1726 | 0.8903 | 1.4090 | 0.044 | 0.043 |
| `seamless` | 0.5260 | 0.5484 | 0.4690 | 0.6340 | 0.095 | 0.091 |
| `sentinel1` | 0.5909 | 2.6468 | 0.1774 | 3.6113 | 0.085 | 0.019 |
| `sentinel2` | 0.0816 | 0.0782 | 0.0480 | 0.0982 | 0.613 | 0.640 |

Tail / asymmetry (per-channel, pooled across channels):

| family | mean of per-channel means | median \|skew\| | max \|skew\| | min p0.1 | max p99.9 |
|---|---|---|---|---|---|
| `alpha_earth_coop` | −0.0061 | 0.28 | 0.82 | −0.4746 | 0.4453 |
| `tesserav1.1_global` | −0.1542 | 0.46 | 1.42 | −9.206 | 10.54 |
| `seamless` | +0.0300 | 0.39 | 1.69 | −1 | 1 |
| `sentinel1` | +0.0403 | **282.65** | **1138.44** | −3.313 | 18.55 |
| `sentinel2` | +0.1438 | 1.53 | 2.92 | 0.0006 | 0.6292 |
| `tesserav1.1` (51-city) | −0.0242 | 0.47 | 1.73 | −6.91 | 6.93 |

**Effective noise ratio — PLAN.md's expected finding is CONFIRMED, and larger than
expected.** `augment_images` adds `N(0, 0.05)` in absolute units to unnormalized inputs,
so the relative perturbation spans **14×** across families (0.044 for Tessera up to 0.613
for Sentinel-2) and **10.8×** between the two headline embeddings:

- Tessera v1.1 global sees noise at **4.4%** of a channel std — barely an augmentation.
- AlphaEarth coop sees **47.4%** — a very strong corruption.
- ESD/seamless sees **9.5%**; Sentinel-2 sees **61.3%**.

The predicted magnitudes hold: AlphaEarth ≈ 0.125 (measured 0.105 median / 0.110 RMS —
slightly under 1/√64 because the per-channel means are not zero), ESD ≈ 0.5 (measured
0.526). Tessera is the outlier at 1.14, an order of magnitude above AlphaEarth.
**The cross-family comparison is confounded as suspected**, and in the direction that
flatters Tessera: the family that currently wins is the one receiving the least
effective augmentation noise.

`tesserav1.1` (51-city) and `tesserav1.1_global` differ in scale (0.80 vs 1.14 median
std), so they are not interchangeable for any normalization-sensitive result.

#### Sentinel-1 per-band detail (input to Task 3.4b)

| band | mean | std | skew | p0.1 | p99.9 |
|---|---|---|---|---|---|
| 1 | −0.0000 | 0.1777 | −5.83 | −1.0480 | 1.0417 |
| 2 | −0.0001 | 0.1767 | −1.05 | −1.0341 | 1.0543 |
| 3 | +0.0006 | 0.4712 | −1.34 | −3.0799 | 3.2219 |
| 4 | +0.0000 | 0.4746 | −0.97 | −3.3125 | 3.1484 |
| 5 | +0.0451 | 1.0475 | **1138.44** | 0.0008 | 1.5732 |
| 6 | +0.2749 | **7.0227** | **559.46** | 0.0020 | **18.5514** |
| 7 | +0.0012 | 2.1493 | **777.82** | −1.2458 | 1.2232 |
| 8 | +0.0009 | 0.7071 | **797.20** | −0.7490 | 0.7207 |

Bands 1–4 (the real/imaginary components) are near-symmetric and well behaved; bands 5–8
are extraordinarily heavy-tailed (skew 560–1138, band 6 std 7.02 against a p99.9 of 18.6).
Naive z-scoring will be dominated by a handful of extreme pixels — this is the concrete
justification for `--clip-percentile` in Task 3.4b, and the ablation should be expected
to matter a great deal on S1 and very little on S2 (skew 0.3–2.9).

### Task 0.2 — AlphaEarth coop dequantization verification

5000 training patches. AlphaEarth embeddings are unit-norm 64-d vectors, so the correct
decoding is the one whose per-pixel L2 norm concentrates at 1.0.

| candidate decoding | L2 norm mean | std | p1 | p50 | p99 | within 1% of 1.0 |
|---|---|---|---|---|---|---|
| `((v/127.5)**2)*sign(v)` — **current** | 1.0292 | 0.4524 | 0.9955 | **1.0001** | 1.0051 | **99.59%** |
| `v/127.5` | 2.5556 | 0.3543 | 2.4419 | 2.5339 | 2.6230 | 0.00% |
| `sign(v)*(\|v\|/127.5)` + L2 renorm | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 100.00% † |

† Candidate 3 forces norm 1.0 by construction, so it carries no evidence; the
discriminating comparison is candidate 1 against candidate 2.

Pearson r between decodings over all values: current vs linear **0.9305**,
current vs linear+renorm 0.8836, linear vs linear+renorm 0.9905.

#### GEE float32 cross-check (200 patches, 615-tile pool)

The GEE reference tiles are themselves unit-norm — per-pixel L2 norm mean 1.00009,
std 0.0020, **100%** within 1% of 1.0 — which independently confirms the premise.

| candidate | per-channel r (median) | r (min) | RMSE | pixelwise r |
|---|---|---|---|---|
| `((v/127.5)**2)*sign(v)` — **current** | **0.9990** | 0.9959 | **0.0042** | n/a |
| `v/127.5` | 0.9716 | 0.9319 | 0.1829 | n/a |
| `sign(v)*(\|v\|/127.5)` + L2 renorm | 0.9719 | 0.9341 | 0.0266 | n/a |

Compared on per-channel patch means over 200 patches (13 more had no GEE coverage).
The coop and GEE products sit on different pixel grids — the crops came out a different
shape in 200/200 cases — so a per-pixel r is not available; the per-channel comparison is
alignment-tolerant and is the appropriate statistic.

**Verdict: the current decoding is CORRECT.** Both the internal norm test and the external
GEE cross-check agree, so **Task 1.1 is a no-op** — no fix, no re-extraction, no legacy
alias needed. The distortion estimate GATE 0 asks for is moot, but for the record the
plain-linear alternative correlates with the current decoding at r = 0.93, i.e. had the
current decoding been wrong the embeddings would have been substantially distorted.

### Incidental findings

**1. AlphaEarth coop carries an undocumented nodata sentinel that `nan_to_num` does not
catch.** The value −128 occurs *only* as an all-64-channel pixel — never in a single
channel alone (verified over 1000 patches: 7,676 pixels with any −128, all 7,676 with all
64 channels at −128, and exactly that set fails the norm test). There are no NaNs at all.
Under the current decoding each such pixel becomes 64 channels of −1.00786, i.e. an L2
norm of **8.0629** rather than 1.0 — an 8× magnitude spike fed straight into training.

- 0.41% of pixels in the 5000-patch sample (0.68% in the 1000-patch sample), concentrated
  in ~0.8% of patches.
- This is the entire explanation for the current decoding's L2 mean of 1.0292 and std of
  0.4524 despite p1…p99 sitting at 1.0.
- **Bearing on Task 1.5:** `--nodata-mode mask` must treat all-channel −128 as invalid for
  `alpha_earth_coop`, not just NaN. PLAN.md assumed the `.npy` files carry no explicit
  nodata value; for this family they do, it is simply not NaN. Post-Task-1.2 these pixels
  would otherwise normalize to roughly −10 σ.

**2. `datasets.tiles.open_tile` cannot open any `.zarr` tile.** It tests `path.is_dir()`
and routes to the Tessera-global NPY reader *before* testing `path.suffix == ".zarr"` —
but a zarr store **is** a directory, so every `.zarr` tile raises "NPY files not found"
and the `.zarr` branch below is unreachable. This breaks the `alpha_earth` (GEE) and
`tessera` families end-to-end (extraction and `infer_roi`); it goes unnoticed because all
current work uses `alpha_earth_coop` / `tesserav1.1_global`. Phase 0 forbids editing
`src/datasets/`, so `verify_alphaearth_dequant.py` works around it with a local
`open_gee_zarr()` and the bug is reported here — the one-line reordering belongs in
Phase 1.

**3. Sentinel-1/2 layout (early answer to Task 3.4a).** The raw patches sit **directly**
under each split dir — `{split}/sentinel1/sen1_patch_{id}.tif` and
`{split}/sentinel2/sen2_patch_{id}.tif` — with no `{output_name}/{year}` nesting, unlike
the embedding `.npy` files. S1 (8 bands) and S2 (10 bands) are **separate files**, both
32×32 at 10 m in the patch's local UTM zone, `float64`, and **no nodata value is set** in
the profile (`nodata=None`), nor are there any NaNs — checked on 15 sampled patches per
modality in each of the three splits, consistent throughout.
Counts match the embeddings exactly (352,366 / 24,119 / 24,188), and the
`{id}` field is the same `patch_id`, so pairing by id is safe. Task 3.4a's
`build_patch_index` generalization therefore needs both a configurable extension **and** a
configurable filename prefix, and Task 3.4a's plan to "read the nodata value from the
raster profile" will find nothing to read — the validity mask for S1/S2 must come from
somewhere else.

### GATE 0 status

Reached; Phase 1 followed (see below).

---

## Phase 1 — Correctness fixes

Branch `fix/p1-correctness`, one commit per task, amendments A1–A9 applied.
`pytest` = 22 passed (`tests/test_tiles_open.py`, `test_nodata_masking.py`,
`test_channel_stats.py`, plus the two existing offline suites).

### Follow-up measurements requested at GATE 0

**A4 — is Tessera's zero an all-channel sentinel?** Yes, but a small one, and a
per-channel test would be catastrophic (2000 patches per family):

| family | values == 0 | pixels with **all** C channels 0 | pixels with ≥1 zero channel | patches affected |
|---|---|---|---|---|
| `tesserav1.1_global` | 0.878% | **0.116%** | 61.0% | 74 / 2000 |
| `tesserav1.1` | 0.926% | **0.146%** | 58.0% | 89 / 2000 |
| `tesserav2` | 2.301% | **0.053%** | 94.0% | 33 / 2000 |

The zeros-per-pixel histogram decays smoothly (0→1→2→3… channels zero), i.e.
int8 quantization; but at a ~0.9% independent per-channel rate P(all 128 zero)
≈ 0, so the all-zero pixels are a separate nodata population. `seamless` has
0.0000% all-zero pixels. Predicate adopted: **all channels equal the sentinel**,
tested on the array as stored.

**A3/A5 premise — the sentinel's contribution, and where it applies.** Masked vs
unmasked per-channel std, 3000 patches, **native grid**:

| family | invalid | median std unmasked | masked | std inflation | variance share |
|---|---|---|---|---|---|
| `alpha_earth_coop` | 0.433% | 0.1244 | 0.1057 | **+17.8%** | **27.9%** |
| `tesserav1.1_global` | 0.117% | 1.1642 | 1.1646 | −0.0% | ~0% |
| `seamless` | 0.000% | 0.5583 | 0.5583 | 0.0% | 0% |

So A3's reasoning holds in direction but the magnitude is **28% of variance /
18% of std**, not 37%/26% — and it applies to AlphaEarth *only*. Tessera's
sentinel value is 0, which sits at the channel mean, so masking it moves σ not
at all. Reordering 1.5 before 1.2 remains the right dependency.

**A9 — are the Sentinel-1 extremes corruption or a real tail?** A real tail
(5000 patches):

| band | min | max | p99.9 | > 10×p99.9 | patches hit | inf | NaN | % negative |
|---|---|---|---|---|---|---|---|---|
| 1 | −34.15 | 30.17 | 1.297 | 0.0006% | 5 | 0 | 0 | 48.5% |
| 2 | −29.95 | 21.23 | 1.304 | 0.0000% | 6 | 0 | 0 | 48.6% |
| 3 | −68.09 | 103.1 | 4.062 | 0.0000% | 10 | 0 | 0 | 49.2% |
| 4 | −89.46 | 83.92 | 3.971 | 0.0003% | 8 | 0 | 0 | 49.3% |
| 5 | 3.73e−05 | 857.1 | 1.422 | 0.0031% | 74 | 0 | 0 | **0.0%** |
| 6 | 1.60e−04 | **7012** | 15.04 | 0.0103% | 114 | 0 | 0 | **0.0%** |
| 7 | −2168 | 224 | 1.816 | 0.0041% | 101 | 0 | 0 | 49.5% |
| 8 | −179 | 1128 | 1.114 | 0.0053% | 105 | 0 | 0 | 49.0% |

No infinities, no NaNs. The extremes spread over **199/5000 patches (4.0%)** and
the top-10 patch maxima decay smoothly (band 6: 7012, 3130, 2349, 2259, 2180,
2180, 1927, …) rather than showing an isolated corrupt value. **Keep percentile
clipping for Task 3.4b; do not switch to dropping bad pixels.** Bands 5–6 are
strictly positive (intensity-like), so a per-band log transform is applicable to
those two even though it is not to the signed bands — worth a fourth variant.

### Invalid-pixel fraction per family (Task 1.5, n=5000)

| family | invalid pixels | patches containing ≥1 |
|---|---|---|
| `alpha_earth_coop` | 0.4120% | 0.46% |
| `tesserav1.1_global` | 0.1261% | 4.04% |
| `tesserav1.1` | 0.1376% | 4.10% |
| `tesserav2` | 0.0722% | 1.84% |
| `seamless` | 0.0000% | 0.00% |
| `sentinel1` | 0.0000% | 0.00% |
| `sentinel2` | 0.0000% | 0.00% |

The two nodata populations have opposite shapes: AlphaEarth's is concentrated
(few patches, heavily affected), Tessera's is diffuse (4% of patches, lightly).

### Corrected channel statistics (Task 1.2 / A5, n=20000, masked, post-resize)

| family | Phase 0 median std | corrected | Δ | Phase 0 `0.05/std` | corrected |
|---|---|---|---|---|---|
| `alpha_earth_coop` | 0.1054 | 0.1049 | −0.5% | 0.474 | **0.477** |
| `tesserav1.1_global` | 1.1408 | 1.1324 | −0.7% | 0.044 | **0.044** |
| `seamless` | 0.5260 | 0.5468 | +4.0% | 0.095 | **0.091** |
| `tesserav1.1` | 0.7975 | 0.7946 | −0.4% | 0.063 | **0.063** |
| `tesserav2` | — | 0.3724 | n/a | — | **0.134** |

**The corrections are small and the Phase 0 conclusion is unchanged**: the
effective noise ratio still spans ~14× across families.

> **Correction (Task 1.5.0).** This section originally attributed the small
> corrections to bilinear resize diluting an isolated sentinel pixel. That is
> **wrong** — the resize changes the sentinel's variance share by 0.18 pp, not
> 27 pp. The real reason is reason 2 below, which turns out to explain the
> AlphaEarth row as well: Phase 0's paired sample is essentially sentinel-free.
> See "Task 1.5.0 — Resize audit" for the measurement.

1. ~~The Phase 0 table was already **post-resize**, and bilinear resize dilutes
   an isolated sentinel pixel.~~ Superseded — see the correction above.
2. The corrected run samples each family's own index at n=20000, whereas Phase 0
   used the 5-family paired intersection at n=5000 — which is most of the
   +4.0% on `seamless`, a family with no nodata at all, and **all** of the
   AlphaEarth agreement: the paired intersection carries 0.0184% sentinel pixels
   against 15.73% outside it.

`tesserav2` is new here: median std 0.372, i.e. a third of `tesserav1.1_global`'s
scale, so the two Tessera generations are **not** interchangeable under a shared
normalizer either.

### Throughput (Task 1.8)

Nairobi, AlphaEarthCoop, batch 64, 4 workers, 3 alternating A/B rounds in one
process (separate invocations are dominated by page-cache drift — a naive
before/after made the change look like a 1.8× regression):

| | patches/s |
|---|---|
| loader, augmentation in collate (pre-1.8) | 1,010 |
| loader, augmentation in train_step (post-1.8) | **3,051** (3.0×) |
| augmentation alone, CPU | 631 |
| augmentation alone, GPU | **30,715** (49×) |
| per-file reads | 726 |
| packed shard reads | 781 (+7.6%, warm cache) |

Packing is worth much less than expected: with a warm page cache the per-patch
cost is dominated by dequantize and resize, not by opening files. It should
matter more on cold cache and for the GeoTIFF sources in Task 3.4. Packed output
is byte-identical to per-file reads (verified over 50 patches).

### Regression check

`infer_roi.py` from a pre-Phase-1 checkpoint (`student-coop-v1`, resnet/small,
AlphaEarthCoop) over Nairobi with `--normalize none` reproduces the pre-change
GeoTIFF **bit for bit**: md5 `7c2222b04ad830fe0c08eb4ee686df51`, both before any
Phase 1 commit and at the branch tip. Without `--normalize none` the same
checkpoint is refused with an error naming the flag, rather than silently
running unnormalised.

### Behaviour changes to be aware of

- **Defaults changed**: `--normalize channel` and `--nodata-mode mask` are now
  the defaults, so a re-run of an old command does not reproduce an old run.
  `--normalize none --nodata-mode zero` is the pre-Phase-1 path.
- **The augmentation RNG stream changed** (one batched draw instead of N scalar
  draws), so a fixed seed no longer reproduces the old augmentation sequence.
  The distribution is unchanged.
- **`--class-weights` with `--logit-adjustment` is now an error** (both correct
  the same imbalance).
- A latent bug was fixed in passing: the collate augmented `image` but not the
  new `valid` mask, which would have left the mask misaligned from its data.

### GATE 1 status

Reached. Phase 2 not started.

---

## Phase 1.5 — Provenance, versioning, and the resize diagnostic

Branch `fix/p15-provenance`, cut from `fix/p1-correctness`. Plan of record:
`PLAN-V2.md` §Phase 1.5.

```bash
python src/diagnostics/resize_audit.py --n-sample 2000 --seed 0
```

Artefacts: `diagnostics/resize_audit.json`, `diagnostics/resize_audit.md`.

### Task 1.5.0 — Resize audit

2000 patches per family, cultural-split **training** set, each family sampled
over its own patch_ids (seed 0), target 32×32.

#### Geometry — nothing is 32×32 natively except the raw Sentinel patches

| family | native shapes (top 3) | exact no-op | H factor | W factor |
|---|---|---|---|---|
| `alpha_earth_coop` | 33×34 (674), 34×33 (547), 33×33 (319) | 0.0% | 1.031 | 1.031 |
| `tesserav1.1_global` | 33×34 (571), 34×33 (517), 33×33 (359) | 0.0% | 1.031 | 1.031 |
| `tesserav1.1` | 35×33 (1104), 36×33 (627), 36×32 (129) | 0.0% | **1.094** | 1.031 |
| `tesserav2` | 33×34 (496), 34×33 (483), 33×33 (386) | 0.0% | 1.031 | 1.031 |
| `seamless` | 12×12 (1027), 11×12 (327), 12×11 (324) | 0.0% | **0.375** | **0.375** |
| `sentinel1` | 32×32 (2000) | **100.0%** | 1.000 | 1.000 |
| `sentinel2` | 32×32 (2000) | **100.0%** | 1.000 | 1.000 |

Factor > 1 is a downsample, < 1 an upsample. Three things follow:

1. **The 10 m embeddings are mildly downsampled, ~1.03× per dimension.** A 320 m
   patch reprojected into the tile's local UTM circumscribes a 33×33-ish window
   rather than landing on exactly 32×32, so `F.interpolate` fires on every
   patch. It is small, but it is not nothing and it is universal.
2. **`seamless` is upsampled 2.67× per dimension** — 12×12 real 30 m pixels
   inflated to 32×32, ~7× more output pixels than input. Every ESD result in
   the chapter is computed on interpolated data, and a `--patch-size 12` arm is
   the honest comparison. This belongs in the methods section.
3. **`sentinel1` / `sentinel2` are 32×32 natively and never resized**, so the
   Task 3.4 raw baseline is the one modality that reaches the model untouched.

`tesserav1.1`'s 1.094 H-factor differs from every other family's 1.031 — the
per-city extraction crops a taller window than the global one. First hint that
the two are not the same product (Task 1.5.1).

#### Sentinel variance decomposition — five variants

| family | invalid px | native unmasked | native masked | resized unmasked | resized masked | resized masked+filled |
|---|---|---|---|---|---|---|
| `alpha_earth_coop` | 0.4817% | 0.1266 | 0.1051 | 0.1259 | 0.1047 | 0.1047 |
| `tesserav1.1_global` | 0.1543% | 1.1674 | 1.1675 | 1.1349 | 1.1356 | 1.1356 |
| `tesserav1.1` | 0.1341% | 0.8132 | 0.8120 | 0.7965 | 0.7956 | 0.7956 |
| `tesserav2` | 0.1050% | 0.3890 | 0.3891 | 0.3806 | 0.3808 | 0.3808 |
| `seamless` | 0.0000% | 0.5682 | 0.5682 | 0.5524 | 0.5524 | — |
| `sentinel1` | 0.0000% | 0.3645 | 0.3645 | 0.3645 | 0.3645 | — |
| `sentinel2` | 0.0000% | 0.0817 | 0.0817 | 0.0817 | 0.0817 | — |

Sentinel share of per-channel variance:

| family | native | post-resize | change |
|---|---|---|---|
| `alpha_earth_coop` | **31.04%** | **30.86%** | **−0.18 pp** |
| `tesserav1.1` | 0.30% | 0.24% | −0.06 pp |
| all others | 0.00% | 0.00% | 0.00 pp |

**The resize does not dilute the sentinel.** 31.04% → 30.86% across a 1.031×
resample. The GATE 1 explanation ("bilinear resize dilutes an isolated sentinel
pixel") required spreading one input pixel over ~30 output pixels and is wrong;
the entry in "Corrected channel statistics" above has been struck.

The `resized masked` and `resized masked+filled` columns agree to four decimals
for every family, i.e. the Phase 1 mean-fill is numerically inert for the
statistics — which is what it should be, since it exists to stop the sentinel
bleeding into neighbours through the interpolation, not to move the moments.

#### Paired vs unpaired — the actual explanation

`paired` = the patch_id exists in every one of `alpha_earth_coop`,
`tesserav1.1_global`, `seamless`, `sentinel1`, `sentinel2` (intersection
342,297), i.e. it was eligible for the GATE 0 sample.

| family | paired n | paired invalid px | unpaired n | unpaired invalid px |
|---|---|---|---|---|
| `alpha_earth_coop` | 1941 | **0.0184%** | 59 | **15.7292%** |
| `tesserav1.1_global` | 1998 | 0.1545% | 2 | 0.0000% |
| `tesserav1.1` | 2000 | 0.1341% | 0 | — |
| `tesserav2` | 1976 | 0.1062% | 24 | 0.0000% |
| `seamless` / `sentinel1` / `sentinel2` | ~1940 | 0.0000% | ~58 | 0.0000% |

**AlphaEarth's nodata lives almost entirely in the ~3% of patches no other
family covers** — 855× denser outside the paired intersection than inside it.
That is the reconciliation: GATE 0 sampled paired and therefore measured an
essentially sentinel-free AlphaEarth (median std 0.1054), while the A3/A5
reconnaissance sampled coop's own index and hit the sentinel (0.1244–0.1266).
Both numbers are correct; they describe different populations. Nothing about the
GATE 0 cross-family comparison is invalidated — if anything it was cleaner than
we knew, because the pairing acted as an accidental nodata filter.

The practical consequence is the opposite of the one recorded at GATE 1: masking
matters **more**, not less, than the corrected-stats table suggested, because
training on the global split uses all 352,366 coop patches including those 3%.

#### L2 norm, native vs post-resize (valid pixels)

| family | native p1 / p50 / p99 | resized p1 / p50 / p99 |
|---|---|---|
| `alpha_earth_coop` | 0.995 / 1.000 / 1.005 | 0.987 / 0.998 / 1.003 |
| `tesserav1.1_global` | 7.943 / 15.594 / 36.132 | 7.929 / 15.420 / 35.606 |
| `tesserav1.1` | 6.588 / 12.989 / 22.722 | 6.554 / 12.746 / 22.558 |
| `tesserav2` | 11.295 / 11.314 / 11.333 | 11.154 / 11.279 / 11.319 |
| `seamless` | 4.077 / 5.214 / 6.828 | 3.772 / 5.000 / 6.800 |
| `sentinel1` | 0.048 / 0.333 / 3.283 | 0.049 / 0.331 / 3.113 |
| `sentinel2` | 0.099 / 0.466 / 1.150 | 0.099 / 0.467 / 1.143 |

Norm shrinkage is real but small: AlphaEarth's unit-norm vectors lose ~0.2% at
p50 and ~0.8% at p1, exactly as expected when bilinear interpolation mixes two
unit vectors that are not parallel. Worth one sentence in the methods; not worth
correcting. `tesserav2` is the outlier in a different way — its L2 norm is
**effectively constant** (11.295 / 11.314 / 11.333, a 0.3% spread), so v2
embeddings are norm-normalised in a way v1.1's are not (7.9 → 36.1).

#### Mask ordering — already correct, now pinned by tests

Phase 1's implementation does both things the plan asked about:
`PatchDataset._load_source` builds the mask on the **native** grid and mean-fills
invalid pixels *before* the resize, and `_resize_valid` propagates conservatively
(bilinear, then threshold at `>= 1 - 1e-6`, so any output pixel whose
interpolation touched an invalid input is invalid). Two tests added to
`tests/test_nodata_masking.py` pin this at the real 33×33 → 32×32 factor and
assert the fill equals the channel mean rather than zero. No fix required, and
the "numerically inert" verdict on Tessera's nodata continues to hold.

### Task 1.5.1 — Tessera product identity

```bash
python src/diagnostics/tessera_product_check.py --n-sample 2000 --seed 0
```

2000 shared patch_ids per pair, compared on the **native** grid with no resize
(a resize would blur exactly the disagreement being measured). `tesserav1.1`'s
27,229 ids are a strict subset of both `tesserav1.1_global` and `tesserav2`.

| pair | ids in common | compared | shape mismatches |
|---|---|---|---|
| `tesserav1.1` vs `tesserav1.1_global` | 27,229 | 2,000 | 0 |
| `tesserav1.1_global` vs `tesserav2` | 131,086 | 1,956 | 44 |
| `tesserav1.1` vs `tesserav2` | 27,229 | 1,993 | 7 |

| pair | matched-channel r | best cross-channel r | std ratio (med / CV) | linear R² (held out / null) | L2-norm r | verdict |
|---|---|---|---|---|---|---|
| `tesserav1.1` vs `tesserav1.1_global` | **−0.0049** | 0.6503 | 1.259 / **0.397** | **0.8924** / −0.0163 | 0.8315 | distinct products |
| `tesserav1.1_global` vs `tesserav2` | −0.0064 | 0.4824 | 0.343 / 0.648 | 0.8872 / −0.0271 | 0.0759 | distinct products |
| `tesserav1.1` vs `tesserav2` | −0.0164 | 0.6615 | 0.469 / 0.749 | 0.9081 / −0.0148 | 0.1224 | distinct products |

The linear map is fitted on half the patches and scored on the other half —
**held out by patch, not by pixel**, since neighbouring pixels are strongly
autocorrelated and a pixel-level split would score the map on near-copies of its
own training data. The null rolls one side by half the sample so every pixel is
paired with a pixel from a different patch; it lands at −0.02, so the 0.89
held-out R² is real and not 128 free parameters fitting marginals.

**Verdict: outcome 3 — distinct products carrying the same information in
different feature bases.** Not the scale bug PLAN-V2 flagged for an immediate
stop, and not a sampling artifact either:

- Native shapes match **exactly** on all 2000 pairs, so the crop geometry is
  identical and the two are spatially aligned (per-pixel L2-norm r = 0.83).
- Channel *k* of one is not channel *k* of the other (matched r ≈ 0.00) but each
  channel has a strong best match somewhere in the other's 128 (median 0.65).
- The std ratio has **CV 0.40** — a scale bug would be one number, not a
  distribution spanning 0.54–4.54.
- A linear map recovers 89% of one from the other on held-out patches.

Two separately produced Tessera archives, then: the per-city `geotessera`
download and the internal `/tessera/v1.1/global_0.1_degree_representation`
re-run. Same architecture and version label, different inference pass, and an
embedding basis is arbitrary up to rotation across runs.

**Consequences.**

1. A model trained on one and applied to the other produces garbage, and nothing
   currently prevents that — both declare `in_channels: 128`, so
   `build_model` accepts either without complaint. Task 1.5.3 guard 2 closes it.
2. A normalizer fitted on one is invalid on the other. Task 1.5.3 guard 1
   closes it.
3. The GATE 0 "0.80 vs 1.14 median std" line was never a like-for-like scale
   comparison and should not be read as one. Corrected: on the *same* 2000
   patches the medians are 0.813 and 1.024, and the difference is basis, not
   scale.
4. No existing number is wrong — a run takes one `--output-name` /
   `--embedding-name` pair, so no run could have mixed the two. They are
   *unlabelled*, which Task 1.5.4 fixes.
5. Downstream accuracy should be close between them, since R² = 0.89 means
   little information is lost either way. That is a Phase 2 prediction (Task
   2.5), not a claim.

`tesserav2` is a third distinct basis, and differs in kind as well: its per-pixel
L2 norm is **effectively constant** (11.295 / 11.314 / 11.333 at p1/p50/p99)
where v1.1's spans 7.9–36.1. v2 embeddings are norm-normalised; v1.1's are not.
That is why the L2-norm correlation against either v1.1 product is ≈ 0.1 — there
is no norm variation left to correlate.

**Canonical nomination: `tesserav1.1_global`.** It covers 342,944 of the 352,366
cultural-split training patches (97.3%) against `tesserav1.1`'s 27,229 (7.7%,
51 cities only), so it is the only Tessera entry that can carry a global-split
claim at all. Confirmation that it is the entry behind the existing 0.65/0.62
headline is Task 1.5.4's job below; Task 2.0 owns the formal sign-off.

### Task 1.5.2 / 1.5.3 — Provenance schema and the three guards

Every registry entry now carries `product` / `version` / `source` / `status`.
No key was renamed: keys appear in extraction paths on disk and in the W&B
config of every historical run, so a rename orphans both.

| key | product | version | source | status |
|---|---|---|---|---|
| `alpha_earth_coop` | alphaearth | coop | source_coop | canonical |
| `alpha_earth` | alphaearth | v1 | gee_zarr | untested |
| `tesserav1.1_global` | tessera | v1.1 | global_0.1deg | **canonical** |
| `tesserav1.1` | tessera | v1.1 | percity_geotessera | supported |
| `tesserav2` | tessera | v2 | global_0.1deg | supported |
| `tessera` | tessera | v1 | gee_zarr | untested |
| `seamless` | esd | — | local_tif | canonical |
| `osm_evidence` | osm | — | local_tif | untested |
| `aux_struct` | aux | — | local_tif | supported |

`untested` means *not verified against the current code*, not never used: the
`open_tile` ordering bug fixed in Task 1.0 was introduced after those runs, and
nothing has been re-run through the fixed path. `is_comparable(a, b)` compares
product, version and source but deliberately **not** status — status records how
much an entry is trusted, not what the data is, so promoting one to `canonical`
must not invalidate existing checkpoints.

The three guards, each with tests in `tests/test_provenance.py` (37 tests):

1. **Normalizer cache key.** `stats_cache_path` now takes `embedding_name` and
   puts the provenance triple in both the filename stem and the digest. Two
   extractions of the same product from different tile sources can no longer
   share a stats file — which matters because `--output-name` is free text and
   nothing stopped both Tessera archives being given the same label. Existing
   caches are invalidated by the new filenames, so the first run after this
   recomputes.
2. **Checkpoint binding.** `embedding_name`, `product`, `version`, `source` and
   `year` are written into every checkpoint by both pipelines, alongside the
   Task 1.2 channel statistics. `check_checkpoint_provenance` **raises** on a
   mismatch and names both sides; **absence only warns**, since every
   pre-1.5.3 checkpoint carries nothing — including the one the GATE 1
   bit-identity regression replays.
3. **W&B config.** The same five fields go into `run_cfg` for both pipelines, so
   this table can be rebuilt from W&B alone.

Verified end to end:

| check | result |
|---|---|
| `pytest` | 65 passed in `tests/`, 213 + 37 across the full suite |
| classification checkpoint | carries all five fields, still loads under `weights_only=True` |
| segmentation checkpoint | carries all five fields |
| wrong `--embedding-name` on a `tesserav1.1_global` checkpoint | **refused**, exit 1, message naming both products |
| GATE 1 regression (pre-Phase-1 ckpt + `--normalize none`) | md5 `7c2222b04ad830fe0c08eb4ee686df51` — **unchanged**, guard warns only |

### Task 1.5.4 — W&B provenance audit

```bash
python src/diagnostics/wandb_provenance_audit.py
```

All **225** runs in `phd-thesis-team/lcz-classification-dl` resolved: 35
`explicit` (config carries `embedding_name`) and 190 `inferred` from the
`--output-name` label via a mapping of the labels this project has actually
used. Nothing was left unresolved and nothing was guessed — six 2026-05-05/06
runs used the spelling `GeoTesserav1.1`, for which no directory survives on
disk; they resolve to the per-city archive on dating rather than on the label,
since they are per-city grid-split runs and the global extraction did not exist
yet.

| embedding | product | version | source | runs |
|---|---|---|---|---|
| `alpha_earth_coop` | alphaearth | coop | source_coop | 60 |
| `seamless` | esd | none | local_tif | 54 |
| `tessera` | tessera | v1 | gee_zarr | 42 |
| `tesserav1.1` | tessera | v1.1 | percity_geotessera | 37 |
| `tesserav1.1_global` | tessera | v1.1 | global_0.1deg | 30 |
| `tesserav1.1_global+alpha_earth_coop` | fused | — | — | 1 |
| `tesserav1.1_global+aux_struct` | fused | — | — | 1 |

**Every cultural-split Tessera run used `global_0.1deg`.** The headline numbers
resolve unambiguously:

| run | id | source | test_kappa | test_f1 |
|---|---|---|---|---|
| `student-noisy-v3` | ey10pcob | `global_0.1deg` | **0.6497** | 0.5656 |
| `student-noisy-v1` | k4ka3wjs | `global_0.1deg` | 0.6419 | 0.5780 |
| `student-noisy-v2` | 2pz0icbd | `global_0.1deg` | 0.6320 | 0.5766 |
| `opt3-tessera-seed1` | h6tv58sp | `global_0.1deg` | 0.6268 | 0.5586 |
| `opt3-lr5e-4-warmup3` | lhmxayfl | `global_0.1deg` | **0.6190** | 0.5652 |

So the 0.6497 single-model and 0.619 opt3 headlines both belong to
`tesserav1.1_global`, which confirms the canonical nomination on evidence rather
than on coverage alone. Task 2.0 still owns the formal sign-off.

The 37 `percity_geotessera` runs are **all** per-city grid-split (best 0.9742,
autocorrelation-inflated and not comparable to anything above). The per-city
archive has therefore never produced a cultural-split number, which is worth
knowing before Task 2.5 tries to compare the two products.

**No run could have mixed the two products.** A run takes one `--output-name` /
`--embedding-name` pair and `infer_roi` reads its embedding from the CLI, so
there is no path by which one run trained on one archive and evaluated on the
other. The audit's job was labelling, not damage assessment, and nothing needs
re-running.

---

## Phase 1.75 — Population characterization

Branch `fix/p175-population`, cut from `fix/p15-provenance`. Plan of record:
`PLAN-V3.md` §Phase 1.75.

Housekeeping first: `PLAN-V2.md` and `PLAN-V3.md` are now tracked (`27b8411`),
and the uncommitted exact-footprint change in `datasets/tiles.py` is committed
(`a958a3f`) rather than reverted — see Task 1.75.1's truncation numbers for why.

### Task 1.75.0 — Scope restriction in the registry

`tessera`, `alpha_earth` and `tesserav1.1` are now `deprecated`; `tesserav2` is
`pending` (extraction in progress, version comparison deferred). A new
`available_embeddings()` excludes both statuses and feeds `choices=` on
`patch_classification.py`, `semantic_segmentation.py`, `infer_roi.py` and
`knn_baseline.py`, so an out-of-scope training run is an argparse error rather
than a number:

```
$ python src/patch_classification.py --embedding-name tesserav1.1 ...
error: argument --embedding-name: invalid choice: 'tesserav1.1'
(choose from 'alpha_earth_coop', 'aux_struct', 'osm_evidence', 'seamless',
 'tesserav1.1_global')
```

Extraction, coverage-check and diagnostics scripts keep the full registry — the
`tesserav2` extraction has to finish and the deferred comparison has to read
every archive. No key was renamed and no entry removed, so every historical W&B
run and every existing checkpoint still resolves; `is_comparable` and
`check_checkpoint_provenance` continue to ignore `status` by design.

### Task 1.75.1 — Nodata population on the full cultural split

```bash
python src/diagnostics/nodata_population.py --workers 8
```

**1,191,379 patch reads** — every patch of every split for all three families,
no pairing and no sampling. Artefacts: `diagnostics/nodata_population.json`,
`diagnostics/nodata_population.md`, `diagnostics/invalid_fraction.parquet`.

One pass, not two: the post-resize masked statistics are provably independent of
the fill value, because `_resize_valid` marks any output pixel whose
interpolation touched an invalid input as invalid, so no filled value ever
enters a masked sum. Verified before relying on it — filling with `0.0` and with
an absurd `3.7` gives **bit-identical** masked means and stds.

#### Coverage and invalid data per family and split

| family | split | on disk | missing | invalid px | patches w/ any | p99 | max | truncated |
|---|---|---|---|---|---|---|---|---|
| `alpha_earth_coop` | training | 352,366 | 0 (0.00%) | 0.4006% | 0.46% | 0.0000% | 100.00% | 22 |
| `alpha_earth_coop` | validation | 24,119 | 0 (0.00%) | 0.4433% | 0.46% | 0.0000% | 100.00% | 0 |
| `alpha_earth_coop` | testing | 24,188 | 0 (0.00%) | **0.0000%** | 0.00% | 0.0000% | 0.00% | 0 |
| `tesserav1.1_global` | training | 342,944 | **9,422 (2.67%)** | 0.1399% | 4.38% | 3.0303% | 77.82% | 560 |
| `tesserav1.1_global` | validation | 23,878 | 241 (1.00%) | 0.1437% | 4.16% | 3.1142% | 8.22% | 0 |
| `tesserav1.1_global` | testing | 23,858 | 330 (1.36%) | 0.1362% | 3.86% | 3.6332% | 5.80% | 17 |
| `seamless` | training | 351,719 | 647 (0.18%) | 0.0000% | 0.00% | 0.0000% | 0.00% | 77 |
| `seamless` | validation | 24,119 | 0 (0.00%) | 0.0000% | 0.00% | 0.0000% | 0.00% | 0 |
| `seamless` | testing | 24,188 | 0 (0.00%) | 0.0000% | 0.00% | 0.0000% | 0.00% | 0 |

**The three families have three different, non-overlapping failure modes**, and
the pairing hid all of them:

* `alpha_earth_coop` — complete on disk, but **bimodal** nodata. 99.54% of
  training patches are pixel-perfect; the invalid data lives in 1,617 patches,
  **1,277 of which are 75–100% invalid**. Spot-checked against the pipeline:
  patches `000002`, `000012`, `000222` are 100% sentinel — labelled samples
  carrying no data at all.
* `tesserav1.1_global` — the least nodata but the **most missing data**: 9,422
  training patches (2.67%) have no npy at all, and its nodata is diffuse
  (4.38% of patches, mostly 1–5%) rather than catastrophic.
* `seamless` — zero invalid pixels anywhere, 647 missing training patches.

The parquet's per-patch fractions match `PatchDataset`'s own predicate exactly
(`|Δ| < 1e-12` on a clean/mid/empty spread).

#### Per-patch invalid-fraction histogram (training)

| bucket | `alpha_earth_coop` | `tesserav1.1_global` | `seamless` |
|---|---|---|---|
| exactly 0 | 350,749 | 327,906 | 351,719 |
| 0–0.1% | 3 | 24 | 0 |
| 0.1–1% | 12 | 591 | 0 |
| 1–5% | 27 | 12,881 | 0 |
| 5–10% | 28 | 1,513 | 0 |
| 10–25% | 63 | 13 | 0 |
| 25–50% | 106 | 11 | 0 |
| 50–75% | 101 | 4 | 0 |
| 75–100% | **1,277** | 1 | 0 |

#### The coverage-bias answer: yes, and it is city-level

AlphaEarth nodata is not spread across the split — it is four coastal cities and
one class. Every city not listed is exactly 0.0000%:

| city | held out | coop invalid | coop >25% | tessera missing | tessera truncated |
|---|---|---|---|---|---|
| Cape Town | | **8.1781%** | 896 | 983 | 32 |
| Lisbon | | 3.5652% | 45 | 71 | 0 |
| **Mumbai** | **yes** | 2.2049% | 108 | 242 | 1 |
| New York | | 1.5748% | 332 | 2,026 | 0 |
| Amsterdam | | 0.2684% | 10 | 107 | 3 |
| Hong Kong | | 0.2037% | 15 | 7 | 22 |
| **Guangzhou** | **yes** | 0.1860% | 39 | 26 | 99 |
| Qingdao | | 0.1429% | 14 | 542 | 17 |
| London | | 0.1158% | 60 | 111 | 120 |
| Istanbul | | 0.0000% | 0 | **2,617** | 29 |
| Vancouver | | 0.0000% | 0 | 1,094 | 36 |
| Melbourne | | 0.0084% | 4 | 914 | 53 |
| **Sydney** | **yes** | 0.0000% | 0 | 329 | 16 |

By class it is almost entirely **LCZ 17 (water) at 2.6772%** — 14× the next
highest (LCZ 12 at 0.1866%) and 0.0000% for eight of the seventeen classes. The
mechanism is coherent: coastal cities, water patches, no AlphaEarth coverage
over open sea.

**No city exceeds 25% mean invalid** (the worst, Cape Town, is 8.18%), and two
held-out cities are affected — Mumbai (2.20%) and Guangzhou (0.19%).

**But the split asymmetry matters more than the city concentration.** AlphaEarth
invalid pixels are 0.4433% of validation and **0.0000% of testing** — not one
invalid pixel in 24,188 test patches. Mumbai's coastal water fell entirely on
the validation side of the within-city val/test halving. So the drop policy
changes what the model trains on and what it is selected on, but cannot change
the headline test metric by removing test patches.

#### Recommended `--max-invalid-frac`: 0.25

The distribution is bimodal, so the choice is insensitive — anything from 0.10
to 0.50 drops within 200 patches of the same set (training split):

| threshold | coop dropped | tessera dropped | seamless dropped |
|---|---|---|---|
| >5% | 1,575 | 1,542 | 0 |
| >10% | 1,547 | 29 | 0 |
| >25% | **1,484** | 16 | 0 |
| >50% | 1,378 | 5 | 0 |

End to end on the real 400,673-item global list, AlphaEarth:

| threshold | total dropped | train | val | test |
|---|---|---|---|---|
| 0.50 | 1,486 | 1,378 | 108 | **0** |
| **0.25** | **1,592** | 1,484 | 108 | **0** |
| 0.10 | 1,656 | 1,547 | 109 | **0** |

The test split loses nothing at any threshold, which follows from its 0.0000%
invalid rate — the drop policy cannot flatter a test metric by removing hard
patches from it.

`0.25` is the recommendation: it drops 1,484 training patches (0.42%) that are
more fill than data, keeps every patch with a usable majority, and costs Tessera
only 16 and `seamless` nothing. `0.05` is rejected — it would drop 1,542 Tessera
patches whose nodata is a diffuse 1–5%, which is a different phenomenon.

Implemented as `--max-invalid-frac` (default `1.0`) on
`patch_classification.py`, applied to training **and** evaluation in
`build_so2sat_items`, reading the parquet keyed on `(dataset, patch_id)` — a
missing parquet is an error naming the command that writes it, never a silent
pass. Recorded in `run_cfg` and in the checkpoint beside the provenance fields.
Task 2.2 runs the AlphaEarth arm both ways.

#### Corrected channel statistics — full unfiltered training population

Supersedes both the Phase 0 (paired, n=5000) and GATE 1 (n=20000) tables.

| family | native unmasked | native masked | resized unmasked | resized masked | sentinel share of variance | `0.05 / median_std` |
|---|---|---|---|---|---|---|
| `alpha_earth_coop` | 0.1221 | 0.1050 | 0.1214 | **0.1048** | **26.07%** | **0.477** |
| `tesserav1.1_global` | 1.1592 | 1.1597 | 1.1339 | **1.1344** | 0.00% | **0.044** |
| `seamless` | 0.5610 | 0.5610 | 0.5446 | **0.5446** | 0.00% | **0.092** |

The sentinel contributes **26.07%** of AlphaEarth's per-channel variance on the
real population — close to GATE 1.5's paired-corrected 31.04%, and confirming
that the paired sample understated it by roughly 1400×.

**This supersedes `PLAN-V3.md`'s pre-registered revision of the effective noise
ratio to ~0.57.** That figure applied a √0.69 signal-only correction to `0.1054`,
but `0.1054` was already effectively a masked number — the paired sample it came
from was almost sentinel-free — so the discount was applied twice. Measured
directly against the masked std the model actually sees, the ratio is **0.477**,
which is where Phase 0 had it. The cross-family spread is therefore
**10.8×** (0.477 / 0.044), not 14×.

### Task 1.75.2 — Crop geometry and the latitude question

```bash
python src/diagnostics/crop_geometry.py
```

Full training population (shapes from npy headers only, no pixel data read).
Artefacts: `diagnostics/crop_geometry.{json,md,png}`.

#### The degree-grid hypothesis is falsified

| family | CRS of an actual tile |
|---|---|
| `tesserav1.1_global` | `EPSG:32630`, 10 m (`grid_-0.05_10.05.tiff`) |
| `alpha_earth_coop` | `EPSG:32610`, 10 m (`x0dyfir8mjpv8ty4m-…tiff`) |

Both are per-zone **projected UTM at exactly 10 m**, not EPSG:4326, so longitude
pixel size does not vary as cos φ. The variation is reprojection distortion at
clip time: `crop_patch` reprojects each lon/lat patch rectangle into the tile's
UTM zone and clips to the **bounding box** of the resulting trapezoid.

#### Correlations — strong per axis, weak in aggregate

| family | h~lat | w~lat | h~\|lat\| | w~\|lat\| | h~merid. dist | w~merid. dist | **res_geo~\|lat\|** |
|---|---|---|---|---|---|---|---|
| `tesserav1.1_global` | +0.455 | −0.475 | +0.325 | −0.266 | +0.344 | +0.262 | **+0.199** |
| `alpha_earth_coop` | +0.505 | −0.519 | +0.397 | −0.303 | +0.303 | +0.193 | **+0.228** |

Height and width move in **opposite directions** with latitude, so neither axis
alone answers the question. The scale-invariant summary is
`res_geo = √(h·w)·10/32`, the ground sampling distance per output pixel:

| \|lat\| band | tessera h | tessera w | **tessera res_geo** | coop h | coop w | **coop res_geo** |
|---|---|---|---|---|---|---|
| 0–15° | 33.33 | 33.15 | **10.387** | 33.00 | 33.00 | **10.312** |
| 15–30° | 33.45 | 33.43 | **10.449** | 33.23 | 33.53 | **10.430** |
| 30–40° | 33.39 | 33.72 | **10.485** | 33.36 | 33.75 | **10.484** |
| 40–50° | 33.25 | 33.43 | **10.419** | 33.29 | 33.45 | **10.427** |
| >50° | 34.83 | 33.05 | **10.603** | 34.69 | 33.01 | **10.573** |

| family | mean res_geo | city-mean range res_geo |
|---|---|---|
| `tesserav1.1_global` | 10.482 m/px | 10.312–10.663 (**+3.4%**) |
| `alpha_earth_coop` | 10.474 m/px | 10.312–10.633 (**+3.1%**) |

**Verdict: a real but bounded effect.** Ground sampling distance rises
monotonically-ish with latitude but only by **~2%** between the equatorial and
>50° bands, and the full spread across all 51 cities is **3.1–3.4%**. Per-axis
extent varies more (up to 7.9% on h), but the two axes compensate.

It is a **city-level constant**, not within-city noise: per-city standard
deviations are 0.00–0.70 px against city means separated by up to 1.7 px. So it
is exactly the shape of covariate that could confound a cross-city domain-gap
analysis — which is why Phase 4 should carry it — but at 3% it is far too small
to be a meaningful component of the cross-city accuracy gap. A null worth
having, not a finding that changes Phase 2.

#### Truncation is the geometry problem that does matter

| family | n | h range | w range | truncated (<0.85 × family median) |
|---|---|---|---|---|
| `tesserav1.1_global` | 339,285 | **2–36** | **2–36** | 484 (0.143%) |
| `alpha_earth_coop` | 348,217 | 32–36 | 32–35 | 0 (0.000%) |

Tessera crops go down to **2 px on a side**, stretched to 32×32 by the resize.
These are the patches the bounding-box coverage test wrongly accepted; `a958a3f`
fixes the test, but the extracted data predates it. 560 in training, 17 in
testing, concentrated in London (120), Guangzhou (99), Melbourne (53) and
Shanghai (50). Re-extraction is a separate decision, not taken here.

### Verification

| check | result |
|---|---|
| `pytest` | **285 passed, 1 skipped** (was 256/1 at GATE 1.5) |
| deprecated key on a training CLI | argparse error listing only the 5 available keys |
| deprecated key on the extraction CLI | still accepted — all 9 keys offered |
| classification smoke (nano, 1 epoch, Nairobi) | exit 0, OA 0.8802 / κ 0.8411 |
| segmentation smoke (nano, 1 epoch, Nairobi) | exit 0, through ROI inference and raster output |
| checkpoint contents | `embedding_name`/`product`/`version`/`source`/`status`/`year`/**`max_invalid_frac`**, loads under `weights_only=True` |
| provenance guard, wrong embedding | **refused**, exit 1, message naming both products |
| `--max-invalid-frac 1.0` | returns the item list **object itself** — provable no-op |
| filter order preservation | exact, on the real 400,673-item list |
| parquet vs `PatchDataset` predicate | identical, \|Δ\| < 1e-12 |
| full scan reproducibility | second run reproduces every figure exactly |
| **GATE 1 regression** | md5 `7c2222b04ad830fe0c08eb4ee686df51` — **unchanged** |

### Behaviour changes to be aware of

- **Four embeddings are no longer selectable** on `patch_classification.py`,
  `semantic_segmentation.py`, `infer_roi.py` and `knn_baseline.py`. Extraction
  and diagnostics scripts are unaffected.
- **`datasets.tiles` indexes exact footprints**, so `_fully_covered` is now
  strict. A re-extraction would drop patches the previous one accepted; nothing
  already on disk changed.
- `--max-invalid-frac` defaults to `1.0` and is inert at that value, but it is
  now recorded in every checkpoint and W&B config, so filtered and unfiltered
  runs are distinguishable after the fact.

### Open items for Phase 2 to decide

1. ~~**Whether Task 2.2 restricts to the common patch-id intersection.**~~
   **Settled by Rev A: both.** Arm A runs the manifest intersection (headline,
   the only arm cross-family claims may be drawn from), Arm B each family's
   native coverage, and the A−B difference is itself a deliverable. See Task 2.0.
2. ~~**Whether to re-extract Tessera.**~~ **Deferred to GATE 3 by Rev A, and
   Task 2.0d now measures what it would buy: 223 of 9,422 absent training
   patches, and zero of the 571 absent validation and test patches.** See Task
   2.0d.
3. **`datasets.so2sat.assign_cities` resolves the Guangzhou/Hong Kong box
   overlap by first match**, where this audit used smallest-containing-box. The
   527 affected patches are Hong Kong patches inside the Guangzhou box. Matters
   for Phase 4's per-city normalization, not for anything before it.

### GATE 1.75 status

Reached. Phase 2 not started.

---

## Phase 2 — Revalidation (`PLAN-v3-phase2-revA.md`, amended by `PLAN-v3-phase2-revB.md` and `-revC.md`)

Branch `exp/p2-revalidation`, cut from `master` after Phases 1, 1.5 and 1.75 were
merged (`30092a6`). No changes to model or training logic in this phase.

Rev B amends Rev A following GATE 2.0; Rev A stands except where superseded. Its
amendments and where they land:

| | amendment | lands in |
|---|---|---|
| B1 | Tessera's water gap is a chapter-level finding (archive-documentation check, coverage figure, deployment consequence) | write-up |
| B2 | Task 2.2 becomes a 2×2 (train arm × eval set), replacing Rev A's A−B difference; **plus one pre-registered prediction, below** | Task 2.2 |
| B3 | Metrics separate the easy classes: macro-F1 first, built-only LCZ 1–10 alongside the 17-class figures, per-class recall with LCZ 17 flagged | Task 2.2 onward |
| B4 | Scope the multi-UTM-zone mosaic defect — measure only, no fix in Phase 2 | Task 2.1 turn |
| B5 | `native_frac` threshold sensitivity: one Arm A config under the tighter per-side rule | end of Phase 2 |
| B6 | Tasks 2.1, 2.3, 2.4, 2.5 confirmed unchanged | — |

Two supersessions worth stating explicitly, because earlier text in this file
says otherwise:

- **B2 replaces the "A−B difference" with the full 2×2.** §2.0c below records a
  dual-eval of Arm A checkpoints only, which is the A row (A/A and A/B). Rev B
  adds the B row: Arm B checkpoints are also evaluated on both test sets. A/A vs
  A/B is the test class-mix effect; A/A vs B/A the training-data effect.
  Cross-family claims use the **common-test column only** — native test differs
  per family, so B/B may never appear in a cross-family table.
- **B3 supersedes OA as the headline.** LCZ 17 alone is 12–14% of the dataset,
  near-ceiling for every family, and the manifest moves that share, so OA is
  dominated by a class nobody competes on. Metric plumbing lands with Task 2.2,
  where B3 first applies; Task 2.1 below already reports macro-F1 first.

### Pre-registration

Committed before any Phase 2 run launched, verbatim from Rev A:

- `tesserav1.1_global` moves less than 1 point either way from the Phase 1 fixes.
- `alpha_earth_coop` improves most, and largely via the noise-ratio change
  (0.477 → 0.05).
- `seamless` improves modestly.
- B − A ≈ 0; D − B carries the effect.
- **Nodata masking: near-null on the test metric by construction.** GATE 1.5's
  "matters more than we thought" is withdrawn — it rested on a population that
  includes no test patches. Any effect arrives through training and selection,
  and should be under a point.
- Resize mode near-neutral for the 10 m families.
- Arm A versus Arm B: within noise for AlphaEarth and seamless; genuinely
  uncertain for Tessera, since its extra native patches are disproportionately
  the hard tile-edge cases.
- The AlphaEarth–Tessera gap closes by 1–6 of its 9 points; ranking flip
  genuinely uncertain.
- If AlphaEarth does not improve at all, the noise was never the binding
  constraint and the gap needs a different explanation — most likely that 64-d
  annual composites carry less LCZ-relevant structure than 128-d time-series
  representations.

#### Addition from Rev B (Amendment B2)

Committed before the Task 2.1 anchor runs launched and before any Task 2.2 run
exists, verbatim from Rev B:

> LCZ 17 recall will be **lower** on the common test set than the native one,
> because the excluded patches are pure ocean while the surviving water patches
> are coastal and mixed. If water recall rises instead, the filter is not doing
> what the audit says and Task 2.2 stops pending an explanation.

This is a prediction about the A/A-versus-A/B contrast, so Task 2.2 tests it;
Task 2.1 runs no manifest and cannot. The stop condition is the point of
recording it: a rise would mean the 2.0c audit mischaracterises the filter, and
every Arm A number rests on that characterisation.

#### Addition from Rev C (Tasks 2.1b-iii and 2.1c)

Committed before any run of either task exists.

**Task 2.1c**, verbatim from Rev C:

> best val_kappa will occur at a later epoch under a lower LR, and the
> seed-to-seed variance in peak epoch will narrow. If a lower LR does not move
> the peak epoch later, the early peak is overfitting driven by capacity rather
> than step size, and the answer is regularization or a smaller model rather
> than a schedule change.

**Task 2.1b-iii.** The four extra seeds test whether peak epoch at `opt3` is
**bimodal**, not merely whether its mean shifted. The anchor's three seeds peak
at epochs **2, 2, 15** — two during warmup at a low LR, one well after it. The
prediction is that seeds 3-6 land in the same two clusters rather than spreading
evenly, and that runs peaking during warmup score lower. If both hold, the
anchor's ~0.8-point shortfall is a sampling artefact of an unstable schedule —
three draws from a bimodal distribution against a historical three — and needs
no code mechanism. Nothing further is then chased.

The falsifier is a unimodal peak-epoch distribution across n=7: that would leave
the shortfall unexplained with all three named mechanisms excluded, and Rev C's
instruction applies — use the new-code distribution as the Phase 2 reference and
carry a ~0.8-point uncertainty on comparisons to published pre-fix numbers.

**One arm of Task 2.1c is dropped, recorded here before results exist.** Rev C
asks for "cosine decay versus the current schedule" at the best LR. The current
schedule **is** cosine: `training/loop.py:62-73` builds `CosineAnnealingLR`
unconditionally and prepends `LinearLR` warmup through `SequentialLR` when
`--warmup-epochs > 0`. There is no flag selecting anything else, so the arm
compares cosine with itself. The LR sweep and the warmup arm already test the
hypothesis behind it — that the peak lands early because the step size is wrong
— so the arm is skipped rather than made real with a new CLI flag, which would
be a production code change in a revalidation phase. 15 + 6 runs, not 24.

### Task 2.0 — Common manifest and coverage control

Full artefacts: `diagnostics/patch_manifest.md` /
`diagnostics/patch_manifest_v1.json`, `diagnostics/reextraction_scope.md`.

**The manifest.** `diagnostics/patch_manifest_v1.parquet`, sha256
`ad7fdae39ae75b77d0b9c477fdf051aaf12ce9894615b05c74b39399f37ca728`. One row per
reference patch (400,673), membership requiring — for **all three** families —
present on disk, `invalid_frac <= 0.25`, `native_frac >= 0.5`. Non-members are
kept in the table with `in_manifest = False`, so the loader can tell "excluded"
from "outside the manifest's universe".

| split | reference | manifest | retained |
|---|---|---|---|
| training | 352,366 | 341,754 | 96.99% |
| validation | 24,119 | 23,878 | 99.00% |
| testing | 24,188 | 23,852 | 98.61% |

#### 2.0a — The native-fraction filter is relative, and it found a third tail

`native_frac = (h·w) / expected_native_area[family]`, the denominator being each
family's own median native crop area on the training split. An absolute pixel
threshold would erase `seamless`, which is 30 m data.

| family | expected native area | median shape | area min | below `native_frac` 0.5 (train) | below 0.85-per-side (train) |
|---|---|---|---|---|---|
| `alpha_earth_coop` | 1122 | 33×33 | 99 | 20 | 22 |
| `tesserav1.1_global` | 1122 | 33×33 | 12 | 314 | 560 |
| `seamless` | 144 | 12×12 | 33 | 30 | 77 |

Two things Phase 1.75 did not have:

- **`seamless` has its own truncated tail** — 77 training patches under the
  per-side rule, 30 under `native_frac`, smallest 3×11. It was never checked
  because `crop_geometry.py` covered only the two 10 m families.
- **`alpha_earth_coop` has 22 truncated training patches**, which
  `crop_geometry.md` reports as 0. That table drops patches with no city
  assignment and all 22 sit outside every city box. `nodata_population.md`'s
  headline table had it right.

The two rules disagree by design: `native_frac >= 0.5` keeps a 33×17 crop that
the per-side rule calls truncated, so the area rule is the more permissive of the
two. Both counts are reported so the gap is visible rather than implicit.

#### 2.0b — What the manifest costs each family

| split | family | on disk | own filtered | manifest | loss vs own |
|---|---|---|---|---|---|
| training | `alpha_earth_coop` | 352,366 | 350,862 | 341,754 | 2.60% |
| training | `tesserav1.1_global` | 342,944 | 342,614 | 341,754 | 0.25% |
| training | `seamless` | 351,719 | 351,689 | 341,754 | 2.82% |
| testing | `alpha_earth_coop` | 24,188 | 24,188 | 23,852 | 1.39% |
| testing | `tesserav1.1_global` | 23,858 | 23,852 | 23,852 | 0.00% |
| testing | `seamless` | 24,188 | 24,188 | 23,852 | 1.39% |

Tessera gives up almost nothing because it is the binding constraint; the other
two pay for matching it.

#### 2.0c — The intersection and the nodata policy are the same filter

**All 1,277** of AlphaEarth's >75%-invalid training patches are *also* absent
from Tessera, against a 2.67% base rate of Tessera absence — and **none** are
absent from `seamless`. The same holds on validation (105 of 105). After a
coverage-only intersection, just **178** high-invalid training patches remain for
`--max-invalid-frac` to remove, and **zero** on validation and testing.

So Arm A's coverage restriction has already applied the drop policy. The two
levers cannot be reasoned about as independent, and Rev A's instruction to report
this rather than discover it later is the reason it is stated here.

**Both failure modes are one phenomenon: water.** AlphaEarth's sentinel sits over
ocean; Tessera has no tile over ocean.

| split | class losing >5% | loss | cities losing >5% |
|---|---|---|---|
| training | LCZ 17 | 18.88% | Istanbul 12.89, Qingdao 12.62, New York 9.95, Cape Town 8.97, Lisbon 5.64, Shanghai 5.19 |
| validation | LCZ 17 | 9.24% | **Mumbai** 9.99 |
| testing | LCZ 17 | 13.23% | **Sydney** 13.85 |

No other class loses more than 2.1%. LCZ 17 is 87.8% of all excluded training
patches and its training share falls 14.01% → 11.72% (−2.29 pp); every other
class gains at most +0.32 pp.

**The entire Tessera evaluation-coverage hole is LCZ 17** — 330 of 330 absent
test patches and 241 of 241 absent validation patches, concentrated in two
held-out cities. This is the finding that most affects Task 2.2: Arm A's headline
test set is common by construction, but it is *not* the same test set the 0.6190
anchor was computed on. Per the decision taken at planning, every Arm A
checkpoint will therefore be evaluated **twice** — on the common manifest test
set (headline, cross-family comparable) and on each family's full native test set
(anchor-comparable) — so the size of that shift is measured rather than assumed.

Attribution of the 10,612 training exclusions: `tesserav1.1_global` absent 9,422
/ failed 330; `alpha_earth_coop` absent 0 / failed 1,504; `seamless` absent 647 /
failed 30.

#### 2.0d — Re-extraction scoping (measure only, nothing re-extracted)

The fixed `_fully_covered` (a958a3f) replayed over the 9,993 absent and 577
truncated patches against 8,108 exact tile footprints.

| split | absent | would recover | correctly rejected | no tile at all |
|---|---|---|---|---|
| training | 9,422 | 191 (2.0%) | 9,199 | 9,144 |
| validation | 241 | 0 (0.0%) | 241 | 241 |
| testing | 330 | 0 (0.0%) | 330 | 319 |

> **Corrected 2026-08-12 while doing B4** (`e750f8e`). This table first reported
> **223 (2.4%)** recoverable training patches and **zero** blocked by the corrupt
> tile. The corrupt-tile test could never fire: `build_tile_index` returns the NPY
> *directory*, Tessera names tiles by fractional coordinates, and `Path.stem`
> reads the trailing `.25` as a suffix — so every name was compared as
> `grid_121.35_31` and never matched `grid_121.35_31.25`. All 8,108 v1.1 global
> tiles were affected. **32 of the 223 depend solely on the corrupt Shanghai tile
> and are not recoverable.** Fixed by `datasets.tiles.tile_index_name`; the
> conclusion below is unchanged, and so are every truncation count and the
> zero-recoverable finding on validation and test.

**The evaluation-coverage hole is permanent.** Sydney's 329 missing test patches
and Mumbai's 241 missing validation patches are ground Tessera does not cover, so
re-extraction cannot restore test-split comparability. The 191 recoverable
training patches are ordinary urban classes in London (111), Qingdao (26),
Guangzhou (22), Hong Kong (7) and Wuhan (6) — Shanghai now contributes none — and
of the 9,690 absent LCZ 17 patches, 9 are recoverable.

Truncation splits in two, and the second half is not what it looks like. 258 of
560 truncated training patches are now correctly rejected (and 17 of 17 on test).
The remaining **302 are still accepted, and the coverage test is right about
them**: 294 (97.4%) straddle a UTM zone boundary and all 302 span multiple tiles.
The ground is covered; the truncation happens downstream in `crop_patch`'s
multi-tile mosaic — the known multi-UTM-zone defect, not anything the footprint
fix touches. Their shapes show it (full extent on one axis, 5–8 px on the other)
and their cities are the seams: London, Guangzhou, Hong Kong (114°E), Qingdao and
Shanghai (120°E). **A re-extraction on today's code would reproduce those 302
rather than remove them.**

### Verification

| check | result |
|---|---|
| `pytest` | **303 passed, 1 skipped** (285 + 18 new manifest tests) |
| `--patch-manifest` unset | returns the item-list **object itself** on the real 400,673-item list |
| manifest filtering | 341,754 / 23,878 / 23,852 kept, matching the parquet exactly; order preserved |
| manifest reproducibility | second run byte-identical, sha256 `ad7fdae3…` unchanged |
| independent recomputation | 389,484 members, **set-identical** to the manifest |
| flag attribution | every non-member has a failing family; every member passes all three |
| smoke (`--preset nano`, Nairobi, manifest) | exit 0; drops 0 patches, as the audit predicts for Nairobi |
| checkpoint | carries `patch_manifest_sha256` beside the five provenance fields and `max_invalid_frac`; loads under `weights_only=True` |
| 2.0d wrote nothing | Tessera extraction dir 342,944 files before and after |
| **GATE 1 regression** | md5 `7c2222b04ad830fe0c08eb4ee686df51` — **unchanged** |

### Behaviour changes to be aware of

- **`--patch-manifest` is new and unset by default.** Unset reproduces current
  behaviour exactly (native per-family coverage); `filter_by_manifest(items,
  None)` returns the input object, which is what makes Task 2.1's anchor and
  every Arm B run provably unfiltered.
- The manifest applies to **train, val and test alike**. Restricting only
  training would report accuracy on patches the model was never allowed to learn
  from.
- Patches outside the manifest's universe (unlabeled and pseudo-label pools) are
  **kept with a warning**, matching `--max-invalid-frac`'s rule, so the filter
  never becomes a silent second coverage restriction.
- `run_cfg` and the checkpoint gain `patch_manifest` and
  `patch_manifest_sha256`, so Arm A and Arm B are distinguishable in W&B and a
  manifest rebuilt with different thresholds under the same filename is caught.

### Open items

1. ~~**The multi-UTM-zone `crop_patch` defect**~~ **Scoped by Amendment B4
   below**: 22.1% of zone-straddling patches come back truncated, all of them in
   the training split. Still out of Phase 2 scope to *fix*; still a GATE 3 input.
   What remains unmeasured is what it costs the other two families.
2. **Whether Arm B should use `--max-invalid-frac 0.25 --min-native-frac 0.5`
   per family as Rev A specifies** is already settled; noted only because 2.0c
   shows the nodata criterion does independent work on just 178 training patches
   once coverage is held common, so Arm A's two criteria are nearly the same
   filter while Arm B's are not.

### GATE 2.0 status

Reached. Tasks 2.1, 2.1b, 2.1b-iii and 2.1c complete; Tasks 2.2-2.5 not started.

*Updated 2026-09-04.* When this line was first written, 2.1b-iii and 2.1c were
unlaunched. Both have since run to completion — see the two sections at the end
of this file.

---

### Amendment B4 — The multi-zone mosaic defect, scoped (measure only)

Full artefacts: `diagnostics/mosaic_scope.md` / `diagnostics/mosaic_scope.json`.

Task 2.0d found 294 of the 302 truncated-but-accepted patches at a UTM zone seam.
That is a numerator without a denominator — it says truncated patches sit at
seams, not that sitting at a seam truncates a patch. B4 supplies the denominator
by scanning all 390,680 `tesserav1.1_global` patches on disk instead of only the
failures.

| population | n | truncated | rate |
|---|---|---|---|
| all on disk | 390,680 | 320 | 0.08% |
| single tile | 353,386 | 149 | 0.04% |
| multiple tiles | 37,294 | 171 | 0.46% |
| multiple tiles, **one** zone | 36,534 | 3 | 0.01% |
| **straddling a zone boundary** | **760** | **168** | **22.11%** |

**Of the 760 patches that straddle a UTM zone boundary, 168 come back truncated —
22.1%, against 0.01% for patches that span multiple tiles within a single zone.**

That contrast is the result. `merge_multi_crs` is implicated and `numpy_mosaic`
is essentially clean, but straddling is **not on its own sufficient**: a further
trigger selects which 22% fail, and identifying it is the prerequisite before
Phase 4 can judge its map-production exposure. Read the other way, 52.5% of all
truncated patches straddle a zone and 53.4% span multiple tiles — the rest are
ordinary tile-edge coverage failures, a separate phenomenon.

Two things bound the risk:

- **All 760 straddling patches are in the training split.** Validation and
  testing contain none, so the defect cannot reach any Phase 2 evaluation metric
  by any route.
- The manifest already excludes them via `native_frac >= 0.5`, so Arm A is
  unaffected regardless.

By city, all at the seams a UTM zone predicts: London 271 straddling / 75
truncated (27.7%), Guangzhou 139 / 24 (17.3%), Hong Kong 68 / 16 (23.5%),
Qingdao 49 / 11 (22.4%), Wuhan 20 / 1 (5.0%).

Rev B also asks whether the truncated patches that span tiles *without* crossing
a zone share a property, which would indicate a second mechanism. There are
three, and they are strikingly uniform: all Shanghai, all training, all exactly
two tiles, all cropped to `7x33`. None touch the corrupt tile. Too few to
generalise from, and `numpy_mosaic`'s 0.01% rate argues against a second
systematic mechanism.

Definition note: "spans multiple tiles" is taken from what the extractor does —
`extract_so2sat_embeddings` queries the STRtree with no predicate and passes
every bounding-box candidate to `crop_patch`. The table uses truly-intersecting
tiles, since `crop_patch` routes on how many clips come back non-empty; under the
extractor's looser bbox definition the ratio is 19.7% (168 of 852). Under Phase
1.75's stricter 0.85-per-side truncation rule it is 38.9% (296 of 760).

**Nothing was fixed.** Rev B is explicit that the mosaic is not repaired in
Phase 2; this is a GATE 3 input beside the re-extraction recovery count.

### Task 2.1 — Reproduce the pre-fix baseline

Launcher `run_phase2_anchor.sh`. Three seeds of the opt3 recipe on
`tesserav1.1_global` with the pre-fix flags — `--normalize none --nodata-mode
zero --max-invalid-frac 1.0`, **native per-family coverage, no manifest** —
against which every later Phase 2 number is measured.

Metrics ordered macro-F1 first per Amendment B3.

| seed | epochs | best val_kappa (epoch) | macro-F1 | OA | kappa | macro acc |
|---|---|---|---|---|---|---|
| 0 | 12 | 0.5667 (2) | 0.5641 | 0.6409 | 0.6097 | 0.5822 |
| 1 | 12 | 0.5857 (2) | 0.5460 | 0.6497 | 0.6175 | 0.5690 |
| 2 | 25 | 0.5892 (15) | 0.5651 | 0.6438 | 0.6111 | 0.5904 |
| **mean ± sd** | | | **0.5584 ± 0.0108** | **0.6448 ± 0.0045** | **0.6128 ± 0.0042** | **0.5805 ± 0.0108** |

W&B `p2-anchor-tessera-seed{0,1,2}` (`p3x6xm0v`, `vh8rzsee`, `49tr6tzw`).

#### The comparison is against three historical runs, not one number

The 0.6190 anchor is not alone in W&B: two further pre-fix Tessera runs with the
same flags already existed, so the pre-fix baseline is itself a distribution.

| run (pre-Phase-1) | epochs | best val_kappa (epoch) | macro-F1 | OA | kappa |
|---|---|---|---|---|---|
| `opt3-lr5e-4-warmup3` | 17 | 0.5747 (7) | 0.5652 | 0.6514 | 0.6190 |
| `opt3-tessera-seed1` | 12 | 0.5892 (2) | 0.5586 | 0.6586 | 0.6268 |
| `opt3-tessera-seed2` | 14 | 0.5869 (4) | 0.5634 | 0.6484 | 0.6171 |
| **mean ± sd** | | | **0.5624 ± 0.0034** | **0.6528 ± 0.0052** | **0.6210 ± 0.0051** |

Early stopping between epochs 12 and 25, with val_kappa peaking in the first
handful and training loss still falling, is the **normal shape of this recipe**,
not a failure — the historical runs stopped at 12, 14 and 17. Seed 0's stop at
epoch 12 with its peak at epoch 2 matches `opt3-tessera-seed1` almost exactly.

#### Verdict: reproduced within seed noise, but not by Rev A's literal test

Rev A asks whether the existing 0.6190 "falls inside" mean ± std. **It does
not** — it sits **+1.50 sd** above the Task 2.1 mean, inside a 2 sd interval
([0.6044, 0.6211]) but outside 1 sd ([0.6086, 0.6169]). Stated plainly rather
than widened to 2 sd and declared a pass.

Against the full historical distribution, no metric differs significantly at
n = 3 per side (Welch):

| metric | Task 2.1 | historical | difference | p |
|---|---|---|---|---|
| macro-F1 | 0.5584 ± 0.0108 | 0.5624 ± 0.0034 | −0.0040 | 0.593 |
| OA | 0.6448 ± 0.0045 | 0.6528 ± 0.0052 | −0.0080 | 0.116 |
| kappa | 0.6128 ± 0.0042 | 0.6210 ± 0.0051 | −0.0082 | 0.101 |

So the honest reading is: **a consistent ~0.8-point shortfall on kappa and OA
that n = 3 cannot distinguish from seed noise**, and a macro-F1 gap of 0.4
points that is nowhere near significant. Under B3, macro-F1 is the headline
metric, and it is the one that agrees best.

No mechanism is available to explain a real shift. The flags reproduce the old
behaviour by construction (`--normalize none` skips the stats pass entirely,
`--nodata-mode zero` restores zero-filling, σ 0.05 is absolute under
`--normalize none`); `tests/test_augment_distribution.py` shows the augmentation
is distributionally unchanged; the extracted npys are byte-identical to those the
historical runs read (342,944 files, untouched); and the `patch_id` collision fix
predates the original run (2026-06-10 against 2026-06-16), so both sides are on
the corrected split.

Two caveats belong with these numbers:

- **The historical runs' seeds are not recorded** — `seed` is absent from all
  three configs, so their spread mixes seed variation with ordinary run-to-run
  nondeterminism, and it cannot be assumed they used three distinct seeds. Task
  2.1's three are explicitly 0, 1 and 2.
- **n = 3 per side is weak.** A −0.008 shift at p ≈ 0.1 is exactly the regime
  where more seeds would resolve the question and three cannot.

**The band every later improvement must clear.** Pooling all six runs carrying
pre-fix flags gives **kappa 0.6169 ± 0.0061**, range [0.6097, 0.6268]. That is
the more defensible anchor than either triple alone, and it is the number Phase 2
improvements should be measured against.

#### Verification

| check | result |
|---|---|
| `pytest` | **319 passed, 1 skipped** (303 + 12 augmentation + 4 tile-name) |
| split sizes, all three runs | **342,944 / 23,878 / 23,858** — the native counts, not the manifest's 341,754 / 23,878 / 23,852 |
| W&B config, all three | `patch_manifest: None`, `patch_manifest_sha256: None`, `max_invalid_frac: 1`, `normalize: none`, `nodata_mode: zero`, `noise_sigma: 0.05`, `seed: 0/1/2` |
| checkpoints, all three | carry `normalize`, `max_invalid_frac`, `patch_manifest_sha256` and the five provenance fields; load under `weights_only=True` |
| the `--normalize none` warning | emitted verbatim in every run, as intended for a deliberate ablation |
| chain | three runs, all exit 0 |
| B4 wrote nothing | Tessera extraction dir 342,944 files before and after |
| **GATE 1 regression** | md5 `7c2222b04ad830fe0c08eb4ee686df51` — **unchanged** |
| pre-registration ordering | B2 committed 22:58:22, first run started 22:59:10 |

#### The augmentation is distributionally unchanged

`f45fd80` replaced a per-sample loop with batched tensor ops, so a fixed seed no
longer reproduces the old draw sequence and the anchor can only be held to
**seed-level** agreement with kappa 0.6190. `tests/test_augment_distribution.py`
pins that this is an RNG-stream change and not a semantics change, comparing the
current implementation against the pre-Phase-1 one vendored from `e12c7c2`:

| property | instrument | result |
|---|---|---|
| values, pooled | KS, 768,000 per side | D = 4.60e-04, **p = 1.0000** |
| values, per channel | KS across a 250× scale range | p ≥ 0.982 |
| geometry | frequency of the 8 dihedral transforms | uniform in both; χ² 5.68 and 2.87 on df 7 |
| noise gate | application rate | 0.4997 vs 0.5047 |
| noise magnitude | KS on the perturbations | p = 0.985; σ 0.05002 vs 0.05004 |
| **RNG stream** | equality from an identical seed | **differs — the negative control** |

Geometry needs its own instrument because a pooled KS is blind to it: flips and
rotations permute pixel positions, and the pooled distribution is invariant to
permutation. Every test seeds `torch` explicitly so the p-values are fixed rather
than resampled per run.

---

### Task 2.1b — Two named mechanisms for the shortfall, both excluded

Rev C names two things the GATE 2.1 verification could not have detected and blocks
Task 2.2 on both. Neither needed a training run. **Both come back clean, and the
~0.8-point shortfall therefore stands unexplained.**

#### 2.1b-i — Augmentation independence within a batch

GATE 1 described the Phase 1 change as "one batched draw instead of N scalar draws",
which reads two ways. `torch.rand(n)` keeps per-sample randomness; `torch.rand(1)`
broadcast hands every sample in a batch the **same** transform, collapsing
augmentation diversity per epoch from 8^B states to 8. Every test committed with
Task 2.1 passes under both, because the marginal distribution of augmented values is
identical either way — that is precisely why the KS results above could not settle it.

`src/training/augment.py:69-71` draws length-`n` tensors, so the source says
per-sample. Measured rather than read off the source, by recovering the transform
each sample **actually received** (distinct-pixel inputs, exact match against the 8
dihedral elements) so a correct draw that is broadcast during application would also
be caught:

| measurement | old (pre-Phase-1) | new (current) |
|---|---|---|
| distinct `(hflip, vflip, rot_k)` per batch of 64, mean of 16 | 15.73 | 15.72 |
| distinct **dihedral elements** per batch of 64, mean of 8 | 8.000 | **8.000** |
| joint over 1000 batches | all 16 states, 0.0601–0.0646 | all 16, 0.0608–0.0643 |
| within-batch pairwise agreement, 200 batches (chance = 0.1250) | 0.1254 | **0.1242** |
| noise gate, per-batch fraction noised | — | mean 0.5016, range 0.312–0.703 |
| noise gate, batches at exactly 0.0 or 1.0 | — | **0 of 1000** |

All four draws — hflip, vflip, rot_k and the noise gate — are per-sample.
**The mechanism is excluded.** Pinned by three new tests in
`tests/test_augment_distribution.py` (`2de495c`), each verified to fail against a
deliberately broadcast implementation and to pass at six seeds.

Two honest notes on this result:

- `test_every_dihedral_transform_is_reachable_and_equally_likely`, committed with
  Task 2.1, **would already have failed** under broadcast: it asserts all 8 transform
  counts are non-zero from a single 4000-sample call. The mechanism was excluded
  before Rev C proposed it. It was not framed that way, and the new tests measure it
  at the real batch size and add the within-batch dimension, so they still earn their
  place — but the exclusion is not new evidence.
- Rev C specified "a chi-square test of independence between sample index and
  augmentation state". That test was written, measured and **dropped**. It does not
  detect broadcast — verified against the broken implementation, where it *passes*,
  because broadcast makes samples dependent on each other and not on their position,
  so every position keeps the same marginal distribution. It is also flaky: a 64x8
  table over 200 batches leaves ~25 counts per cell and the old path returned
  p = 0.0035 at one of four seeds tried. Pairwise agreement is the statistic that
  separates the two readings; the reasoning is recorded in the test file.

#### 2.1b-ii — `Path.stem` tile-name collisions

The collision is real and larger than "truncation" suggests. On a 0.1° grid,
`grid_0.55_52.05` through `grid_0.55_52.95` all stem to `grid_0.55_52` — ten-way:

| family | tile dirs | distinct names | distinct stems | collisions |
|---|---|---|---|---|
| `tesserav1.1_global` | 8,108 | 8,108 | **1,546** | 6,562 |
| `tesserav2` | 40,075 | 40,075 | **23,938** | 16,137 |

Every `.stem` in the repository, classified:

| site | subject | class |
|---|---|---|
| `diagnostics/reextraction_scope.py:76-80` | tile | diagnostic — uses `tile_index_name` since `e750f8e` |
| `diagnostics/mosaic_scope.py:73-81` | tile | diagnostic — uses `tile_index_name` |
| `datasets/tiles.py:47` | tile | inside `tile_index_name`, geoinfo `.tiff` branch (no fractional suffix) |
| `infer_roi.py:595` | **output** GeoTIFF filename | not a tile |
| `osm_lcz_relabel.py:362,426` | output filename, plot title | not a tile |
| `embedding_explorer.py:80` | parquet UI label | not a tile |
| `datasets/so2sat.py:80,414,615`, `pack_patches.py:98`, `knn_baseline.py:401`, `embedding_projection.py:90`, `diagnostics/embedding_stats.py:113`, `download_missing_coop_tiles.py:50` | `patch_NNNNNN.npy` | patch id — 342,944 files, **0 stem collisions**, 0 filenames with an extra dot |

**No consumer is in the data path**, and four independent lines of evidence say the
truncated name never reached it:

- extraction resolves tiles geometrically: `tree.query(patch_geom)` → positions →
  `tile_paths[i]` → `crop_patch` (`extract_so2sat_embeddings.py:219-238`). No name is
  formed at any point. `infer_roi.py:439-445` uses the same path; its `.name` appears
  only in log lines.
- `open_tile` routes on `path.is_dir()`, and `_open_tile_tessera_npy_dir` reads
  `npy_dir.name` — the full directory name (`datasets/tiles.py:457`).
- git history: `.stem` has **never** appeared in `datasets/tiles.py` before `e750f8e`
  (the commit that added `tile_index_name` and documented stem as wrong), and has
  never appeared in `extract_so2sat_embeddings.py` at all.
- `data/tessera_v1.1_global_2017_tiles.gpkg` carries all 8,108 **full** names, 0
  truncated.

**Verdict: no patch could have resolved to a neighbouring tile; 0 patches affected.**
The bug's entire blast radius was the two diagnostics, both already fixed at
`e750f8e`. Rev C's stop condition — counts differ **and** a consumer is in the data
path — is not met: the counts differ, no consumer is in the data path. Task 2.2 is
not blocked by this. Pinned by a new test in `tests/test_tiles_open.py` (`f5c852c`)
requiring two stem-colliding tiles to stay two index entries 0.9° apart.

#### Where this leaves the shortfall

Both mechanisms Rev C named are excluded, so the ~0.8-point kappa/OA gap between the
new reproduction (0.6128 ± 0.0042) and the historical runs (0.6210 ± 0.0051) has no
identified cause. It remains not separable from noise at n=3 (Welch p = 0.10 for
kappa, 0.12 for OA, 0.59 for macro-F1).

Rev C's 2.1b-iii is therefore **unblocked**: four additional seeds (3–6) of the Task
2.1 configuration, taking the new side to n=7 for roughly 70% power against the fixed
historical n=3. Not launched — held for a decision on whether the GPU goes to this or
to Task 2.1c's learning-rate audit first.

Until it is resolved either way, the pooled six-run band **kappa 0.6169 ± 0.0061,
range [0.6097, 0.6268]** stands as the Phase 2 reference, with Rev C's caveat that
pooling assumes both sides are the same population — which is the thing under test.
It is conservative for setting a bar and must not be cited as evidence of equivalence.

#### Verification

| check | result |
|---|---|
| `pytest` | **323 passed, 1 skipped** (319 + 3 augmentation + 1 tile-index) |
| new augmentation tests vs a broadcast implementation | **3 of 3 fail**, as required |
| new augmentation tests at six seeds | pass at all six — not seed-luck |
| tile-index guard: two stem-colliding tiles | 2 distinct paths, 2 distinct names, footprints 0.9° apart |
| scope | only `tests/` and `RESULTS.md` touched; **`src/` byte-identical to `1534c08`** |
| Tessera extraction dir | 342,944 files, unchanged |
| GATE 1 regression md5 `7c2222b04ad830fe0c08eb4ee686df51` | unchanged **by construction** — see below |

The GATE 1 md5 is a function of `src/`, the `student-coop-v1` checkpoint and the
coop tiles, none of which this task touched, and `git diff 1534c08 HEAD -- src/` is
empty. It was not re-run: with a provably zero source diff a re-run cannot produce
information, only the appearance of it. Task 2.1's md5 came from an actual
invocation, and any task that does touch `src/` must re-run it rather than inherit
this reasoning.

---

### Tasks 2.1b-iii and 2.1c — paused on GPU contention (2026-08-19)

Pre-registered and launched; **paused after seed 3 of 2.1b-iii**, with nothing
concluded and nothing invalidated.

**Why.** The T4 is shared. Seed 3 ran at **55 min/epoch** — measured across five
consecutive epochs (59, 47, 51, 55, 61) — against the anchor's **9.1 min/epoch**,
a **6.0x slowdown**, with eight processes on the card from three users. The
anchor's 12-25 epoch range then implies ~14 h per run rather than ~2.5 h:

| | at anchor pace | at contended pace |
|---|---|---|
| 2.1b-iii, 4 runs | ~10 h | ~2.5 days |
| 2.1c, 21 runs | ~50 h | ~12 days |
| total | ~60-90 h | **~2 weeks** |

**What this does not affect.** Contention changes wall-clock only. Seed 3's
val_kappa trace is healthy and its best so far (0.5947 at epoch 5) is above every
anchor seed's best, so nothing about the comparison is compromised. Training is
seeded; a resumed run is the run that was planned.

**State at the pause.** Seed 3 was left to finish rather than killed, six hours
in; the chain wrapper was stopped so seeds 4-6 never started. 2.1c never
launched, so its pre-registration still precedes every run of it.

**Resuming.** `./run_phase2_1b_iii.sh` then `./run_phase2_1c.sh stage1`. Both
skip runs whose log carries the completion marker, so a resume picks up at seed 4
without redoing seed 3.

**A design note against my own work.** The chains carry a GPU admission gate that
blocks until 5 GB is free. It did what it was built for — it admitted seed 3 at
6,897 MiB free and would have prevented the OOM that concurrent chains would have
hit — but it gates the wrong resource. The binding constraint was SM time, which
no free-memory check detects. A gate that waits on utilisation as well would have
caught this before six hours went into one seed, and is the thing to add before
the next long chain.

**Resumed and completed (2026-08-27 → 08-31).** Contention cleared and both tasks
ran to completion under `run_chain_seg_then_phase2.sh` and
`run_chain_stage2_then_seg.sh`: anchor seeds 4-6 on 08-27/28, 2.1c stage 1 on
08-28/29, 2.1c stage 2 on 08-30/31. All 25 runs exited 0. Results below. The
GPU-gate design note stands — the gate still watches free memory, not SM time,
and nothing has been added to fix that.

---

### Task 2.1b-iii — Four more anchor seeds; the shortfall does not survive them

Seeds 3-6 of the Task 2.1 anchor configuration (`--normalize none --nodata-mode
zero --max-invalid-frac 1.0`, native Tessera coverage, no manifest), taking the
new-code side to n=7 against the fixed historical n=3.

| run | seed | peak epoch | stop epoch | best val_kappa | macro-F1 | OA | kappa |
|---|---|---|---|---|---|---|---|
| `p2-anchor-tessera-seed0` | 0 | **2** | 12 | 0.5667 | 0.5641 | 0.6409 | 0.6097 |
| `p2-anchor-tessera-seed1` | 1 | **2** | 12 | 0.5857 | 0.5460 | 0.6497 | 0.6175 |
| `p2-anchor-tessera-seed2` | 2 | 15 | 25 | 0.5892 | 0.5651 | 0.6438 | 0.6111 |
| `p2-anchor-tessera-seed3` | 3 | 5 | 15 | 0.5947 | 0.5672 | 0.6602 | 0.6286 |
| `p2-anchor-tessera-seed4` | 4 | 16 | 26 | 0.5754 | 0.5527 | 0.6529 | 0.6218 |
| `p2-anchor-tessera-seed5` | 5 | 22 | 32 | 0.6027 | 0.5741 | 0.6597 | 0.6283 |
| `p2-anchor-tessera-seed6` | 6 | 19 | 29 | 0.5914 | 0.5483 | 0.6452 | 0.6130 |

Bold peak epoch = best checkpoint selected during warmup. Artefacts:
`diagnostics/schedule_audit_anchor.{json,md}`.

#### The gap closes as seeds are added

| metric | new code, n=7 | historical, n=3 | difference | Welch p |
|---|---|---|---|---|
| macro-F1 | 0.5597 ± 0.0106 | 0.5624 ± 0.0034 | -0.0027 | 0.556 |
| OA | 0.6503 ± 0.0077 | 0.6528 ± 0.0052 | -0.0025 | 0.579 |
| kappa | 0.6186 ± 0.0079 | 0.6210 ± 0.0051 | -0.0024 | 0.590 |

At n=3 the same comparison gave −0.0082 on kappa (p = 0.101) and −0.0080 on OA
(p = 0.116). At n=7 both shrink to −0.002 with p ≈ 0.6. **The ~0.8-point
shortfall was a small-sample artefact.** It did not merely fail to reach
significance with more data — the point estimate itself fell by about 70% once
four more draws were added, which is what a noise gap does and what a real
mechanism does not. Seeds 0-2 drew low: two of them (0 and 2) are the two lowest
kappas of the seven, and their mean of 0.6128 sits 0.0058 below the seven-seed
mean.

Consequently the new-code and pre-fix distributions are not distinguishable,
the Phase 1 fixes cost nothing measurable on this configuration, and the pooled
six-run reference band **kappa 0.6169 ± 0.0061** can now be replaced for
Phase 2 purposes by the seven-seed new-code band **kappa 0.6186 ± 0.0079,
range [0.6097, 0.6286]**, which no longer rests on the assumption that both
sides are one population.

#### Scoring the pre-registration

The pre-registration made bimodality the test and named a falsifier: *"a unimodal
peak-epoch distribution across n=7"*.

- **Falsifier not triggered.** Peak epochs are [2, 2, 5, 15, 16, 19, 22]. The
  widest gap between consecutive peaks is 10 epochs across a span of 20 — 50% of
  the span — splitting [2, 2, 5] from [15, 16, 19, 22]. The distribution stayed
  in two clusters. Seeds 4-6 all landed in the late cluster, seed 3 (peak 5)
  widened the early one.
- **The second prediction — "runs peaking during warmup score lower" — is not
  supported.** Direction is right, size is not: warmup-peaked runs (n=2) average
  kappa 0.6136 ± 0.0055 against 0.6206 ± 0.0083 for the rest (p = 0.284), and
  peak epoch does not track kappa across the seven (Spearman ρ = +0.342,
  p = 0.452). Seed 2 peaked at epoch 15 and still scored 0.6111, below the
  warmup-peaked seed 1's 0.6175.

So the pre-registered *mechanism* — a bimodal schedule that drags the early-peaking
draws down — is only half-evidenced: the bimodality is real, its consequence for
the metric is not visible at this n. That does not reopen the shortfall, because
the shortfall is what needed a cause and it is no longer there to explain. Per
the pre-registration's own instruction, **nothing further is chased**, and the
2 sd caveat Rev C attached to comparisons with published pre-fix numbers is
withdrawn.

---

### Task 2.1c — Learning-rate and schedule audit; `opt3` confirmed, the schedule hypothesis fails

21 runs: stage 1 sweeps `--lr` over five values at `--warmup-epochs 3`, stage 2
sweeps warmup over {0, 1} at the winning LR, 3 seeds each. The dropped
cosine-versus-cosine arm is recorded in the pre-registration above.

**Configuration note, and it matters for reading these numbers.** These runs are
on the **Task 2.2 Arm A** configuration — `--normalize channel --nodata-mode mask`
plus the Task 2.0 manifest — *not* the anchor's pre-fix flags. Arm A restricts to
23,852 test patches against the anchor's 24,188, so **nothing in this section is
directly comparable to the anchor band above**; the comparisons that matter here
are between the cells, which share a population exactly.

| run | lr | warmup | seed | peak epoch | stop | best val_kappa | macro-F1 | OA | kappa |
|---|---|---|---|---|---|---|---|---|---|
| `p2-1c-lr1e-4-w3-seed0` | 0.0001 | 3 | 0 | 15 | 25 | 0.5554 | 0.5163 | 0.6207 | 0.5859 |
| `p2-1c-lr1e-4-w3-seed1` | 0.0001 | 3 | 1 | **3** | 13 | 0.5783 | 0.5382 | 0.6379 | 0.6045 |
| `p2-1c-lr1e-4-w3-seed2` | 0.0001 | 3 | 2 | 6 | 16 | 0.5715 | 0.5647 | 0.6425 | 0.6109 |
| `p2-1c-lr2.5e-4-w3-seed0` | 0.00025 | 3 | 0 | 14 | 24 | 0.6016 | 0.5853 | 0.6702 | 0.6393 |
| `p2-1c-lr2.5e-4-w3-seed1` | 0.00025 | 3 | 1 | **3** | 13 | 0.6007 | 0.5590 | 0.6564 | 0.6255 |
| `p2-1c-lr2.5e-4-w3-seed2` | 0.00025 | 3 | 2 | 5 | 15 | 0.5700 | 0.5468 | 0.6234 | 0.5901 |
| `p2-1c-lr5e-4-w0-seed0` | 0.0005 | 0 | 0 | 1 | 11 | 0.5800 | 0.5301 | 0.6327 | 0.5988 |
| `p2-1c-lr5e-4-w0-seed1` | 0.0005 | 0 | 1 | 18 | 28 | 0.5720 | 0.5323 | 0.6359 | 0.6020 |
| `p2-1c-lr5e-4-w0-seed2` | 0.0005 | 0 | 2 | 8 | 18 | 0.5854 | 0.5690 | 0.6634 | 0.6319 |
| `p2-1c-lr5e-4-w1-seed0` | 0.0005 | 1 | 0 | 19 | 29 | 0.5691 | 0.5413 | 0.6351 | 0.6013 |
| `p2-1c-lr5e-4-w1-seed1` | 0.0005 | 1 | 1 | 2 | 12 | 0.5692 | 0.5354 | 0.6209 | 0.5884 |
| `p2-1c-lr5e-4-w1-seed2` | 0.0005 | 1 | 2 | 17 | 27 | 0.5555 | 0.5308 | 0.6334 | 0.5993 |
| `p2-1c-lr5e-4-w3-seed0` | 0.0005 | 3 | 0 | 7 | 17 | 0.5807 | 0.5539 | 0.6473 | 0.6145 |
| `p2-1c-lr5e-4-w3-seed1` | 0.0005 | 3 | 1 | **2** | 12 | 0.5952 | 0.5689 | 0.6595 | 0.6289 |
| `p2-1c-lr5e-4-w3-seed2` | 0.0005 | 3 | 2 | 10 | 20 | 0.6083 | 0.6047 | 0.6767 | 0.6479 |
| `p2-1c-lr1e-3-w3-seed0` | 0.001 | 3 | 0 | 12 | 22 | 0.5816 | 0.5555 | 0.6617 | 0.6307 |
| `p2-1c-lr1e-3-w3-seed1` | 0.001 | 3 | 1 | **2** | 12 | 0.5705 | 0.5599 | 0.6316 | 0.6004 |
| `p2-1c-lr1e-3-w3-seed2` | 0.001 | 3 | 2 | 6 | 16 | 0.5883 | 0.5644 | 0.6600 | 0.6296 |
| `p2-1c-lr5e-5-w3-seed0` | 5e-05 | 3 | 0 | 8 | 18 | 0.5500 | 0.5358 | 0.6096 | 0.5763 |
| `p2-1c-lr5e-5-w3-seed1` | 5e-05 | 3 | 1 | 4 | 14 | 0.5756 | 0.5469 | 0.6313 | 0.5983 |
| `p2-1c-lr5e-5-w3-seed2` | 5e-05 | 3 | 2 | 8 | 18 | 0.5781 | 0.5389 | 0.6272 | 0.5930 |

Artefacts: `diagnostics/schedule_audit_2_1c.{json,md}`.

#### The learning-rate sweep: `opt3` sits on the optimum

| lr (warmup 3) | peak epochs | mean peak | macro-F1 | OA | kappa |
|---|---|---|---|---|---|
| 5e-05 | 4, 8, 8 | 6.7 | 0.5405 ± 0.0057 | 0.6227 ± 0.0116 | 0.5892 ± 0.0115 |
| 0.0001 | 3, 6, 15 | 8.0 | 0.5397 ± 0.0242 | 0.6337 ± 0.0115 | 0.6004 ± 0.0129 |
| 0.00025 | 3, 5, 14 | 7.3 | 0.5637 ± 0.0196 | 0.6500 ± 0.0240 | 0.6183 ± 0.0254 |
| 0.0005 | 2, 7, 10 | 6.3 | 0.5758 ± 0.0261 | 0.6612 ± 0.0148 | 0.6304 ± 0.0167 |
| 0.001 | 2, 6, 12 | 6.7 | 0.5599 ± 0.0044 | 0.6511 ± 0.0169 | 0.6202 ± 0.0172 |

Single-peaked response across a 20× span, maximised at **5e-4** on all three
metrics simultaneously. Kappa and OA rise and fall monotonically around it;
macro-F1 has one inversion at the bottom of the range (0.5405 at 5e-5 against
0.5397 at 1e-4), far inside those cells' seed spread. The `opt3` learning rate,
adopted in June, is confirmed as the best of five. The curve is not flat:
dropping to 5e-5 costs 4.1 kappa points and doubling to 1e-3 costs 1.0.

#### The warmup arm

| warmup (lr 5e-4) | peak epochs | macro-F1 | OA | kappa |
|---|---|---|---|---|
| 0 | 1, 8, 18 | 0.5438 ± 0.0218 | 0.6440 ± 0.0169 | 0.6109 ± 0.0183 |
| 1 | 2, 17, 19 | 0.5358 ± 0.0053 | 0.6298 ± 0.0078 | 0.5963 ± 0.0069 |
| 3 | 2, 7, 10 | 0.5758 ± 0.0261 | 0.6612 ± 0.0148 | 0.6304 ± 0.0167 |

Warmup 3 wins on all three metrics, so `opt3`'s second half is confirmed too.
The ordering is non-monotonic — warmup 1 scores below warmup 0 — but the gap
(0.0146 kappa) is inside the seed spread of these cells (sd 0.0069-0.0183) and
should not be read as a finding about warmup 1 specifically.

#### Scoring the pre-registration: it fails, and the failure is informative

Rev C predicted: *"best val_kappa will occur at a later epoch under a lower LR,
and the seed-to-seed variance in peak epoch will narrow."*

**Neither half holds.** Mean peak epoch across the five learning rates is
6.7, 8.0, 7.3, 6.3, 6.7 — flat, with no trend over two decades of step size
(Spearman ρ = -0.126, p = 0.655, on the 15 warmup-3 runs). Peak-epoch
variance does not narrow at low LR either: sd is 2.31 at 5e-5 but 6.24 at 1e-4
and 5.86 at 2.5e-4, non-monotonic and dominated by one late-peaking seed per cell.
Every cell keeps at least one run peaking within the first six epochs.

Rev C attached a conditional to exactly this outcome:

> If a lower LR does not move the peak epoch later, the early peak is
> overfitting driven by capacity rather than step size, and the answer is
> regularization or a smaller model rather than a schedule change.

That branch is now the live one. **The early peak is not a schedule artefact and
no schedule change will fix it.** This also converges with two independent prior
results: the June capacity runs (resnet101/152 did not help) and the
clean-universe-260 regularization-regime analysis in
`docs/global_lcz_campaign_2026-07.md`. Three routes now converge on the same
conclusion — the ceiling on this recipe is regularization and label supply, not
optimisation and not capacity, so the levers left are the ones that change what
the model sees rather than how it descends. Acting on that is a Phase 3/4
question, not a Phase 2 one; Phase 2
keeps `opt3` unchanged, which is now an empirically defended choice rather than
an inherited one.

#### One incidental reading, flagged rather than claimed

The winning cell scores **kappa 0.6304 ± 0.0167** (best single run
0.6479), which sits above the anchor's seven-seed band. It is
tempting to read that as the Phase 1 fixes plus manifest restriction buying ~1.2
kappa points. **Do not.** The test populations differ (23,852 vs 24,188 patches,
the difference concentrated in LCZ 17 water), so the two numbers answer different
questions. Disentangling the training-arm effect from the evaluation-set effect
is precisely what Task 2.2's 2×2 exists to do, and this is at most a hint about
which way that grid will fall.

#### What this unblocks

Tasks 2.1, 2.1b, 2.1b-iii and 2.1c are complete and Phase 2's diagnostic
preamble is finished. **Task 2.2 is the next run**, and its last code
prerequisite is now closed.

`--min-native-frac` was the one Rev C item still missing from the training CLI —
`run_phase2_anchor.sh:18` recorded that Rev A's `0.0` was inert because the flag
did not exist, so Arm B could not be expressed. It exists now
(`datasets.so2sat.filter_by_native_fraction`, `patch_classification.py:179`),
reading the manifest's `native_frac_<family>` columns rather than remeasuring,
taking the **minimum** across sources on a fused run, and applying to training
and evaluation alike on the same reasoning as `--max-invalid-frac`. It is logged
to the W&B config and written into the checkpoint beside
`patch_manifest_sha256`. All three population flags are now present and
recorded, so an Arm A and an Arm B checkpoint are distinguishable after the fact.

| check | result |
|---|---|
| `pytest` | **445 passed, 2 skipped** (13 new in `tests/test_min_native_frac.py`) |
| default `0.0` returns the identical list object | yes — `assert out is items`, no parquet read |
| filter vs. a pandas count, 4,000 real manifest rows at 0.5 / 0.9 / 1.0 | exact match at all three |
| fused run takes the minimum across sources | exact match against pandas `min(axis=1)` |
| end-to-end `--min-native-frac 0.5` on Nairobi, nano preset | ran to completion; dropped 0 of 4,828 |
| is 0 right for Nairobi? | yes — Nairobi's minimum `native_frac` is 0.9412; Sydney, which Rev B named, has 6 patches below 0.5 |
| checkpoint provenance | `min_native_frac 0.5`, `patch_manifest_sha256 ad7fdae3…` — matches Rev B's recorded hash |

The `pytest` baseline moved from the 323/1 recorded at GATE 2 because the
segmentation foundation work (`docs/so2sat_segmentation_2026-08.md` §8) added its suites in
the interim; 432/2 of the current count predate this task.

## PLAN-multitemporal — Stage 1 gates S1.0 / S1.1 / S1.2 (2026-10-23/24)

Full report: `docs/multitemporal_stage1_gates.md`. Branch `multitemporal/stage1`. OSM deferred. Scope shrunk to the
/maps quota (8 TiB, ~330 GB free): scales of every label window, culture-10 2017 embeddings, streamed patch samples.

- **S1.0.2** downloaded v1.1 (`tesserav1.1_dclimate`) **2017 is incomplete and unflagged**: labelled px valid So2Sat
  0.715, WUDAPT 0.680 (Jakarta 0.20, Guangzhou 0.45); 2018–2024 0.96–0.99. Pre-registration (≥ 95%) fails for 2017 only.
  Water is embedded (G 0.98–0.997 valid from 2019); NaN = missing data; no +inf.
- **S1.0.3** zone straddling impossible by construction (one zone per window); 0.16% of labelled px near a zone edge.
- **S1.0.4** vs cambridge `tesserav1.1_global` 2017: matched-channel r 0.66, linear R² 0.75 → distinct products,
  partly shared basis; no past v1.1 number carries over (D0).
- **S1.0.5** same product across years: matched r 0.84 / 0.81 / 0.77 (2018 / 2021 / 2024), best match = matched channel,
  std ratio ≈ 1 → one basis; no year stopped.
- **S1.0.6** LCZ G drift: norm stable (median 13.7–14.2); cosine distance to 2017 flat 2018–21 (0.054–0.062), step in
  2022 (0.072, p90 0.175), eases 2023–25.
- **S1.1** split design run on real WUDAPT (`data/global_split_design/`): test B 158 blocks / 319 AOIs / 24,447 km²,
  val 150 blocks; test-B stratum L1 0.30, distance KS 0.35, no class/year deficits. Awaiting sign-off.
- **S1.2** label build v1 (`diagnostics/multitemporal_labels/report_v1.md`): WUDAPT 634k → 171k polygons; So2Sat 173 M px,
  WUDAPT 288 M px; similarity gate 0.67 sends 25% of voted px from set to unlabelled. E3 veto pending (needs the dClimate
  teacher, which needs the deferred training embeddings).
- **Revision 2026-10-26 — move to 2018.** Coop tiles and all `tesserav1.1_global` extractions deleted (user); full
  2018 plan downloaded (28,034 windows, 1.73 TB, verify 0 mismatches). Labelled px valid 0.980; every year ≥ 0.966
  (pre-registration passes); test A at 2018 pooled 0.975 (Jakarta 0.997, Guangzhou 0.887). Labels v2 built.
- **dClimate patch baseline (2018, MobileNet-small, 3 seeds): test κ 0.6265 ± 0.0027** (0.6267 / 0.6290 / 0.6237;
  κ_w 0.806, OA 0.657); within the v2 band (0.639 ± 0.022). R0 reference for this product.
- **E3 veto** (seed-0 teacher, τ = q0.10 of p(true) on So2Sat val 2018 = 0.040): 20.3% of 115,026 train polygons
  vetoed, flat over label years (0.14–0.22) but class-skewed (LCZ 7 0.63, 13 0.56, 15 0.47 vs 8/17 0.04). Labels v3:
  WUDAPT 287 → 254 M px (LCZ 15 −53%, 7 −36%, 13 −31%). Per-class τ proposed as an open decision.
- **Per-class τ (labels v4, 2026-10-27)**: 22.3% vetoed; it does NOT fix LCZ 7 / 15 (0.68 / 0.63 vetoed), because
  τ_7 / τ_15 (0.052 / 0.058) exceed the global τ, while WUDAPT 7 / 15 polygons score far lower (median p 0.029 / 0.042):
  So2Sat-vs-WUDAPT shift or label noise. Rescues 13 / 6 / 12, costs 11 (−17% px) / 14 / 8. WUDAPT px −12% vs v2.
- **Veto vs So2Sat val** (843 overlapping WUDAPT cores, `veto_vs_so2sat.md`): pooled, the veto catches disagreement
  (vetoed 6.1% agreeing vs 28.3% disagreeing, global τ; per-class 8.0% vs 33.3%; AUC 0.79). **LCZ 7 shows none**
  (AUC 0.46, n = 29; vetoes follow the city: Guangzhou 6/6 agreeing vetoed, Nairobi 0/14), so its training-set veto
  is likely teacher shift, not WUDAPT error. LCZ 15 n = 8, inconclusive.
- **Labels v5 (current)**: per-class τ with LCZ 7 exempt; 20.8% vetoed; WUDAPT 253 M px (−12% vs v2), LCZ 7 +11%,
  LCZ 15 −68%.
- **GATE S1.2 decided (2026-10-27)**: labels v5 at set-similarity threshold 0.67 (hard 0.50 / set 0.21 / unlabelled 0.30
  of voted px). All stage-1 gates (S1.0–S1.2) are now decided.
- **GATE S1.3 ladder (2026-10-28)**, after **Amendment 1**: the registered recipe double-balanced classes (test A κ ~0.36–0.41). The fix was chosen on val only: no class weights, and the selector is the mean of WUDAPT-val and So2Sat-val κ_w. Results, U-Net small, 3 seeds:
  - **R1 → R2 (+WUDAPT) KEPT**: test B mean city κ 0.407 → **0.530** (CI half-width 0.026); test A κ 0.541 → **0.654 ± 0.018**, with all 10 test-A cities improving. That is on par with or slightly above the dClimate patch classifier (0.6265).
  - **R5a ε 0.1 NOT KEPT**: test B +0.004; test A −0.011.
  - **U-Net medium is worse** than small.
  - **A1 (train at 2024)**: test B unchanged (+0.002); test A −0.042 (CI excludes 0). Year matching matters when the test year is fixed.
  - Full table: `docs/multitemporal_stage1_gates.md`.
- **GATE S1 (2026-10-28): all three go criteria met.** Measured on the same 17,335 test-B polygons:
  - **R2 against the classifier:**
    - Test B mean city κ: R2 0.531 ± 0.007 vs the dClimate patch classifier 0.457 ± 0.011.
    - Test A: 0.654 vs 0.6265.
  - **Ensembles:** the 3-seed R2 ensemble scores 0.549 on test B and 0.675 on test A.
  - **External product:** the Demuzere 2022 map scores 0.486 on test B and 0.601 on test A.
  - **Regions and climates:** segmentation beats the classifier in every region and Köppen group.
    - The weak strata are Africa, Asia-South and Asia-West (~0.43) and Köppen A (0.40).
    - America-Central is 0.272: 2 cities and 398 training polygons, so label scarcity explains it.
  - **LORO / LOKO:** holding a group out costs 0–9 κ; Köppen D costs 11.
  - **Maps (S1.5):**
    - The pooling bake-off picked **100 m gaussian** over the expected soft (+1.2 κ at 100 m).
    - Temperature T = 0.91.
    - 20 representative maps were made (full 2024 mapping on hold).
    - **The maps show cell-edge seams** (edge change-rate ratio median 1.09, up to 2.6×). The cause is per-cell inference with no halo; fix that before multi-year maps.
  - Full readout: `docs/multitemporal_stage1_gates.md` § GATE S1 and `diagnostics/multitemporal_s14/report.md`.

- **Stage 2, 2026-10-29** (`docs/multitemporal_stage2_gates.md`):
  - **Seam halo fix** in `infer_roi` (`--cell-halo-px`, default half a window). On all 20 stage-1 maps the worst seam ratio drops 2.57 → 1.24 (Dar es Salaam 2.57 → 1.02); the median goes 1.086 → 1.077. The ~8% median excess left is not in the embeddings (edge/control jump 0.99), so it comes from the output path; to check before S2.4.
  - **S2.1 OSM-history stability rule:** the rule extends 7.6% of the 566,682 label units (R2 27.7k, R1 12.3k, R3 3.0k). R4 abstains on 40%. 0.51 TB of extra-year windows fetched. **GATE S2.1 open:** the 294-site manual precision check is pending.
  - **S2.2 drift on 3,310 stable units:**
    - cosine distance to 2018 goes 0.049 → 0.075, with the S1B step in 2022;
    - the stage-1 model flips 6–9% of stable units per year pair, and 20% at least once over 2018–25;
    - affine alignment onto 2018 cuts flips 15% but costs ~1.5 accuracy points; channel normalisation does nothing; neither is adopted.

- **GATE S2.1 decided, 2026-10-31:**
  - Manual check (294 sites): R1 0.930, R2 0.930, R3 0.926.
  - Tightened: R1 + embedding veto (0.968), R2 on LCZ 1–8, R3 without industrial. 6.6% of units extended.
- **S2.3 rounds 1+2, 2026-11-01** (3-seed ensembles vs R2: test B 0.549 / test A 0.675 / stable-site flip rate 0.100):
  - R4 v2: 0.566 / 0.666 / 0.110.
  - R4b v2 λ 0.1: 0.563 / 0.662 / 0.089, with stable-site acc −0.019.
  - R4b λ 0.3: test A −0.059, not kept.
  - Year jitter alone does not cut flips; only the consistency term does.
  - Candidate: R4b v2 λ 0.1, to be decided against R2 on HMM-smoothed series in S2.4.
- **S2.4 HMM sweep on label units, 2026-11-01** (`diagnostics/multitemporal_s24/report.md`):
  - **Plan stay range 0.95–0.99 kills all change** (0/21 verified changes survive). The revisit pairs cannot rank settings: raw recall 0.24 vs 0.175 false.
  - **Pick: built → bare "clearing" moves + stay 0.5.** For R4b, stable units ever changing go 0.215 → 0.012 at equal accuracy (0.726); verified changes 4/21 kept, 0/273 false (R2: 2/273).
  - Fixed an LCZ-1 row-normalisation bug that let paths launder implausible moves.
  - Maps for both models launched; the stay can be re-decoded from the saved probabilities.
- **GATE S2.4 yearly maps, 2026-11-03** (`diagnostics/multitemporal_s24/maps_report.md`). 15 AOIs × 2018–2025 × {R2, R4b}; HMM clearing, stay 0.5.
  - **Label-year kappa, raw → HMM:**
    - culture-10: R2 0.658 → **0.674**; R4b 0.643 → 0.667.
    - test B: R2 0.517 → **0.524**; R4b 0.516 → 0.522.
    - The HMM hurts low-kappa AOIs (Mumbai, Phoenix, Río Piedras).
  - **Per-year target (no year below label year −0.03):**
    - Raw maps fail it. Culture-10 dips about −0.07 in 2019 and 2023.
    - HMM maps pass: worst −0.009 (R2) / −0.012 (R4b).
    - The stable-unit curve is composition-dominated (n 0–900 per year), so it cannot be used.
  - **Cells ever changing:** raw median 44% → HMM 0.8% (R2) / 0.7% (R4b). The stay curve is smooth (0.3: 3%; 0.9: 0.1%).
  - **Runtime:** median 12.8 min per AOI-year (3.7–32 min, area-bound streaming); about 34 h per model.
  - Dortmund 2024/25 store timeouts had been masked by an rc-capture bug; fixed with a retry loop.
  - **Recommendation: R2 + HMM.** After smoothing, R4b's consistency term adds nothing and costs 0.2–0.7 kappa points.
  - **Decided by the user 2026-11-03: R2 + HMM (clearing, stay 0.5).**
  - **Paired per-year check**, on the same S2.1-stable units on both maps (target Δκ ≥ −0.03):
    - HMM Δ = 0 every year: no stable unit flips.
    - Raw R2: culture-10 −0.053 (2019) and −0.049 (2023); test B within ±0.011.
    - Raw R4b drifts more: culture-10 down to −0.129 (2024).
- **S2.4 conservative change, 2026-11-03 (user: maps changed where the ground had not).** The default is now stay 0.8, `conservative` moves (no natural↔natural swaps except water, no moves between classes ≥ 0.67 Bechtel-similar) and change patches < 9 ha reverted.
  - Raw maps are now `<city>_<year>_raw*`. The product `_hmm.tif` gets PNGs, a change map, and, for R2, a 10 m smoothed version.
  - **R2 cells ever changing 2018–25, median over AOIs:** 44% raw → 1.0% previous → **0.16%** (max Phoenix 1.3%, Munich 0.01%).
  - **κ unchanged:** 0.673 / 0.524. Paired per-year Δκ = 0.
  - **Verified sites:** 3/21 changes kept, 0/273 false. Stable units ever changing 0.7%.
- **S2.4 growth allowed, 2026-11-03 (user's second map check: too strict, some cities barely changed).** The 0.67 gate also blocked urban-fringe moves (B, C → 9; A, B → 6).
  - The default is now `growth` moves (conservative, but natural → built is never similarity-gated), stay 0.6, change patches ≥ 9 ha.
  - **R2 cells ever changing 2018–25, median over AOIs:** 0.16% → **0.41%**. Nairobi 1.25%, Dar es Salaam 0.5%, Munich 0.02%.
  - **κ unchanged:** 0.673 / 0.524. Paired per-year Δκ = 0.
  - **Verified sites:** 3/21 kept, 2/273 false. Stable units ever changing 1.2%.
  - **Rejected:** opening the gate to 0.8 brings back single-year mass 7 → 3 (drift). Details: `docs/multitemporal_stage2_gates.md`.
- **S2.5 checks and change sample, 2026-11-03/04** (`diagnostics/multitemporal_s25/`; user: the 15 areas plus areas that likely changed; GHSL/Open Buildings comparators deferred, being AI products with their own errors).
  - **Per-year κ** (test-B polygons at their own label year, R2 HMM): 0.531–0.654; worst 2020, −0.028 vs 2018, within the 0.03 target. Paired check on S2.1-stable units: HMM Δκ = 0 every year.
  - **Per-area spread:** culture-10 0.673 ± 0.193, test B 0.524 ± 0.183, the same as stage 1.
  - **Flip rate on stable cells:** HMM 0–0.22% per year pair (0 in 2021→22) against 4.5–17.6% raw.
  - **So2Sat vs WUDAPT agreement:** 0.936 where S2.1 shows the patch stable to the WUDAPT year, against 0.859 where it cannot. Part of the disagreement is real change.
  - **12 enriched areas** with documented change (new capitals, airports, demolitions, lake infill) mapped with the same model and settings: 96 area-years, about 10,300 km².
  - **Blind stratified sample of 300 sites** (Olofsson 2014): 9 strata including "held back" (raw maps agree on a change the HMM kept stable), representative and enriched reported apart, 500 m from training labels. Awaiting the user's labels; `estimate` then gives user's/producer's accuracy and area-adjusted change.
- **S2.5 smoothing calibration, 2026-11-09** (user: the HMM's numbers should come from data; `diagnostics/multitemporal_s25/report_calibration.md`).
  - **Bar decoding** (one penalty per plausible move, in nats) replaces `stay` and its even split. The bar is read off ground that did not change 2018–2025 (val/test S2.1-stable units and the user's verified unchanged sites).
  - **False change on verified-stable ground:** 0.74% at bar 1, 0.25% at bar 2, 0 at bar 3 (current setting 0.37%). The LCZ 9/10 fringe needs 1.5–3 nats for 1%. Water never changes spuriously.
  - **Maps:** median cells changing 1.75% (bar 1), 0.62% (bar 2), 0.36% (bar 3), 0.41% now. Label-year κ unchanged at every bar.
  - **Proposed bar 2; not adopted.** GATE S2.5 chooses among current / bar 1 / 2 / 3 on the change sheet.

## PLAN-multitemporal — Stage 3 S3.0–S3.2 (2026-11-09/10)

Full report: `docs/multitemporal_stage3_gates.md`. Code: `src/global_maps.py`, `infer_roi.py` (zone blend, masked reads), `src/diagnostics/s30_audit.py`, `s31_zone_seams.py`.

- **S3.0.2 regional audit:** built-versus-natural accuracy 0.937–0.974 in every test-B region (pre-registered ≥ 0.90: pass). 85% of all test-B errors are between similar classes, so the low κ of Africa (0.427), Asia-South (0.461) and Asia-West (0.419) does not threaten the expansion layer.
- **S3.1.1 UTM-zone seams:** the store's zones hold overlapping data 7–25 km wide across each boundary. A feathered cross-zone blend removes the seam where the cut made one: London 1.37 → 0.95, Accra 1.46 → 1.16, Brasília 1.43 → 0.99, Calgary 2.23 → 1.17 (probability jump at the boundary over control lines). Pre-registration 5 of 7 cities: pass. Stockholm and Shenzhen had no seam to remove.
- **S3.1.5 throughput:** inference cost follows the 0.1° cells touched, not the domain area. The plan's ~33 GPU-days for v1 was ~3× too low. Masked reads, overlapped block reads, read-ahead and cropping before reprojection give 2.0× over whole-cell reads with identical maps (≤ 2/255): 7.2 s per cell on one T4.
- **S3.2 domain:** GUPPD urban centres ≥ 100,000 + 5 km, plus the evaluation units and mapped areas. 2.18 M km², 7,345 tiles of 51.2 km in 52 zones, **~49 GPU-days for 8 years on one T4**; pilot (test A/B + 300 m, 7 seam cities, Rhine–Ruhr) ~4 GPU-days. At GATE S3.2.

- **GATE S2.5, 2026-11-23** (the user's 300-site sheet, per-year LCZ 2017–2026; `diagnostics/multitemporal_s25/report_candidates.md`).
  - **Ground truth, 15 representative areas:** net LCZ change 2018–2025 on ~11% of the area. Expansion ~2,190 km² (4.7%); natural ↔ natural ~2,990 km², which the layer does not claim.
  - **Decision by the pre-registered rule: bar 3 nats.** User's accuracy of change **0.90 [0.75, 0.98]**, against current 0.78, bar 2 0.68, bar 1 0.55. Producer's accuracy **~0.05**: precise but very conservative. Change year ±1 0.71; to-class Bechtel-similar 0.82.
  - Held back: real change on 12% of representative sites (< 30%) and 33% of enriched ones (recorded omission). Accuracies are optimistic (the setting was chosen on this sample); S3.5 gives the independent ones.

### 2026-12-01 · Independent paper review (exploratory, Codex)

- Removing the four known overlapping spatial blocks changed smoothed pilot Test B pooled κ from 0.6016 to 0.6012. On 14,655 later-labelled polygons, raw 2018 carried forward, raw label year and smoothed label year gave pooled κ of 0.5767, 0.5869 and 0.5976.
- On the penalty-selection sample, the area-weighted share of flags matching an in-scope reference transition type was 0.5355 across all flags and 0.6251 among flags assigned one of the three target types. The corresponding share of true in-scope changes recovered with the correct type was 0.0638. [Methods, denominators and limitations](docs/scientific_review_2026-12-01.md) · [Recalculation](paper/artifacts/review_pilot_2026_12_01.py)


## PLAN-multitemporal — S3.5 items 1–2: accuracy of the released v1.0 product (2026-12-09, agent: Claude)

Full report: `diagnostics/multitemporal_s35/report.md`. Code: `src/diagnostics/s35_scoring.py`. Scores the frozen, smoothed v1.0 rasters (all 2,126 tiles; run health 17,008 / 17,008 tile-years, 0 failed, every tile has its smoothed, change and QA raster). A unit's class is the most frequent 100 m class under it at its label year.

- **Test A (So2Sat culture-10, 2018):** mean city κ **0.649 [0.574, 0.727]** (10 cities), pooled κ 0.662, OA 0.690, OA_w 0.933, OA_bu 0.967. Crop-scored model on the same units: 0.663.
- **Test B (held-out WUDAPT polygons, 2018–2024):** mean city κ **0.545 [0.518, 0.571]** (241 city groups), pooled κ 0.602, OA 0.635, OA_w 0.922, OA_u 0.590, OA_bu 0.954, macro-F1 0.565. Model on the same units: 0.549. Same as the GATE S3.3 pilot (same units, same tiles).
- **Leak-free test B** (audit B2.6: without Buenos Aires, Caracas, Chicago, Philadelphia and units within 20 km of a So2Sat training patch; 16,799 of 17,393 units): **0.542 [0.515, 0.569]**. The leak moved the headline by 0.003.
- **Errors are mostly allocation, not quantity:** quantity disagreement 0.09–0.10, allocation disagreement 0.21–0.27 (Pontius & Millones 2011).
- **Regions (test B):** Europe 0.683, America-North 0.630, Asia-East 0.566, Asia-Southeast 0.558, America-South 0.502, Africa 0.462, Asia-South 0.435, Asia-West 0.418. Köppen A and B (tropical, arid) 0.446–0.447 against C and D 0.603–0.610. **Built-versus-natural accuracy 0.920–1.000 in every region (0.954 overall)**, so the S3.0.2 threshold of 0.90 still holds on the product.
- **Weakest classes (test B, user's / producer's accuracy):** LCZ 7 lightweight low-rise 0.22 / 0.13; LCZ C bush 0.40 / 0.37; LCZ 5 open mid-rise 0.42 / 0.40. LCZ 4 open high-rise has producer's accuracy 0.13 on test A.
- **Series checks** (label year left out, audit B2.1/B2.2): on the smoothed series, stable units never change class (0 of 1,554 test A, 0 of 698 test B). This is close to vacuous, because the smoothing holds a stable unit in one class. On all test-A units the smoothed series moves at most 0.6% of units, Δκ ≥ −0.002. The raw maps show what the smoothing absorbs: 8–24% of units flip between years, and Δκ goes down to −0.049 (test A, all units, 2023) and −0.054 (test B, stable, 2023).

### 2026-12-11 · Audit B2.7, B2.8 and the S3.5 change sample (agent: Claude)

- **B2.7 calibration** (`diagnostics/multitemporal_s35/calibration.md`, `src/diagnostics/s35_calibration.py`): over test B the released probabilities are close to calibrated (expected calibration error, ECE, 0.030 per 100 m cell; mean confidence 0.026 below accuracy). By region they are not: **over-confident where the map is weakest** (Asia-South +0.086, Africa +0.053, Asia-West +0.050, confidence minus accuracy) and under-confident where it is strongest (America-North −0.103, Europe −0.093, Asia-Southeast −0.094, Asia-East −0.058). So at the same bar (3 nats) the weak regions reach a change decision on less real evidence. No trend by label year (ECE 0.018–0.065); 2022 is not special.
- **B2.8 the 2022 change peak** (`diagnostics/multitemporal_s35/change_peak.md`, `src/diagnostics/s35_change_peak.py`; 240 random tiles, re-decoding reproduces the release on 100% of cells): **the peak comes from the decoder, not the data.** The released layer changes most at the middle steps (2020→21 0.24%, 2021→22 0.25% of cells) and least at the ends (2018→19 0.03%, 2024→25 0.02%). Decoded on 2018–2023 the peak moves to 2020→21 and the 2021→22 step falls to 0.10%; on 2020–2025 it moves to 2022→23 and 2021→22 falls to 0.09%. The raw maps show no step at 2021→22: 16–19% of cells flip at every step, the edges included. Consequence: bar decoding needs evidence on both sides of a change, so change near 2018–19 and 2024–25 is under-mapped, and **the per-year distribution of mapped change is not a trend**.
- **S3.5 change sample drawn** (`diagnostics/multitemporal_s35/change_sample.md`, `src/diagnostics/s35_change.py`, seed 35), redesigned per audit B3. Strata come straight from the released layer, with one global allocation of 300 sites: claimed-change strata 40 each, every stratum ≥ 25, the rest Neyman. Selection is equal-probability systematic, ordered by region (implicit stratification), with spacing only within a stratum. The estimators are those of Olofsson et al. (2014) and Stehman (2014). Population: 70.1 M cells of 1 ha, the 8.4 M (10.7%) within 500 m of a training or validation label left out. The released change strata hold 0.90% of the population: natural→built 0.60%, water 0.15%, other 0.09%, built→bare 0.06%. With S2.5's per-stratum rates, the expected 95% CI on the share of real change is about ±4 points, set by the large stable strata.

## Benchmark for the paper — Tessera v1.1 dClimate at 2017 over So2Sat (2026-12-17, agent: Claude)

Requested by the author: download `tesserav1.1_dclimate` for every So2Sat patch at 2017 and see whether it can carry a 2017 benchmark (`DECISIONS.md`, 2026-12-17). Extraction: `extract_so2sat_embeddings.py --year 2017 --splits validation testing training --workers 64 --skip-existing` (log `/maps/acz25/logs/multitemporal/so2sat_v11_2017.log`). Audit: `src/diagnostics/nodata_population.py --families tesserav1.1_dclimate --year 2017`. A patch is *usable* when at most 25% of its pixels are missing (the benchmark's `--max-invalid-frac`).

- **Live store first, 6,194 sampled patches (read from `scales`):** 2017 has 67–77% of labelled pixels embedded, 2018 has 97–98%; the store flags no year as incomplete. Same picture as S1.0.2 (2026-10-23): the store was not topped up.
- **Validation and testing, all 48,307 patches (every file written, none missing or truncated):** pixels valid 0.758 / 0.770; usable patches 0.736 / 0.764 (18,477 of 24,188 test patches); complete 0.42 / 0.46; empty 0.16.
- **By held-out city, usable share (validation + testing):** Guangzhou 0.000 (97.5% of patches empty), Jakarta 0.136, Sydney 0.778, Munich 0.814, Mumbai 0.857, Moscow 0.960, Santiago 0.979, San Jose 0.980, Nairobi 0.998, Tehran 0.998. Two of the ten test cities are lost.
- **By class, usable share:** LCZ 10 0.48, LCZ 8 0.55, LCZ 3 0.65, LCZ 4 0.68, LCZ 17 0.70; LCZ 13 and 16 0.98–0.99. The loss is not uniform over classes.
- **Reading:** on its own coverage this product cannot be scored on the full ten-city test set at 2017. Whether it enters on a reduced common patch list, or at 2018 beside Tessera v2 at 2017, is the author's decision.
- **Training split (download ended 2026-12-18 01:38, every one of 352,366 files written; audit `diagnostics/dclimate/so2sat_2017_coverage.md`):** of the 341,754 training patches in the base manifest, **204,482 (0.598) are usable**, below the "about two thirds" assumed in the pre-registration and above its abort floor (100,000). Common list L written to `diagnostics/patch_manifest_v1_dclimate2017.parquet`: 204,482 / 17,752 / 18,141 (training / validation / testing). Held-out cities on L as in the validation and testing audit above (Guangzhou 0 test patches, Jakarta 317).
- **Training loss is uneven by city:** 19 of 42 training cities keep under half. Europe is hit hardest: Milan 0.09, Cologne 0.12, London 0.27, Amsterdam 0.29, Paris 0.29, Rome 0.33 (Berlin 0.76, Zurich 0.95, Madrid 0.97); also São Paulo 0.03, Nanjing 0.04, Changsha 0.11, Vancouver 0.26, Wuhan 0.48; the six one-class stubs (Bogotá, Caracas, Dhaka, Chicago, Philadelphia, Salvador) drop out. 22 cities keep at least 0.75.
- **By class (training):** LCZ 10 0.38, LCZ 5 0.44, LCZ 8 0.51, LCZ 1 0.53, LCZ 4 0.54; LCZ 7 0.91, LCZ 16 0.88, LCZ 15 0.82, LCZ 9 0.80.
- **Reading:** Tessera v1.1 at 2017 trains with far fewer European examples than the other inputs, and Munich is a test city; this is the confound control C1 measures. Nothing in the pre-registration changes.

### Same-year comparison of Tessera v1.1, Tessera v2 and AlphaEarth: what is already trained (2026-12-17, agent: Claude)

The author's new requirement: the three products on the same year, with the classification and the segmentation architectures, and as little retraining as possible. This is an inventory of stored runs (W&B `lcz-classification-dl`, 242 runs since June, and the checkpoint folders); nothing was trained or scored for it.

- **2017 is the only year where all three cover So2Sat.** Tessera v2 holds 58,189 tiles for 2017 and 5,639 for 2018; of the tiles it has over So2Sat in 2017, about two thirds exist in 2018 (4,115 of 6,071 by tile name). Its So2Sat extraction exists for 2017 only (99.2% of patches). AlphaEarth: the `AlphaEarthCoop` 2017 extraction is on disk. Tessera v1.1 at 2017: the `/tessera/v1.1` archive run covers 97.6% of patches (extractions deleted 2026-10-26, tiles still there); the dClimate run has the gaps above.
- **The stored 2017 runs are matched.** Run configurations compared key by key (shallow CNN nano, MobileNet small, ResNet small; U-Net small, FCN-8 nano): across the three embeddings only the embedding fields differ, plus the seed for segmentation (42 in the August–September rows, 0 in the September matrix). Same recipe (channel normalisation, missing pixels masked, lr 5e-4, warm-up 3, label smoothing 0.1, mixup 0.4) and the same patch list: 23,852 test patches for the archive run and AlphaEarth, 23,851 for Tessera v2 (training 341,754 / 339,081).
- **Classification, test κ on the ten held-out cities, 2017, seed 0** (as logged; not re-scored here):

| architecture | Tessera v1.1 (archive run) | Tessera v2 | AlphaEarth |
|---|---|---|---|
| linear probe | not run with this recipe | 0.542 | 0.498 |
| shallow CNN, nano | 0.633 | 0.612 | 0.523 |
| shallow CNN, small | 0.634 | 0.616 | 0.513 |
| MobileNet, nano | 0.662 | 0.640 | 0.577 |
| MobileNet, small | 0.598 | 0.661 (7 seeds: 0.639 ± 0.022) | 0.538 |
| ResNet, nano | not run | 0.600 | 0.529 |
| ResNet, small | 0.615 (3 seeds: 0.630 ± 0.017) | 0.613 and 0.591 (seed 0 twice) | 0.498 |
| DenseNet, nano | 0.616 | not run | 0.493 |

- **Reading:** both Tessera versions are above AlphaEarth by 0.06–0.12 in every architecture, which is 3–5 times the seed spread (0.017–0.022 where measured). The two Tessera versions differ by about 0.02 with the sign changing at MobileNet small, so one seed cannot rank them.
- **Segmentation checkpoints, held-out-city split, 2017, same recipe:** FCN-8 nano and U-Net small exist for all three embeddings; FCN-8 small and U-Net nano for Tessera v2 and AlphaEarth; U-Net medium and FCN-8 base and large for the archive run and AlphaEarth; U-Net base for Tessera v2. Folders: `/scratch/acz25/eo_fm/output/seg/` (September matrix) and `${DATA_DIR}/output/lcz-segmentation/dl/` (earlier rows). **Every logged score predates the test-time-augmentation fix of 2026-10-06 and is not quotable**; only four rows were re-scored (archive run U-Net small 0.602 and medium 0.607, AlphaEarth 0.478 and 0.447), and those on the purity-restricted patch set (about 9,800 patches), not on the full test-patch pass (`--full-patch-eval`, about 20,300 patches) that compares with classification.
- **What re-scoring needs:** Tessera v2 and AlphaEarth city grids are on disk for all 51 cities, so their eleven checkpoints can be re-scored with no new data. The archive run needs the grids of the ten held-out cities extracted again from `/tessera/v1.1`.
- **On the map's product (dClimate), already trained:** MobileNet small at 2018, three seeds, 0.6265 ± 0.003; So2Sat-only U-Net small at the label-paired years, three seeds (`lcz_multitemporal/seg_runs/s13b-r1-unet-small-s*`, pooled κ on the ten cities 0.552 for seed 0).
- **Host state:** the shared Tesla T4 had 1.7 of 14.6 GiB free (another user's training jobs), and `nvidia-smi` fails with a driver/library version mismatch, so `scripts/lib/run_phase2_gpu_gate.sh` cannot read free memory and would start a job at once. Nothing was launched.

### Pre-registration: same-year benchmark at 2017 with Tessera v1.1 dClimate (2026-12-17; the author's decision, written by agent Claude)

The author chose the dClimate run for Tessera v1.1 at 2017, so that the benchmarked product is the one behind the maps (`DECISIONS.md`). Fixed here before any training or scoring.

- **Question:** on one year (2017) and one patch list, how do Tessera v1.1 (dClimate), Tessera v2 and AlphaEarth compare for Local Climate Zone classification, across the patch-classification and the segmentation architectures?
- **Common patch list L:** patches that are members of `diagnostics/patch_manifest_v1.parquet` (`in_manifest`) **and** have at most 25% missing pixels in Tessera v1.1 dClimate at 2017 (the audit of the download, `diagnostics/dclimate/so2sat_2017_invalid_fraction.parquet`). Written once as `diagnostics/patch_manifest_v1_dclimate2017.parquet` and passed as `--patch-manifest` to every run and every re-score. The 25% cut is the usable-patch rule already used by the nodata audit and the map track (`min_valid` 0.75). Expected from the validation and testing audit: about 18,000 of 24,188 test patches; Guangzhou drops out, Jakarta keeps about 14%.
- **New training (Tessera v1.1 dClimate, 2017, seed 0, the stored runs' recipe unchanged):** classification: linear probe nano; shallow CNN nano and small; MobileNet nano and small; ResNet nano and small. Segmentation (held-out-city split, `--full-patch-eval`): FCN-8 nano and small; U-Net nano and small. Eleven runs. Run names `bench2017-dclim-<family>-<preset>`.
- **No training:** the stored Tessera v2 and AlphaEarth checkpoints of the same architectures (seed 0) are re-scored on L: classification with `--checkpoint` and the derived manifest; segmentation with the corrected test-time augmentation and `--full-patch-eval`, then restricted to L by patch.
- **Metrics:** pooled test κ (primary); mean city κ with a city bootstrap, macro-F1, overall accuracy, weighted accuracy; per city.
- **Reported:** (a) all three on L, which is the paper's table; (b) for Tessera v2 and AlphaEarth also their scores on the full manifest, to show what the reduced list changes.
- **Known confound, stated in advance:** Tessera v1.1 trains only on the training patches of L (about two thirds of the manifest, uneven by city); the other two were trained on the full manifest. **Control C1 (one run, last in the queue):** Tessera v2 MobileNet small retrained on the training patches of L. If it differs from the stored Tessera v2 MobileNet small on L by less than 0.022 κ (the seed spread of that model over seven seeds), the confound is treated as negligible; otherwise the control is reported beside Tessera v1.1 as the like-for-like row.
- **Reading rule:** with one seed, differences below 0.04 κ (about two seed standard deviations) are reported as not separable.
- **Not in this registration:** more seeds; the raw Sentinel-1/2 baseline (the author has not decided whether it stays).
- **Launch conditions:** the 2017 patch download has ended and its training split is audited; for segmentation, the 2017 city grids are extracted (`so2sat_v11_2017_grids`, queued behind the patch download); the GPU has the memory a run needs, read through `torch.cuda.mem_get_info()` because `nvidia-smi` is broken.

**Addendum to the pre-registration (2026-12-17, the author's request; written by agent Claude), before any run:**
- **Raw Sentinel-1/2 baseline added to the classification part.** Input: the So2Sat LCZ42 patches themselves, Sentinel-1 (8 bands) and Sentinel-2 (10 bands) stacked into one 18-band array per patch (`src/extract_so2sat_sentinel.py`, output `Sentinel12/2017`, registry key `sentinel12`). Preprocessing fixed now: each band clipped to its 0.1st–99.9th percentile over 20,000 random training patches (seed 0; bounds in `So2Sat-LCZ42/v4/Sentinel12_clip_bounds.json`), then the pipeline's per-channel standardisation, as for every other input. The other preprocessing variants listed in `docs/benchmark_backlog.md` §3.4 are not run.
- Runs: the same seven patch models, seed 0, same recipe, same common patch list; names `bench2017-sen12-<family>-<preset>`; queued after the seven Tessera v1.1 runs and before control C1.
- No segmentation row for Sentinel: So2Sat has Sentinel patches only, no city-wide imagery.
- Caveat for the text: the So2Sat Sentinel patches are single acquisitions (2016–2017), the embeddings summarise a year; the comparison is of what a user can obtain from each input.

### Same-year benchmark: results as they arrive (2026-12-18, agent: Claude)

Relaunched 2026-12-18 19:00 after the quota incident (`CHANGELOG.md`). City grids for segmentation complete: 18,523 valid tiles in 51 cities (`--only-valid`, as Tessera v2).

| run | best epoch (val κ) | stopped | test κ | test κ weighted | macro-F1 | OA | OA built vs natural |
|---|---|---|---|---|---|---|---|
| `bench2017-dclim-shallow_cnn-nano` | 12 (0.546) | 22 | 0.539 | 0.732 | 0.494 | 0.574 | 0.930 |
| `bench2017-dclim-shallow_cnn-small` | 20 (0.557) | 30 | 0.574 | 0.764 | 0.520 | 0.608 | 0.953 |
| `bench2017-dclim-mobilenet-nano` | 5 (0.542) | 15 | 0.585 | 0.780 | 0.527 | 0.619 | 0.942 |
| `bench2017-dclim-mobilenet-small` | 21 (0.589) | 31 | **0.618** | 0.810 | 0.586 | 0.648 | 0.974 |
| `bench2017-dclim-linear_probe-nano` | 10 (0.523) | 20 | 0.537 | 0.696 | 0.455 | 0.574 | 0.904 |
| `bench2017-dclim-resnet-nano` | 2 (0.524) | 12 | 0.561 | 0.755 | 0.494 | 0.596 | 0.943 |
| `bench2017-dclim-resnet-small` | 23 (0.536) | 33 | 0.559 | 0.764 | 0.520 | 0.594 | 0.956 |
| `bench2017-sen12-shallow_cnn-nano` | 24 (0.512) | 34 | 0.515 | 0.698 | 0.456 | 0.555 | 0.919 |
| `bench2017-sen12-shallow_cnn-small` | 30 (0.535) | 40 | 0.551 | 0.731 | 0.492 | 0.588 | 0.927 |
| `bench2017-sen12-mobilenet-nano` | 18 (0.533) | 28 | 0.550 | 0.754 | 0.494 | 0.586 | 0.941 |
| `bench2017-sen12-mobilenet-small` | 29 (0.547) | 39 | 0.571 | 0.784 | 0.494 | 0.606 | 0.955 |
| `bench2017-sen12-linear_probe-nano` | 38 (0.376) | 48 | 0.382 | 0.520 | 0.284 | 0.435 | 0.811 |
| `bench2017-sen12-resnet-nano` | 22 (0.556) | 32 | 0.542 | 0.762 | 0.466 | 0.579 | 0.959 |
| `bench2017-sen12-resnet-small` | 8 (0.544) | 18 | 0.552 | 0.747 | 0.494 | 0.588 | 0.928 |
| `bench2017-v2-commonlist-mobilenet-small` (control C1) | 18 (0.600) | 28 | 0.622 | 0.798 | 0.558 | 0.653 | 0.968 |

- Test set = L (18,141 patches; no Guangzhou, 317 Jakarta). **Not comparable to the stored-run table above** (those are on 23,852 patches and trained on the full manifest); the comparison waits for the Tessera v2 and AlphaEarth re-scores on L and for control C1.
- Reading so far (2026-12-19, agent: Claude; one seed each, so differences under about 0.02 κ are within the seed spread of 0.6186 ± 0.0079 measured in Phase 2): all seven Tessera v1.1 runs are done; MobileNet small is best (0.618) and the only run clearly above the rest. ResNet does not beat the shallow CNN; ResNet nano peaked at epoch 2. The linear probe (0.537) is level with the shallow CNN nano. Against raw Sentinel-1/2 with the same network and patches, Tessera v1.1 leads by 0.024 (shallow CNN nano) and 0.023 (shallow CNN small) and tells built from natural more often (0.930 vs 0.919, 0.953 vs 0.927). Sentinel runs take about 35 min, against 1–3.5 h for Tessera (cause not checked; Sentinel has 18 channels to Tessera's 128).
- Chain complete 2026-12-20 01:20, every run exit 0 (agent: Claude). Tessera v1.1 minus raw Sentinel-1/2, same network and patches: linear probe +0.155, shallow CNN nano +0.024, small +0.023, MobileNet nano +0.035, small +0.047, ResNet nano +0.019, small +0.007. Tessera v1.1 is ahead in all seven pairs; the gap is large only where the model is too simple to build its own features from raw bands (linear probe), and is within one seed spread for ResNet small. Best of each input: 0.618 (Tessera v1.1, MobileNet small) against 0.571 (Sentinel, MobileNet small).
- Control C1 (Tessera v2 MobileNet small trained on L's training patches): 0.622 on L (18,140 patches; one L patch lacks Tessera v2). The pre-registered decision needs the stored Tessera v2 MobileNet small scored on L, which has not been run yet. Read beside Tessera v1.1 on the same training patches, v2 0.622 against v1.1 0.618 is within seed spread.

**Implementation notes for the re-scores and the segmentation runs (2026-12-20, agent: Claude; written before either was launched, at the author's request "rescore the tessera v2 and alphaearth and write the segmentation launcher"):**
- **Evaluator.** Classification is scored with `src/ensemble_eval.py`, not `patch_classification.py --checkpoint`: with `--patch-manifest` the latter recomputes channel statistics from L's training patches, which differ from the stored runs', and its guard refuses to score. `ensemble_eval.py` uses each checkpoint's own statistics and nodata handling and saves per-patch probabilities. The models trained on L (Tessera v1.1, Sentinel-1/2, C1) go through the same evaluator, so every row comes from one code path; their logged scores on L are the check that it reproduces training-time evaluation.
- **Stored checkpoints (seed 0, held-out-city split, W&B names):** Tessera v2 `gap-v2-cultural-linear_probe-nano`, `v2-cultural-{shallow_cnn,mobilenet,resnet}-{nano,small}`; AlphaEarth `gap-coop-cultural-linear_probe-nano`, `newarch-cls-shallow-cnn-{nano,small}-coop`, `stemfix-cls-mobilenet-{nano,small}-coop` (after the timm stem fix), `coop-cultural-resnet-{nano,small}`. `v2-cultural-resnet-small` exists twice under one name (W&B 0.613 "failed" and 0.591 "finished"; checkpoints in `${DATA_DIR}` and `/scratch`); both are scored and reported, the `${DATA_DIR}` one as the table row, the other as "Tessera v2, 2nd run".
- **Populations** (`src/diagnostics/bench2017_score.py`): `common` = test patches of L that every classification input holds (expected 18,140: one L patch lacks Tessera v2), the paper's table; `common_seg` = `common` ∩ every segmentation run's full patch pass (that pass reaches about 84% of test patches), where classification and segmentation are read side by side; `own_L` and `full` reproduce the logged scores. 27 test patches have no city in the manifest (just outside the Guangzhou and Santiago boundaries) and take the city of the nearest named test patch, for per-city scores only.
- **Segmentation, nodata.** The stored Tessera v2 and AlphaEarth segmentation runs (September) predate segmentation nodata masking (commit 9cdf559, 2026-10-07) and were trained on raw sentinel pixels. They are re-scored with `--nodata-mode zero`, and the Tessera v1.1 segmentation runs use `--nodata-mode zero` too, because the registration says "the stored runs' recipe unchanged". This matters more for the 2017 dClimate run, which has many more missing pixels; masking would be a second factor and is not run without the author's decision.
- **Scripts:** `scripts/model_matrix/run_bench2017_rescore.sh` (classification probabilities, then the eight segmentation re-scores), `scripts/model_matrix/run_bench2017_dclimate_seg.sh` (the four Tessera v1.1 segmentation runs, outputs in `/scratch/acz25/eo_fm/output/seg/`), `scripts/model_matrix/run_bench2017_score.sh` (scores whatever exists into `diagnostics/bench2017/`).

### Same-year benchmark: classification, all four inputs on one patch list (2026-12-20, agent: Claude)

Source: `diagnostics/bench2017/` (`bench2017_scores.csv`, `bench2017_pairs.csv`, `bench2017_per_city.csv`), written by `src/diagnostics/bench2017_score.py` from the probabilities cached by `run_bench2017_rescore.sh` (log `/maps/acz25/logs/multitemporal/bench2017_seg.log`). Population `common`: 18,140 test patches, nine held-out cities (Guangzhou has no usable Tessera v1.1 patch; Jakarta 317 patches). Seed 0 throughout; Tessera v1.1 and Sentinel-1/2 trained on L, Tessera v2 and AlphaEarth (the deprecated `AlphaEarthCoop` 2017 extraction, not `aef_mosaic`) on the full manifest.

- **The evaluator reproduces every logged score.** Runs trained on L, on their own share of L: all 14 within 0.0005 κ of the training-time number (e.g. Tessera v1.1 MobileNet small 0.6177 against 0.618; weighted κ and macro-F1 also match). Stored runs on the full manifest (23,851 / 23,852 patches): all 14 match the logged score to the third decimal (Tessera v2 MobileNet small 0.6606 against 0.661; AlphaEarth ResNet small 0.4975 against 0.498). The two Tessera v2 ResNet small checkpoints are the two W&B runs: `${DATA_DIR}` 0.6125 (the run marked failed, 0.613), `/scratch` 0.5906 (0.591).

Pooled test κ on `common`:

| architecture | Tessera v1.1 | Tessera v2 | AlphaEarth | Sentinel-1/2 |
|---|---|---|---|---|
| linear probe, nano | 0.537 | 0.518 | 0.518 | 0.382 |
| shallow CNN, nano | 0.539 | 0.573 | 0.538 | 0.515 |
| shallow CNN, small | 0.574 | 0.582 | 0.513 | 0.551 |
| MobileNet, nano | 0.585 | 0.615 | 0.576 | 0.550 |
| MobileNet, small | 0.618 | **0.626** | 0.540 | 0.571 |
| ResNet, nano | 0.561 | 0.556 | 0.520 | 0.542 |
| ResNet, small | 0.559 | 0.570 (2nd run 0.560) | 0.495 | 0.552 |

- **Paired differences** (pooled κ, 95% interval from resampling the nine cities, 2,000 draws; `bench2017_pairs.csv`):
  - **Tessera v1.1 − Tessera v2:** −0.033 to +0.018 across the seven architectures, every interval includes 0. Not separable (registration rule: under 0.04 with one seed).
  - **AlphaEarth − Tessera v2:** −0.085 to 0.000; interval excludes 0 for MobileNet small (−0.085 [−0.158, −0.023]) and ResNet small (−0.075 [−0.137, −0.001]). **AlphaEarth − Tessera v1.1:** −0.077 to −0.001; excludes 0 for MobileNet small (−0.077 [−0.151, −0.004]) and ResNet small (−0.065 [−0.106, −0.024]).
  - **Sentinel-1/2 − Tessera v2:** below in all seven (−0.014 to −0.137); excludes 0 for linear probe, shallow CNN nano, MobileNet nano and small (−0.055 [−0.106, −0.007]). **Sentinel-1/2 − Tessera v1.1:** below in all seven (−0.007 to −0.155); excludes 0 only for the linear probe.
  - **AlphaEarth − Sentinel-1/2:** mixed sign (+0.136 linear probe, −0.058 ResNet small); only the linear probe excludes 0.
- **Control C1 (pre-registered rule):** stored Tessera v2 MobileNet small on `common` 0.626, retrained on L 0.622; difference 0.004, under the 0.022 threshold, so **training on L's reduced and Europe-poor training set is treated as negligible** for the pooled score. By city it is not uniform: Jakarta 0.720 → 0.422 (317 patches), Tehran 0.669 → 0.585, Sydney 0.665 → 0.756; mean city κ 0.628 → 0.596.
- **Per city, MobileNet small** (`bench2017_per_city.csv`): Tessera v1.1 is best in Nairobi (0.453 against v2 0.366, AlphaEarth 0.240) and Santiago (0.443); Tessera v2 in Jakarta, Moscow, Mumbai, Munich, Tehran; raw Sentinel-1/2 in Sydney (0.721); AlphaEarth is below 0.25 in Jakarta, Mumbai and Nairobi.
- **Reading:** on one year and one patch list, the two Tessera versions cannot be told apart; both are ahead of AlphaEarth (this extraction) and of raw Sentinel-1/2 with the stronger networks, by 0.05–0.09 κ for MobileNet small, and the gap to Sentinel is largest for the linear probe (0.14–0.16), where the network cannot learn features of its own. With nine test cities, the city intervals are wide: only the larger gaps are resolved. Segmentation re-scores and the four Tessera v1.1 segmentation runs are running (`run_bench2017_rescore.sh` step 2, then `run_bench2017_dclimate_seg.sh`).

### Pre-registration: Tessera v1.1 segmentation with the 2017 gaps masked (2026-12-20; the author's decision, written by agent Claude before launch)

- **Why:** the four pre-registered Tessera v1.1 segmentation runs feed missing pixels in as zeros (`--nodata-mode zero`), to match the saved Tessera v2 and AlphaEarth models, which predate masking. The 2017 dClimate grids have far more gaps than those products. They are stored as NaN (missing values): 274,659 NaN pixels in a 40-grid London sample and no all-zero pixels. Zero mode turns each gap into raw 0 before normalisation and keeps its label; mask mode sets it to the channel mean after normalisation and drops its label from the loss. **Seen before this decision:** the first zero run had validation κ 0.36–0.39 at epochs 5–7, against 0.57 by epoch 3 for the saved Tessera v2 run.
- **Runs:** `bench2017-dclim-mask-{fcn8,unet}-{nano,small}`. Same recipe and seed as the zero runs, with only `--nodata-mode mask` changed (one factor). Launched by `NODATA_MODE=mask bash scripts/model_matrix/run_bench2017_dclimate_seg.sh`, queued after the zero runs finish (one GPU).
- **Comparison:** for each architecture, κ of the masked run minus κ of the zero run, on the shared patch list (`common_seg`). The confidence interval comes from resampling the test cities (`bench2017_pairs.csv`). Each masked run is also compared with Tessera v2 and AlphaEarth.
- **What it decides:** nothing is swapped silently. The paper's main segmentation row stays the pre-registered zero runs. The masked runs are reported beside them as a check on how missing pixels are handled. If masking changes Tessera v1.1's standing against Tessera v2 or AlphaEarth (the sign of a paired difference, or whether its interval excludes 0), the text says that the comparison depends on gap handling.
- **Caveat:** in mask mode, test pixels under gaps carry no label, so a patch lying wholly in gaps may drop out of the masked run's scored set. The shared list then shrinks for every product, and both the before and after sizes are reported.

### Same-year benchmark: segmentation, interim (2026-12-21 03:45, agent: Claude; 3 of 4 Tessera v1.1 runs done, zero mode)

κ on the 15,687 test patches every finished segmentation run and every classification input share (`common_seg`). In brackets: Tessera v1.1 minus the other input, with a 95% interval from resampling test cities.

| model | Tessera v1.1 | Tessera v2 | AlphaEarth |
|---|---|---|---|
| FCN-8 nano | 0.537 | 0.474 (+0.063 [−0.010, 0.137]) | 0.428 (+0.109 [0.029, 0.180]) |
| U-Net nano | 0.536 | 0.470 (+0.065 [−0.008, 0.136]) | 0.473 (+0.063 [0.004, 0.131]) |
| FCN-8 small | 0.520 | 0.539 (−0.019 [−0.090, 0.050]) | 0.467 (+0.053 [−0.007, 0.102]) |
| U-Net small | running | 0.562 | 0.391 |

Reading (provisional): validation κ during training was low (0.45–0.48 at the end, against about 0.68 for Tessera v2), but test κ is level with Tessera v2. No interval excludes 0 for Tessera v1.1 against v2. Tessera v1.1 is above AlphaEarth for both nano models. Every segmentation model trails the best classifier on the classification list (MobileNet small, 0.618–0.626). The two lists differ, though (18,140 against 15,687 patches), so that comparison waits for the final table. The final table follows after U-Net small and the masked runs.

### Same-year benchmark: segmentation, zero-mode set complete + first masked run (2026-12-21 15:20, agent: Claude)

All four pre-registered Tessera v1.1 runs (zero mode) are done. U-Net small: κ **0.549** on `common_seg`, against 0.562 for Tessera v2 (−0.013 [−0.082, 0.048]) and 0.391 for AlphaEarth (+0.158 [0.101, 0.216]). The shared list is now 15,679 patches: the masked run lost 8, as the pre-registration's caveat anticipated. Earlier values moved by ≤0.001.

| model | Tessera v1.1 | Tessera v1.1, gaps masked | Tessera v2 | AlphaEarth |
|---|---|---|---|---|
| FCN-8 nano | 0.537 | 0.480 | 0.473 | 0.428 |
| U-Net nano | 0.536 | running | 0.470 | 0.473 |
| FCN-8 small | 0.520 | queued | 0.539 | 0.467 |
| U-Net small | 0.549 | queued | 0.562 | 0.391 |

- **Tessera v1.1 against v2, zero mode:** level in all four models (every interval includes 0). Tessera v1.1 is above AlphaEarth in all four (intervals exclude 0 for FCN-8 nano, U-Net nano and U-Net small).
- **Masking, first model (FCN-8 nano):** masked minus zero = −0.057 [−0.092, −0.020] on the shared list, though validation κ was higher (0.52 against 0.46). One seed only, so no reading until all four are in.
- **On every scored patch, gaps included (`full`, not the comparison population):** Tessera v1.1 drops to 0.453–0.496 and falls below Tessera v2 in every model. The masked FCN-8 nano is 0.475 against 0.461 for zero mode. So on the shared list, where most patches have few gaps, Tessera v1.1 matches Tessera v2. On the gap-heavy patches outside it, it does worse. This supports the paper's framing that the 2017 comparison is restricted to patches where all inputs have data.

### Same-year benchmark: masked Tessera v1.1 runs, 2 of 4 (2026-12-21 19:30, agent: Claude)

U-Net nano, gaps masked: κ 0.497 on `common_seg` (15,679 patches), against 0.536 for zero mode (masked − zero −0.039 [−0.093, 0.010]), 0.470 for Tessera v2 and 0.473 for AlphaEarth. On all scored patches (`full`): 0.496 masked, against 0.473 zero mode and 0.494 Tessera v2. The pattern so far, two models with one seed each: on the shared list masking costs 0.04–0.06; on the gap-heavy full set it gains about 0.015–0.025 and brings Tessera v1.1 to Tessera v2's level. In both models masking left Tessera v1.1's standing against Tessera v2 unchanged on the shared list (both intervals include 0). Reading deferred until FCN-8 small and U-Net small are in.

### Same-year benchmark: segmentation, final (2026-12-22, agent: Claude)

All 16 segmentation runs are scored (4 models × Tessera v1.1 zero mode, Tessera v1.1 gaps masked, Tessera v2 re-scored, AlphaEarth re-scored). The scorer is `run_bench2017_score.sh`, outputs are in `diagnostics/bench2017/`, and 46 runs are scored in all. κ on `common_seg` (15,679 test patches shared by every classification and segmentation run):

| model | Tessera v1.1 (zero, pre-registered) | Tessera v1.1, gaps masked | Tessera v2 | AlphaEarth |
|---|---|---|---|---|
| FCN-8 nano | 0.537 | 0.480 | 0.473 | 0.428 |
| U-Net nano | 0.536 | 0.497 | 0.470 | 0.473 |
| FCN-8 small | 0.520 | 0.544 | 0.539 | 0.467 |
| U-Net small | 0.549 | 0.519 | 0.562 | 0.391 |

Paired differences (95% interval from resampling test cities, `bench2017_pairs.csv`):
- **Tessera v1.1 − Tessera v2:** zero mode +0.063, +0.065, −0.019, −0.013; masked +0.006, +0.026, +0.005, −0.043. All eight intervals include 0.
- **Tessera v1.1 − AlphaEarth:** zero mode +0.109*, +0.062*, +0.053, +0.158*; masked +0.051, +0.023, +0.077*, +0.128* (* = interval excludes 0). Tessera v2 − AlphaEarth: +0.045, −0.003, +0.072, +0.171* (only U-Net small excludes 0).
- **Masked − zero (Tessera v1.1):** −0.057* [−0.092, −0.019], −0.039, +0.024, −0.030 on the shared list. On every scored patch (`full`, gaps included): +0.014, +0.023, +0.094, +0.028. Zero mode's built-versus-natural accuracy on `full` falls to 0.83–0.87, against 0.93–0.95 masked, so feeding gaps as zeros breaks predictions on gap-heavy patches.

**Pre-registered rule applied:** masking changes Tessera v1.1's standing against AlphaEarth. Which intervals exclude 0 differs in three of four models: FCN-8 nano and U-Net nano lose significance, FCN-8 small gains it. Against Tessera v2, one sign flips, for FCN-8 small (−0.019 → +0.005, both intervals include 0). So, as pre-registered, the text must say that significance against AlphaEarth depends on how gaps are handled. What holds under both: Tessera v1.1 and v2 cannot be told apart, and Tessera v1.1 is never below AlphaEarth (0 of 8 point estimates).

**Classification against segmentation, same 15,679 patches:** the best classifier beats the best segmentation model for every input. Tessera v2: 0.630 (MobileNet small) against 0.562 (U-Net small); Tessera v1.1: 0.619 against 0.549; AlphaEarth: 0.574 (MobileNet nano) against 0.473. These are patch-level scores of models trained for different outputs: segmentation is scored by pooling pixel probabilities to the patch. They say nothing about map quality at 100 m, where the U-Net won on WUDAPT units (R8).

**Overall reading of the 2017 benchmark:** Tessera v1.1 (dClimate) ≈ Tessera v2 in both pipelines, ahead of AlphaEarth (coop extraction) and raw Sentinel-1/2 with the stronger models. The ranking holds only on patches where every input has data; on gap-heavy 2017 patches Tessera v1.1 is worse, and less so when gaps are masked. One seed per cell throughout.

### Pre-registration: replication of the 2017 benchmark over three seeds, one recipe for every input (2026-12-22; the author's decisions, written by agent Claude before any run)

**Author's decisions (2026-12-22):** three seeds per cell; one recipe for every input; the Tessera v1.1 segmentation gap check replicated as well.

- **Question:** the same as the single-seed benchmark above, with every cell a mean over seeds 0, 1 and 2, and every input trained under one recipe.
- **One recipe:**
  - Classification: every input trains on list L (`diagnostics/patch_manifest_v1_dclimate2017.parquet`) with missing pixels masked, which is the existing classification recipe.
  - Segmentation: every input trains with missing pixels masked (`--nodata-mode mask`).
  - The saved Tessera v2 and AlphaEarth models (full patch list; segmentation with gaps as zeros) do not enter the replicated table; they stay as reference rows.
  - Segmentation already trains on the same tiles for every input (for example 341 in Amsterdam). The remaining difference is within tiles: masking removes the labels under Tessera v1.1's gaps, and the other inputs keep theirs. This is not matched pixel by pixel (that would need new code), and the text states it.
- **Runs (109; names `bench2017r-<input>-<family>-<preset>-s<seed>`, recipe otherwise unchanged):**
  - Classification, 69 runs:
    - Tessera v1.1, seeds 1 and 2 (14)
    - Sentinel-1/2, seeds 1 and 2 (14)
    - Tessera v2 on L, seeds 0, 1 and 2 (20; seed 0 MobileNet small is control C1, already trained on L, and is reused)
    - AlphaEarth on L, seeds 0, 1 and 2 (21)
  - Segmentation, masked, 32 runs:
    - Tessera v1.1, seeds 1 and 2 (8; seed 0 = `bench2017-dclim-mask-*`)
    - Tessera v2, seeds 0, 1 and 2 (12)
    - AlphaEarth, seeds 0, 1 and 2 (12)
  - Gap check, 8 runs: Tessera v1.1 segmentation with gaps as zeros, seeds 1 and 2 (seed 0 = `bench2017-dclim-*`).
- **Order:** seed 0 of the cells the new recipe changes comes first: Tessera v2 and AlphaEarth classification on L, and their masked segmentation. That gives a complete one-recipe table at seed 0 early; then seed 1 for all, then seed 2. If the queue stops part-way, the finished seeds still form whole tables.
- **Statistics:**
  - Each cell: mean κ over the three seeds, with their standard deviation. Classification is scored on `common`, segmentation and the classification-against-segmentation comparison on `common_seg`, as before.
  - Paired differences: the mean over seeds of input A minus input B, for the same model. The 95% interval comes from a two-level bootstrap (2,000 draws): each draw resamples the test cities, then each input's three seeds, with replacement.
  - A difference is called clear when its interval excludes 0. The single-seed rule (differences under 0.04 not separable) is retired for the means.
- **Reported beside the means:** the single-seed tables already in this file, unchanged. Also the saved full-list Tessera v2 and AlphaEarth models, to show what the one-recipe change itself moves. The seed-0 cells of the new runs are compared with the saved models (Tessera v2 and AlphaEarth, list L against full list; segmentation, masked against zeros).
- **Gap check:** for Tessera v1.1 segmentation, masked minus zeros as a three-seed mean with the same interval. It settles whether the single-seed drop of up to 0.057 was seed noise. As pre-registered on 2026-12-20, if it changes Tessera v1.1's standing against another input, the text says so.
- **Cost and throughput:** measured from the single-seed runs at today's server load:
  - classification about 20 h per seed for each embedding (7 models), 8 h for Sentinel-1/2
  - segmentation about 4.5–7 h per run
  - about 16 GPU-days one run at a time
  - **Throughput check before the queue is fixed:** the first two runs go on the GPU at the same time. If each one's epochs slow by less than 1.5× against running alone, the queue runs two at a time (about 9–10 days); otherwise one at a time.
- **Report point (not a stop):** when the seed-0 one-recipe table is complete, it is written here. The queue continues unless a run fails or a seed-0 cell differs from the saved model of the same input by more than 0.04. A gap that large would point at a recipe problem, so the queue stops and the author decides.
- **Not in this registration:** pixel-level matching of segmentation labels; seeds beyond 2; ensembling seeds (a mean of single runs is reported, not an ensemble).

**Implementation notes for the replication (2026-12-22, agent: Claude; written before launch):**
- **Scripts:**
  - Queue: `scripts/model_matrix/run_bench2017_replicate.sh` (`list` / `status` / `worker <i>`). The 109 pre-registered jobs are in the registered order, classification and segmentation alternating; two workers claim jobs atomically; a job is done when its probability file exists.
  - Scoring: `scripts/model_matrix/run_bench2017r_score.sh`, which writes to `diagnostics/bench2017r/` and reuses the 23 seed-0 cells already trained under this recipe.
  - Stop rule: `src/diagnostics/bench2017r_guard.py`, run after every seed-0 Tessera v2 or AlphaEarth job, on population `own_L`.
- **Scorer:** `src/diagnostics/bench2017_score.py` takes an optional seed per run. It pairs runs only within a seed, and adds `bench2017_seed_means.csv` and `bench2017_seed_pairs.csv` (two-level bootstrap). Re-scoring the single-seed benchmark with the changed scorer reproduces all 184 scores and 124 paired differences exactly, intervals included (`tests/test_bench2017_score.py`, 5 tests).
- **Classification scoring pass:** each new classifier is scored by `ensemble_eval.py` with its own checkpoint statistics, as in the single-seed benchmark.
- **Channel-statistics cache:** writes are now atomic (temporary file, then rename; `src/datasets/channel_stats.py`), so two workers cannot read a half-written file.
- **Stop-rule check on the reused control:** Tessera v2 MobileNet small on L (C1) against the saved model, −0.0035, within 0.04.
- **Throughput check:** worker 0 started alone at 17:27 UTC; worker 1 starts after a few of worker 0's epochs. The slowdown is read from the same job's epoch times before and after.
- **Throughput check, done 2026-12-22 18:30 UTC:** worker 0's first job (Tessera v2 shallow CNN nano) ran its epochs in 5:18 and 4:52 alone. With worker 1 training beside it, epochs 8–13 took 3:04–4:02, so no slowdown: the alone baseline is probably inflated by a cold file cache. Worker 1's segmentation epochs (Tessera v2 FCN-8 nano, masked) take about 10 minutes, no slower than the Tessera v1.1 masked FCN-8 nano running alone on 2026-12-21. Under the 1.5× rule, **both workers stay on** (`bench2017r_queue/throughput.log`).
- **Stop rule fired, 2026-12-22 19:27 UTC (agent: Claude).** Tessera v2 shallow CNN small, seed 0, on L: κ 0.531 on `own_L` against 0.582 for the saved model (−0.051, over the 0.04 limit). Shallow CNN nano −0.025 and FCN-8 nano masked +0.002 passed. The queue stopped as registered, with 3 of 109 jobs done and 0 failed. Worker 1 finished its running FCN-8 job at 04:12 and stopped too.
  - **Same recipe:** learning rate, warm-up, weight decay, mixup, label smoothing, class weights, epochs, patience and seed all match the saved run's launcher.
  - **What differs is the training list:** the saved model trained on 339,081 patches (`patch_manifest_v1`); the new one on L's 202,792, which drops 40% of training patches, most heavily in Europe.
  - **The validation curve is lower throughout,** not cut short: κ 0.47–0.53 over 12 epochs, against 0.55–0.59 over 29 epochs for the saved run. The two curves are on different validation lists (17,747 against 23,873 patches).
  - **Reading:** more likely the smaller training list than a code fault, since MobileNet small lost only 0.0035 to the same reduction. With seed noise of about 0.03 for a single-seed difference, chance is not ruled out. The author decides how to resume.

### Pre-registration: is the stop-rule gap the training list or the code? (2026-12-23, agent: Claude; the author approved the check)

- **Run:** `bench2017r-check-v2-shallow_cnn-small-v1list-s0`. Tessera v2 shallow CNN small, seed 0, today's code and the replication recipe; the one change is the training list, `diagnostics/patch_manifest_v1.parquet` (339,081 training patches), as the saved model used.
- **Score:** κ on population `own_L` (18,140 test patches), with the replication's scoring pass and scorer. The saved model scored 0.582 there, the replication run on L 0.531.
- **Rule, fixed before the result:**
  - Check κ above 0.556, the midpoint: the smaller training list explains the gap. Both workers resume unchanged, and the paper reports the cost of the shared list for small networks.
  - Check κ at or below 0.556: the code has changed since September. The queue stays stopped while the cause is found.
- **Caveat:** one seed each, so seed noise (about 0.03 on a difference) can blur the reading near the midpoint.
- **Result, 2026-12-23 20:00 UTC (agent: Claude):** the check scored κ **0.5819** on `own_L` (18,140 patches), against 0.5818 for the saved model and 0.5311 for the replication run on L. Its validation curve matches the saved run's epoch by epoch (0.5074, 0.5537, … best 0.5929 at epoch 19, early stop at 29), so today's code reproduces the September run.
  - **Reading:** above the 0.556 midpoint, so the gap is the training list. Cutting training from 339,081 to 202,792 patches costs this small network about 0.05 κ, where MobileNet small lost 0.0035.
  - **Action:** both workers resume unchanged. The guard now takes `--accepted diagnostics/bench2017r/guard_accepted.txt`; this one cell is listed there, and any new cell over 0.04 still stops the queue.
  - **For the paper:** the shared list costs small networks up to 0.05 κ against training on everything available. The input comparison is unaffected, because every input trains on L.

### Scope of the replication reduced (2026-12-24; the author's decision, written by agent Claude before any seed-1 or seed-2 run)

- **Why:** the paper is about the global, multitemporal map; the So2Sat benchmark supports it. It has to justify three choices behind the map: embeddings over raw Sentinel-1/2, Tessera over AlphaEarth, and Tessera v1.1 costing nothing against Tessera v2. A three-seed ladder of every model is not needed for that.
- **Results seen when this was decided:** three seed-0 runs of the registered queue (Tessera v2 shallow CNN nano and small, FCN-8 nano) and the training-list check above. No seed-1 or seed-2 run existed, so the reduction is not a selection after seeing replicate results.
- **Kept, three seeds each (mean and spread, the registered statistics):**
  - Classification: linear probe, MobileNet nano, MobileNet small, for Tessera v1.1, Tessera v2 and raw Sentinel-1/2.
  - Segmentation: U-Net small with gaps masked, for Tessera v1.1 and Tessera v2.
  - AlphaEarth gets the same cells once the check below is read (its seeds 1 and 2 are held).
- **Kept, seed 0 only:** Tessera v2 ResNet nano and small, so the one-seed table of every model is trained on list L for Tessera v2.
- **Cut (not run):** seeds 1 and 2 of shallow CNN nano/small and ResNet nano/small (32 runs); FCN-8 nano/small and U-Net nano beyond what exists (22 runs); the gaps-as-zeros check of Tessera v1.1 at seeds 1 and 2 (8 runs). Those models keep one seed and are reported as such. The zero-gap check concerns only the 2017 gaps; the maps start in 2018.
- **Already done or running outside the kept set:** Tessera v2 shallow CNN nano and small, FCN-8 nano and U-Net nano at seed 0. They are kept and scored.
- **Queue now:** 35 jobs (`bash scripts/model_matrix/run_bench2017_replicate.sh list`); `BENCH2017R_SCOPE=full` lists the 109 registered jobs, so the cut runs can still be run. 12 AlphaEarth runs are held (`list held`).
- **Order:** the AlphaEarth check first, then Tessera v2 seed 0, then seeds 1 and 2. Worker 0 takes segmentation jobs first and worker 1 classification jobs first, so the usual load is one of each, the pairing the throughput check covered.
- **Unchanged:** recipe, patch list, scorer, the two-level bootstrap for cells with three seeds, and the 0.04 stop rule on new seed-0 Tessera v2 and AlphaEarth (old copy) models.

### Pre-registration: AlphaEarth from the current mosaic (2026-12-24; the author's decision, written by agent Claude before any run)

- **Why:** every AlphaEarth model so far uses the old source.coop copy (`alpha_earth_coop`, tiles deleted 2026-10-26, extractions kept). The product a reader can get today is the mosaic (`aef_mosaic`, `tge-labs/aef-mosaic`), regridded from the same source files. AlphaEarth also covers every year globally, so the map's choice of Tessera rests on this comparison.
- **Known beforehand (measured 2026-10-26, 2017):** against the old patch files the mosaic's arrays have the same shape, 70% (Nairobi) and 61% (London) of vectors per patch are identical, and the median cosine is 1.000 (worst 0.98). So a small effect is expected; that is an expectation, not a rule.
- **Data:** `scripts/model_matrix/run_bench2017r_aefm_extract.sh` extracts 2017 for every So2Sat patch and every valid city grid tile into `AEF_Mosaic` (about 190 GB on `/maps`, by the old copy's size). Each part is released to the queue only with at least 99% of the old copy's file count and, on a 300-file sample, identical shapes and at least 99% of pixels finite.
- **Runs, seed 0, the replication recipe:** linear probe, MobileNet nano, MobileNet small (list L) and U-Net small (gaps masked), on the mosaic (`bench2017r-aefm-*`) and on the old copy (`bench2017r-aef-*`): 8 runs.
- **Score:** `scripts/model_matrix/run_bench2017r_aefcheck_score.sh` → `diagnostics/bench2017r_aefcheck/`. Pooled κ on the shared test patches (`common` for classifiers, `common_seg` for the U-Net), paired city bootstrap, beside Tessera v1.1's seed-0 models and the saved old-copy models.
- **Rules, fixed before the result:**
  1. **Does the copy matter?** Mosaic minus old copy, same recipe, four models. All four within ±0.04: the copies are interchangeable for this benchmark. Any difference beyond ±0.04 with an interval that excludes 0: the copy matters, and old-copy results do not stand for AlphaEarth. Anything else: not separable with one seed.
  2. **Does the paper's claim hold on the mosaic?** Tessera v1.1 minus mosaic for MobileNet small and U-Net small, the two models where Tessera was clearly ahead of the old copy (+0.078 and +0.128). The claim "Tessera ahead of AlphaEarth with the stronger models" holds if both differences exceed 0.04 with intervals that exclude 0. If not, the paper says the two are not separable and the choice of Tessera for the maps needs another argument; the author decides.
  3. **Which copy carries AlphaEarth in the paper** is the author's decision once the check is read; the 12 held runs then go to that copy. Agent's recommendation: the mosaic, because it is the copy readers can obtain.

### Replication stopped a second time; the mosaic has no 2017 data for Santiago (2026-12-28, agent: Claude)

Read on 2026-12-28. The queue had been idle since 2026-12-24 22:16 UTC, with 5 of the 35 reduced-scope jobs done, 0 failed.

- **Stop rule, second firing (2026-12-24 21:25 UTC):** Tessera v2 U-Net nano, gaps masked, seed 0 (the last job of the earlier queue): κ 0.537 on `own_L` against 0.470 for the saved model, +0.067.
  - **Same seed, same data** (8,317 / 4,744 / 977 tiles). The two validation curves agree for two epochs (0.0421 and 0.0424; 0.4460 and 0.4460) and then drift apart. The saved run peaked at epoch 7 (0.690) and stopped at 17; the new one peaked at epoch 22 (0.718) and stopped at 32.
  - **Reading:** run-to-run variation of segmentation training, not a change of recipe. Two segmentation runs with one seed can differ by 0.07 κ on the test patches, so the 0.04 limit, set from the spread of classifiers, is too tight for segmentation. FCN-8 nano happened to agree within 0.002.
  - **Classification cells all pass:** Tessera v2 linear probe −0.001, MobileNet nano +0.000; AlphaEarth old copy on list L: linear probe −0.026 (0.492), MobileNet nano −0.016 (0.559), MobileNet small +0.024 (0.564).
- **AlphaEarth mosaic, 2017 extraction (finished 2026-12-24 17:18 UTC):** every file was written (352,366 / 24,119 / 24,188 patches; 18,523 grid tiles, the old copy's counts), but neither part passed the release check: 0.883 of pixels finite in the patch sample and 0.977 in the grid sample, under the 0.99 required. The mosaic jobs did not run.
  - **Cause, checked against the store:** the mosaic holds no 2017 data over Santiago. A direct read of the store at three points in the city is 100% nodata in 2017 and complete in 2018 and 2019; Sydney, Nairobi, Buenos Aires, São Paulo and Lima are complete in 2017. The reader is not at fault.
  - **Extent** (centre pixel of every patch, `diagnostics/bench2017r_aefcheck/aef_mosaic_2017_empty_patches.parquet`): testing 2,418 of 24,188 empty (Santiago, all 2,409); validation 2,521 (Santiago all 2,389, Mumbai 108); training 1,293 of 352,366 (Cape Town 896, New York 320, Lisbon 45, Amsterdam 9, Melbourne 2).
  - **The source still lists Santiago:** the index of the source files has a 2017 file over the city (zone 19S), and the old copy, made from those files, has no invalid pixel in the same test patches. So this is a hole in the mosaic, not in AlphaEarth.
- **Waiting for the author:** how to resume after the stop, and whether the mosaic check runs on the eight scored cities the mosaic covers.

### Replication resumed; the AlphaEarth check runs on eight cities (2026-12-28; the author's decisions, written by agent Claude before any run)

- **Stop rule changed.** Segmentation cells over 0.04 are reported in `guard.log` and no longer stop the queue (`bench2017r_guard.py --stop-pipelines classification`). The 0.04 stop stays for classifiers. Tessera v2 U-Net nano (+0.067) is recorded as run-to-run variation, diagnosis in the section above.
- **Order changed (agent):** Tessera v2 ResNet nano and small at seed 0 move to the end of the queue. They are the only jobs the stop rule can still stop, so a stop would leave nothing waiting behind them.
- **AlphaEarth check, deviations from its pre-registration:**
  1. **Release check replaced.** The "99% of pixels finite" check failed because the mosaic has no 2017 data for Santiago, not because the extraction is wrong (store read directly, section above). The 6,171 patches with every pixel empty were deleted, so they count as not covered, as gaps do for every other input (`diagnostics/bench2017r_aefcheck/aef_mosaic_2017_removed_patches.csv`: testing 2,418, validation 2,512, training 1,241). The 61 partly empty patches and all grid tiles are kept; masking handles them.
  2. **Population.** On the shared list L the mosaic has data for 15,751 of the 18,141 test patches, in eight of the nine scored cities (Santiago's 2,381 and 9 without a city are gone). Rules 1 and 2 are read on those patches; the scorer restricts the old copy and Tessera v1.1 to the same patches. Segmentation drops Santiago's patches through the mask.
  3. **Training and selection.** None of L's 204,482 training patches is lost. The mosaic's validation set is 15,414 of 17,752 patches (no Santiago), so its models are selected without Santiago while the old copy's are selected with it. This cannot be removed without retraining the old copy; it is stated with the result.
  4. **Smoke test before release:** a one-epoch linear probe and a scoring pass on the mosaic (`/scratch/acz25/eo_fm/output/bench2017r_smoke/`, not a result). The mosaic jobs are released only if both exit 0.
- **For rule 3 (which copy the paper reports):** the Santiago gap is an argument for the old copy, which is complete for 2017. The decision stays the author's, after the check.
- **Smoke test passed, 2026-12-28 16:08 UTC (agent: Claude):** the one-epoch linear probe on the mosaic built its data as registered (204,482 training, 15,414 validation and 15,751 test patches on L) and the scoring pass wrote probabilities for the 21,770 test patches the mosaic has. The four mosaic jobs are released (`ready_aefm_cls`, `ready_aefm_seg`). Queue at release: 5 done, 2 running, 28 waiting, 0 failed.

### Result: AlphaEarth from the current mosaic against the old copy (read 2026-12-29, agent: Claude)

All eight runs of the check finished on 2026-12-28 (last one 21:16 UTC), 0 failed. Scores are pooled κ at seed 0 with a paired city bootstrap, on the patches the mosaic covers: 15,751 test patches in eight cities for classifiers (`common`), 13,639 for the U-Net (`common_seg`). Files: `diagnostics/bench2017r_aefcheck/bench2017_scores.md`, `bench2017_pairs.csv`, `bench2017_per_city.csv`.

| Model | Mosaic | Old copy, list L | Old copy, saved model | Tessera v1.1 | Mosaic − old copy | Tessera v1.1 − mosaic | Tessera v1.1 − old copy |
|---|---|---|---|---|---|---|---|
| Linear probe | 0.521 | 0.522 | 0.552 | 0.554 | −0.000 [−0.001, +0.000] | +0.033 [−0.008, +0.088] | +0.032 [−0.008, +0.087] |
| MobileNet nano | 0.538 | 0.588 | 0.590 | 0.607 | −0.050 [−0.112, +0.002] | +0.069 [−0.014, +0.178] | +0.019 [−0.080, +0.122] |
| MobileNet small | 0.545 | 0.586 | 0.556 | 0.640 | −0.041 [−0.104, +0.017] | +0.095 [+0.003, +0.193] | +0.054 [−0.051, +0.157] |
| U-Net small, gaps masked | 0.428 | 0.478 | 0.407 | 0.544 | −0.051 [−0.144, +0.011] | +0.117 [+0.031, +0.223] | +0.066 [−0.011, +0.168] |

- **Rule 1, does the copy matter: not separable with one seed.** Three of the four differences are just beyond −0.04, so the copies are not shown to be interchangeable; no interval excludes 0, so the copy is not shown to matter either.
  - **The linear probe is the same on both copies,** to three decimals pooled and within 0.003 in every city. It sees only the mean of each patch, so the two copies hold the same content at patch level.
  - **The three networks are lower on the mosaic, but not city by city.** The pooled gaps come from one or two cities each: Moscow −0.21 (MobileNet nano); Jakarta −0.41 and Mumbai −0.17 (MobileNet small); Nairobi −0.30 and Jakarta −0.24 (U-Net). The mosaic is lower in 6, 5 and 4 of the 8 cities. That pattern fits run-to-run variation better than a loss of detail from regridding, but one seed cannot tell them apart.
  - **For scale:** two old-copy runs of the same model differ by as much. List L against the saved model, on these patches: MobileNet small +0.030, U-Net small +0.072.
- **Rule 2, Tessera ahead with the stronger models: holds as registered.** Tessera v1.1 minus mosaic is +0.095 [+0.003, +0.193] for MobileNet small and +0.117 [+0.031, +0.223] for U-Net small. Both exceed 0.04 and both intervals exclude 0.
  - **Narrowly for the classifier:** its lower bound is +0.003, and on the smaller `common_seg` population the same difference is +0.094 [−0.002, +0.194].
  - **Not part of the rule:** against the old copy retrained on list L, Tessera v1.1 is ahead by +0.054 and +0.066, and neither interval excludes 0. On all nine cities (Santiago included; `diagnostics/bench2017r/bench2017_pairs.csv`) the same comparison gives +0.054 [−0.041, +0.147] and +0.037 [−0.051, +0.137].
  - **Reading:** Tessera v1.1 scores higher than every AlphaEarth run in the table (four models, three AlphaEarth runs each), by 0.002 to 0.14. The size of the lead depends on which AlphaEarth run it is set against, and at one seed only the comparisons with the mosaic and with the saved old-copy models exclude 0. The three-seed means are what can settle the size.
- **Deviation that bears on the reading:** the mosaic's models were selected on a validation set without Santiago (15,414 patches against 17,752), as registered on 2026-12-28.
- **Rule 3, which copy carries AlphaEarth in the paper: waiting for the author.** The 12 held AlphaEarth runs go to that copy.
  - **Agent's recommendation, changed from the one registered on 2026-12-24: the old copy in the main table, the mosaic as a stated check.** Reasons: (1) it is complete for 2017, so AlphaEarth is scored on the same nine cities and patches as every other input; (2) it gives AlphaEarth its higher scores, so the comparison with Tessera is the conservative one; (3) the linear probe shows the two copies hold the same content. Cost: readers cannot download that copy, which the paper has to say, with this check beside it.

### Pre-registration: AlphaEarth in the paper is the current mosaic (2026-12-29; the author's decision, written by agent Claude before any AlphaEarth seed-1 or seed-2 run)

- **Decision (author, rule 3 of the check):** the paper reports AlphaEarth from the current mosaic (`aef_mosaic`), "the safest option". The agent had recommended the old copy; the old copy's four seed-0 runs on list L stay as the check and get no further seeds.
- **What follows from it:**
  - **Eight cities.** The mosaic has no 2017 data for Santiago, so every comparison with AlphaEarth is read on the test patches all inputs share: eight of the nine scored cities. The scorer restricts the other inputs to those patches.
  - **Nine-city scores are untouched.** Tessera v1.1, Tessera v2 and Sentinel-1/2 keep their scores on all nine cities in `diagnostics/bench2017r/`. How the paper's table shows the two populations is decided when the numbers are in.
  - **Selection.** Every mosaic model is selected on a validation set without Santiago (15,414 of 17,752 patches), as in the check.
- **Runs, 12, the replication recipe on list L** (`bash scripts/model_matrix/run_bench2017_replicate.sh list held aefm`):
  - Seeds 1 and 2 of the linear probe, MobileNet nano, MobileNet small and U-Net small with gaps masked (8 runs). With the seed-0 runs of the check, the headline models have three seeds.
  - Seed 0 of shallow CNN nano and small and ResNet nano and small (4 runs), for the one-seed table.
- **Not run:** FCN-8 nano and small and U-Net nano on the mosaic. AlphaEarth has those models only on the old copy, so they are left out of an AlphaEarth column unless the author asks for the three runs.
- **Score:** `BENCH2017R_ALPHAEARTH=mosaic bash scripts/model_matrix/run_bench2017r_score.sh` → `diagnostics/bench2017r_mosaic/`. Same scorer and statistics as the replication: seed means, and paired differences of seed means with the two-level bootstrap (cities, then seeds).
- **Rule, fixed before the result:** "Tessera ahead of AlphaEarth with the stronger models" holds if Tessera v1.1 minus AlphaEarth, on three-seed means, exceeds 0.04 with an interval that excludes 0 for both MobileNet small (`common`) and U-Net small (`common_seg`). If not, the paper says the two are not separable and the choice of Tessera for the maps needs another argument. Tessera v2 minus AlphaEarth is reported beside it and is not part of the rule.
- **Stop rule:** none for mosaic runs, because no saved mosaic model exists to read them against. Three failed jobs still stop the queue.
- **Queue:** 47 jobs (35 + 12). Each seed's mosaic runs follow that seed's other inputs; the four seed-0 mosaic models come next; the two Tessera v2 ResNet jobs stay last, since they are the only ones the stop rule can stop.

### Pre-registration: the three remaining segmentation models on the AlphaEarth mosaic (2026-12-29; the author's decision, written by agent Claude before any of the three runs)

- **Decision (author):** FCN-8 nano, FCN-8 small and U-Net nano are run on the mosaic too, so that every AlphaEarth number in the paper comes from one copy. This replaces the "Not run" item of the section above.
- **Runs, 3, seed 0, gaps masked, the replication recipe on list L:** `bench2017r-aefm-mask-fcn8-nano-s0`, `bench2017r-aefm-mask-unet-nano-s0`, `bench2017r-aefm-mask-fcn8-small-s0`. One seed each, as these models have for every other input. Selected on the validation set without Santiago, like every mosaic model.
- **What they are for:** the one-seed table of segmentation models. No choice behind the maps rests on them and they are not part of the rule above.
- **How they are read, fixed before the result:** on the eight cities (`common_seg` in `diagnostics/bench2017r_mosaic/`), beside the other inputs on the same patches. With one seed, no difference between inputs is called from them: two trainings of the Tessera v2 U-Net nano with the same seed and data differed by 0.067 kappa (section "Replication stopped a second time"), and that caveat goes with the table.
- **Stop rule:** none, as for every mosaic run. **Score:** unchanged; the mosaic scoring already looks for these three files.
- **Queue:** 50 jobs (47 + 3). The three runs follow the other segmentation jobs.
- **Order in which workers take jobs, changed with it:** the two Tessera v2 ResNet jobs at seed 0 are now taken only when nothing else is left to claim, by either worker (`list for cls|seg` prints the order). They are the only jobs the stop rule can still stop. Before, they were last in the list but a worker that prefers classification reached them before the segmentation jobs it falls back to; with three more segmentation jobs waiting, a stop there could have stranded them. No run, recipe or score changes.
- **Cost:** 13 to 20 GPU-hours. The agent's first estimate of 10 was low: the same three models took 13.2 hours in all for Tessera v1.1 (run one at a time, 2026-12-21) and longer for Tessera v2 beside a second job (FCN-8 nano 10.3 hours, U-Net nano 6.7 hours).

### Result: the 2017 benchmark replication, three seeds for the headline models (read 2026-12-31, agent: Claude)

- **Queue:** 50 of 50 runs done, none failed; the last finished on 2026-12-30 at 21:08 UTC. Stop rule: no stopping cell among 14 seed-0 cells (both Tessera v2 ResNets are within 0.04 of their saved models; as before, one cell accepted by the author and two segmentation cells reported only).
- **Scores:** `diagnostics/bench2017r/` (nine cities: 18,140 test patches for classifiers, 15,678 for the comparison with segmentation; AlphaEarth there is the old copy, one seed, kept as the check) and `diagnostics/bench2017r_mosaic/` (eight cities, no Santiago: 15,750 and 13,628; AlphaEarth is the mosaic, the paper's). Kappa; mean ± standard deviation over three seeds; differences with 95% intervals from the two-level bootstrap (cities, then seeds; 2,000 resamples, so interval ends carry about ±0.004 of resampling noise).

| Model | Tessera v1.1 | Tessera v2 | Sentinel-1/2 | | Tessera v1.1 | Tessera v2 | AlphaEarth (mosaic) | Sentinel-1/2 |
|---|---|---|---|---|---|---|---|---|
| | *nine cities* | | | | *eight cities* | | | |
| Linear probe | 0.537 ± 0.000 | 0.523 ± 0.009 | 0.383 ± 0.001 | | 0.551 ± 0.002 | 0.552 ± 0.007 | 0.527 ± 0.005 | 0.391 ± 0.001 |
| MobileNet nano | 0.581 ± 0.008 | 0.596 ± 0.026 | 0.571 ± 0.019 | | 0.601 ± 0.014 | 0.635 ± 0.021 | 0.551 ± 0.011 | 0.595 ± 0.020 |
| MobileNet small | 0.615 ± 0.003 | 0.598 ± 0.033 | 0.571 ± 0.009 | | 0.641 ± 0.002 | 0.629 ± 0.047 | 0.543 ± 0.010 | 0.602 ± 0.009 |
| U-Net small | 0.541 ± 0.023 | 0.556 ± 0.026 | – | | 0.565 ± 0.019 | 0.592 ± 0.006 | 0.479 ± 0.047 | – |

- **Rule registered on 2026-12-29, "Tessera ahead of AlphaEarth with the stronger models": holds.** Tessera v1.1 minus AlphaEarth, three seeds each, eight cities: MobileNet small +0.097 [+0.037, +0.158] (`common`); U-Net small +0.087 [+0.020, +0.174] (`common_seg`). Both exceed 0.04 and both intervals exclude 0.
  - Reported beside it, not part of the rule: Tessera v2 minus AlphaEarth +0.086 [+0.004, +0.159] (MobileNet small) and +0.113 [+0.061, +0.193] (U-Net small).
  - Not separable: the linear probe (Tessera v1.1 minus AlphaEarth +0.025 [−0.067, +0.116]) and MobileNet nano for Tessera v1.1 (+0.051 [−0.013, +0.122]; Tessera v2 +0.084 [+0.022, +0.162]).
  - The seven one-seed AlphaEarth models are all below both Tessera versions, by 0.03 to 0.10 (shallow CNN 0.502 and 0.524, ResNet 0.551 and 0.534, FCN-8 0.441 and 0.467, U-Net nano 0.465). As registered, no difference is called from them.
- **The three choices behind the maps (scope of 2026-12-24):**
  1. **Embeddings over raw Sentinel-1/2: clear only with the linear probe.** Nine cities, three seeds: Tessera v1.1 minus Sentinel-1/2 +0.154 [+0.080, +0.224] (linear probe), +0.010 [−0.053, +0.070] (MobileNet nano), +0.044 [−0.014, +0.097] (MobileNet small). Tessera v2: +0.140 [+0.070, +0.211], +0.025 [−0.042, +0.095], +0.027 [−0.038, +0.090]. With a trained network the embeddings are not separable from the raw bands on this benchmark. AlphaEarth (eight cities) is above Sentinel-1/2 with the linear probe (+0.136 [+0.008, +0.242]) and below it with MobileNet nano and small (−0.045 [−0.133, +0.032], −0.059 [−0.126, +0.003]).
  2. **Tessera over AlphaEarth: holds** (the rule above).
  3. **Tessera v1.1 costs nothing against Tessera v2: no model separates them.** Nine cities, three seeds, v1.1 minus v2: +0.014 [−0.029, +0.062] (linear probe), −0.015 [−0.071, +0.047] (MobileNet nano), +0.017 [−0.029, +0.062] (MobileNet small), −0.015 [−0.063, +0.041] (U-Net small). The six one-seed models both have range from −0.040 to +0.043, every interval including 0.
- **Spread between seeds.** Tessera v1.1 classifiers: 0.000 to 0.008 (nine cities); Tessera v2: 0.009 to 0.033, with one MobileNet small seed at 0.560 against 0.622 and 0.611. AlphaEarth U-Net small: 0.428, 0.519, 0.489. So on this measure Tessera v1.1 is the steadier input for classifiers; three seeds, a description and not a test.
- **Single cities.** Jakarta has 317 test patches and its kappa for one model moves by 0.38 to 0.58 between seeds; the earlier one-seed statement that Jakarta fell from 0.72 to 0.42 on the reduced training list is within that. No single-city claim should rest on Jakarta.
- **One-seed table, all inputs on one recipe.** Complete except one cell: Tessera v2 FCN-8 small with gaps masked was never trained (cut on 2026-12-24; the stored one has gaps as zeros and the full training list). One run of about six GPU-hours would fill it; not launched, it is outside the registered scope.
- **Files:** `bench2017_scores.csv`, `bench2017_seed_means.csv`, `bench2017_seed_pairs.csv`, `bench2017_per_city.csv` in both folders.

### Pre-registration: Tessera v2 FCN-8 small with gaps masked (2026-12-31; the author's decision, written by agent Claude before the run)

- **Decision (author):** train the one model missing from the one-recipe table, so that Table 3 of the paper has no empty Tessera v2 cell.
- **Run:** `bench2017r-v2-mask-fcn8-small-s0`: seed 0, gaps masked, the replication recipe on list L. It is one of the 109 jobs registered on 2026-12-22 and was cut on 2026-12-24; nothing about it changes.
- **What it is for:** the one-seed table (both panels). No choice behind the maps rests on it.
- **How it is read, fixed before the result:** kappa on `common_seg`, nine cities (`diagnostics/bench2017r/`) and eight cities (`diagnostics/bench2017r_mosaic/`). Its difference from Tessera v1.1 FCN-8 small (0.544 and 0.564) is reported with its interval, whatever it is; the paper's sentence that the one-seed models agree between the two Tessera versions is then rewritten for seven models from what the run shows. With one seed, no difference between inputs is called from it (same-seed reruns of a segmentation model differ by up to 0.067).
- **Stop rule:** segmentation is report-only. The guard prints this cell against the stored Tessera v2 FCN-8 small, which was trained with gaps as zeros on every available patch; a gap between the two is expected and is not a fault.
- **Queue:** 51 jobs; one worker. **Cost:** five to ten GPU-hours (the same model took 5.5 hours for Tessera v1.1; Tessera v2 FCN-8 nano took 10.3 beside a second job).

### Result: Tessera v2 FCN-8 small with gaps masked (read 2026-12-31, agent: Claude)

- **Run:** `bench2017r-v2-mask-fcn8-small-s0` finished on 2026-12-31 at 11:10 UTC, exit 0, after 3.5 hours (the estimate was five to ten; it ran alone on the GPU). Early stop at epoch 20, best validation kappa 0.698. Queue: 51 of 51 done, none failed. Both scorings ran after it without errors.
- **Read as registered, `common_seg`, kappa:** nine cities (15,678 patches) **0.545**; eight cities (13,628 patches) **0.579**.
- **Against Tessera v1.1 FCN-8 small, Tessera v1.1 minus Tessera v2:** −0.001 [−0.051, +0.043] on nine cities (0.544 against 0.545) and −0.016 [−0.061, +0.025] on eight (0.564 against 0.579). Both intervals include 0; with one seed no difference is called.
- **The seven one-seed models both Tessera versions now have:** differences from −0.040 to +0.043, every interval including 0. The range is the one the six models had; this model sits in the middle of it.
- **Beside AlphaEarth (eight cities, one seed, part of no rule):** Tessera v2 minus AlphaEarth +0.113 [+0.014, +0.208] (0.579 against 0.467). The seven one-seed AlphaEarth models are now below both Tessera versions by 0.03 to 0.11 (0.03 to 0.10 before this run).
- **Guard, report only:** 0.545 against 0.539 for the stored Tessera v2 FCN-8 small (gaps as zeros, every available patch), a gap of +0.006 on the 15,692 patches both score. No stopping cell among 15 seed-0 cells.
- **Per city, nine cities (this model / Tessera v1.1 FCN-8 small):** Jakarta 0.754 / 0.515 (243 patches), Moscow 0.466 / 0.463, Mumbai 0.413 / 0.471, Munich 0.846 / 0.826, Nairobi 0.402 / 0.311, San Jose 0.675 / 0.698, Santiago 0.279 / 0.373, Sydney 0.560 / 0.597, Tehran 0.615 / 0.542. Outside Jakarta the two differ by at most 0.09 in either direction.
- **On every patch each model can score (`full`):** 0.566 on 19,918 patches, against 0.453 for Tessera v1.1 with gaps as zeros (19,970) and 0.547 for Tessera v1.1 with gaps masked (16,878). Tessera v1.1 with gaps as zeros is now below Tessera v2 with all four segmentation models.
- **The one-recipe table is complete:** every model for every input it applies to.
- **Paper (`~/papers/lcz-mapping-paper/main.tex`):** both Tessera v2 cells for the larger FCN-8 filled in Table 3 (0.545, 0.579); the caption sentence about the missing model and the author note on the empty cell removed; R1 now says seven one-seed models (same range) and 0.03 to 0.11 for AlphaEarth.
