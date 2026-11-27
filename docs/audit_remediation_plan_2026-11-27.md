# Audit Remediation Plan (`2026-11-27`)

> **Status:** Phased remediation backlog derived from `docs/audit_2026-11-27.md`.  
> **Live Execution Plan:** `PLAN-multitemporal.md` remains the sole live execution plan. Nothing in Phase A modifies any Python code under `src/` or disturbs the running Stage 3.4 (S3.4) global inference workers. Phase B items execute on CPU after S3.4 inference finishes (before v1.0 smoothing and Stage 3.5 (S3.5) validation). Phase C items govern release v2 and the thesis benchmark chapter.  
> **Authorship:** Drafted 2026-11-27 by Agent (Gemini), aligned with peer-reviewed literature cited in `docs/audit_2026-11-27.md`.

---

## Phase A — Immediate Operational Guardrails (Safe While S3.4 Runs)

**Objective:** Eliminate data-loss risk and prevent premature smoothing without disturbing the four active S3.4 workers (`s34_w0`–`s34_w3`).

- [x] **A1. Archive audit report and remediation plan in `docs/`**
  - Saved `docs/audit_2026-11-27.md` and `docs/audit_remediation_plan_2026-11-27.md`, and recorded them in `CHANGELOG.md` and `STATUS.md`.
- [x] **A2. Back up branch `multitemporal/stage1` to `origin`**
  - Pushed `multitemporal/stage1` (`a972b80`) to `origin/multitemporal/stage1` (`git push -u origin multitemporal/stage1`), mirroring all Stage 1–3 commits and the audit docs off the full `/home` partition (`202G / 212G`, `1.9 GB` free).
  - Left pre-existing staged edits (`.gitignore`, `pyproject.toml`) and unstaged user files (`AGENTS.md`, `R/`, etc.) untouched.
- [x] **A3. Audit `/home` disk consumption & S3.4 live process health**
  - Verified `/home/acz25` uses only `~12 GB` total (`4.0G repos`, `3.2G .vscode-server`, `2.0G .claude`, `1.1G .local`, `493M .gemini`); the remaining `~190 GB` belongs to other users on the shared `/home` volume. Coordinate with host admin to free `/home`, and keep all large files strictly under `${DATA_DIR}`.
  - Verified all four S3.4 workers (`s34_w0` CUDA, `s34_w1`–`s34_w3` CPU) and `s34_smooth` are alive and progressing cleanly (`1,643 / 17,008` tile-years done, `0` failed at `2026-11-27 16:31 UTC`).
- [ ] **A4. Manual S3.4 completion gate (do not edit running job scripts in-place)**
  - Because `/maps/acz25/logs/multitemporal/jobs/s34_worker_body.sh` lacks `set -e` and prints `"== S3.4 worker I/4 done"` unconditionally, monitor worker PIDs and `global_maps.py status` weekly (and before smoothing begins).
  - If any worker exits early, kill `s34_smooth_body.sh` before resuming that worker shard so `smooth` does not run on an incomplete manifest.
  - Before any future launch, update the template worker script to use `set -euo pipefail` and exit cleanly without echoing `"done"` on non-zero return codes.

---

## Phase B — Pre-Smooth, S3.5 Validation, and S3.6 Release v1.0 Fixes (CPU-Only, Zero Re-Inference Cost)

**Objective:** Fix every issue that affects v1.0 smoothed maps, v1.0 release layers, and v1.0 accuracy/change reporting using the `_raw_probs.tif` and `_emb32.tif` files S3.4 is already producing.

### B1. Fix Probability Normalization & the `8.27`-Nat `uint8/255` Quantization Cliff Before Running `global_maps.py smooth`
- **Targets:** `src/global_maps.py:619-628`, `src/utils/lcz_temporal.py:121-127`, `src/temporal_maps.py:196-205`.
- **Changes:**
  1. Renormalize `uint8`-decoded `_raw_probs.tif` across the 17 classes per observed cell (`p = p / p.sum(axis=1, keepdims=True)`) so unnormalized Gaussian-smoothed volumes (currently summing to `0.46–1.74`) become proper probability distributions prior to Hidden Markov Model (HMM) decoding and forward–backward posterior computation.
  2. Replace `FLOOR = 1e-6` for `uint8`-quantized inputs with a quantization-consistent floor (`0.5 / 255.0 ≈ 1.96e-3`, or `1 / 510.0`), eliminating the artificial `8.27`-nat jump between `0/255` and `1/255`.
  3. Re-verify `bar = 3.0` (and bars `1, 2, 3`) on the 27 Stage 2.5 (S2.5) areas' saved `_raw_probs.tif` on CPU (`< 5 min`) to confirm the change layer behavior and user's/producer's accuracy before running `global_maps.py smooth` on v1.0.
  4. Upgrade `qa.tif` bitmask dtype (`global_maps.py:637`) from `uint8` to `uint16` so future additions (2017 or 2026+) do not silently overflow 8 bits.
  5. Document excursion semantics (`n_changes >= 2` where `path[0] == path[-1]`) explicitly in `change.tif` band descriptions.
- **Tests:** Add unit tests in `tests/test_lcz_temporal.py` and `tests/test_global_maps.py` verifying (a) `p` renormalization invariance, (b) continuity across `p = 0.0019` vs `0.0020` under `uint8` round-trip, and (c) `T > 8` bitmask preservation.

### B2. Fix Scorers & Report Honest Leak-Free Sensitivity Tables (S1.4 / S3.3 / S3.5)
- **Targets:** `src/diagnostics/s33_pilot.py`, `src/diagnostics/s24_maps.py`, `src/diagnostics/s25_change.py`, `src/diagnostics/s14_report.py`, `src/training/polygon_eval.py`, `src/diagnostics/s30_audit.py`.
- **Changes:**
  1. **Exclude `eval_year == y` self-comparisons** in the Test B paired temporal check (`s33_pilot.py:332-339`, `s24_maps.py:117`, `s25_change.py:127`) so `69%–92%` of rows are no longer tautological self-matches.
  2. **Report all-unit Test A alongside S2.1-stable Test A** in `s33_pilot.py` Check 2 so OSM-completeness selection bias (Moscow 2018 anomaly) cannot mask negative all-unit temporal shifts (`-0.049` in 2023).
  3. **Filter `u.raw > 0`** before scoring `product, raw` (`s33_pilot.py:296-298`, fixing the `123` Guangzhou nodata units scored as class 0 errors) and verify all smoothed/change/QA outputs plus empty sliver tiles in Check 4 (`s33_pilot.py:376`).
  4. **Fix single-class city $\kappa$ (`polygon_eval.py:39`)** by requiring `g.y.nunique() > 1` (matching `s30_audit.py` and fixing the `Mojokerto` distortion in `Asia-Southeast`) and stop counting `NaN`-$\kappa$ cities in reported city counts.
  5. **Fix `s14_report.py` CI placement** (never display ensemble CIs on 3-seed mean rows) and exclude `val_A` from `test_A` in `s24_maps.py:63-65`.
  6. **Leak-free Test B sensitivity table:** Score the frozen v1.0 rasters (and S1.4 R2) both on the frozen Test B split and on **strictly leak-free Test B** (excluding the 4 sparse So2Sat training cities `Chicago`, `Caracas`, `Buenos Aires`, `Philadelphia` and blocks within `20 km` of any So2Sat training patch), plus report **Quantity Disagreement and Allocation Disagreement** (Pontius & Millones, 2011), **macro-F1**, **per-class User's and Producer's Accuracy**, and **$\text{OA}$, $\text{OA}_u$, $\text{OA}_{bu}$, $\text{OA}_w$** (Demuzere et al., 2022; Stehman & Foody, 2019).
  7. **Regional and temporal calibration audit (Ovadia et al., 2019):** Measure 100 m Expected Calibration Error (ECE) and Brier score per region and per year on held-out Test B to quantify regional sensitivity differences under `bar = 3.0`.
  8. **Disentangle the 2022 change peak:** Run bar-3 decoding on truncated/reversed sub-windows (`2018–2023`, `2020–2025`) across the S3.3 pilot tiles to separate mechanical mid-series peaking from the Sentinel-1B constellation discontinuity.

### B3. Redesign the Stage 3.5 (S3.5) Global Change Sample Strictly Per Olofsson et al. (2014) & Stehman (2014)
- **Targets:** `src/diagnostics/s25_candidates.py`, `src/diagnostics/s25_change.py`, new `src/diagnostics/s35_change.py` (or refactored S3.5 module).
- **Changes (must complete BEFORE drawing S3.5 sites, Decision D12):**
  1. **Stratify directly on the released v1.0 global change layer** (matching map strata to sampling strata eliminates Stehman post-stratification denominator bias).
  2. **Global compromise / proportional allocation (`n_h >= 25–50` per stratum)** across the entire v1.0 domain (spatially balanced by region, never equal-per-AOI with `n = 1` per cell, which collapsed Kish $n_{\text{eff}}$ to `2.06–8.27`). Use exact closed-form Olofsson et al. (2014) / Stehman (2014) standard-error formulas instead of pooled-across-AOI bootstrap.
  3. **Remove cross-stratum `500 m` exclusion bias** on `buffer` strata (use within-stratum minimum spacing or spatially balanced Generalized Random Tessellation Stratified (GRTS) sampling).
  4. **Fix response-design parsing & matching bugs from S2.5:**
     - Do not discard `2017` when `2018` imagery post-dates early-2018 construction (fixes the `s25-063`/`s25-084` `-0.118` UA bug).
     - Match **both** map change scope and exact change kind against reference change kind (fixes `ref_scope` mismatch at `s25_candidates.py:292`).
     - Fix `year_lo`/`year_hi` change-interval dating under temporary excursions (`s25_candidates.py:135-137`).
     - Handle `cant_tell` non-response via sensitivity bounds (worst-case / best-case) rather than silent MCAR re-scaling.
     - Keep all reported summary statistics (`to-class`, `change_year`, `held back`) design-weighted and population-separated.

### B4. Stage 3.6 (S3.6) Product Layers and Mosaicking Resolution
- **Targets:** `src/global_maps.py`, S3.6 release tooling.
- **Changes:**
  1. **Resolve UTM-zone boundary `25%` nodata gaps:** Because `domain_mask(all_touched=False)` leaves `100 m` nodata gaps on `23–27%` of boundary rows when mosaicking per-zone tiles, either ship per-zone Cloud-Optimized GeoTIFF (COG) tiles with a SpatioTemporal Asset Catalog (STAC) index and an explicit `zone_overlap` QA flag, or construct any global display mosaic from unmasked blended probabilities (`all_touched=True` before cross-zone merge).
  2. **Add continuous uncertainty & change-evidence layers (Abercrombie & Friedl, 2016):** Compute per-cell **forward–backward HMM state posteriors** (`confidence_<year>`) and **`critical_bar` (log Bayes factor for change)** on CPU from `_raw_probs.tif` so users are not limited to the `5%` producer's accuracy binary mask.
  3. **Add an Area of Applicability (AOA) / Embedding Dissimilarity layer (Meyer & Pebesma, 2021):** Compute per-cell standardized distance in the 32-component PCA space (`_emb32.tif`) to the training-set embedding distribution (CPU-only, zero GPU cost), flagging spatial/temporal extrapolation regions (especially Africa, Central America, and multi-year tropical cloud-gap regions like Bogotá).

---

## Phase C — Release v2 Modelling, Data Integrity, and Thesis Benchmark Chapter

**Objective:** Fix every core training, model, split, label, and infrastructure bug before v2 retraining or resuming the paused benchmark chapter (`docs/benchmark_backlog.md`).

### C1. Fix Core Segmentation Model, Temporal Training, and Inference Bugs
1. **`FCN8` encoder downsampling (`src/models/fcn8.py:112-116`):** Change `pooled.append(pool(x))` to `x = pool(x); pooled.append(x)`. Add a unit test verifying intermediate feature-map strides `(H/2, H/4, H/8)`. Re-run FCN8 vs U-Net comparison (benchmark + S1.3 proxy) before relying on the 2026-09-05 decision.
2. **R4b temporal-consistency BatchNorm bug (`src/training/multisource.py:167-185`, `src/build_extended_labels.py:77-84`, `src/datasets/multisource_seg.py:396`):**
   - Pass only paired crops `x2[has_pair]` through the model with frozen/eval-mode BatchNorm (or an EMA teacher; Tarvainen & Valpola, 2017) so all-zero dummy tensors never touch `BatchNorm2d`.
   - Copy only pixels belonging to the stable unit's own `pid` in `build_extended_labels.py`, and restrict consistency masks to pixels valid in *both* sampled years.
   - Re-open and re-evaluate temporal-consistency training for v2 to reduce raw `44–81%` cell churn at the model level instead of relying solely on a 3-nat post-hoc barrier.
3. **Checkpoint & W&B provenance in `train_multisource_seg.py` (`src/train_multisource_seg.py:458-465`):** Write full `**provenance("tesserav1.1_dclimate")` (plus `patch_size`, `seed`, `labels`, git commit) into checkpoints and W&B config so `check_checkpoint_provenance` actively enforces Decision D0.
4. **Forked DataLoader shared RNG (`src/train_multisource_seg.py:427-430`, `src/datasets/multisource_seg.py:368-371`):** Do not call `channel_stats(ds, ...)` on the same `CropDataset` instance passed to `DataLoader` (or reset `ds._cache = ds._rng = None` and seed per worker via `worker_init_fn` + `os.getpid()`).
5. **Inference & smoothing correctness (`src/infer_roi.py`, `src/utils/lcz_smoothing.py`, `src/training/multisource.py:68`):**
   - Fix `SeedEnsemble.forward` to check `~torch.isfinite(x).all(dim=1, keepdim=True)` across all 128 channels (not channel 0 only).
   - Resolve the `accepts_nan = True` vs `distance_transform_edt` contradiction (`infer_roi.py:688-718`) so training and inference treat NaN boundaries identically and skip unnecessary 128-channel array copies on `unread` masked blocks.
   - Implement **normalized Gaussian convolution** (`gaussian_filter(p, σ_c) / gaussian_filter(valid, σ_c)`; Knutsson & Westin, 1993) + post-smoothing renormalization across classes, and dilate `need` (`infer_roi.py:247`) by `4 * max(σ_c)` so meridian/tile edges never zero-pad Gaussian kernels.
   - Repair `prob_u8` alongside `raster`/`conf_raster` when `repair_seams` fills thin seams (`infer_roi.py:1237`).
6. **Evaluation & calibration correctness (`src/datasets/multisource_seg.py:416-445`, `src/training/multisource.py:210-225`, `src/train_multisource_seg.py:240-286`):**
   - Intersect `EvalCrops` masks with `np.isfinite(s)` (enforcing `min_valid` consistently in eval and calibration).
   - Build `val_A` `setmask` from `items["y"]` directly (never from overlapping `test_A` rasters), balance `val_B` and `val_A` weights, fit temperature at **100 m post-smoothing**, and evaluate calibration out-of-sample (e.g., Leave-One-City-Out or regional folds).

### C2. Fix Split Design, Multi-Source Label Build, and Stability Rules for v2
1. **Eliminate all split leakage (`src/design_global_splits.py`, `src/extract_label_windows.py`, `lcz_wudapt/multitemporal.py`):**
   - Lock *all* non-culture-10 So2Sat training cities (regardless of patch count) out of `test_B`/`val`, or drop sparse So2Sat cities placed in `test_B`/`val` from training in `extract_label_windows.py`.
   - Apply `20 km` spatial buffers to So2Sat training patches as well as WUDAPT, include So2Sat `test_A` footprints in `buffer_drop`, buffer in local UTM/conformal projection (not `EPSG:6933`), quarantine `_rural` polygons around Tehran, and fix `snap_rural()` to include So2Sat cities.
   - Replace the tautological assertion in `tests/test_design_global_splits.py:115-119` with strict distance/split invariants.
   - Fix `aoi_table_so2sat` (`design_global_splits.py:331`) to use 5×5 `modal_land_class` Köppen lookup (fixing Melbourne/New York `"Ocean"` leakage into LOKO C).
2. **Fix label weighting, similarity matrix, veto, and R5a (`src/build_multitemporal_labels.py`, `lcz_wudapt/quality.py`, `lcz_train/losses.py`, `docs/lcz_class_similarity.csv`):**
   - Compute per-class F1 medians globally across the corpus before per-window weighting (`build_multitemporal_labels.py:121`).
   - Rasterize `out["pid"]` from `gz[pos]` only (excluding vetoed polygons) and sort by revision date rather than `annotator_id` when selecting top `pid`.
   - Verify `docs/lcz_class_similarity.csv` against Bechtel et al. (2020) supplementary XLSX and the revised LCZ-Generator matrix; **exempt Water (LCZ G)** from the `>= 0.67` partial-label set gate in `build_multitemporal_labels.py`.
   - Replace the So2Sat-only teacher veto with **out-of-fold Confident Learning** (Northcutt et al., 2021) from a multi-region model so LCZ 7/15/16 are not penalized for regional shift.
   - Fix `lcz_train/losses.py:96-116`: implement true cross-entropy label smoothing (`-(1-ε)log(Σ p_S) - (ε/k)Σ log(p_j)`) on hard pixels only, and remove silent `conf.clamp(0.0, 1.0)` truncation of weights `> 1.0`.
3. **Fix S2.1 stability & veto leaks (`src/stability_veto.py`, `lcz_labels/change_mask.py`, `src/osm_history.py`):**
   - Compute the p95 embedding-veto threshold strictly on `train` (and per region/year as pre-registered), guard zero-norm vectors, and handle 2017 cleanly.
   - Fix R4 abstention when `cell_n1 == 0`, enforce `lu0.kind == lu1.kind` and natural-class filtering in R3, use unclipped `label_year` for the height guard, union overlapping geometries, and make `osm_history.py` writes atomic with return-code checks.

### C3. Benchmark Chapter & Cross-Package Infrastructure Cleanup
1. **Scientific closure for the thesis benchmark:**
   - Run the missing **matched raw Sentinel-1/2 baseline** (Task 3.4 / Segmentation Rows 1–3) on identical splits.
   - Benchmark **`tesserav1.1_dclimate` vs `aef_mosaic` (AlphaEarth Foundations)** on both spatial generalization and inter-annual temporal stability (2018–2025).
   - Test **bitemporal embedding change-vector features** (from `emb32`) for densification and higher-recall expansion detection in v2.
2. **Codebase & CLI bug fixes:**
   - Update `src/datasets/registry.py` (`tesserav1.1_cambridge` → `deprecated`, `tesserav1.1_dclimate` → `canonical`) and fix legacy parquet alias lookup in `src/datasets/so2sat.py:597-609, 684-699`.
   - Forward `batch["valid"]` in `src/training/evaluate.py:169-172, 268-293` for masked-pooling models (`linear_probe`, `mlp`).
   - Fix `src/ensemble_stacking.py:46-50`, `src/knn_baseline.py:139-193, 425-457`, `src/seed_ensemble.py`, `src/coarsen_bakeoff.py`, `src/pooling_bakeoff.py`, `src/embedding_rgb.py`, `src/utils/runtime.py:66-76`, `src/utils/adapt.py:72-121`, `src/semantic_segmentation.py` (W&B config + `_pixel_class_weights` TIF leakage), `src/models/timm_families.py` (`groups` preservation + ViT `img_size`), and `src/dequantize_embeddings.py` NaN ordering.
   - Fix `lcz_train` (`cli.py` 100× confidence scaling, `experiments.py` B2/B3 crash, `mosaics.py` dequantize/NaN masking, `train.py` `conf_gamma` & shuffling, `splits.py` `sys.path`) and `lcz_wudapt/cli.py` (`audit` imports and `__main__` placement).
   - Standardize `GPKG_OPEN = {"NOLOCK": "YES"}`, channel-normalization epsilon, `torch.load` compatibility, and add regression tests for every bug above.
