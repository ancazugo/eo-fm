# eo-fm — PLAN: global LCZ maps on Tessera v1.1, 2018–2025

Written against `55ea103` on `design/global-splits` (2026-10-23). **Revised 2026-11-09** on
`multitemporal/stage1` (`3114ce1`), after stage 1 and most of stage 2 were run: see "Status and
critical path" below. This is a separate track from `PLAN-V3.md`. The benchmark chapter
(Phases 2–4 there) keeps its own gates, and nothing here blocks them.

**Deliverable:** a global series of yearly LCZ maps, 2018–2025, with a change layer, on the
**downloaded global Tessera v1.1** (the dClimate run, streamed from source.coop; registry key
`tesserav1.1_dclimate`). It is produced by a **segmentation** model trained on:

- So2Sat LCZ42 (51 cities, imagery 2016–18);
- WUDAPT LCZ-Generator training areas (~1,250 urban areas, mostly labelled 2019–2024, variable quality);
- OSM, planned for a few classes as partial label sets, but not used so far (OSM hold; see "Parked").

The work runs in **three stages**, with a gate between them:

| Stage | Question | Labelling needed | State |
|---|---|---|---|
| **1 — single-epoch model** | How good is one model trained on every label we have, each paired with the year it describes? | none | **done**, GATE S1 passed 2026-10-28 |
| **2 — multitemporal** | Does that model give a stable, believable time series, and where does it detect change? | the stability check (294 sites, done) and the change sample (300 sites, open) | S2.1–S2.4 decided; **S2.5 open** |
| **3 — global maps** | Can the series be produced, checked and released for the whole map domain? | one last sample for the released product | **new in this revision** |

Stage 1 makes no claims about change. It can be finished, and written up, without stage 2.

Standing rules carry over from PLAN-V3:

- one factor per run;
- seeds per arm as stated;
- pre-register before launching;
- every result goes to `RESULTS.md`;
- stop at each GATE.

Contents:

- status and critical path (2026-11-09);
- §0 decisions this plan fixes;
- §1 what is already in the repo;
- **Stage 1 (done):** S1.0 embedding sign-off, S1.1 splits, S1.2 labels, S1.3 training, S1.4 evaluation, S1.5 single-year maps, GATE S1;
- **Stage 2:** S2.1 OSM-history stability rule, S2.2 embedding drift, S2.3 temporal training, S2.4 yearly maps, S2.5 time-series evaluation and the change sample, GATE S2.5;
- **Stage 3 (new):** S3.0 freeze and regional audit, S3.1 engineering blockers, S3.2 domain and budget, S3.3 pilot, S3.4 global run, S3.5 validation, S3.6 product and release;
- after v1, parked work, open decisions, budget.

The stage-1 and stage-2 sections below are the **pre-registered text, kept as the record**.
Each stage opens with an outcome table. Where the two differ, the outcome table holds, and the
gate reports (`docs/multitemporal_stage1_gates.md`, `docs/multitemporal_stage2_gates.md`) give
the detail.

---

## Status and critical path (2026-11-09)

**Where the work stands.**

- **Model (GATE S1, GATE S2.4):** R2 = U-Net small on So2Sat + year-matched WUDAPT, 3-seed
  ensemble, temperature 0.912, mapped at 100 m with `--aggregate gaussian`.
  - Test B mean city κ 0.549 [0.523, 0.573]; test A κ 0.675.
  - On the same units, the patch classifier scores 0.489 (its ensemble) and 0.6265 (seed mean), and the Demuzere 2022 map 0.486 and 0.601.
- **Series (GATE S2.4):** per-cell HMM with `growth` moves, stay 0.6, change patches ≥ 9 ha.
  - Label-year κ is 0.673 (culture-10) and 0.524 (test B). On culture-10 no map year is more than 0.002 below the label year; the raw maps drop 0.07.
  - Cells ever changing 2018–2025: median 0.41% over 15 areas, against 44% for the raw yearly maps.
- **Mapped so far:** 27 areas × 8 years (15 held-out areas and 12 areas chosen for known change).
- **Smoothing calibrated from data (2026-11-09, user request):** bar decoding against ground
  that did not change; bar 2 nats proposed (≤ 0.25% false change on verified-stable ground). Not
  adopted yet: GATE S2.5 chooses between it and the current setting.
- **GATE S2.5 decided by its pre-registered rule (2026-11-23):** bar decoding at 3 nats.
  User's accuracy of change 0.90 [0.75, 0.98] (net LCZ change, 15 representative areas): the
  change layer is released. Producer's accuracy ~0.05: the layer is precise and very
  conservative, so change areas come from the sample estimates (D10).
- **Stage 3 (2026-11-10): S3.0–S3.2 done, at GATE S3.2.** Zone-seam blend, tile grid,
  resumable runner, QA layer, masked reads (2× faster) are built; v1 costs ~49 GPU-days on one
  T4, the pilot ~4 (`docs/multitemporal_stage3_gates.md`).

**What this revision changes, and why.** The original plan stopped at "go global only after
S2.5 passes". It did not say what passing means, what "global" covers, what it costs, or what is
released. Those are the gaps between the current state and a global map series:

1. **S2.5 gets a decision rule** (GATE S2.5), written before any verdict exists.
2. **Stage 3 is added:** the map domain and its cost, the blockers that only matter at global
   scale (UTM-zone seams, one output grid, a resumable run), a pilot, validation of the product
   that is actually released, and the release itself.
3. **Five decisions are added** (D8–D12): the years, the model freeze, what the change layer
   may claim, how the domain is defined, and which sample is never used for tuning.
4. **The run so far is recorded** in outcome tables, so that the plan no longer contradicts the
   gate reports.

**Critical path.**

| Step | Who | Needs | Blocks |
|---|---|---|---|
| Label the S2.5 sheet | user, **done 2026-11-23** | – | GATE S2.5 |
| Confirm the GATE S2.5 thresholds and D9–D12 | user | – | `estimate`, stage 3 |
| `estimate` for the per-year sheet and the four candidates | **built 2026-11-10**: `src/diagnostics/s25_candidates.py` | the labelled sheet | GATE S2.5 |
| S3.0 regional audit, S3.1 blockers, S3.2 domain table | code, CPU and a few GPU-hours | nothing: can start now | GATE S3.2 |
| GATE S2.5 → GATE S3.2 → S3.3 pilot → S3.4 global run → S3.5 → S3.6 | | | release v1 |

S3.0–S3.2 do not depend on the S2.5 labels. Only the smoothing setting does, and it is applied
after inference from the saved probabilities, on CPU.

---

## 0. Decisions this plan fixes

| # | Decision | Why |
|---|---|---|
| D0 | **The embedding product is the downloaded global v1.1** (dClimate run; registry key `tesserav1.1_dclimate`; Zarr store `zarr/v1.1-dclimate`, cached under `${DATA_DIR}/input/GeoTessera/v1.1-dclimate_cache`), like AlphaEarth coop and OlmoEarth. It is **not** the `/tessera/v1.1` folder: that is the "cambridge" archive, which the registry confusingly keys as `tesserav1.1_global` and on which every existing v1.1 checkpoint was trained. No other v1.1 product is mixed in, at any stage: not the cambridge archive, not the per-city geotessera download. The same applies to OlmoEarth. | Same version label, different inference runs. Task 1.5.1 found matched-channel r ≈ 0 between v1.1 products (a linear map recovers only R² 0.89). Mixing them would make product differences look like LCZ differences. So **no existing v1.1 checkpoint, cache or number carries over**: everything in this plan is extracted and trained on the downloaded product. If a needed year turns out to be incomplete in it, cut that year or wait for a top-up. Never fill it from another product. |
| D1 | **Segmentation is the main pipeline.** The patch classifier stays as baseline, as the test-A reference, and as the E3 teacher. | About 60% of QC-passing WUDAPT polygons cannot contain a 320 m square, so only segmentation can learn from them. The gap after the TTA fix is ~0.06 kappa (U-Net 0.602–0.607 against classifier 0.6675 on the same patches). |
| D2 | **One pooled model, applied to every year.** There are no per-year models and nothing to merge. Per-year predictions are combined only by seed averaging and, in stage 2, the temporal HMM. | Per-year models would each see a fraction of the labels, each with its own biases, which show up as spurious change. One model with one decision rule makes year-to-year differences attributable to the embeddings. |
| D3 | **The sample is (place, year), and each label is paired with the year it describes.** So2Sat uses 2017–18, WUDAPT uses `clip(label_year, 2017, 2025)`, and OSM uses its 2024–25 snapshot. Stage 1 uses these source years only. Stage 2 may extend a label to other years, but only where the stability rule (S2.1) allows. | This needs no change labels: it only means extracting the 1–3 label years each AOI has. Forcing everything onto one late year would put So2Sat (the cleanest source and test A) 7–9 years out of date. Year matching is still tested against that alternative (ablation A1, S1.3). |
| D4 | **The model gets no year, Köppen, region or lat/lon input.** These are used only for sampling, stratification and reporting. | A year input lets the model learn year-specific priors, which become spurious change. Köppen and region inputs become shortcuts tied to the training cities, fail on unseen ones, and cause seams at zone boundaries. |
| D5 | **No AI-generated product is used as a filter, label, or stability mask.** That covers GHSL, WSF, Dynamic World, ESA WorldCover, Google Open Buildings (incl. Temporal), Microsoft footprints, the ML-derived buildings inside Overture, the Demuzere 2022 LCZ map, and ETH canopy height. They may appear only as clearly labelled **evaluation comparators**. | Using them would make us inherit their errors and biases, and they would correlate with whatever they are compared against. See S1.2.5. |
| D6 | **OSM is used in three ways only.** (1) As low-weight **partial label sets** for a few classes. (2) As 2D **auxiliary training targets**, never inputs. (3) In stage 2, through its **history**, as evidence that something *existed* by a date. It is never a label for LCZ 1–7 or 9, and absence in OSM is never read as evidence. | OSM is reliable for water and large land uses. It cannot tell compact from open, or low-rise from high-rise, without height tags. Before 2017 it is incomplete in most of the Global South. |
| D7 | **The split design is frozen before any training run.** This means `docs/global_split_design.md` and `src/design_global_splits.py`. | Any city used for model choice cannot later serve as a test city. |

Added in the 2026-11-09 revision. D8 and D10 record decisions already taken. **D9, D11 and D12 were confirmed by the author on 2026-11-23** (D11 with a smaller v1 domain). Originally: **D9, D11 and D12
are proposed and need the author's confirmation.**

| # | Decision | Why |
|---|---|---|
| D8 | **The series is 2018–2025.** Wherever D3 and the sections below say 2017, read 2018: So2Sat trains and is tested at 2018, and WUDAPT labels from ≤ 2017 are clipped to 2018 (user, 2026-10-26). 2017 joins the series only if the store is topped up to ≥ 95% valid pixels. | In this product 2017 is about 0.70 valid over the labels, with unflagged gaps (Jakarta 0.20, Guangzhou 0.45). D0 forbids filling it from another product. |
| D9 | **The model is frozen for release v1** *(confirmed 2026-11-23)*: the R2 3-seed ensemble, T 0.912, 100 m gaussian. Nothing is retrained before v1 is out. Model improvements go to v2 ("After v1"). | A new model voids the 216 area-year maps, the HMM setting chosen on them, and the strata of the S2.5 sample. The rungs tried since R2 (R4, R4b, R5, U-Net medium) gained nothing that survived the gates. The remaining gap to a global series is in production and validation, not in the model. |
| D10 | **What the product claims.** The yearly maps are a temporally consistent series. The change layer covers urban expansion (natural → built), clearing (built → bare) and water change, in patches of ≥ 9 ha. It does not map densification between similar built classes (6 → 5, 3 → 2, 7 → 3) or vegetation-only change. Change **areas** are quoted from the sample-based estimates (S2.5, S3.5), never from pixel counts. | The HMM is a consistency smoother, not a change detector (S2.4): it keeps 3 of 21 verified changes and cuts spurious change about 20× (stable label units ever changing 25.2% → 1.2%). Embedding drift moves predictions between similar classes, so those moves cannot be told from densification with the present evidence. |
| D11 | **The map domain is defined before the run and is the same in every year** *(confirmed 2026-11-23)*: urban polygons plus a buffer (S3.2). **v1 = GUPPD urban centres ≥ 1,000,000 people (492) + 5 km**, plus every val/test unit and the 27 mapped areas; all urban centres wait for better GPU capacity (v1.1). GUPPD, which derives from GHSL, may define *where* we map. It never touches labels, training, or the predictions inside the domain. | A fixed footprint gives every cell a complete series. This use is the one S1.1 already makes of GUPPD (the target set of the split design), and it stays inside D5: the product is an extent, not a filter on labels or outputs. |
| D12 | **The S3.5 sample is for evaluation only** *(confirmed 2026-11-23)*. The S2.5 sample may inform one last change to the HMM setting. The S3.5 sample is never used to choose anything. | S2.5 is expected to argue for or against the current setting, and a sample that picked a setting gives optimistic accuracy for it. The released numbers need a sample that picked nothing. |

---

## 1. Already in the repo (do not rebuild)

| Need | Where it lives |
|---|---|
| Streamed reader for the downloaded global v1.1 (per-UTM-zone Zarr → virtual 0.1° cells, lazy, cached) | `src/datasets/zone_zarr.py` (`tesserav1.1_dclimate`); also serves OlmoEarth v1.3 for benchmark comparisons only (D0) |
| Multi-zone patch merge | `src/datasets/tiles.py::merge_multi_crs` (zone-straddling truncation open since PLAN-v3 revC B4; see S1.0.3) |
| Product identity / basis checker | `src/diagnostics/tessera_product_check.py`, last report in `diagnostics/tessera_product_check.md` |
| WUDAPT harmonisation: author collapse, QC weights, `w_time`, consensus bitmask | `lcz_wudapt` (`quality.py`, `consensus.py`, `qc.py`) |
| Culture-10 protection: forced to test, 1.3 km buffer, So2Sat wins | `lcz_wudapt/splits.py`, `src/build_wudapt_train_gpkg.py` |
| Teacher–student WUDAPT arms E1/E2/E3, veto rate by label year | `src/build_wudapt_train_gpkg.py` |
| Global block split, strata, distance matching, coverage floors, revisit pairs | `src/design_global_splits.py`, `docs/global_split_design.md`, `tests/test_design_global_splits.py` |
| Marginalised CE over label sets (class weights, confidence, adjacency smoothing) | `lcz_train/losses.py::marginalized_ce` |
| Bechtel et al. (2020) class similarity matrix | `docs/lcz_class_similarity.csv`, `training/lcz_metrics.py` |
| Anchor-pixel window sampling with erosion and class balancing | `lcz_train/datasets.py::PixelWindowDataset` (the window range is 96–256, so **relax to 64**) |
| Segmentation families (U-Net, FCN8, Attention U-Net, ResNet-U-Net) and the generic training loop | `src/models/`, `src/training/loop.py`, `src/semantic_segmentation.py` |
| Sliding-window ROI inference with Hanning blending, pooled to a target resolution | `infer_roi.py --target-res 100 --aggregate soft`, `coarsen_bakeoff.py` |
| Demuzere et al. 2020 per-class Gaussian smoothing | `utils/lcz_smoothing.py` |
| Seed ensembles | `src/seed_ensemble.py` |
| OA_w / kappa_w / OA_u / OA_bu (Bechtel 2020), per-city kappa | `training/lcz_metrics.py`, `training/evaluate.py` |
| Stability-mask stage (to be **rewritten** in stage 2, S2.1) | `lcz_labels/change_mask.py` |
| OSM tag → LCZ evidence | `docs/osm_lcz_tag_mapping.md` |

**Built in stages 1 and 2 (2026-11-09), and what stage 3 reuses:**

| Need | Where it lives |
|---|---|
| Label windows on the zone lattices (plan / fetch / verify), and the extra-year windows | `src/extract_label_windows.py`, `src/datasets/label_windows.py` |
| Multi-source labels (v5) and their stability-extended copies | `src/build_multitemporal_labels.py`, `src/build_extended_labels.py` |
| Multi-source segmentation training and polygon scoring | `src/train_multisource_seg.py`, `src/datasets/multisource_seg.py`, `src/training/polygon_eval.py` |
| OSM-history stability rule and the embedding veto | `lcz_labels/change_mask.py::osm_stability`, `src/osm_history.py`, `src/stability_veto.py` |
| Ensemble inference with temperature, saved probabilities and seamless 0.1° cells | `infer_roi.py --seed-runs --temperature --save-probs --save-confidence --cell-halo-px` |
| HMM decode, move sets, minimum change patch, 10 m series | `src/utils/lcz_temporal.py`, `src/temporal_maps.py` |
| Yearly-map chain for a list of areas (**stage 3 replaces its loop with a manifest, S3.1.3**) | `run_multitemporal_s24.sh` |
| Map scoring at the label year, paired per-year check, HMM sweep | `src/diagnostics/s24_maps.py`, `src/diagnostics/s24_hmm.py` |
| Change sample: checks, draw, estimate | `src/diagnostics/s25_change.py` |

Standing at the time of writing (W&B, culture-10 test, MobileNet-small, Tessera v2 2017):

- baseline 0.639 ± 0.022 (n=7);
- E3 0.679 ± 0.019 (n=10);
- E3 + `--min-epochs 30` 0.682 ± 0.018 (n=7).

The E-arms exclude culture-10 plus a buffer, so this gain holds for unseen cities. The Demuzere noisy-student gain does not yet: 7.4% of its pool sits in culture-10 cities. It is also an AI product, so under D5 it is out of the map recipe.

---

# Stage 1 — Single-epoch model

Each label is used at its own year (D3). No label is moved between years, and no change is claimed.

**Outcome (done; detail in `docs/multitemporal_stage1_gates.md`).**

| Section | Plan | What happened |
|---|---|---|
| S1.0 | 2017–2025 complete at ≥ 95% valid | 2017 fails (0.70 valid); 2018–2024 pass (0.96–0.99). Everything moved to 2018 (D8). One basis across years; a modest step in 2022 (Sentinel-1B). Water is embedded, not nodata. |
| S1.0.3 | fix `merge_multi_crs` or reject straddling crops | Rejected by construction: each label window lives in one zone. **Zone seams at inference stay open** (S3.1). |
| S1.1 | ≥ 50 test-B blocks | 158 test-B blocks (319 AOIs), 150 val blocks, 1,007 train blocks. Signed off and committed. |
| S1.2 | label build | Labels v5: per-class teacher veto with LCZ 7 exempt, set-similarity threshold 0.67. So2Sat ~96 M px, WUDAPT 253 M px. LCZ 15 loses 68% to the veto. OSM partial sets not built (OSM hold). |
| S1.3 | sqrt class weights; sweeps on CV folds; rungs R0–R6 | Amendment 1: no class weights (the sampler already balances classes); sweeps on the val blocks. **R2 kept** (test B +0.122, test A +0.115 over R1). R5 not kept; U-Net medium worse; R3 and R6 not run (OSM hold). |
| A1 | is year matching worth it? | Training at 2024 changes nothing on test B (+0.002) and costs 0.042 on test A at 2018. Year matching stays. |
| S1.4 | test A at 2017 | Test A at 2018. Segmentation beats the classifier in every region and Köppen group. Weak strata: Africa 0.427, Asia-South 0.433, Asia-West 0.428, Köppen A 0.402 and B 0.446, America-Central 0.272 (label scarcity). LORO/LOKO cost 0–0.11 κ (Africa −0.090, Köppen D −0.111; Asia-South, -Southeast and -West ≈ 0). |
| S1.5 | 100 m `soft`; ~1,250 AOIs at 2024 | **100 m `gaussian`** (beats `soft` in 7 of 10 cities). T = 0.912. 20 maps instead of ~1,250; the full run is now stage 3. Seams at 0.1° cell edges found, and fixed in stage 2. |
| GATE S1 | three go criteria | All met (2026-10-28). |

## S1.0 — Embedding sign-off for the downloaded global v1.1 (blocking, mostly CPU + download, ~2–3 days)

### Task S1.0.1 — Download the label years only

Stream and cache through `zone_zarr.py`, exactly as for AlphaEarth coop and OlmoEarth. Stage 1 needs only:

- So2Sat cities at 2017 and 2018;
- every WUDAPT AOI at its label years (1–3 per AOI);
- OSM-label AOIs at 2024 and 2025.

All nine years for every AOI are needed only in stage 2.

- Before starting, estimate the cache size from the AOI footprints × years, and report it.
- Extract with `--skip-existing`, so an interrupted or topped-up run resumes.

### Task S1.0.2 — Real coverage, per AOI and year

The dClimate index has **no coverage mask**: it lists every 0.1° cell, ocean included, and ocean reads as all-NaN. So `check_embedding_coverage.py` over-reports, and coverage has to be measured from the values themselves.

- For each AOI × needed year, report the fraction of valid pixels (`scales` finite, not NaN/inf).
- Flag AOI-years below 75% valid, the crop threshold in S1.3.2.

There is no landmask, so water is embedded rather than nodata. That is good for LCZ G, but check the G-class pixel counts against what So2Sat and WUDAPT label: the cambridge archive may have treated water differently.

**Pre-registration:** the downloaded product is complete for 2017–2025 over all So2Sat and WUDAPT AOIs, at ≥ 95% valid pixels outside cloud-persistent regions.

**If a needed year is incomplete** for some AOIs, drop those AOI-years from training and report them. Do not fill them from another product (D0).

### Task S1.0.3 — UTM-zone seams

The store is one group per UTM zone. A crop that crosses a zone boundary is assembled by `merge_multi_crs`, which:

- truncated 22% of zone-straddling patches in PLAN-v3 revC (B4, trigger still unidentified);
- turns NaN into 0 for zone-crossing patches (registry note).

Either fix B4 first, or make the crop sampler (S1.3.4) reject crops that straddle a zone boundary, and report how many it rejects. A global map crosses all 60 zones, so S1.5 inference must be checked at a few zone seams too.

### Task S1.0.4 — Identity against the cambridge archive (informational)

Run `tessera_product_check.py` between the downloaded v1.1 and the cambridge archive (`tesserav1.1_global`, `/tessera/v1.1`), for 2017, on So2Sat patch ids.

This is expected to show two distinct bases, as the registry already records. The result does not block anything. It decides only how past v1.1 numbers may be cited:
- identical bases → past numbers are comparable;
- distinct bases → past numbers are from a different product, and the R0 baselines (S1.3.6) replace them.

### Task S1.0.5 — Basis stability across years

Year matching mixes years in one training set, so stage 1 needs this.

Run `tessera_product_check.py` year against year on the downloaded product, on identical So2Sat patch ids: 2017 vs 2018, 2017 vs 2021, 2017 vs 2024.

- Matched-channel r should be high: same weights, different inputs.
- A year with r ≈ 0 is a different inference run, and **stops the plan** for that year.

### Task S1.0.6 — Coarse drift readout (no OSM history needed)

On So2Sat LCZ G patches in all 51 cities, report the per-year distribution of cosine and L2 distance to 2017, together with the L2-norm distribution. Call out the 2021→2022 step, when Sentinel-1B was lost.

This is a sanity check that year matching is not mixing embeddings on different scales. The full drift protocol is S2.2.

### GATE S1.0

Report:

- the cache size and download status;
- valid-pixel coverage per AOI × needed year, with the dropped AOI-years;
- the zone-seam decision (B4 fixed, or straddling crops rejected, with counts);
- the identity readout against the cambridge archive;
- the year-pair basis table;
- the G-patch drift curve.

**Decision:** go, or cut years/AOIs.

---

## S1.1 — Freeze the splits (CPU, ~1 day on the cluster)

Full design and rationale: `docs/global_split_design.md`. Tool: `src/design_global_splits.py`.

| Split | What | Used for |
|---|---|---|
| **Test A** | So2Sat culture-10 cities, frozen | comparability with every past number |
| **Test B** | WUDAPT blocks chosen by the designer: 50 km complete-linkage blocks; strata region × Köppen main group; distance-matched to the 5,558 GUPPD urban areas (NNDM/kNNDM); coverage floors per class and year bin; ≤ 40% of any stratum held out | the headline global number; **aim ≥ 50 blocks** (kappa CI ≈ ±0.055) |
| **Val** | disjoint blocks, same design | early stopping and model choice |
| **CV** | 5 grouped folds over the training blocks | decisions the test sets cannot afford to see (FCN8 sweeps) |
| **Buffers** | 20 km around every test/val polygon; 1.3 km around culture-10 patches | no training crop may touch a buffer |
| **Quarantine** | `nbr_conflict` > 0.40; Tehran | excluded from all splits |
| **Revisit pairs** | the same ground labelled in two different years | kept aside for stage 2 (S2.1, S2.5) |

Stress tests are reported as transferability, not as the headline:

- LORO: leave one region out;
- LOKO: leave one Köppen main group out.

### Task S1.1.1 — Real run

Run `python src/design_global_splits.py` on the real WUDAPT gpkg with the Beck GeoTIFF.

Inspect `design_report.md` for:

- stratum coverage;
- distance KS against the target;
- class and year-bin floors;
- the forced and quarantined lists. Use full `{slug}__{SMOD_ID}` keys: a bare `lagos` also matches Lagos de Moreno.

### GATE S1.1

Commit `polygon_split.parquet`, `design_config.json` and `design_report.md`. **From here on, test B is read once per ladder rung (S1.3.6), never during tuning.**

---

## S1.2 — Labels

### S1.2.1 Sources and how each enters the loss

Every label is a **set** of LCZ classes per pixel (a 17-bit bitmask), with a per-pixel weight and a label year. One loss handles all sources: `marginalized_ce`, which scores `-log Σ_{c∈S} p_c`.

| Source | Label form | Weight | Embedding year(s) in stage 1 |
|---|---|---|---|
| So2Sat (train cities) | hard class per 320 m patch, rasterised to 10 m; per-city gpkg/tif | 1.0 | 2017 or 2018, drawn per sample (imagery 2016–18) |
| WUDAPT (train blocks) | `lcz_wudapt` consensus bitmask: hard where `\|S\|=1`, coarse set for 2–3 | polygon `w = w_qc · w_acc · w_size` × consensus confidence; `w_time` = 1 (year-matched) | `clip(label_year, 2017, 2025)` |
| OSM | partial sets, S1.2.3 | 0.2–0.3 (sweep once) | 2024 or 2025 (the snapshot used) |

- So2Sat stays authoritative inside its cities. WUDAPT is admitted there only where So2Sat is sparse (`lcz_wudapt` leakage rule).
- Labels from ≤ 2016 (8.6% of WUDAPT) are clipped to 2017. That leaves a lag of up to several years for those polygons, so report them separately in the label inventory.
- Keep the E3 teacher veto, rescored on year-matched embeddings. The teacher is our own So2Sat model, whose errors we measure, so D5 does not apply.
- Caveat: `oa` falls with recency (0.768 in 2019 → 0.615 in 2023), so `w_time` and `w_acc` partly cancel. Report them jointly.

#### WUDAPT polygon filtering

Do **not** use a So2Sat patch (10.24 ha) as the minimum polygon size. That constraint came from the patch classifier, and it would discard most of the small, carefully drawn polygons that motivated segmentation (D1).

| Step | Rule | Source of the threshold |
|---|---|---|
| Hard minimum | area ≥ 4 ha **and** shape < 3 (`perimeter² / 4π·area`), recomputed on EPSG:6933 | LCZ-Generator QC step 1. It reproduces `qc_step1` on all 630,311 rows, so it is applied from geometry rather than from the flag |
| Hard maximum | area ≤ 100 km² (unchanged `lcz_wudapt` default) | removes city-scale boxes only |
| Large polygons | no further hard cut. Polygons > 1.5 km² are reduced to a ~350 m-radius core around their pole of inaccessibility; `w_size` down-weights > 1 km² as now | the Generator does the same reduction before classifying; large polygons are typically coarse boxes over mixed ground |
| Submission and class quality | `oa` ≥ 0.50; `qc_step2/3` as soft penalties; `w_acc` from `oa`/`oau` × per-class F1 | Bechtel et al. 2019 floor; existing `lcz_wudapt` weight model |
| Crop cap | ≤ ~5 crops per polygon per epoch (S1.3.2) | stops large or numerous polygons dominating |

Report the surviving polygon count and area per class and region after each step, so it is clear which classes the filters thin out.

#### Conflicting overlaps

Where overlapping labels survive the filters and disagree, they are **not** resolved by picking a winner. The existing `lcz_wudapt` consensus already handles most of this:

- author collapse (a later revision by the same author overwrites the earlier one);
- per-annotator, quality-weighted votes per pixel;
- a Dirichlet-smoothed posterior that yields a hard label, a 2–3-class set, or no label;
- city quarantine at `nbr_conflict` > 0.40.

Two changes:

1. **Vote within a label year, not across years.** At present, all years are pooled with a `w_time` decay. Under year matching, a 2018 polygon and a 2023 polygon that disagree may both be right. Run the consensus separately per `label_year`. Stage 2 pools across years only where the stability rule covers both years (S2.3).
2. **Only allow sets of similar classes.** A coarse set is admitted only if every pair in it has Bechtel et al. (2020) similarity ≥ 0.67 (`docs/lcz_class_similarity.csv`; e.g. {2, 3}, {5, 6}, {8, 10}, {A, B}). A conflict between dissimilar classes (e.g. 2 vs G) indicates an annotation error, not ambiguity, so the pixel is left unlabelled. Report how much area each change moves between hard, set and unlabelled.

**So2Sat vs WUDAPT.** The two never both supervise the same pixel. Where they overlap, report their agreement per city and per WUDAPT author as a diagnostic of WUDAPT quality. It is not fed back into the weights. In stage 1 this agreement includes real 2017→label-year change, so treat it as an upper bound on disagreement. Stage 2 re-reports it on stable sites.

### S1.2.2 Label years in stage 1

Every labelled polygon carries its label year and nothing else. The sampler (S1.3.4) draws only that year, or 2017/2018 for So2Sat and 2024/2025 for OSM. Stage 2 adds `valid_years` (S2.1).

### S1.2.3 OSM partial label sets (current snapshot)

The class lists below are bitmask *sets*. A pixel labelled `{A, B}` costs nothing whether the model says A or B.

| OSM evidence | Label set | Conditions |
|---|---|---|
| `natural=water`, riverbank/`water=*`, coastline polygons | {G} | erode 2 px; drop `intermittent=yes`, `tidal=yes`, wetlands |
| large `landuse=forest` / `natural=wood` | {A, B} | ≥ 4 ha, no buildings inside, erode 2 px |
| `landuse=farmland/meadow/grass`, `natural=grassland/heath` | {D} | ≥ 4 ha, no buildings inside |
| `landuse=industrial` with large footprints (median ≥ 1,000 m²) | {8, 10} | ≥ 4 ha; buildings must cover ≥ 10% of the polygon; erode 2 px (these polygons are zoning-like and include parking, grass and vacant plots) |
| `natural=sand/beach`, dunes | {F} | ≥ 4 ha |
| `natural=bare_rock/scree`, `landuse=quarry` | {E} | ≥ 4 ha |
| `natural=scrub` | {C} | ≥ 4 ha, no buildings |

- **Never for LCZ 1–7 or 9:** those need density and height, which tags do not give (`docs/osm_lcz_tag_mapping.md`).
- Minimum area matches the WUDAPT QC minimum (4 ha ≈ 400 px).
- **Industrial is kept as the set {8, 10}.** Do not split it into 8 or 10 from tags such as `man_made=works` or `building=warehouse`. Those tags are sparse and unevenly mapped, so a split would be decided by mapping effort more than by form. The model resolves 8 vs 10 from the embeddings, supervised by So2Sat and WUDAPT.
- **Overture is used only for OSM-sourced features** (`sources[].dataset == "OpenStreetMap"`). Its buildings layer also merges Microsoft and Google ML footprints, which D5 excludes. That applies to the building filters above, to the morphometric targets (S1.3.3), and to the stage-2 history rules.

### S1.2.4 Label inventory

Report label pixels per source × class × region × label year, after filtering and consensus. The aim is to see which classes and regions depend on OSM alone, and which on a single year bin.

### S1.2.5 No-AI-filter policy (D5) in practice

| Product | Status |
|---|---|
| GHSL (BUILT-S/H/C), WSF, WSF-Evolution | comparator only; never a mask |
| Google Open Buildings (incl. 2.5D Temporal), Microsoft footprints, Overture's ML-derived buildings | comparator only; not a building source for OSM rules or targets |
| Dynamic World, ESA WorldCover | comparator only |
| Demuzere 2022 global LCZ map, noisy-student pseudo-labels from it | out of the map recipe; kept as a benchmark-chapter result. It was trained on LCZ-Generator TAs up to Dec 2021, so it is not independent of WUDAPT anyway |
| ETH canopy height, GHS-BUILT-H aux channels | out of the production path (also single-epoch, so they would freeze one year's structure onto all years) |
| Own So2Sat-trained teacher (E3 veto) | allowed: our model, our measured errors |
| Sentinel-1/2 band statistics (backscatter, NDVI, NDBI) | allowed, as stage-2 vetoes only |

### GATE S1.2

Report the label inventory, the filtering attrition table, and the consensus hard/set/unlabelled shares. **Decision:** the label build for training.

---

## S1.3 — Training (segmentation)

### S1.3.1 What goes in

| | Content | Shape / dtype |
|---|---|---|
| **x** | downloaded global v1.1 embedding of the sample's year, dequantised (int8 × per-pixel scale), per-channel normalised with train-set statistics stored in the checkpoint (repo convention) | 128 × H × W, float32, H = W ∈ {64, 96} |
| **target** | per-pixel 17-bit label set valid at that year | H × W, int32 bitmask |
| **valid** | labelled ∧ eroded 1 px ∧ embedding not nodata ∧ outside every held-out buffer | H × W, bool |
| **weight** | source weight × polygon/consensus confidence | H × W, float |

- **Not inputs:** year, Köppen, region, lat/lon (D4), or any OSM-derived parameter (D6).
- **Not loaded:** all nine years at once. A sample is one place at one year (D3).

### S1.3.2 Crops

- **Size:** 64 px (640 m) for WUDAPT and OSM anchors; 96 px (960 m) where So2Sat is dense. Both divide by 16, so U-Net depth 4 works.
- **No pre-cut tiles.** Crops are cut on the fly around anchor pixels from per-year mosaics.
- **Keep a crop only if:**
  - it has **≥ 200 labelled pixels after 1-px erosion** (≈ 2 ha; ≈ 5% of 64², ≈ 2% of 96²). The threshold is absolute, not a percentage, because WUDAPT's minimum polygon is 4 ha ≈ 400 px and a fraction would penalise the larger crop;
  - it has **≥ 75% valid embedding pixels**;
  - it touches **no** held-out buffer.
- **No maximum label fraction.** Fully labelled crops are fine: the unlabelled context is what the model uses, not what it is scored on.
- **At most ~5 crops per polygon per epoch**, so the big So2Sat cities and Wuhan's 44k polygons cannot dominate.

### S1.3.3 Loss

- `marginalized_ce` over label sets.
- Class weights: sqrt inverse frequency of train-set pixel counts, where a set-labelled pixel counts 1/|S| toward each member.
- Per-pixel weight from S1.3.1.

#### Similar-class confusions (rung R5)

LCZ classes are not equally different: confusing 2 with 3 matters far less than confusing 2 with G. Two options are tested, and nothing else:

| Option | Form | What it does |
|---|---|---|
| **R5a adjacency smoothing** | `marginalized_ce(smoothing_eps=ε)`, ε ∈ {0.05, 0.1}; already implemented | moves ε of the target mass onto the hand-coded morphological neighbours (1–2, 2–3, 4–5, 5–6, 3–7, 8–10, B–C, C–D) |
| **R5b expected-cost term** | `L = marginalized_ce + λ · Σ_c p_c · (1 − S[y, c])`, with S the Bechtel et al. (2020) similarity matrix and λ ∈ {0.1, 0.3}; for a set label, take the max similarity over the set | penalises a prediction in proportion to its physical dissimilarity; this is the quantity OA_w / kappa_w measure |

- Choose between R5a and R5b, and set ε or λ, with FCN8 on the CV folds. Then run the winner with U-Net small, 3 seeds.
- Do not combine either with heavy smoothing on pixels that already carry a coarse set (S1.2.1): the set already removes the penalty for those confusions.
- **Pre-registered trade-off:** cheaper similar-class errors make them more frequent. R5 is kept only if test-B kappa_w rises **and** unweighted kappa falls by no more than 0.01. Unweighted kappa stays the headline (S1.4.2).

Not adopted, deliberately:
- similarity-derived soft targets: redundant with R5a/R5b;
- factorised openness/height heads: more engineering for a gain R5 should already capture. Revisit only if confusions within LCZ 1–6 dominate the R5 error matrix.

#### Morphometric auxiliary targets (rung R6, optional)

OSM-derived urban form parameters (the lczkit family) are used as **auxiliary regression targets, never as inputs**.

Why not as inputs:
- They are a 2024–25 snapshot. As inputs they would stamp that year's structure onto every year, and OSM history would turn mapping growth into apparent change.
- OSM completeness varies strongly by region, so the model would behave differently exactly where labels are scarcest.

As targets, the model learns urban form from OSM during training and needs only embeddings at inference. Every year is then mapped the same way (D2).

| Target (per 10 m pixel, computed over a 100 m window) | From |
|---|---|
| building surface fraction | OSM-sourced footprints only (S1.2.3) |
| impervious surface fraction from roads/rail | OSM ways buffered with GeoClimate default widths, overridden by `width`/`lanes` tags (`docs/osm_lcz_tag_mapping.md`) |
| log median footprint area | OSM-sourced footprints |

Rules:
- **2D only.** Heights are excluded: tags are too sparse (≈ 1% of building area in Cairo vs ≈ 80% in Berlin), and the raster height products are AI products (D5).
- **Masked to where OSM is complete.** Use a history-saturation test per 1 km cell: the cell's building-count curve has flattened, < 5% growth over the last two years. This is computed from OSM history alone, with no external reference.
- **Stage 1:** targets only at 2024–25 embeddings. Stage 2 may extend them to earlier years in stable blocks (S2.3).
- **Model and loss:** a 1×1-conv regression head on the decoder, masked Huber loss, weight 0.1. The head is dropped at inference.
- **Keep rule:** as the ladder, plus a check that test-B kappa does not fall in regions where the mask is mostly empty. Otherwise the targets would be helping only the already well-mapped regions.

### S1.3.4 Sampling (hierarchical, per crop)

Draw each crop in five stages:

1. **Source**, with a fixed mix. Start at 40 / 50 / 10 So2Sat / WUDAPT / OSM and sweep once with FCN8.
2. **City / AOI** ∝ area^α, with α ≈ 0.3–0.5, so small and Global-South cities get seen.
3. **Class** ∝ inverse frequency^β, with β ≈ 0.5.
4. **Year**: the label year (WUDAPT); 2017 or 2018 with p = 0.5 (So2Sat); 2024 or 2025 (OSM).
5. **Anchor pixel**, uniform inside eroded pixels of that class, then the crop is centred on it.

Extend `PixelWindowDataset` or add `src/datasets/multisource_seg.py`. Either way it must:

- read per-year mosaics lazily;
- keep the seeded-stream semantics (one RNG per worker);
- allow 64 px windows;
- take the year from a per-label field, so stage 2 can swap in `valid_years` without a rewrite;
- log realised source, class, region and year frequencies per epoch.

### S1.3.5 Models, epochs, seeds

| Model | Role |
|---|---|
| **U-Net small** (depth 3, 32 features) | main model, 3 seeds per rung |
| **FCN8 small** | cheap: LR sweep, source-mix sweep, R5 choice, 5-fold CV. **First re-score the existing FCN8 rows with the fixed TTA**, because `data/seg_metrics.csv` used the broken one |
| **U-Net medium** (depth 4) | once, at the best rung after WUDAPT is added, to check whether more data now rewards capacity (it did not for So2Sat alone) |
| MobileNet-small patch classifier on v1.1 (E3 recipe) | baseline, test-A reference, E3 teacher, and the GATE S1 comparison |
| Shallow CNN | classification-only in the registry; not planned for segmentation |

- **Epoch:** 20,000 crops.
- **Early stopping:** on **val polygon-level kappa_w** (S1.4.2 scoring applied to val), patience 10, min 10, max ~50 epochs.
- **LR:** Adam + cosine (`training/loop.py`). Sweep {1e-4, 3e-4, 1e-3} with FCN8 small on rung R1, one seed each, then fix it.
- Report the epoch of best val for every run. Classification peaked during warm-up (PLAN-v3 revC, Task 2.1c), and segmentation should be checked for the same.

### S1.3.6 Run ladder (one factor per rung)

| Rung | Adds | Runs |
|---|---|---|
| R0 | re-score existing FCN8 / U-Net with fixed TTA (old products, reference only); So2Sat seg baseline at 2017 **on the downloaded v1.1** | eval only + 3 |
| R1 | So2Sat only, 2017 + 2018 embeddings | 3 + LR sweep 3 |
| R2 | + WUDAPT, year-matched, consensus sets, QC weights | 3 + U-Net medium 1 |
| **A1** | ablation on R2: every WUDAPT and So2Sat sample at **one fixed year (2024)** instead of its label year | 3 |
| R3 | + OSM partial sets (weight 0.2–0.3) | 3 |
| R5 | + similar-class loss: adjacency smoothing **or** expected cost, chosen on CV (S1.3.3) | FCN8 CV 4 settings + U-Net 3 |
| R6 | + OSM morphometric auxiliary targets (optional, S1.3.3) | 3 |

**Keep rule (pre-register):** a rung is kept if test-B mean city kappa rises by more than its bootstrap CI half-width, or by ≥ 0.01, **and** test A does not drop by more than 0.01. R5 has its own trade-off rule (S1.3.3).

Source-mix and α/β sweeps run on CV folds with FCN8, never on test.

**Ablation A1: is year matching worth it?** This tests the assumption that most labels did not change between 2017 and 2025.

- Both arms are scored the same way: test A at 2017, test B at each polygon's label year.
- **A1 ties R2** (within the CI): the assumption holds for the labelled ground. Year matching is kept anyway, because it costs nothing at training time, but stage 2 can rely more on stability extension.
- **R2 beats A1:** the gap measures how much label-year mismatch costs. Report it per region and label-year bin: the expected losers are fast-growing peri-urban areas, and So2Sat cities at 2024.
- **A1 beats R2:** a single year has better embeddings, e.g. later years are cleaner or 2017 is weaker. Check the S1.0.6 drift curve before accepting it, and record it for S2.2.

### GATE S1.3

Report the ladder table (test A, test B mean ± CI, val, by seed) and the A1 readout. **Decision:** the stage-1 recipe.

---

## S1.4 — Evaluation

### S1.4.1 Test A — So2Sat culture-10, 2017

Pool the segmentation probabilities into each 320 m patch (soft mean, purity and buffer filters off, 83.8% patch coverage), take the argmax, and report kappa / OA / OA_w.

This is directly comparable to the patch classifier (0.6675 on the same patches) and to every E-arm number. Report both models side by side.

### S1.4.2 Test B — held-out WUDAPT blocks, at each polygon's label year

- **Per polygon:** majority of predicted pixels after 1-px erosion. Score it against the hard label, and separately as set-correct (prediction ∈ consensus set).
- **Per city:** kappa and OA_w. Headline = **mean across cities with a city-bootstrap 95% CI**. Also report the pooled Bechtel-2020 kappa_w / OA_u / OA_bu.
- Report per region, per Köppen group and per label-year bin too, from the same predictions.

### S1.4.3 Validation and CV

- Val, scored as S1.4.2, drives early stopping.
- The 5 grouped folds score the FCN8 sweeps.
- LORO and LOKO are run once on the final stage-1 recipe.

### S1.4.4 Comparators (D5, reported, never used)

Run the same test-B polygons through the Demuzere 2022 LCZ map. Report it in a separate table labelled "external products". Note its training overlap with WUDAPT up to Dec 2021: on test-B polygons from before 2022 it may have seen the same ground.

---

## S1.5 — Single-year maps

### Task S1.5.1 — Pooling and resolution, chosen once

Run `coarsen_bakeoff.py` on the stage-1 winner, `--target-res 320 100`, on culture-10. The expected answer is 100 m `--aggregate soft`; confirm it.

### Task S1.5.2 — Inference and calibration

- `infer_roi.py` with 128 × 128 sliding windows, Hanning blending, `--target-res 100 --aggregate soft`.
- Add `--save-probs` to write the `(17, H, W)` volume, uint8-scaled, beside the label GeoTIFF.
- Average the softmax over the 3 seeds; run them in one pass per tile so each tile is read once.
- Fit temperature scaling on val. If calibrated numbers are reported, fit it leave-one-city-out (`ensemble_stacking.py --city-holdout`). Earlier models were under-confident (T 0.46–0.98).

### Task S1.5.3 — One map year for inspection

Map the ~1,250 WUDAPT/So2Sat AOIs for **2024**: the latest WUDAPT label year and the OSM snapshot. Also map culture-10 at 2017 so test A can be inspected.

This is for visual QA and for spotting regional failure modes. It is not a change product.

## GATE S1 — Go to stage 2?

Report:

- test A and test B (mean ± CI, by region and Köppen group) for the stage-1 recipe and the v1.1 patch classifier on the same polygons;
- LORO / LOKO;
- the A1 readout;
- the 2024 maps for a stratified set of test-B cities.

**Pre-registered go criteria:**

1. test-B mean city kappa of the segmentation recipe ≥ that of the v1.1 patch classifier on the same polygons;
2. test A within 0.03 of the patch classifier;
3. no region in test B with kappa < 0.3 unless explained (e.g. by label scarcity in the S1.2.4 inventory).

If a criterion fails, stay in stage 1. A time series built on a model that fails these would mostly show its errors.

---

# Stage 2 — Multitemporal

Starts only after GATE S1. It adds three things to the stage-1 recipe: labels reused across years where nothing changed, drift control, and temporal decoding.

**Outcome so far (detail in `docs/multitemporal_stage2_gates.md`).**

| Section | Plan | What happened |
|---|---|---|
| S2.1 | rules R1–R4 + height guard; precision ≥ 0.95 (R1), ≥ 0.90 (R2, R3) on ~200 sites | 294 sites checked by the user: R1 0.930, R2 0.930, R3 0.926. **Decided 2026-10-31:** R1 with the embedding veto at p95 (0.968), R2 on LCZ 1–8 only, R3 without industrial. 6.6% of label units are extended; R4 abstains on 40%. |
| S2.1 | revisit pairs validate the rule | They cannot: pairs the rule does not extend already agree 0.896, and about half are the same polygon re-submitted. They cannot rank HMM settings either. |
| S2.2 | measure drift against 2017; five mitigations | Reference year 2018. Cosine distance to 2018 grows 0.049 → 0.075; the norm is flat. 20% of stable units flip at least once in the raw predictions. Channel normalisation: no effect. Affine alignment: −15% flips, −1.5 accuracy points, not adopted. |
| S2.3 | R4 year jitter, R4b consistency loss | Neither carried forward. R4 does not reduce flips. R4b (λ 0.1) reduces them 11%, which the HMM makes irrelevant, and it drifts more on stable units. |
| S2.4 | stay 0.95–0.99; built → natural near zero; ~1,250 AOIs × 9 years | The plan's stay range removes all change, verified change included. **Decided 2026-11-03:** R2, `growth` moves (natural → built never gated, demolition to bare allowed, other moves between classes ≥ 0.67 similar gated), stay 0.6, change patches ≥ 9 ha. 27 areas × 8 years mapped. Runtime: about 21,000 km²-years per GPU-hour on one T4, limited by streaming. |
| S2.4 | seams | 0.1° cell seams fixed (aligned windows and a one-window halo: ratio 1.000). **UTM-zone boundaries not fixed** (2.03 at 12°E in Munich): S3.1. |
| S2.5 | checks without labels; change sample; comparators | Checks pass (worst year −0.028; HMM flips on stable cells 0–0.22%). The 300-site sheet is drawn and blind; the user is labelling it, per year. The smoothing was calibrated on stable ground (bar decoding; bar 2 proposed). Comparators deferred (user: as AI products they carry their own errors). |

## S2.1 — OSM-history stability rule (no AI products)

**Purpose.** Decide, without manual checks and without AI change products, where a label from one year may be reused in other years. This replaces the Google-Temporal design in `lcz_labels/change_mask.py`.

**Principle.** OSM proves that an object **existed** by a date, *if it was mapped by then*. It never proves absence. A change in OSM after 2017 can be a mapping edit or real construction, and the two cannot be told apart, so such cells are **ambiguous** and do not propagate.

`change_mask.py`'s warning ("mapping growth is not urban growth") stays true. This rule never reads OSM growth as change. It reads only stable, early-mapped objects as no-change, and abstains everywhere else.

**Data.** OSM full-history planet (or the ohsome API), snapshotted at 1 Jan of each year 2017–2025.

**Rules**, evaluated per WUDAPT/So2Sat polygon and per `lcz_labels` block (momepy enclosure):

| Rule | Condition | Effect |
|---|---|---|
| **R1 water** | water polygon present in the 2017 snapshot and in 2025, with geometry IoU ≥ 0.9; not `water=reservoir` with `start_date` ≥ 2015; not intermittent/tidal | {G} valid for 2017–2025 (erode 2 px) |
| **R2 old fabric** | 2017 building footprint area ≥ 0.90–0.95 × 2025 area (sweep), **and** no building deletions 2017→2025, **and** 2017 building count above a completeness floor. Boosted (the threshold relaxes to 0.90) by `historic=*`, `heritage=*`, `building` `start_date` < 2000, or a conservation/heritage area. | an observed label propagates across 2017–2025, subject to the height guard |
| **R3 stable large land use** | `leisure=park`, `landuse=cemetery`, `aeroway=aerodrome`, `landuse=industrial` ≥ 10 ha; same geometry 2017→2025 (IoU ≥ 0.9); no building additions or deletions inside | the label propagates across 2017–2025 |
| **R4 abstain** | in the surrounding 1 km cell, 2017 building count < 0.8 × 2025 count (OSM was not complete in 2017, so mapping and building cannot be separated) | no propagation; source year only |
| **Height guard** | for classes 1–6, without `building:levels`/`height` history or a heritage tag | propagate at most ±3 years from the label year |

The rules use OSM-sourced features only (S1.2.3).

**Direction.**

- **Forward propagation** (2017 label → later years) needs no change through 2025.
- **Backward propagation** (e.g. a 2023 WUDAPT label → 2017) is riskier. The 2017 snapshot must show the objects already existed, which is exactly what R1–R3 test. Low-rise → high-rise redevelopment on the same footprint is invisible to footprints, which is why the height guard exists.

**Optional physical vetoes.** These come from measurements, not ML products, and can only **remove** stability, never add it:

- Sentinel-1 VV/VH annual-median backscatter change;
- NDVI/NDBI annual-median difference from Sentinel-2;
- Tessera embedding distance above the p95 of R1-water drift for that region and year.

**Output.** A `stability.parquet` beside the label gpkg: one row per polygon or block, with `valid_years` (9 bits over 2017–2025), the rule that fired, the inputs to that rule, and veto flags. It starts at the stage-1 source years, and every extension carries a reason code.

**Implementation.** Rewrite `lcz_labels/change_mask.py`:

- keep its graceful-degrade default (no evidence → source year only);
- drop the Google-Temporal primary source (D5);
- keep the `export_google_temporal_ee` path only for the comparator in S2.5.

Unit-test each rule on synthetic histories:

- a mapped-late building must not propagate;
- a reservoir must not propagate;
- R4 must abstain.

**Expected coverage.** Propagation will be high in Europe, North America and East Asian old cores, and low in Africa and South Asia, where 2017 OSM was sparse. That is correct behaviour: those places keep their stage-1 label years only. Report the propagated area per region × year so the imbalance is visible.

### Validating the rule (not every place)

We validate the *rule*, then trust it where it fires.

1. **Revisit pairs** (from S1.1). For pairs the rule calls stable, two-year label agreement should approach same-year inter-annotator agreement (0.71 pooled by area; per-city where n allows). For pairs it abstains on, agreement should be lower. Report both, by rule and region.
2. **Manual check of ~200 sites.** Use Google Earth historical imagery, 2017 against 2024, stratified by rule (R1/R2/R3) × region × class group. One person labels "unchanged / changed / can't tell".
   - Targets: precision ≥ 0.95 for R1, ≥ 0.90 for R2 and R3.
   - Report Wilson 95% CIs. With ~200 sites the overall CI is ±0.04 at p = 0.90; per stratum it is wider, so stratify to make every rule × region cell ≥ 10.
   - Run it in the **same labelling session and interface as the S2.5 change sample**, so both are one labelling task.
3. **Propagated area per region × year**, as above.

If R2 misses its precision target, tighten the coverage ratio and the height guard before giving up on it. R1 and R3 carry most of the value for the natural and large-land-use classes either way.

### GATE S2.1

Report the `valid_years` histogram, rule precision with CIs, revisit-pair agreement by rule, and propagated area per region. **Decision:** which rules are enabled, and their thresholds.

---

## S2.2 — Embedding drift

v1.1 embeddings move from year to year even where the ground has not changed. Different S1/S2 acquisitions, clouds, and the 2022 loss of Sentinel-1B all contribute. The model would read that drift as LCZ change.

### Measure

- **Stable pixels:** S2.1 rules R1/R2/R3, never an AI product.
- **Per region × year, report:**
  - mean per-channel shift against 2017;
  - the distribution of cosine/L2 distance to 2017;
  - the L2 norm distribution (v1.1's norm varies 7.9–36.1, so magnitude drift matters);
  - matched-channel r.
- **Watch** the 2021→2022 step and any region-specific steps (high-latitude winter, monsoon cloud).

### Mitigate, cheapest first, each kept only if it helps

1. **Per-year channel normalisation.** Compute the statistics on stable pixels only, so real change does not leak into them.
2. **Per-year linear alignment** onto 2017: a 128×128 affine map fitted on stable pixels, validated on **held-out** stable pixels (by block). Adopt it only if it lowers the held-out flip rate without lowering test B.
3. **Year jitter in training** (R4 below). The model sees the same place and label through several years of drift.
4. **Temporal-consistency loss** (R4b below).
5. **HMM** at inference (S2.4).

**Metric:** the flip rate on stable sites, per year pair, before and after each step, with the 2021→2022 pair reported separately.

---

## S2.3 — Temporal training rungs

These are added to the stage-1 recipe, one factor per rung:

| Rung | Adds | Runs |
|---|---|---|
| R4 | stability-extended windows: the sampler draws the year uniformly from `valid_years` (year jitter across years). WUDAPT consensus may pool votes across years where `valid_years` covers both; R6 targets may extend to earlier years in R2/R3 blocks | 3 |
| R4b | + temporal-consistency loss: for pixels the rule marks stable but which carry no label in the drawn year, a symmetric KL between predictions at two years of the window. It is label-free and pushes the model to ignore drift | 3 |

**Keep rule:** as stage 1 (test A, test B), **and** judged on the stable-site flip rate (S2.2). A rung may be kept for temporal stability at equal accuracy.

---

## S2.4 — Yearly maps

- **Inference:** as S1.5.2, run with the same checkpoint for every year 2017–2025 (D2), with `--save-probs`.
- **Ensemble and calibration:** as S1.5.2.
- **Temporal smoothing:** a new `src/utils/lcz_temporal.py`, a per-cell HMM decoded with Viterbi.
  - Emissions: the calibrated yearly probabilities.
  - Transitions: 17×17 with a heavy diagonal (stay probability 0.95–0.99, swept on stable-site flip rate against revisit-pair detection).
  - Off-diagonal mass only on plausible moves: natural → built, open → compact, low → mid/high rise. Reversals and built → natural get near zero.
  - After Viterbi, run the spatial Gaussian already in `lcz_smoothing.py`.
- **Rule:** single-epoch auxiliary inputs (GHS-BUILT-H, ETH canopy, aux-fusion channels, the offset corrector) stay out of the yearly path (D5).
- **Scope:** first the ~1,250 WUDAPT/So2Sat AOIs × 9 years. Go global only after S2.5 passes.
  *(Revised 2026-11-09: 27 areas × 8 years were mapped. "S2.5 passes" is now defined in GATE
  S2.5, and the large run is stage 3, over the domain chosen in S3.2.)*

### GATE S2.4

Report culture-10 + test-B cities × 9 years (raw and smoothed), the HMM stay-probability sweep, and runtime per AOI-year.

---

## S2.5 — Evaluating the time series

Most of this needs **no new labels**:

| Measure | Data | Target |
|---|---|---|
| Per-year accuracy | test-B polygons at their label year; test A at 2017 and, on S2.1-stable patches, 2018–25 | no year more than ~0.03 kappa below 2017 |
| Per-city spread | as above | report alongside the pooled figure (per-city sd currently ≈ 0.18–0.23) |
| Spurious change | S2.1 stable sites | flip rate per cell-year, before and after HMM; 2021→22 reported separately |
| Change on revisit pairs | pairs with differing labels that S2.1 does not call stable | recall of labelled change (a small, free set) |
| So2Sat vs WUDAPT agreement | S1.2.1 diagnostic, re-reported on stable sites only | per city and author |
| Comparator change (D5) | GHSL/WSF built-up growth 2017→2025, Open Buildings Temporal | reported only; disagreement is not error by definition |

### The change sample (the one labelling task)

Change accuracy and change area cannot be checked without labels. Use the standard stratified design, Olofsson et al. (2014):

- **Strata:** from the map itself, e.g. "stable built", "stable natural", "natural → built", "built → built (other class)", by region group. Change strata are rare, so they are over-sampled.
- **Size:** a few hundred sites in total (≈ 50 per change stratum, fewer in stable strata), sized for the CI on user's accuracy of the change classes.
- **Reference:** Google Earth historical imagery at the start and end years, labelled "same LCZ / changed to …/ can't tell".
- **Outputs:**
  - user's and producer's accuracy per change stratum;
  - area-adjusted change estimates with CIs.
- Combine it with the ~200 stability-rule sites (S2.1) into one session.

### As built (2026-11-03/04)

Code: `src/diagnostics/s25_change.py` (`checks`, `sample`, `estimate`). Outputs:
`diagnostics/multitemporal_s25/`.

- **Two populations, reported apart.** *Representative*: the 15 held-out areas of GATE S2.4,
  which give the area estimates. *Enriched*: 12 areas chosen for documented change since 2018,
  which add real-change sites but never feed an area estimate.
- **Strata**, from each 100 m cell's 2018 → 2025 path: natural > built, built > bare, water
  change, other change, **held back** (the raw maps change durably but the HMM path does not),
  buffer (stable cells within 300 m of change), stable built, stable natural, stable water.
- **300 sites**, every stratum at its target, each ≥ 500 m from any training label. The sheet is
  blind: the map side is in `change_sample_key.csv`.
- The S2.1 stability check was a separate, earlier session (294 sites), not combined with this one.
- **The user changed the sheet while labelling (2026-11-09):** one column per year with the LCZ
  seen in that year, `NA` where no imagery exists for it. That is richer than the planned
  `verdict` / `from` / `to`. `estimate` must read it:
  - a site has *changed* if two observed years differ, *same* if all observed years agree;
  - the change year is an interval: after the last year seen as the old class, at or before
    the first year seen as the new one. `NA` years are missing, never "same";
  - a site with fewer than two observed years counts as can't tell.

### S2.5 calibration of the smoothing (user request 2026-11-09; done, no labels)

The user asked for the HMM numbers to come from data, not by hand. Report:
`diagnostics/multitemporal_s25/report_calibration.md`; script
`src/diagnostics/s25_hmm_calibration.py`.

- **Bar decoding** replaces `stay` and its even split over moves (which gave 1.1 nats to
  3 → E/F but 3.2 to water, by accident of how many moves each class has). Every plausible move
  costs the same bar *c* nats (×e^c in evidence). The move set, the 9 ha rule and the emissions
  are unchanged. `critical_bar` gives, per cell, the largest bar at which it still changes, so
  one pass gives the whole sensitivity curve.
- **The null** is ground that did not change in 2018–2025 (val/test units, never trained on):
  S2.1-stable units, seen as 100 m map cells and as unit series, and the user's 273 verified
  unchanged sites.
- **Result.** On ground S2.1 vouches for, drift alone rarely clears 1 nat (≤ 0.74% false change
  at bar 1). The urban fringe (LCZ 9/10, the pessimistic null dropped at GATE S2.1) needs 1.5–3
  nats for 1%. Water never changes spuriously. **Bar 2 (×7)**: ≤ 0.25% false change on
  verified-stable ground, ≤ 1.5% on the fringe, the 2022 fake changes nearly gone; median share
  of cells changing 0.62% (now 0.41%). Label-year κ does not move with the bar.
- **What remains a choice:** the accepted false-change rate. The sheet settles bar 1 against
  bar 2: what lies between them is mostly sparsely built (9) and paved or bare patches at the
  fringe.

### GATE S2.5 — decision rule (pre-registered 2026-11-09, with 0 of 300 verdicts entered)

*The thresholds are proposals. Confirm or change them before `estimate` is run, not after.*

**Candidates, fixed now:** the current setting (stay 0.6) and bar decoding at 1, 2 and 3 nats,
all with `growth` moves and the 9 ha rule. Nothing else is tried on this sample. The sites
describe the ground, not the map, so each candidate is scored on the same sites by re-decoding
from the saved probabilities (CPU, minutes per area). `estimate` then reads the map side from
each candidate's rasters, not from the key file.

`estimate` reports, per candidate and population: user's and producer's accuracy of change
with bootstrap 95% CIs, per-stratum rates with Wilson CIs, area-adjusted change (representative
only), to-class agreement, and the omissions found in held back and buffer. Also add:

- **change-year agreement:** the map's change year inside the sheet's interval, or within ±1
  year of it;
- **built-versus-natural agreement** of the 2018 and 2025 map classes with the reference, per
  region. This is the accuracy the expansion layer rests on (S3.0).

**Choice of candidate.** The candidate with the highest user's accuracy of change (representative,
change strata pooled by design weight) among those whose false change on S2.1-stable ground stays
≤ 1%. On a tie within the CIs, the higher bar (fewer false changes). The strict-versus-loose
question has gone both ways once on visual checks (2026-11-03), so this rule decides it, and
side-by-side maps are shown with the numbers, not instead of them.

**Then, for the chosen candidate:**

| Reading | Threshold (proposed) | Consequence |
|---|---|---|
| **User's accuracy of change**, as above | ≥ 0.70 | The change layer is released as it is. |
| | 0.50–0.70 | Release only the change strata that reach 0.70 on their own (natural > built is the expected one). The others are published as "unverified change". |
| | < 0.50 | No change layer in v1. v1 ships the yearly maps alone. |
| **Held back**, both populations: share of sites where the reference shows a real class change | ≥ 30% | Recorded as a known omission in D10, by move type. No further loosening on this sample. |
| **Producer's accuracy of change** | reported, not gated | It sets the wording of D10. Expect it to be low and its CI wide: the stable strata hold 4.3 M cells against 33,000 changed ones, so a single missed change among their 52 sites outweighs all the mapped change. |
| **Can't tell** (fewer than two observed years) | > 20% of a stratum | That stratum's estimates are flagged. Nothing is imputed. |
| **To-class and change-year agreement** | reported | For the product description. |

- The sample was drawn from the current setting's strata. Under another candidate, sites change
  strata, but the design weights stay those of the draw, so the estimates remain unbiased; only
  their variance grows.
- Accuracies for a candidate chosen on this sample are optimistic, and are reported as such. The
  independent numbers come from S3.5 (D12).

**Report:** the table above per candidate with CIs, the area-adjusted change per representative
area, and the omission cases. **Decision:** the smoothing setting for stage 3, which change strata
are released, and the final wording of D10.

---

# Stage 3 — Global maps, 2018–2025 (added 2026-11-09)

Stage 3 adds no modelling. It takes the frozen model (D9) and the HMM setting from GATE S2.5,
and turns 27 hand-run areas into a product: a defined domain, a run that can be resumed and
audited, a validation of what is actually shipped, and a versioned release.

S3.0, S3.1 and S3.2 can start now. They do not need the S2.5 labels.

## S3.0 — Freeze and regional audit (CPU, existing predictions)

### Task S3.0.1 — Freeze

Write `release.json`: the three checkpoint hashes, T, the aggregation, the HMM setting, the
code commit, and the store's identity (URL, version or ETag, date of access). The store can be
topped up (D0), so the record must say which state was read.

### Task S3.0.2 — Where is the model weak, and does it matter for change?

Test-B κ is low exactly where cities grew most in 2018–2025: Africa 0.427, Asia-South 0.433,
Asia-West 0.428, Köppen A 0.402 and B 0.446, America-Central 0.272. From the existing
`s14-r2-ens3` test-B predictions, with no new runs, report per region and Köppen group:

- the confusions, split into similar classes (Bechtel ≥ 0.67), built ↔ natural, and the rest;
- **built-versus-natural accuracy** (LCZ 1–10 against A–G), beside κ and κ_w.

Why this split: the change layer is natural → built, built → bare and water (D10). It depends on
telling built from natural, not on telling LCZ 3 from LCZ 7. A region can have a low class κ and
still a usable expansion layer, or the reverse.

- **Pre-registration** *(threshold proposed)*: built-versus-natural accuracy is ≥ 0.90 in every
  region with ≥ 3 test-B cities.
- A region below that keeps its yearly maps, but its change layer is flagged low-confidence in
  the product (S3.6).
- Nothing is retrained (D9). LORO already shows that more labels of the same kind would not
  help Asia-South, -Southeast or -West (held-out gap ≈ 0), and would help Africa (−0.090) and
  Köppen D (−0.111). The audit goes into the accuracy tables of the release and into the v2 list.

## S3.1 — Blockers that only matter at global scale

Each is small next to the run it protects. None needs the full domain.

### Task S3.1.1 — UTM-zone seams (blocking)

The 0.1° cell seams are fixed (ratio 1.000). Zone boundaries are not: each zone is predicted on
its own lattice and then reprojected, and the 12°E line through Munich has a seam ratio of 2.03.
A global product crosses every zone boundary, and a seam is also a straight line in the change
layer wherever the two sides smooth differently.

- **Measure first:** how far each zone's array extends past its nominal 6° edge, at every
  boundary the domain touches. S1.0.3 found that the arrays do extend past it; the width is
  not known.
- **Fix, if the overlap is at least one window (128 px) plus a blend strip:** predict the
  overlap from both zones, each with full context, and blend the calibrated probabilities with
  a linear taper across the strip before the argmax. No embedding is reprojected, so the
  model's inputs stay on their native lattice.
- **If the overlap is too narrow:** the fallback is a halo of the neighbouring zone's
  embeddings warped onto this zone's lattice. That changes the model's inputs, so test it on
  stable sites near a boundary before using it.
- **Test:** as `test_tile_prob_source_is_seamless_across_cells`, on a synthetic two-zone store.
- **Pre-registration:** on ≥ 5 cities that straddle a zone boundary, at different latitudes
  (Munich 12°E is one), the seam ratio at the boundary falls within the p10–p90 scatter of that
  city's control lines, and `_change_hmm` shows no line along the boundary.

### Task S3.1.2 — One grid, and tiles as the unit of work

Today each area is written on its own grid, in the UTM zone of its first tile. Overlapping or
adjacent areas do not share cells, and each is smoothed alone.

- Fix one 100 m grid per UTM zone, snapped to the zone's 10 m lattice (origins at multiples of
  100 m), and cut it into fixed tiles. Cells stay true 100 m squares, so the 9 ha rule and every
  area statistic stay exact. `temporal_maps.py` converts hectares to cells from the pixel
  size, which is only right on a metric grid.
- The domain (S3.2) becomes a mask over these tiles. A cell is mapped once, however many
  buffered city polygons cover it.
- The Viterbi decode is per cell and needs no neighbours. The 9 ha rule works on connected
  patches, so it must see across tile edges: run it on a tile plus a ring of its neighbours, and
  test that the result does not depend on the tiling.
- A display mosaic in one CRS is derived from the zone grids. It is never the source of an
  area figure.

### Task S3.1.3 — A resumable, audited run

Replace the shell loop over areas with a manifest of (tile, year) rows: status, return code,
tries, runtime, valid-pixel share, output checksum.

- Three tries per tile-year, as now, with the real return code. The S2.4 run once logged
  failed maps as rc = 0.
- A tile is smoothed only when all eight years are done or declared missing.
- Jobs run under the repo convention (tmux, `sg maps`, a log per job).
- Keep the `_raw_probs` of every tile-year. A different HMM setting is then a CPU re-decode.
  Re-running inference is the whole budget again.

### Task S3.1.4 — Gaps become a QA layer

A year with no valid embedding already emits uniformly in the HMM, so the path is filled from
the other years. That is right, but it must be visible.

- Per cell: `n_valid_years` (0–8) and one observed/filled bit per year.
- Cells with no valid year are nodata. *Proposed:* cells with fewer than 4 valid years keep
  their series and are flagged.
- Report the filled share of the domain per year. 2018 will be the highest (0.966 valid over
  the labels; Guangzhou 0.887, Mumbai 0.912).

### Task S3.1.5 — Throughput (time-boxed to ~2 days)

Measured on the 12 enriched areas: 96 area-years, 10,343 km², in 3 h 52 min on one T4, with
smoothing and the 10 m step included. That is about **21,000 km²-years per GPU-hour**, and the
time is mostly streaming, not the model.

- Profile one tile-year into read, model and write.
- Try reading ahead of the GPU with several concurrent readers.
- **Target: 2×.** It halves every row of the budget table in S3.2. Stop after two days whatever
  the result.

## S3.2 — Domain and budget (CPU)

"Global" needs a definition, because cost scales with area × 8 years. Areas below were computed
on 2026-11-09 from GUPPD v1 urban centres (`SMOD_LEVEL` 30), buffered in EPSG:6933 and
dissolved. They are rough (about ±10%). GPU-days are at the measured rate, on one T4.

> **Corrected 2026-11-10 (S3.1.5):** the cost scales with the area *read*, not the domain
> area. Inference reads every whole 0.1° store cell (~120 km²) the domain touches, so the
> first table understated the cost about 3.7×. The second table counts what is read, with
> and without the domain-masked reads built in S3.1.5 (`docs/multitemporal_stage3_gates.md`).

| Domain | Areas | km² | GPU-days, 8 years | at 2× throughput |
|---|---|---|---|---|
| urban centres ≥ 100,000 people (2020), polygons only | 5,460 | 0.56 M | ~9 | ~4 |
| **the same + 5 km buffer** *(proposed for v1)* | 5,460 | 2.1 M | ~33 | ~16 |
| the same + 10 km buffer | 5,460 | 4.1 M | ~63 | ~32 |
| all urban centres + 5 km buffer | 13,135 | 3.2 M | ~50 | ~25 |
| all urban centres + 10 km buffer | 13,135 | 6.7 M | ~105 | ~52 |
| bounding boxes of the labelled AOIs (the old S1.5.3 scope) | ~1,250 | 3.08 M | ~48 | ~24 |
| all land without Antarctica, wall to wall | – | ~134 M | ~2,100 | ~1,050 |

**What is read** (`global_maps.py domain`; v1 = the proposed row, plus every val/test unit + 1 km
and the 27 mapped areas):

| | domain | read, whole cells (+ blend) | GPU-days | read, masked blocks | GPU-days |
|---|---|---|---|---|---|
| v1 (proposed) | 2.18 M km² | 6.55 M + 1.11 M km² | ~97 measured | 3.41 M km² | **~49 measured** |
| pilot (S3.3) | 0.04 M km² | 0.52 M + 0.10 M km² | ~8 | 0.21 M km² | **~4** |

Measured on four pilot tiles (S3.1.5): 7.2 s per 0.1° cell read with masked reads, read-ahead
and cropping; 14.2 s whole. The cost follows the cells touched, not the km² read.

- **Wall to wall is out of reach for v1** on this hardware: about six GPU-years. The model was
  also trained and tested on urban areas and their surroundings, so a wall-to-wall map would be
  mostly unvalidated ground.
- **A buffer is needed, not optional.** GUPPD polygons are one epoch's urban extent. The
  expansion that the change layer is meant to show happens at and beyond their edge. The buffer
  also brings in the surrounding natural classes.
- **Always in the domain,** whatever the choice: every test-A, test-B and val AOI (with the
  `rural:` cells, the only rural evaluation), and the 27 areas already mapped.
- The split design's target set is 5,558 urban areas; the ≥ 100,000 filter above gives 5,460.
  Reconcile the two when the domain file is built.

### Task S3.2.1 — Build the domain

Write the domain as a mask over the S3.1.2 tiles, with a table of tile × zone × area × region.
Report the exact area, the tile count, the tile-years, and the cost at the throughput S3.1.5
measured.

### Task S3.2.2 — Storage

For the proposed domain (2.1 M km², 210 M cells per year), uncompressed:

| Layer | Per year | 8 years |
|---|---|---|
| raw probabilities, 17 × uint8, 100 m | 3.6 GB | 29 GB |
| yearly class maps, confidence, QA, change, 100 m | < 1 GB | a few GB |
| 10 m maps, raw and smoothed (optional) | ~42 GB | ~340 GB |

The stream cache holds blocks in memory only, so the run does not grow the embedding cache on
disk. Check the free quota of `/maps/acz25` against these figures before launch.

### GATE S3.2

Report the S3.0 audit, the S3.1 results against their pre-registrations, the domain table with
exact areas, and the budget. **Decisions:** the domain and buffer; whether the 10 m maps are
part of the global run; whether the pooled-embedding sidecar is written ("After v1"); and D9,
D11 and D12 if still unconfirmed.

## S3.3 — Pilot (a few GPU-days)

Run the full pipeline, with the manifest, grid, seam fix and QA layer, on a subset chosen to
exercise everything:

- **every test-A and test-B AOI,** all eight years. They are in the domain anyway, and they
  let the product be scored before the large spend;
- **≥ 5 zone-boundary cities** (S3.1.1);
- **one dense region with overlapping buffers** (for example the Pearl River Delta or
  Rhine–Ruhr), to exercise the tile mask and the cross-tile 9 ha rule;
- areas with known gaps in 2018 (Guangzhou, Mumbai), to exercise the QA layer.

**Pre-registration (GATE S3.3):**

1. **The product scores like the model.** Scored from the released 100 m rasters at the label
   year, test B mean city κ is within 0.03 of the crop-scored value on the same polygons (0.549
   over all of test B), and test A κ is within 0.02 of 0.675. Report the gap by polygon size: a
   4 ha polygon is four 100 m cells, so some loss on the smallest polygons is a resolution
   effect, not a fault.
2. **No bad year:** no year more than 0.03 below the label year, on the paired units of S2.4.
3. **Seams:** the S3.1.1 criterion holds on the real maps.
4. **The run is clean:** fewer than 1% of tile-years fail after three tries, and none is
   recorded as done without its outputs.
5. **Drift check on the change layer.** Per area, the share of all changed cells whose change
   lands in a single year. Real growth is local and spread over years; drift arrives across a
   city in one year (the rejected 0.8 gate put 1,005 cells of 7 → 3 into Nairobi 2024). Areas
   above 60% in one year, or with more than 10% of cells ever changing (Xiongan, a real boom
   town, is 8.7%), are listed and looked at.
6. **Throughput** as measured, and the final budget from it.

If 1 fails beyond the small-polygon effect, or 2 fails, the fault is in the product path, not
the model: fix it there. Stage 3 does not reopen the model.

## S3.4 — The global run

- Same commit and `release.json` as the pilot. No setting changes during the run.
- **Order, so that a stopped run is still a coherent product:** the evaluation AOIs first
  (done in the pilot), then the rest by region in rotation, largest population first within each.
- A weekly readout from the manifest: tile-years done and failed, throughput, filled share.
- Smoothing follows inference tile by tile.

## S3.5 — Validating what is released

1. **Accuracy at the label year, from the product rasters:** test A and test B, as mean city κ
   with a city-bootstrap CI, and per region, Köppen group, class and label-year bin, with
   built-versus-natural accuracy beside it. Numbers from training areas are never reported as
   accuracy.
2. **Series checks,** as in S2.5, on every test AOI: the paired per-year check and the flip
   rate on S2.1-stable cells.
3. **The global change sample** (the last labelling task; D12: evaluation only).
   - Design: Olofsson et al. (2014), as S2.5, with strata from the released change layer over
     the whole domain, and sites ≥ 500 m from any training label.
   - Size: about 80 sites per released change stratum gives ±0.10 on a user's accuracy near
     0.70; with held back, buffer and stable strata, about 300 sites, the effort of S2.5.
     Set the final allocation at GATE S3.3 from the S2.5 per-stratum rates.
   - Outputs: user's and producer's accuracy of change, and **area-adjusted change for the
     domain with CIs**. These are the figures quoted for "how much LCZ change, 2018–2025".
   - Limit: 300 sites support global figures, not per-region ones. Regions are used to spread
     the sites, and per-region rates are shown with their wide CIs.
4. **External products** (D5: reported, never used): the Demuzere 2022 map on the same test
   units, as in S1.4.4. The built-up comparators stay deferred.

## S3.6 — Product and release

| Layer (100 m, per tile) | Content |
|---|---|
| `lcz_<year>`, 2018–2025 | smoothed class, 1–17; 0 = nodata |
| `change` | number of changes, first change year, from-class, to-class |
| `confidence_<year>` | *proposed:* the HMM posterior of the decoded class (forward–backward, CPU), instead of the raw per-year confidence, which ignores the other years |
| `qa` | `n_valid_years`, observed/filled bits, zone-overlap strip, low-confidence change region (S3.0.2) |

- **Shipped with it:** `release.json`; the accuracy tables of S3.5 and S3.0.2; the limits of D10
  in plain words; the domain file.
- **Versioning.** v1.0 is 2018–2025. Adding a year re-decodes the whole series, so earlier
  years can change. Every release is therefore a full re-issue under a new version, never a
  patch to one year.
- **The last year is provisional.** A change that starts in the final year has one year of
  evidence and is mostly held back (S2.4). Say so in the product, and flag 2025 in v1.0.
- **Raw probabilities** are kept internally; whether they are released is a format decision.
- Format, host, DOI and licence: open decision 7.
- Update `README.md`, `CLAUDE.md` and `RESULTS.md` with the commands and the release record.

---

## After v1 (not on the critical path; each needs its own pre-registration)

- **Change between similar built classes** (densification), which D10 excludes. It needs
  evidence that is independent of the class probabilities. Two candidates:
  - *Synchrony:* drift arrives city-wide in one year, real change is local and staggered. A
    per-area test on the saved probabilities could admit similar-class moves that are local.
    CPU only.
  - *Embedding change:* admit a similar-class move only where the cell's own embedding moved
    more than the regional p95 on stable sites. The same idea lifted R1 precision from 0.930
    to 0.968 in S2.1. It needs a pooled embedding per 100 m cell and year. **If this is wanted,
    write that sidecar during S3.4** (for example 16 PCA components as int8: about 3.4 GB per
    year for the proposed domain). A second streaming pass later would cost the whole inference
    budget again. Decide at GATE S3.2.
- **Weak regions,** from the S3.0.2 audit. Africa and cold climates respond to their own
  labels; the three Asian regions do not, so their problem is label quality or class
  definition, not label count. LCZ 7 and 15 are the known sore points (S1.2).
- **2017, and 2026 onward,** when the store holds them at ≥ 95% valid (D8).
- **A wider domain** (all urban centres, larger buffers), ordered by the S3.2 table.
- **Closed, do not revisit without new evidence:** per-year channel normalisation and affine
  alignment (S2.2), year jitter and the consistency loss (S2.3), more capacity (S1.3), the
  plan's original HMM stay range (S2.4).

## Carried over, lower priority

*Status 2026-11-09:*

- *The patch-classifier track is done as far as this plan needs it:* the dClimate
  MobileNet-small baseline (test κ 0.6265 ± 0.0027 at 2018) served as E3 veto teacher, test-A
  reference and GATE S1 comparison.
- ***Parked under the OSM hold (2026-07-15):*** the OSM partial label sets (R3, S1.2.3) and the
  morphometric auxiliary targets (R6). The hold was lifted only for the full-history planet
  used in S2.1. Neither is on the path to v1 (D9); R3 is a v2 candidate for the natural classes.
- *The rest of this list is unchanged.*

- **v1.1 patch-classifier track, on the downloaded product.** Retrain the MobileNet-small baseline and rebuild E1–E3 (`build_wudapt_train_gpkg.py --embedding-name tesserav1.1_dclimate` with a matching `--output-name`) with a teacher trained on the same product. It is needed anyway as the E3 veto teacher, the test-A reference, and the GATE S1 comparison. **Do this early**: it is the first reading of how the downloaded product compares with v2 and the cambridge archive.
  - Compare against v2-E3 ensemble-to-ensemble (`seed_ensemble.py --k`).
  - v2 cannot be the map product: it lacks global coverage for all years, and its basis differs (D0).
- **Other embeddings** (the cambridge v1.1 archive, OlmoEarth v1.3, v2). Benchmark-chapter comparisons on test A/B only; never part of the map (D0).
- **Cambridge sidecar filter.** `build_tile_index("tesserav1.1_global")` drops NPY tiles without a `tiff_all` sidecar, which probably explains its 3% coverage of non-So2Sat cities. Fixing it matters for benchmark comparisons only.
- **Label-shift correction per city** (BBSE/EM on predicted priors). Campaign doc open direction #1. Cheap and post-hoc.
- **lczkit / `lcz_labels` morphometric *labels*** (rule-based LCZ from form parameters). Their 2D parameters enter the plan only as auxiliary targets (R6). Rule-based labels need heights, which here would come from tags or AI rasters, so they stay dormant.
- **Demuzere noisy student** (`--pseudo-holdout-km 30` re-run). Benchmark chapter only (D5).

## Open decisions (for the author)

**Decided 2026-11-23** (author):

- GATE S2.5: bar 3 by the pre-registered rule (`docs/multitemporal_stage2_gates.md`).
- **D9 yes, D12 yes** (a third labelling session of ~300 sites follows the release, S3.5).
- **D11: v1 domain = urban centres ≥ 1,000,000 people + 5 km** (786,000 km², 2,126 tiles; ~17
  GPU-days on an idle T4, ~35 worker-days at the busy-GPU / CPU-worker rate). All urban
  centres ≥ 100,000 (2.2 M km²) are deferred until there is a better GPU (v1.1).
- **No 10 m maps** in the global run; 10 m on request for named cities.
- **Embedding sidecar: yes.** 32 PCA components per 100 m cell and year (88% of the variance of
  cell means; ~20 GB for v1), basis fitted once on the label and extra-year windows
  (`global_maps.py basis`, `embed_basis.npz`).

**Still open:**

1. **Release:** format (COG tiles with a STAC index, or Zarr), host, DOI and licence; whether the
   raw probabilities are published; the QA rule for cells with few valid years (< 4 proposed).
2. **The S3.0.2 threshold** for flagging a region's change layer (built-versus-natural accuracy
   < 0.90 proposed); moot so far, every region passes.
3. Registry naming, carried over: `tesserav1.1_global` points at the cambridge archive, not the
   global product. Rename it (e.g. `tesserav1.1_cambridge`) with a compatibility alias?

**Resolved** (original numbering):

1. Source mix: So2Sat/WUDAPT 0.45/0.55, by FCN8 sweep on the val blocks. OSM weight: moot (R3 not run).
2. A1 year: 2024.
3. GATE S1 criteria: adopted unchanged, all met.
4. Demuzere-based labels: out of the map recipe (D5); the map is an external comparator only.
5. Set-similarity threshold: 0.67 (user, 2026-10-27).
6. Registry naming: still open (item 9 above).
7. R2 ratio 0.95, with R2 limited to LCZ 1–8 (GATE S2.1). Affine alignment not adopted: it costs
   about 1.5 accuracy points on stable sites.

## Budget (rough)

**Spent** (the original estimates, against what was run):

| Stage | Phase | Planned | Run |
|---|---|---|---|
| 1 | S1.0–S1.2 | download of the label years; CPU | 28,034 windows, 1.73 TB (2018 plan), plus 0.93 TB of 2024 windows for A1 |
| 1 | patch track | ~10 MobileNet runs | 3 baseline seeds; seed 0 is the veto teacher |
| 1 | S1.3 | ~28 U-Net/FCN8 runs + ~19 CV/sweep runs | 20 `s13b-*` runs after Amendment 1 (sweeps on val, R3/R6 not run), plus the superseded `s13-*` runs |
| 1 | S1.4–S1.5 | inference for ~1,250 AOIs × 1 year | 8 LORO + 4 LOKO runs; 20 maps |
| 2 | S2.1 | OSM history for ~1,250 AOIs; ~200 sites | 1,105 cluster extracts, 9,945 yearly snapshots; 294 sites labelled |
| 2 | S2.2–S2.3 | CPU + 6 runs | 0.51 TB of extra-year windows; 15 runs over two rounds |
| 2 | S2.4 | ~1,250 AOIs × 9 years | 27 areas × 8 years (R2; 15 of them also R4b) |
| 2 | S2.5 | a few hundred change sites | 300-site sheet drawn; labelling open |

**Remaining:**

| Stage | Phase | Cost |
|---|---|---|
| 2 | S2.5 | the user's labelling of 300 sites; `estimate` for the per-year sheet; four re-decodes, CPU |
| 3 | S3.0 | CPU, on existing predictions |
| 3 | S3.1 | code; a few GPU-hours of test maps; throughput work capped at 2 days |
| 3 | S3.2 | CPU |
| 3 | S3.3 | ~4 GPU-days (test-A/B units + 300 m × 8 years, the 7 seam cities, Rhine–Ruhr) |
| 3 | S3.4 | v1 domain (≥ 1 M people + 5 km): ~17 GPU-days on an idle T4, ~35 worker-days at today's busy-GPU / CPU-worker rate (about 12 days with three workers); all urban centres ≥ 100k later (~49 idle GPU-days) |
| 3 | S3.5 | CPU scoring; one labelling session of about 300 sites |
| 3 | S3.6 | CPU; storage of a few tens of GB without the 10 m maps |
