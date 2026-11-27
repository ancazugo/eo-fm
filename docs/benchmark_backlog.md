# Benchmark track: record and backlog

**Paused since 2026-09-04. Nothing here is being executed.** The live plan is
`PLAN-multitemporal.md`. Do not start any item below without the author's go-ahead.

This file replaces six plan files that each amended the one before: `PLAN.md`, `PLAN-V2.md`,
`PLAN-V3.md` and `PLAN-v3-phase2-rev{A,B,C}.md`. It also lists what is still open from the
So2Sat segmentation plan and the WUDAPT harmonisation plan. Phase, task and amendment numbers
are unchanged, so "PLAN-v3 Task 2.1c" or "Rev B, B4" in code comments and in `RESULTS.md` still
resolve here. The full original text is in git:

```bash
git show c3213de:PLAN-V3.md                 # also PLAN.md, PLAN-V2.md, PLAN-v3-phase2-rev{A,B,C}.md
```

Contents: what the track is · how it relates to the map plan · what was done · what is open ·
what to settle before resuming.

---

## 1. What the track is

**Question:** on So2Sat LCZ42 patch classification, under the cultural split (42 training
cities, 10 held-out cities), how do EO foundation-model embeddings compare with each other and
with raw Sentinel-1/2, once the pipeline treats every family alike?

It is the benchmark chapter of the thesis and the basis of the embedding-comparison paper
(`paper/`). Results are in `RESULTS.md` (Phases 0–2) and `docs/global_lcz_campaign_2026-07.md`
(the June–July campaign that came before the plans).

**Standing rules** (the map plan inherited them): one factor per run; three seeds (0, 1, 2);
a W&B tag per phase; pre-register in `RESULTS.md` before launching; every result appended to
`RESULTS.md`; no refactoring beyond the task; stop at each GATE.

## 2. How it relates to PLAN-multitemporal

The two tracks **complement** each other. They have different deliverables: this one a
controlled comparison of embeddings on a fixed benchmark, the other a map product on one
embedding. Neither blocks the other. They touch in the places below.

| Item here | Relation to the map plan |
|---|---|
| Phases 0–1.75 (done): correctness fixes, provenance guard, nodata and normalisation handling | **Foundation.** The map plan runs on this code. Its decision D0 (one product, never mixed) comes straight from Task 1.5.1. |
| Phase 2, Tasks 2.2–2.5 (open): the fixed cross-family comparison and its ablations | **Independent.** Only this track answers "which embedding is better". The map plan uses one product by design. |
| Phase 3 (open): permutation test, pooling × split, set encoder, raw Sentinel baseline, label efficiency | **Independent.** Task 3.4 is the same open question as rows 1–3 of the segmentation ladder: nothing yet shows the embeddings beat raw Sentinel-1/2 under a matched pipeline. The map plan does not answer it either. |
| Phase 4 (open): closing the cross-city gap | **Partly overtaken.** 4.2 (AdaBN) was already tested and lost in July (`src/tta_city_adapt.py`, campaign report). 4.5 (per-city and per-Köppen reporting) was built for the map plan (S1.4: region × Köppen tables, leave-one-region-out, leave-one-Köppen-out). 4.1, 4.3 and 4.4 are untested. The "map production" that Rev B placed in Phase 4 is now the map plan itself. |
| "Out of scope for this chapter": WUDAPT labels, segmentation with polygon supervision, Overture labels | **Taken up by the map plan** (S1.2, S1.3). No longer out of scope for the project, still out of scope for this track. |
| Rev B, B1: Tessera's water gap | **Specific to the cambridge archive** (`tesserav1.1_cambridge`). The map product (`tesserav1.1_dclimate`) embeds water (S1.0), so the gap does not carry over. Still a finding for the benchmark chapter. |
| Rev B/C, B4: truncated patches at UTM-zone boundaries (`merge_multi_crs`) | **Sidestepped, not fixed.** Map-plan label windows live in one zone, and inference blends zones on probabilities (S3.1.1). The trigger for the 22% was never identified; it matters again only if patches are re-extracted. |
| Segmentation ladder rows 4–5 (done) | **Precursor.** They built the city-level segmentation split and the patch-level scoring that led to D1 (segmentation is the main pipeline). |
| Segmentation ladder row 6: auxiliary structural rasters as input channels | **Benchmark only.** D5 keeps AI products out of the map recipe. |
| Segmentation ladder row 7: ensemble across embeddings | **Benchmark only.** The map uses a seed ensemble on one product (D0). |
| WUDAPT harmonisation stages S1–S4 | **Superseded twice:** by the LCZ-Generator QC route (2026-09-08, `docs/wudapt_qc_labels.md`) and by the map plan's label build (S1.2, labels v5). Nothing remains to do here. |
| Tessera v2 (deferred here) | Extraction finished 2026-09-07 (99.2% of So2Sat patches). The teacher–student WUDAPT arms already ran on it (MobileNet-small, culture-10 test κ: baseline 0.639 ± 0.022, E3 0.679 ± 0.019). |

## 3. What was done

Detail and numbers: the section of `RESULTS.md` named in the last column.

| Phase | What | Finding that still matters | `RESULTS.md` |
|---|---|---|---|
| 0 | Embedding scale audit; AlphaEarth dequantisation check | The effective noise ratio differs 10.8× between families (Tessera 0.044, AlphaEarth 0.477, ESD 0.091), so the old comparison flattered Tessera. The coop decoding is correct. | Phase 0 |
| 1 | Correctness fixes (branch `fix/p1-correctness`, merged) | `open_tile` format dispatch; validity masks per family; per-channel normalisation; noise relative to channel std; `PatchItem`; GPU augmentation and patch packing; `--mixup-renorm`. | Phase 1 |
| 1.5 | Resize audit; product identity; provenance | 10 m families are downsampled ~1.03× to 32×32, ESD is upsampled 2.67×, raw Sentinel is not resampled. **Two Tessera v1.1 archives have matched-channel r ≈ 0, yet a linear map recovers R² 0.89**: same information, different basis. Every embedding now has a provenance triple and a comparability guard. | Phase 1.5 |
| 1.75 | Nodata population; crop geometry | The test split has no invalid pixels in any family. Coverage differs per family (Tessera 97.33% of training patches). Latitude is a bounded null: ground sampling distance varies 3.1–3.4% across cities. The `_fully_covered` bug (a UTM rectangle's WGS84 box over-claims up to 10.7% at 78°N) was fixed. | Phase 1.75 |
| 2, Task 2.0 | Common patch manifest v1 (`diagnostics/patch_manifest_v1.parquet`; 341,754 / 23,878 / 23,852) | The two filters are one filter, and it is a water filter. Tessera's whole val/test hole is LCZ 17 (Sydney, Mumbai), and re-extraction cannot fill it. | Phase 2 |
| 2, Task 2.1 | Reproduce the pre-fix baseline | Reproduces within seed noise. | Phase 2 |
| 2, Task 2.1b | Rule out two mechanisms; four more seeds | Augmentation is drawn per sample; tile-name collisions are not on the data path. The shortfall was seed noise. **Reference band: κ 0.6186 ± 0.0079 (seven seeds).** | Phase 2 |
| 2, Task 2.1c | Learning-rate and schedule audit | `opt3` (lr 5e-4, warmup 3) is confirmed. A lower rate does not move the early peak, so the limit is regularisation, not step size. Do not re-tune the schedule. | Phase 2 |
| 2, B4 | Multi-zone mosaic defect, measured | 22.1% of zone-straddling patches come back truncated (168 of 760), all in training, all excluded by the manifest. | Phase 2 |
| – | `--min-native-frac` on the training CLI (2026-09-04) | The one prerequisite Task 2.2 was waiting for. | – |

Segmentation ladder (`docs/so2sat_segmentation_2026-08.md`): rows 4 and 5 ran at `small` and
`medium`, one seed each. After the TTA fix of 2026-10-06 the Tessera U-Net scores patch κ
0.602–0.607 against the Tessera patch classifier's 0.6675 on the same patches; the AlphaEarth
U-Net 0.478 against 0.5455.

## 4. What is open

None of it has started. Each item keeps its pre-registration duty: write the prediction into
`RESULTS.md` before launching.

### Phase 2 — Re-validation (branch `exp/p2-revalidation`)

Common settings: ResNet34 (`--family resnet --preset small`), cultural split, `--normalize
channel --nodata-mode mask`, `--lr 5e-4 --warmup-epochs 3`, three seeds.

- **Task 2.2 — the fixed cross-family comparison,** as a 2×2 per family (Rev B, B2): trained on
  the manifest (arm A) or on native coverage with `--max-invalid-frac 0.25 --min-native-frac
  0.5` (arm B), each scored on the common test set and on the family's native test set.
  - Cross-family claims use the common-test column only.
  - Metrics (B3): macro-F1 first, OA second; built-only (LCZ 1–10) beside the 17-class figures; per-class recall with LCZ 17 flagged.
  - Pre-registered: Tessera moves < 1 point from the Phase 1 fixes; AlphaEarth improves most; the AlphaEarth–Tessera gap closes by 1–6 of its 9 points; LCZ 17 recall is lower on the common test set than on the native one (if it rises, stop).
- **Task 2.3 — factorial of the Phase 1 fixes,** on the manifest, for Tessera and AlphaEarth:
  normalisation {none, channel} × noise σ {0, 0.05} (24 runs). Expect normalisation alone ≈ 0
  and calibrated noise to carry the effect. Then, with normalisation on: a σ sweep {0, 0.025,
  0.05, 0.1, 0.2}; nodata `zero` against `mask` on AlphaEarth (predicted near-null: the test
  split has no invalid pixels); `--resize-mode {bilinear, exact-crop}` (to add).
- **Task 2.4 — model-selection metric:** the best Tessera configuration under `--monitor
  val_f1`, `val_kappa` and `val_acc`, reporting all three metrics for each.
- **Task 2.5 — resolution against representation:** ESD at its native ~12×12 (needs
  `--native-resolution`), with Tessera and AlphaEarth downsampled to 12×12 as controls. If
  Tessera still wins at matched resolution, ESD's deficit is not only resolution.
- **B1 — the water gap as a result:** check the archive documentation for a land mask; a
  coverage figure for one affected held-out city (Sydney or Mumbai), one panel per family; the
  deployment consequence.
- **B5 — threshold sensitivity:** one arm-A Tessera configuration with the tighter per-side
  truncation rule; confirm it is within seed noise.
- **GATE 2:** the decision point for the chapter. If the ranking or the absolute numbers moved,
  the draft conclusions are rewritten before any new modelling.

### Phase 3 — Ablations that define the contribution (branch `exp/p3-ablations`, not created)

- **3.1 Permutation test:** `--permute-pixels` within each patch. If accuracy is unchanged,
  spatial arrangement inside a 320 m patch carries no usable signal.
- **3.2 Pooling × split:** GAP + linear probe against ResNet34, on the cultural and the grid
  split. The grid-split probe is the missing cell.
- **3.3 Set encoder:** a `netvlad` family (K learned prototypes, 16 to 256), to keep the
  mixture of surface types that mean pooling destroys.
- **3.4 Matched Sentinel-1/2 baseline. The most important missing experiment:** without it
  there is no controlled claim that the embeddings help.
  - The patches exist: `{split}/sentinel{1,2}/sen{1,2}_patch_{id}.tif`, S1 8 bands, S2 10 bands, 32×32 at 10 m, same `patch_id`s. Raw Sentinel is the only modality that reaches the model without resampling.
  - Loader: let `build_patch_index` take an extension, a filename prefix and an optional nesting level; register `sentinel1`, `sentinel2`, `sentinel12`.
  - Fair preprocessing, all four reported: z-scoring only; percentile clipping at 0.1 and 1.0; per-band log on S1 bands 5–6; the published So2Sat scaling. S1 bands 5–8 have a genuine heavy tail (skew 560–1138).
  - Runs: the Phase 2 Tessera configuration on `sentinel1`, `sentinel2`, `sentinel12`, plus one fusion arm (Tessera + `sentinel12`) as an upper bound.
- **3.5 Label-efficiency curve:** {1, 2, 5, 10, 25, 50, 100}% of the training set, stratified
  by class, with identical subsample indices for the best embedding and the best Sentinel
  configuration. Likely the strongest figure of the chapter.

### Phase 4 — Closing the cross-city gap (branch `exp/p4-domain`, not created; only after GATE 3)

- **4.1** Per-city standardisation (`--normalize percity`, and mean-only). Untested.
- **4.2** AdaBN at test time. **Already answered:** negative (July campaign, −5 κ pooled).
- **4.3** Domain-adversarial training (`--dann-lambda`) and CORAL. Untested.
- **4.4** Factorised head: surface type, density and height as separate factors. Untested.
- **4.5** Reporting by held-out city and by Köppen zone. **Built** for the map plan; reuse it.

### Deferred in the plans

- **Tessera v2** under the Task 2.2 settings, as a separate table (it compares model
  generations, not architectures). Note from Task 1.5.1: v2's per-pixel L2 norm is effectively
  constant where v1.1's spans 7.9–36.1, so magnitude carries information in v1.1 and none in
  v2. The extraction this was waiting for is done.

### Segmentation ladder (`docs/so2sat_segmentation_2026-08.md`)

- **Rows 1–3, the raw Sentinel-1/2 features baseline** (random forest at 100 m; random forest
  and U-Net on annual composites). The ladder's own gate, "row 4 beats row 3", is still open.
  It is the segmentation form of Task 3.4.
- **Row 6,** auxiliary rasters as input channels: needs the `aux_struct` grid extraction (0 of
  51 cities).
- **Row 7,** the ensemble across embeddings.
- Rows 4–5 have one seed each, and their schedule was borrowed from the patch task.

### For the write-up, whatever else happens

- The basis-rotation result (Task 1.5.1): per-channel statistics and normalisers do not transfer
  between archives that share a version label, and channel-wise interpretation is meaningless.
- The `_fully_covered` trap for anyone cropping projected rasters through geographic bounds.
- The latitude null.
- The validation split has 0.4433% invalid pixels and the test split none, so model selection
  and evaluation sit on slightly different distributions.

## 5. Settle this before resuming

The plans were written for the `/tessera/v1.1` "cambridge" archive, which they call
`tesserav1.1_global`. **That product is no longer used. The project's Tessera is
`tesserav1.1_dclimate`** (author, 2026-11-27; `DECISIONS.md`). Wherever a task above says
Tessera, read `tesserav1.1_dclimate`.

**Naming.** The archive's registry key was renamed to `tesserav1.1_cambridge` on 2026-11-27
(commit `0c1dc3f`), so that "global" no longer reads as the complete global run. The old
name still resolves as an alias, and it is the name used in `RESULTS.md`, the launchers and
the diagnostic reports.

| The plans assume | Now |
|---|---|
| `tesserav1.1_global` (now `tesserav1.1_cambridge`) is the canonical Tessera | No longer used, and every extraction of it was deleted on 2026-10-26. The dClimate product is a different inference run (decision D0), so numbers do not carry over between the two. |
| The Task 2.1 anchor (κ 0.6186 ± 0.0079) and manifest v1 are the baseline for Task 2.2 | Both were measured on the deprecated product. They stand as the record of Phase 2 so far, not as the baseline for new runs. On dClimate the only patch baseline so far is MobileNet-small at 2018, κ 0.6265 ± 0.0027 (three seeds). |
| The benchmark year is 2017 | In the dClimate product 2017 is about 70% valid over the labels, with unflagged gaps; the map plan moved to 2018 for that reason (D8). So2Sat patch folders exist for 2017–2025; 2018 is the one the baseline used. |
| `alpha_earth_coop` is the canonical AlphaEarth | Deprecated. The source tiles are gone; the So2Sat patch extraction `AlphaEarthCoop/2017` is kept, so patch runs still work. New AlphaEarth work reads `aef_mosaic`, whose values are regridded and not comparable to coop; it has no So2Sat extraction yet. |
| Three families | On disk for So2Sat today: `GeoTessera_v1.1_dClimate/2017–2025`, `GeoTessera_v2/2017`, `AlphaEarthCoop/2017`, `EmbeddedSeamless/2017`, `AuxStruct/2017`, and the raw `sentinel1/`, `sentinel2/` patches. OlmoEarth v1.3 is streamable but covered only 18 of 52 cities for 2017 at release. |

So before Task 2.2 can run: choose the year and the other families; rebuild the common
manifest for them on dClimate; and re-run the anchor (the `opt3` ResNet34, three seeds) on
dClimate. Each of those choices goes in `DECISIONS.md`.

The launchers of everything recorded in §3 are in `scripts/benchmark_phase2/`,
`scripts/campaign_2026-07/`, `scripts/paper/`, `scripts/segmentation/` and
`scripts/model_matrix/` (index: `scripts/README.md`). They name the deprecated products, so
they are records to adapt, not commands to re-run.
