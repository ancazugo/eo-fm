# eo-fm — PLAN: global LCZ maps on Tessera v1.1, 2018–2025

**This is the only plan being executed.** It holds what is still to be done and the criteria it
is judged by. Everything else lives in one other place:

| What | Where |
|---|---|
| Where the work stands today, what is running, next steps | `STATUS.md` |
| Decisions D0–D12 and the gate decisions, with alternatives and reasons | `DECISIONS.md` |
| Results | `RESULTS.md`; gate reports in `docs/multitemporal_stage{1,2,3}_gates.md` |
| Stages 1 and 2 as pre-registered (finished), with their outcome tables | `docs/multitemporal_plan_stages1-2.md` |
| Split design (S1.1) | `docs/global_split_design.md` |
| The benchmark track (embedding comparison on So2Sat), paused | `docs/benchmark_backlog.md` |

Written 2026-10-23, revised 2026-11-09 (stage 3 added), cut down to the live part 2026-11-27.
The benchmark track is separate: it keeps its own gates, and nothing here blocks it or waits
for it.

**Deliverable:** a global series of yearly LCZ maps, 2018–2025, with a change layer, on the
**downloaded global Tessera v1.1** (the dClimate run, streamed from source.coop; registry key
`tesserav1.1_dclimate`). It is produced by a **segmentation** model trained on:

- So2Sat LCZ42 (51 cities, imagery 2016–18);
- WUDAPT LCZ-Generator training areas (~1,250 urban areas, mostly labelled 2019–2024, variable quality);
- OSM, planned for a few classes as partial label sets, but not used so far (OSM hold; see "Carried over").

| Stage | Question | State |
|---|---|---|
| **1 — single-epoch model** | How good is one model trained on every label we have, each paired with the year it describes? | done, GATE S1 passed 2026-10-28 |
| **2 — multitemporal** | Does that model give a stable, believable time series, and where does it detect change? | done, GATE S2.5 decided 2026-11-23 |
| **3 — global maps** | Can the series be produced, checked and released for the whole map domain? | S3.0–S3.3 done; **S3.4 running**; S3.5 and S3.6 ahead |

Standing rules:

- one factor per run;
- seeds per arm as stated;
- pre-register before launching;
- every result goes to `RESULTS.md`;
- stop at each GATE.

---

## 0. Decisions this plan rests on (index)

The text below cites these by number. Each has a full entry in `DECISIONS.md`.

| # | In one line |
|---|---|
| D0 | The embedding product is the downloaded global v1.1 (`tesserav1.1_dclimate`) and nothing else, at any stage. |
| D1 | Segmentation is the main pipeline; the patch classifier is baseline, test-A reference and veto teacher. |
| D2 | One pooled model for every year; no per-year models. |
| D3 | A sample is (place, year); each label is paired with the year it describes. |
| D4 | The model gets no year, Köppen, region or lat/lon input. |
| D5 | No AI-generated product is a filter, label or stability mask; such products are comparators only. |
| D6 | OSM is used only as partial label sets, auxiliary targets, and (stage 2) history. |
| D7 | The split design is frozen before any training run. |
| D8 | The series is 2018–2025; wherever older text says 2017, read 2018. |
| D9 | The model is frozen for v1: the R2 3-seed ensemble, T 0.912, 100 m gaussian. |
| D10 | The change layer claims expansion, clearing and water change in patches ≥ 9 ha; change areas come from sample estimates. |
| D11 | The map domain is fixed before the run: v1 = GUPPD urban centres ≥ 1 M people + 5 km, plus the evaluation units. |
| D12 | The S3.5 sample is for evaluation only. |

---

## 1. Already in the repo (do not rebuild)

| Need | Where it lives |
|---|---|
| Streamed reader for the downloaded global v1.1 (per-UTM-zone Zarr → virtual 0.1° cells, lazy, cached) | `src/datasets/zone_zarr.py` (`tesserav1.1_dclimate`); also serves OlmoEarth v1.3 for benchmark comparisons only (D0) |
| Multi-zone patch merge | `src/datasets/tiles.py::merge_multi_crs` (zone-straddling truncation open since benchmark amendment B4, `docs/benchmark_backlog.md`; the map path never uses it, see S1.0.3 and S3.1.1) |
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
| Yearly-map chain for a list of areas (**stage 3 replaces its loop with a manifest, S3.1.3**) | `scripts/multitemporal/run_multitemporal_s24.sh` |
| Map scoring at the label year, paired per-year check, HMM sweep | `src/diagnostics/s24_maps.py`, `src/diagnostics/s24_hmm.py` |
| Change sample: checks, draw, estimate | `src/diagnostics/s25_change.py` |

---

# Stages 1 and 2 — done

Sections S1.0–S1.5 and S2.1–S2.5, their pre-registrations and their outcome tables are in
`docs/multitemporal_plan_stages1-2.md`. Stage 3 takes two things from them and changes neither:

- **The model (GATE S1, D9):** R2 = U-Net small on So2Sat + year-matched WUDAPT, 3-seed
  ensemble, temperature 0.912, mapped at 100 m with `--aggregate gaussian`.
  - Test B mean city κ 0.549 [0.523, 0.573]; test A κ 0.675.
  - On the same units, the patch classifier scores 0.489 (its ensemble) and 0.6265 (seed mean), and the Demuzere 2022 map 0.486 and 0.601.
- **The series (GATE S2.4, GATE S2.5):** a per-cell HMM with `growth` moves, change patches
  ≥ 9 ha, and bar decoding at 3 nats.
  - User's accuracy of change 0.90 [0.75, 0.98] on the 300-site sample (net LCZ change, 15 representative areas), so the change layer is released.
  - Producer's accuracy is about 0.05: the layer is precise and very conservative, which is why change areas are quoted from sample estimates (D10).

27 areas × 8 years were mapped by hand before stage 3 (15 held-out areas and 12 chosen for
known change).

---

# Stage 3 — Global maps, 2018–2025 (added 2026-11-09)

Stage 3 adds no modelling. It takes the frozen model (D9) and the HMM setting from GATE S2.5,
and turns 27 hand-run areas into a product: a defined domain, a run that can be resumed and
audited, a validation of what is actually shipped, and a versioned release.

S3.0, S3.1 and S3.2 can start now. They do not need the S2.5 labels.

**Outcome so far (detail in `docs/multitemporal_stage3_gates.md`).** The section text below is
the pre-registered text, kept as written; where the two differ, this table holds.

| Section | Plan | What happened |
|---|---|---|
| S3.0.1 | freeze record | `release.json` written, and re-frozen with the sidecar basis hash before S3.4 (`57eea4b`). |
| S3.0.2 | built-versus-natural accuracy ≥ 0.90 in every region | 0.94–0.97 in every region: passes. 85% of test-B errors are between similar classes. |
| S3.1.1 | zone seams inside the control scatter on ≥ 5 boundary cities | Cross-zone feather blend built. 5 of 7 cities pass; Stockholm and Shenzhen had no seam from the cut to begin with. The 10 m sidecar still cuts at the boundary. |
| S3.1.2–S3.1.4 | one grid per zone, manifest run, QA layer | Built in `src/global_maps.py` (`freeze`, `domain`, `run`, `smooth`, `status`). |
| S3.1.5 | 2× throughput | 2.0× (masked reads, read-ahead, crop before reprojection). Cost follows the 0.1° cells touched, not km²: 7.2 s per cell on one T4. |
| S3.2 | domain and budget | **Decided 2026-11-23 (D11):** urban centres ≥ 1 M people + 5 km: 786,000 km², 2,126 tiles. No 10 m maps. A 32-component embedding sidecar is written. The tables in S3.2 below still mark the ≥ 100,000 row as proposed; that row is now v1.1. |
| S3.3 | six pilot checks | Pilot: 4,912 of 4,912 tile-years, none failed, 46.8 h. Checks 1, 2, 4 and 5 pass. Check 3 (seams on the real tiles) is 3 of 7 by the letter: the blend is in the product, and the excess comes from mosaicking per-zone grids, which is now a release question (open decision 1). **Accepted 2026-11-26.** |
| S3.4 | the global run | Launched 2026-11-26 on four workers. Progress is in `STATUS.md`. |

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
- Format, host, DOI and licence: open decision 1.
- Update `README.md`, `AGENTS.md` and `RESULTS.md` with the commands and the release record.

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
    budget again. Decide at GATE S3.2. *(Decided 2026-11-23: the sidecar is written, with 32
    components; `<tile>_<year>_emb32.tif`.)*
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
- **Cambridge sidecar filter.** `build_tile_index("tesserav1.1_cambridge")` drops NPY tiles without a `tiff_all` sidecar, which probably explains its 3% coverage of non-So2Sat cities. Fixing it matters for benchmark comparisons only.
- **Label-shift correction per city** (BBSE/EM on predicted priors). Campaign doc open direction #1. Cheap and post-hoc.
- **lczkit / `lcz_labels` morphometric *labels*** (rule-based LCZ from form parameters). Their 2D parameters enter the plan only as auxiliary targets (R6). Rule-based labels need heights, which here would come from tags or AI rasters, so they stay dormant.
- **Demuzere noisy student** (`--pseudo-holdout-km 30` re-run). Benchmark chapter only (D5).

## Open decisions (for the author)

Decisions already taken are in `DECISIONS.md`. Still open:

1. **Release:** format (COG tiles with a STAC index, or Zarr), host, DOI and licence; whether the
   raw probabilities are published; the QA rule for cells with few valid years (< 4 proposed);
   and, from GATE S3.3, whether to ship per-zone tiles only or also a mosaic made from the
   probabilities (mosaicking the per-zone 100 m grids raises the jump at a zone boundary
   1.2–1.5×).
2. **The S3.0.2 threshold** for flagging a region's change layer (built-versus-natural accuracy
   < 0.90 proposed); moot so far, every region passes.

Closed 2026-11-27: the registry key for the cambridge archive is now `tesserav1.1_cambridge`,
with `tesserav1.1_global` kept as an alias (commit `0c1dc3f`, `DECISIONS.md`). Older text and
the gate reports use the old name.

## Budget remaining (rough)

What was spent on stages 1 and 2 is in `docs/multitemporal_plan_stages1-2.md`.

| Phase | Cost |
|---|---|
| S3.4 | v1 domain (≥ 1 M people + 5 km): 17,008 tile-years. The pilot put it at ~26.5 worker-days; on four workers the first day pointed to about 15 days, because the dense evaluation tiles run first. |
| S3.5 | CPU scoring; one labelling session of about 300 sites |
| S3.6 | CPU; storage of a few tens of GB without the 10 m maps |
| v1.1 | all urban centres ≥ 100,000 people + 5 km: ~49 GPU-days on an idle T4; waits for a better GPU |
