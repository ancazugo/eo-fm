# PLAN-multitemporal — stage-2 gate reports

Stage 2 started 2026-10-28 on the user's go after GATE S1 ("commit, apply the seam fix
and then stage 2").

## Seam fix (carried over from GATE S1)

`infer_roi.TileProbSource` now reads each streamed 0.1° cell with a halo of its
neighbours (`--cell-halo-px`, default half a window: 64 px for the U-Net) and keeps
only the cell's own core (`zone_zarr.cell_core_mask`: pixel centres partitioned on the
global 0.1° lattice, so every pixel is predicted by exactly one cell). The clip margin
grows to the halo, so ROI-edge cells get context too.

- Test (`tests/test_zone_zarr.py::test_tile_prob_source_is_seamless_across_cells`): a local
  shift-equivariant model on the synthetic store. At the cell edge the halo run matches
  one pass over the whole grid to 0.010 (interior blend noise 0.017); a cell read alone
  is off by 0.85–0.89.
- Real maps (seam ratio = class-change rate across 0.1° cell edges / across non-edge
  lines; 1 = no seam), all 20 stage-1 maps re-run into `maps/stage1_halo/`:
  - Median 1.086 → 1.077, **max 2.57 → 1.24**, range 0.82–2.57 → 0.88–1.24.
  - Big fixes: **Dar es Salaam 2.57 → 1.02**, Ankara 1.27 → 1.04, Jakarta 1.19/1.14 → 0.97/1.00,
    Nairobi 1.41/1.38 → 1.20/1.09.
  - Maps that were *below* 1 rise to about 1 (Aracaju 0.82 → 0.88, Phoenix 0.88 → 1.03): a
    cell read alone can also be over-smooth at its edge.
  - A few rise slightly: Surabaya 1.04 → 1.24, Munich 1.09/1.12 → 1.19/1.19, Adelaide
    1.05 → 1.13.
- **The residual is not in the embeddings.** On 60 label windows, the L2 jump between
  neighbouring pixels across 0.1° edges vs across control lines has median ratio 0.994
  (IQR 0.95–1.07). The store has no embedding-level cell seam, so the ~8% median excess
  left in the maps comes from the output path (each cell's probabilities are
  sum-reprojected onto the output grid separately). **To check before the S2.4 yearly
  maps.**

## S2.1 — OSM-history stability rule

**Data.** The OSM full-history planet (`history-261019.osm.pbf`, 153 GB) was cut to the
label footprints + 1.5 km: planet → union of extents (19.8 GB) → 24 regional files →
1,105 cluster extracts (`osmium extract --with-history`, 1.5 h). It was then frozen
into 9,945 yearly snapshots at 1 January 2017–2025 (46 GB). From the 2017 and 2025
snapshots, the buildings, water, park/cemetery/aerodrome/industrial land use and
heritage areas were exported with ids and the tags the rules read
(`osm_history.py features`).

**Rule.** `lcz_labels/change_mask.py::osm_stability`, thresholds in
`ChangeMaskParams`. It was rewritten from the Google-Temporal design (D5). Google
Temporal is kept only as the S2.5 comparator. The rules, as planned:

| Rule | Implementation |
|---|---|
| R1 water | LCZ G units only. Water ≥ 0.8 of the unit in both 2017 and 2025, IoU ≥ 0.9 between the two years' water. Excluded: reservoirs with `start_date` ≥ 2015, intermittent, seasonal and tidal water. Valid 2017–2025, erode 2 px. |
| R2 old fabric | Built classes 1–10 only. 2017 building area ≥ 0.95 × the 2025 area, or 0.90 when boosted by a heritage tag or area or `start_date` < 2000. No building id deleted, and ≥ 5 buildings in 2017. |
| R3 large land use | The 2025 park/cemetery/aerodrome/industrial polygon holding most of the unit is ≥ 10 ha and covers ≥ 0.8 of it. The same OSM id existed in 2017 with geometry IoU ≥ 0.9. No building added or deleted in the unit. |
| R4 abstain | In the ~1 km cell around the unit, the 2017 building count < 0.8 × the 2025 count. Blocks R2/R3. R1 is not building-based and is not affected. |
| Height guard | R2/R3 on classes 1–6 without unchanged `building:levels`/`height` tags (≥ 50% of the area) or a heritage tag get label year ± 3 only. |

Unit tests: `lcz_labels/tests/test_change_mask.py`, 22 synthetic histories. They
include a mapped-late building, a deleted building, a new reservoir, intermittent and
tidal water, R4 abstaining, a grown park and the height guard.

**Readout** (`diagnostics/multitemporal_s21/report.md`, all 566,682 label units):

- **The rule extends 7.6% of units** (43,025 units: R2 27,743, R1 12,307, R3 2,975). R4
  abstains on 40%, and for 52% there is no evidence either way.
  - Built units: R2 fires on 9.7% (So2Sat) and 7.0% (WUDAPT).
  - Water: R1 fires on 14.8% (So2Sat) and 38.5% (WUDAPT). So2Sat G patches are mostly
    sea, which OSM maps only as a coastline line, so R1 cannot fire there.
  - Natural classes A–F: only R3 can fire (0.6–0.7%). OSM cannot prove that a
    vegetated area stayed vegetated.
- **R4 is the main limit, as expected.**
  - It abstains on 33–52% of the labelled area in every region.
  - R2 is strongest in America-North (10.8% of area), Asia-South (6.4%) and Europe
    (5.6%), and ≤ 1.5% in Africa, America-South, Asia-East and Asia-Southeast.
  - Propagated area beyond the source years: ~4,500–5,500 km² per year, 2019–2025.
- **Height guard:** 38.8% of R2/R3 units are limited to label year ± 3.
- **R2 ratio sweep** (built units passing): 0.90 → 29,478; 0.95 → 27,743; 1.00 → 16,192.
  R2 is not very sensitive between 0.90 and 0.95.
- **Revisit pairs** (S1.1, val/test AOIs, different label years) **cannot measure rule
  precision**:
  - Pairs the rule does not extend already agree 0.896, against 0.71 same-year
    inter-annotator agreement. About half are the same polygon re-submitted
    (overlap ≥ 0.99, agreement 0.93).
  - R1 pairs agree 1.000 (383) and R3 pairs 0.904 (73).
  - R2 pairs agree 0.799 (249). 70% of the R2 disagreements are neighbouring built
    classes (8↔10, 7→8, 6↔2/3, 9→6), i.e. annotator noise rather than change. One
    rural AOI near Bari (`rural:18_40`) holds 44 pairs at 0.52; without it, R2 pairs
    agree ~0.86.
- **Manual check sample:** `diagnostics/multitemporal_s21/manual_sample.{csv,kml}`.
  - 294 sites, rule × region strata, ≥ 10 per stratum where units exist. That is
    30 strata × 10, hence more than the ~200 planned.
  - Label each in Google Earth historical imagery, 2017 against 2024, as
    `unchanged` / `changed` / `cant_tell`.
  - `python src/diagnostics/s21_report.py --precision <labelled csv>` adds precision
    with Wilson CIs.
  - Targets: R1 ≥ 0.95, R2/R3 ≥ 0.90.

**GATE S2.1 — open.** Rule precision needs the manual check (a person, not code). The
plan also suggests running it in one session with the S2.5 change sample. Until the
check is done, the extended years are used only for **measurement** (S2.2 drift on
stable sites), not for training (S2.3).

**Download for the extended years.** `extract_label_windows.py plan-extend` plans tight
windows around just the extended units, for each extra year 2018–2025:
28,411 window-years, **0.51 TB**, fetched with `fetch --manifest windows_extend.parquet`.
Re-fetching the stage-1 windows whole would have cost 9.6 TB.

## S2.2 — Embedding drift and flip rate (measured)

`src/diagnostics/s22_drift.py`, `diagnostics/multitemporal_s22/report.md`.

**Sample.**
- 3,310 stable units: R1/R2/R3, valid 2018–2025, every year on disk; up to 400 per
  region; 32 pixels each, the same lattice pixels every year.
- The reference year is **2018**, the first year the windows hold (2017 is gappy in
  this product). The plan says 2017.
- The stage-1 map model (R2, 3-seed ensemble) was run on a 96 px crop per unit-year,
  taking the unit's majority class.

**Drift.**
- Median cosine distance to the same pixel in 2018 grows steadily:
  0.049 (2019) → 0.061 (2021) → 0.074 (2022) → 0.075 (2025).
- Matched-channel r falls 0.875 → 0.787.
- The L2 norm is flat (13.9–14.3), so this is direction drift, not magnitude drift.
- **The 2021→2022 step is real but modest:** the mean channel shift jumps
  0.053 → 0.095 in 2022 and settles at 0.06–0.07 after, the Sentinel-1B signature.
- Regions differ little. Oceania and Europe drift earliest; Africa, Asia-East and
  Asia-South end highest (≈ 0.09).

**Flip rate** (stable sites, consecutive years, held-out fold, no mitigation):
- 0.058–0.089 per year pair; 2021→22 is 0.075.
- **20% of stable units change class at least once over 2018–2025.** This is the
  spurious change the HMM (S2.4) and the temporal rungs (S2.3) must remove.
- Accuracy against the label is flat across years (0.82–0.84 held-out), so drift moves
  predictions between similar classes rather than degrading them. It is worst in
  Asia-South (0.58–0.63).

**Mitigations** (fitted on half the AOIs, scored on the other half):

| | mean held-out flip rate | any change 2018–25 | held-out accuracy (2019–25) |
|---|---|---|---|
| none | 0.074 | 0.204 | 0.830 |
| per-year channel normalisation | 0.071 | 0.202 | 0.828 |
| per-year affine alignment onto 2018 | **0.063** | **0.163** | 0.815 |

- **Channel normalisation does nothing: drop it.**
- **The affine alignment cuts flips by 15% but costs about 1.5 points of accuracy on
  stable sites**, up to −2.9 in 2021. The model was trained on all label years, so
  pulling every year onto 2018 moves inputs off its training distribution. This is
  likely more than the ≤ 0.01 test-B κ that open decision 7 allows, so it is not
  adopted. The temporal training rungs (S2.3 R4/R4b) attack the same drift from the
  model side instead.

## S2.3 — Temporal training rungs (running since 2026-10-29)

The user decided to start S2.3 while the S2.1 manual check is pending. The rules run
with the thresholds above: R1, R3, and R2 at 0.95.

**Data.**
- `src/build_extended_labels.py` copies each extended *training* unit's stage-1 label
  pixels onto its `ext_*` window in every extra valid year:
  - a pure pixel copy on the shared zone lattice;
  - weights, veto and sets unchanged;
  - R1 eroded 2 px;
  - every labelled pixel under the footprint, whichever polygon it came from.
- Result: 35,261 units, 17,747 windows, 225 M px. 89.8% of unit-years got pixels.
  - So2Sat units all get pixels.
  - WUDAPT R1 22%, R2 55% and R3 51% are empty, because stage-1 v5 left those areas
    unlabelled (consensus conflict, the set gate, or WUDAPT not admitted inside a
    non-sparse So2Sat city). Nothing is invented for them.
- `datasets/multisource_seg.py build-index-ext` → `label_index_ext`:
  - 38,183 train windows = the 20,436 stage-1 ones + 17,747 `ext_`;
  - val/test linked from the stage-1 index, so scoring is identical;
  - stage-1 class frequencies;
  - AOI sizes from the stage-1 windows only.
- Each anchor carries `w` = 1/(year-windows of its pid), and the sampler draws ∝ `w`. A
  unit keeps its stage-1 sampling mass, spread uniformly over its valid years
  (`test_sampler_anchor_weights_spread_a_unit_over_its_years`).
- **R4b** (`--consistency-lambda 0.3`):
  - Each crop of a multi-year pid (24,411 pids) also reads the same lattice crop in
    another of its years. On real crops, the median cosine distance is 0.055 aligned
    vs 0.181 when shifted by 8 px.
  - Symmetric KL between the two predictions on the stable unit's pixels, label-free in
    the second year.
  - *Deviation:* the plan says "stable pixels with no label in the drawn year". In this
    construction every stable unit pixel is labelled in all its valid years, so the term
    is applied to the stable pixels themselves. λ 0.3 is unswept.

**Runs** (`run_multitemporal_s23.sh`, tmux `s23_chain`):
- `s23-r4-unet-small-s{0,1,2}` and `s23-r4b-unet-small-s{0,1,2}`, with the R2 recipe
  otherwise;
- their 3-seed ensembles `s23-{r4,r4b}-ens3`;
- the stable-site flip rate of R2 / R4 / R4b on the **same OSM-stable val/test units**
  (5,357 exist, ≤ 400 per region sampled). Training never sees them in other years.

Report: `src/diagnostics/s23_report.py` → `diagnostics/multitemporal_s23/report.md`.
**Keep rule:** as stage 1 (test A, test B) and judged on the flip rate; a rung may be
kept for temporal stability at equal accuracy.

## GATE S2.1 — manual check result (2026-10-31)

The user labelled all 294 sites (`diagnostics/multitemporal_s21/manual_sample_labelled.csv`):
273 unchanged, 21 changed, 0 can't tell. Image pairs were mostly 2016–17 against 2025–26,
which is stricter than the 2017/2024 asked for.

*Incident:* `s21_report.py --precision` regenerated `manual_sample.csv` before reading it
and wiped the labelled sheet. The verdicts were rebuilt exactly from the session log:
- the 21 changed sites with their dates and notes, and the per-rule counts, had been
  printed, and they match;
- the imagery dates of 268 unchanged rows are lost.

The report now never overwrites a sheet that holds verdicts.

| rule | n | precision | Wilson 95% CI | target |
|---|---|---|---|---|
| R1 water | 100 | 0.930 | 0.863–0.966 | ≥ 0.95: **missed** |
| R2 old fabric | 100 | 0.930 | 0.863–0.966 | ≥ 0.90: met |
| R3 large land use | 94 | 0.926 | 0.854–0.963 | ≥ 0.90: met |

Where the failures are:

- **R3:** all 7 are `industrial`, where buildings were added or demolished but OSM was not
  updated (49/56 = 0.875). Park, cemetery and aerodrome: 38/38 = 1.00.
- **R2:** 5 of 7 are LCZ 9 sparsely built (11/14) or 10 heavy industry (5/7), where OSM
  building completeness is weakest. Without LCZ 9/10: 77/79 = 0.975.
- **R1:** water-level dynamics (drained, filled, reclaimed). OSM keeps the polygon, so the
  OSM inputs cannot separate them: failing sites have cover ≈ 1.0 and IoU 1.0, and
  stricter thresholds stay at 0.93–0.94.
  - The plan's optional **embedding veto** does separate them. It vetoes a site whose
    max-over-years median cosine distance to its label-year embedding exceeds the p95 of
    800 *other* R1 units (0.302).
  - It vetoes 5% of R1 units, catches 4 of the 7 failures, and gives precision
    **0.968** (n = 94).

These three tightenings are chosen on the check itself (the veto threshold is not), so
their precisions are optimistic. Together they keep ~36,700 of the 43,025 extended units
(85%):
- R2 loses 14% (3,986 units);
- R3 loses 59% (1,745 units);
- R1 loses ~5%.

**Proposed decision (the user's):** R1 + embedding veto at p95, R2 for LCZ 1–8 at ratio
0.95, R3 for park/cemetery/aerodrome only.

## S2.3 — readout (rules as run: before the GATE S2.1 tightening)

`diagnostics/multitemporal_s23/report.md`. Flip rates are on 2,236 OSM-stable val/test
units (≤ 400 per region), none of them trained on in other years.

| | test B city κ | test A κ | ensemble test B / A | flip rate | any change 2018–25 | stable-site acc |
|---|---|---|---|---|---|---|
| R2 | 0.530 ± 0.007 | 0.654 ± 0.018 | 0.549 / 0.675 | 0.100 | 25.6% | 0.738 |
| R4 | 0.536 ± 0.006 | 0.647 ± 0.028 | 0.559 / 0.666 | 0.096 | 24.9% | 0.734 |
| R4b (λ 0.3) | 0.527 ± 0.017 | 0.587 ± 0.022 | 0.559 / 0.616 | 0.077 | 20.4% | 0.729 |

- **R4:** equal accuracy, within seed noise (test B +0.006, test A −0.007), and 4% fewer
  flips. Marginal, but keepable under "temporal stability at equal accuracy".
- **R4b at λ 0.3: not kept.** It removes 24% of the flips, but test A drops 0.067.
  - The consistency term has no So2Sat-specific target, yet So2Sat units are 76% of the
    pairs (26,842 of 35,261 extended units). It likely pulls predictions toward a
    temporal mean that suits WUDAPT but not the So2Sat test cities.
  - A smaller λ is the obvious next step.

## GATE S2.1 — decided (user, 2026-10-31): tightened rules

Decision: R1 + embedding veto at p95, R2 on LCZ 1–8 (`r2_classes`), R3 for
park/cemetery/aerodrome only (`r3_kinds`); R2 ratio stays at 0.95. Applied as follows:

- `labels/stability_v2.parquet`: R2 23,757 units (from 27,743) and R3 1,236 (from 2,975).
- `src/stability_veto.py` sets the p95 threshold over all R1 units at 0.280 and vetoes 615
  of 12,307 (5.0%; rule `R1x`, source years only).
- 6.6% of all units are now extended.

Rebuilt from that table: `labels_ext_v2` (30,360 training units, 188.5 M px, 14,833
windows; no new download) → `label_index_ext_v2`.

**S2.3 round 2** (`run_multitemporal_s23v2.sh`, tmux `s23v2_chain2`, started 15:43):
- R4 v2, and R4b v2 at λ 0.1 and 0.03, 3 seeds each;
- their ensembles;
- the flip rate on the same stable val/test units as round 1.

The report (`s23_report.py`) shows rounds 1 and 2 together.

## S2.3 — round 2 readout (2026-11-01)

`diagnostics/multitemporal_s23/report.md`. Flip rates are on the same 2,236 OSM-stable
val/test units as round 1. These are 3-seed ensembles (the map model) against R2:

| rung | test B city κ | test A κ | flip rate | any change 2018–25 | stable-site acc |
|---|---|---|---|---|---|
| R2 | 0.549 | 0.675 | 0.100 | 25.6% | 0.738 |
| R4 v2 | **0.566** (+0.018) | 0.666 (−0.009) | 0.110 (+10%) | 26.3% | 0.736 |
| R4b v2 λ 0.1 | **0.563** (+0.015) | 0.662 (−0.013) | **0.089** (−11%) | **22.2%** (−13%) | 0.719 (−0.019) |
| R4b v2 λ 0.03 | 0.550 (+0.002) | 0.662 (−0.013) | 0.090 (−11%) | 23.3% | 0.739 |
| R4b v1 λ 0.3 | 0.559 | 0.616 (−0.059) | 0.077 (−24%) | 20.4% | 0.729 |

The seed means tell the same story:
- test B: R4 v2 0.542 ± 0.005 and R4b v2 λ 0.1 0.538 ± 0.005, against 0.530 ± 0.007;
- test A: 0.632 ± 0.029 and 0.633 ± 0.020, against 0.654 ± 0.018, within the wide test-A spread;
- R4b v2 λ 0.03: test B 0.517 ± 0.010, *below* R2.

**Readout.**
- **The tightened labels help test B.** R4 goes from +0.006 (round 1) to +0.012 (seed
  mean) / +0.018 (ensemble).
- **Year jitter alone does not make the model temporally stable:** R4 v2 flips 10% *more*
  than R2.
- **Only the consistency term reduces flips.** The trade-off in λ is monotone, and λ 0.1
  is the knee:
  - it keeps the test-B gain;
  - it costs test A ~0.013 (within noise);
  - it removes 11% of the flips and 13% of the units that ever change;
  - but stable-site accuracy drops 0.019 (predictions held constant, sometimes constantly
    wrong).
- **No rung is a clear win on every criterion.**

**Recommendation:**
- R4b v2 λ 0.1 is the candidate yearly-map model under "kept for temporal stability at
  equal accuracy". Test B is up, and test A is within noise.
- Its 11% flip reduction is small next to the 20%+ of stable units that still change.
  The S2.4 HMM is the main remedy.
- So take R2 and R4b v2 λ 0.1 both into S2.4 and decide on HMM-smoothed series.

## S2.4 — seam fix, round 2 (2026-11-01)

The half-window halo left a residual (median ratio 1.077). Its cause: each cell ran its
own sliding-window grid, so a pixel at a cell edge was blended from different windows on
either side. The fix:
- the windows sit on the zone lattice (`_aligned_starts`);
- the halo is one full window (128 px, about +20% compute), so every window touching a
  core is available in both cells;
- the per-class Gaussian pooling runs before the cut to the core (`core_volume`).

The test `test_tile_prob_source_is_seamless_across_cells` now demands exactness: at the
cell edge, every core pixel equals one pass over the whole grid to < 1e-5. A cell read
alone is off by > 0.5.

| Munich 2024, same 16-cell block | seam ratio (written 10 m map) |
|---|---|
| no halo | 1.078 |
| half-window halo | 1.049 |
| **aligned windows, one-window halo** | **1.000** |

What remains in whole maps:
- **UTM-zone boundaries:** 12°E in Munich at 2.03. Each zone's cells are predicted on
  their own lattice and then reprojected, so the boundary keeps a seam. A cross-zone
  merge would be needed; it is not done.
- **A small excess on some other 0.1° lines** (within-zone median 1.10 Munich, 1.17
  Surabaya), but mostly inside the scatter of the control lines (p10–p90 0.77–1.32 /
  0.22–1.37; 3/14 and 1/6 lines above p90).
  - Neither the embeddings show a cause (adjacent-pixel jump 0.97 / 1.06; mean signed
    offset 0.9 / 1.1 vs control) nor the output path (the block above).

## S2.4 — HMM sweep on label units (2026-11-01)

`src/diagnostics/s24_hmm.py` scores the HMM on unit series 2018–2025, without maps. It
uses the calibrated 3-seed ensembles (R2 T 0.912, R4b v2 λ 0.1 T 0.776) and three
reference sets:
- **stable:** OSM-stable val/test units; any change there is spurious.
- **revisit:** 1,118 changed and 1,996 unchanged WUDAPT label pairs.
- **verified:** the 21 changed and 273 unchanged sites from the user's S2.1 imagery check.

Full table: `diagnostics/multitemporal_s24/report.md`.

| model | moves | stay | stable sites ever changing | stable acc | verified changed: path moves | verified unchanged: path moves |
|---|---|---|---|---|---|---|
| R2 | raw argmax | – | 0.252 | 0.738 | 9/21 | 29/273 |
| R2 | plan | 0.5 | 0.019 | 0.737 | 3/21 | 3/273 |
| R2 | clearing | 0.5 | 0.013 | 0.737 | 4/21 | 2/273 |
| R4b | raw argmax | – | 0.215 | 0.721 | 10/21 | 19/273 |
| R4b | plan | 0.5 | 0.015 | 0.725 | 2/21 | 1/273 |
| **R4b** | **clearing** | **0.5** | **0.012** | **0.726** | **4/21** | **0/273** |
| R4b | plan | 0.95 (plan range) | 0.005 | 0.727 | 0/21 | 0/273 |

Findings:
- **The plan's stay range (0.95–0.99) removes all change.** Even verified change leaves
  0/21 sites moving. The sweep was extended down to stay 0.3.
- **The revisit pairs cannot rank settings.** Even raw argmax moves on 24% of changed
  pairs against 17.5% of unchanged ones. Their label differences are mostly annotator
  disagreement, not change on the ground.
- **Most "changed" verified sites do not change LCZ class.** About 15 of the 21 are
  partial changes: part of a lake drained, or some new buildings. Roughly 6 are
  class-level changes, and 3 of those are demolitions to bare ground (s21-189, -205,
  -236). The plan gives built → natural near zero, so the HMM erased them.
- **`clearing` adds built → E/F (demolition) as a plausible move.** It raises verified
  recall at equal or lower false change, and it lowers the stable-site change rate.
- **Bug fixed: LCZ 1 had no plausible move, so its off-diagonal mass was spread evenly.**
  That let paths launder implausible moves through it (8 → 1 → F). Off-diagonal mass is
  now shared per plausible move, with the remainder on the diagonal.
- **The HMM is a consistency smoother, not a change detector.** Smoothing cuts spurious
  change about 20× (stable units ever changing 0.215 → 0.012), at equal accuracy. It keeps
  only strong, sustained changes (4/21; for example s21-008 drained lake G → D,
  s21-082 filled G). Weak shifts confined to the last 1–2 years are lost.
- **After smoothing, R4b's flip advantage over R2 is gone.** R4b keeps its edge on
  verified sites (0/273 false vs 2/273), but its stable-unit accuracy is 1.1 points lower.
  The maps run both.

Choice for the GATE S2.4 maps: **clearing, stay 0.5**, for both models. The maps keep the
yearly probabilities, so `temporal_maps.py` can re-decode any stay in seconds per AOI.
Only the model choice costs GPU time. Runtime from the stage-1 maps is about 11 min per
AOI-year, so about 22 h per model for 15 AOIs × 8 years. Both models run concurrently.

## GATE S2.4 — yearly maps 2018–2025, raw vs HMM (2026-11-03)

Maps: 15 AOIs × 8 years × 2 models (R2, R4b v2 λ 0.1), with calibrated 3-seed ensembles,
100 m and gaussian aggregation. The HMM uses clearing moves and stay 0.5. All 240
AOI-years are present with rc=0.
- Dortmund 2024 (both models) and Dortmund 2025 (R2) first failed on store HTTP timeouts.
  The run script logged them as rc=0 because the `rc=$?` capture was wrong.
- Fixed: the run script now captures rc correctly and retries 3 times. The three maps
  were re-run.

Scorer: `src/diagnostics/s24_maps.py`. Full report:
`diagnostics/multitemporal_s24/maps_report.md`, with CSVs alongside.
- Units are So2Sat test-A patches for the culture-10 subset (label 2017, scored on the
  2018 map) and WUDAPT test-B polygons (scored at clip(label year, 2018, 2025)).
- A unit's class is the mode of the 100 m cells under it.

**Kappa at the label year, mean over AOIs:**

| group | R2 raw | R2 HMM | R4b raw | R4b HMM |
|---|---|---|---|---|
| culture-10 (test A, 5 AOIs) | 0.658 | **0.674** | 0.643 | 0.667 |
| test B (10 AOIs) | 0.517 | **0.524** | 0.516 | 0.522 |

- The HMM helps 12 of 15 AOIs for R2, and 10 of 15 for R4b (1 tie).
- It hurts mainly where raw kappa is already low: Mumbai (R2 −0.05), Phoenix and Río
  Piedras (both models), Ardakan (R4b). There it carries a wrong but confident majority
  class through all 8 years.
- Munich R4b also drops slightly (−0.012).

**Mean AOI kappa per map year, all units (labels fixed):**

| | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| culture-10 R2 raw | 0.658 | 0.589 | 0.647 | 0.663 | 0.633 | 0.588 | 0.633 | 0.647 |
| culture-10 R2 HMM | 0.674 | 0.674 | 0.674 | 0.674 | 0.670 | 0.668 | 0.665 | 0.665 |
| culture-10 R4b raw | 0.643 | 0.590 | 0.655 | 0.642 | 0.624 | 0.586 | 0.621 | 0.636 |
| culture-10 R4b HMM | 0.667 | 0.667 | 0.667 | 0.666 | 0.664 | 0.659 | 0.655 | 0.655 |
| test B R2 raw | 0.510 | 0.516 | 0.500 | 0.516 | 0.505 | 0.499 | 0.489 | 0.489 |
| test B R2 HMM | 0.524 | 0.524 | 0.525 | 0.525 | 0.523 | 0.522 | 0.521 | 0.522 |

- **Raw maps fail the plan's per-year target**, which is no year more than about 0.03
  below the label year. Culture-10 drops about 0.07 in 2019 and in 2023 for both models.
  These are model-side bad years, the same on both rungs.
- **The HMM maps pass:** the worst year is −0.009 (R2) and −0.012 (R4b).
- **Caveat:** the S2.1-stable-only curve in the report cannot be used. Its unit set
  changes every year, with n from 0 to 900. For example, Nairobi has 0 stable units after
  2018 and Jakarta has 9–10. Its swings are composition effects, not accuracy.

**Temporal consistency, share of 100 m cells ever changing 2018–2025:**
- Raw: 9–81%, median 44%.
- HMM: 0.1–5.0%, median 0.8% (R2) and 0.7% (R4b).
- The mean year-to-year flip rate falls 0.02–0.42 → 0.0001–0.007.
- Highest HMM change: Nairobi R2 5.0%, Santiago 3.9%, Phoenix 2.9%, Ankara 2.2–2.9%,
  Suzhou 2.7–2.9%. These are plausibly growing peripheries.
- Lowest: Munich and Río Piedras about 0.1%, Ardakan 0.2%. Dar es Salaam is 0.6% (R4b)
  and 1.2% (R2), which is low for a fast-growing city. The HMM is conservative, as the
  verified-site sweep found (4 of 21 changes kept).

**Stay sensitivity** (median AOI share of cells ever changing, 1/9 subsample, re-decoded
from the saved probabilities):

| moves | stay | R2 | R4b |
|---|---|---|---|
| raw | – | 0.438 | 0.441 |
| clearing | 0.3 | 0.031 | 0.025 |
| **clearing** | **0.5** | **0.011** | **0.007** |
| clearing | 0.7 | 0.004 | 0.004 |
| clearing | 0.9 | 0.001 | 0.001 |
| plan | 0.5 | 0.015 | 0.008 |

- The curve is smooth, with no cliff. Each step of 0.2 in stay changes the share of cells
  ever changing by about 2.5–3×.
- `clearing` changes less than `plan` at equal stay. The extra plausible moves absorb mass
  that plan sends on built → built detours.

**Runtime per AOI-year** (both models concurrently on one GPU, streaming from source.coop):
- Median 12.8 min, mean 17 min. About 34 h per model for 120 maps, run in parallel.
- It scales with area: Nairobi and Río Piedras 3.7 min, Suzhou 32 min, Mumbai 31 min.
- The time is mostly I/O-bound streaming.

**R2 vs R4b after smoothing:**
- They are indistinguishable on these maps: label-year kappa differs by +0.007 (culture-10)
  and +0.002 (test B), both in favour of R2, and the cell-change medians are 1.1% vs 0.7%.
- R4b's remaining edges are verified unchanged sites (0/273 vs 2/273 false moves) and
  slightly lower cell churn.
- R2's edges are the higher kappa, stable-unit accuracy in the sweep (+1.1 points), and
  no extra training term.
- **Recommendation: R2 + HMM (clearing, stay 0.5).** The consistency loss in R4b buys
  nothing that the HMM does not already deliver, and it costs accuracy.

**Open for the user at the gate:**
1. Model: R2 (recommended) or R4b.
2. Stay: 0.5. Go lower (0.3) if Dar es Salaam-type growth should show, at about 3× the
   spurious change.
3. Whether to replace the unusable stable-unit curve with a paired check: units stable in
   both the label year and year y, scored on both maps. This is a scorer change only and
   needs no GPU.

## GATE S2.4 — decided (user, 2026-11-03)

- **Model: R2** (`s14-r2-ens3-calib`, T 0.912). R4b's consistency term is not carried
  forward.
- **HMM: clearing moves, stay 0.5.** It is re-decodable from the saved `_probs.tif` if S2.5
  argues for a lower stay.
- **Per-year accuracy check:** the S2.1-stable-only curve is replaced by the paired check
  in `s24_maps.py` (`maps_paired.csv`), which uses the same units on both maps.

**Paired per-year check result** (`maps_paired.csv`): units S2.1 marks stable in both their
evaluation year and year y, pooled per group. The table shows Δκ = κ(year-y map) −
κ(evaluation-year map) on the same units. The target is Δκ ≥ −0.03.

| | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| culture-10 R2 raw | −0.053 | −0.017 | −0.025 | −0.012 | −0.049 | −0.028 | −0.019 |
| culture-10 R4b raw | −0.086 | −0.059 | −0.040 | −0.079 | −0.112 | −0.129 | −0.119 |
| test B R2 raw | −0.002 | −0.000 | −0.001 | −0.011 | −0.011 | −0.003 | +0.008 |
| test B R4b raw | +0.002 | +0.000 | −0.003 | −0.007 | −0.009 | −0.006 | −0.034 |
| R2 / R4b HMM (both groups) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

- **Sample size.** Culture-10 has n = 1,452 units in 2019–21 and 938 in 2022–25, mostly
  Munich and Mumbai. Nairobi has no stable units after 2018. Test B has n = 205–1,908
  across 9–10 AOIs.
- **Raw R2 fails the target only in culture-10, in 2019 and 2023.** These are the same
  bad years as on all units. On test B, raw R2 passes in every year.
- **Raw R4b drifts more than R2 on stable units:** −0.13 by 2024 in culture-10. This
  supports the R2 choice.
- **The HMM passes trivially.** No stable unit changes class along its path, so Δκ = 0.
  This shows the HMM does not degrade stable ground. It says nothing about whether the
  HMM detects real change; that is S2.5's change sample.

## S2.4 — conservative change (user, 2026-11-03)

**What prompted it.** Looking at 2018 vs 2025 maps, the user saw classes change where the
ground had not, for example in Munich.
- Most of what they saw was the **raw** per-year maps. Before this change, the PNGs and the
  plain `<city>_<year>.tif` / `_10m.tif` files were the independent per-year predictions:
  8–45% of cells differ between 2018 and 2025, and 8.3% in Munich.
- The smoothed maps still kept change caused by drift. The S2.2 drift is gradual, so the
  HMM reads it as lasting change. Two kinds remained:
  - similar built classes, e.g. Nairobi, where 41% of the remaining change was 7 → 3;
  - natural ↔ natural swaps, e.g. Santiago, where they were 81% of the remaining change.

**Decided setting** (default in `temporal_maps.py` and `run_multitemporal_s24.sh`):
- **Stay 0.8.**
- **`conservative` moves** (`utils.lcz_temporal.MOVES`): the clearing set, minus natural ↔
  natural swaps (water kept), minus every move between classes ≥ 0.67 similar on the
  Bechtel matrix (water exempt). This removes 7 → 3, 6 → 5, 3 → 2, B → F, D → F and similar
  moves. Those moves now get only the small residual (eps) probability: possible on
  overwhelming evidence, never favoured.
- **Change patches < 9 ha revert.** These are 8-connected cells whose path changes; each
  reverts to its best constant class, argmax Σ_t log p_t.

**File layout** (`maps/stage2/<model>/`):
- **Per-year model output:** `<city>_<year>_raw*` (`.tif`, `.png`, `_probs`, `_conf`,
  `_10m`). The 1,680 existing files were renamed; the mapping is in
  `/maps/acz25/logs/multitemporal/rename_raw_2026-11-03.tsv`.
- **The product:** `<city>_<year>_hmm.tif` and `.png`.
- **Change:** `<city>_change_hmm.tif` (number of changes) and `.png` (changed cells,
  coloured by their 2025 class).
- **R2 only, 10 m:** `<city>_<year>_hmm_10m.tif` and `.png`. Each 10 m pixel takes its most
  frequent raw 10 m class within each segment of its 100 m cell's smoothed path, so it
  changes only where and when its cell does.

**Results, R2** (`maps_report.md`, `report.md`, `hmm_sweep.csv`):

| | raw | previous (clearing, stay 0.5) | conservative |
|---|---|---|---|
| label-year κ, culture-10 / test B (mean over AOIs) | 0.658 / 0.517 | 0.674 / 0.524 | **0.673 / 0.524** |
| worst year vs label year, culture-10 (all units) | −0.070 | −0.009 | **−0.002** |
| cells ever changing 2018–25, median over AOIs (100 m) | 44% | 1.0% | **0.16%** |
| stable label units ever changing | 25.2% | 1.3% | **0.7%** |
| verified sites: changed kept / unchanged moved | 9/21, 29/273 | 4/21, 2/273 | **3/21, 0/273** |

- **Cells ever changing, per area:**
  - Phoenix 1.3%, Suzhou 1.1%, Jakarta 0.5%, Nairobi 0.4%, the rest ≤ 0.23%. The largest
    are the fastest-growing peripheries.
  - Munich 0.01%; Río Piedras: none.
- **The 10 m product** changes on the same share of pixels as its 100 m map, to within 0.03
  percentage points. Raw 10 m: 15–82%.
- **Paired per-year check:** Δκ = 0 in every year.
- **R4b** gives the same picture (κ 0.665 / 0.523), and R2 stays the model.

**What this gives up.** Changes between similar classes (densification such as 6 → 5, or
3 → 2) and vegetation-only changes are almost never mapped. The change layer is urban
expansion, demolition and water. The verified sites lose one detected change (4 → 3 of 21),
and most of those 21 are partial changes anyway. The S2.5 change sample measures what this
misses.

**Runtime:** smoothing is CPU-only, about 0.5–3 min per AOI for 8 years (100 m), plus the
10 m step.

## S2.4 — growth allowed (user, 2026-11-03, second map check)

**What prompted it.** With the conservative setting the user found the maps too strict:
some cities barely changed. The 0.67 similarity gate was the cause in growing cities. It
blocked drift between similar classes, as intended, but also the commonest urban-fringe
moves: B → 9 and C → 9 (0.67–0.75 similar), A → 6 and B → 6.

**Levels tried** (10 settings × change patches ≥ 0 / 4 / 9 ha on the R2 probabilities, no GPU;
`maps_levels_summary.csv`, `maps_levels_aoi.csv`; prototype and figures in
`/maps/acz25/tmp/multitemporal/s24_middle/`). Medians over the 15 AOIs, ≥ 9 ha:

| setting | cells ever changing | Nairobi / Dar es Salaam | Munich / Dortmund | what it adds |
|---|---|---|---|---|
| conservative, stay 0.8 (previous) | 0.16% | 0.42 / 0.11% | 0.01 / 0.03% | — |
| **growth, stay 0.6 (decided)** | **0.41%** | **1.25 / 0.50%** | **0.02 / 0.06%** | natural → built (D, C, B → 9; F → 8), spread over the years |
| + gate at 0.8 instead of 0.67 | 0.40% | 3.25 / 0.78% | 0.02 / 0.05% | mass 7 → 3, in one year: 2024 Nairobi (1,005 cells), 2022 Dar es Salaam (712): drift |
| clearing, stay 0.5 (before the conservative change) | 0.64% | 4.31 / 0.98% | 0.04 / 0.20% | + vegetation swaps (Santiago C → F/D/B ~3%, Ankara D → F) |

Label-year κ is the same at every level (±0.001). So is "verified changed kept": 3/21
(4/21 for clearing 0.5). The model sees few of those changes even before smoothing (raw
9/21), so these sites cannot pick a level.

**Decided setting** (default in `temporal_maps.py` and `run_multitemporal_s24.sh`):
- **`growth` moves** (`utils.lcz_temporal.MOVES`): the conservative set, but natural →
  built is never similarity-gated (`gate_growth=False`). Built ↔ built and natural ↔ natural
  (water exempt) stay gated at 0.67.
- **Stay 0.6.**
- **Change patches ≥ 9 ha.**

**Results, R2** (`maps_report.md`, `report.md`, `hmm_sweep.csv`):

| | raw | conservative, stay 0.8 | **growth, stay 0.6** |
|---|---|---|---|
| label-year κ, culture-10 / test B (mean over AOIs) | 0.658 / 0.517 | 0.673 / 0.524 | **0.673 / 0.524** |
| worst year vs label year, culture-10 (all units) | −0.070 | −0.002 | **−0.002** |
| cells ever changing 2018–25, median over AOIs (100 m) | 44% | 0.16% | **0.41%** |
| stable label units ever changing | 25.2% | 0.7% | **1.2%** |
| verified sites: changed kept / unchanged moved | 9/21, 29/273 | 3/21, 0/273 | **3/21, 2/273** |

- **Cells ever changing, per area:**
  - Phoenix 1.8%, Suzhou 1.8%, Nairobi 1.25%, Jakarta 0.8%, Dar es Salaam 0.5%, Mumbai
    0.5%, Santiago 0.5%, Ankara 0.4%, Surabaya 0.4%;
  - Aracaju 0.2%, Ardakan 0.1%, Dortmund 0.06%, Adelaide 0.04%, Munich 0.02%, Río
    Piedras 0.02%.
- **The 10 m product** changes on the same share of pixels as its 100 m map, to within
  0.08 percentage points.
- **Paired per-year check:** Δκ = 0 in every year.
- **R4b:** κ 0.665 / 0.523, median 0.24%.

**Still given up.**
- Densification between similar built classes (6 → 5, 3 → 2, 7 → 3) and vegetation-only
  change are not mapped.
- Change starting in 2025 has a single year of evidence and is mostly held back.

The S2.5 change sample measures both.

## S2.5 — time-series checks and the change sample (2026-11-03/04)

**User decision (2026-11-03).**
- Draw the change sample from the 15 GATE S2.4 areas, plus extra areas likely to have changed.
- Defer the built-up comparators (GHSL, Open Buildings Temporal). The user doubts what they
  would add, and as AI products they carry their own biases and errors (D5).

Code: `src/diagnostics/s25_change.py` (`checks`, `sample`, `estimate`); tests
`tests/test_s25_change.py`. Outputs: `diagnostics/multitemporal_s25/`.

### Checks that need no new labels (`report_checks.md`)

R2 with the growth HMM (stay 0.6, ≥ 9 ha), the 15 areas.

| measure | result | target |
|---|---|---|
| per-year κ, test-B polygons at their own label year | 2018 0.559, 2019 0.561, 2020 0.531, 2021 0.540, 2022 0.553, 2023 0.596, 2024 0.654 (n 234–1,700, different polygons each year) | no year > ~0.03 below 2018: worst −0.028 (2020), within target |
| paired check, S2.1-stable units, label year vs year y | HMM Δκ = 0 every year; raw culture-10 down to −0.053 (2019), −0.049 (2023); raw R4b down to −0.129 | passes (HMM) |
| per-area spread | culture-10 κ 0.673 ± 0.193, test B 0.524 ± 0.183. Weakest: Río Piedras 0.24, Ardakan 0.33, Phoenix 0.34, Mumbai 0.37 | sd ≈ 0.18–0.23 in stage 1: unchanged |
| flip rate on S2.1-stable cells, per year pair | HMM 0–0.22% (0 in 2021→22); raw 17.6% (2018→19) falling to 4.5–5.4% after 2021 | 2021→22 not worse than other years |
| revisit pairs | HMM changes on 0.6% of labelled-change pairs (n 341) against 0.1% of agreeing pairs (n 1,921); raw 28% against 20% | weak reference: same-year annotator agreement is only 0.71 |
| So2Sat vs WUDAPT, area-weighted agreement | 0.936 where S2.1 shows the So2Sat patch stable to the WUDAPT year (2,247 km²), 0.859 where it cannot (21,468 km²), 0.902 where the WUDAPT year is ≤ 2018 (6,852 km²) | part of the disagreement is real change (possibly confounded by class) |

- So2Sat footprints are all at year 2018 (the S1 decision on the 2017 gaps). Stability is
  therefore read from 2018 to `clip(label_year, 2018, 2025)`.
- S2.1 has no stability rows for WUDAPT polygons in So2Sat cities, because they were never
  label units. That is why stability comes from the So2Sat side.

### 12 enriched areas, chosen for documented change since 2018

`diagnostics/multitemporal_s25/extra_aois.tsv`. Mapped with the same model and settings into
`maps/stage2/r2/` (`AOI_LIST=` in `run_multitemporal_s24.sh`): 96 area-years, all first try,
about 10,300 km² in total, 2026-11-03 20:20 to 2026-11-04 00:12.

| area | region | why | flip rate raw → HMM | cells ever changing (HMM) |
|---|---|---|---|---|
| Noida_Jewar | Asia-South | farmland → built, Noida airport at Jewar 2021–25 | 0.104 → 0.003 | 1.7% |
| Mexico_City_AIFA | America-North | AIFA airport 2019–22; Texcoco bare, then a lake park | 0.191 → 0.003 | 2.1% |
| Ho_Chi_Minh_Thu_Duc | Asia-Southeast | Vinhomes Grand Park, Thu Thiem, Long Thanh airport | 0.202 → 0.010 | 4.5% |
| Jeddah | Asia-West | ~60 districts demolished 2021–23 | 0.182 → 0.009 | 6.1% |
| Dhaka_Purbachal | Asia-South | wetland sand-fill for Purbachal | 0.326 → 0.009 | 5.1% |
| Berlin_Gruenheide | Europe | Tesla factory 2020–22 | 0.080 → 0.001 | 0.6% |
| Lagos_Lekki | Africa | Dangote refinery, Lekki port, Eko Atlantic | 0.154 → 0.003 | 1.4% |
| Xiongan | Asia-East | Rongdong new town, Baiyangdian lake | 0.188 → 0.014 | 8.7% |
| Addis_Ababa | Africa | fringe condominiums, 2024 corridor demolitions | 0.224 → 0.002 | 1.4% |
| Cairo_NAC | Africa | New Administrative Capital | 0.077 → 0.012 | 8.3% |
| Phnom_Penh | Asia-Southeast | Boeung Tamok and Cheung Ek lake infill | 0.230 → 0.011 | 6.8% |
| Nusantara | Asia-Southeast | new capital 2022–25 (some 2021 cloud gaps) | 0.305 → 0.009 | 4.8% |

Spot checks of `_change_hmm.png`: the Tesla factory shows as 8 plus bare soil; the Cairo
capital shows widespread 2/3/5 and a compact high-rise patch at the business district.

### The change sample (`report_sample.md`, `sample_design.csv`)

- **Two populations, reported apart.**
  - *Representative*: the 15 areas. This group gives the area estimates and accuracies.
  - *Enriched*: the 12 extras. They were chosen for their change, so they add real-change
    sites for user's accuracy and to-class agreement. They never feed an area estimate.
- **Strata**, from each 100 m cell's 2018 → 2025 HMM path:
  - natural > built, built > bare (to E/F), water change (G involved), other change;
  - **held back**: the HMM path never changes, but raw 2018 = raw 2019 = a and raw 2024 =
    raw 2025 = b with a ≠ b, over ≥ 9 ha. This is where the smoothing may be too strict;
  - buffer: stable cells within 300 m of change;
  - stable built, stable natural, stable water.
- **Rules.**
  - Cells within 500 m of a training label are left out.
  - Sites are spread evenly over areas within each population × stratum, drawn at random
    at least 500 m apart.
  - Design weight = cells / sites per area × stratum.
- **Achieved: 300 sites, every stratum at its target.**

| stratum | cells, rep | cells, enriched | sites, rep | sites, enriched |
|---|---|---|---|---|
| natural > built | 21,878 | 18,556 | 25 | 25 |
| built > bare | 1,796 | 6,842 | 15 | 20 |
| water change | 2,356 | 5,965 | 15 | 20 |
| other change | 7,358 | 7,189 | 20 | 15 |
| held back | 143,157 | 52,460 | 25 | 25 |
| buffer | 110,245 | 69,133 | 15 | 10 |
| stable built | 1,527,548 | 201,121 | 25 | 10 |
| stable natural | 2,247,416 | 432,229 | 20 | 5 |
| stable water | 549,371 | 85,089 | 7 | 3 |

- **Change years** on the sampled change sites run from 2019 to 2025, and peak in 2021–23.
- **Training labels cover part of the enriched areas.** The 500 m exclusion removes 146k
  of their 1.02 M cells (14%). Most of it falls on stable built (28% of that stratum) and
  held back (15%); built > bare loses 0.5%. By area: Addis Ababa 57%, Ho Chi Minh City 25%,
  Dhaka 23%, Mexico City 22%. Change in central Addis Ababa is therefore under-represented.
  The representative areas lose only 1.2k cells (Suzhou, Dortmund).
- **The sheet is blind**: map classes are only in `change_sample_key.csv`.

**Labelling** (`change_sample.csv`, with `change_sample.kml` for Google Earth Pro):
- Compare the 300 m square (outer box) in the earliest 2018 imagery, or the latest before
  it, with the newest available.
- Judge the LCZ covering most of the square. The inner box is the 100 m map cell.
- Fill `verdict`:
  - `same`;
  - `changed`, with `from_lcz` and `to_lcz` (1–10, A–G) and `change_year` if visible;
  - `cant_tell`.
- Fill `imagery_years`, e.g. `2018-03/2025-06`.

**After labelling:** back up and commit the labelled sheet, then run
`python src/diagnostics/s25_change.py estimate <sheet>`. Outputs:
- user's and producer's accuracy, with bootstrap 95% CIs;
- area-adjusted change in ha (representative only);
- per-stratum rates with Wilson CIs;
- to-class agreement, exact and Bechtel ≥ 0.67;
- the omissions found in held back and buffer.

## S2.5 — the smoothing calibrated from data (user request, 2026-11-09)

The user asked for the HMM's numbers to rest on data rather than on hand-set values. Full
report: `diagnostics/multitemporal_s25/report_calibration.md`
(`src/diagnostics/s25_hmm_calibration.py`; library in `utils.lcz_temporal`, `temporal_maps.py --bar`).

- **Bar decoding.** The S2.4 HMM splits `1 − stay` evenly over a class's plausible moves, so a
  move's penalty depended on how many moves the class has: 1.1 nats for 3 → E/F, 2.8 for
  B or D → built, 3.2 for water. Bar decoding charges every plausible move the same bar *c*
  (others *c* + log 1000). `critical_bar` gives each cell the largest bar at which its path
  still changes, exactly, so one pass gives the whole curve.
- **The null:** val/test units that did not change 2018–2025, as 100 m map cells (15 areas)
  and as unit series (global), plus the user's 273 verified unchanged sites.

| false change at bar | 0.5 | 1.0 | 2.0 | 3.0 | current (stay 0.6) |
|---|---|---|---|---|---|
| verified-stable ground (series v2 + verified unchanged, 799 units) | 1.97% | 0.74% | 0.25% | 0 | 0.37% |
| urban fringe, LCZ 9/10 (pessimistic null, map cells, 484 units) | 11.1% | 3.71% | 0.12% | 0 | 0.06% |
| median share of cells changing, 15 areas | 3.43% | 1.75% | 0.62% | 0.36% | 0.41% |
| median share of cells changing, 12 enriched areas | 10.4% | 7.48% | 5.46% | 4.24% | 4.63% |

- Water never changes spuriously at any bar. Built and natural stable ground behave alike, so
  one bar for every move is supported.
- 2022 (Sentinel-1B) holds the fake changes at low bars; at bar 2 they nearly vanish.
- Label-year κ does not move with the bar (culture-10 0.663–0.666, test B 0.560), so accuracy
  cannot choose it. Recall on the 18 verified changes with all 8 years: 22–39%; most give the
  model little evidence at any bar.
- **Proposed: bar 2 (×7).** Not adopted: GATE S2.5 chooses between the current setting and bars
  1, 2 and 3 on the user's change sheet (`PLAN-multitemporal.md`, GATE S2.5).

### GATE S2.5 scorer (2026-11-10, before any verdict)

`src/diagnostics/s25_candidates.py <labelled sheet>` → `report_candidates.md`,
`estimate_candidates.csv`, `estimate_candidates_sites.csv`. Tests: `tests/test_s25_candidates.py`.

- **Reads the user's per-year layout:** any column naming a year 2018–2025 holds that
  year's LCZ; `NA` is missing.
  - A site has changed if two observed years differ, and is the same if all agree.
  - With fewer than two observed years it counts as can't tell.
  - The change year is an interval: after the last year seen as the first class, up to the
    first year seen as another.
  - The original `verdict` layout still works.
- **Re-decodes the four pre-registered candidates** at every site from the saved R2
  probabilities: current (stay 0.6), and bar 1, 2 and 3. It uses a 21 × 21-cell window, which
  keeps the 9 ha rule exact.
  - Sanity check on the real sites: the re-decoded current setting reproduces the drawn
    strata, the from/to classes and the change years on 300 of 300 sites.
  - Share of the 300 sites each candidate maps as changed: bar 1 0.56, current 0.52, bar 2
    0.47, bar 3 0.36.
- **Estimates and choice:** stratified ratio estimates with the design weights of the draw,
  a bootstrap CI on the representative population, change-year agreement within ±1 year,
  and the plan's choice rule.

## GATE S2.5 — readout (2026-11-23, the user's labelled sheet)

Sheet `diagnostics/multitemporal_s25/change_sample_labelled.csv` (committed as delivered, 89070ab).
It holds one LCZ per year 2017–2026, a `verdict` and a change month. Report:
`report_candidates.md` (`src/diagnostics/s25_candidates.py`).

**Reference.** *Net* LCZ change, from the start class (2018, or 2017 when 2018 has no image)
to the end class (latest image up to 2025); 2026 is after the maps.
- 300 sites: 133 changed, 162 not, 5 can't tell; 3 excursions (a class seen in between and
  gone again) are not counted as change.
- The verdict agrees on 278 of 295 sites. 15 sites are `changed` without an LCZ change (change
  within a class), and 2 the other way round.

**What changed on the ground** (net, by kind; design-weighted area in the 15 representative
areas, 46,111 km²):

| kind | sites | area |
|---|---|---|
| expansion (natural → built) | 55 | 2,187 km² |
| water involved | 20 | 36 km² |
| clearing (built → bare) | 13 | 1 km² |
| natural ↔ natural | 35 | 2,993 km² |
| built ↔ built | 6 | 0 |
| built → vegetated | 4 | 9 km² |

**The four candidates** (representative population, user's accuracy [95% CI]):

| | net LCZ change | in-scope change only | producer's (net) | mapped change | false change, stable ground |
|---|---|---|---|---|---|
| current (stay 0.6) | 0.78 [0.61, 0.90] | 0.58 | 0.05 | 334 km² | 0.37% |
| bar 1 | 0.55 [0.30, 0.83] | 0.46 | 0.08 | 750 km² | 0.74% |
| bar 2 | 0.68 [0.36, 0.93] | 0.51 | 0.05 | 375 km² | 0.25% |
| **bar 3** | **0.90 [0.75, 0.98]** | 0.69 | 0.05 | 265 km² | 0.00% |

**Decision by the pre-registered rule: bar 3.**
- It has the highest user's accuracy among candidates with ≤ 1% false change on stable ground.
  Bar 2 ties within the CI, and ties go to the higher bar.
- At 0.90 (≥ 0.70) **the change layer is released.** Against in-scope change only, its user's
  accuracy is 0.69, a hair under 0.70.
- Change year within ±1 year: 0.71 (representative), 0.76 (enriched).
- To-class: exact on 0.47 of real mapped changes, Bechtel-similar (≥ 0.67) on 0.82.

**What the layer misses (D10 wording).** Producer's accuracy is about 0.05, with wide CIs
(0.02–0.19). The layer is precise and very conservative.
- It shows where change is near-certain and misses most of it: ~265 km² mapped against
  ~2,200 km² of estimated expansion in the 15 areas.
- About 58% of the estimated net change is natural ↔ natural, which D10 excludes.
- Change area must be quoted from the sample estimates, never from pixel counts (D10). The
  independent figures are S3.5's.

**Held back** (raw maps changed durably, the smoother did not):
- Representative 12% of sites, under the 30% threshold.
- Enriched 33%, recorded as a known omission:
  - expansion 4 (e.g. Cairo F → 8, Santiago F → 6, Lagos C → 9);
  - clearing 2 (Jeddah 8 → F);
  - built ↔ built 2 (9 → 6, 5 → 4);
  - natural ↔ natural 3.
- No further loosening on this sample (pre-registered).

Accuracies for a candidate chosen on this sample are optimistic; the S3.5 sample (D12) gives the
independent ones.

