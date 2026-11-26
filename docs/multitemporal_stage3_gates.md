# PLAN-multitemporal — stage-3 gate reports (global maps, 2018–2025)

Stage 3 started 2026-11-09 on the user's "commit and go ahead" after the plan revision
(`PLAN-multitemporal.md`, Stage 3). S3.0–S3.2 need nothing from the S2.5 labels; they end at
GATE S3.2. D9, D11 and D12 are still proposals.

## S3.0.1 — Freeze record

`src/global_maps.py freeze` → `${DATA_DIR}/output/lcz_multitemporal/global/v1.0/release.json`:
the three R2 checkpoints with SHA-256, T 0.912, the inference and smoothing settings, the
grid, the code commit, and the store's identity (`zarr.json` ETag
`356bce576060465dfed3105e809ce829`, last modified 2026-09-30). The smoothing entry is marked
provisional until GATE S2.5. The record is rewritten at the pilot, on the committed code.

## S3.0.2 — Regional audit (`src/diagnostics/s30_audit.py`, `diagnostics/multitemporal_s30/audit.md`)

From the existing R2 3-seed ensemble predictions; no new runs. Built = LCZ 1–10, natural = A–G.

| region (test B) | cities | mean city κ | built-vs-natural acc | built / natural recall | errors: similar / built↔natural / other |
|---|---|---|---|---|---|
| Africa | 34 | 0.427 | 0.967 | 0.969 / 0.963 | 89% / 7% / 4% |
| America-North | 27 | 0.666 | 0.974 | 0.983 / 0.957 | 85% / 9% / 6% |
| America-South | 15 | 0.521 | 0.967 | 0.954 / 0.975 | 91% / 8% / 1% |
| Asia-East | 57 | 0.572 | 0.958 | 0.969 / 0.953 | 83% / 14% / 3% |
| Asia-South | 26 | 0.461 | 0.937 | 0.918 / 0.950 | 81% / 13% / 6% |
| Asia-Southeast | 12 | 0.551 | 0.944 | 1.000 / 0.907 | 81% / 19% / 0% |
| Asia-West | 25 | 0.419 | 0.973 | 0.953 / 0.981 | 84% / 6% / 10% |
| Europe | 43 | 0.683 | 0.962 | 0.954 / 0.967 | 81% / 15% / 4% |
| all (242 cities) | | 0.548 | 0.962 | 0.966 / 0.958 | 85% / 11% / 4% |

- **Pre-registration (≥ 0.90 in every region with ≥ 3 test-B cities): passes everywhere.**
  The lowest is Asia-South at 0.937. No region's change layer is flagged.
- **The low class κ of Africa, Asia-South and Asia-West is almost all similar-class
  confusion** (81–89% of errors, e.g. 3 ↔ 6, 8 ↔ 10). The expansion, clearing and water layers
  rest on built versus natural, which holds at 0.94–0.97.
- Köppen groups: 0.954–0.973. Test A by city: 0.928 (Guangzhou) to 0.998 (Tehran).
- Caveat: polygon majority labels at the label year. Cell-level built-versus-natural accuracy
  on the released rasters is re-measured in S3.5.

## S3.1.1 — UTM-zone seams

**Measured: where both zones hold data.**
- Every zone array of the store spans x = 163,840–860,160 m, so the arrays overlap far past
  the 6° edges (≈ 0.25° at the equator, several degrees at 60°).
- The **data** overlaps much less. At 15 boundary crossings (lat −1° to 64°), the strip
  where both zones hold valid embeddings is 7–25 km wide:
  - Nairobi 36°E 8 km, Delhi 78°E 7 km, Cairo 30°E 15 km, Munich 12°E 25 km;
  - one side can reach 0.35° past the boundary (6°E at 59°N, 72°E at 55°N);
  - and once the two zones do not meet at all (36°E at 64.5°N, a 0.03° gap).

**Built: a cross-zone feather blend** (`infer_roi.TileProbSource._blend_pair`).
- Cells within 0.5° of a zone boundary are predicted from both zones, read with a 256 px halo
  (`zone_zarr` cell paths take an `@utmNN` zone override).
- Each zone's prediction is weighted by how deep the pixel sits in that zone's data: 0 within
  one window (128 px) of its data edge, rising to 1 over the next 128 px. The weights are
  normalised to sum to 1. The neighbouring zone's weight also tapers to 0 over the last 0.1°
  before the 0.5° limit, so the blend never ends in a step.
- Where neither zone has a window of context, the cell's own zone keeps it.
- The output accumulator already divides summed probabilities by summed weights, so the
  fractional weights give a true weighted mean. `--no-zone-blend` restores the cut.
- Test (`test_zone_blend_removes_the_boundary_step`): two synthetic zones that disagree
  everywhere by a fixed offset. Without the blend, the map steps by the full offset within one
  100 m cell at 36°E. With it, no 200 m span changes by more than 0.3 of the offset, every value
  is a convex mix of the two, and ground outside the overlap equals its own zone.
- Cost: cells within 0.5° of a boundary are read twice, +17% over the v1 domain.
- **Not blended: the 10 m sidecar.** It stays nearest-neighbour, last write wins, so it still
  switches zone where the weights cross 0.5. The 100 m series is the product.

**Real-data check** (`src/diagnostics/s31_zone_seams.py`; `diagnostics/multitemporal_s31/seams.md`,
`seams_profile.png`). Seven cities straddling a zone boundary, mapped at 2024 at 100 m with the
R2 ensemble, with the blend and with `--no-zone-blend`. The boundary meridian is compared with
20 control meridians 0.02–0.20° either side. The ratio is the boundary value over the control
median.

| city (boundary) | probability jump: cut → blend | class change: cut → blend | inside the control scatter, blend |
|---|---|---|---|
| London (0°) | 1.37 → **0.95** | 1.07 → 0.64 | yes |
| Accra–Tema (0°, 5.6°N) | 1.46 → **1.16** | 1.29 → 0.55 | yes |
| Munich east (12°E) | 1.23 → 1.17 | 1.02 → 0.90 | yes |
| Stockholm (18°E, 59°N) | 1.14 → 1.12 | 1.19 → 1.15 | no / yes |
| Shenzhen (114°E) | 1.49 → 1.48 | 1.76 → 1.72 | no / no |
| Brasília (48°W, 16°S) | 1.43 → **0.99** | 1.20 → 0.77 | yes |
| Calgary (114°W, 51°N) | 2.23 → **1.17** | 2.58 → 0.97 | yes |

- **Pre-registration (inside the control scatter on ≥ 5 cities): 5 of 7, PASS.**
- **Where the cut made a seam, the blend removes it:** London, Accra, Brasília and Calgary.
  On those four cities the boundary goes from 1.37–2.23× the controls to 0.95–1.17×.
- **Stockholm and Shenzhen had no zone seam to remove.** Their cut profiles show no spike at
  the boundary. The boundary value sits inside a very noisy run of control lines (Shenzhen
  swings 0.065–0.13 between lines 0.02° apart), just above its p90.
  - Both did blend (7 and 9 cells), and both zones overlap there: 6–10 km.
  - The two zones simply agree at these crossings.
- Calgary also has a spike at +0.08° in *both* maps: ground, not a seam.
- **Cost:** with the scales-only probe, the blended maps took 1.2–1.6× the cut ones (Accra
  1.36×, Stockholm 1.19×, Calgary 1.65×). London, run before the probe, took 2.4×. The domain
  budget counts every cell within 0.5° twice (+17%), which is conservative.

## S3.1.2 — One grid, tiles as the unit of work (`src/global_maps.py`)

- One 100 m grid per UTM zone, in the store's zone CRS (EPSG:326zz for both hemispheres, as
  the store does). Cell edges at multiples of 100 m are lines of the store's 10 m lattice
  (x0 = 163,840 m), so each cell is exactly 10 × 10 embedding pixels.
- Tiles are 512 × 512 cells (51.2 km), exactly 80 × 80 masked-read blocks of 64 px.
- A location belongs to the zone whose 6° slab holds its longitude, so neighbouring zones'
  tiles never map the same ground twice.
- `infer_roi(..., out_grid=)` writes the exact tile grid.
- **The 9 ha rule across tile edges:** each tile is smoothed with a ring of 9 cells from its
  same-zone neighbours. A patch that reaches beyond a 9-cell ring already holds ≥ 9 cells, so
  the ring makes the rule exact. Tests: a 6 + 4-cell patch split over two tiles is kept; the
  same 6 cells without the neighbour revert.
- Not handled: patches that straddle a *zone* boundary are judged per side.

## S3.1.3 — Resumable run (`global_maps.py run | smooth | status`)

- An append-only `manifest.jsonl` holds one record per tile-year: status, tries, seconds,
  valid share, the probability volume's SHA-256, and the error if any. The latest record wins.
- `run` loads the ensemble once and skips done tile-years. Three tries each, with the real
  outcome recorded.
- The run order puts tiles with evaluation units first, then the regions in rotation, most
  populous first.
- `smooth` runs a tile only when it and all its mapped neighbours have all 8 years.
- Outputs per tile:
  - `<tile>_<year>_raw.tif` and `_raw_probs.tif`, masked to the domain;
  - `<tile>_lcz_2018-2025.tif`: 8 bands;
  - `<tile>_change.tif`: number of changes, first change year − 2000, 2018 class, 2025 class;
  - `<tile>_qa.tif`: valid years, and an observed bitmask.

## S3.1.4 — QA layer

- A year with no valid embedding emits uniformly, so the decoded path fills it from the other
  years. The yearly maps carry that filled class.
- `qa` records which years were seen: `n_valid_years` and one bit per year. Test: a 2020 gap
  gives 7 valid years and a cleared 2020 bit, and the map is filled with the stable class.
- Cells with no valid year are nodata. The < 4-years flag is computed in `smooth.csv`
  (`few_years_share`); the release rule is open decision 7.

## S3.1.5 — Throughput: domain-masked reads

**Finding: the plan's budget was about 3.7× too low.** Inference reads every whole 0.1° store
cell (~120 km²) that the domain touches, so the read area, not the domain area, sets the cost.
For the v1 domain that is 6.5 M km² of cells for 2.2 M km² of domain, plus +17% for the
cross-zone blend: about 122 GPU-days on one T4, not ~33.

**Built:**
- `open_and_clip(read_geom_4326=)` streams only the 64 px lattice blocks within one window of
  the domain (the store's inner chunks are 32 px) and leaves the rest NaN.
- `_sliding_window_seg(need=)` runs only the windows touching the domain.
- Unread pixels count as data, not as gaps, in the zone feather.
- Test (`test_domain_masked_read_is_exact_inside_the_domain`): every pixel inside the geometry
  matches the full read to < 1e-5, while < 60% of the window is streamed.

**Measured** (four pilot tiles, 2024, the same tiles each time; `…/global/v1.0-pilot*/manifest.jsonl`):

| run | seconds | vs whole cells |
|---|---|---|
| whole 0.1° cells (`--no-mask`) | 652 | 1.00 |
| masked blocks, first version | 496 | 1.31× |
| masked + concurrent block reads + read-ahead of the next cell + crop before reprojection | **332** | **1.96×** |

- **The cost follows the number of 0.1° cells, not the km² read.** Each cell costs several
  seconds whatever fraction of it is needed. In the profile of one tile-year (110 s), reading
  took ~50% (latency-bound: 7% of a window took 50–70% of a whole read until the block reads
  overlapped) and reprojecting each cell's 17-band halo-wide volume ~20%.
- **Fixes, all exact.**
  - The reads of runs of needed blocks overlap (16 threads), and a window that is mostly
    needed is read whole.
  - The next cell streams while the current one runs (one read-ahead thread).
  - Each cell's volume is cropped to its weighted pixels before the sum-reprojection.
- **Same maps.** Three tiles are bit-identical to the first masked run; the fourth is within
  1/255 (float summation order). Masked against whole-cell reads: probabilities within
  2/255, the same class on 99.98–100% of cells.
- **Rate: 7.2 s per cell read on one T4.** The blend counts here assume every cell within
  0.5° of a boundary is read twice; the scales-only probe skips many of them, so these
  figures are upper bounds:

| | cells (+ read twice, blend) | GPU-days, 8 years, one T4 |
|---|---|---|
| v1 (proposed domain) | 63,124 (+10,747) | **~49** (whole cells ~97) |
| pilot (S3.3) | 5,166 (+946) | **~4** |

The plan's original ~33 GPU-days assumed the cost scales with the domain area.

## S3.2 — Domain and budget (`global_maps.py domain`, `…/global/v1.0/domain_report.md`)

| | v1 (proposed) | pilot (S3.3) |
|---|---|---|
| definition | GUPPD urban centres ≥ 100,000 people (5,460) + 5 km; val/test units + 1 km; the 27 mapped areas | test-A/B units + 300 m; the 7 zone-boundary cities; Rhine–Ruhr |
| domain | 2,179,164 km² (218 M cells per year) | 43,607 km² |
| tiles | 7,345 in 52 zones | 614 in 41 zones |
| read, whole 0.1° cells | 6.55 M km² + 1.11 M twice (blend) → 121.6 GPU-days | 0.52 M km² → 9.7 GPU-days |
| read, masked blocks | 3.41 M km² | 0.21 M km² |
| **measured cost** (7.2 s per cell read, S3.1.5) | **~49 GPU-days** | **~4 GPU-days** |
| probability volumes, 8 years | 30 GB | 1 GB |

By region (v1, cells read × 7.2 s × 8 years): Asia-East 11.6 GPU-days (24%), Asia-South 8.7
(18%), Europe 7.7 (16%), Africa 5.9 (12%), America-North 5.0 (10%), Asia-Southeast 3.5 (7%),
America-South 3.0 (6%), Asia-West 2.9 (6%), America-Central 0.7, Oceania 0.3.

## GATE S3.2 — readout (2026-11-10)

| check | result |
|---|---|
| S3.0.1 freeze | `release.json` written; rewritten on the committed code before the pilot |
| S3.0.2 regional audit (built vs natural ≥ 0.90 per region) | **pass everywhere** (0.937–0.974); low regional κ is similar-class confusion |
| S3.1.1 zone seams (inside the control scatter on ≥ 5 cities) | **pass, 5 of 7**; the blend removes the seam wherever the cut made one, and the other 2 had none |
| S3.1.2 grid and tiles; 9 ha rule across tiles | built, exact by construction, tested |
| S3.1.3 resumable run | built (`manifest.jsonl`, retries, run order); used for the throughput runs |
| S3.1.4 QA layer | built (valid years, observed bits), tested |
| S3.1.5 throughput | 2.0× over whole-cell reads, identical maps; 7.2 s per cell read |
| S3.2 domain and budget | v1 2.18 M km², 7,345 tiles, **~49 GPU-days on one T4**; pilot ~4 GPU-days |

**Decisions for the author:**
1. **The v1 domain** (D11): urban centres ≥ 100,000 people + 5 km, plus the evaluation units and
   mapped areas, at ~49 GPU-days on one T4. A smaller first release is possible, e.g. the
   1,000 most populous centres first; the run order already does that within each region.
2. **10 m maps in the global run:** not in the budget above. They would add the native sidecar
   (~42 GB per year) and its smoothing step.
3. **Pooled-embedding sidecar** for v2 densification work: not built. It would add a second
   output per cell during S3.4.
4. **D9 (freeze R2 for v1) and D12 (the S3.5 sample is evaluation only):** still proposals.
5. **Go for the S3.3 pilot (~4 GPU-days):** it needs no S2.5 labels, because the smoothing is
   re-decoded from the saved probabilities afterwards.

## S3.3 — pilot (started 2026-11-23, after GATE S2.5; the user: "keep going with the plan")

- **Setting:** smoothing at bar 3 (GATE S2.5); freeze record `v1.0-pilot/release.json` on commit
  07389dd. Store ETag unchanged since 2026-09-30.
- **Domain:** test-A/B units + 300 m, the 7 zone-boundary cities, Rhine–Ruhr: 614 tiles ×
  8 years = 4,912 tile-years.
- **The shared T4 is busy** (other users hold it at 100%), so the measured idle rate halved:
  15 s per cell on the first tile, Kinshasa (24 cells, 363 s per tile-year).
- **A CPU worker matches it.** 32 threads did the same tile-year in 402 s, with an identical map
  (≤ 1/255, same class on every cell) and 9 GB RAM.
- **So the pilot runs as three shards:** `global_maps.py run --shard I/3`, GPU + 2 × CPU, tmux
  `s33_w0..2`. Each shard has its own `manifest.shardIof3.jsonl`, merged on read.
  `s33_smooth` waits for all three, then smooths and scores.
- **Expected:** about 3 days, at ~10 cells per tile.
- **Scorer:** `src/diagnostics/s33_pilot.py` → `diagnostics/multitemporal_s33/report.md`. It
  covers the product against the crop-scored model on the same units (by polygon size), the
  paired per-year check, run health and the per-tile drift check.

## GATE S3.2 — decided (author, 2026-11-23)

- **D9 (freeze R2 for v1) and D12 (S3.5 is evaluation only): yes.**
- **D11 v1 domain: GUPPD urban centres ≥ 1,000,000 people (492) + 5 km**, plus every val/test
  unit (+1 km) and the 27 mapped areas (`…/global/v1.0/domain_report.md`).
  - 785,711 km² (79 M cells per year), 2,126 tiles in 46 zones, 21,805 store cells (+3,503
    read twice near zone boundaries).
  - ~17 GPU-days on an idle T4; ~35 worker-days at the busy-GPU / CPU-worker rate, about 12
    days with three workers.
  - All urban centres ≥ 100,000 people wait for better GPU capacity (v1.1). Their domain is kept
    in `v1.0/previous_100k_domain/`.
- **No 10 m maps** in the global run.
- **Embedding sidecar: yes.**
  - **Basis** (`global_maps.py basis` → `v1.0/embed_basis.npz`): PCA on 141,488 100 m cell means
    sampled from the label and extra-year windows, 2018–2025 balanced. **32 components keep
    88.2% of the variance** (16: 73%), so 32 were kept: ~20 GB for v1, 8 years.
  - **Output:** `<tile>_<year>_emb32.tif`, int8 × a per-component scale (q99.9 / 127), nodata
    −128, masked to the domain.
  - **Own zone only:** each cell's own-zone embedding, so the cross-zone blend never mixes two
    separate inference runs.
  - **Cost:** the first version (project at 10 m, reproject 32 bands) added 33% to the run time.
    The final one sums each 100 m cell's 10 × 10 own pixels on the shared lattice and projects
    the sums (the projection is linear): **86.7 s against 85.3 s without**, identical output.
    Grids that do not nest fall back to reprojection; tested to agree.


## GATE S3.3 — readout (2026-11-25)

The pilot finished on 2026-11-25: 4,912 / 4,912 tile-years (614 tiles × 8 years), smoothed at
bar 3 and scored (`src/diagnostics/s33_pilot.py` → `diagnostics/multitemporal_s33/report.md`).
Wall clock 46.8 h on three workers (GPU + 2 CPU).

Two scorer faults, found and fixed before this readout (the first report is kept at
`/maps/acz25/logs/multitemporal/s33_report_v0.md`):

- **Test A was compared on the wrong statistic.** The 0.675 target is the S1.4 *pooled* κ;
  the first scorer held the product's *mean-city* κ (0.649) against it and printed a fail.
  Like for like: pooled 0.675 → 0.662 (gap −0.013); mean city 0.663 → 0.649 (−0.014).
- **The seam check was not in the scorer** ("not repeated here"), although the
  pre-registration asks for it on the real maps. Added (check 3 below).

| # | criterion | result | verdict |
|---|---|---|---|
| 1 | product scores like the model | test B mean city κ 0.549 → 0.545 (−0.004, target ±0.03); test A pooled 0.675 → 0.662 (−0.013, target ±0.02). By polygon size (test B pooled): 4–10 ha −0.039, 10–25 ha −0.009, 25–100 ha +0.007, > 100 ha +0.018: the loss is all in the smallest polygons, the resolution effect the pre-registration names | **pass** |
| 2 | no bad year | smoothed series: worst Δκ 0.000. Bar 3 pins a stable unit to one class, so this is close to vacuous; the raw yearly maps are now also reported: worst −0.020 (test B 2025), also inside −0.03 | **pass** |
| 3 | seams on the real maps | both zones' 2024 tiles mosaicked on the western zone's grid, S3.1.1 test: **3 of 7 cities** (target ≥ 5); boundary jumps ~0.015 above the S3.1.1 blend maps | **fail by the letter; see below** |
| 4 | clean run | 0 failed, 0 done without outputs | **pass** |
| 5 | drift | 0.56% of mapped cells change; first-change years 2019–2025 = 4/14/23/30/18/10/1%, mid-series as the bar-3 decoder implies (a change needs years either side to be confirmed). 28 of 611 tiles flagged, holding 3,908 of 24,316 changed cells; the 12 largest (`drift_tiles.png`) all change in a few compact patches, mostly at the urban edge; none shows a city-wide one-year wash | **looked at: no drift found** |
| 6 | throughput | 127.4 worker-h for 4,912 tile-years (median 65 s CPU, 55 s GPU), 1.57× the cell-count prediction. **v1 at this rate: ~635 worker-h = 26.5 worker-days, ~10 days wall clock on the same three workers** (earlier estimate 35 / ~12) | measured |

**Check 3 in detail.**

- **The blend is in the product.** Near the boundary, the pilot cells match the S3.1.1
  *blend* maps more closely than the *cut* maps wherever the blend changes the map. Mean
  probability difference, pilot vs blend / pilot vs cut, 0.15 km either side:
  - Calgary: 0.060/0.104 W, 0.048/0.108 E;
  - Accra: 0.009/0.023, 0.023/0.039;
  - London: 0.038/0.057, 0.033/0.056;
  - Brasilia: 0.065/0.087, 0.049/0.068.

  At ±10 km the two maps agree and so do both comparisons. Stockholm and Shenzhen: blend =
  cut; these are the two cities that already failed S3.1.1 (no seam from the cut, a high
  boundary in both).
- **What the mosaic adds.** The pilot stores each zone on its own 100 m grid. Mosaicking moves
  the eastern cells to the nearest western cell, which jitters only the boundary pair by up
  to ±50 m. In S3.1.1 the eastern 10 m probabilities were summed straight onto the western
  grid, so there was no second aggregation.
- **The size of that effect.** Reading a boundary pair from two grids on the seamless,
  single-grid S3.1.1 blend maps raises the jump 1.2–1.5× (London 0.077 → 0.096, Calgary
  0.088 → 0.132). The first form of this check read the pair straight from the two tiles and
  scored 2 of 7 for that reason.
- **Reading.** The product path does what S3.1.1 validated. The excess is a property of
  distributing per-zone grids, and a user who mosaics zones will see it at the meridian. Not
  a reason to rerun; a release question (S3.6): ship per-zone tiles only, or also a mosaic
  made from the probabilities.

**Decision needed (author):** accept GATE S3.3 with check 3 read as above, and launch S3.4 (v1:
2,126 tiles × 8 years, ~10 days)?

## GATE S3.3 — decided (author, 2026-11-26): "go ahead"

- GATE S3.3 accepted, with check 3 read as above (blend present; the residual is the per-zone grid mosaic, a release question for S3.6).
- **S3.4 launched on 2026-11-26:** `…/global/v1.0`, 2,126 tiles × 8 years, with the 32-component sidecar.
  - **Workers:** three, the same as the pilot (tmux `s34_w0` cuda, `s34_w1` and `s34_w2` cpu, 32 threads each); `s34_smooth` smooths and reports once all three finish. Expected ~10 days.
  - **Code:** the pilot ran the 07389dd/5e88979 code; v1 adds only the domain builder and the sidecar (962955e, both proven not to change the maps) and the scorer. The first v1 tile-years overlap pilot tiles and are compared with them cell by cell where both domains are interior.
- **2026-11-26 12:00, re-sharded to four workers** (`s34_w0` cuda, `s34_w1`–`s34_w3` cpu; the waiter now expects 4). After 12 h: 294 tile-years done (3.7% of the predicted cost), 0 failed, but 2.33× the cell-count prediction (pilot 1.57×), which is ~13 days on three workers.
  - **Cause:** the run order puts the dense evaluation areas and the largest cities first, and their cells are read whole (~17 s per cell against 2–6 s for the pilot's masked cells).
  - **Ruled out:** per-pixel read speed (82–96 kpx/s, same as the pilot), prediction time (7 s per cell, same), and the sidecar (every zone lattice nests in the 100 m grid, so the fast path is always taken).
  - **Why a fourth worker helps:** reading is latency-bound, the host has spare cores and memory, and the store can take another worker. No product setting changed.
