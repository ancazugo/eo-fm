# PLAN-multitemporal, stages 1 and 2: the pre-registered text (record)

**This file is a record, not a plan.** Stages 1 and 2 of `PLAN-multitemporal.md` are finished.
Their text was moved here unchanged on 2026-11-27, so that the live plan holds only what is
still ahead. Nothing below was reworded; section numbers (S1.x, S2.x) are the ones the code,
the gate reports and `RESULTS.md` cite.

- **What happened** against each section: the outcome table at the top of each stage, and in
  full `docs/multitemporal_stage1_gates.md` and `docs/multitemporal_stage2_gates.md`.
- **Decisions** D0–D12, which this text refers to: `DECISIONS.md`.
- **The live plan** (stage 3 onward): `PLAN-multitemporal.md`.
- **Earlier wording** of any section: `git log -p -- PLAN-multitemporal.md` (the file held
  this text until commit `c3213de`).

Where this text says 2017, read 2018 (D8). Where it and an outcome table differ, the outcome
table holds.

**Naming.** The cambridge archive, `tesserav1.1_global` in this text, has had the registry
key `tesserav1.1_cambridge` since 2026-11-27 (the old name is an alias). That closes the
"registry naming" item listed as open at the end of this file.

**One outcome is later than the text.** The stage-2 table and the budget table below still say
the S2.5 sheet is being labelled. It was delivered on 2026-11-23, and GATE S2.5 was decided by
the rule written here: bar decoding at 3 nats, user's accuracy of change 0.90 [0.75, 0.98], and
the change layer is released (`docs/multitemporal_stage2_gates.md`, `DECISIONS.md`).

Contents: baseline numbers quoted when the plan was written · Stage 1 (S1.0–S1.5, GATE S1) ·
Stage 2 (S2.1–S2.5, GATE S2.5) · decisions resolved along the way · budget spent.

---

## Baseline numbers quoted when the plan was written (from §1)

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

## Decisions resolved along the way (from "Open decisions", original numbering)

1. Source mix: So2Sat/WUDAPT 0.45/0.55, by FCN8 sweep on the val blocks. OSM weight: moot (R3 not run).
2. A1 year: 2024.
3. GATE S1 criteria: adopted unchanged, all met.
4. Demuzere-based labels: out of the map recipe (D5); the map is an external comparator only.
5. Set-similarity threshold: 0.67 (user, 2026-10-27).
6. Registry naming: still open (item 9 above).
7. R2 ratio 0.95, with R2 limited to LCZ 1–8 (GATE S2.1). Affine alignment not adopted: it costs
   about 1.5 accuracy points on stable sites.

## Budget spent (from "Budget")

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
