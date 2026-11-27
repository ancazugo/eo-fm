# PLAN-multitemporal — stage-1 gate reports (S1.0, S1.1, S1.2)

> **Naming (2026-11-27).** `tesserav1.1_global` in this report is the cambridge archive, whose
> registry key is now `tesserav1.1_cambridge` (the old name is kept as an alias).

> **Revision 2026-10-26: everything moves to 2018** (user decision). The 2017 findings
> below are kept as the record that motivated the move.
>
> - **What changed:**
>   - So2Sat trains and is tested (test A) at **2018** only, which is within its 2016–18 imagery (D3).
>   - WUDAPT labels dated 2017 or earlier are clipped up to **2018**.
>   - `extract_label_windows.py plan --so2sat-years 2018 --min-label-year 2018`.
> - **Space:**
>   - The user had the AlphaEarth coop tiles (5.9 TB) and all `tesserav1.1_global` extractions (~463 GB) deleted, along with this run's 2017-plan windows and labels.
>   - The full 2018 plan was then downloaded: **28,034 windows, 1.73 TB**. So2Sat is 206 windows (0.26 TB), WUDAPT 27,828 (1.46 TB).
>   - 0 failed blocks, and `verify` found 0 mismatches over all 28,034 windows.
> - **Coverage** (`coverage_aoi_2018plan.parquet`):
>   - Labelled px are **0.980 valid** (0.919 under the 2017 plan).
>   - By year: 2018 is 0.966 (So2Sat) / 0.967 (WUDAPT); 2019–2024 are 0.980–0.992. **The ≥ 95% pre-registration now passes for every year.**
>   - 81 of 3,711 AOI-years are below 75%: 67 train, 8 test-B, 6 val. The crop rule drops them.
>   - **Test A at 2018 is 0.975 pooled.** Jakarta is 0.997 (0.20 at 2017), Guangzhou 0.887 (0.45), Mumbai 0.912, and all others ≥ 0.997.
>   - LCZ G px are 0.949 valid; there is no +inf.
> - **Seams:** 0.2% of labelled px lie within 480 m of a zone edge.
> - **Labels v2** (2018 plan, `report_v2.md`): So2Sat ~96 M px (2018), WUDAPT ~287 M px. Consensus shares are unchanged; at a threshold of 0.67 they are hard 0.49, set 0.20, unlabelled 0.31.
> - **dClimate patch baseline (E3 teacher)**, MobileNet-small at 2018, global split, recipe of `run_wudapt_e2_confirm.sh`:
>
>   | run | test κ | OA | F1 macro | κ_w | OAu | OAbu |
>   |---|---|---|---|---|---|---|
>   | `dclimate2018-v1.1-mobilenet-small-s0` | 0.6267 | 0.658 | 0.567 | 0.806 | 0.598 | 0.956 |
>   | `-s1` | 0.6290 | 0.660 | 0.556 | 0.801 | 0.647 | 0.946 |
>   | `-s2` | 0.6237 | 0.654 | 0.584 | 0.811 | 0.648 | 0.954 |
>   | **mean ± sd** | **0.6265 ± 0.0027** | 0.657 | 0.569 | 0.806 | 0.631 | 0.952 |
>
>   This is within the v2 band (0.639 ± 0.022). Under D0 it is the R0 reference for this product, not a comparison with cambridge.
> - **E3 teacher veto** (seed 0, `wudapt_teacher_veto.parquet`):
>   - τ = q0.10 of p(true) on 24,075 So2Sat val patches (2018) = **0.040**.
>   - **Vetoed: 23,360 / 115,026 scored train polygons (20.3%)**, twice the 10% that τ removes from So2Sat val. 2,304 polygons had no usable patch and are kept.
>   - The rate is flat over label years: 0.22 / 0.22 / 0.14 / 0.22 / 0.21 / 0.20 / 0.20 for 2018–2024 (2020 lower; 2025 has 5 polygons). There is no sign that later label years disagree more with a 2018 teacher.
>   - **The rate is strongly class-dependent**: LCZ 7 0.63, 13 0.56, 15 0.47, 12 0.36, 16 0.33, 2 0.25 vs 8 0.04, 17 0.04, 4 0.07, 14 0.08.
>     These are the classes the So2Sat teacher is weakest on and rarest in, so a global τ partly removes the teacher's blind spots rather than bad polygons.
>     The highest-veto AOIs are Mecca 0.78, Port Harcourt 0.76, Mashhad 0.58, Edmonton 0.55, Riyadh 0.47 and Lagos 0.42 (Africa / Asia-West: LCZ 7 / 15 / 16 heavy).
> - **Labels v3** (`report_v3.md`) = v2 with the veto. WUDAPT 287 → 254 M px (−12%). By class: LCZ 15 −53%, 7 −36%, 13 −31%, 2/3/12 −17/−18/−17%; 1, 4, 8, 11, 14, 17 within ±3%.
>   Consensus shares at 0.67 are unchanged (hard 0.51, set 0.20, unlabelled 0.30).
> - **All stage-1 gates decided (2026-10-27).** Decisions 1 and 4 below were resolved by the 2018 move and the deletions.
>   1. GATE S1.1: signed off; `data/global_split_design/` committed.
>   2. GATE S1.2: **set-similarity threshold 0.67** (user, 2026-10-27). Labels v5 are built at 0.67, so no rebuild was needed.
>   3. **New: the veto rule.** The options are:
>      - (a) the global τ as pre-registered (v3);
>      - (b) a per-class τ (the q0.10 of p(true) per class on So2Sat val), which would stop the veto concentrating on LCZ 7 / 13 / 15;
>      - (c) no veto (v2).
>
>      My recommendation is (b): LCZ 7 in African AOIs is exactly what WUDAPT is meant to add.
>
>      **(b) was chosen and built as labels v4 (2026-10-27)**, with `score_wudapt_teacher.py --tau-mode per_class` and `--reuse-scores` (`wudapt_teacher_veto_perclass.parquet`, `report_v4.md`). **It does not fix the LCZ 7 / 15 skew:**
>      - Per-class τ ranges from 0.008 (LCZ 13) to 0.31 (LCZ 11). τ_7 = 0.052 and τ_15 = 0.058 are both *above* the global 0.040: the teacher is not weak on So2Sat LCZ 7 / 15.
>      - Instead, WUDAPT LCZ 7 / 15 polygons score far below So2Sat ones (median p_label 0.029 / 0.042, vs a So2Sat q0.10 of 0.052 / 0.058). This is domain shift between So2Sat's and WUDAPT's LCZ 7 / 15, or WUDAPT label noise, and the teacher alone cannot tell which.
>      - Vetoed: 25,622 / 115,026 (22.3%; v3 20.3%). By class: 7 0.68, 15 0.63, 11 0.37, 16 0.30, 2 0.27; 13 0.03, 17 0.02, 6 0.08.
>      - WUDAPT px vs v2: total −12% (v3 −12%). LCZ 15 −67% (v3 −53%), 7 −32% (−36%), 11 −17% (−3%), 14 −10% (−2%); 13 −1% (−31%), 6 −1% (−12%), 12 −5% (−17%).
>
>      So per-class τ rescues 13 / 6 / 9 / 12, costs 11 / 14 / 8 / 10, and leaves 7 / 15 as they were.
>
>      **Veto vs So2Sat check (2026-10-27, `src/diagnostics/veto_vs_so2sat.py`, `veto_vs_so2sat.md`).**
>      - Method: every filtered WUDAPT core overlapping So2Sat **validation** patches by ≥ 0.05 km² (culture-10 val halves: never trained on, and where τ was set). 877 overlap, 843 are scored at 2018 with the same teacher input path. A polygon "agrees" when ≥ 50% of the overlap has the same So2Sat class (73% do).
>      - **Pooled, the veto does catch label disagreement.**
>
>        | | vetoed when agreeing | vetoed when disagreeing | share of vetoes that disagree |
>        |---|---|---|---|
>        | global τ | 6.1% | 28.3% | 62% |
>        | per-class τ | 8.0% | 33.3% | 59% |
>
>        AUC of low p for "disagrees" is 0.79. The two τ rules are about equal; global is marginally more precise.
>        Strong discrimination for LCZ 10 / 11 / 14 (AUC 0.89–0.97) and LCZ 3–6 (0.77–0.79).
>      - **LCZ 7: no discrimination (AUC 0.46, n = 29).**
>        - 32% of agreeing polygons are vetoed against 0% of the disagreeing ones.
>        - It tracks the city, not the label: Nairobi 0 / 14 agreeing vetoed (median p 0.41); Guangzhou 6 / 6 agreeing vetoed (p 0.02). Santiago's 6 disagreeing ones (So2Sat says LCZ 3) are kept.
>        - So the high training-set LCZ 7 veto (0.68, Africa / Asia-West) is most likely the teacher not recognising those regions' LCZ 7, not WUDAPT errors.
>      - **LCZ 15: too few to say (n = 8).** The 2 disagreeing polygons are vetoed and the 6 agreeing ones are not.
>      - Caveats: small n for 7 / 15; So2Sat (2016–17) has its own noise; WUDAPT label years are mostly later, so real change counts as disagreement.
>
>      **Labels v5 = current (2026-10-27).** Per-class τ, **LCZ 7 exempt** (`--exempt-classes 7`, `wudapt_teacher_veto_v5.parquet`, `report_v5.md`).
>      - Vetoed: 23,896 / 115,026 (20.8%).
>      - WUDAPT 253 M px (−12% vs v2). LCZ 7 5.26 M px, +11% vs v2: polygons of other classes that are vetoed stop out-voting LCZ 7 in the consensus. LCZ 15 stays at −68%.
>      - Consensus shares at 0.67: hard 0.50, set 0.21, unlabelled 0.30.

Run 2026-10-23/24 on branch `multitemporal/stage1`. OSM is deferred (the
2026-07-15 hold stands). **Scope was shrunk to fit the /maps quota**:
`/maps/acz25` has an 8 TiB CephFS quota with ~330 GB free, against the ~2.1 TB the
full stage-1 download needs (1.94 TB of embedding windows plus patches). What was
downloaded:

| item | size | used for |
|---|---|---|
| scales (only) of every planned window, all sources and label years | ~56 GB | S1.0.2 coverage, LCZ G / water check, S1.0.3 seams |
| embeddings of So2Sat culture-10 at 2017 (15 windows) | 50 GB | test A context; S1.0.4 identity |
| embeddings of 20 So2Sat training-city windows at 2017 | 53 GB | left over from the first fetch; kept |
| streamed patch samples (2,000 identity, 1,750 basis × 4 years, 3,875 G × 9 years) | ~15 GB | S1.0.4–S1.0.6 |
| label rasters for every window (compressed) | 0.3 GB | S1.2 |

Embeddings for WUDAPT train/val/test-B and for So2Sat training cities (and 2018)
are **not** downloaded. They are what stage-1 training needs, and they wait for quota.

## How the download is organised (S1.0.1)

`src/extract_label_windows.py` downloads only label footprints plus crop context, as
**windows** on each UTM zone's native 10 m lattice. Each window stores raw int8
embeddings and float32 scales (132 B/px), so it is bit-identical to the store.

| | So2Sat | WUDAPT |
|---|---|---|
| footprints | every patch of every city | polygons surviving the S1.2 hard filters, cores for > 1.5 km² |
| years | 2017 for all cities, plus 2018 for training cities | `clip(label_year, 2017, 2025)` |
| context buffer | 480 m (train), 640 m (culture-10) | 340 m (train), 640 m (val/test) |

- Excluded from the plan: test-A blocks, buffer-dropped polygons, and anything inside a non-sparse So2Sat city.
- Footprints are unioned per (source, AOI, year, zone), and connected components become chunk-aligned rectangles, merged when that wastes ≤ 25%.
- **The full plan is 28,583 windows on 1,996 AOIs: 14.7 Gpx, 1.94 TB.** Of that, 0.48 TB is So2Sat and 1.47 TB is WUDAPT, with 2021 the largest year at 0.46 TB.
- Labelled area is 120,800 km². Windows cover 12× that, mostly because of context around small polygons.
- A smaller eval buffer saves little: test-B goes from 384 GB to 305 GB at 340 m.
- **Pilot:** 4,828 Nairobi patches cut from a window are byte-identical (NaN-aware) to the streamed `extract_so2sat_embeddings.py` output. The 80 London UTM-30/31 straddlers differ only in NaN versus 0, from `merge_multi_crs`, and are ~99% nodata in 2017.
- **Integrity:** this CephFS mount sometimes zeroes the `.npy` header of a freshly written file. That happened in about half of all windows, under quota as well as over it. Data is never affected, so headers are rewritten on completion. `verify` re-reads random 32 px tiles plus tile (0,0) from the store and compares them byte for byte: 0 mismatches so far.
- **Quota incident:** the first full fetch pre-allocated sparse files, which CephFS counts at full size, and pushed `/maps/acz25` over quota. Every writer failed. Partial outputs were deleted and the fetcher now writes with pwrite under a quota guard.

## S1.0 — embedding sign-off (downloaded global v1.1, `tesserav1.1_dclimate`)

### S1.0.2 Coverage per AOI × year, and the water check
All 28,583 windows, measured from the stored scales (finite = valid). Tables: `…/v1.1-dclimate_windows/coverage_{,aoi_}shrunk.parquet`; AOI-years below 75%: `diagnostics/dclimate/aoi_years_below75.csv`.

| year | So2Sat labelled px valid | WUDAPT labelled px valid | AOI-years < 75% (So2Sat / WUDAPT) |
|---|---|---|---|
| **2017** | **0.715** | **0.680** | **22 / 51** · **166 / 401** |
| 2018 | 0.964 | 0.964 | 2 / 41 · 9 / 134 |
| 2019 | — | 0.980 | 11 / 381 |
| 2020 | — | 0.986 | 7 / 428 |
| 2021 | — | 0.984 | 13 / 1,012 |
| 2022 | — | 0.987 | 16 / 605 |
| 2023 | — | 0.986 | 8 / 355 |
| 2024 | — | 0.992 | 3 / 401 |

**The pre-registration (≥ 95% valid) fails for 2017 and passes for every other year.**

The store flags no year as incomplete (`geotessera:years_incomplete` is empty), so the 2017 gaps are unflagged.

**Culture-10 at 2017 (test A):**

| city | labelled px valid |
|---|---|
| Jakarta | **0.20** |
| Guangzhou | **0.45** |
| Mumbai | 0.84 |
| Sydney | 0.84 |
| Munich | 0.87 |
| Moscow | 0.95 |
| San Jose | 0.97 |
| Santiago | 0.98 |
| Tehran | 0.995 |
| Nairobi | 0.995 |
| **pooled** | **0.80** |

So2Sat training cities are 0.69 valid at 2017 and 0.96 at 2018. WUDAPT 2017 AOI-years, which include the ≤ 2016 labels clipped to 2017, are 0.65 (train), 0.64 (val) and 0.79 (test B) valid.

All AOI-years below 75% hold 59.5 M of 589 M labelled px. Split: 187 train, 35 test-B, 33 val, 2 test-A.

By region, Asia-Southeast (0.83), Asia-West (0.86) and Asia-East (0.89) are lowest; most of their loss is 2017.

**Water:** no pixel anywhere has +inf scales. LCZ G pixels are 0.72 valid in 2017, 0.89 in 2018, and 0.98–0.997 from 2019 to 2024.

So in this store water is **embedded**, and NaN means missing data. That contradicts geotessera's docstring ("NaN = water") and confirms the repo README. G is learnable; the 2017–18 G loss is the same gap pattern.

### S1.0.3 UTM-zone seams
**Decision: reject straddling crops by construction.** Each window lives in one zone, so no crop can cross a zone, and `merge_multi_crs` (B4) is never on the training or eval path.

The exposure is negligible:

- 945k of 589M labelled px (0.16%) lie within 480 m of a zone's nominal 6° edge, in 185 windows.
- 172k px (0.03%) lie beyond the edge; the zone arrays extend past it.

Crops there are cut short at the window edge, which the 75%-valid crop rule already handles. Seam checks at inference are deferred to S1.5.

### S1.0.4 Identity against the cambridge archive (`tesserav1.1_global`), 2017
1,672 culture-10 val/test patches were compared; 239 more had a different native shape.

| matched-channel r | best cross-channel r | std ratio (med / CV) | linear R² (held out / null) | L2-norm r |
|---|---|---|---|---|
| 0.659 | 0.664 | 1.31 / 0.19 | 0.750 / −0.029 | 0.861 |

These are **distinct products, partly sharing a basis**. Unlike the earlier v1.1 pairs (matched r ≈ 0), the channels largely correspond. The values still differ (std ×1.3, R² 0.75), consistent with the same model run on different inputs.

Under D0, **no past v1.1 number carries over**. The R0 baselines replace them.

### S1.0.5 Basis stability across years (downloaded product, 1,700 So2Sat training patches)

| 2017 vs | matched-channel r | best cross-channel r | std ratio (med / CV) | linear R² | L2-norm r |
|---|---|---|---|---|---|
| 2018 | 0.840 | 0.840 | 0.997 / 0.044 | 0.798 | 0.899 |
| 2021 | 0.809 | 0.809 | 1.017 / 0.055 | 0.761 | 0.849 |
| 2024 | 0.766 | 0.766 | 1.050 / 0.072 | 0.713 | 0.763 |

**One basis across years.** The best cross-channel match is always the matched channel, the scales agree, and correlation decays with the gap, which is what real change and acquisition drift look like.

No year is anywhere near r ≈ 0, so **no year is stopped**. The tool's "distinct products" label is the product-identity verdict and does not apply to year pairs.

### S1.0.6 Coarse drift on So2Sat LCZ G patches
3,875 G patches in 40 cities (`diagnostics/dclimate/g_drift.{md,csv}`). Per patch, the median is taken over pixels valid in both years. Columns give p10 / median / p90 across patches.

| year | valid px | cosine distance to 2017 | L2 distance to 2017 | L2 norm |
|---|---|---|---|---|
| 2017 | **0.71** | — | — | 12.4 / 14.1 / 19.9 |
| 2018 | 0.94 | 0.029 / 0.054 / 0.130 | 3.6 / 5.1 / 7.4 | 12.8 / 14.2 / 19.4 |
| 2019 | 0.94 | 0.030 / 0.057 / 0.125 | 3.6 / 5.1 / 7.7 | 12.5 / 14.1 / 19.3 |
| 2020 | 0.94 | 0.031 / 0.058 / 0.137 | 3.6 / 5.2 / 7.9 | 12.4 / 13.8 / 19.5 |
| 2021 | 0.94 | 0.033 / 0.062 / 0.131 | 3.8 / 5.2 / 8.1 | 12.4 / 14.0 / 19.6 |
| **2022** | 0.94 | 0.040 / **0.072** / **0.175** | 4.2 / 5.6 / 9.2 | 12.3 / 14.2 / 19.7 |
| 2023 | 0.94 | 0.031 / 0.064 / 0.152 | 3.6 / 5.3 / 9.0 | 12.2 / 13.7 / 19.5 |
| 2024 | 0.94 | 0.032 / 0.063 / 0.168 | 3.7 / 5.3 / 9.5 | 12.3 / 13.8 / 20.2 |
| 2025 | 0.94 | 0.032 / 0.063 / 0.142 | 3.7 / 5.3 / 8.1 | 12.2 / 13.7 / 19.0 |

- **No magnitude drift:** the norm is stable across years, so year matching does not mix embeddings on different scales.
- Distance to 2017 is flat for 2018–21, **steps up in 2022**, the first full year without Sentinel-1B (median +16%, p90 +34% over 2021), then eases in 2023–25. Report 2021→22 separately in stage 2, as planned.
- **2017 is the incomplete year.** Only 71% of G-patch pixels are valid, against 94% in every other year; this matches the known unflagged 2017 gaps, e.g. London 46%. Test A is scored at 2017, so its coverage matters; see S1.0.2.
- Water is embedded, not NaN, in ~94% of G pixels from 2018 on.

## S1.1 — splits (`data/global_split_design/`, real WUDAPT, Beck 2023 1 km Köppen)

Two fixes were needed before the real run:

1. `load_wudapt` now uses the shared stage-1 hard filters, with QC step 1 re-derived on true area, and keeps a stable `pid` (the row in the cleaned parquet).
2. AOIs with no ISO (the 1,001 `rural:` cells) take the country of the nearest GUPPD area. They had all fallen into an "Unknown" region with no map-target share.

The per-AOI conflict input is the polygon-level `nbr_conflict` rate from the QC parquet. 317 of 1,162 AOIs exceed 0.40 and are therefore ineligible for val/test.

| split | AOIs | blocks | km² |
|---|---|---|---|
| test A (culture-10) | 29 | 10 | 12,631 |
| **test B** | 319 | **158** | 24,447 |
| val | 288 | 150 | 13,418 |
| train | 1,578 | 1,007 | 153,091 |

- Test B: stratum L1 0.30 and distance KS 0.35 against the 5,558 GUPPD targets. Class and year-bin deficits are 0.
- Val: L1 0.45, KS 0.31, size error 0.18.
- The 20 km buffer drops 45,967 training polygons (24,185 km²).
- 12,709 revisit pairs fall in val/test, 1,295 of them with a class change.
- Under-represented in both held-out sets because the labels are scarce: Asia-Southeast A (test B 3.3% vs map 9.5%), Asia-South A/C, and America-North D.

**GATE S1.1 — awaiting your sign-off.** `polygon_split.parquet`, `design_config.json` and `design_report.md` are written but not committed.

## S1.2 — labels (`build_multitemporal_labels.py`, report `diagnostics/multitemporal_labels/report_v1.md`)

- Labels sit pixel-aligned on the windows and are stored as `labels.npz` (bitmask, weight, source, pid).
- WUDAPT consensus is voted **within each label year**. Sets are admitted only when every pair has Bechtel similarity ≥ 0.67.
- Weight = `w_qc·w_acc·w_size` × consensus confidence, with `w_time` = 1.
- So2Sat patches clear WUDAPT pixels under them (120k px). So2Sat itself is hard, at weight 1.

**WUDAPT attrition (polygons):** 634,448 → qc1 330,968 → ≤ 100 km² 330,569 → oa ≥ 0.5 291,136 → quarantine 288,838 → minus test-A blocks 270,920 → minus 20 km buffer 224,953 → minus non-sparse So2Sat cities 170,955.

The 100 km² cap removes only 399 polygons, but they hold 185,000 km².

**Inventory:** So2Sat 173 M px; WUDAPT 288 M px.

- WUDAPT dominates the natural classes and 3/6/9/15. So2Sat dominates 8 and 17.
- Africa contributes 61 M WUDAPT px, mostly 2019–21.
- Label years ≤ 2016 (≈ 3,500 km² of cores) are clipped to 2017.

**Consensus shares by similarity threshold** (417 M voted px; open decision 5):

| threshold | hard | set | unlabelled |
|---|---|---|---|
| off | 0.496 | 0.453 | 0.051 |
| 0.5 | 0.496 | 0.306 | 0.198 |
| **0.67** | 0.496 | 0.196 | 0.308 |
| 0.8 | 0.496 | 0.074 | 0.430 |

At 0.67, about a quarter of all voted pixels move from a set to unlabelled, uniformly across regions (0.22–0.31).

**So2Sat vs WUDAPT agreement** (diagnostic only; area-weighted where they overlap):

- 0.85–0.98 in most cities, e.g. Wuhan 0.87, Berlin 0.94, Paris 0.98.
- Lowest: Cairo 0.51, Rawalpindi 0.63, Lisbon 0.64, Mumbai 0.65, Tokyo 0.70, Changsha 0.71.
- Per-author table: `agreement_author.csv`.

**Not yet applied: the E3 teacher veto.** It needs a v1.1-dClimate patch classifier, which needs So2Sat training-city embeddings, which are deferred with the quota. The builder already takes `--veto` and only re-labels (minutes).

**GATE S1.2 — decided 2026-10-27:** labels v5 (per-class veto, LCZ 7 exempt), set-similarity threshold 0.67.

## GATE S1.0 summary

| check | result |
|---|---|
| cache size / download | full plan 1.94 TB (does not fit the quota); shrunk set stored and verified (above) |
| coverage (S1.0.2) | **2017 fails** (≈ 0.70 labelled-valid; Jakarta 0.20, Guangzhou 0.45); 2018–2024 pass (0.96–0.99) |
| zone seams (S1.0.3) | straddling crops impossible by construction; 0.16% of labelled px near an edge |
| identity vs cambridge (S1.0.4) | distinct products, partly shared basis (matched r 0.66, R² 0.75): past v1.1 numbers do not carry over |
| basis across years (S1.0.5) | one basis (matched r 0.84 / 0.81 / 0.77 for 2018 / 2021 / 2024): no year stopped |
| G drift (S1.0.6) | no norm drift; 2022 step (Sentinel-1B loss); 2017 only 71% valid |

## Decisions needed

1. **2017 gaps.** Choose how years are assigned. Each option stays within one product (D0); no other product is used.
   - **(a)** Score test A at 2018 instead of 2017. That is still within So2Sat's 2016–18 imagery (D3), and needs the culture-10 2018 windows (~50 GB).
   - **(b)** Train So2Sat on 2018 only, or on 2017 and 2018 with the 75%-valid crop rule dropping gappy crops.
   - **(c)** Clip WUDAPT labels from ≤ 2017 to 2018 rather than 2017.
2. **GATE S1.1:** sign off and commit `data/global_split_design/`. That includes the polygon-level `nbr_conflict` rate as the eligibility input, which leaves 317 of 1,162 AOIs ineligible.
3. **GATE S1.2:** the label build, and the set-similarity threshold (0.67 sends 25% of voted pixels to unlabelled; 0.5 sends 15%).
4. **Quota.** About 1.8 TB more is needed for the training and test-B/val embeddings. The patch-classifier baseline, the E3 veto and the R0/R1 rungs all wait on it.

## S1.3 — segmentation ladder: pre-registration (2026-10-27, before any ladder run)

Code:
- `src/datasets/multisource_seg.py`: sparse label index, hierarchical crop sampler, cached eval crops;
- `src/training/multisource.py`: task, `marginalized_ce`, R5a / R5b;
- `src/training/polygon_eval.py`: scoring;
- `src/train_multisource_seg.py`: entry point.

Labels: v5. Embeddings: `tesserav1.1_dclimate` label windows.

**Recipe, fixed for every rung:**
- Crops are 96 px for So2Sat and 64 px for WUDAPT. A crop is kept only with ≥ 200 loss pixels (1 px eroded, finite, weight > 0) and ≥ 75% finite embedding.
- Each polygon or patch is used at most 5 times per epoch.
- An epoch is 20,000 crops, in batches of 32 that each hold a single source.
- Sampling: source mix So2Sat / WUDAPT 0.45 / 0.55 (the plan's 40 / 50 / 10 renormalised, because OSM is deferred), unless the sweep below changes it. Then AOI ∝ labelled px^0.4, then class ∝ train frequency^−0.5, then a uniform anchor.
- Loss: `marginalized_ce` with sqrt-inverse-frequency class weights (a set pixel counts 1/|S| per member), times the per-pixel source × polygon weight.
- Augmentation: random dihedral transform. Optimiser: Adam + cosine, weight decay 1e-4.
- Early stopping on **pooled val polygon kappa_w**: patience 10, min 10 epochs, max 50.

**Scoring:**
- One 96 px crop per unit, centred on it, with 8-fold dihedral TTA at test.
- WUDAPT polygons (val, test B): majority of the polygon's 1 px eroded pixels, against its hard class. Set-correct is also reported.
- So2Sat (test A): every culture-10 *testing* patch, with the softmax averaged over its footprint box.
- Per-city kappa needs ≥ 10 units in that city. The headline is the mean city kappa with a city-bootstrap 95% CI (2,000 resamples).

**Keep rule** (unchanged from the plan): a rung is kept if test-B mean city kappa rises by more than its CI half-width or by ≥ 0.01, **and** test A drops by no more than 0.01. R5 is kept only if test-B kappa_w rises **and** pooled unweighted test-B kappa falls by no more than 0.01.

**Deviations from PLAN S1.3, and why:**

| Plan | Here | Why |
|---|---|---|
| R0: re-score old FCN8 / U-Net; So2Sat seg baseline at 2017 | dropped; it is R1 | The old products' extractions were deleted on 2026-10-26, and the plan marks them reference-only (D0). So2Sat is at 2018 only after the move to 2018. |
| R1: So2Sat at 2017 + 2018 | So2Sat at 2018 | 2017 is ~70% valid; decision of 2026-10-26. |
| Test A at 2017 | Test A at 2018 | Same decision. |
| R3 / R6 (OSM) | not run | OSM hold (2026-07-15). |
| Sweeps (LR, source mix, R5) on 5 grouped CV folds | on the val blocks | One run per setting instead of five. Val is a held-out block set, never test. *(Corrected 2026-10-28: this row first said the split design has no CV folds. It does: `blocks.parquet` has folds 0–4 on the train blocks. Only the reason was wrong; the sweeps stand as run.)* |
| α / β sweep | fixed at α 0.4, β 0.5 | Inside the plan's ranges. One factor per rung. |

**Run order** (one T4; each sweep picks by `val_tta_kappa_w`):
1. LR sweep: FCN8 small, R1, lr ∈ {1e-4, 3e-4, 1e-3}, seed 0.
2. **R1**: U-Net small, 3 seeds.
3. Source-mix sweep: FCN8 small, R2, So2Sat / WUDAPT ∈ {0.30 / 0.70, 0.45 / 0.55, 0.60 / 0.40}, seed 0.
4. **R2**: U-Net small, 3 seeds; then U-Net medium, 1 seed.
5. **A1**: R2 with every training crop read at 2024 (0.93 TB of 2024 windows fetched for this), U-Net small, 3 seeds.
6. R5 choice: FCN8 small on R2 with ε ∈ {0.05, 0.1} (R5a) and λ ∈ {0.1, 0.3} (R5b), seed 0. The winner has the highest val kappa_w among settings whose val kappa is within 0.01 of the FCN8 R2 reference. **R5**: the winner on U-Net small, 3 seeds.

### Amendment 1 (2026-10-27, after the LR sweep, before any ladder rung)

**What prompted it.** The three LR-sweep runs scored test A at κ 0.36–0.41, far below the dClimate patch classifier (0.627). Patch boxes are aligned (99.98% carry their own label), so this is not a scoring bug. The model over-predicts rare classes: LCZ 10 is 18.4% of predictions against 3.8% of labels, and 2,316 LCZ 8 patches are called 10. The registered recipe balances classes **twice**, through the class-stratified sampler (β = 0.5) and through the sqrt class weights. The problem was **seen on test A**, so the fix below is chosen on validation only, and test numbers played no part in the choice.

**New validation set: val A.** These are So2Sat culture-10 *validation* patches (24,075), scored like test A. It is the So2Sat counterpart of the WUDAPT val blocks. The three LR runs were re-scored with it (`--rescore`); it ranks them the same way (lr 1e-3 first).

**Diagnostics** (FCN8 small, R1, lr 1e-3, seed 0; one factor each):

| Run | WUDAPT val κ_w | WUDAPT val κ | val A κ_w | val A κ | Mean κ_w | Mean κ |
|---|---|---|---|---|---|---|
| Registered (β 0.5 + class weights) | 0.6846 | 0.4580 | 0.6763 | 0.4103 | 0.6805 | 0.4342 |
| β = 0, class weights kept | **0.7317** | **0.5450** | 0.7198 | 0.4967 | 0.7258 | 0.5209 |
| β = 0.5, no class weights | 0.7230 | 0.5264 | **0.7391** | **0.5408** | **0.7311** | **0.5336** |

Both fixes gain about 5 κ_w over the registered recipe. The two val sets disagree on which fix is better, and by single-seed margins.

**Decisions** (user, 2026-10-27):
1. **Selector.** Every sweep picks by the **mean of WUDAPT val κ_w and val A κ_w** (`val_tta_kappa_w`, `val_A_kappa_w`). The R5 "val κ within 0.01" guard uses the mean of the two unweighted κ. R2 trains on both sources, so a selector that sees only one of them is lopsided.
2. **Recipe.** β = 0.5 sampler with **no class weights** (`--class-weight-power 0`) wins on that selector. It replaces the sqrt class weights on every rung.
3. **LR stays 1e-3.** The sweep is not re-run: lr 1e-3 won on both val sets under the old recipe. It is the grid's upper edge, which is noted as a limitation.
4. **New run names.** Ladder runs are renamed `s13b-*`. The `s13-*` runs stay on disk as the record of the registered recipe.

Early stopping, the keep rule, test sets and everything else are unchanged.

## GATE S1.3 — ladder readout (2026-10-28)

All 20 `s13b-*` runs finished cleanly (2026-10-27 15:05 → 2026-10-28 07:35). Each U-Net small rung has 3 seeds; cells are seed mean ± sd. The test-B CI half-width is the city-bootstrap 95% CI half-width, averaged over seeds. Evaluation is always at the label year; A1 changes only the training inputs.

**Sweeps** (FCN8 small, seed 0; selector = mean of WUDAPT val κ_w and val A κ_w):
- Source mix: 0.30/0.70 → 0.776, **0.45/0.55 → 0.805**, 0.60/0.40 → 0.790. The registered default wins.
- R5: the val-κ guard (within 0.01 of the R2 FCN8 reference, mean κ 0.6154) was passed only by ε = 0.1 (0.6070). ε 0.05, λ 0.1 and λ 0.3 fell 0.010–0.015 short. So ε = 0.1 went forward, by elimination; it had the lowest mean κ_w of the four (0.7947–0.7969, all below the reference 0.8054).

| Metric | R1 (So2Sat) | **R2 (+WUDAPT)** | R2 U-Net medium (1 seed) | A1 (train at 2024) | R5a ε 0.1 |
|---|---|---|---|---|---|
| WUDAPT val κ_w | 0.700 ± 0.005 | 0.795 ± 0.008 | 0.785 | 0.786 ± 0.003 | 0.793 ± 0.005 |
| val A κ_w | 0.739 ± 0.026 | 0.827 ± 0.025 | 0.806 | 0.817 ± 0.006 | 0.826 ± 0.017 |
| **test B mean city κ** | 0.407 ± 0.008 | **0.530 ± 0.007** | 0.512 | 0.531 ± 0.011 | 0.534 ± 0.009 |
| test B CI half-width | 0.026 | 0.026 | 0.027 | 0.026 | 0.026 |
| test B κ (pooled) | 0.472 ± 0.010 | 0.591 ± 0.007 | 0.577 | 0.591 ± 0.011 | 0.592 ± 0.014 |
| test B κ_w | 0.683 ± 0.010 | 0.791 ± 0.001 | 0.782 | 0.783 ± 0.007 | 0.792 ± 0.006 |
| test B set-acc | 0.543 ± 0.016 | 0.656 ± 0.011 | 0.648 | 0.661 ± 0.008 | 0.657 ± 0.015 |
| **test A κ** | 0.541 ± 0.042 | **0.654 ± 0.018** | 0.614 | 0.612 ± 0.033 | 0.643 ± 0.043 |
| test A κ_w | 0.759 ± 0.017 | 0.841 ± 0.013 | 0.817 | 0.815 ± 0.006 | 0.830 ± 0.016 |
| test A mean city κ | 0.526 ± 0.042 | 0.641 ± 0.019 | 0.599 | 0.599 ± 0.033 | 0.629 ± 0.043 |

**Paired city bootstrap** (seed-averaged per-city κ, 2,000 resamples; test B has 242 cities, test A 10):

| Contrast | test B Δ mean city κ [95% CI], cities won | test A Δ mean city κ [95% CI], cities won |
|---|---|---|
| R2 − R1 | +0.122 [+0.106, +0.138], 202/242 | +0.115 [+0.067, +0.164], 10/10 |
| A1 − R2 | +0.002 [−0.009, +0.012], 112/242 | −0.042 [−0.077, −0.010], 1/10 |
| R5 − R2 | +0.005 [−0.004, +0.014], 121/242 | −0.012 [−0.035, +0.024], 1/10 |
| medium − small (R2) | −0.016 [−0.029, −0.003], 102/242 | −0.041 [−0.078, −0.001], 2/10 |

**Keep-rule verdicts:**
- **R2: KEPT.** Test B mean city κ rises 0.123, against a CI half-width of 0.026 and the 0.01 floor. Test A rises 0.113 rather than dropping. WUDAPT helps the So2Sat test cities as well as its own blocks: all 10 test-A cities improve.
- **R5 (ε 0.1): NOT KEPT.** On the letter of the R5 clause, test B κ_w rises by 0.0002 and pooled test B κ does not fall. But the general rule fails: the test B city-κ gain of 0.004 is below both the CI half-width and the 0.01 floor, and test A drops 0.011, past the 0.01 guard. The gain is noise.
- **Capacity:** U-Net medium is worse than small on both test sets. Stay at small.
- **A1 readout (the multitemporal question):** On WUDAPT test B, training at 2024 instead of the label year changes nothing (+0.002). On So2Sat test A, which is scored at 2018, it costs 4.2 κ (CI excludes 0; 9 of 10 cities lose).
  - The cost shows only where train and test years differ by about 6 years. WUDAPT test B spans many label years, and those are scored at their own label year.
  - Read this as **"matching the training year to the label year matters when the test year is fixed"**, not as a general temporal-drift magnitude. Test A has 10 cities, so the CI is wide.

**Against the dClimate patch classifier** (MobileNet-small, 2018, test κ 0.6265 ± 0.0027): R2 segmentation scores test A κ 0.654 ± 0.018. That is over the same culture-10 testing patches (24,170 of 24,188 scored), but via a soft-mean over the patch box rather than a patch classifier. The gap (+2.7 κ) is about 1.5 seed sd, so: **on par or slightly better**, not a claimed win.

**Stage-1 model: R2, U-Net small, So2Sat/WUDAPT 0.45/0.55, β 0.5, no class weights, lr 1e-3.**

## S1.4 — evaluation: pre-registration (2026-10-28, before any S1.4 run)

The stage-1 recipe is **R2** (GATE S1.3): U-Net small, So2Sat/WUDAPT 0.45/0.55, β 0.5, no class weights, lr 1e-3. Its map model is the **3-seed softmax ensemble** (`--ensemble`, run `s14-r2-ens3`), scored exactly like a single run. Each member keeps its own channel normalisation.

**Comparators, on the same units** (D5: reported, never used):
- **Patch classifier**: the dClimate MobileNet-small, 3 seeds (the E3 teacher's run family), on the test-B polygons at their label year.
  - It sees 33 px patches at the pole of inaccessibility plus 4 random interior points of each polygon's footprint, with dihedral TTA.
  - The polygon prediction is the argmax of the mean probability. That is the polygon-level analogue of its patch use.
  - It scores per seed and as a 3-seed ensemble. Polygons it cannot score (no usable patch) are reported, and the comparison is also given on the polygons both models score.
  - On test A, its number is the existing 0.6265 ± 0.0027.
- **Demuzere et al. 2022 global LCZ map** (100 m, a ~2018 product): the majority class over each test-B polygon footprint and each test-A patch box. It goes in a separate "external products" table. Note its training overlap with WUDAPT up to Dec 2021.

**Breakdowns** (test B, from the same predictions): mean city κ with a city-bootstrap CI, per region, per Köppen main group, and per label-year bin (`ybin` of `polygon_split.parquet`). Cells need ≥ 3 cities to get a CI.

**LORO / LOKO** (R2 recipe, seed 0, one run each):
- Drop every training AOI of the group, So2Sat cities included.
- Early stopping uses only val polygons outside the group.
- Class frequencies for the sampler stay the full-train ones.
- Runs:
  - **LORO**: the 8 regions with ≥ 17 test-B AOIs: Africa, America-North, America-South, Asia-East, Asia-South, Asia-Southeast, Asia-West, Europe. America-Central and Oceania have only 2 test-B AOIs each, so they are not run.
  - **LOKO**: Köppen A, B, C, D. E and O have no test-B AOIs.
- Readout: the held-out group's test-B mean city κ (and test A where the group holds test-A cities). It is compared with R2 on the same cities: the 3-seed mean, and seed 0 alone. The gap is the cost of never having seen the group.

**GATE S1 go criteria: the plan's, adopted unchanged.**
1. Test-B mean city κ of the recipe ≥ the patch classifier's on the same polygons.
2. Test A within 0.03 of the patch classifier.
3. No region in test B with κ < 0.3 unless explained (e.g. by label scarcity in the S1.2.4 inventory).

They are judged on the 3-seed means. The ensemble is reported alongside.

## GATE S1 — readout (2026-10-28)

Full tables: `diagnostics/multitemporal_s14/report.md` (`src/diagnostics/s14_report.py`). Runs: `s13b-r2-unet-small-s{0,1,2}` (R2), `s14-r2-ens3` (ensemble), `s14-patchclf-*`, `s14-demuzere2022`, `s14-loro-*`, `s14-loko-*`.

### S1.4 — evaluation

| Model (test B: 17,335 polygons both models score) | test B mean city κ | test B κ | test B κ_w | test A κ |
|---|---|---|---|---|
| **R2 segmentation, 3 seeds** | **0.531 ± 0.007** | 0.592 ± 0.007 | 0.793 | **0.654 ± 0.018** |
| Patch classifier (dClimate MobileNet-small), 3 seeds | 0.457 ± 0.011 | 0.511 ± 0.009 | 0.709 | 0.6265 ± 0.0027 |
| R2, 3-seed ensemble | 0.549 [0.523, 0.573] | 0.612 | 0.806 | 0.675 |
| Patch classifier, 3-seed ensemble | 0.489 [0.461, 0.514] | 0.539 | 0.730 | – |
| *External:* Demuzere 2022 map | 0.486 [0.455, 0.517] | 0.564 | 0.734 | 0.601 |

- Segmentation beats the classifier in **every** region and Köppen group (by 0.03–0.16 mean city κ). It is above the Demuzere map everywhere except America-Central.
- The weak strata are Africa (0.427), Asia-South (0.433), Asia-West (0.428), and Köppen A (0.402) and B (0.446). Europe (0.662) and America-North (0.632) are the strong ones.
- By label year, the model is flat from 2017 to 2025 (0.527 / 0.537 / 0.535). The ≤ 2016 polygons, scored on 2017 embeddings, are lower (0.444).

**LORO / LOKO** (seed 0, group held out of training and early stopping; gap = held-out κ − R2 3-seed mean on the same cities):

| Held out | gap | | Held out | gap |
|---|---|---|---|---|
| Africa | −0.090 | | Asia-Southeast | +0.009 |
| America-North | −0.045 | | Asia-West | +0.010 |
| America-South | −0.002 | | Europe | −0.056 |
| Asia-East | −0.047 | | Köppen A | −0.020 |
| Asia-South | +0.000 | | Köppen B | −0.033 |
| | | | Köppen C | −0.061 |
| | | | Köppen D | −0.111 |

- Never seeing a region costs 0 to 9 κ.
- Africa (−9.0) and cold climates (D, −11.1) depend most on their own labels.
- Asia-South, Asia-Southeast and Asia-West lose nothing, so their low scores are not a training-coverage problem.
- Even held out, every region except Africa stays at or above the classifier trained *with* it. Held-out Africa is 0.336, against the classifier's 0.354.

### S1.5 — maps

**S1.5.1 pooling and resolution: deviation from the expected answer.**
- `coarsen_bakeoff.py` was run on the R2 3-seed ensemble, culture-10 **validation** patches, 2018, `--target-res 320 100`.
- Results (mean κ over 10 cities):

| | soft | gaussian | majority |
|---|---|---|---|
| 100 m | 0.628 | **0.640** | 0.626 |
| 320 m | 0.643 | 0.643 | 0.642 |

- At 100 m, `gaussian` beats `soft` in 7 of 10 cities. The gains are up to +0.033 (Santiago +0.033, Guangzhou +0.031, Tehran +0.025, Nairobi +0.021); the worst case is −0.008 (Mumbai).
- 320 m is only +0.003 better than 100 m gaussian, and 320 m is the reference patch size itself.
- **Decision: 100 m, `--aggregate gaussian`.** The plan expected `soft`; the data does not confirm it.

**S1.5.2 temperature.**
- Fitted on val B + val A without TTA: T = 0.912 (`s14-r2-ens3-calib/temperature.json`).
- NLL 0.955 → 0.952; ECE 0.042 → 0.018.
- T is used only for the maps' probability volumes. No calibrated metric is reported, so the leave-one-city-out fit was not needed.

**S1.5.3 maps: scope reduced (user, 2026-10-28).**
- The full 2024 run over all ~1,250 AOIs is on hold. Instead, 20 maps were made with `run_multitemporal_s15.sh`, output in `${DATA_DIR}/output/lcz_multitemporal/maps/stage1/`.
  - 5 culture-10 cities (Nairobi, Munich, Mumbai, Jakarta, Santiago) at 2018 and at 2024.
  - The top urban test-B AOI per region at 2024: Dar es Salaam, Río Piedras (San Juan), Phoenix, Aracaju, Suzhou, Ardakan, Surabaya, Ankara, Dortmund, Adelaide.
- Each map has a 100 m label, a 10 m sidecar, confidence, and a uint8 probability volume.
- Visual QA: city structure is plausible (Nairobi CBD/Industrial Area as LCZ 8, the national park as bush and low plants; Phoenix as LCZ 3 with desert scrub).

**Seams at the 0.1° cell edges (the S1.0.3 deferred inference check): found.**
- On the 10 m maps, the class-change rate across cell edges was compared with lines at 0.01–0.09° offsets.
- The median ratio is 1.09. Dar es Salaam is 2.57, Nairobi 1.4 and Ankara 1.27 (`maps/stage1/seam_check.csv`). At 10 m they are visible as straight cuts.
- Cause: `infer_roi` opens each virtual cell on its own, so pixels near a cell edge are predicted with no context across it. The zone store is continuous, so this is avoidable.
- **Proposed fix before any multi-year mapping:** read each virtual cell with a ~64 px halo from the zone store, and accumulate only the core.
- The bake-off numbers above include the seams.

### Criteria

1. Test-B mean city κ: segmentation 0.531 ≥ classifier 0.457 on the same polygons. **PASS.**
2. Test A: 0.654 vs 0.6265, above the classifier. **PASS.**
3. America-Central is 0.272 (< 0.3). **Explained by label scarcity:**
   - It has 398 train polygons (0.17% of train) and 377 val polygons, with no So2Sat city.
   - Test B has 2 cities and 43 scorable polygons, too few for a CI.
   - The classifier is lower (0.192) and the Demuzere map similar (0.299).
   - Every other region is ≥ 0.427. **PASS (explained).**

A1 readout (from GATE S1.3): training at 2024 instead of the label year does not change test B (+0.002) but costs 4.2 κ on test A at 2018. Year-matched training inputs matter for So2Sat.

**GATE S1: all three go criteria are met. Stage 2 awaits the user's go-ahead.**
