# S2.5 — the change bar of the yearly-map smoothing, set from data (2026-11-09)

Script: `src/diagnostics/s25_hmm_calibration.py` (`null`, `calibrate`, `maps`, `figures`).
Library: `utils.lcz_temporal` bar decoding (`viterbi(..., bar=)`, `penalty_scores`,
`critical_bar`), `temporal_maps.py --bar`; tests in `tests/test_lcz_temporal.py`.
Outputs: `${DATA_DIR}/output/lcz_multitemporal/hmm_calibration/` (`null_obs.parquet`/`null_p.npy`,
`calibration_{curves,bars,years}.csv`, `maps_{curve,settings}.csv`, `maps_preds.parquet`,
`maps/<aoi>_critical_bar.tif`, `figs/<aoi>_bars.png`). The small tables are copied to
`diagnostics/multitemporal_s25/hmm_calibration/`.

## What is calibrated

The S2.4 HMM keeps a class with probability `stay` (0.6) and splits `1 - stay` evenly over
the class's plausible moves. A move's penalty, log(P(stay) / P(move)), therefore depends on
how many moves the class happens to have: 1.1 nats for 3 → E/F (2 moves), 2.8 for B or
D → built (11), 3.2 for water (16).

**Bar decoding** charges every plausible move the same bar *c* (any other move
*c* + log 1000). A cell changes class only where the evidence for the new class, summed
over the years after the change, exceeds *c*; ×e^c in probability-ratio terms (bar 1 = ×3,
2 = ×7, 3 = ×20). The move set (`growth`), the 9 ha rule and the emissions are unchanged.
`critical_bar` gives, per series, the largest bar at which its path still changes
(exact; the decoded path changes iff *c* < critical bar, tested).

## The null: ground that did not change 2018–2025

Val/test units only (never trained on), stable in all 8 years. A unit counts once.

| null | what | map cells (15 areas) | unit series (global) |
|---|---|---|---|
| v2 | GATE S2.1 rules: R1 water, R2 built LCZ 1–8, R3 park/cemetery/aerodrome | 1,055 units (690 water, 355 built, 10 natural) | 1,602 (924 water, 558 built, 120 natural) |
| v1-only | stable before the GATE S2.1 tightening, not after: LCZ 9/10 and industrial, vetoed water | 488 (484 built) | 627 (536 built) |
| verified | the user's S2.1 imagery check | — | 229 unchanged, 18 changed (with all 8 years) |

v1-only is **pessimistic**: the user's check found real change among those units (why the
gate dropped them). It is also the only null for the urban fringe (sparsely built 9,
industry 10), where both real change and drift concentrate. OSM cannot vouch for
vegetated ground, so natural classes are thin (130 units).

## False change against the bar

Share of null units whose decoded path changes (%):

| null | units | bar 0.5 | 1.0 | 1.5 | 2.0 | 3.0 | current |
|---|---|---|---|---|---|---|---|
| map cells, v2 built | 355 | 1.43 | 0.07 | 0 | 0 | 0 | 0 |
| map cells, v1-only built (fringe) | 484 | 11.1 | 3.71 | 1.30 | 0.12 | 0 | 0.06 |
| series, v2 built | 558 | 1.08 | 0.36 | 0.36 | 0.18 | 0 | 0.18 |
| series, v2 natural | 120 | 0.83 | 0 | 0 | 0 | 0 | 0 |
| series, v1-only built (fringe) | 536 | 9.70 | 5.04 | 2.05 | 1.49 | 1.12 | 1.12 |
| series + verified unchanged, built + natural | 799 | 1.97 | 0.74 | 0.49 | 0.25 | 0 | 0.37 |
| water (v2, map and series) | 1,614 | ≤ 0.11 | 0 | 0 | 0 | 0 | 0 |

**Bar at a target false-change rate** (nats; 95% CI from resampling areas):

| null | 0.5% | 1% | 2% | 5% |
|---|---|---|---|---|
| map cells, v2 built | 0.75 [0.03, 0.89] | 0.59 [0.00, 0.75] | 0.46 [0.00, 0.65] | 0.26 [0.00, 0.37] |
| map cells, v1-only built | 1.74 [0.91, 1.90] | 1.51 [0.61, 1.69] | 1.30 [0.46, 1.40] | 0.87 [0.01, 0.90] |
| series, v2 built | 0.87 [0.41, 2.32] | 0.53 [0.10, 1.75] | 0.23 [0.00, 0.68] | 0.00 [0.00, 0.20] |
| series, v2 natural | 0.62 [0.17, 0.62] | 0.35 [0.00, 0.62] | 0.34 [0.00, 0.62] | 0.00 [0.00, 0.35] |
| series, v1-only built | 4.39 [1.79, 4.87] | 3.12 [1.49, 4.52] | 1.51 [0.85, 4.20] | 1.01 [0.43, 1.18] |
| series + verified unchanged | 1.46 [0.53, 2.32] | 0.90 [0.38, 1.75] | 0.50 [0.18, 0.92] | 0.08 [0.00, 0.35] |

- On ground S2.1 vouches for, drift alone rarely beats a bar of ~1 nat. Built and natural
  ground behave alike, so one bar for every move is supported. Water never changes.
- The fringe needs 1.5 (map cells) to 3.1 nats (unit series) for 1%. On the 311 v2 units
  seen both ways, the change evidence of map cells and unit series correlates at r = 0.94.
- **2022:** on fringe map cells, the fake changes cluster in 2022 at low bars (70 of 162 at
  0.5, 22 of 49 at 1.0; the Sentinel-1B step of S2.2) and nearly vanish at 2.0 (4 cells).

**Recall** on the user's 18 verified changes: 39% at bar 0.5, 28% at 1.0, 22% from 1.5 to
3.0 (current 17%). Most verified changes give little evidence at any bar; the model does
not see them.

## What the bar does to the maps (27 areas, 9 ha rule)

Median share of cells changing 2018–2025 (%):

| | bar 0.5 | 1.0 | 2.0 | 3.0 | current |
|---|---|---|---|---|---|
| 15 representative areas | 3.43 | 1.75 | 0.62 | 0.36 | 0.41 |
| 12 enriched areas | 10.4 | 7.48 | 5.46 | 4.24 | 4.63 |

| area | 0.5 | 1.0 | 2.0 | 3.0 | current |
|---|---|---|---|---|---|
| Nairobi | 8.52 | 4.79 | 2.04 | 0.95 | 1.25 |
| Dar es Salaam | 3.78 | 2.25 | 0.94 | 0.42 | 0.50 |
| Munich | 0.12 | 0.07 | 0.02 | 0.01 | 0.02 |
| Phoenix | 4.81 | 3.55 | 2.31 | 1.59 | 1.84 |
| Suzhou | 6.56 | 4.07 | 2.08 | 1.19 | 1.76 |
| Cairo NAC | 16.7 | 14.0 | 10.3 | 7.78 | 8.25 |
| Dhaka Purbachal | 24.9 | 17.9 | 8.60 | 4.35 | 5.08 |

Per area: `maps_settings.csv`; full curves (bar 0–6 by 0.1, with and without the 9 ha
rule): `maps_curve.csv`. The exact decode of the current setting reproduces the product
maps in all 27 areas.

- **Kinds of change** (representative areas): urban expansion is 60% of changed cells at
  bar 0.5 and 79% at bar 3; single-year excursions and natural swaps disappear as the bar
  rises. The current setting keeps more built → built (18%) and demolition (5%) change,
  because its demolition penalty is only 1.1 nats.
- **Years:** 2022 holds 18% (bar 0.5) to 29% (bar 3) of first changes, the largest share at
  every bar.
- **Label-year κ does not move:** culture-10 0.6625–0.6657, test B 0.560 at every bar.
  Accuracy cannot pick the bar.

Figures (`figs/<area>_bars.png`): change maps at the current setting and bars 0.5/1/2/3,
plus the critical-bar map (darker = a change that survives a higher bar). Lower bars add
mainly diffuse sparsely-built (9) patches at the fringe (Dar es Salaam, Nairobi) and
paved/bare patches (Nairobi east); the large developments of Cairo's new capital are there
at every bar.

## Reading

- A data-calibrated bar replaces `stay` and the even split. The only choice left is the
  false-change rate to accept, and which ground it is measured on.
- Verified-stable ground supports ~1 nat; the fringe needs 1.5–3. **Bar 2 (×7)** keeps
  false change ≤ 0.25% on verified-stable ground and ≤ 1.5% on the pessimistic fringe set,
  nearly removes the 2022 fake changes on fringe map cells, and keeps the recall of the
  lower bars' plateau (22%). Its maps change on 0.62% of cells (median), against 0.41% now.
- What lies between bar 1 and 2 (mostly fringe 9 and bare/paved patches) is exactly
  what the change sheet can settle: its stable, buffer and held-back strata are a null for
  the fringe, and its changed sites (with years) are the signal.
