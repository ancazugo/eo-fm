# GATE S2.5 — smoothing candidates on the change sample

Sheet `diagnostics/multitemporal_s25/change_sample_labelled.csv` read as **per-year columns 2017-2026 (maps compared over 2018-2025)**. 300 sites: 133 with an LCZ change in 2018–2025, 162 without, 5 can't tell (fewer than two observed years). Re-decoding the current setting reproduces the drawn strata on 100% of sites.

**Two references.** *LCZ change* (primary) compares the per-year LCZ codes, 2018 (or the latest earlier image) to 2025; the maps claim LCZ changes only. *Visible change* is the sheet's `verdict` (any change seen, within a class or not).

Concordance (sites with both):

| visible         |   LCZ changed |   LCZ same |
|:----------------|--------------:|-----------:|
| verdict changed |           131 |         15 |
| verdict same    |             2 |        147 |

Excursions (a class seen in between, gone by the end; not counted as change): 3 sites.

Net LCZ change by kind (sites; design-weighted area in the representative areas, ha): expansion 55 (218,730), clearing 13 (89), water 20 (3,578), built-built 6 (0), natural-natural 35 (299,341), built-vegetated 4 (866)

## Against net LCZ change (primary)

| candidate | population | sites | user's acc [95% CI] | producer's acc [95% CI] | mapped change ha | real change ha | change year ±1 | false change, stable ground |
|---|---|---|---|---|---|---|---|---|
| current | enriched | 128 | 0.68 | 0.16 | 38,552 | 160,214 | 0.74 | 0.37% |
| current | representative | 167 | 0.78 [0.61, 0.90] | 0.05 [0.02, 0.20] | 33,388 | 522,604 | 0.62 | 0.37% |
| bar 1 | enriched | 128 | 0.46 | 0.18 | 62,678 | 160,214 | 0.77 | 0.74% |
| bar 1 | representative | 167 | 0.55 [0.30, 0.83] | 0.08 [0.03, 0.34] | 74,988 | 522,604 | 0.60 | 0.74% |
| bar 2 | enriched | 128 | 0.70 | 0.18 | 41,382 | 160,214 | 0.75 | 0.25% |
| bar 2 | representative | 167 | 0.68 [0.36, 0.93] | 0.05 [0.02, 0.21] | 37,534 | 522,604 | 0.65 | 0.25% |
| bar 3 | enriched | 128 | 0.67 | 0.15 | 36,283 | 160,214 | 0.76 | 0.00% |
| bar 3 | representative | 167 | 0.90 [0.75, 0.98] | 0.05 [0.02, 0.19] | 26,505 | 522,604 | 0.71 | 0.00% |

**Rule (PLAN GATE S2.5): bar 3** — highest user's accuracy bar 3 (0.90); tied within its CI: bar 2, bar 3; the higher bar wins ties.

Representative user's accuracy of the chosen candidate: **0.90** → ≥ 0.70: the change layer is released as it is (pre-registered thresholds).

Held back (smoothing removed a durable raw change): real LCZ change on enriched 33%, representative 12% of sites (pre-registered: ≥ 30% = recorded as a known omission, by move type).

To-class on real changes that bar 3 maps (85 sites): exact 0.47, Bechtel-similar (≥ 0.67) 0.82.

## Per stratum (bar 3)

| population | stratum | sites | LCZ changed [Wilson 95%] | visible change | can't tell | bar 3: mapped changed / of which real |
|---|---|---|---|---|---|---|
| enriched | built>bare | 20 | 0.75 [0.53, 0.89] | 0.80 | 0% | 11 / 9 |
| enriched | natural>built | 25 | 0.72 [0.52, 0.86] | 0.84 | 0% | 24 / 18 |
| enriched | stable water | 3 | 0.00 [0.00, 0.56] | 0.33 | 0% | 0 / 0 |
| enriched | held back | 25 | 0.33 [0.18, 0.53] | 0.42 | 4% | 0 / 0 |
| enriched | stable built | 10 | 0.33 [0.12, 0.65] | 0.33 | 10% | 0 / 0 |
| enriched | other change | 15 | 0.87 [0.62, 0.96] | 0.73 | 0% | 12 / 11 |
| representative | stable built | 25 | 0.04 [0.01, 0.20] | 0.08 | 0% | 0 / 0 |
| representative | other change | 20 | 0.55 [0.34, 0.74] | 0.55 | 0% | 6 / 6 |
| representative | stable water | 7 | 0.14 [0.03, 0.51] | 0.14 | 0% | 0 / 0 |
| representative | held back | 25 | 0.12 [0.04, 0.30] | 0.24 | 0% | 0 / 0 |
| representative | water change | 15 | 0.73 [0.48, 0.89] | 0.80 | 0% | 13 / 9 |
| representative | natural>built | 25 | 0.80 [0.61, 0.91] | 0.80 | 0% | 20 / 17 |
| representative | buffer | 15 | 0.33 [0.15, 0.58] | 0.33 | 0% | 0 / 0 |
| representative | stable natural | 20 | 0.05 [0.01, 0.24] | 0.15 | 0% | 0 / 0 |
| representative | built>bare | 15 | 0.53 [0.30, 0.75] | 0.53 | 0% | 3 / 3 |
| enriched | water change | 20 | 0.67 [0.44, 0.84] | 0.72 | 10% | 18 / 12 |
| enriched | stable natural | 5 | 0.00 [-0.00, 0.43] | 0.00 | 0% | 0 / 0 |
| enriched | buffer | 10 | 0.33 [0.12, 0.65] | 0.33 | 10% | 0 / 0 |

## Against in-scope change only (expansion, clearing, water: what the layer claims, D10)

User's accuracy here counts a mapped change as right only if the ground changed in one of these kinds; producer's accuracy is the share of in-scope change the map shows.

| candidate | population | sites | user's acc [95% CI] | producer's acc [95% CI] | mapped change ha | real change ha | change year ±1 | false change, stable ground |
|---|---|---|---|---|---|---|---|---|
| current | enriched | 128 | 0.45 | 0.29 | 38,552 | 59,751 | 0.72 | 0.37% |
| current | representative | 167 | 0.58 [0.32, 0.79] | 0.09 [0.03, 0.70] | 33,388 | 222,396 | 0.62 | 0.37% |
| bar 1 | enriched | 128 | 0.29 | 0.31 | 62,678 | 59,751 | 0.72 | 0.74% |
| bar 1 | representative | 167 | 0.46 [0.21, 0.76] | 0.16 [0.05, 1.00] | 74,988 | 222,396 | 0.62 | 0.74% |
| bar 2 | enriched | 128 | 0.45 | 0.31 | 41,382 | 59,751 | 0.74 | 0.25% |
| bar 2 | representative | 167 | 0.51 [0.24, 0.83] | 0.09 [0.03, 0.66] | 37,534 | 222,396 | 0.66 | 0.25% |
| bar 3 | enriched | 128 | 0.48 | 0.29 | 36,283 | 59,751 | 0.75 | 0.00% |
| bar 3 | representative | 167 | 0.69 [0.36, 0.92] | 0.08 [0.03, 0.69] | 26,505 | 222,396 | 0.74 | 0.00% |

## Against visible change (secondary)

| candidate | population | sites | user's acc [95% CI] | producer's acc [95% CI] | mapped change ha | real change ha | change year ±1 | false change, stable ground |
|---|---|---|---|---|---|---|---|---|
| current | enriched | 128 | 0.78 | 0.18 | 38,552 | 166,691 | 0.73 | 0.37% |
| current | representative | 167 | 0.78 [0.61, 0.90] | 0.04 [0.02, 0.09] | 33,388 | 702,169 | 0.62 | 0.37% |
| bar 1 | enriched | 128 | 0.52 | 0.20 | 62,678 | 166,691 | 0.76 | 0.74% |
| bar 1 | representative | 167 | 0.55 [0.31, 0.84] | 0.06 [0.02, 0.16] | 74,988 | 702,169 | 0.60 | 0.74% |
| bar 2 | enriched | 128 | 0.79 | 0.20 | 41,382 | 166,691 | 0.74 | 0.25% |
| bar 2 | representative | 167 | 0.68 [0.36, 0.92] | 0.04 [0.02, 0.09] | 37,534 | 702,169 | 0.65 | 0.25% |
| bar 3 | enriched | 128 | 0.78 | 0.17 | 36,283 | 166,691 | 0.76 | 0.00% |
| bar 3 | representative | 167 | 0.90 [0.76, 0.98] | 0.03 [0.02, 0.08] | 26,505 | 702,169 | 0.71 | 0.00% |

Accuracies for a candidate chosen on this sample are optimistic; the independent numbers come from the S3.5 sample (D12).
