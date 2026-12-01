# Audit B1 — the HMM probability floor, before v1.0 is smoothed

Script `src/diagnostics/s34_floor_check.py`. Variants: A floor 1e-6 (now); B floor 0.5/255; C renormalised + floor 0.5/255. Candidates as GATE S2.5 (`growth` moves, 9 ha rule). Stored zeros: 42% of class entries over the 27 areas.

Sanity: variant A reproduces the GATE S2.5 site decode on 100.00% of 1200 site × candidate pairs.
Labelled sites whose mapped change flips: A→B 8, A→C 8 (of 1200 site × candidate pairs).

## 1. Labelled change sample, representative areas (primary)

| variant | candidate | sites | user's acc [95% CI] | producer's acc [95% CI] | mapped change ha |
|---|---|---|---|---|---|
| A | current | 167 | 0.78 [0.61, 0.90] | 0.05 [0.02, 0.20] | 33,388 |
| A | bar 1 | 167 | 0.55 [0.30, 0.83] | 0.08 [0.03, 0.34] | 74,988 |
| A | bar 2 | 167 | 0.68 [0.36, 0.93] | 0.05 [0.02, 0.21] | 37,534 |
| A | bar 3 | 167 | 0.90 [0.75, 0.98] | 0.05 [0.02, 0.19] | 26,505 |
| B | current | 167 | 0.78 [0.61, 0.90] | 0.05 [0.02, 0.20] | 33,388 |
| B | bar 1 | 167 | 0.55 [0.30, 0.83] | 0.08 [0.03, 0.34] | 74,988 |
| B | bar 2 | 167 | 0.68 [0.36, 0.93] | 0.05 [0.02, 0.21] | 37,534 |
| B | bar 3 | 167 | 0.90 [0.75, 0.98] | 0.05 [0.02, 0.19] | 26,505 |
| C | current | 167 | 0.78 [0.61, 0.90] | 0.05 [0.02, 0.20] | 33,388 |
| C | bar 1 | 167 | 0.55 [0.30, 0.83] | 0.08 [0.03, 0.34] | 74,988 |
| C | bar 2 | 167 | 0.68 [0.36, 0.93] | 0.05 [0.02, 0.21] | 37,534 |
| C | bar 3 | 167 | 0.90 [0.75, 0.98] | 0.05 [0.02, 0.19] | 26,505 |

Enriched areas:

| variant | candidate | sites | users_acc | producers_acc |
|---|---|---|---|---|
| A | current | 128 | 0.68 | 0.16 |
| A | bar 1 | 128 | 0.46 | 0.18 |
| A | bar 2 | 128 | 0.7 | 0.18 |
| A | bar 3 | 128 | 0.67 | 0.15 |
| B | current | 128 | 0.68 | 0.16 |
| B | bar 1 | 128 | 0.46 | 0.18 |
| B | bar 2 | 128 | 0.7 | 0.18 |
| B | bar 3 | 128 | 0.67 | 0.15 |
| C | current | 128 | 0.68 | 0.16 |
| C | bar 1 | 128 | 0.46 | 0.18 |
| C | bar 2 | 128 | 0.7 | 0.18 |
| C | bar 3 | 128 | 0.67 | 0.15 |

## 2. False change on stable ground (before the 9 ha rule, as in the calibration)

| null | candidate | A | B | C |
|---|---|---|---|---|
| map cells, v1-only (uint8) | bar 1 | 3.71% | 3.71% | 3.71% |
| map cells, v1-only (uint8) | bar 2 | 0.12% | 0.12% | 0.12% |
| map cells, v1-only (uint8) | bar 3 | 0.00% | 0.00% | 0.00% |
| map cells, v1-only (uint8) | current | 0.06% | 0.06% | 0.06% |
| map cells, v2 (uint8) | bar 1 | 0.07% | 0.07% | 0.07% |
| map cells, v2 (uint8) | bar 2 | 0.00% | 0.00% | 0.00% |
| map cells, v2 (uint8) | bar 3 | 0.00% | 0.00% | 0.00% |
| map cells, v2 (uint8) | current | 0.00% | 0.00% | 0.00% |
| series v2 + verified unchanged (averaged; GATE S2.5 figure) | bar 1 | 0.74% | 0.74% | 0.74% |
| series v2 + verified unchanged (averaged; GATE S2.5 figure) | bar 2 | 0.25% | 0.25% | 0.25% |
| series v2 + verified unchanged (averaged; GATE S2.5 figure) | bar 3 | 0.00% | 0.00% | 0.00% |
| series v2 + verified unchanged (averaged; GATE S2.5 figure) | current | 0.37% | 0.37% | 0.37% |

## 3. The 27 areas wall to wall (cell-weighted; after the 9 ha rule)

`changed` = share of cells whose class changes at least once 2018–2025; `blip` = share with a class held for one year only between two years of another.

| population | candidate | blip A | blip B | blip C | changed A | changed B | changed C |
|---|---|---|---|---|---|---|---|
| enriched | bar 1 | 0.12% | 0.08% | 0.08% | 8.18% | 8.15% | 8.15% |
| enriched | bar 2 | 0.07% | 0.03% | 0.03% | 5.15% | 5.06% | 5.06% |
| enriched | bar 3 | 0.04% | 0.01% | 0.01% | 3.61% | 3.50% | 3.50% |
| enriched | current | 0.04% | 0.01% | 0.01% | 4.05% | 3.94% | 3.94% |
| representative | bar 1 | 0.00% | 0.00% | 0.00% | 1.99% | 1.99% | 1.99% |
| representative | bar 2 | 0.00% | 0.00% | 0.00% | 0.98% | 0.98% | 0.98% |
| representative | bar 3 | 0.00% | 0.00% | 0.00% | 0.56% | 0.56% | 0.56% |
| representative | current | 0.00% | 0.00% | 0.00% | 0.72% | 0.72% | 0.72% |
