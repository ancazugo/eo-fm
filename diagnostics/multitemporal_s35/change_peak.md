# Audit B2.8 — the 2022 peak in mapped change

`src/diagnostics/s35_change_peak.py` on `/maps/acz25/phd-thesis-data/output/lcz_multitemporal/global/v1.0`. Released settings: bar 3 nats, `growth` moves, 9 ha rule.

## 1. Released change layer, whole domain (2,126 tiles, 78,492,833 cells mapped in every year)

| year step | cells changing at this step | cells whose first change is at this step |
|---|---|---|
| 2018→2019 | 0.031% | 0.031% |
| 2019→2020 | 0.147% | 0.146% |
| 2020→2021 | 0.238% | 0.234% |
| 2021→2022 | 0.251% | 0.242% |
| 2022→2023 | 0.172% | 0.159% |
| 2023→2024 | 0.083% | 0.076% |
| 2024→2025 | 0.020% | 0.017% |

## 2. Decoded again on shorter windows (240 random tiles with ≥ 2,000 mapped cells, seed 0)

Re-decoding the full window reproduces the released series on 100.00%–100.00% of cells (mean 100.000%).

Share of cells (mapped in every year of the window) changing at each step:

| decode | 2018→2019 | 2019→2020 | 2020→2021 | 2021→2022 | 2022→2023 | 2023→2024 | 2024→2025 |
|---|---|---|---|---|---|---|---|
| 2018–2025 (release) | 0.030% | 0.139% | 0.236% | 0.253% | 0.169% | 0.079% | 0.013% |
| 2018–2023 | 0.028% | 0.108% | 0.153% | 0.098% | 0.018% | – | – |
| 2020–2025 | – | – | 0.031% | 0.090% | 0.112% | 0.064% | 0.010% |

## 3. Raw maps on the same tiles (cells observed in both years)

| year step | raw class differs | mean change of the probability vector (½·L1) |
|---|---|---|
| 2018→2019 | 18.50% | 0.130 |
| 2019→2020 | 17.62% | 0.122 |
| 2020→2021 | 15.92% | 0.112 |
| 2021→2022 | 19.12% | 0.134 |
| 2022→2023 | 19.36% | 0.134 |
| 2023→2024 | 16.70% | 0.115 |
| 2024→2025 | 19.08% | 0.134 |
