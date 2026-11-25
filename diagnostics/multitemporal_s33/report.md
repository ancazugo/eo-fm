# GATE S3.3 — the pilot product

`src/diagnostics/s33_pilot.py` on `/maps/acz25/phd-thesis-data/output/lcz_multitemporal/global/v1.0-pilot`. Units: the test-A/B units the crop-scored R2 ensemble predicts (`s14-r2-ens3`); a unit's product class is the most frequent 100 m class under it at its label year.

## 1. The product scores like the model (mean city κ, same units)

| test | units scored | model (crop) | product, smoothed | product, raw | gap (smoothed − model) | pooled κ: model → product | target | pass |
|---|---|---|---|---|---|---|---|---|
| B | 17,388 / 17,393 | 0.549 | 0.545 | 0.530 | -0.004 | 0.612 → 0.602 | mean city κ within 0.03 of the model | yes |
| A | 24,170 / 24,170 | 0.663 | 0.649 | 0.642 | -0.014 | 0.675 → 0.662 | pooled κ within 0.02 of 0.675 | yes |

The test-A target (0.675) is the S1.4 pooled κ of the ensemble; on these units the crop-scored model pools to 0.675.

Test B by polygon size (pooled κ):

| size | units | model | product | gap |
|---|---|---|---|---|
| 4–10 ha | 4,924 | 0.545 | 0.506 | -0.039 |
| 10–25 ha | 4,543 | 0.605 | 0.596 | -0.009 |
| 25–100 ha | 6,889 | 0.657 | 0.663 | +0.007 |
| > 100 ha | 1,032 | 0.647 | 0.664 | +0.018 |

## 2. No bad year (paired, S2.1-stable units)

κ on the year-y map minus κ on the label-year map, on units stable in both years. The smoothed series is the product and carries the criterion; the raw maps show what the smoothing absorbed.

**smoothed** — worst Δκ = +0.000 (target ≥ −0.03: pass); units whose class differs from the label year: median 0.0%, max 0.0%.

| test   |   2018 |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:-------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| A      |      0 |      0 |      0 |      0 |      0 |      0 |      0 |      0 |
| B      |      0 |      0 |      0 |      0 |      0 |      0 |      0 |      0 |

**raw** — worst Δκ = -0.020; units whose class differs from the label year: median 5.0%, max 19.5%.

| test   |   2018 |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:-------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| A      |  0     |  0.118 |  0.069 | -0.002 |  0.039 | -0.01  | -0.01  |  0.041 |
| B      | -0.002 | -0.002 | -0.006 | -0     | -0.007 | -0.011 | -0.011 | -0.02  |

## 3. Seams on the pilot tiles (S3.1.1, 2024 raw maps mosaicked on the western zone's grid)

Boundary at or below the controls' p90 on both measures: **3 of 7 cities (**fail**; target ≥ 5)**. Ratio = boundary / control median.

| city | rows | probability jump (ratio) | inside | class change (ratio) | inside |
|---|---|---|---|---|---|
| London | 198 | 0.090 (1.15) | yes | 0.116 (1.03) | yes |
| Accra_Tema | 191 | 0.039 (1.13) | yes | 0.026 (0.52) | yes |
| Munich_East | 196 | 0.120 (1.29) | **no** | 0.107 (1.27) | yes |
| Stockholm | 199 | 0.126 (1.31) | **no** | 0.171 (1.38) | yes |
| Shenzhen | 200 | 0.146 (1.78) | **no** | 0.240 (1.56) | **no** |
| Brasilia | 196 | 0.111 (1.29) | **no** | 0.122 (0.77) | yes |
| Calgary | 200 | 0.095 (1.28) | yes | 0.160 (1.47) | yes |

## 4. Run health

4,912 / 4,912 tile-years done, 0 failed after retries (0.00%; target < 1%), 0 done without outputs (target 0).

Throughput: 127.4 h of compute for 4,912 tile-years (median 62 s per tile-year).

## 5. Drift check (per tile)

611 tiles smoothed; median cells ever changing 0.00%. Flagged (> 60% of change in one year with >= 50 changed cells, or > 10% ever changing): 28.

| tile            | region         |   cells |   changed |   ever_changing |   one_year_share |   top_year |
|:----------------|:---------------|--------:|----------:|----------------:|-----------------:|-----------:|
| z51_+0007_+0067 | Asia-East      |    3552 |       573 |           0.161 |            0.417 |       2021 |
| z11_+0013_+0111 | America-North  |   60368 |       530 |           0.009 |            0.696 |       2022 |
| z36_+0007_+0065 | Africa         |    2523 |       260 |           0.103 |            0.354 |       2021 |
| z50_+0009_-0001 | Asia-Southeast |    1601 |       255 |           0.159 |            0.482 |       2023 |
| z33_+0010_-0009 | Africa         |   45367 |       232 |           0.005 |            0.754 |       2022 |
| z18_+0009_+0087 | America-North  |    6541 |       209 |           0.032 |            0.670 |       2022 |
| z43_+0008_+0070 | Asia-South     |    6345 |       186 |           0.029 |            0.812 |       2020 |
| z32_+0007_+0111 | Europe         |  163173 |       157 |           0.001 |            0.803 |       2021 |
| z37_+0005_-0002 | Africa         |   27348 |       148 |           0.005 |            0.723 |       2020 |
| z51_+0006_+0065 | Asia-East      |    7007 |       119 |           0.017 |            0.630 |       2022 |
| z12_+0005_+0112 | America-North  |     463 |       114 |           0.246 |            0.509 |       2022 |
| z44_+0008_+0018 | Asia-South     |    4815 |       107 |           0.022 |            0.617 |       2019 |
| z51_+0006_+0067 | Asia-East      |   11699 |        99 |           0.008 |            0.636 |       2020 |
| z56_+0005_-0073 | Oceania        |    9407 |        85 |           0.009 |            0.706 |       2021 |
| z43_+0012_+0067 | Asia-South     |    1185 |        83 |           0.070 |            0.735 |       2022 |
| z43_+0013_+0063 | Asia-South     |    1689 |        79 |           0.047 |            0.722 |       2020 |
| z49_+0011_+0088 | Asia-East      |    2400 |        78 |           0.033 |            0.667 |       2024 |
| z33_+0006_+0071 | Africa         |    7778 |        76 |           0.010 |            0.789 |       2022 |
| z36_+0004_+0068 | Africa         |    2998 |        74 |           0.025 |            0.635 |       2022 |
| z32_+0008_+0111 | Europe         |   21081 |        66 |           0.003 |            0.652 |       2022 |
| z22_+0015_-0034 | America-South  |   52675 |        58 |           0.001 |            0.690 |       2023 |
| z22_+0014_-0058 | America-South  |    6310 |        56 |           0.009 |            0.625 |       2022 |
| z28_+0014_+0018 | Africa         |     148 |        54 |           0.365 |            0.519 |       2022 |
| z51_+0005_+0069 | Asia-East      |   16472 |        54 |           0.003 |            0.759 |       2022 |
| z48_+0011_+0064 | Asia-East      |    5803 |        54 |           0.009 |            0.648 |       2022 |
| z16_+0010_+0087 | America-North  |    2509 |        50 |           0.020 |            0.860 |       2021 |
| z32_+0005_+0020 | Africa         |     350 |        38 |           0.109 |            0.553 |       2022 |
| z44_+0008_+0020 | Asia-South     |     117 |        14 |           0.120 |            0.714 |       2021 |

Quick look at the 12 largest: `drift_tiles.png` (first year of change per 100 m cell, mapped cells grey).
