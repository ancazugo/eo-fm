# S3.5 — accuracy of the released v1.0 product

`src/diagnostics/s35_scoring.py` on `/maps/acz25/phd-thesis-data/output/lcz_multitemporal/global/v1.0`. A unit's product class is the most frequent 100 m class under it, in the smoothed series, at its label year. Raw maps and the crop-scored R2 ensemble (`s14-r2-ens3`) are shown for reference. Mean city κ: cities with ≥ 10 units and > 1 class (the rural sample is one group); CI = city bootstrap (2,000).

## 0. Run health

17,008 / 17,008 tile-years done, 0 failed; 0 done records without their probability raster; 0 of 2,126 tiles missing a smoothed, change or QA raster.

## 1. Accuracy at the label year

| units | scored / all | cities | **mean city κ [95% CI]** | pooled κ | OA | OA_w | κ_w | OA_u | OA_bu | macro-F1 | QD | AD | mean city κ: raw maps / model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test A (So2Sat, 2018) | 24,170 / 24,170 | 10 | **0.649 [0.574, 0.727]** | 0.662 | 0.690 | 0.933 | 0.830 | 0.629 | 0.967 | 0.599 | 0.103 | 0.207 | 0.645 / 0.663 |
| test B (frozen split) | 17,388 / 17,393 | 241 | **0.545 [0.518, 0.571]** | 0.602 | 0.635 | 0.922 | 0.791 | 0.590 | 0.954 | 0.565 | 0.093 | 0.272 | 0.531 / 0.549 |
| test B, leak-free | 16,795 / 16,799 | 232 | **0.542 [0.515, 0.569]** | 0.600 | 0.633 | 0.922 | 0.790 | 0.587 | 0.954 | 0.563 | 0.094 | 0.273 | 0.527 / 0.546 |

Leak-free test B keeps 16,799 of 17,393 units: it drops the four So2Sat training cities in test B (Buenos_Aires, Caracas, Chicago, Philadelphia) and every unit within 20 km of a So2Sat training patch. OA_w/κ_w: Bechtel et al. (2020) similarity weights; OA_u: built classes only; OA_bu: built vs natural; QD/AD: quantity and allocation disagreement (Pontius & Millones 2011), QD + AD = 1 − OA.

### Test B by region

| region | units | cities | mean city κ [95% CI] | pooled κ | OA | built share | built-vs-natural acc | built recall | natural recall |
|---|---|---|---|---|---|---|---|---|---|
| Africa | 3,312 | 34 | 0.462 [0.384, 0.542] | 0.471 | 0.519 | 0.62 | 0.967 | 0.974 | 0.956 |
| America-Central | 43 | 2 | 0.330 | 0.327 | 0.395 | 0.81 | 0.977 | 0.971 | 1.000 |
| America-North | 2,541 | 27 | 0.630 [0.552, 0.703] | 0.636 | 0.678 | 0.67 | 0.969 | 0.988 | 0.932 |
| America-South | 642 | 15 | 0.502 [0.380, 0.627] | 0.547 | 0.593 | 0.37 | 0.961 | 0.933 | 0.978 |
| Asia-East | 4,996 | 57 | 0.566 [0.520, 0.609] | 0.660 | 0.696 | 0.35 | 0.946 | 0.961 | 0.938 |
| Asia-South | 1,676 | 26 | 0.435 [0.384, 0.483] | 0.458 | 0.507 | 0.40 | 0.920 | 0.906 | 0.929 |
| Asia-Southeast | 591 | 11 | 0.558 [0.471, 0.630] | 0.634 | 0.682 | 0.40 | 0.939 | 1.000 | 0.898 |
| Asia-West | 1,110 | 25 | 0.418 [0.355, 0.478] | 0.508 | 0.557 | 0.28 | 0.966 | 0.940 | 0.976 |
| Europe | 2,416 | 43 | 0.683 [0.629, 0.738] | 0.709 | 0.742 | 0.40 | 0.955 | 0.949 | 0.959 |
| Oceania | 61 | 1 | 0.908 | 0.909 | 0.918 | 0.44 | 1.000 | 1.000 | 1.000 |
| all | 17,388 | 241 | 0.545 [0.519, 0.570] | 0.602 | 0.635 | 0.46 | 0.954 | 0.964 | 0.946 |

### Test B, leak-free, by region

| region | units | cities | mean city κ [95% CI] | pooled κ | OA | built share | built-vs-natural acc | built recall | natural recall |
|---|---|---|---|---|---|---|---|---|---|
| Africa | 3,260 | 34 | 0.463 [0.377, 0.544] | 0.475 | 0.523 | 0.62 | 0.970 | 0.976 | 0.959 |
| America-Central | 43 | 2 | 0.330 | 0.327 | 0.395 | 0.81 | 0.977 | 0.971 | 1.000 |
| America-North | 2,399 | 25 | 0.627 [0.549, 0.705] | 0.631 | 0.674 | 0.67 | 0.970 | 0.988 | 0.932 |
| America-South | 495 | 10 | 0.457 [0.274, 0.634] | 0.529 | 0.584 | 0.28 | 0.954 | 0.891 | 0.978 |
| Asia-East | 4,846 | 56 | 0.563 [0.519, 0.609] | 0.657 | 0.693 | 0.34 | 0.946 | 0.960 | 0.939 |
| Asia-South | 1,676 | 26 | 0.435 [0.385, 0.483] | 0.458 | 0.507 | 0.40 | 0.920 | 0.906 | 0.929 |
| Asia-Southeast | 591 | 11 | 0.558 [0.470, 0.632] | 0.634 | 0.682 | 0.40 | 0.939 | 1.000 | 0.898 |
| Asia-West | 1,110 | 25 | 0.418 [0.352, 0.476] | 0.508 | 0.557 | 0.28 | 0.966 | 0.940 | 0.976 |
| Europe | 2,314 | 42 | 0.683 [0.626, 0.737] | 0.710 | 0.742 | 0.40 | 0.953 | 0.948 | 0.957 |
| Oceania | 61 | 1 | 0.908 | 0.909 | 0.918 | 0.44 | 1.000 | 1.000 | 1.000 |
| all | 16,795 | 232 | 0.542 [0.515, 0.569] | 0.600 | 0.633 | 0.46 | 0.954 | 0.963 | 0.946 |

### Test B by Köppen main group

| koppen_group | units | cities | mean city κ [95% CI] | pooled κ | OA | built share | built-vs-natural acc | built recall | natural recall |
|---|---|---|---|---|---|---|---|---|---|
| A | 3,861 | 42 | 0.446 [0.391, 0.502] | 0.488 | 0.536 | 0.51 | 0.951 | 0.963 | 0.939 |
| B | 3,427 | 49 | 0.447 [0.392, 0.499] | 0.515 | 0.558 | 0.46 | 0.961 | 0.968 | 0.956 |
| C | 8,217 | 121 | 0.603 [0.568, 0.635] | 0.661 | 0.691 | 0.44 | 0.953 | 0.961 | 0.946 |
| D | 1,882 | 29 | 0.610 [0.523, 0.692] | 0.697 | 0.728 | 0.44 | 0.952 | 0.969 | 0.938 |
| O | 1 | 0 | nan | nan | 1.000 | 0.00 | 1.000 | nan | 1.000 |
| all | 17,388 | 241 | 0.545 [0.518, 0.571] | 0.602 | 0.635 | 0.46 | 0.954 | 0.964 | 0.946 |

### Test B by label year

| year_bin | units | cities | mean city κ [95% CI] | pooled κ | OA | built share | built-vs-natural acc | built recall | natural recall |
|---|---|---|---|---|---|---|---|---|---|
| 2018 | 2,669 | 56 | 0.491 [0.433, 0.546] | 0.623 | 0.657 | 0.41 | 0.954 | 0.970 | 0.942 |
| 2019–2021 | 10,025 | 161 | 0.551 [0.515, 0.584] | 0.600 | 0.632 | 0.49 | 0.962 | 0.974 | 0.951 |
| 2022–2024 | 4,694 | 113 | 0.546 [0.506, 0.585] | 0.590 | 0.627 | 0.42 | 0.938 | 0.937 | 0.939 |
| all | 17,388 | 241 | 0.545 [0.517, 0.570] | 0.602 | 0.635 | 0.46 | 0.954 | 0.964 | 0.946 |

### Per class (user's / producer's accuracy, pooled)

| LCZ | test A: reference | UA | PA | test B: reference | UA | PA |
|---|---|---|---|---|---|---|
| 1 | 266 | 0.50 | 0.78 | 294 | 0.60 | 0.53 |
| 2 | 1,251 | 0.58 | 0.70 | 511 | 0.49 | 0.45 |
| 3 | 2,465 | 0.62 | 0.49 | 1,206 | 0.45 | 0.64 |
| 4 | 857 | 0.71 | 0.13 | 291 | 0.54 | 0.52 |
| 5 | 763 | 0.31 | 0.57 | 606 | 0.42 | 0.40 |
| 6 | 1,936 | 0.46 | 0.63 | 2,104 | 0.70 | 0.57 |
| 7 | 503 | 0.53 | 0.48 | 473 | 0.22 | 0.13 |
| 8 | 3,496 | 0.85 | 0.86 | 1,020 | 0.62 | 0.79 |
| 9 | 2,013 | 0.75 | 0.46 | 977 | 0.53 | 0.70 |
| 10 | 908 | 0.62 | 0.57 | 501 | 0.73 | 0.49 |
| A | 2,368 | 0.97 | 0.94 | 2,238 | 0.89 | 0.74 |
| B | 426 | 0.33 | 0.48 | 1,294 | 0.44 | 0.59 |
| C | 1,166 | 0.69 | 0.66 | 836 | 0.40 | 0.37 |
| D | 2,435 | 0.84 | 0.73 | 2,430 | 0.76 | 0.77 |
| E | 205 | 0.42 | 0.83 | 357 | 0.73 | 0.38 |
| F | 572 | 0.32 | 0.49 | 879 | 0.56 | 0.47 |
| G | 2,540 | 0.97 | 0.98 | 1,371 | 0.95 | 0.97 |

## 2. Series checks

Δκ = κ on the year-y map − κ on the label-year map, for units S2.1 marks stable in both years (and, for test A, also all units); the label year itself is left out. Flip = share of those units whose class in year y differs from the label year.

**smoothed, test A, all units** — worst Δκ -0.002; flip rate median 0.4%, max 0.6%.

|       |      2019 |      2020 |      2021 |      2022 |      2023 |      2024 |      2025 |
|:------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| n     | 24170     | 24170     | 24170     | 24170     | 24170     | 24170     | 24170     |
| delta |    -0     |    -0     |    -0.001 |    -0.001 |    -0.001 |    -0.002 |    -0.002 |
| flip  |     0.001 |     0.001 |     0.003 |     0.004 |     0.005 |     0.006 |     0.006 |

**smoothed, test A, stable units** — worst Δκ +0.000; flip rate median 0.0%, max 0.0%.

|       |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| n     |   1554 |   1554 |   1554 |    919 |    919 |    919 |    919 |
| delta |      0 |      0 |      0 |      0 |      0 |      0 |      0 |
| flip  |      0 |      0 |      0 |      0 |      0 |      0 |      0 |

**smoothed, test B, stable units** — worst Δκ +0.000; flip rate median 0.0%, max 0.0%.

|       |   2018 |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| n     |    568 |    584 |    617 |    490 |    607 |    586 |    562 |    598 |
| delta |      0 |      0 |      0 |      0 |      0 |      0 |      0 |      0 |
| flip  |      0 |      0 |      0 |      0 |      0 |      0 |      0 |      0 |

**raw, test A, all units** — worst Δκ -0.049; flip rate median 20.0%, max 23.7%.

|       |      2019 |      2020 |      2021 |      2022 |      2023 |      2024 |      2025 |
|:------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| n     | 24038     | 24012     | 24039     | 24038     | 24047     | 23962     | 24047     |
| delta |    -0.009 |    -0.004 |    -0.011 |    -0.02  |    -0.049 |    -0.026 |    -0.021 |
| flip  |     0.2   |     0.188 |     0.178 |     0.214 |     0.193 |     0.2   |     0.237 |

**raw, test A, stable units** — worst Δκ -0.010; flip rate median 14.3%, max 19.5%.

|       |     2019 |     2020 |     2021 |    2022 |    2023 |    2024 |    2025 |
|:------|---------:|---------:|---------:|--------:|--------:|--------:|--------:|
| n     | 1551     | 1551     | 1551     | 919     | 919     | 919     | 919     |
| delta |    0.118 |    0.069 |   -0.002 |   0.039 |  -0.01  |  -0.01  |   0.041 |
| flip  |    0.195 |    0.148 |    0.135 |   0.157 |   0.101 |   0.087 |   0.143 |

**raw, test B, stable units** — worst Δκ -0.054; flip rate median 8.0%, max 9.3%.

|       |    2018 |    2019 |    2020 |    2021 |    2022 |    2023 |    2024 |    2025 |
|:------|--------:|--------:|--------:|--------:|--------:|--------:|--------:|--------:|
| n     | 567     | 583     | 616     | 489     | 606     | 585     | 561     | 597     |
| delta |  -0.017 |  -0.013 |  -0.033 |  -0.001 |  -0.04  |  -0.054 |  -0.046 |  -0.02  |
| flip  |   0.086 |   0.072 |   0.093 |   0.065 |   0.089 |   0.092 |   0.073 |   0.074 |

Per AOI (smoothed series; `flips_by_aoi.csv`): stable units whose class changes in any other stable year: test A: 0 of 1,554 (0.00%); test B: 0 of 698 (0.00%).

Highest flip rates (AOIs with ≥ 30 stable units):

| test   | aoi              |   stable_units |   flipped |   flip_rate |
|:-------|:-----------------|---------------:|----------:|------------:|
| A      | so2sat:Guangzhou |             77 |         0 |       0.000 |
| A      | so2sat:Moscow    |            199 |         0 |       0.000 |
| A      | so2sat:Mumbai    |            277 |         0 |       0.000 |
| A      | so2sat:Munich    |            550 |         0 |       0.000 |
| A      | so2sat:San_Jose  |            389 |         0 |       0.000 |
| A      | so2sat:Tehran    |             45 |         0 |       0.000 |
| B      | Suzhou__30_2824  |             74 |         0 |       0.000 |
