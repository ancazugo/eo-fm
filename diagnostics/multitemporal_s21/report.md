# S2.1 — OSM-history stability rule

566,682 label units (so2sat 395,727, wudapt 170,955), snapshots 1 Jan 2017 vs 1 Jan 2025. Rules and thresholds: `lcz_labels/change_mask.py`, `ChangeMaskParams`. `none` = no rule fired and no abstention (no evidence either way); `R4` = abstained (incomplete 2017 buildings).

## 1. Rule outcome by source and class group (share of units)

|                       |    R1 |    R2 |    R3 |    R4 |   none |      units |
|:----------------------|------:|------:|------:|------:|-------:|-----------:|
| ('so2sat', 'built')   | 0.000 | 0.097 | 0.006 | 0.592 |  0.305 | 217685.000 |
| ('so2sat', 'natural') | 0.000 | 0.000 | 0.006 | 0.202 |  0.792 | 124517.000 |
| ('so2sat', 'water')   | 0.148 | 0.000 | 0.001 | 0.058 |  0.793 |  53525.000 |
| ('wudapt', 'built')   | 0.000 | 0.070 | 0.004 | 0.564 |  0.362 |  95025.000 |
| ('wudapt', 'natural') | 0.000 | 0.000 | 0.007 | 0.255 |  0.737 |  64556.000 |
| ('wudapt', 'water')   | 0.385 | 0.000 | 0.000 | 0.104 |  0.512 |  11374.000 |

## 2. Rule outcome by region (share of labelled area)

| region          |    R1 |    R2 |    R3 |    R4 |   none |       km2 |
|:----------------|------:|------:|------:|------:|-------:|----------:|
| Africa          | 0.011 | 0.015 | 0.002 | 0.457 |  0.515 | 12237.190 |
| America-Central | 0.037 | 0.014 | 0.002 | 0.388 |  0.559 |   348.801 |
| America-North   | 0.012 | 0.108 | 0.006 | 0.417 |  0.457 | 10370.101 |
| America-South   | 0.014 | 0.013 | 0.003 | 0.448 |  0.522 |  8597.327 |
| Asia-East       | 0.038 | 0.015 | 0.006 | 0.351 |  0.589 | 18786.169 |
| Asia-South      | 0.037 | 0.064 | 0.009 | 0.334 |  0.555 |  6994.719 |
| Asia-Southeast  | 0.022 | 0.013 | 0.002 | 0.521 |  0.442 |  1490.604 |
| Asia-West       | 0.009 | 0.008 | 0.002 | 0.424 |  0.556 |  3859.776 |
| Europe          | 0.033 | 0.056 | 0.002 | 0.345 |  0.562 | 18574.167 |
| Oceania         | 0.004 | 0.031 | 0.006 | 0.352 |  0.607 |  4563.944 |

Height guard: 38.8% of R2/R3 units (11,904) limited to label year ±3.

## 3. Valid years per unit

|    |   units |
|---:|--------:|
|  1 |  156575 |
|  2 |  367082 |
|  5 |    8925 |
|  6 |     841 |
|  7 |    2138 |
|  9 |   31121 |

## 4. Propagated area (km², valid beyond the source years) by region × year

|                 |   2017 |   2018 |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:----------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| Africa          |  210.1 |  256.2 |  278.2 |  325.6 |  181.4 |  272.2 |  284.8 |  280.6 |  239.5 |
| America-Central |   16.0 |   17.6 |   18.3 |   16.1 |    4.1 |   17.4 |   18.2 |   18.0 |   15.9 |
| America-North   |  144.2 |  105.1 | 1305.1 | 1310.2 | 1254.6 |  995.9 | 1003.3 | 1015.0 | 1014.4 |
| America-South   |   91.0 |   91.6 |  246.1 |  242.8 |  237.2 |  192.4 |  232.0 |  233.2 |  240.7 |
| Asia-East       |  692.2 |  590.7 | 1067.2 |  874.4 | 1030.8 |  954.5 | 1007.2 |  970.5 | 1031.2 |
| Asia-South      |  428.6 |  389.4 |  645.3 |  686.2 |  649.7 |  574.4 |  585.4 |  594.8 |  621.3 |
| Asia-Southeast  |   46.4 |   47.8 |   49.3 |   51.8 |   30.8 |   48.9 |   44.5 |   44.8 |   50.1 |
| Asia-West       |   50.6 |   38.2 |   72.0 |   73.0 |   56.8 |   58.5 |   62.5 |   66.0 |   69.5 |
| Europe          |  425.1 |  431.9 | 1643.0 | 1611.9 | 1555.2 | 1195.8 | 1223.3 | 1232.6 | 1263.9 |
| Oceania         |   20.7 |   21.5 |  184.9 |  183.9 |  164.8 |  179.5 |  179.5 |  179.0 |  177.0 |
| all             | 2124.8 | 1990.0 | 5509.5 | 5376.0 | 5165.4 | 4489.7 | 4640.8 | 4634.4 | 4723.5 |

Share of units valid per year, by class group:

|         |   2017 |   2018 |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:--------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| built   |  0.714 |  0.751 |  0.110 |  0.135 |  0.153 |  0.124 |  0.101 |  0.098 |  0.063 |
| natural |  0.666 |  0.706 |  0.032 |  0.049 |  0.109 |  0.062 |  0.041 |  0.040 |  0.006 |
| water   |  0.893 |  0.905 |  0.199 |  0.210 |  0.221 |  0.207 |  0.200 |  0.201 |  0.190 |

## 5. R2 area-ratio sweep (built units passing R2)

|   ratio |     units |   share_of_built |      km2 |
|--------:|----------:|-----------------:|---------:|
|   0.850 | 30374.000 |            0.097 | 3762.480 |
|   0.900 | 29478.000 |            0.094 | 3636.735 |
|   0.950 | 27743.000 |            0.089 | 3398.810 |
|   0.980 | 25256.000 |            0.081 | 3081.579 |
|   1.000 | 16192.000 |            0.052 | 1913.339 |

## 6. Revisit pairs (val/test AOIs, different label years)

Two-year label agreement where the rule calls the early polygon valid in the late year, against where it does not. Same-year inter-annotator agreement: 0.71.

|               |    pairs |   agreement |
|:--------------|---------:|------------:|
| (False, '')   | 5532.000 |       0.896 |
| (False, 'R2') |   22.000 |       0.955 |
| (False, 'R4') | 5052.000 |       0.894 |
| (True, 'R1')  |  383.000 |       1.000 |
| (True, 'R2')  |  249.000 |       0.799 |
| (True, 'R3')  |   73.000 |       0.904 |

By region (size / agreement):

| region          |   ('size', False) |   ('size', True) |   ('mean', False) |   ('mean', True) |
|:----------------|------------------:|-----------------:|------------------:|-----------------:|
| Africa          |          2695.000 |           87.000 |             0.956 |            0.977 |
| America-Central |            16.000 |          nan     |             0.938 |          nan     |
| America-North   |           339.000 |           13.000 |             0.764 |            0.692 |
| America-South   |           279.000 |            6.000 |             0.781 |            0.833 |
| Asia-East       |          5197.000 |          258.000 |             0.894 |            0.973 |
| Asia-South      |           310.000 |           41.000 |             0.877 |            1.000 |
| Asia-Southeast  |            29.000 |            1.000 |             0.724 |            1.000 |
| Asia-West       |           141.000 |           32.000 |             0.752 |            0.781 |
| Europe          |          1600.000 |          267.000 |             0.860 |            0.865 |

## 7. Manual-check sample

294 sites in `manual_sample.csv` / `.kml` (rule × region strata, ≥ 10 each where units exist). Label each in Google Earth historical imagery, 2017 against 2024: `unchanged` / `changed` / `cant_tell`. Targets: precision ≥ 0.95 (R1), ≥ 0.90 (R2, R3).

| region          |   R1 |   R2 |   R3 |
|:----------------|-----:|-----:|-----:|
| Africa          |   10 |   10 |   10 |
| America-Central |   10 |   10 |    4 |
| America-North   |   10 |   10 |   11 |
| America-South   |   10 |   10 |   10 |
| Asia-East       |   10 |   10 |   10 |
| Asia-South      |   10 |   10 |   11 |
| Asia-Southeast  |   10 |   10 |    8 |
| Asia-West       |   10 |   10 |   10 |
| Europe          |   10 |   10 |   10 |
| Oceania         |   10 |   10 |   10 |

### Precision (Wilson 95% CI)

| rule   |       n |   precision |   ci_lo |   ci_hi |
|:-------|--------:|------------:|--------:|--------:|
| R1     | 100.000 |       0.930 |   0.863 |   0.966 |
| R2     | 100.000 |       0.930 |   0.863 |   0.966 |
| R3     |  94.000 |       0.926 |   0.854 |   0.963 |
| all    | 294.000 |       0.929 |   0.893 |   0.953 |
