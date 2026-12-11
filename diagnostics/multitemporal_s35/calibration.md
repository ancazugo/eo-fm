# Audit B2.7 — calibration of the released v1.0 probabilities

`src/diagnostics/s35_calibration.py` on `/maps/acz25/phd-thesis-data/output/lcz_multitemporal/global/v1.0`. Each 100 m cell under a held-out test unit, at the unit's label year, is one prediction (`_raw_probs.tif`, renormalised); each unit weighs the same. ECE: 15 equal-width confidence bins. conf − acc > 0 means over-confident. Brier: sum over the 17 classes, lower is better. 'Units' columns use the unit's mean probability vector.

## By test set

| set | units | cells | ECE (cells) | conf − acc (cells) | Brier (cells) | ECE (units) | conf − acc (units) | accuracy (units) |
|---|---|---|---|---|---|---|---|---|
| test A | 23,950 | 100,827 | 0.066 | -0.066 | 0.434 | 0.074 | -0.074 | 0.686 |
| test B | 17,367 | 550,724 | 0.030 | -0.026 | 0.520 | 0.047 | -0.047 | 0.626 |

## Test B by region

| region | units | cells | ECE (cells) | conf − acc (cells) | Brier (cells) | ECE (units) | conf − acc (units) | accuracy (units) |
|---|---|---|---|---|---|---|---|---|
| Africa | 3,307 | 157,415 | 0.073 | +0.053 | 0.647 | 0.070 | +0.035 | 0.497 |
| America-Central | 43 | 1,082 | 0.138 | +0.070 | 0.800 | 0.217 | +0.066 | 0.372 |
| America-North | 2,541 | 80,884 | 0.104 | -0.103 | 0.478 | 0.130 | -0.129 | 0.685 |
| America-South | 641 | 20,902 | 0.039 | +0.026 | 0.538 | 0.054 | +0.005 | 0.598 |
| Asia-East | 4,990 | 118,673 | 0.058 | -0.058 | 0.446 | 0.075 | -0.075 | 0.688 |
| Asia-South | 1,676 | 46,288 | 0.088 | +0.086 | 0.653 | 0.066 | +0.064 | 0.501 |
| Asia-Southeast | 588 | 23,224 | 0.106 | -0.094 | 0.495 | 0.150 | -0.131 | 0.677 |
| Asia-West | 1,110 | 31,075 | 0.051 | +0.050 | 0.589 | 0.056 | +0.027 | 0.553 |
| Europe | 2,410 | 69,819 | 0.093 | -0.093 | 0.421 | 0.118 | -0.118 | 0.727 |
| Oceania | 61 | 1,362 | 0.254 | -0.254 | 0.279 | 0.277 | -0.277 | 0.902 |
| all | 17,367 | 550,724 | 0.030 | -0.026 | 0.520 | 0.047 | -0.047 | 0.626 |

## Test B by label year

| eval_year | units | cells | ECE (cells) | conf − acc (cells) | Brier (cells) | ECE (units) | conf − acc (units) | accuracy (units) |
|---|---|---|---|---|---|---|---|---|
| 2018 | 2,667 | 80,156 | 0.052 | -0.049 | 0.493 | 0.078 | -0.077 | 0.658 |
| 2019 | 2,402 | 98,446 | 0.065 | +0.005 | 0.581 | 0.058 | -0.019 | 0.579 |
| 2020 | 2,078 | 50,944 | 0.036 | -0.035 | 0.448 | 0.053 | -0.053 | 0.676 |
| 2021 | 5,532 | 197,415 | 0.029 | -0.028 | 0.524 | 0.046 | -0.046 | 0.622 |
| 2022 | 1,982 | 58,286 | 0.018 | -0.010 | 0.539 | 0.043 | -0.033 | 0.601 |
| 2023 | 1,478 | 36,947 | 0.037 | -0.015 | 0.558 | 0.057 | -0.041 | 0.601 |
| 2024 | 1,228 | 28,530 | 0.052 | -0.049 | 0.488 | 0.070 | -0.069 | 0.656 |
| all | 17,367 | 550,724 | 0.030 | -0.026 | 0.520 | 0.047 | -0.047 | 0.626 |
