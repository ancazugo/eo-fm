# S3.0.2 — regional audit of the map model (R2 3-seed ensemble)

`src/diagnostics/s30_audit.py`, from `s14-r2-ens3/test_{A,B}_units.parquet` (no new runs). Built = LCZ 1–10, natural = A–G (water included). Errors are split into similar classes (Bechtel 2020 ≥ 0.67, same side of built/natural), built ↔ natural, and the rest. Cities need ≥ 10 polygons; city CIs are a city bootstrap.

**Pre-registration (S3.0.2): built-versus-natural accuracy ≥ 0.90 (pooled) in every region with ≥ 3 test-B cities.** Result: all pass.

## Test B by region

| region | polygons | cities | mean city κ | built share | built-vs-natural acc (pooled / city mean [95% CI]) | built recall | natural recall | errors: similar / built↔natural / other | ≥ 0.90? |
|---|---|---|---|---|---|---|---|---|---|
| Africa | 3,314 | 34 | 0.427 | 0.62 | 0.967 / 0.968 [0.954, 0.982] | 0.969 | 0.963 | 89% / 7% / 4% | yes |
| America-Central | 43 | 2 | 0.254 | 0.81 | 0.953 / 0.935  | 0.971 | 0.875 | 81% / 8% / 12% | – |
| America-North | 2,541 | 27 | 0.666 | 0.67 | 0.974 / 0.963 [0.945, 0.979] | 0.983 | 0.957 | 85% / 9% / 6% | yes |
| America-South | 642 | 15 | 0.521 | 0.37 | 0.967 / 0.951 [0.890, 0.989] | 0.954 | 0.975 | 91% / 8% / 1% | yes |
| Asia-East | 4,998 | 57 | 0.572 | 0.35 | 0.958 / 0.946 [0.927, 0.962] | 0.969 | 0.953 | 83% / 14% / 3% | yes |
| Asia-South | 1,676 | 26 | 0.461 | 0.40 | 0.937 / 0.951 [0.932, 0.969] | 0.918 | 0.950 | 81% / 13% / 6% | yes |
| Asia-Southeast | 591 | 12 | 0.551 | 0.40 | 0.944 / 0.962 [0.935, 0.986] | 1.000 | 0.907 | 81% / 19% / 0% | yes |
| Asia-West | 1,111 | 25 | 0.419 | 0.28 | 0.973 / 0.971 [0.943, 0.989] | 0.953 | 0.981 | 84% / 6% / 10% | yes |
| Europe | 2,416 | 43 | 0.683 | 0.40 | 0.962 / 0.967 [0.956, 0.978] | 0.954 | 0.967 | 81% / 15% / 4% | yes |
| Oceania | 61 | 1 | 0.890 | 0.44 | 1.000 / 1.000  | 1.000 | 1.000 | 100% / 0% / 0% | – |
| all | 17,393 | 242 | 0.548 | 0.46 | 0.962 / 0.959 [0.952, 0.966] | 0.966 | 0.958 | 85% / 11% / 4% | – |

## Test B by Köppen main group

| koppen_group | polygons | cities | mean city κ | built share | built-vs-natural acc (pooled / city mean [95% CI]) | built recall | natural recall | errors: similar / built↔natural / other |
|---|---|---|---|---|---|---|---|---|
| A | 3,863 | 43 | 0.434 | 0.51 | 0.954 / 0.949 [0.926, 0.966] | 0.958 | 0.950 | 88% / 10% / 2% |
| B | 3,428 | 49 | 0.452 | 0.46 | 0.973 / 0.971 [0.959, 0.981] | 0.974 | 0.972 | 87% / 6% / 6% |
| C | 8,218 | 121 | 0.610 | 0.44 | 0.962 / 0.959 [0.948, 0.968] | 0.967 | 0.957 | 82% / 13% / 5% |
| D | 1,883 | 29 | 0.623 | 0.44 | 0.956 / 0.959 [0.942, 0.974] | 0.963 | 0.952 | 79% / 16% / 4% |
| O | 1 | 0 | nan | 0.00 | 1.000 / nan  | nan | 1.000 | 0% / 0% / 0% |
| all | 17,393 | 242 | 0.548 | 0.46 | 0.962 / 0.959 [0.952, 0.966] | 0.966 | 0.958 | 85% / 11% / 4% |

## Test A (So2Sat culture-10) by city

| city | polygons | cities | mean city κ | built share | built-vs-natural acc (pooled / city mean [95% CI]) | built recall | natural recall | errors: similar / built↔natural / other |
|---|---|---|---|---|---|---|---|---|
| Guangzhou | 2,409 | 1 | 0.669 | 0.64 | 0.928 / 0.928  | 0.971 | 0.851 | 64% / 25% / 11% |
| Jakarta | 2,420 | 1 | 0.811 | 0.76 | 0.995 / 0.995  | 0.993 | 0.998 | 92% / 4% / 5% |
| Moscow | 2,420 | 1 | 0.509 | 0.57 | 0.996 / 0.996  | 0.994 | 0.999 | 98% / 1% / 1% |
| Mumbai | 2,421 | 1 | 0.445 | 0.57 | 0.973 / 0.973  | 0.954 | 0.999 | 87% / 5% / 7% |
| Munich | 2,420 | 1 | 0.887 | 0.50 | 0.971 / 0.971  | 0.943 | 1.000 | 69% / 29% / 2% |
| Nairobi | 2,417 | 1 | 0.602 | 0.68 | 0.982 / 0.982  | 0.973 | 1.000 | 94% / 5% / 0% |
| San_Jose | 2,417 | 1 | 0.681 | 0.57 | 0.978 / 0.978  | 0.965 | 0.997 | 86% / 8% / 6% |
| Santiago | 2,411 | 1 | 0.595 | 0.52 | 0.994 / 0.994  | 0.997 | 0.991 | 92% / 2% / 6% |
| Sydney | 2,419 | 1 | 0.724 | 0.64 | 0.986 / 0.986  | 0.988 | 0.983 | 91% / 6% / 3% |
| Tehran | 2,416 | 1 | 0.704 | 0.55 | 0.998 / 0.998  | 0.996 | 0.999 | 86% / 1% / 13% |
| all | 24,170 | 10 | 0.663 | 0.60 | 0.980 / 0.980 [0.967, 0.991] | 0.978 | 0.983 | 88% / 7% / 6% |
