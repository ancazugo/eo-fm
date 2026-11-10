# S3.1.1 — UTM-zone seams, with and without the cross-zone blend (2024 maps)

`src/diagnostics/s31_zone_seams.py`. Per city, the 100 m cells either side of the zone-boundary meridian are compared row by row, and the same at 20 control meridians 0.02–0.20° either side. **Seam ratio** = boundary / median of the controls (1 = no seam). *inside* = the boundary value is at or below the controls' p90.

**Pre-registration: with the blend, the boundary is inside the control scatter on ≥ 5 cities. Result: 5 of 7 cities (PASS).**

| city | rows | probability jump: cut → blend (ratio) | inside, blend | class change: cut → blend (ratio) | inside, blend |
|---|---|---|---|---|---|
| London | 281 | 0.110 (1.37) → 0.076 (0.95) | yes | 0.135 (1.07) → 0.078 (0.64) | yes |
| Accra_Tema | 269 | 0.059 (1.46) → 0.041 (1.16) | yes | 0.072 (1.29) → 0.030 (0.55) | yes |
| Munich_East | 281 | 0.110 (1.23) → 0.103 (1.17) | yes | 0.078 (1.02) → 0.068 (0.90) | yes |
| Stockholm | 280 | 0.111 (1.14) → 0.110 (1.12) | **no** | 0.143 (1.19) → 0.139 (1.15) | yes |
| Shenzhen | 276 | 0.131 (1.49) → 0.130 (1.48) | **no** | 0.243 (1.76) → 0.243 (1.72) | **no** |
| Brasilia | 273 | 0.125 (1.43) → 0.086 (0.99) | yes | 0.179 (1.20) → 0.114 (0.77) | yes |
| Calgary | 281 | 0.176 (2.23) → 0.088 (1.17) | yes | 0.285 (2.58) → 0.107 (0.97) | yes |
