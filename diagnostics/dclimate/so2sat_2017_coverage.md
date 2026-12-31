### Task 1.75.1 — Nodata population on the full cultural split

Every patch of every split, no pairing and no sampling — 400,673 patch reads across 1 families. Generated 2026-12-18T01:43:53+00:00.

#### Headline — coverage and invalid data per family and split

| family | split | on disk | missing | invalid px | patches w/ any | p50 | p90 | p99 | max | truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| `tesserav1.1_dclimate` | training | 352,366 | 0 (0.00%) | 34.8776% | 66.11% | 6.6116% | 100.0000% | 100.0000% | 100.00% | 0 |
| `tesserav1.1_dclimate` | validation | 24,119 | 0 (0.00%) | 24.2782% | 58.01% | 1.1938% | 100.0000% | 100.0000% | 100.00% | 0 |
| `tesserav1.1_dclimate` | testing | 24,188 | 0 (0.00%) | 23.0923% | 54.38% | 0.3673% | 100.0000% | 100.0000% | 100.00% | 0 |

`missing` counts patches present in `patches_reference_rxr.gpkg` with no npy on disk. `truncated` counts native crops below 0.85 x the family's own median native size — extracted before `exact_footprint_4326`, and stretched to the model's patch size rather than dropped. The rule is relative because the 10 m families crop near 33 px and 30 m `seamless` near 12.

#### Counts above each candidate drop threshold (training split)

| family | >5% | >10% | >25% | >50% |
|---|---|---|---|---|
| `tesserav1.1_dclimate` | 182,513 | 166,118 | 140,893 | 119,263 |

#### Per-patch invalid-fraction histogram (training split)

| bucket | `tesserav1.1_dclimate` |
|---|---|
| exactly 0 | 119,423 |
| 0-0.1% | 331 |
| 0.1-1% | 19,550 |
| 1-5% | 30,548 |
| 5-10% | 16,396 |
| 10-25% | 25,217 |
| 25-50% | 21,615 |
| 50-75% | 19,653 |
| 75-100% | 99,633 |

#### Coverage bias by city

Cities sorted by AlphaEarth mean invalid fraction. **Bold** = one of the 10 held-out cultural-split cities (validation and testing draw from the same 10, so a hole there lands on both).

| city | held out | coop invalid | coop >25% | tessera missing | tessera truncated | seamless missing | n patches |
|---|---|---|---|---|---|---|---|
| Amsterdam |  | 0.0000% | 0 | 3,451 | 0 | 3,451 | 3,451 |
| Beijing |  | 0.0000% | 0 | 5,392 | 0 | 5,392 | 5,392 |
| Berlin |  | 0.0000% | 0 | 19,130 | 0 | 19,130 | 19,130 |
| Bogota |  | 0.0000% | 0 | 8 | 0 | 8 | 8 |
| Buenos Aires |  | 0.0000% | 0 | 5 | 0 | 5 | 5 |
| Cairo |  | 0.0000% | 0 | 17,445 | 0 | 17,445 | 17,445 |
| Cape Town |  | 0.0000% | 0 | 11,252 | 0 | 11,252 | 11,252 |
| Caracas |  | 0.0000% | 0 | 12 | 0 | 12 | 12 |
| Changsha |  | 0.0000% | 0 | 4,667 | 0 | 4,667 | 4,667 |
| Chicago |  | 0.0000% | 0 | 48 | 0 | 48 | 48 |
| Cologne |  | 0.0000% | 0 | 15,265 | 0 | 15,265 | 15,265 |
| Dhaka |  | 0.0000% | 0 | 30 | 0 | 30 | 30 |
| **Guangzhou** | yes | 0.0000% | 0 | 9,822 | 0 | 9,822 | 9,822 |
| Hong Kong |  | 0.0000% | 0 | 4,298 | 0 | 4,298 | 4,298 |
| Istanbul |  | 0.0000% | 0 | 20,431 | 0 | 20,431 | 20,431 |
| **Jakarta** | yes | 0.0000% | 0 | 4,831 | 0 | 4,831 | 4,831 |
| Karachi |  | 0.0000% | 0 | 1,140 | 0 | 1,140 | 1,140 |
| Lima |  | 0.0000% | 0 | 48 | 0 | 48 | 48 |
| Lisbon |  | 0.0000% | 0 | 1,258 | 0 | 1,258 | 1,258 |
| London |  | 0.0000% | 0 | 27,340 | 0 | 27,340 | 27,340 |
| Los Angeles |  | 0.0000% | 0 | 11,905 | 0 | 11,905 | 11,905 |
| Madrid |  | 0.0000% | 0 | 6,785 | 0 | 6,785 | 6,785 |
| Melbourne |  | 0.0000% | 0 | 35,093 | 0 | 35,093 | 35,093 |
| Milan |  | 0.0000% | 0 | 2,963 | 0 | 2,963 | 2,963 |
| **Moscow** | yes | 0.0000% | 0 | 4,831 | 0 | 4,831 | 4,831 |
| **Mumbai** | yes | 0.0000% | 0 | 4,834 | 0 | 4,834 | 4,834 |
| **Munich** | yes | 0.0000% | 0 | 4,832 | 0 | 4,832 | 4,832 |
| **Nairobi** | yes | 0.0000% | 0 | 4,828 | 0 | 4,828 | 4,828 |
| Nanjing |  | 0.0000% | 0 | 6,356 | 0 | 6,356 | 6,356 |
| New York |  | 0.0000% | 0 | 20,371 | 0 | 20,371 | 20,371 |
| Osaka [Kyoto] |  | 0.0000% | 0 | 6,443 | 0 | 6,443 | 6,443 |
| Paris |  | 0.0000% | 0 | 12,511 | 0 | 12,511 | 12,511 |
| Philadelphia |  | 0.0000% | 0 | 2 | 0 | 2 | 2 |
| Qingdao |  | 0.0000% | 0 | 5,482 | 0 | 5,482 | 5,482 |
| Quezon City [Manila] |  | 0.0000% | 0 | 384 | 0 | 384 | 384 |
| Rawalpindi [Islamabad] |  | 0.0000% | 0 | 8,108 | 0 | 8,108 | 8,108 |
| Rio De Janeiro |  | 0.0000% | 0 | 13,596 | 0 | 13,596 | 13,596 |
| Rome |  | 0.0000% | 0 | 5,347 | 0 | 5,347 | 5,347 |
| Salvador |  | 0.0000% | 0 | 1 | 0 | 1 | 1 |
| **San Jose** | yes | 0.0000% | 0 | 4,812 | 0 | 4,812 | 4,812 |
| **Santiago** | yes | 0.0000% | 0 | 4,798 | 0 | 4,798 | 4,798 |
| Shanghai |  | 0.0000% | 0 | 7,304 | 0 | 7,304 | 7,304 |
| **Sydney** | yes | 0.0000% | 0 | 4,830 | 0 | 4,830 | 4,830 |
| São Paulo |  | 0.0000% | 0 | 19,570 | 0 | 19,570 | 19,570 |
| **Tehran** | yes | 0.0000% | 0 | 4,827 | 0 | 4,827 | 4,827 |
| Tokyo |  | 0.0000% | 0 | 884 | 0 | 884 | 884 |
| Vancouver |  | 0.0000% | 0 | 30,657 | 0 | 30,657 | 30,657 |
| Washington D.C. |  | 0.0000% | 0 | 4,206 | 0 | 4,206 | 4,206 |
| Wuhan |  | 0.0000% | 0 | 8,261 | 0 | 8,261 | 8,261 |
| Zurich |  | 0.0000% | 0 | 2,515 | 0 | 2,515 | 2,515 |
| 东营区 |  | 0.0000% | 0 | 3,240 | 0 | 3,240 | 3,240 |

#### Coverage bias by LCZ class (training split, AlphaEarth)

| LCZ | invalid frac | patches | | LCZ | invalid frac | patches |
|---|---|---|---|---|---|---|

#### Corrected channel statistics — full unfiltered training population

Supersedes the Phase 0 (paired, n=5000, unmasked) and GATE 1 (n=20000, masked) tables. `masked` excludes nodata pixels; post-resize masked statistics are independent of the fill value by construction, so no fill had to be assumed.

| family | native unmasked | native masked | resized unmasked | resized masked | sentinel share of variance | `0.05 / median_std` |
|---|---|---|---|---|---|---|
| `tesserav1.1_dclimate` | 0.7928 | 0.8875 | 0.7722 | **0.8706** | 0.00% | **0.057** |
