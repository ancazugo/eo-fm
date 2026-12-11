# S3.5 — the global change sample (design per audit B3)

`src/diagnostics/s35_change.py sample` (seed 35) on `/maps/acz25/phd-thesis-data/output/lcz_multitemporal/global/v1.0`. 300 sites in `change_sample.csv` / `.kml` (blind); map side in `change_sample_key.csv`.

Population: 70,082,995 cells of 1 ha mapped in all eight years, > 500 m from a training or validation label (8,409,838 cells, 10.7% of the mapped domain, are left out for that).

| stratum | cells N_h | share | sites n_h | weight N_h/n_h | S2.5 rate of real change (for Neyman) |
|---|---|---|---|---|---|
| natural>built | 417,973 | 0.596% | 40 | 10,449 | 0.80 |
| built>bare | 39,601 | 0.057% | 40 | 990 | 0.53 |
| water change | 107,886 | 0.154% | 40 | 2,697 | 0.73 |
| other change | 64,783 | 0.092% | 25 | 2,591 | 0.55 |
| held back | 3,179,748 | 4.537% | 26 | 122,298 | 0.12 |
| buffer | 1,777,822 | 2.537% | 26 | 68,378 | 0.33 |
| stable built | 27,256,808 | 38.892% | 35 | 778,766 | 0.04 |
| stable natural | 29,974,396 | 42.770% | 39 | 768,574 | 0.05 |
| stable water | 7,263,978 | 10.365% | 29 | 250,482 | 0.14 |

Allocation: claimed change strata (natural>built, built>bare, water change) ≥ 40 sites; every stratum ≥ 25; the rest by Neyman allocation for the area of change. Within a stratum: equal-probability systematic sampling over cells ordered by region and tile (implicit stratification by region); spacing ≥ 500 m within a stratum only.

Sites per region:

| region          |   natural>built |   built>bare |   water change |   other change |   held back |   buffer |   stable built |   stable natural |   stable water |
|:----------------|----------------:|-------------:|---------------:|---------------:|------------:|---------:|---------------:|-----------------:|---------------:|
| Africa          |               8 |            1 |              3 |              1 |           4 |        4 |              3 |                4 |              4 |
| America-Central |               1 |            0 |              0 |              0 |           0 |        0 |              0 |                0 |              0 |
| America-North   |               6 |            2 |              3 |              1 |           4 |        4 |              9 |                5 |              5 |
| America-South   |               1 |            0 |              1 |              1 |           1 |        1 |              2 |                3 |              2 |
| Asia-East       |              14 |           22 |              9 |             16 |           6 |        9 |              8 |                7 |              7 |
| Asia-South      |               4 |            1 |             17 |              1 |           5 |        4 |              4 |                8 |              3 |
| Asia-Southeast  |               2 |            1 |              4 |              3 |           3 |        2 |              3 |                4 |              3 |
| Asia-West       |               2 |           13 |              2 |              1 |           1 |        1 |              2 |                2 |              2 |
| Europe          |               2 |            0 |              1 |              0 |           2 |        1 |              3 |                5 |              2 |
| Oceania         |               0 |            0 |              0 |              1 |           0 |        0 |              1 |                1 |              1 |

## How to label

The site is the inner 100 m box; the outer 300 m box is context. For each year 2017-2026 with usable imagery (Google Earth historical imagery), write the LCZ that covers most of the inner box (1-10, A-G); write NA for a year without usable imagery. Put the month of a visible change in change_year (YYYY-MM) if the imagery shows it, and anything unusual in notes.

The sheet shows no map classes. Columns 2017–2026: the LCZ per year (NA = no usable imagery).
