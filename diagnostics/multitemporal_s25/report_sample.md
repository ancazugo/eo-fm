# S2.5 — the change sample

300 sites in `change_sample.csv` / `.kml`, R2 maps with the growth HMM, 2018 vs 2025. Strata and design: `src/diagnostics/s25_change.py`; cells within 500 m of a training label are left out. Cells are 1 ha.

| stratum        |   ('cells', 'enriched') |   ('cells', 'representative') |   ('sites', 'enriched') |   ('sites', 'representative') |
|:---------------|------------------------:|------------------------------:|------------------------:|------------------------------:|
| natural>built  |                   18556 |                         21878 |                      25 |                            25 |
| built>bare     |                    6842 |                          1796 |                      20 |                            15 |
| water change   |                    5965 |                          2356 |                      20 |                            15 |
| other change   |                    7189 |                          7358 |                      15 |                            20 |
| held back      |                   52460 |                        143157 |                      25 |                            25 |
| buffer         |                   69133 |                        110245 |                      10 |                            15 |
| stable built   |                  201121 |                       1527548 |                      10 |                            25 |
| stable natural |                  432229 |                       2247416 |                       5 |                            20 |
| stable water   |                   85089 |                        549371 |                       3 |                             7 |

Sites per AOI:

|                                                      |   natural>built |   built>bare |   water change |   other change |   held back |   buffer |   stable built |   stable natural |   stable water |
|:-----------------------------------------------------|----------------:|-------------:|---------------:|---------------:|------------:|---------:|---------------:|-----------------:|---------------:|
| ('enriched', 'Addis_Ababa')                          |               2 |            2 |              0 |              1 |           2 |        0 |              1 |                0 |              1 |
| ('enriched', 'Berlin_Gruenheide')                    |               2 |            0 |              1 |              2 |           2 |        1 |              0 |                1 |              0 |
| ('enriched', 'Cairo_NAC')                            |               2 |            2 |              0 |              1 |           2 |        0 |              1 |                1 |              0 |
| ('enriched', 'Dhaka_Purbachal')                      |               2 |            1 |              2 |              1 |           2 |        1 |              1 |                0 |              0 |
| ('enriched', 'Ho_Chi_Minh_Thu_Duc')                  |               3 |            3 |              2 |              1 |           2 |        1 |              1 |                0 |              1 |
| ('enriched', 'Jeddah')                               |               2 |            3 |              2 |              1 |           2 |        1 |              0 |                0 |              0 |
| ('enriched', 'Lagos_Lekki')                          |               2 |            2 |              2 |              1 |           2 |        1 |              1 |                0 |              0 |
| ('enriched', 'Mexico_City_AIFA')                     |               2 |            2 |              3 |              1 |           2 |        1 |              1 |                1 |              1 |
| ('enriched', 'Noida_Jewar')                          |               2 |            1 |              2 |              2 |           2 |        1 |              1 |                0 |              0 |
| ('enriched', 'Nusantara')                            |               2 |            0 |              2 |              1 |           3 |        1 |              1 |                1 |              0 |
| ('enriched', 'Phnom_Penh')                           |               2 |            2 |              2 |              1 |           2 |        1 |              1 |                0 |              0 |
| ('enriched', 'Xiongan')                              |               2 |            2 |              2 |              2 |           2 |        1 |              1 |                1 |              0 |
| ('representative', 'Adelaide__30_227')               |               2 |            0 |              1 |              1 |           1 |        1 |              2 |                1 |              1 |
| ('representative', 'Ankara__30_11981')               |               1 |            1 |              1 |              2 |           2 |        1 |              2 |                1 |              0 |
| ('representative', 'Aracaju__30_1067')               |               2 |            1 |              1 |              1 |           1 |        1 |              1 |                1 |              0 |
| ('representative', 'Ardakan__30_8734')               |               2 |            1 |              1 |              1 |           2 |        1 |              2 |                1 |              1 |
| ('representative', 'Dar_Es_Salaam__30_12129')        |               2 |            1 |              1 |              1 |           2 |        1 |              2 |                2 |              1 |
| ('representative', 'Dortmund__30_3448')              |               2 |            1 |              1 |              2 |           1 |        1 |              1 |                2 |              0 |
| ('representative', 'Jakarta')                        |               2 |            2 |              2 |              2 |           2 |        1 |              1 |                1 |              0 |
| ('representative', 'Mumbai')                         |               2 |            2 |              2 |              2 |           2 |        1 |              1 |                2 |              0 |
| ('representative', 'Munich')                         |               1 |            0 |              0 |              1 |           2 |        1 |              2 |                1 |              1 |
| ('representative', 'Nairobi')                        |               1 |            1 |              0 |              2 |           1 |        1 |              2 |                1 |              1 |
| ('representative', 'Phoenix__30_12303')              |               2 |            2 |              1 |              1 |           2 |        1 |              1 |                1 |              1 |
| ('representative', 'Río_Piedras_San_Juan__30_11016') |               1 |            0 |              0 |              1 |           2 |        1 |              2 |                2 |              1 |
| ('representative', 'Santiago')                       |               2 |            1 |              1 |              1 |           2 |        1 |              2 |                1 |              0 |
| ('representative', 'Surabaya__30_5180')              |               1 |            0 |              1 |              0 |           1 |        1 |              2 |                1 |              0 |
| ('representative', 'Suzhou__30_2824')                |               2 |            2 |              2 |              2 |           2 |        1 |              2 |                2 |              0 |

## How to label

Compare the 300 m square (outer box) in the earliest imagery of 2018, or the latest before it, with the newest (2025 or the latest available). Judge the LCZ that covers most of the square; the inner box is the map cell. same = the same LCZ in both (new or removed buildings are fine if the class holds); changed = a different LCZ now: put the 2018 class in from_lcz and the new one in to_lcz (1-10, A-G), and the year it happened in change_year if the imagery shows it; cant_tell = no usable imagery, or in between two classes.

The sheet is blind: it shows no map classes (those are in `change_sample_key.csv`, which `estimate` joins back). Fill `imagery_years` with the two image dates compared, e.g. `2018-03/2025-06`.
