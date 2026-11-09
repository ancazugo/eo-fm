# S2.5 — checks without new labels

## 1. Per-year accuracy

Test-B polygons grouped by label year, each on its own year's map (different polygons each year, so read the trend loosely):

|   year |   ('r2', 'hmm') |   ('r2', 'raw') |   ('r4b', 'hmm') |   ('r4b', 'raw') |
|-------:|----------------:|----------------:|-----------------:|-----------------:|
|   2018 |           0.559 |           0.542 |            0.546 |            0.531 |
|   2019 |           0.561 |           0.545 |            0.570 |            0.556 |
|   2020 |           0.531 |           0.539 |            0.534 |            0.522 |
|   2021 |           0.540 |           0.529 |            0.561 |            0.551 |
|   2022 |           0.553 |           0.550 |            0.530 |            0.497 |
|   2023 |           0.596 |           0.541 |            0.587 |            0.600 |
|   2024 |           0.654 |           0.619 |            0.679 |            0.647 |

|   year |    n |   aois |
|-------:|-----:|-------:|
|   2018 |  502 |      7 |
|   2019 | 1335 |      5 |
|   2020 |  440 |      3 |
|   2021 | 1700 |      5 |
|   2022 |  294 |      6 |
|   2023 |  234 |      3 |
|   2024 |  910 |      2 |

Paired check (units S2.1 calls stable in their label year and in year y; label-year map vs year-y map), delta in kappa. Target: no year more than 0.03 below:

|   year |   ('culture-10 (test A)', 'r2', 'hmm') |   ('culture-10 (test A)', 'r2', 'raw') |   ('culture-10 (test A)', 'r4b', 'hmm') |   ('culture-10 (test A)', 'r4b', 'raw') |   ('test B', 'r2', 'hmm') |   ('test B', 'r2', 'raw') |   ('test B', 'r4b', 'hmm') |   ('test B', 'r4b', 'raw') |
|-------:|---------------------------------------:|---------------------------------------:|----------------------------------------:|----------------------------------------:|--------------------------:|--------------------------:|---------------------------:|---------------------------:|
|   2018 |                                  0.000 |                                  0.000 |                                   0.000 |                                   0.000 |                     0.000 |                    -0.005 |                      0.000 |                     -0.000 |
|   2019 |                                  0.000 |                                 -0.053 |                                   0.000 |                                  -0.086 |                     0.000 |                    -0.002 |                      0.000 |                      0.002 |
|   2020 |                                  0.000 |                                 -0.017 |                                   0.001 |                                  -0.059 |                     0.000 |                    -0.000 |                      0.000 |                      0.000 |
|   2021 |                                  0.000 |                                 -0.025 |                                   0.001 |                                  -0.040 |                     0.000 |                    -0.001 |                      0.000 |                     -0.003 |
|   2022 |                                  0.000 |                                 -0.012 |                                   0.000 |                                  -0.079 |                     0.000 |                    -0.011 |                      0.000 |                     -0.007 |
|   2023 |                                  0.000 |                                 -0.049 |                                  -0.000 |                                  -0.112 |                     0.000 |                    -0.011 |                      0.000 |                     -0.009 |
|   2024 |                                  0.000 |                                 -0.028 |                                  -0.000 |                                  -0.129 |                     0.000 |                    -0.003 |                      0.000 |                     -0.006 |
|   2025 |                                  0.000 |                                 -0.019 |                                  -0.000 |                                  -0.119 |                     0.000 |                     0.008 |                      0.000 |                     -0.034 |

## 2. Per-AOI spread (label-year kappa)

|                                       |   mean |   std |   min |   max |   aois |
|:--------------------------------------|-------:|------:|------:|------:|-------:|
| ('r2', 'hmm', 'culture-10 (test A)')  |  0.673 | 0.193 | 0.365 | 0.854 |  5.000 |
| ('r2', 'hmm', 'test B')               |  0.524 | 0.183 | 0.243 | 0.853 | 10.000 |
| ('r2', 'raw', 'culture-10 (test A)')  |  0.658 | 0.170 | 0.415 | 0.846 |  5.000 |
| ('r2', 'raw', 'test B')               |  0.517 | 0.156 | 0.309 | 0.823 | 10.000 |
| ('r4b', 'hmm', 'culture-10 (test A)') |  0.665 | 0.167 | 0.405 | 0.812 |  5.000 |
| ('r4b', 'hmm', 'test B')              |  0.523 | 0.166 | 0.280 | 0.807 | 10.000 |
| ('r4b', 'raw', 'culture-10 (test A)') |  0.643 | 0.176 | 0.401 | 0.823 |  5.000 |
| ('r4b', 'raw', 'test B')              |  0.516 | 0.154 | 0.301 | 0.807 | 10.000 |

| aoi                            | group               |   kappa |    n |
|:-------------------------------|:--------------------|--------:|-----:|
| Adelaide__30_227               | test B              |   0.853 |   74 |
| Ankara__30_11981               | test B              |   0.558 |  356 |
| Aracaju__30_1067               | test B              |   0.547 |  247 |
| Ardakan__30_8734               | test B              |   0.332 |  190 |
| Dar_Es_Salaam__30_12129        | test B              |   0.586 |  776 |
| Dortmund__30_3448              | test B              |   0.682 |  521 |
| Jakarta                        | culture-10 (test A) |   0.801 | 4546 |
| Mumbai                         | culture-10 (test A) |   0.365 | 4589 |
| Munich                         | culture-10 (test A) |   0.854 | 4081 |
| Nairobi                        | culture-10 (test A) |   0.624 | 4565 |
| Phoenix__30_12303              | test B              |   0.337 |  741 |
| Río_Piedras_San_Juan__30_11016 | test B              |   0.243 |   35 |
| Santiago                       | culture-10 (test A) |   0.721 | 4779 |
| Surabaya__30_5180              | test B              |   0.479 |  349 |
| Suzhou__30_2824                | test B              |   0.625 | 2126 |

## 3. Spurious change on S2.1-stable cells (flip rate per cell-year)

Cells inside units S2.1 calls stable in both years of the pair; 2021-2022 is the year the embeddings shift (S2.2).

| pair      |   ('r2', 'hmm') |   ('r2', 'raw') |   ('r4b', 'hmm') |   ('r4b', 'raw') |
|:----------|----------------:|----------------:|-----------------:|-----------------:|
| 2018-2019 |          0.0000 |          0.1763 |           0.0000 |           0.1673 |
| 2019-2020 |          0.0000 |          0.1438 |           0.0008 |           0.1322 |
| 2020-2021 |          0.0022 |          0.1185 |           0.0016 |           0.0871 |
| 2021-2022 |          0.0000 |          0.0541 |           0.0000 |           0.0582 |
| 2022-2023 |          0.0000 |          0.0686 |           0.0002 |           0.0781 |
| 2023-2024 |          0.0000 |          0.0450 |           0.0001 |           0.0605 |
| 2024-2025 |          0.0000 |          0.0533 |           0.0000 |           0.0628 |

| pair      |   ('r2', 'hmm') |
|:----------|----------------:|
| 2018-2019 |           12957 |
| 2019-2020 |           12724 |
| 2020-2021 |           13561 |
| 2021-2022 |            9973 |
| 2022-2023 |            9008 |
| 2023-2024 |            8672 |
| 2024-2025 |            8442 |

## 4. Revisit pairs inside the AOIs

Share of pairs whose overlap changes class on the map between the two label years (clipped to 2018-2025). `differ, not stable` = the labelled change; `agree` = no labelled change. Same-year annotators agree only 0.71, so most labelled differences are not change.

|                |   ('size', 'agree') |   ('size', 'differ, S2.1 stable') |   ('size', 'differ, not stable') |   ('mean', 'agree') |   ('mean', 'differ, S2.1 stable') |   ('mean', 'differ, not stable') |
|:---------------|--------------------:|----------------------------------:|---------------------------------:|--------------------:|----------------------------------:|---------------------------------:|
| ('r2', 'hmm')  |            1921.000 |                             7.000 |                          341.000 |               0.001 |                             0.000 |                            0.006 |
| ('r2', 'raw')  |            1921.000 |                             7.000 |                          341.000 |               0.197 |                             0.286 |                            0.284 |
| ('r4b', 'hmm') |            1921.000 |                             7.000 |                          341.000 |               0.004 |                             0.000 |                            0.003 |
| ('r4b', 'raw') |            1921.000 |                             7.000 |                          341.000 |               0.194 |                             0.286 |                            0.214 |

## 5. So2Sat vs WUDAPT, by S2.1 stability of the So2Sat patch

Area-weighted class agreement where So2Sat patches (label year 2018) and filtered WUDAPT polygons overlap. `stable to the WUDAPT year` = S2.1 calls the patch unchanged up to the polygon's label year, so disagreement there is between the sources, not change; `WUDAPT year <= 2018` has no gap S2.1 can measure. Same-year WUDAPT inter-annotator agreement: 0.71.

| so2sat_patch              |   overlap_km2 |   agreement |   polygons |
|:--------------------------|--------------:|------------:|-----------:|
| WUDAPT year <= 2018       |      6851.952 |       0.902 |   3700.000 |
| not shown stable          |     21468.333 |       0.859 |  11707.000 |
| stable to the WUDAPT year |      2246.520 |       0.936 |   1579.000 |

| city           |   WUDAPT year <= 2018 |   not shown stable |   stable to the WUDAPT year |   overlap_km2 |
|:---------------|----------------------:|-------------------:|----------------------------:|--------------:|
| Wuhan          |                 0.898 |              0.832 |                       0.997 |      5739.914 |
| Sao_Paulo      |                 0.987 |              0.934 |                       0.973 |      3883.084 |
| Berlin         |                 0.947 |              0.924 |                       0.944 |      3716.723 |
| Nanjing        |                 0.937 |              0.908 |                       0.990 |      2876.996 |
| Guangzhou      |                 0.789 |              0.720 |                       0.961 |      2096.805 |
| Rio_De_Janeiro |                 0.950 |              0.903 |                       0.954 |      1116.607 |
| Istanbul       |                 0.946 |              0.946 |                       1.000 |       913.627 |
| Paris          |               nan     |              0.980 |                       0.987 |       888.135 |
| Shanghai       |                 0.811 |              0.730 |                       0.850 |       695.047 |
| Beijing        |                 0.631 |              0.808 |                       0.687 |       676.780 |
| Melbourne      |               nan     |              0.822 |                       1.000 |       653.536 |
| London         |               nan     |              0.865 |                       0.914 |       647.935 |
| Hong_Kong      |                 0.796 |              0.816 |                       0.615 |       635.073 |
| Rome           |               nan     |              0.914 |                       0.930 |       481.519 |
| Changsha       |                 0.622 |              0.708 |                       0.975 |       452.309 |
| Vancouver      |               nan     |              0.858 |                       0.534 |       451.999 |
| New_York       |               nan     |              0.794 |                       0.503 |       432.350 |
| Amsterdam      |               nan     |              0.851 |                       0.859 |       388.044 |
| Los_Angeles    |                 0.969 |              0.860 |                       0.941 |       367.049 |
| Cairo          |                 0.926 |              0.467 |                       0.816 |       328.855 |
