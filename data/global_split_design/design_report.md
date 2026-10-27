# Global split design

block diameter <= 50 km, train buffer 20 km, test-B 15% / val 10% of WUDAPT labelled area, 5 CV folds, seed 0

## Size

| split   |   aois |   blocks |      km2 |
|:--------|-------:|---------:|---------:|
| test_A  |     29 |       10 |  12631.1 |
| test_B  |    319 |      158 |  24447   |
| train   |   1578 |     1007 | 153091   |
| val     |    288 |      150 |  13417.9 |

## Stratum shares (region | Koppen group)

| stratum           |   test_A |   test_B |   train |   val |   map_target |
|:------------------|---------:|---------:|--------:|------:|-------------:|
| Asia-East|C       |     42.4 |     19.2 |    26.1 |  26.4 |         16.4 |
| Asia-Southeast|A  |      3.9 |      3.3 |     1.6 |   0   |          9.5 |
| America-North|C   |      5.7 |      5.1 |     5.1 |   2.2 |          8.8 |
| Europe|C          |      3.9 |      6.7 |    10.9 |  18.8 |          6.5 |
| Asia-South|A      |      5.2 |      1.6 |     2.4 |   0   |          6.4 |
| America-North|D   |      0   |      1.8 |     0.7 |   1.2 |          6.4 |
| Asia-South|C      |      0   |      0.9 |     1.6 |   0   |          5.5 |
| Asia-South|B      |      3.9 |     12.2 |     5.5 |   1.2 |          4.2 |
| Africa|A          |      4.5 |     15.5 |     5.5 |   9.1 |          4   |
| Asia-East|D       |      0   |      4.3 |     4.5 |   5.2 |          3.8 |
| Europe|D          |      7.1 |      3.6 |     2.7 |   7.1 |          3.7 |
| Africa|B          |      0   |      5.2 |     4.6 |   6.6 |          3   |
| Asia-West|B       |      0   |      2.7 |     2.8 |   0.5 |          3   |
| America-North|B   |      0   |      2.7 |     0.9 |   1.4 |          2.7 |
| America-South|A   |      0   |      2.6 |     4.8 |   4.4 |          2.4 |
| America-South|C   |      0.6 |      3.6 |     3.3 |   5.2 |          2.3 |
| Asia-East|B       |      0   |      2.2 |     2.4 |   2.4 |          2.1 |
| Africa|C          |      0.3 |      5.5 |     2.1 |   5.1 |          2   |
| Asia-West|C       |      0   |      0.9 |     2.3 |   0.4 |          1.6 |
| America-North|A   |      0   |      0   |     0.3 |   0   |          1   |
| Oceania|C         |     10.3 |      0   |     1.2 |   0   |          1   |
| America-Central|A |      0   |      0.1 |     0.2 |   1.6 |          0.9 |
| Europe|B          |      0   |      0.1 |     1.7 |   1.2 |          0.9 |
| America-South|B   |      6.4 |      0   |     0.5 |   0   |          0.7 |
| Asia-East|A       |      0   |      0   |     0.2 |   0   |          0.2 |
| Asia-West|D       |      0   |      0   |     0.1 |   0   |          0.1 |
| Oceania|B         |      0   |      0.1 |     0.1 |   0   |          0.1 |
| America-Central|C |      0   |      0   |     0   |   0   |          0.1 |
| America-North|O   |      0   |      0   |     1.4 |   0   |          0   |
| America-North|E   |      0   |      0   |     0   |   0   |          0   |
| Africa|O          |      0   |      0   |     0   |   0   |          0   |
| Asia-Southeast|O  |      0   |      0   |     0   |   0   |          0   |
| America-South|E   |      0   |      0   |     0.1 |   0   |          0   |
| Asia-East|O       |      0   |      0   |     1.1 |   0   |          0   |
| Asia-East|E       |      0   |      0   |     0.2 |   0   |          0   |
| America-South|O   |      0   |      0   |     0.2 |   0   |          0   |
| Asia-West|O       |      0   |      0.1 |     0   |   0   |          0   |
| Asia-West|E       |      0   |      0   |     0.1 |   0   |          0   |
| Asia-South|E      |      0   |      0   |     0.1 |   0   |          0   |
| Asia-South|O      |      0   |      0   |     0   |   0   |          0   |
| Asia-South|D      |      5.3 |      0   |     0.3 |   0   |          0   |
| Europe|A          |      0   |      0   |     0   |   0   |          0   |
| Europe|O          |      0   |      0   |     0   |   0   |          0   |
| Oceania|O         |      0.3 |      0   |     2.3 |   0   |          0   |

## Labelled km2 per LCZ class

|     |   test_A |   test_B |   train |    val |
|:----|---------:|---------:|--------:|-------:|
| c1  |    285.2 |    113.5 |  1761.6 |   45.8 |
| c2  |    530.8 |    421.4 |  5066.3 |  224.4 |
| c3  |    735.9 |    741.4 |  8527.5 |  466.8 |
| c4  |    481.9 |    207.5 |  3175.3 |  112   |
| c5  |    420.5 |    522.4 |  4783.4 |  228.8 |
| c6  |    727.5 |   1361.7 |  9330.9 |  827   |
| c7  |    174.8 |    280.3 |  2253.3 |  130.8 |
| c8  |   1131.9 |    804   |  8623.9 |  503.4 |
| c9  |    654.4 |   1039   |  5521.9 |  725.4 |
| c10 |    452.6 |    512.2 |  4137.6 |  208.6 |
| c11 |   1620.7 |   4203.4 | 23379.8 | 2501.9 |
| c12 |    236.1 |    609.9 |  5165.5 |  749.6 |
| c13 |    882   |    589.6 |  4177.9 |  419.8 |
| c14 |   1379.3 |   2421.3 | 18482.5 | 2458.8 |
| c15 |    157.8 |   1002.1 |  6621.8 |  159.2 |
| c16 |    304.4 |   2697.8 | 10339.4 |  375.6 |
| c17 |   2455.1 |   6919.6 | 31742.4 | 3280.2 |

## Labelled km2 per label-year bin

|          |   test_A |   test_B |   train |    val |
|:---------|---------:|---------:|--------:|-------:|
| y<=2016  |   1194   |   1808.8 | 14686.2 | 1134.6 |
| y2017-18 |   4990.5 |   1312.8 | 40639.1 |  543.3 |
| y2019-21 |   4603.8 |  14863.7 | 53919.2 | 8475.4 |
| y>=2022  |   1842.7 |   6461.7 | 43846.6 | 3264.6 |

## Distance to nearest training AOI (km, p10/p50/p90)

- test_A: [34.0, 47.0, 232.0]
- test_B: [33.0, 58.0, 243.0]
- val: [36.0, 65.0, 263.0]
- map_targets: [9.0, 96.0, 443.0]

## Objective of the chosen sets

```
{
  "test_B": {
    "objective": 0.6584853085012069,
    "strata_l1": 0.30310372378664335,
    "dist_ks": 0.3543522925037726,
    "class_deficit": 0.0,
    "year_deficit": 0.0,
    "size_err": 0.0005146461053954592,
    "km2": 24447.035327135294
  },
  "val": {
    "objective": 1.1096845766971288,
    "strata_l1": 0.44918544030881724,
    "dist_ks": 0.3062179476042063,
    "class_deficit": 0.0,
    "year_deficit": 0.0,
    "size_err": 0.1771405943920526,
    "km2": 13417.887435620072
  }
}
```

Buffer drops 45,967 training polygons (24185.0 km2).

Revisit pairs in val/test: 12,709 (1,295 with a class change).

## Held-out AOIs

| split   | jrc_name                  | region          | koppen   |     km2 |   n_annotators |   nbr_conflict |
|:--------|:--------------------------|:----------------|:---------|--------:|---------------:|---------------:|
| test_A  | Guangzhou                 | Asia-East       | Cwa      | 4779.1  |             70 |           0.95 |
| test_A  | rural:51_35               | Asia-South      | Dsb      |  671.27 |              2 |         nan    |
| test_A  | Sydney                    | Oceania         | Cfa      |  624.86 |              7 |           0.39 |
| test_A  | Mumbai                    | Asia-South      | Am       |  495    |            nan |         nan    |
| test_A  | Munich                    | Europe          | Cfb      |  494.8  |            nan |         nan    |
| test_A  | Jakarta                   | Asia-Southeast  | Af       |  494.69 |            nan |         nan    |
| test_A  | Moscow                    | Europe          | Dfb      |  494.69 |            nan |         nan    |
| test_A  | Sydney                    | Oceania         | Cfa      |  494.59 |            nan |         nan    |
| test_A  | Nairobi                   | Africa          | Aw       |  494.39 |            nan |         nan    |
| test_A  | Tehran                    | Asia-South      | BSk      |  494.28 |            nan |         nan    |
| test_A  | Guangzhou                 | Asia-East       | Cwa      |  493.16 |            nan |         nan    |
| test_A  | San Jose                  | America-North   | Csb      |  493.16 |            nan |         nan    |
| test_A  | Santiago                  | America-South   | BSk      |  491.52 |            nan |         nan    |
| test_A  | Santiago                  | America-South   | BSk      |  314.8  |              4 |           0.48 |
| test_A  | Munich                    | Europe          | Dfb      |  297.05 |              5 |           0.59 |
| test_A  | San Jose                  | America-North   | Csb      |  225.79 |              2 |           0.23 |
| test_A  | Campbelltown              | Oceania         | Cfa      |  184.8  |              7 |           0    |
| test_A  | Mumbai                    | Asia-South      | Am       |  165.93 |              5 |           0.26 |
| test_A  | Moscow                    | Europe          | Dfb      |   95.32 |              1 |           0.04 |
| test_A  | rural:-71_-34             | America-South   | Csa      |   80.33 |              3 |         nan    |
| test_A  | Nairobi                   | Africa          | Aw       |   72.23 |              3 |           0.27 |
| test_A  | 大岗镇                    | Asia-East       | Cwa      |   60.09 |             19 |           0.55 |
| test_A  | rural:151_-35             | Oceania         | Ocean    |   37.74 |              1 |         nan    |
| test_A  | Ongata Rongai             | Africa          | Cfb      |   24.82 |              3 |           0    |
| test_A  | Wanqingsha                | Asia-East       | Cwa      |   20.36 |              9 |           0.37 |
| test_A  | Ruaka                     | Africa          | Cfb      |   19.09 |              2 |           0    |
| test_A  | Zhukovsky                 | Europe          | Dfb      |   14.91 |              1 |           0    |
| test_A  | rural:107_-6              | Asia-Southeast  | Am       |    1.78 |              1 |         nan    |
| test_A  | rural:72_18               | Asia-South      | Am       |    0.48 |              1 |         nan    |
| test_B  | Suzhou                    | Asia-East       | Cfa      | 1336.25 |             21 |           0.36 |
| test_B  | Ardakan                   | Asia-South      | BWh      | 1026.8  |              3 |           0.07 |
| test_B  | rural:53_32               | Asia-South      | BWh      |  675.63 |              1 |         nan    |
| test_B  | Dar Es Salaam             | Africa          | Aw       |  659.89 |              2 |           0.33 |
| test_B  | Bandar Abbas              | Asia-South      | BWh      |  622.87 |              1 |           0.09 |
| test_B  | Accra                     | Africa          | Aw       |  606.83 |              2 |           0.28 |
| test_B  | Casablanca                | Africa          | Csa      |  556.82 |              1 |           0.37 |
| test_B  | rural:2_49                | Europe          | Cfb      |  444.75 |              3 |         nan    |
| test_B  | rural:32_-1               | Africa          | Af       |  444.09 |              1 |         nan    |
| test_B  | Dengfeng                  | Asia-East       | Dwa      |  419    |              8 |           0.28 |
| test_B  | Entebbe                   | Africa          | Af       |  397.98 |              2 |           0.28 |
| test_B  | rural:113_27              | Asia-East       | Cfa      |  396.07 |              2 |         nan    |
| test_B  | rural:121_30              | Asia-East       | Cfa      |  381.4  |             14 |         nan    |
| test_B  | rural:108_33              | Asia-East       | Dwb      |  360.98 |              6 |         nan    |
| test_B  | Mombasa                   | Africa          | Aw       |  352.38 |              1 |           0.03 |
| test_B  | Mogadishu                 | Africa          | BSh      |  350.21 |              1 |           0.36 |
| test_B  | Phoenix                   | America-North   | BWh      |  349.47 |              4 |           0.33 |
| test_B  | Surabaya                  | Asia-Southeast  | Aw       |  332.01 |              1 |           0.36 |
| test_B  | Tripoli                   | Africa          | BSh      |  328.8  |              2 |           0.32 |
| test_B  | Chaohu                    | Asia-East       | Cfa      |  327.38 |              9 |           0.32 |
| test_B  | Freetown                  | Africa          | Am       |  327.33 |              1 |           0.05 |
| test_B  | Saint Petersburg          | Europe          | Dfb      |  322.71 |              2 |           0.19 |
| test_B  | rural:0_5                 | Africa          | Aw       |  321    |              2 |         nan    |
| test_B  | rural:56_27               | Asia-South      | BWh      |  319.52 |              1 |         nan    |
| test_B  | Johannesburg              | Africa          | Cwb      |  299.01 |              4 |           0.35 |
| test_B  | Durban                    | Africa          | Cfa      |  295.87 |              2 |           0.14 |
| test_B  | Houston                   | America-North   | Cfa      |  278.51 |              4 |           0.16 |
| test_B  | rural:-112_33             | America-North   | BWh      |  271.75 |              2 |         nan    |
| test_B  | Bragança Paulista         | America-South   | Cfa      |  265.96 |              3 |           0.33 |
| test_B  | Kinshasa                  | Africa          | Aw       |  258.38 |              3 |           0.21 |
| test_B  | Diancheng                 | Asia-East       | Cwa      |  250.04 |              3 |           0.22 |
| test_B  | rural:113_23              | Asia-East       | Cwa      |  249.8  |             12 |         nan    |
| test_B  | Zagreb                    | Europe          | Cfa      |  249.27 |              3 |           0.38 |
| test_B  | rural:31_30               | Africa          | BWh      |  246.2  |             12 |         nan    |
| test_B  | Zhaoqing                  | Asia-East       | Cfa      |  244.52 |              8 |           0.31 |
| test_B  | Aracaju                   | America-South   | Aw       |  225.53 |              2 |           0.29 |
| test_B  | Warsaw                    | Europe          | Dfb      |  224.31 |              3 |           0.26 |
| test_B  | rural:117_31              | Asia-East       | Cfa      |  193.24 |              7 |         nan    |
| test_B  | Dortmund                  | Europe          | Cfb      |  193.02 |              5 |           0.34 |
| test_B  | rural:107_33              | Asia-East       | Dwb      |  186.72 |              5 |         nan    |
| test_B  | Santos                    | America-South   | Cfb      |  184.62 |              5 |           0.17 |
| test_B  | Dubai                     | Asia-West       | BWh      |  160.41 |              1 |           0.12 |
| test_B  | Kuala Lumpur              | Asia-Southeast  | Af       |  156.5  |              2 |           0.15 |
| test_B  | Jinshan                   | Asia-East       | Cfa      |  155.58 |             13 |           0.16 |
| test_B  | Dakar                     | Africa          | BSh      |  149.75 |              1 |           0.12 |
| test_B  | Huyi                      | Asia-East       | Cwa      |  146.05 |             18 |           0.07 |
| test_B  | Portland                  | America-North   | Csb      |  145.55 |              2 |           0.22 |
| test_B  | rural:111_40              | Asia-East       | BSk      |  143.38 |              3 |         nan    |
| test_B  | rural:55_-22              | Europe          | Cfb      |  142.47 |              3 |         nan    |
| test_B  | Brazzaville               | Africa          | Aw       |  140.93 |              2 |           0.03 |
| test_B  | Austin                    | America-North   | Cfa      |  138.45 |              1 |           0.15 |
| test_B  | rural:55_27               | Asia-South      | BWh      |  135.55 |              1 |         nan    |
| test_B  | rural:81_6                | Asia-South      | Aw       |  135.44 |              9 |         nan    |
| test_B  | Toronto                   | America-North   | Dfb      |  134.34 |              4 |           0.28 |
| test_B  | rural:-96_29              | America-North   | Cfa      |  130.18 |              2 |         nan    |
| test_B  | Sincan                    | Asia-West       | BSk      |  128.68 |              6 |           0.26 |
| test_B  | Praia Grande              | America-South   | Cfa      |  127.64 |             13 |           0    |
| test_B  | Haifa                     | Asia-West       | Csa      |  114.77 |              4 |           0.2  |
| test_B  | Kibomango                 | Africa          | Aw       |  114.49 |              3 |           0    |
| test_B  | rural:114_23              | Asia-East       | Cwa      |  107.47 |             12 |         nan    |
| test_B  | Ankara                    | Asia-West       | BSk      |  104.02 |              6 |           0.3  |
| test_B  | rural:-48_-17             | America-South   | Aw       |  103.02 |              3 |         nan    |
| test_B  | rural:-48_-25             | America-South   | Af       |  101.51 |              2 |         nan    |
| test_B  | rural:-47_-25             | America-South   | Cfa      |   99.49 |              3 |         nan    |
| test_B  | Fogang                    | Asia-East       | Cwa      |   98.27 |             17 |           0    |
| test_B  | Itapoã                    | America-South   | Aw       |   93.59 |              6 |           0    |
| test_B  | Bilbeis                   | Africa          | BWh      |   93.18 |             13 |           0    |
| test_B  | Columbia                  | America-North   | Cfa      |   91.43 |              3 |           0    |
| test_B  | Saint-Denis               | Europe          | Cfb      |   88.74 |              3 |           0.4  |
| test_B  | Ottawa                    | America-North   | Dfb      |   86.98 |              2 |           0.28 |
| test_B  | Yueqing                   | Asia-East       | Cfa      |   86.89 |              5 |           0.29 |
| test_B  | Shijiazhuang              | Asia-East       | BSk      |   85.1  |              4 |           0.21 |
| test_B  | Hohhot                    | Asia-East       | BSk      |   84.22 |              5 |           0.37 |
| test_B  | Hat Yai                   | Asia-Southeast  | Am       |   83.73 |              1 |           0.11 |
| test_B  | Guwahati                  | Asia-South      | Cwa      |   83.16 |              4 |           0.21 |
| test_B  | Ningbo                    | Asia-East       | Cfa      |   82.48 |              4 |           0.34 |
| test_B  | Baltimore                 | America-North   | Cfa      |   82.29 |              3 |           0.25 |
| test_B  | Kolpino                   | Europe          | Dfb      |   76.93 |              1 |           0.28 |
| test_B  | Zhao                      | Asia-East       | BSk      |   75.45 |              3 |           0    |
| test_B  | Lujiang                   | Asia-East       | Cfa      |   73.23 |              5 |           0.35 |
| test_B  | rural:-98_30              | America-North   | Cfa      |   73.22 |              1 |         nan    |
| test_B  | Abuja                     | Africa          | Aw       |   72.65 |              1 |           0.23 |
| test_B  | rural:31_-30              | Africa          | Cfa      |   70.69 |              2 |         nan    |
| test_B  | Indianapolis              | America-North   | Dfa      |   68.79 |              2 |           0.17 |
| test_B  | rural:80_8                | Asia-South      | Aw       |   67.19 |              8 |         nan    |
| test_B  | Tinglin                   | Asia-East       | Cfa      |   66.38 |             12 |           0.19 |
| test_B  | Rimini                    | Europe          | Cfa      |   65.51 |              1 |           0.14 |
| test_B  | rural:80_6                | Asia-South      | Af       |   63.44 |              9 |         nan    |
| test_B  | Philadelphia              | America-North   | Cfa      |   63.4  |              1 |           0.07 |
| test_B  | 三水区                    | Asia-East       | Cfa      |   60.12 |             11 |           0.36 |
| test_B  | Caracas                   | America-South   | Cfb      |   59.34 |              1 |           0.02 |
| test_B  | Lahore                    | Asia-South      | BSh      |   56.66 |              3 |           0.21 |
| test_B  | Krasnoyarsk               | Europe          | Dfb      |   55.06 |              1 |           0.11 |
| test_B  | Chicago                   | America-North   | Dfa      |   53.65 |              2 |           0.19 |
| test_B  | rural:-8_33               | Africa          | Csa      |   52.49 |              1 |         nan    |
| test_B  | Ribeirão Pires            | America-South   | Cfa      |   51.76 |              8 |           0    |
| test_B  | Al Ain                    | Asia-West       | BWh      |   51.03 |              1 |           0.18 |
| test_B  | Victoria                  | America-North   | Csb      |   50.65 |              1 |           0    |
| test_B  | Bangkok                   | Asia-Southeast  | Aw       |   50.57 |              1 |           0.09 |
| test_B  | Huizhou                   | Asia-East       | Cwa      |   49.26 |              7 |           0.28 |
| test_B  | Thiès                     | Africa          | BSh      |   48.14 |              1 |           0    |
| test_B  | Nice                      | Europe          | Csa      |   45.71 |              2 |           0.22 |
| test_B  | Gresik                    | Asia-Southeast  | Aw       |   44.69 |              1 |           0.25 |
| test_B  | Palermo                   | Europe          | Csa      |   43.97 |              1 |           0.15 |
| test_B  | 渭城区                    | Asia-East       | BSk      |   43.86 |              9 |           0.33 |
| test_B  | rural:44_33               | Asia-West       | BWh      |   42.75 |              2 |         nan    |
| test_B  | rural:-48_-16             | America-South   | Aw       |   41.97 |              2 |         nan    |
| test_B  | Amman                     | Asia-West       | BSk      |   40.32 |              5 |           0.18 |
| test_B  | rural:35_31               | Asia-West       | BSh      |   40.29 |              2 |         nan    |
| test_B  | rural:80_7                | Asia-South      | Aw       |   39.45 |              6 |         nan    |
| test_B  | Puebla                    | America-North   | Cwb      |   39.09 |              1 |           0.16 |
| test_B  | Alexandria                | Africa          | BWh      |   38.92 |              1 |           0.02 |
| test_B  | Asansol                   | Asia-South      | Cwa      |   38.41 |              2 |           0.4  |
| test_B  | Tomsk                     | Europe          | Dfb      |   37.9  |              1 |           0.12 |
| test_B  | Ulsan                     | Asia-East       | Cfa      |   37.88 |              4 |           0.13 |
| test_B  | Rohtak                    | Asia-South      | BSh      |   37.32 |              6 |           0.31 |
| test_B  | Helsinki                  | Europe          | Dfb      |   37.09 |              1 |           0.18 |
| test_B  | rural:7_51                | Europe          | Cfb      |   36.48 |              3 |         nan    |
| test_B  | Ulaanbaatar               | Asia-East       | BSk      |   35.67 |              1 |           0.32 |
| test_B  | Columbia                  | America-North   | Cfa      |   35.2  |              2 |           0.22 |
| test_B  | Meerut                    | Asia-South      | Cwa      |   33.33 |              5 |           0.12 |
| test_B  | Frankfurt Am Main         | Europe          | Cfb      |   33.16 |              4 |           0.23 |
| test_B  | Antwerp                   | Europe          | Cfb      |   33.13 |              2 |           0.07 |
| test_B  | rural:-55_-16             | America-South   | Aw       |   32.94 |              3 |         nan    |
| test_B  | Daegu                     | Asia-East       | Cwa      |   32.41 |              2 |           0.14 |
| test_B  | rural:89_27               | Asia-South      | Cwb      |   31.36 |              2 |         nan    |
| test_B  | rural:-122_37             | America-North   | Csb      |   30.83 |              2 |         nan    |
| test_B  | rural:101_2               | Asia-Southeast  | Af       |   29.28 |              1 |         nan    |
| test_B  | Ruiru                     | Africa          | Aw       |   29.16 |              3 |           0    |
| test_B  | 龙田镇                    | Asia-East       | Cfa      |   28.64 |              5 |           0.12 |
| test_B  | rural:81_8                | Asia-South      | Aw       |   28.38 |              2 |         nan    |
| test_B  | Münster                   | Europe          | Cfb      |   28.05 |              4 |           0.14 |
| test_B  | Yongchuan                 | Asia-East       | Cfa      |   27.86 |              3 |           0    |
| test_B  | Buenos Aires              | America-South   | Cfa      |   27.7  |              1 |           0.14 |
| test_B  | Gujranwala                | Asia-South      | BSh      |   27.14 |              1 |           0.09 |
| test_B  | Jaipur                    | Asia-South      | BSh      |   26.74 |              2 |           0.18 |
| test_B  | Batam City                | Asia-Southeast  | Af       |   26.58 |              5 |           0    |
| test_B  | Oldenburg                 | Europe          | Cfb      |   26.51 |              2 |           0.02 |
| test_B  | 武清区                    | Asia-East       | BSk      |   25.54 |              6 |           0    |
| test_B  | Gaocheng                  | Asia-East       | BSk      |   25.23 |              3 |           0    |
| test_B  | Lishui                    | Asia-East       | Cfa      |   25.06 |              1 |           0.22 |
| test_B  | Chandigarh                | Asia-South      | Cwa      |   24.65 |              1 |           0.25 |
| test_B  | Yekaterinburg             | Europe          | Dfb      |   24.4  |              1 |           0.03 |
| test_B  | rural:108_34              | Asia-East       | Dwa      |   24.31 |              4 |         nan    |
| test_B  | Manchester                | Europe          | Cfb      |   24.28 |              1 |           0    |
| test_B  | Perm                      | Europe          | Dfb      |   23.77 |              2 |           0.19 |
| test_B  | Catia La Mar              | America-South   | Aw       |   22.64 |              1 |           0    |
| test_B  | rural:-81_43              | America-North   | Dfb      |   22.33 |              3 |         nan    |
| test_B  | Hagen                     | Europe          | Cfb      |   22.13 |              3 |           0.21 |
| test_B  | Nizhny Novgorod           | Europe          | Dfb      |   22.08 |              2 |           0.24 |
| test_B  | Maoming                   | Asia-East       | Cwa      |   21.89 |              3 |           0.4  |
| test_B  | rural:-47_-23             | America-South   | Cfb      |   21.85 |              3 |         nan    |
| test_B  | rural:36_33               | Asia-West       | BSk      |   21.77 |              1 |         nan    |
| test_B  | Huzhou                    | Asia-East       | Cfa      |   21.28 |              4 |           0.08 |
| test_B  | Tel Aviv                  | Asia-West       | Csa      |   20.78 |              4 |           0.32 |
| test_B  | Provo                     | America-North   | BSk      |   20.62 |              1 |           0    |
| test_B  | Centurion                 | Africa          | Cwb      |   20.61 |              3 |           0    |
| test_B  | 岗美村                    | Asia-East       | Cfa      |   20.31 |              6 |           0.25 |
| test_B  | Baqubah                   | Asia-West       | BWh      |   20.14 |              1 |           0.2  |
| test_B  | Binhai                    | Asia-East       | Dwa      |   20.13 |              4 |           0.06 |
| test_B  | Yangsan                   | Asia-East       | Cfa      |   19.77 |              5 |           0    |
| test_B  | Bengaluru                 | Asia-South      | Aw       |   19.25 |              4 |           0.19 |
| test_B  | Mojokerto                 | Asia-Southeast  | Am       |   19.23 |              1 |           0.13 |
| test_B  | Sacramento                | America-North   | Csa      |   19.05 |              2 |           0.06 |
| test_B  | Changxing                 | Asia-East       | Cfa      |   18.6  |              4 |           0.08 |
| test_B  | Vasai-Virar               | Asia-South      | Aw       |   18.46 |              1 |           0.15 |
| test_B  | Daveyton                  | Africa          | Cwb      |   18.14 |              2 |           0.4  |
| test_B  | Beilun                    | Asia-East       | Cfa      |   16.99 |              2 |           0    |
| test_B  | Pittsburgh                | America-North   | Dfa      |   16.83 |              1 |           0.22 |
| test_B  | rural:27_39               | Asia-West       | Csa      |   16.69 |              1 |         nan    |
| test_B  | rural:38_-7               | Africa          | Aw       |   16.67 |              2 |         nan    |
| test_B  | Quzhou                    | Asia-East       | Cfa      |   16.58 |              1 |           0    |
| test_B  | Zaragoza                  | Europe          | BSk      |   16.58 |              2 |           0.17 |
| test_B  | rural:39_-8               | Africa          | Aw       |   16.39 |              1 |         nan    |
| test_B  | rural:81_7                | Asia-South      | Aw       |   16.32 |              5 |         nan    |
| test_B  | Pinggu                    | Asia-East       | Dwa      |   16.04 |              6 |           0.37 |
| test_B  | Hebron                    | Asia-West       | Csa      |   16    |              1 |           0.2  |
| test_B  | Mersin                    | Asia-West       | Csa      |   15.93 |              2 |           0    |
| test_B  | rural:66_66               | Europe          | Dfc      |   15.92 |              1 |         nan    |
| test_B  | rural:54_25               | Asia-West       | Ocean    |   15.77 |              1 |         nan    |
| test_B  | Atlanta                   | America-North   | Cfa      |   15.75 |              1 |           0.1  |
| test_B  | Tongcheng                 | Asia-East       | Cfa      |   15.55 |              5 |           0.12 |
| test_B  | rural:116_-1              | Asia-Southeast  | Af       |   15    |              1 |         nan    |
| test_B  | Adelaide                  | Oceania         | BSk      |   14.84 |              1 |           0.17 |
| test_B  | rural:30_-30              | Africa          | Cfa      |   14.82 |              2 |         nan    |
| test_B  | Juiz De Fora              | America-South   | Cwa      |   14.8  |              2 |           0.24 |
| test_B  | Temecula                  | America-North   | BSh      |   14.74 |              2 |           0    |
| test_B  | Bhiwadi                   | Asia-South      | BSh      |   14.3  |              5 |           0.15 |
| test_B  | Netanya                   | Asia-West       | Csa      |   14.14 |              5 |           0.31 |
| test_B  | Husainīya                 | Asia-West       | BWh      |   14.08 |              2 |           0.4  |
| test_B  | rural:76_28               | Asia-South      | BSh      |   13.91 |              6 |         nan    |
| test_B  | Leiden                    | Europe          | Cfb      |   13.2  |              6 |           0    |
| test_B  | Pengzhou                  | Asia-East       | Cwa      |   12.92 |              4 |           0    |
| test_B  | Calgary                   | America-North   | Dfb      |   12.86 |              1 |           0    |
| test_B  | San Antonio               | America-North   | Cfa      |   12.78 |              1 |           0.14 |
| test_B  | Konut Sitesi              | Asia-West       | BSk      |   12.63 |              4 |           0    |
| test_B  | Kanpur                    | Asia-South      | BSh      |   12.63 |              1 |           0    |
| test_B  | Oslo                      | Europe          | Dfb      |   12.57 |              1 |           0.21 |
| test_B  | Río Piedras [San Juan]    | America-Central | Af       |   12.53 |              1 |           0.29 |
| test_B  | Rennes                    | Europe          | Cfb      |   12.27 |              1 |           0.19 |
| test_B  | Meru                      | Asia-Southeast  | Af       |   12.24 |              2 |           0    |
| test_B  | Seattle                   | America-North   | Csb      |   12.14 |              1 |           0    |
| test_B  | Niš                       | Europe          | Cfa      |   12.04 |              1 |           0.33 |
| test_B  | 双口                      | Asia-East       | BSk      |   11.83 |              4 |           0.26 |
| test_B  | Basel                     | Europe          | Cfb      |   11.73 |              1 |           0.07 |
| test_B  | rural:117_-1              | Asia-Southeast  | Af       |   11.73 |              1 |         nan    |
| test_B  | Seremban                  | Asia-Southeast  | Af       |   11.68 |              2 |           0    |
| test_B  | Wazirabad                 | Asia-South      | BSh      |   11.55 |              1 |           0    |
| test_B  | Bilbao                    | Europe          | Cfb      |   11.41 |              3 |           0.36 |
| test_B  | 北塘                      | Asia-East       | BSk      |   11.3  |              3 |           0    |
| test_B  | London                    | America-North   | Dfb      |   11.17 |              1 |           0.02 |
| test_B  | rural:7_43                | Europe          | Csb      |   11    |              1 |         nan    |
| test_B  | rural:11_44               | Europe          | Cfa      |   10.75 |              1 |         nan    |
| test_B  | Rostock                   | Europe          | Cfb      |   10.65 |              1 |           0    |
| test_B  | Algiers                   | Africa          | Csa      |   10.12 |              1 |           0    |
| test_B  | rural:72_65               | Europe          | Dfc      |    9.94 |              1 |         nan    |
| test_B  | Pingxiang                 | Asia-East       | Cfa      |    9.84 |              3 |           0.34 |
| test_B  | Rongchang                 | Asia-East       | Cfa      |    9.68 |              3 |           0.18 |
| test_B  | Málaga                    | Europe          | Csa      |    9.55 |              1 |           0.04 |
| test_B  | Thika                     | Africa          | Aw       |    9.55 |              2 |           0    |
| test_B  | Dazu                      | Asia-East       | Cfa      |    9.47 |              3 |           0    |
| test_B  | Rewari                    | Asia-South      | BSh      |    9.44 |              5 |           0    |
| test_B  | rural:16_45               | Europe          | Cfa      |    9.26 |              1 |         nan    |
| test_B  | rural:38_-8               | Africa          | Aw       |    9.24 |              1 |         nan    |
| test_B  | Los Teques                | America-South   | Cfb      |    9.22 |              1 |           0    |
| test_B  | Zibo                      | Asia-East       | Dwa      |    9.12 |              1 |           0.21 |
| test_B  | rural:-80_43              | America-North   | Dfb      |    9.09 |              3 |         nan    |
| test_B  | Dujiangyan                | Asia-East       | Cwa      |    8.96 |              4 |           0.27 |
| test_B  | Damascus                  | Asia-West       | BSk      |    8.92 |              1 |           0    |
| test_B  | Fuqing                    | Asia-East       | Cfa      |    8.86 |              6 |           0.27 |
| test_B  | rural:-80_40              | America-North   | Dfa      |    8.48 |              1 |         nan    |
| test_B  | Latakia                   | Asia-West       | Csa      |    8.41 |              2 |           0.02 |
| test_B  | Bologna                   | Europe          | Cfa      |    8.4  |              1 |           0.09 |
| test_B  | Melaka City               | Asia-Southeast  | Af       |    8.28 |              2 |           0    |
| test_B  | At Tarimiyah              | Asia-West       | BWh      |    8.2  |              2 |           0    |
| test_B  | Liling                    | Asia-East       | Cfa      |    7.99 |              2 |           0    |
| test_B  | Blackburn                 | Europe          | Cfb      |    7.99 |              1 |           0    |
| test_B  | Baraut                    | Asia-South      | Cwa      |    7.92 |              4 |           0    |
| test_B  | rural:37_-2               | Africa          | BSh      |    7.9  |              2 |         nan    |
| test_B  | rural:-99_30              | America-North   | Cfa      |    7.61 |              1 |         nan    |
| test_B  | rural:106_48              | Asia-East       | Dwb      |    7.17 |              1 |         nan    |
| test_B  | Tulkarm                   | Asia-West       | Csa      |    7.06 |              2 |           0    |
| test_B  | Balneário Camboriú        | America-South   | Cfa      |    6.98 |              2 |           0.07 |
| test_B  | rural:73_19               | Asia-South      | Am       |    6.68 |              2 |         nan    |
| test_B  | Valletta                  | Europe          | Csa      |    6.47 |              2 |           0    |
| test_B  | Antananarivo              | Africa          | Cwb      |    6.44 |              1 |           0.15 |
| test_B  | rural:28_-26              | Africa          | BSh      |    6.16 |              1 |         nan    |
| test_B  | Jizhou                    | Asia-East       | Dwa      |    6.15 |              4 |           0    |
| test_B  | Hamdi Al Bajaji           | Asia-West       | BWh      |    6.13 |              2 |           0.17 |
| test_B  | Tsakane                   | Africa          | Cwb      |    6.11 |              2 |           0    |
| test_B  | rural:-66_18              | America-Central | Af       |    6.1  |              1 |         nan    |
| test_B  | Hamadi Al Hamad           | Asia-West       | BWh      |    6.02 |              1 |           0    |
| test_B  | Rotterdam [The Hague]     | Europe          | Cfb      |    5.97 |              4 |           0.35 |
| test_B  | rural:7_44                | Europe          | Csb      |    5.79 |              2 |         nan    |
| test_B  | Rubuchi                   | Africa          | Aw       |    5.78 |              1 |           0.33 |
| test_B  | Tarsus                    | Asia-West       | Csa      |    5.74 |              2 |           0    |
| test_B  | rural:-38_-12             | America-South   | Aw       |    5.5  |              1 |         nan    |
| test_B  | rural:116_-2              | Asia-Southeast  | Af       |    5.33 |              1 |         nan    |
| test_B  | rural:-86_40              | America-North   | Dfa      |    5.3  |              1 |         nan    |
| test_B  | Pingtan                   | Asia-East       | Cfa      |    5.29 |              2 |           0    |
| test_B  | Caohu                     | Asia-East       | Cfa      |    5.26 |              6 |           0.12 |
| test_B  | Jerusalem                 | Asia-West       | Csa      |    5.18 |              1 |           0    |
| test_B  | Ghent                     | Europe          | Cfb      |    5.16 |              1 |           0    |
| test_B  | rural:-124_48             | America-North   | Csb      |    5.13 |              1 |         nan    |
| test_B  | rural:10_60               | Europe          | Dfb      |    4.98 |              1 |         nan    |
| test_B  | Chicago                   | America-North   | Dfa      |    4.92 |            nan |         nan    |
| test_B  | Jablah                    | Asia-West       | Csa      |    4.9  |              2 |           0.29 |
| test_B  | Boluo                     | Asia-East       | Cwa      |    4.69 |              6 |           0.38 |
| test_B  | rural:112_27              | Asia-East       | Cfa      |    4.64 |              4 |         nan    |
| test_B  | Moreno Valley             | America-North   | BSh      |    4.45 |              2 |           0    |
| test_B  | Wiesbaden                 | Europe          | Cfb      |    4.39 |              1 |           0.06 |
| test_B  | rural:20_52               | Europe          | Dfb      |    3.95 |              2 |         nan    |
| test_B  | Breda                     | Europe          | Cfb      |    3.52 |              2 |           0    |
| test_B  | Rawang                    | Asia-Southeast  | Af       |    3.52 |              2 |           0    |
| test_B  | rural:85_56               | Europe          | Dfb      |    3.3  |              1 |         nan    |
| test_B  | rural:-123_45             | America-North   | Csb      |    3.23 |              2 |         nan    |
| test_B  | rural:12_43               | Europe          | Cfa      |    3.13 |              1 |         nan    |
| test_B  | rural:-59_-35             | America-South   | Cfa      |    3.06 |              1 |         nan    |
| test_B  | rural:34_37               | Asia-West       | Dsb      |    2.86 |              1 |         nan    |
| test_B  | 周村区                    | Asia-East       | Dwa      |    2.52 |              1 |           0.29 |
| test_B  | Itajaí                    | America-South   | Cfa      |    2.46 |              1 |           0    |
| test_B  | rural:104_1               | Asia-Southeast  | Af       |    1.99 |              1 |         nan    |
| test_B  | rural:30_60               | Europe          | Dfb      |    1.93 |              1 |         nan    |
| test_B  | Meftah                    | Africa          | Csa      |    1.81 |              1 |           0    |
| test_B  | rural:-112_40             | America-North   | Dsc      |    1.7  |              1 |         nan    |
| test_B  | rural:-114_51             | America-North   | Dfb      |    1.63 |              1 |         nan    |
| test_B  | rural:-2_48               | Europe          | Cfb      |    1.58 |              1 |         nan    |
| test_B  | rural:129_35              | Asia-East       | Dwa      |    1.5  |              1 |         nan    |
| test_B  | Sialkot                   | Asia-South      | Cwa      |    1.46 |              1 |           0    |
| test_B  | rural:26_39               | Asia-West       | Csa      |    1.4  |              1 |         nan    |
| test_B  | rural:11_60               | Europe          | Dfb      |    1.39 |              1 |         nan    |
| test_B  | Modinagar                 | Asia-South      | Cwa      |    1.31 |              6 |           0.09 |
| test_B  | rural:-18_14              | Africa          | BSh      |    1.25 |              1 |         nan    |
| test_B  | Caracas                   | America-South   | Aw       |    1.23 |            nan |         nan    |
| test_B  | rural:-122_36             | America-North   | Csb      |    1.11 |              1 |         nan    |
| test_B  | Blida                     | Africa          | Csa      |    1.02 |              1 |           0    |
| test_B  | rural:-86_39              | America-North   | Dfa      |    0.98 |              1 |         nan    |
| test_B  | rural:-98_19              | America-North   | Cwb      |    0.95 |              1 |         nan    |
| test_B  | Ambatolampy Tsimahafotsy  | Africa          | Cwb      |    0.81 |              1 |           0    |
| test_B  | rural:-99_29              | America-North   | Cfa      |    0.64 |              1 |         nan    |
| test_B  | Modi'In Illit             | Asia-West       | Csa      |    0.55 |              2 |           0    |
| test_B  | Buenos Aires              | America-South   | Cfa      |    0.51 |            nan |         nan    |
| test_B  | rural:3_49                | Europe          | Cfb      |    0.5  |              1 |         nan    |
| test_B  | rural:117_-2              | Asia-Southeast  | Af       |    0.49 |              1 |         nan    |
| test_B  | rural:36_35               | Asia-West       | Csa      |    0.39 |              1 |         nan    |
| test_B  | rural:128_35              | Asia-East       | Cwa      |    0.36 |              2 |         nan    |
| test_B  | rural:14_36               | Europe          | Csa      |    0.32 |              1 |         nan    |
| test_B  | rural:29_30               | Africa          | BWh      |    0.32 |              1 |         nan    |
| test_B  | rural:77_13               | Asia-South      | Aw       |    0.29 |              1 |         nan    |
| test_B  | rural:8_49                | Europe          | Cfb      |    0.25 |              1 |         nan    |
| test_B  | rural:-4_43               | Europe          | Cfb      |    0.23 |              1 |         nan    |
| test_B  | rural:92_26               | Asia-South      | Cwa      |    0.21 |              1 |         nan    |
| test_B  | rural:116_30              | Asia-East       | Cfa      |    0.21 |              2 |         nan    |
| test_B  | Philadelphia              | America-North   | Cfa      |    0.2  |            nan |         nan    |
| test_B  | 营城镇                    | Asia-East       | Dwa      |    0.2  |              1 |           0    |
| test_B  | rural:-76_45              | America-North   | Dfb      |    0.17 |              1 |         nan    |
| test_B  | rural:36_31               | Asia-West       | BWh      |    0.1  |              1 |         nan    |
| test_B  | rural:138_-35             | Oceania         | BSk      |    0.07 |              1 |         nan    |
| test_B  | Baghpat                   | Asia-South      | BSh      |    0.05 |              1 |           0    |
| val     | 金峰镇                    | Asia-East       | Cfa      |  324.81 |             10 |           0.25 |
| val     | Ouagadougou               | Africa          | BSh      |  246.56 |              1 |           0.03 |
| val     | rural:26_45               | Europe          | Dfb      |  236.44 |              2 |         nan    |
| val     | Matsuyama                 | Asia-East       | Cfa      |  232.16 |              1 |           0    |
| val     | Bahía Blanca              | America-South   | Cfa      |  187.74 |              1 |           0.24 |
| val     | Kisumu                    | Africa          | Af       |  183.61 |              1 |           0    |
| val     | rural:115_39              | Asia-East       | Dwa      |  182.93 |              7 |         nan    |
| val     | Somanya                   | Africa          | Aw       |  178.49 |              2 |           0    |
| val     | Las Vegas                 | America-North   | BWh      |  173.23 |              2 |           0.2  |
| val     | Maputo                    | Africa          | Aw       |  170.56 |              1 |           0.15 |
| val     | Vienna                    | Europe          | Cfb      |  166.99 |              3 |           0.14 |
| val     | rural:120_27              | Asia-East       | Cfa      |  166.15 |              3 |         nan    |
| val     | rural:-17_14              | Africa          | BSh      |  165.01 |              1 |         nan    |
| val     | Lomé                      | Africa          | Aw       |  163.05 |              1 |           0.05 |
| val     | Sao Goncalo               | America-South   | Am       |  158.02 |              7 |           0.21 |
| val     | Novosibirsk               | Europe          | Dfb      |  157.48 |              4 |           0.33 |
| val     | Nanxun                    | Asia-East       | Cfa      |  157.19 |              7 |           0.31 |
| val     | Lubumbashi                | Africa          | Cwa      |  156.54 |              1 |           0.03 |
| val     | Hamburg                   | Europe          | Cfb      |  155.48 |              3 |           0.1  |
| val     | São Luís                  | America-South   | Aw       |  146.33 |              1 |           0.37 |
| val     | Split                     | Europe          | Csa      |  145.87 |              3 |           0.35 |
| val     | rural:-65_46              | America-North   | Dfb      |  142.55 |              3 |         nan    |
| val     | Kanazawa                  | Asia-East       | Cfa      |  133.61 |              1 |           0.14 |
| val     | Lusaka                    | Africa          | Cwa      |  133.27 |              1 |           0.06 |
| val     | Conakry                   | Africa          | Am       |  129.19 |              1 |           0.06 |
| val     | Sao Jose Dos Campos       | America-South   | Cfa      |  127.15 |              5 |           0.19 |
| val     | Rijeka                    | Europe          | Cfa      |  122.45 |              1 |           0.36 |
| val     | Londrina                  | America-South   | Cfa      |  119.9  |              2 |           0.33 |
| val     | Katowice                  | Europe          | Dfb      |  119.9  |              2 |           0.26 |
| val     | rural:18_42               | Europe          | Csa      |  119    |              1 |         nan    |
| val     | Poznan                    | Europe          | Dfb      |  118.7  |              4 |           0.31 |
| val     | Tunis                     | Africa          | Csa      |  118.24 |              6 |           0.28 |
| val     | Montpellier               | Europe          | Csa      |  117.53 |              2 |           0.17 |
| val     | rural:18_40               | Europe          | BSk      |  116.99 |              2 |         nan    |
| val     | Yaounde                   | Africa          | Aw       |  107.51 |              1 |           0.11 |
| val     | Ezhou                     | Asia-East       | Cfa      |  106.34 |             10 |           0.07 |
| val     | Huanggang                 | Asia-East       | Cfa      |  105.75 |             14 |           0    |
| val     | Kumasi                    | Africa          | Aw       |  103.16 |              1 |           0.04 |
| val     | rural:15_44               | Europe          | Cfa      |  102.93 |              1 |         nan    |
| val     | Babruysk                  | Europe          | Dfb      |  102.59 |              1 |           0.4  |
| val     | Sfax                      | Africa          | BWh      |   97.82 |              1 |           0.15 |
| val     | Juazeiro Do Norte         | America-South   | Aw       |   97.17 |              1 |           0.32 |
| val     | rural:-41_-20             | America-South   | Aw       |   96.13 |              2 |         nan    |
| val     | Changchun                 | Asia-East       | Dwa      |   94.76 |              2 |           0.26 |
| val     | Nimes                     | Europe          | Csa      |   94.1  |              3 |           0.29 |
| val     | Jinhu                     | Asia-East       | Cfa      |   92.38 |              3 |           0.31 |
| val     | rural:-9_40               | Europe          | Csb      |   91.37 |              3 |         nan    |
| val     | Dublin                    | Europe          | Cfb      |   91.08 |              2 |           0.13 |
| val     | rural:123_42              | Asia-East       | Dwa      |   90.76 |              4 |         nan    |
| val     | Mbour                     | Africa          | BSh      |   88.16 |              1 |           0    |
| val     | Ningde                    | Asia-East       | Cfa      |   85.78 |              6 |           0    |
| val     | Hong'An                   | Asia-East       | Cfa      |   85.46 |              9 |           0    |
| val     | Chibi                     | Asia-East       | Cfa      |   83.93 |              3 |           0.17 |
| val     | rural:111_24              | Asia-East       | Cfa      |   81.62 |              3 |         nan    |
| val     | Concord                   | America-North   | Csb      |   78.76 |              1 |           0.06 |
| val     | Koforidua                 | Africa          | Aw       |   76.87 |              2 |           0    |
| val     | Cordoba                   | America-South   | Cwa      |   75.34 |              1 |           0.38 |
| val     | rural:118_33              | Asia-East       | Cfa      |   75.26 |              2 |         nan    |
| val     | Toulouse                  | Europe          | Cfa      |   74.79 |              2 |           0.14 |
| val     | Birmingham                | Europe          | Cfb      |   74.12 |              1 |           0.09 |
| val     | rural:18_45               | Europe          | Cfa      |   74.09 |              1 |         nan    |
| val     | Jinghai                   | Asia-East       | BSk      |   73.4  |              5 |           0.38 |
| val     | Shuitou                   | Asia-East       | Cfa      |   73.4  |              4 |           0    |
| val     | rural:35_32               | Asia-West       | BSh      |   72.95 |              2 |         nan    |
| val     | Jinan                     | Asia-East       | Dwa      |   71.67 |              6 |           0.26 |
| val     | rural:112_22              | Asia-East       | Cfa      |   70.91 |              6 |         nan    |
| val     | Kemerovo                  | Europe          | Dfb      |   70.79 |              1 |           0.16 |
| val     | Kingston                  | America-Central | Aw       |   69.41 |              1 |           0.31 |
| val     | 织里镇                    | Asia-East       | Cfa      |   69.28 |              4 |           0    |
| val     | rural:4_43                | Europe          | Csa      |   69.15 |              4 |         nan    |
| val     | Tianjin                   | Asia-East       | BSk      |   68.67 |              6 |           0.31 |
| val     | rural:83_54               | Europe          | Dfb      |   68.6  |              3 |         nan    |
| val     | Peshawar                  | Asia-South      | BSh      |   65.98 |              2 |           0.21 |
| val     | Huangshi                  | Asia-East       | Cfa      |   65.87 |              4 |           0.11 |
| val     | rural:123_39              | Asia-East       | Dwa      |   65.65 |              2 |         nan    |
| val     | Tonglu                    | Asia-East       | Cfa      |   65.16 |              3 |           0.4  |
| val     | Fuding                    | Asia-East       | Cfa      |   62.84 |              2 |           0    |
| val     | rural:31_-26              | Africa          | BSh      |   62.64 |              2 |         nan    |
| val     | Huai'An                   | Asia-East       | Cwa      |   62.1  |              4 |           0.39 |
| val     | rural:3_43                | Europe          | Csa      |   61.06 |              1 |         nan    |
| val     | rural:116_32              | Asia-East       | Cfa      |   58.67 |              7 |         nan    |
| val     | rural:82_55               | Europe          | Dfb      |   55.83 |              3 |         nan    |
| val     | rural:33_27               | Africa          | BWh      |   54.94 |              1 |         nan    |
| val     | rural:113_29              | Asia-East       | Cfa      |   54.73 |              4 |         nan    |
| val     | Santo Domingo             | America-Central | Am       |   54.38 |              2 |           0.12 |
| val     | Linhai                    | Asia-East       | Cfa      |   54.31 |              3 |           0    |
| val     | Pingshan                  | Asia-East       | BSk      |   54.05 |              2 |           0    |
| val     | Porto Alegre              | America-South   | Cfa      |   52.55 |              2 |           0.23 |
| val     | rural:-5_57               | Europe          | Cfb      |   51.84 |              1 |         nan    |
| val     | Managua                   | America-Central | Aw       |   51.4  |              1 |           0    |
| val     | Pretoria                  | Africa          | Cwa      |   49.74 |              3 |           0.2  |
| val     | Sheyang                   | Asia-East       | Cfa      |   49.4  |              1 |           0.39 |
| val     | Taiyuan                   | Asia-East       | BSk      |   48.44 |              2 |           0.17 |
| val     | rural:106_29              | Asia-East       | Cwa      |   48.23 |              4 |         nan    |
| val     | Gothenburg                | Europe          | Cfb      |   47.36 |              4 |           0.29 |
| val     | Kipushi                   | Africa          | Cwa      |   47.24 |              1 |           0    |
| val     | Lenasia South             | Africa          | Cwb      |   47.22 |              2 |           0    |
| val     | Heshan                    | Asia-East       | Cfa      |   46.52 |              8 |           0.39 |
| val     | Glasgow                   | Europe          | Cfb      |   46.19 |              2 |           0.37 |
| val     | Tianjia‘An                | Asia-East       | Cfa      |   45.69 |              7 |           0.08 |
| val     | Jiaxing                   | Asia-East       | Cfa      |   44.93 |              7 |           0.4  |
| val     | rural:102_25              | Asia-East       | Cwb      |   44.69 |              7 |         nan    |
| val     | rural:122_39              | Asia-East       | Dwa      |   44.33 |              6 |         nan    |
| val     | rural:16_46               | Europe          | Cfa      |   44.33 |              1 |         nan    |
| val     | Belgrade                  | Europe          | Cfa      |   44.29 |              1 |           0.19 |
| val     | Livorno                   | Europe          | Csa      |   44.09 |              3 |           0.14 |
| val     | rural:-46_-23             | America-South   | Cfb      |   44.05 |              2 |         nan    |
| val     | Lu'An                     | Asia-East       | Cfa      |   42.41 |              6 |           0.19 |
| val     | Palma De Mallorca         | Europe          | BSk      |   42.39 |              1 |           0.19 |
| val     | rural:13_44               | Europe          | Cfa      |   42.22 |              1 |         nan    |
| val     | Izmir                     | Asia-West       | Csa      |   41.98 |              3 |           0.1  |
| val     | Santa Rosa                | America-North   | Csb      |   41.81 |              1 |           0    |
| val     | Qijiang                   | Asia-East       | Cfa      |   39.52 |              3 |           0    |
| val     | Tongling                  | Asia-East       | Cfa      |   39.49 |              6 |           0.1  |
| val     | Nanning                   | Asia-East       | Cfa      |   38.15 |              1 |           0.22 |
| val     | Zhuozhou                  | Asia-East       | Dwa      |   37.62 |              9 |           0    |
| val     | Lenasia                   | Africa          | Cwb      |   37.06 |              2 |           0    |
| val     | Shengze                   | Asia-East       | Cfa      |   36.99 |              8 |           0.25 |
| val     | Tangier                   | Africa          | Csa      |   36.35 |              3 |           0.09 |
| val     | Xining                    | Asia-East       | Dwb      |   36.26 |              2 |           0.23 |
| val     | rural:-56_-16             | America-South   | Aw       |   35.83 |              2 |         nan    |
| val     | 淮安区                    | Asia-East       | Cfa      |   35.83 |              4 |           0.36 |
| val     | nan__30_3035              | Asia-East       | Cfa      |   35.74 |              3 |           0    |
| val     | Lanzhou                   | Asia-East       | BSk      |   35.03 |              3 |           0.4  |
| val     | Sarajevo                  | Europe          | Cfb      |   34.95 |              2 |           0.22 |
| val     | Ga-Rankuwa                | Africa          | BSh      |   33.89 |              2 |           0    |
| val     | Banja Luka                | Europe          | Cfa      |   33.68 |              2 |           0.26 |
| val     | Xianju                    | Asia-East       | Cfa      |   33.42 |              2 |           0    |
| val     | Araçatuba                 | America-South   | Aw       |   33.36 |              2 |           0.33 |
| val     | Nancy                     | Europe          | Cfb      |   32.41 |              2 |           0.33 |
| val     | rural:1_48                | Europe          | Cfb      |   31.68 |              3 |         nan    |
| val     | rural:15_43               | Europe          | Cfa      |   31.35 |              1 |         nan    |
| val     | Oran                      | Africa          | BSh      |   30.52 |              1 |           0    |
| val     | Tiantai                   | Asia-East       | Cfa      |   30.39 |              2 |           0.26 |
| val     | Viña Del Mar [Valparaíso] | America-South   | Csb      |   30.19 |              3 |           0.36 |
| val     | rural:116_31              | Asia-East       | Cfa      |   29.37 |              6 |         nan    |
| val     | Antioch                   | America-North   | Csa      |   28.99 |              1 |           0    |
| val     | rural:34_-1               | Africa          | Af       |   28.52 |              1 |         nan    |
| val     | rural:-14_9               | Africa          | Am       |   27.75 |              1 |         nan    |
| val     | Wuppertal                 | Europe          | Cfb      |   27.72 |              5 |           0.35 |
| val     | rural:11_48               | Europe          | Cfb      |   27.46 |              2 |         nan    |
| val     | Augsburg                  | Europe          | Cfb      |   27.17 |              2 |           0.14 |
| val     | Shiraz                    | Asia-South      | BSh      |   26.94 |              2 |           0.29 |
| val     | rural:-123_38             | America-North   | Csa      |   26.93 |              1 |         nan    |
| val     | Paderborn                 | Europe          | Cfb      |   26.62 |              4 |           0    |
| val     | Baoying                   | Asia-East       | Cfa      |   26.62 |              3 |           0    |
| val     | Benghazi                  | Africa          | BSh      |   26.53 |              2 |           0.05 |
| val     | Mianyang                  | Asia-East       | Cwa      |   26.43 |              1 |           0.18 |
| val     | Fairfield                 | America-North   | Csa      |   26.4  |              1 |           0    |
| val     | Yancheng                  | Asia-East       | Cfa      |   26.27 |              1 |           0.18 |
| val     | Multan                    | Asia-South      | BWh      |   26.22 |              2 |           0.13 |
| val     | Yangxi                    | Asia-East       | Cwa      |   26.16 |              3 |           0    |
| val     | Genoa                     | Europe          | Csa      |   25.04 |              2 |           0.27 |
| val     | rural:106_28              | Asia-East       | Cwa      |   24.96 |              1 |         nan    |
| val     | rural:9_47                | Europe          | Cfb      |   24.73 |              1 |         nan    |
| val     | Dusseldorf                | Europe          | Cfb      |   24.05 |              2 |           0    |
| val     | Guangde                   | Asia-East       | Cfa      |   23.99 |              3 |           0    |
| val     | Bogota                    | America-South   | Cfb      |   23.12 |              1 |           0.19 |
| val     | rural:1_6                 | Africa          | Aw       |   23.11 |              1 |         nan    |
| val     | Oklahoma City             | America-North   | Cfa      |   22.87 |              1 |           0.05 |
| val     | Gaoyou                    | Asia-East       | Cfa      |   22.8  |              2 |           0.36 |
| val     | rural:103_25              | Asia-East       | Cwb      |   22.71 |              7 |         nan    |
| val     | Anji                      | Asia-East       | Cfa      |   22.46 |              4 |           0    |
| val     | rural:14_44               | Europe          | Cfa      |   22.45 |              1 |         nan    |
| val     | 龙港市                    | Asia-East       | Cfa      |   22.43 |              4 |           0.17 |
| val     | Dongtai                   | Asia-East       | Cfa      |   22.39 |              1 |           0.17 |
| val     | Baisha                    | Asia-East       | Cwa      |   22.25 |              3 |           0    |
| val     | Campos Dos Goytacazes     | America-South   | Aw       |   21.19 |              1 |           0.2  |
| val     | San Rafael                | America-North   | Csb      |   20.87 |              1 |           0    |
| val     | Jianhu                    | Asia-East       | Cfa      |   20.79 |              3 |           0.11 |
| val     | Qichun                    | Asia-East       | Cfa      |   20.07 |              4 |           0    |
| val     | Tychy                     | Europe          | Dfb      |   19.87 |              2 |           0.17 |
| val     | Blanchardstown            | Europe          | Cfb      |   19.62 |              2 |           0    |
| val     | rural:35_-1               | Africa          | Af       |   19.52 |              1 |         nan    |
| val     | rural:-82_31              | America-North   | Cfa      |   19.2  |              1 |         nan    |
| val     | Le Havre                  | Europe          | Cfb      |   19.02 |              1 |           0.25 |
| val     | Weifang                   | Asia-East       | Dwa      |   18.77 |              5 |           0.11 |
| val     | Metz                      | Europe          | Cfb      |   18.44 |              1 |           0.07 |
| val     | rural:8_51                | Europe          | Cfb      |   18.33 |              1 |         nan    |
| val     | rural:111_21              | Asia-East       | Cwa      |   18.29 |              2 |         nan    |
| val     | Amersfoort                | Europe          | Cfb      |   17.87 |              4 |           0    |
| val     | Luanda                    | Africa          | BSh      |   17.78 |              1 |           0.06 |
| val     | rural:9_37                | Africa          | Csa      |   17.58 |              1 |         nan    |
| val     | Faisalabad                | Asia-South      | BSh      |   17.51 |              1 |           0.09 |
| val     | rural:1_49                | Europe          | Cfb      |   17.48 |              3 |         nan    |
| val     | Lili                      | Asia-East       | Cfa      |   17.18 |             10 |           0.12 |
| val     | Ningxiang                 | Asia-East       | Cfa      |   17.11 |              8 |           0    |
| val     | Florence                  | Europe          | Csa      |   17.07 |              3 |           0.3  |
| val     | Yongkang                  | Asia-East       | Cfa      |   17.02 |              1 |           0    |
| val     | rural:10_34               | Africa          | BWh      |   16.94 |              1 |         nan    |
| val     | Linshi                    | Asia-East       | Cfa      |   16.72 |              3 |           0    |
| val     | rural:27_-12              | Africa          | Cwa      |   16.62 |              1 |         nan    |
| val     | 中塘镇                    | Asia-East       | BSk      |   16.49 |              3 |           0    |
| val     | Jinhua                    | Asia-East       | Cfa      |   16.37 |              2 |           0    |
| val     | Concepción                | America-South   | Csb      |   16.18 |              1 |           0.24 |
| val     | rural:-65_45              | America-North   | Dfb      |   15.68 |              1 |         nan    |
| val     | Cangnan                   | Asia-East       | Cfa      |   15.58 |              2 |           0    |
| val     | Klipgat                   | Africa          | BSh      |   15.5  |              3 |           0    |
| val     | Zhangqiu                  | Asia-East       | Dwa      |   15.08 |              3 |           0    |
| val     | Prato                     | Europe          | Csa      |   14.71 |              4 |           0.07 |
| val     | Vitoria-Gasteiz           | Europe          | Csb      |   14.54 |              4 |           0.25 |
| val     | Jaranwala                 | Asia-South      | BSh      |   14.42 |              1 |           0    |
| val     | rural:119_26              | Asia-East       | Cfa      |   14.38 |              6 |         nan    |
| val     | Freiburg Im Breisgau      | Europe          | Cfb      |   14.11 |              2 |           0.08 |
| val     | rural:112_28              | Asia-East       | Cfa      |   14.04 |              5 |         nan    |
| val     | Port Said                 | Africa          | BWh      |   14    |              3 |           0.17 |
| val     | Texmelucan                | America-North   | Cwb      |   13.72 |              1 |           0    |
| val     | Mar Del Plata             | America-South   | Cfb      |   13.33 |              1 |           0    |
| val     | rural:35_33               | Asia-West       | Csa      |   13.08 |              3 |         nan    |
| val     | rural:119_36              | Asia-East       | Dwa      |   12.76 |              4 |         nan    |
| val     | Odense                    | Europe          | Cfb      |   11.33 |              1 |           0.32 |
| val     | rural:1_43                | Europe          | Cfa      |   11.24 |              5 |         nan    |
| val     | rural:-70_18              | America-Central | Am       |   11.07 |              1 |         nan    |
| val     | Heidelberg                | Europe          | Cfb      |   11.02 |              1 |           0.34 |
| val     | Masaya                    | America-Central | Aw       |   10.7  |              1 |           0    |
| val     | 津南区                    | Asia-East       | BSk      |   10.64 |              3 |           0    |
| val     | rural:10_53               | Europe          | Cfb      |   10.63 |              1 |         nan    |
| val     | Marrakesh                 | Africa          | BSh      |   10.6  |              1 |           0.15 |
| val     | Xinqiao                   | Asia-East       | Cfa      |   10.59 |              2 |           0    |
| val     | rural:-116_36             | America-North   | BWh      |   10.55 |              2 |         nan    |
| val     | 戴南镇                    | Asia-East       | Cfa      |   10.3  |              1 |           0    |
| val     | Ghaseet Pura69 Rb         | Asia-South      | BSh      |   10.01 |              1 |           0    |
| val     | Zacatelco                 | America-North   | Cwb      |    9.63 |              1 |           0.4  |
| val     | Danyang                   | Asia-East       | Cfa      |    9.42 |              2 |           0.29 |
| val     | rural:17_42               | Europe          | Csa      |    8.6  |              1 |         nan    |
| val     | rural:16_43               | Europe          | Csa      |    8.14 |              2 |         nan    |
| val     | rural:9_53                | Europe          | Cfb      |    8.13 |              1 |         nan    |
| val     | rural:-87_12              | America-Central | Aw       |    7.55 |              1 |         nan    |
| val     | Macheng                   | Asia-East       | Cfa      |    7.42 |              4 |           0    |
| val     | rural:7_47                | Europe          | Cfb      |    7.29 |              1 |         nan    |
| val     | Canoas                    | America-South   | Cfa      |    7.17 |              2 |           0    |
| val     | rural:125_43              | Asia-East       | Dwa      |    7.06 |              1 |         nan    |
| val     | Diepsloot                 | Africa          | Cwa      |    6.94 |              2 |           0    |
| val     | Utrecht                   | Europe          | Cfb      |    6.69 |              3 |           0    |
| val     | rural:-2_6                | Africa          | Aw       |    6.64 |              1 |         nan    |
| val     | Zhuanghe                  | Asia-East       | Dwa      |    6.61 |              2 |           0.1  |
| val     | rural:123_40              | Asia-East       | Dwa      |    6.48 |              2 |         nan    |
| val     | Fengtai                   | Asia-East       | Cfa      |    6.44 |              4 |           0    |
| val     | rural:117_30              | Asia-East       | Cfa      |    5.93 |              4 |         nan    |
| val     | Gaobeidian                | Asia-East       | BSk      |    5.63 |              1 |           0    |
| val     | Shabqadar                 | Asia-South      | BSh      |    4.98 |              2 |           0    |
| val     | rural:-86_12              | America-Central | Aw       |    4.38 |              1 |         nan    |
| val     | Tétouan                   | Africa          | Csa      |    4.37 |              2 |           0    |
| val     | rural:8_44                | Europe          | Csa      |    4.33 |              1 |         nan    |
| val     | rural:9_36                | Africa          | Csa      |    4.15 |              2 |         nan    |
| val     | rural:114_38              | Asia-East       | BSk      |    4.15 |              1 |         nan    |
| val     | Tlaxcala                  | America-North   | Cwb      |    4.08 |              1 |           0    |
| val     | rural:123_43              | Asia-East       | Dwa      |    4.04 |              1 |         nan    |
| val     | rural:104_31              | Asia-East       | Cwa      |    3.99 |              1 |         nan    |
| val     | Birigui                   | America-South   | Aw       |    3.89 |              2 |           0    |
| val     | rural:-66_46              | America-North   | Dfb      |    3.75 |              1 |         nan    |
| val     | rural:32_-26              | Africa          | BSh      |    3.42 |              1 |         nan    |
| val     | rural:10_43               | Europe          | Csa      |    2.9  |              1 |         nan    |
| val     | Hammam-Lif                | Africa          | Csa      |    2.63 |              3 |           0.25 |
| val     | rural:1_5                 | Africa          | Ocean    |    2.51 |              1 |         nan    |
| val     | Hezhou                    | Asia-East       | Cfa      |    2.39 |              1 |           0    |
| val     | rural:-3_52               | Europe          | Cfb      |    2.33 |              1 |         nan    |
| val     | rural:113_38              | Asia-East       | Dwa      |    2.15 |              2 |         nan    |
| val     | rural:20_32               | Africa          | BSh      |    2.03 |              1 |         nan    |
| val     | rural:-6_35               | Africa          | Csa      |    1.83 |              2 |         nan    |
| val     | rural:27_38               | Asia-West       | Csa      |    1.82 |              2 |         nan    |
| val     | rural:20_31               | Africa          | BSh      |    1.77 |              1 |         nan    |
| val     | rural:136_36              | Asia-East       | Cfa      |    1.65 |              1 |         nan    |
| val     | rural:16_47               | Europe          | Dfb      |    1.52 |              1 |         nan    |
| val     | rural:101_36              | Asia-East       | Dwc      |    1.47 |              1 |         nan    |
| val     | rural:112_38              | Asia-East       | BSk      |    1.29 |              1 |         nan    |
| val     | rural:9_44                | Europe          | Cfb      |    1.25 |              1 |         nan    |
| val     | rural:-43_-23             | America-South   | Aw       |    1.17 |              1 |         nan    |
| val     | rural:-98_35              | America-North   | Cfa      |    1.16 |              1 |         nan    |
| val     | rural:19_50               | Europe          | Dfb      |    1.04 |              2 |         nan    |
| val     | rural:-1_35               | Africa          | BSh      |    0.96 |              1 |         nan    |
| val     | rural:-66_45              | America-North   | Dfb      |    0.84 |              1 |         nan    |
| val     | Mannheim                  | Europe          | Cfb      |    0.83 |              1 |           0    |
| val     | rural:-7_35               | Africa          | Csa      |    0.83 |              2 |         nan    |
| val     | Bogota                    | America-South   | Cfb      |    0.82 |            nan |         nan    |
| val     | rural:132_34              | Asia-East       | Cfa      |    0.65 |              1 |         nan    |
| val     | rural:32_31               | Africa          | BWh      |    0.64 |              1 |         nan    |
| val     | rural:28_-16              | Africa          | Cwa      |    0.55 |              1 |         nan    |
| val     | Wishaw                    | Europe          | Cfb      |    0.4  |              1 |           0    |
| val     | rural:-4_57               | Europe          | Cfb      |    0.35 |              1 |         nan    |
| val     | rural:117_36              | Asia-East       | Dwa      |    0.29 |              2 |         nan    |
| val     | rural:13_-10              | Africa          | BWh      |    0.28 |              1 |         nan    |
| val     | rural:71_34               | Asia-South      | BSh      |    0.23 |              1 |         nan    |
| val     | rural:104_36              | Asia-East       | BSk      |    0.2  |              1 |         nan    |
| val     | rural:133_34              | Asia-East       | Cfa      |    0.06 |              1 |         nan    |
| val     | rural:-3_42               | Europe          | Csb      |    0.05 |              1 |         nan    |
| val     | rural:-52_-31             | America-South   | Cfa      |    0.04 |              1 |         nan    |
| val     | rural:13_45               | Europe          | Cfa      |    0.04 |              1 |         nan    |
