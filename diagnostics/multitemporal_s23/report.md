# S2.3 — temporal training rungs

R2 = stage-1 recipe (`s13b-r2-*`, ensemble `s14-r2-ens3`); R4 = + stability-extended windows (year jitter over S2.1 valid years); R4b = R4 + temporal-consistency loss (λ 0.3). Seeds 0–2 each. Flip rate: the 3-seed ensemble on the same OSM-stable val/test units (2018–2025, majority class per unit, consecutive years; units weighted).

## Accuracy (3 seeds, mean / sd)

| rung   |   test_B_city_kappa (mean) |   test_B_city_kappa (sd) |   test_B_kappa (mean) |   test_B_kappa (sd) |   test_A_kappa (mean) |   test_A_kappa (sd) |   val_tta_kappa_w (mean) |   val_tta_kappa_w (sd) |   val_A_kappa_w (mean) |   val_A_kappa_w (sd) |
|:-------|---------------------------:|-------------------------:|----------------------:|--------------------:|----------------------:|--------------------:|-------------------------:|-----------------------:|-----------------------:|---------------------:|
| R2     |                     0.5300 |                   0.0074 |                0.5905 |              0.0074 |                0.6538 |              0.0175 |                   0.7949 |                 0.0081 |                 0.8273 |               0.0250 |
| R4     |                     0.5362 |                   0.0060 |                0.5898 |              0.0104 |                0.6470 |              0.0276 |                   0.7968 |                 0.0035 |                 0.8216 |               0.0093 |
| R4b    |                     0.5274 |                   0.0170 |                0.5871 |              0.0082 |                0.5873 |              0.0220 |                   0.7926 |                 0.0053 |                 0.8033 |               0.0238 |

## Ensembles: accuracy and stable-site temporal stability

| rung   |   ens test_B_city_kappa |   ens test_A_kappa |   ens flip_rate |   ens flip_2021_22 |   ens any_change |   ens stable_acc |   ens units |
|:-------|------------------------:|-------------------:|----------------:|-------------------:|-----------------:|-----------------:|------------:|
| R2     |                  0.5485 |             0.6747 |          0.1002 |             0.1109 |           0.2563 |           0.7376 |   2236.0000 |
| R4     |                  0.5586 |             0.6658 |          0.0962 |             0.1064 |           0.2487 |           0.7339 |   2236.0000 |
| R4b    |                  0.5587 |             0.6161 |          0.0765 |             0.0881 |           0.2044 |           0.7288 |   2236.0000 |
