### Task 1.5.1 — Tessera product identity

2000 patch_ids sampled from the intersection of each pair (seed 0), So2Sat split(s) **['training']**, compared on the **native** grid with no resize.

| pair | ids in common | compared | shape mismatches |
|---|---|---|---|
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_dclimate@2018` | 4,878 | 1,670 | 0 |
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_dclimate@2021` | 4,878 | 1,675 | 0 |
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_dclimate@2024` | 4,878 | 1,705 | 0 |

| pair | matched-channel r (med) | best cross-channel r (med) | std ratio (med / CV) | linear-map R² (held out / null) | L2-norm r | verdict |
|---|---|---|---|---|---|---|
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_dclimate@2018` | 0.8401 | 0.8401 | 0.997 / 0.044 | 0.7976 / -0.0494 | 0.8986 | **distinct_products_shared_information** |
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_dclimate@2021` | 0.8085 | 0.8085 | 1.017 / 0.055 | 0.7605 / -0.0743 | 0.8491 | **distinct_products_shared_information** |
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_dclimate@2024` | 0.7657 | 0.7657 | 1.050 / 0.072 | 0.7130 / -0.0585 | 0.7628 | **distinct_products_shared_information** |

- **tesserav1.1_dclimate@2017 vs tesserav1.1_dclimate@2018** — Matched channels are uncorrelated but a linear map recovers most of one from the other: same scene, different feature basis, i.e. different inference passes sharing a version label. Treat as distinct products, keep both registry keys, pick one canonical.
- **tesserav1.1_dclimate@2017 vs tesserav1.1_dclimate@2021** — Matched channels are uncorrelated but a linear map recovers most of one from the other: same scene, different feature basis, i.e. different inference passes sharing a version label. Treat as distinct products, keep both registry keys, pick one canonical.
- **tesserav1.1_dclimate@2017 vs tesserav1.1_dclimate@2024** — Matched channels are uncorrelated but a linear map recovers most of one from the other: same scene, different feature basis, i.e. different inference passes sharing a version label. Treat as distinct products, keep both registry keys, pick one canonical.
