### Task 1.5.1 — Tessera product identity

2000 patch_ids sampled from the intersection of each pair (seed 0), So2Sat split(s) **['validation', 'testing']**, compared on the **native** grid with no resize.

| pair | ids in common | compared | shape mismatches |
|---|---|---|---|
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_global@2017` | 7,228 | 1,672 | 239 |

| pair | matched-channel r (med) | best cross-channel r (med) | std ratio (med / CV) | linear-map R² (held out / null) | L2-norm r | verdict |
|---|---|---|---|---|---|---|
| `tesserav1.1_dclimate@2017` vs `tesserav1.1_global@2017` | 0.6594 | 0.6642 | 1.313 / 0.189 | 0.7497 / -0.0286 | 0.8610 | **distinct_products_shared_information** |

- **tesserav1.1_dclimate@2017 vs tesserav1.1_global@2017** — Matched channels are uncorrelated but a linear map recovers most of one from the other: same scene, different feature basis, i.e. different inference passes sharing a version label. Treat as distinct products, keep both registry keys, pick one canonical.
