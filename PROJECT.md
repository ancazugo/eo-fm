# Project Overview

Earth Observation Foundation Model (eo-fm) — a geospatial ML project for Local Climate Zone (LCZ) classification using satellite embeddings (Tessera, AlphaEarth, Embedded Seamless Data, OlmoEarth). Two canonical pipelines — patch classification and semantic segmentation — share a model-family registry, a generic training loop, and a common evaluation/WandB stack. See README.md for full per-script usage. Benchmark results, honest-evaluation protocols (leave-one-city-out) and documented negative results for the global LCZ split live in `docs/global_lcz_campaign_2026-07.md` — read it before re-running or extending those experiments. The project is also producing a multitemporal map of LCZ around the world, combining both approaches with a hidden Markov model.

## Goal

A PhD-thesis project with two deliverables:

1. **Benchmark.** A controlled comparison of EO foundation-model embeddings for LCZ
   classification on So2Sat LCZ42: which embedding, which model family, and how much of the
   reported accuracy survives an evaluation on cities the model has never seen.
2. **Map.** A global series of yearly LCZ maps, 2018–2025, at 100 m, with a change layer, on
   one embedding product (Tessera v1.1, the dClimate run).

## Scope

| | In | Out |
|---|---|---|
| Task | the 17 LCZ classes of Stewart and Oke (2012), as patch classification (320 m) and segmentation (10 m, mapped at 100 m) | other land-cover schemes; urban-climate modelling with the maps |
| Benchmark | embeddings against each other and against raw Sentinel-1/2, under one pipeline and a city-held-out split | chasing the state of the art for its own sake (paper decision, 2026-07-14) |
| Map | urban centres and a buffer around them, 2018–2025; expansion, clearing and water change in patches ≥ 9 ha | wall-to-wall land; densification between similar built classes; 2017 (the product has gaps) |
| Inputs to the map model | one embedding product; labels from So2Sat, WUDAPT and, for a few classes, OSM | any AI-generated product as a filter, label or mask (comparators only) |

## Data

- **Labels:** So2Sat LCZ42 v4 (52 cities; 42 for training, 10 "culture-10" cities held out);
  WUDAPT LCZ-Generator training areas (630,311 polygons, about 1,250 urban areas, variable
  quality); OSM history (as dated evidence that something existed).
- **Embeddings:** Tessera v1.1 in its streamed dClimate run (`tesserav1.1_dclimate`), which is
  the project's Tessera for both deliverables (the `/tessera/v1.1` archive,
  `tesserav1.1_cambridge`, is a different inference run and is not used for new work); Tessera v2,
  AlphaEarth, Embedded Seamless Data, OlmoEarth v1.3; raw Sentinel-1/2 patches as the
  baseline modality.
- Registry keys, paths and which products are comparable: `AGENTS.md` § Environment.

## Methods

- **Two pipelines, one stack:** patch classification and semantic segmentation share the model
  registry, the training loop and the evaluators (`AGENTS.md` § Architecture).
- **Honest evaluation.** The headline split holds out whole cities. The per-city grid split is
  inflated by spatial autocorrelation and is never a headline. Ensembles are scored
  leave-one-city-out. The map is scored on test A (So2Sat culture-10) and test B (158 held-out
  WUDAPT blocks, stratified by region and Köppen group), with leave-one-region-out and
  leave-one-Köppen-out as stress tests.
- **Metrics:** Cohen's κ, macro-F1 and OA; the Bechtel et al. (2020) similarity-weighted OA_w
  and κ_w; built-only metrics, because water and other natural classes are near the ceiling.
- **Map:** one pooled U-Net (a 3-seed ensemble) applied to every year; a per-cell hidden Markov
  model makes the series consistent; change accuracy and change area come from stratified
  samples labelled by hand (Olofsson et al. 2014).
- **Working rules:** one factor per run; seeds as stated; pre-register before launching; every
  result goes to `RESULTS.md`; stop at each GATE and wait for the author.

## Where things are written down

| Question | File |
|---|---|
| How do I run things, where is the code, where is the data? | `AGENTS.md`, `README.md` |
| How was a given run launched, and where is its log? | `scripts/README.md` |
| What is happening now, what is broken, what is next? | `STATUS.md` |
| Why was it done this way? | `DECISIONS.md` |
| What changed, and when? | `CHANGELOG.md` |
| What is the plan? | `PLAN-multitemporal.md`, the only live plan (stage 3 onward) |
| What were the numbers? | `RESULTS.md`; gate reports in `docs/multitemporal_stage{1,2,3}_gates.md` |
| Finished stages 1–2 of the map plan, as pre-registered | `docs/multitemporal_plan_stages1-2.md` |
| The benchmark track: what was done, what is open (paused) | `docs/benchmark_backlog.md` |
| The June–July 2026 benchmark campaign | `docs/global_lcz_campaign_2026-07.md` (plain-language version beside it) |
| Split design for the map | `docs/global_split_design.md` |
| So2Sat segmentation ladder, 2026-08 (record) | `docs/so2sat_segmentation_2026-08.md` |
| WUDAPT labels: QC route, suitability, the older consensus route | `docs/wudapt_qc_labels.md`, `docs/wudapt_label_suitability.md`, `docs/wudapt_harmonization.md` |
| OSM tags → LCZ evidence | `docs/osm_lcz_tag_mapping.md` |
| Generated diagnostic reports | `diagnostics/` |
