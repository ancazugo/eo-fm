## Commands

```bash
source /maps/acz25/envs/eo_fm-env/bin/activate
uv sync --active           # Install/sync all dependencies into the activated env (not ./.venv)

# Patch classification (any classification family)
python src/patch_classification.py \
    --so2sat-dir ${DATA_DIR}/input/So2Sat-LCZ42/v4 \
    --cities-dir ${DATA_DIR}/input/So2Sat-LCZ42/v4/cities --cities Nairobi \
    --output-name GeoTessera_v1.1_dClimate --year 2017 \
    --family resnet --preset small --patch-size 32 \
    --embedding-name tesserav1.1_dclimate \
    --embedding-dir ${DATA_DIR}/input/GeoTessera/v1.1-dclimate_cache \
    --output-dir ${DATA_DIR}/output/lcz-classification/dl

# Semantic segmentation (any segmentation family)
python src/semantic_segmentation.py \
    --cities-dir ${DATA_DIR}/input/So2Sat-LCZ42/v4/cities --cities Nairobi \
    --output-name GeoTessera_v1.1_dClimate --year 2017 --label-source gpkg \
    --family unet --preset small \
    --embedding-name tesserav1.1_dclimate \
    --embedding-dir ${DATA_DIR}/input/GeoTessera/v1.1-dclimate_cache \
    --output-dir ${DATA_DIR}/output/lcz-classification/dl

# Linear probe (a classification family — trains like any other model)
python src/patch_classification.py ... --family linear_probe --preset nano   # --arch mean_std for mean+std pooling

# kNN / GMM-density baselines on cached pooled features
python src/knn_baseline.py --so2sat-dir ... --cities Nairobi \
    --output-name GeoTessera_v1.1_dClimate --year 2017 --embedding-name tesserav1.1_dclimate \
    --pooling gap --output-dir ...   # --classifier gmm for per-class GMM density

# Which patch representation? Scores pooling recipes by probe/kNN kappa on held-out cities
python src/pooling_bakeoff.py \
    --so2sat-dir ${DATA_DIR}/input/So2Sat-LCZ42/v4 \
    --embedding tesserav2:GeoTessera_v2 --embedding alpha_earth_coop:AlphaEarthCoop \
    --year 2017 --recipes gap mean_std center quantile ring rich \
    --masked both --common-patches --workers 24 \
    --output-dir ${DATA_DIR}/output/lcz-classification/embedding_viz
# -> pooling_bakeoff.csv (long format, written incrementally). `ring`/`rich` are the
#    only recipes that are NOT permutation-invariant, so they are the ones that can
#    detect within-patch layout; silhouette metrics are logged as descriptive only.

# Embedding rasters as RGB, through a colour model fitted once and reused
python src/embedding_rgb.py fit --method pca \
    --so2sat-dir ${DATA_DIR}/input/So2Sat-LCZ42/v4 \
    --output-name GeoTessera_v2 --embedding-name tesserav2 --year 2017 \
    --tile-dir /tessera/v2/large_student --model-dir <models>
python src/embedding_rgb.py apply --model <models>/colour_tesserav2_pca.npz \
    --embedding-dir /tessera/v2/large_student --embedding-name tesserav2 \
    --year 2017 --city Nairobi --output nairobi.tif
# ...or colour ONE extracted patch/grid .npy, with no ROI and no tiles involved
python src/embedding_rgb.py image --model <models>/colour_tesserav2_pca.npz \
    --input ${DATA_DIR}/input/So2Sat-LCZ42/v4/validation/GeoTessera_v2/2017/patch_006296.npy \
    --output patch.png                       # --colour-mode raw --bands 0,1,2 needs no model
# --method umap|tsne distil the manifold into an MLP head so it can be applied to a
# raster at all; their axes are non-metric, so read those colours qualitatively.
# The persisted stretch is what makes two cities comparable; --local-stretch trades
# that away for contrast within one image.
# Both PNGs are BARE by default -- just the image, one file pixel per array pixel
# (`image` upscales nearest-neighbour to 512 px on the long edge; --border frames
# it to match R/embedding_raster.R). --caption puts
# the model provenance back as a title.

# Standalone ROI inference from a checkpoint
python src/infer_roi.py --model-type resnet --preset small \
    --checkpoint <run_dir>/<model>-best.pt \
    --embedding-name tesserav1.1_dclimate --embedding-dir ${DATA_DIR}/input/GeoTessera/v1.1-dclimate_cache --year 2017 \
    --city Nairobi --output out.tif --target-res 100
# cls default is a 320 m map (one cell per patch); --target-res 100 slides 100 m
# and pools the overlapping patches. Segmentation defaults to 100 m and also
# writes out_10m.tif. --aggregate soft|majority|gaussian picks the pooling rule.

# Which pooling rule / resolution? One GPU pass, every combination scored
python src/coarsen_bakeoff.py \
    --checkpoint <run_dir>/<model>-best.pt --family resnet --preset small \
    --embedding-name tesserav1.1_dclimate --embedding-dir ${DATA_DIR}/input/GeoTessera/v1.1-dclimate_cache --year 2017 \
    --city Nairobi --cities-dir ${DATA_DIR}/input/So2Sat-LCZ42/v4/cities \
    --target-res 320 100 --output-dir data/coarsen_bakeoff
```

`pytest` runs the suites listed under `testpaths` in pyproject (`lcz_labels/tests`, `lcz_train/tests`, `lcz_wudapt/tests`, `tests/`). No linter is configured. Smoke-test the DL pipelines with `--preset nano --max-epochs 1 --no-wandb` on Nairobi.

## Architecture

### Project Structure

```
src/
  patch_classification.py    # ENTRY: patch classification pipeline
  semantic_segmentation.py   # ENTRY: segmentation pipeline (+--family unet|resnet_unet)
  knn_baseline.py            # ENTRY: cosine-kNN / per-class GMM density baselines on cached pooled features
  pooling_bakeoff.py         # ENTRY: which patch representation? scores every pooling recipe
                             #   (gap/mean_std/center/quantile/ring/rich) x nodata masking by
                             #   linear-probe + kNN kappa on held-out cities -> pooling_bakeoff.csv
  embedding_rgb.py           # ENTRY + library: fitted per-PIXEL colour models (PCA-3, or UMAP-3/
                             #   t-SNE-3 distilled into an MLP head) -> RGB GeoTIFF for any ROI
                             #   (`apply`) or a bare PNG of one extracted .npy (`image`);
                             #   one model per embedding, reused across cities/years
  infer_roi.py               # ENTRY + library: sliding-window ROI inference for ALL families.
                             #   Keeps the per-pixel probability volume and sums it onto the
                             #   output grid (Resampling.sum) -> --target-res sets the map's
                             #   resolution (320 m cls / 100 m seg) independently of the
                             #   model's own sampling, --aggregate soft|majority|gaussian
                             #   how cells pool; native-res sidecar written alongside.
                             #   TileProbSource/build_aggregate_volume/load_model_and_normalize
                             #   are the reusable pieces; legacy fc-only probes via --stats-file
  coarsen_bakeoff.py         # ENTRY: scores every --aggregate x --target-res against So2Sat
                             #   patch labels from ONE GPU pass -> coarsen_bakeoff.csv
  coarsen_lcz_map.py         # ENTRY: post-hoc coarsen/seam-repair a finished prediction GeoTIFF
  global_maps.py             # ENTRY: PLAN-multitemporal stage 3, the global LCZ series 2018-2025
                             #   (freeze/domain/run/smooth/status) -> ${DATA_DIR}/output/lcz_multitemporal/
                             #   global/v1.0 (per-UTM-zone 512x512 tiles of 100 m; file layout and band
                             #   encoding documented in ../lcz-mapping-dashboard/UPSTREAM.md)
  # Multitemporal pipeline (PLAN-multitemporal.md; S1.x/S2.x/S3.x are its stage numbers),
  # all on tesserav1.1_dclimate:
  extract_label_windows.py   # ENTRY S1.0: download only the embedding pixels the labels need, as
                             #   windows on each UTM zone's 10 m lattice (plan/fetch/... subcommands)
  cut_so2sat_patches.py      # ENTRY: cut So2Sat patch .npy files out of those windows (no second download)
  design_global_splits.py    # ENTRY: city-group train/val/test splits across So2Sat + WUDAPT
  build_multitemporal_labels.py / report_multitemporal_labels.py
                             # ENTRY S1.2: per-window label rasters (<labels>/<year>/<window_id>.labels.npz)
                             #   and the GATE S1.2 tables (attrition, inventory, consensus, agreement)
  train_multisource_seg.py   # ENTRY S1.3: segmentation ladder on So2Sat + WUDAPT windows (rungs R1/R2/A1)
  osm_history.py             # ENTRY S2.1 prep: OSM full history cut to the label footprints, frozen
                             #   into yearly snapshots (1 January 2017-2025)
  stability_veto.py          # ENTRY S2.1: embedding veto on the water rule of the label-stability table
  temporal_maps.py           # ENTRY S2.4: one area's yearly *_raw_probs.tif -> HMM-smoothed series
                             #   (--moves/--stay or --bar decoding, --min-change-ha rule)
  diagnostics/               # one script per gate or audit check, named by stage (s14_report, s21_report,
                             #   s24_hmm, s25_change, s33_pilot, s35_scoring/_calibration/_change, ...),
                             #   plus embedding/product checks (dclimate_year_checks, tessera_product_check)
  ensemble_eval.py           # ENTRY: multi-checkpoint softmax ensemble on the global split + cached probs
  ensemble_stacking.py       # ENTRY: weighted/calibrated/stacked combining + leave-one-city-out audit
  tta_city_adapt.py          # ENTRY: per-city AdaBN/TENT test-time adaptation (negative result; kept as tool)
  sample_unlabeled_patches.py / generate_pseudo_labels.py
                             # ENTRY: noisy-student SSL prep (student trains via --pseudo-gpkg)
  models/                    # Architectures, one module per family + registry
    registry.py              #   ModelFamily dataclass, MODEL_REGISTRY, build_model(), families_for()
    timm_families.py         #   resnet/efficientnet/convnext/densenet/mobilenet/vit (classification)
    mlp.py                   #   GAP+MLP (classification)
    aspp.py                  #   LightASPPHead (classification)
    shallow_cnn.py           #   2-block Conv-BN-ReLU-Pool + GAP + Linear (classification)
    linear_probe.py          #   pooling + BatchNorm1d(affine=False) + Linear (classification);
                             #   arch payload = pooling ("gap"/"mean_std"); stats live in
                             #   the checkpoint; ONE preset (nano), no capacity ladder
    unet.py                  #   DoubleConv, UNet (segmentation)
    resnet_unet.py           #   ResNetUNet (segmentation)
    fcn8.py                  #   FCN8 — miniature FCN-8s, score fusion (segmentation)
    attention_unet.py        #   AttentionUNet — UNet + additive skip attention gates (segmentation)
  training/
    tasks.py                 #   LCZResNetModule (cls, monitor=val_f1), LCZUNetModule (seg, monitor=val_miou)
    loop.py                  #   run_training_loop() — generic Adam+cosine loop, early stopping, checkpointing
    evaluate.py              #   evaluate_classification/segmentation: OA, macro acc, F1, kappa,
    augment.py               #   per-class table, confusion matrix PNG; flips/rot90/noise augmentation
  datasets/
    registry.py              #   EMBEDDING_REGISTRY metadata (in_channels, tile filename patterns)
    tiles.py                 #   build_tile_index/open_tile/crop_patch for raw source tiles;
                             #     also owns open_and_clip/setup_output/meters_to_out_res, the ROI
                             #     geometry shared with infer_roi (kept torch-free on purpose)
    zone_zarr.py             #   streamed Zarr stores (tesserav1.1_dclimate, olmoearth_v1.3(_d64): per-UTM-zone
                             #     groups; aef_mosaic: ONE EPSG:4326 array sampled onto a synthetic 10 m UTM
                             #     lattice), one ZoneZarrSource spec per key, exposed as VIRTUAL 0.1° cells
                             #     (<emb-dir>/<key>_cells/<year>/grid_*) that open lazily; an arithmetic
                             #     CellGrid (masked to published coverage) stands in for the STRtree
    so2sat.py                #   patch items, PatchDataset/PatchDataModule, build_so2sat_items
    grid_tiles.py            #   grid-tile items, GridSegDataset/GridSegDataModule
    downloaders.py           #   GEE / geotessera / source.coop downloaders
    label_windows.py         #   multitemporal label-footprint windows: raw int8 embeddings + scales
                             #     on one UTM zone's 10 m lattice (<root>/<year>/<window_id>.emb.npy)
    multisource_seg.py       #   multitemporal So2Sat + WUDAPT segmentation crops cut on the fly from
                             #     those windows and their .labels.npz (build-index once per label build)
  utils/
    pooling_features.py      #   POOL_BLOCKS/POOLING_RECIPES, pool_blocks, extract_blocks_and_cache —
                             #     block-wise pooling cache shared by knn_baseline + projection
    runtime.py               #   resolve_device, resolve_dequantize, detect_in_channels,
                             #   init_run (wandb + run_dir), run_city_inference
    lcz_smoothing.py         #   repair_seams, majority_pool, smooth_class_volume +
                             #     gaussian_likelihood_filter (Demuzere et al. 2020)
    lcz_temporal.py          #   multitemporal smoothing: per-cell hidden Markov model over the years,
                             #     Viterbi decoding with plausible-move transitions, and bar decoding
                             #     (one penalty per change); used by temporal_maps and global_maps
    constants.py, paths.py, wandb.py, gee.py, grid_split.py, plot_lcz.py, ...
  extract_so2sat_embeddings.py / extract_grid_embeddings.py   # data prep (npy extraction)
  download_embeddings.py / download_missing_coop_tiles.py / create_city_grids.py
  dequantize_embeddings.py / mosaic_to_tessera11.py
lcz_labels/                  # Overture/OSM LCZ pseudo-labelling package (typer CLI, pydantic
                             #   config, offline pytest suite; see lcz_labels/README.md).
                             #   Block-based (momepy enclosures on the road/rail/water
                             #   network; blocks.py/export.py/classify.form_zones) — the
                             #   320 m So2Sat grid survives only as grid.py's compat export
                             #   (patch transfer + validation), not the primary label unit.
lcz_train/                   # Training harness consuming ONLY the lcz_labels Stage 8 export
                             #   (lcz_bitmask/confidence/block_id rasters + blocks_labelled
                             #   parquet + adjacency). Two formulations sharing one masked
                             #   marginalised-CE loss contract: A = dense per-pixel heads
                             #   (A1 linear/A2 MLP/A3 dilated-conv, + multi-scale pooling),
                             #   B = block-as-sample (B1 mean-pool/B2 attention-pool/B3 GNN,
                             #   torch_geometric optional via the "gnn" extra). City-held-out,
                             #   region-stratified splits (splits.py) — So2Sat cities always
                             #   test. `python -m lcz_train run --exp <id>|ladder`.
lcz_wudapt/                  # WUDAPT / LCZ-Generator community training areas as a label source:
                             #   ingest -> quality -> audit, emitting the lcz_labels export contract;
                             #   multitemporal.py feeds the stage-1 multitemporal labels (see README.md)
tests/                       # repo-level pytest suite (src/ modules, multitemporal included)
scripts/                     # Run launchers (bash), one folder per body of work; index and log
                             #   locations in scripts/README.md. Each one cds to the repo root, so
                             #   `bash scripts/<group>/<name>.sh` works from anywhere; lib/ holds
                             #   the shared GPU gate. New launchers go here, not in the repo root.
logs/                        # Git-ignored. Only for logs with no output dir of their own: run
                             #   logs are written beside their outputs (see scripts/README.md).
```

### Key Design Decisions
- Be very clear when writing human text, specify what the names are. Avoid use of acronyms that haven't been defined.
- Decisions should always be made using scientific literature, ideally peer-reviewed but can use pre-prints as well.
- **Model registry**: every architecture family registers a `ModelFamily(name, pipeline, presets, build)` in `models/`. `families_for("classification"/"segmentation")` feeds the `--family` CLI choices of the matching pipeline. **Adding a model = one module + one register() call + an import in models/__init__.py.**
- **One generic training loop** (`training/loop.py`) for both pipelines; the task modules (`training/tasks.py`) own loss, metrics and the monitored metric (`val_f1` cls / `val_miou` seg). Checkpoints store `{"model_state_dict", "epoch", <monitor>}` — only the inner model, so they are architecture-defined and backward compatible.
- **Checkpoints carry their own input pipeline**: `normalize`/`channel_mean`/`channel_std`, provenance, and (since 2026-10-06) `patch_size` and `nodata_mode`. Anything that rebuilds a model must reproduce them — classifiers rebuilt at another `img_size` load cleanly but are a different network (stem strides/pooling differ). Use `infer_roi.load_model_and_normalize` or `utils.runtime.eval_dataset_kwargs`, never a bare `PatchDataset(items, ...)`.
- **Dequantize is auto-applied** for `alpha_earth_coop` and `seamless` (`utils.runtime.resolve_dequantize`); `--dequantize` is just a force flag. Seamless expands 13→72 channels (in_channels override).
- **Label conventions**: classification labels LCZ 1-17 → 0-16; segmentation masks 1-17 → 0-16 with nodata 0 → -1 (`ignore_index=-1` everywhere).
- **infer_roi keeps probabilities, and resolution is a choice**: segmentation blends per-pixel logits with a Hanning taper, classification accumulates softmax over overlapping patches — then BOTH sum that `(17, H, W)` volume onto the output grid via `reproject(Resampling.sum)` and argmax there, so a cell is a pixel-count-weighted pool of the fine predictions under it. `--target-res` sets the map's resolution — 320 m for classification, **100 m for segmentation** — independently of the sliding stride; `--aggregate soft|majority|gaussian` picks the pooling rule; the native-resolution map is written alongside as `<stem>_<res>m.tif`. Works directly from raw source tiles (no pre-extracted npy needed).
- **linear_probe is a classification family**: `LinearProbeModel` pools internally and normalises via BatchNorm running stats, so it fits the (B,C,H,W) registry contract and its checkpoints are self-contained (no stats npz). Legacy fc-only checkpoints from the retired standalone script load through `infer_roi.py --stats-file` via `models.linear_probe.load_legacy_linear_probe` (numerically identical conversion). The cosine-kNN and per-class GMM density baselines (no trainable model) stay in `knn_baseline.py` (`--classifier knn|gmm`).

## Environment

- **Python 3.12**, managed with **uv**; venv at `/maps/acz25/envs/eo_fm-env`
- Requires `.env` file with: `DATA_DIR`, `GEE_PROJECT_NAME`, `WANDB_KEY`
- CRS: EPSG:4326 (WGS84) as project default
- City boundaries are present in `data/so2sat_guppd_bounds.csv` in EPSG:4326 (WGS84)
- Per city labels are available in `${DATA_DIR}/input/So2Sat-LCZ42/v4/cities`, both as vector (.gpkg) and as raster (.tif)
- AlphaEarth: `aef_mosaic` STREAMED from source.coop `tge-labs/aef-mosaic` (2017-2025, global EPSG:4326,
  resampled to 10 m UTM at read); `--embedding-dir` is a cache dir
  (`${DATA_DIR}/input/Google/AlphaEarth/aef_mosaic_cache`). `alpha_earth_coop` is DEPRECATED (tiles deleted
  2026-10-26; `AlphaEarthCoop` extractions kept) and NOT comparable to `aef_mosaic` (regridded values).
- **Tessera: only `tesserav1.1_dclimate` (below) is valid; use it for all new work.** The older
  Tessera v1.1 products are old and must not be used for new runs: the per-city tiles
  (`tesserav1.1`, `${DATA_DIR}/input/GeoTessera/v1.1/{year}`, registry status deprecated) and the
  "cambridge" npy archive `/tessera/v1.1` (`tesserav1.1_cambridge`, old alias `tesserav1.1_global`;
  its extractions were deleted 2026-10-26). They stay in the registry only so past checkpoints and
  run configs still resolve.
- Other Geotessera tile archive: `/tessera/v2/large_student`
  (`tesserav2`, no geoinfo tiffs — geometry derived from the tile name; 2017 covers 99.2% of
  So2Sat patches; extract with `--skip-partial-coverage`)
- Geotessera v1.1 dClimate (`tesserav1.1_dclimate`, geotessera 0.11): STREAMED from the source.coop
  Zarr store `zarr/v1.1-dclimate` (2017-2025, nothing on disk); `--embedding-dir` is only a cache
  dir (`${DATA_DIR}/input/GeoTessera/v1.1-dclimate_cache`); `TESSERA_DCLIMATE_STORE` overrides the
  store. A different inference run from `/tessera/v1.1` ("cambridge"), so not comparable to it.
- OlmoEarth v1.3 (`olmoearth_v1.3` 128-d, `olmoearth_v1.3_d64` Matryoshka 64-d): STREAMED from
  source.coop `olmoearth/olmoearth-v1-3-embeddings`; `--embedding-dir` is a cache dir
  (`${DATA_DIR}/input/OlmoEarth/v1.3_cache`). 2017-2022 only partly computed at release (2017:
  18/52 So2Sat cities); the index follows `provenance/windows/{year}.parquet`, so uncovered
  patches are skipped and a later `--skip-existing` run tops them up.
- Embedded Seamless Data embeddings: `${DATA_DIR}/input/EmbeddedSeamlessData/{year}`
- Demuzere LCZ files: `${DATA_DIR}/input/Demuzere_et_al_2022_LCZ`
- So2Sat LCZ42 info: `${DATA_DIR}/input/So2Sat-LCZ42`
- torch-based models log to the `lcz-classification-dl` project in WandB (entity `phd-thesis-team`)
- torch-based wandb runs are saved in `${DATA_DIR}/output/lcz-classification/dl`

## Downstream repositories

- **`../lcz-mapping-dashboard`** (started 2026-12-18): web dashboard for the multitemporal LCZ
  maps. It reads `global/v1.0` read-only; its `UPSTREAM.md` is the contract (paths, tile grid,
  band encoding, claims). **If you change what `global_maps.py run`/`smooth` write, the folder
  layout, `release.json` or `tiles.parquet`, update that file and say so in its CHANGELOG.md.**

## Project memory

Read at the start of every session: PROJECT.md, STATUS.md.
Read when relevant: DECISIONS.md; only the latest entries of CHANGELOG.md. Include a signature about who (agent or me) modifies what.

Update rules (each fact lives in one place):
- CHANGELOG.md — append one dated line per meaningful change (what changed, which files).
- DECISIONS.md — append when choosing between alternatives (method, parameter,
  dataset, model, framing). Format: date · decision · alternatives · reason.
- STATUS.md — rewrite (don't append) at the end of each session: current state,
  what's broken, next 1–3 steps. Keep under ~100 lines; history belongs in the changelog.
- PROJECT.md — only change if the goal, scope or methods change, and log
  that in DECISIONS.md too.