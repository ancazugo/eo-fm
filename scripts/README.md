# scripts/ — run launchers

Every experiment chain that was launched from this repo, one bash file per chain, grouped by
the work it belongs to. The Python entry points they call are in `src/`.

- **Run one from anywhere:** `bash scripts/<group>/<name>.sh`. Each script first changes to
  the repo root, then sources the environment and `.env`.
- **Long jobs go in tmux** under `sg maps`, with a log (see `AGENTS.md`).
- **Most of these are records.** They show exactly how a result was produced. Many cannot be
  re-run as they are, because they read extractions that were deleted on 2026-10-26
  (the cambridge Tessera archive and the AlphaEarth coop tiles). The `multitemporal/` group is
  the live one. 31 launchers pass `--embedding-name tesserav1.1_global`: that key is now
  `tesserav1.1_cambridge`, and the old name still resolves as an alias.
- **Git:** `*.sh` is in `.gitignore`. A script is tracked only if it was added with
  `git add -f`; those are marked **T** below. The others exist on this machine only.
- Names were kept when the files moved here from the repo root (2026-11-27), so a bare name in
  `RESULTS.md`, a gate report or a docstring is the file of that name in one of these folders.

## Where the logs are

Logs are written beside the outputs they describe, not in the repo.

| Group | Logs |
|---|---|
| `multitemporal/` | `/maps/acz25/logs/multitemporal/<job>.log`, through its `launch.sh` (tmux session `mt-stage1`); the stage-3 job bodies are in `/maps/acz25/logs/multitemporal/jobs/` |
| training chains (`campaign_2026-07/`, `paper/`, `benchmark_phase2/`, `segmentation/`, `model_matrix/`, `wudapt/`) | `${DATA_DIR}/output/lcz-classification/dl/_experiment_logs/<run>.log`, or `_experiment_logs/` under the output root the script sets |
| `roi_maps/`, `embedding_space/` | `<output dir>/_logs/`; three one-off scripts log to `/tmp/eofm-*.log` |
| `wudapt/run_extract_wudapt_v2.sh` | `/scratch/acz25/eo_fm/output/extract_logs/` |
| `lcz_labels/` | `logs/lcz_labels_pilot/` in this repo (ignored by git) |

## The groups

| Folder | Scripts | Belongs to | State |
|---|---|---|---|
| `multitemporal/` | 6 | `PLAN-multitemporal.md`, stages 1–2 | done; stage 3 runs through `src/global_maps.py` |
| `campaign_2026-07/` | 8 | `docs/global_lcz_campaign_2026-07.md` | done |
| `paper/` | 5 | the embedding-comparison paper (`paper/`) | done |
| `benchmark_phase2/` | 5 | `docs/benchmark_backlog.md`, Phase 2 | Tasks 2.1–2.1c done; track paused |
| `segmentation/` | 9 | `docs/so2sat_segmentation_2026-08.md` and the September model matrix | done |
| `model_matrix/` | 17 | embedding × split × family × preset tables (`data/model_metrics.csv`) | done |
| `roi_maps/` | 13 | city maps from finished checkpoints | done |
| `wudapt/` | 6 | teacher–student arms E1–E3 on Tessera v2 (`docs/wudapt_qc_labels.md`) | done |
| `embedding_space/` | 4 | pooling bake-off, projections, RGB colour models | done |
| `lcz_labels/` | 1 (Python) | the Overture/OSM pseudo-label pilot | done |
| `lib/` | 1 | sourced by 28 of the scripts above | – |

### `lib/`

- **T** `run_phase2_gpu_gate.sh` — sourced, not run. `wait_for_gpu` blocks until the shared T4
  has room; `already_complete` lets a paused chain resume without redoing finished runs;
  `have_disk` refuses to start a run on a full disk.

### `multitemporal/`

- **T** `run_multitemporal_s13.sh` — S1.3: the stage-1 segmentation ladder, in the pre-registered order.
- **T** `run_multitemporal_s14.sh` — S1.4: ensemble scoring, leave-one-region-out and leave-one-Köppen-out runs.
- **T** `run_multitemporal_s15.sh` — S1.5: single-year maps of the stage-1 recipe.
- **T** `run_multitemporal_s23.sh` — S2.3: temporal training rungs R4 and R4b.
- **T** `run_multitemporal_s23v2.sh` — S2.3 round 2, on the rules tightened at GATE S2.1.
- **T** `run_multitemporal_s24.sh` — S2.4: yearly maps 2018–2025 for a list of areas, and their HMM smoothing.

### `campaign_2026-07/`

"Phase" here is the campaign's own numbering, not the benchmark plan's.

- **T** `run_phase0_experiments.sh` — Phase 0: single-model levers against the `opt3` recipe.
- **T** `run_phase1_noisy_student.sh` — Phase 1: noisy-student training with Demuzere weak labels.
- **T** `run_phase1_resume.sh` — resume of the above after the extractor was killed.
- **T** `run_phase1_iter2.sh`, `run_phase1_iter3.sh` — iterations 2 and 3 (the student becomes the teacher).
- **T** `run_phase1_coop_student.sh` — a noisy-student round for the AlphaEarth coop model.
- **T** `run_phase2_tta.sh` — Phase 2: per-city test-time adaptation (AdaBN, TENT). Negative result.
- **T** `run_phase3_aux_fusion.sh` — Phase 3, stage 2a: Tessera plus auxiliary structural bands as inputs.

### `paper/`

- **T** `run_paper_probes_seeds.sh` — probe-family grid and seed variance.
- **T** `run_paper_gmm.sh` — GMM density baseline for the three embeddings.
- **T** `run_paper_percity.sh` — the London per-city grid table.
- **T** `run_paper_seamless_ssl.sh` — noisy-student round for Seamless, to even out the coverage matrix.
- **T** `run_paper_city_predictions.sh` — qualitative maps for 12 cities outside So2Sat.

### `benchmark_phase2/`

- **T** `run_phase2_anchor.sh` — Task 2.1: reproduce the pre-fix baseline.
- **T** `run_phase2_1b_iii.sh` — Task 2.1b-iii: four more seeds of the anchor.
- **T** `run_phase2_1c.sh` — Task 2.1c: learning-rate and schedule audit (`stage1`, then `stage2 <best-lr>`).
- **T** `run_chain_seg_then_phase2.sh` — chain: segmentation calibration, then 2.1b-iii and 2.1c stage 1.
- **T** `run_chain_stage2_then_seg.sh` — chain: 2.1c stage 2, then segmentation ladder rows 4–5.

### `segmentation/`

- **T** `run_seg_calibration.sh` — timing calibration, the first GPU run of the pipeline.
- **T** `run_seg_ladder.sh` — ladder rows 4 and 5 (U-Net on AlphaEarth coop and on Tessera v1.1 global), `small`.
- **T** `run_seg_ladder_medium.sh` — the same rows at `medium`.
- `run_seg_ladder_grid.sh` — the same rows on the grid split.
- `run_seg_global_matrix.sh` — the segmentation matrix on the city-disjoint split, then the `orig_test` half.
- `run_seg_origtest_rerun.sh` — re-run of the six `orig_test` rows that died on 2026-09-11.
- `run_seg_distill_e3.sh` — distil the E3 seven-seed ensemble into a U-Net.
- **T** `run_wait_inference_then_medium.sh` — one-off: wait for six city maps, then launch the `medium` ladder.
- `run_pause_infer_then_train_grid.sh` — one-off: pause a map batch, then train the grid ladder.

### `model_matrix/`

- **T** `run_newarch_chain.sh` — `fcn8` and `shallow_cnn` on Tessera v1.1 global, cultural split.
- **T** `run_newarch_coop_chain.sh` — the same four configurations on AlphaEarth coop.
- **T** `run_newarch_cls_small.sh` — `shallow_cnn/small`, the rung above nano.
- **T** `run_newarch_seg_base.sh`, **T** `run_newarch_seg_large.sh` — `fcn8/base` and `fcn8/large`, to find the capacity ceiling.
- `run_newarch_cls_densenet.sh`, `run_newarch_cls_mobilenet.sh` — densenet and mobilenet rows, both embeddings.
- `run_newarch_cls_stemfix.sh` — the mobilenet and densenet rows again, with the stem fix.
- `run_tesserav2_splits_chain.sh` — Tessera v2: 6 model configurations × 2 split modes.
- `run_coop_splitmodes_chain.sh` — AlphaEarth coop: 8 configurations × both non-global split modes.
- `run_gap_models_chain.sh` — the GAP-pooling baseline: 2 embeddings × 2 split modes.
- `run_coop_cultural_resnet.sh` — the two missing coop resnet rows on the cultural split.
- `run_base_pair_cultural.sh` — two `base` rows on Tessera v2, cultural split.
- `run_resnets_remaining.sh` — the remaining resnet rows, in order.
- `run_after_coop_then_v2.sh`, `run_after_v2_then_coop_resnet.sh`, `run_after_v2_then_gap.sh` — one-off supervisors that queue one chain behind another.

The paper's 2017 benchmark (`bench2017*`, 2026-12; pre-registrations and results in `RESULTS.md`,
classification logs in `_experiment_logs/`, segmentation outputs in `/scratch/acz25/eo_fm/output/seg/`):

- `run_bench2017_dclimate_cls.sh`, `run_bench2017_dclimate_seg.sh` — Tessera v1.1 (dClimate) models at seed 0 (`NODATA_MODE` picks gaps as zeros or masked for segmentation).
- `run_bench2017_rescore.sh`, `run_bench2017_score.sh` — re-score the saved Tessera v2 and AlphaEarth models, then score everything → `diagnostics/bench2017/`.
- `run_bench2017_replicate.sh` — the seed replication as a shared queue (`list` / `list for cls|seg` / `list held` / `status` / `worker <i>`). Reduced on 2026-12-24 to the headline models (35 jobs; 50 since 2026-12-29, with the AlphaEarth mosaic runs; 51 since 2026-12-31, with Tessera v2 FCN-8 small); `BENCH2017R_SCOPE=full` lists the 109 registered jobs. Queue state in `/scratch/acz25/eo_fm/output/bench2017r_queue/`.
- `run_bench2017r_score.sh` — scores the replication (called after every job): by default with the old AlphaEarth copy on nine cities → `diagnostics/bench2017r/`; with `BENCH2017R_ALPHAEARTH=mosaic`, with the current mosaic on the eight cities it covers → `diagnostics/bench2017r_mosaic/` (the paper's AlphaEarth since 2026-12-29).
- `run_bench2017r_check_fulllist.sh` — one-off: the stop-rule check of 2026-12-23 (training list or code?).
- `run_bench2017r_aefm_extract.sh` — extracts the current AlphaEarth mosaic for the So2Sat patches and valid grid tiles, 2017, and releases the mosaic jobs to the queue.
- `run_bench2017r_aefcheck_score.sh` — scores the AlphaEarth check (current mosaic against the old copy) → `diagnostics/bench2017r_aefcheck/`.

### `roi_maps/`

- `run_roi_maps.sh` — Nairobi, Bogota and London from the best city-held-out model.
- `run_roi_maps_seg.sh` — the same cities from the best city-held-out segmentation model.
- `run_roi_maps_origtest.sh`, `run_roi_nairobi_seg_origtest.sh` — from the best `orig_test` models.
- `run_roi_maps_coop.sh` — Nairobi and London from the AlphaEarth twins of the Tessera v2 map models.
- `run_roi_maps_korea.sh` — Seoul and Busan from the two best cultural-split models (a demonstration, never scored).
- **T** `run_infer_medium_cities.sh` — Nairobi, Cairo and London from the `medium` segmentation checkpoints.
- `run_infer_new_cities.sh`, `run_infer_new_cities_resume.sh` — Tehran, Mumbai and Moscow from the four segmentation checkpoints, and its resume.
- `run_infer_grid_models_5cities.sh` — five cities from the two grid-split segmentation models.
- `run_cls_shallow_tessera_6cities.sh` — six cities from the `shallow_cnn/small` classifier.
- `run_coop_10cities.sh` — ten GUPPD cities outside So2Sat from the coop `small` models.
- `run_stop_before_medium.sh` — one-off: stop a map batch before its `medium` rows.

### `wudapt/`

- `run_extract_wudapt_v2.sh` — Tessera v2 2017 embeddings for the WUDAPT patch pool.
- `run_wudapt_teacher_student.sh` — arms E1 and E2.
- `run_wudapt_e2_confirm.sh` — seeds 3–6 of the baseline and E2.
- `run_wudapt_e3.sh` — E3: E2 plus relaxed-containment patches the teacher agrees with.
- `run_wudapt_e3_minep.sh` — E3 with `--min-epochs 30`.
- `run_wudapt_round2.sh` — the E3 recipe re-scored by a stronger teacher.

### `embedding_space/`

- `run_embedding_pipeline.sh` — the whole embedding-space pipeline, one stage at a time.
- `run_pooling_bakeoff.sh` — which pooling recipe represents a patch best.
- `run_projection_v2.sh` — PCA, UMAP and t-SNE projections for Tessera v2 and AlphaEarth coop.
- `run_embedding_rgb.sh` — fit the per-pixel colour models, then paint city rasters.

### `lcz_labels/`

- **T** `run_pilot_m4.py` — the M4 pilot roster of the block-based pseudo-labels (11 areas). It
  reads `lcz_labels_pilot_config.yaml` from the repo root, so run it from there.
