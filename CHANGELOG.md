# CHANGELOG

Append-only: one dated line per meaningful change (what changed, which files). Newest at the
bottom. Read only the latest entries.

`date · what changed · files · [who]`

**Who:** `[user]`, or `[agent: <name>]`. Lines dated up to 2026-11-26 were backfilled on
2026-11-27 by an agent (Claude) from `git log`, one line per milestone and not per commit.
They are signed `[git: user]` where the commits have no agent co-author trailer and
`[git: user + agent]` where they do. For anything finer, `git log` is the record.

---

## 2026-02 to 2026-07 — pipelines and the first benchmark campaign

- 2026-02-04 → 03-23 · uv project; first sklearn pixel classifiers (MLP, random forest, XGBoost) on Nairobi · `pyproject.toml`, `src/` · [git: user]
- 2026-04-24 → 04-29 · torch pipelines for patch classification and segmentation; ROI inference; AlphaEarth coop tiles · `src/patch_classification.py`, `src/semantic_segmentation.py`, `src/infer_roi.py` · [git: user]
- 2026-05-06 → 05-15 · Tessera v1.1 and Embedded Seamless Data; the So2Sat global (culture-10) split; more W&B metrics · `src/datasets/`, `README.md` · [git: user]
- 2026-06-10 · refactor into a model registry and a shared training library; linear probe; Tessera v1.1 global archive; `patch_id` collision in the global split fixed (runs before this are void) · `src/models/`, `src/training/` · [git: user]
- 2026-06-13 → 06-21 · selectable validation monitor, softmax voting at inference, warmup epochs (the `opt3` recipe) · `src/training/loop.py`, `src/infer_roi.py` · [git: user]
- 2026-07-16 · the June–July campaign lands in git: embedding fusion, imbalance handling, noisy-student SSL, segmentation distillation, ensembles and the stacking audit, per-city TTA, GMM baseline, auxiliary structural and OSM sources, embedding projection and explorer; dead modules removed · `src/ensemble_*.py`, `src/tta_city_adapt.py`, `src/generate_pseudo_labels.py`, `src/utils/cli.py` · [git: user + agent]

## 2026-08 to 2026-09 — correctness fixes, benchmark phases 0–2, new label sources

- 2026-08-03 · campaign report and OSM tag mapping; paper sources; Overture/OSM pseudo-labelling package and its block-based pipeline; the `lcz_train` harness · `docs/global_lcz_campaign_2026-07.md`, `docs/osm_lcz_tag_mapping.md`, `paper/`, `lcz_labels/`, `lcz_train/` · [git: user + agent]
- 2026-08-10 · Tessera v2 support; `CLAUDE.md` tracked · `src/datasets/tiles.py`, `CLAUDE.md` · [git: user + agent]
- 2026-08-11 · benchmark Phases 0–1: scale diagnostics; `open_tile` dispatch fix; validity masks; per-channel normalisation; scale-relative noise; `PatchItem`; GPU augmentation and patch packing; `--mixup-renorm` · `src/datasets/so2sat.py`, `src/training/augment.py`, `src/diagnostics/`, `RESULTS.md` · [git: user + agent]
- 2026-08-11 → 08-12 · Phases 1.5–1.75: resize audit; the two Tessera v1.1 extractions shown to be distinct products; provenance triple and guards; registry restricted to three families; exact tile footprints; nodata population and crop-geometry diagnostics; merged to master · `src/datasets/registry.py`, `src/datasets/tiles.py`, `tests/test_provenance.py`, `RESULTS.md` · [git: user + agent]
- 2026-08-12 → 08-19 · Phase 2 Tasks 2.0–2.1b: common patch manifest; re-extraction scoped; anchor reproduced; augmentation and tile-index mechanisms excluded; schedule-audit launchers · `diagnostics/patch_manifest_v1.parquet`, `src/diagnostics/patch_manifest.py`, `RESULTS.md` · [git: user + agent]
- 2026-09-01 · segmentation on the global split: city-level split, patch-level scoring, weighted LCZ metrics, seg-against-patch comparison; ladder rows 4–5 · `src/semantic_segmentation.py`, `src/training/lcz_metrics.py`, `src/compare_seg_to_patch.py`, `data/segmentation_plan.md` (now `docs/so2sat_segmentation_2026-08.md`) · [git: user]
- 2026-09-04 → 09-07 · Tasks 2.1b-iii and 2.1c recorded; `--min-native-frac`; WUDAPT harmonisation package; `fcn8`, `shallow_cnn` and attention U-Net families; timm stems adapted for 32 px; Tessera v2 promoted to supported · `lcz_wudapt/`, `src/models/`, `RESULTS.md` · [git: user + agent]
- 2026-09-09 → 09-15 · R figure stack; pooling bake-off; fitted RGB colour models; `infer_roi` pools probabilities to a chosen resolution · `R/`, `src/pooling_bakeoff.py`, `src/embedding_rgb.py`, `src/infer_roi.py` · [git: user + agent]
- 2026-09-23 → 09-29 · WUDAPT under the LCZ-Generator QC rules; adaptation flags; teacher–student arms E1–E3; `--min-epochs`; `seed_ensemble.py` · `lcz_wudapt/`, `src/build_wudapt_train_gpkg.py`, `docs/wudapt_qc_labels.md` · [git: user + agent]

## 2026-10 to 2026-11 — audit and the multitemporal map plan

- 2026-10-06 → 10-07 · audit fixes: segmentation TTA alignment, evaluators rebuild each checkpoint's input pipeline, nodata masking, mosaic pixel placement, kNN baseline; global block-split designer; first multitemporal plan · `src/training/evaluate.py`, `src/infer_roi.py`, `src/design_global_splits.py`, `PLAN-multitemporal.md` · [git: user + agent]
- 2026-10-23 · streamed Zarr readers for Tessera v1.1 dClimate and OlmoEarth v1.3; plan moved to the downloaded global v1.1 · `src/datasets/zone_zarr.py`, `PLAN-multitemporal.md` · [git: user + agent]
- 2026-10-26 → 10-28 · AlphaEarth streamed as `aef_mosaic`; stage 1: label windows, labels v1–v5 with the teacher veto, multi-source segmentation training, region and Köppen holdouts, seed ensembles and temperature; GATE S1 · `src/extract_label_windows.py`, `src/build_multitemporal_labels.py`, `src/train_multisource_seg.py`, `docs/multitemporal_stage1_gates.md` · [git: user + agent]
- 2026-10-28 → 11-03 · stage 2: OSM-history stability rule, cell halo for seamless inference, drift diagnostics, temporal rungs R4/R4b, HMM-smoothed yearly maps with `growth` moves; GATE S2.1 and GATE S2.4 · `src/osm_history.py`, `lcz_labels/change_mask.py`, `src/utils/lcz_temporal.py`, `src/temporal_maps.py`, `docs/multitemporal_stage2_gates.md` · [git: user + agent]
- 2026-11-09 → 11-10 · bar decoding; blind 300-site change sample; plan revised with stage 3; cross-zone blend, masked reads and the stage-3 runner; GATE S3.2 readout · `src/diagnostics/s25_change.py`, `src/global_maps.py`, `src/infer_roi.py`, `docs/multitemporal_stage3_gates.md` · [git: user + agent]
- 2026-11-23 · the author's labelled change sample; GATE S2.5 (bar 3); sharded workers; v1 domain and the embedding sidecar · `diagnostics/multitemporal_s25/`, `src/global_maps.py` · [git: user + agent]
- 2026-11-25 → 11-26 · S3.3 pilot readout; GATE S3.3 accepted; S3.4 launched and re-sharded to four workers · `src/diagnostics/s33_pilot.py`, `docs/multitemporal_stage3_gates.md` · [git: user + agent]

## 2026-11-27 onward

- 2026-11-27 · instructions moved to `AGENTS.md` (so Gemini and OpenAI agents can read them), `CLAUDE.md` now imports it; project-memory files created; overview moved to `PROJECT.md` · `AGENTS.md`, `CLAUDE.md`, `PROJECT.md`, `STATUS.md`, `DECISIONS.md`, `CHANGELOG.md` · [user]
- 2026-11-27 · project-memory files filled in: goal/scope/methods and a document map, current status, 48 backfilled decisions, this backfilled log · `PROJECT.md`, `STATUS.md`, `DECISIONS.md`, `CHANGELOG.md` · [agent: Claude]
- 2026-11-27 · live plan cut to stage 3 onward (1,224 → 470 lines); stages 1–2 moved unchanged to a record file; status, decision reasons and spent budget moved out · `PLAN-multitemporal.md`, `docs/multitemporal_plan_stages1-2.md` · [agent: Claude]
- 2026-11-27 · six benchmark plan files replaced by one record-and-backlog file; segmentation plan moved to `docs/` with a status banner; references repointed · removed `PLAN.md`, `PLAN-V2.md`, `PLAN-V3.md`, `PLAN-v3-phase2-rev{A,B,C}.md`; added `docs/benchmark_backlog.md`; `data/segmentation_plan.md` → `docs/so2sat_segmentation_2026-08.md`; `RESULTS.md` (header), `docs/global_lcz_campaign_2026-07.md`, `docs/wudapt_qc_labels.md` · [agent: Claude]
- 2026-11-27 · 74 launchers moved from the repo root into `scripts/<group>/` (10 groups; names unchanged; tracked ones via `git mv`); each now changes to the repo root from its new place, and 53 calls between scripts were repointed; pilot launcher and its two logs moved; index written · `scripts/**`, `scripts/README.md`, `scripts/lcz_labels/run_pilot_m4.py`, `logs/lcz_labels_pilot/`, `.gitignore`, `AGENTS.md`, `README.md`, `PLAN-multitemporal.md`, `docs/global_lcz_campaign_2026-07.md`, `docs/so2sat_segmentation_2026-08.md` · [agent: Claude]
- 2026-11-27 · `tesserav1.1_global` recorded as deprecated in favour of `tesserav1.1_dclimate`; backlog §5 rewritten for it · `DECISIONS.md`, `PROJECT.md`, `AGENTS.md`, `docs/benchmark_backlog.md` · [decision: user; edits: agent (Claude)]
- 2026-11-27 · registry key `tesserav1.1_global` renamed to `tesserav1.1_cambridge`, old key kept as an alias (`EMBEDDING_ALIASES`, `resolve_embedding_name`); commit `0c1dc3f` · `src/datasets/registry.py`, the CLIs under `src/`, `lcz_train/`, `tests/test_embedding_alias.py` · [git: user + agent]
- 2026-11-27 · the rename marked in the docs: current key in the live docs and example commands, a naming note on the records, plan open decision 3 closed · `AGENTS.md`, `README.md`, `PROJECT.md`, `STATUS.md`, `DECISIONS.md`, `PLAN-multitemporal.md`, `docs/benchmark_backlog.md`, `scripts/README.md`, `RESULTS.md`, `docs/multitemporal_plan_stages1-2.md`, `docs/multitemporal_stage1_gates.md`, `docs/so2sat_segmentation_2026-08.md` · [agent: Claude]
