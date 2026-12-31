# STATUS

Updated 2026-12-31 by an agent (Claude): the benchmark replication finished on 2026-12-30 (50 runs, none failed) and its result is read in RESULTS.md and written into the paper. One more run, started on 2026-12-31 at the author's request, finished the same day: Tessera v2 FCN-8 small with gaps masked, which filled the last empty cell of the paper's Table 3. No run of this project is on the GPU.
The paper has its own repository, `~/papers/lcz-mapping-paper` (`outline.md`; `paper/annual_lcz_outline.md`
here is superseded). The [review](docs/scientific_review_2026-12-01.md) of 2026-12-01 still gives
the limits on what the pilot and calibration evidence support.

## Current state

- **Methodology deck:** `slides/multitemporal/build_deck.py` (56 slides). Audit backlog:
  `docs/audit_2026-11-27.md`, `docs/audit_remediation_plan_2026-11-27.md` (Phase A done).
- **Live plan:** `PLAN-multitemporal.md`, stage 3. S3.0–S3.3 done; GATE S3.3 accepted 2026-11-26.
- **S3.4, the global run for release v1.0: inference COMPLETE 2026-12-08 16:28 UTC** (agent, Claude):
  **17,008 / 17,008 tile-years done, 0 failed**. 2,126 tiles × 2018–2025, domain = GUPPD urban
  centres ≥ 1 M people + 5 km. Output `${DATA_DIR}/output/lcz_multitemporal/global/v1.0` (21 GB of
  tiles). Job files and logs: `/maps/acz25/logs/multitemporal/` (`s34q_*`).
  - Mean valid share 0.989; tile-years under 50% valid are real cloud gaps or open sea (RESULTS.md).
  - **Smoothing COMPLETE 2026-12-08 19:07 UTC** (author chose the frozen floor 1e-6; agent, Claude):
    all 2,126 tiles, 0 skipped (`smooth.csv`, job `jobs/s34_smoothall_body.sh`). 78.5 M cells of
    100 m; 0.91% change class at least once 2018–2025; 2.8% have at least one year filled by the
    HMM; 0.24% seen in < 4 years.
  - Side product (user's request, 2026-12-07): Nairobi's 4 tiles as **full 51.2 km squares**, not the
    domain, same model and smoothing (1e-6), in `.../global/nairobi_fulltiles/` (not part of v1.0).
- **Frozen for v1 (`release.json`, `57eea4b`):** R2 3-seed U-Net ensemble, T 0.912, 100 m
  gaussian; HMM with `growth` moves, bar 3 nats, change patches ≥ 9 ha; 32-component embedding
  sidecar; no 10 m maps.
- **Tessera:** only `tesserav1.1_dclimate` is valid (AGENTS.md). The `/tessera/v1.1` "cambridge"
  archive (`tesserav1.1_cambridge`, alias `tesserav1.1_global`) is not used for new work.
- **Benchmark track:** paused since 2026-09-04 (`docs/benchmark_backlog.md`), except the paper's
  comparison (author, 2026-12-17): Tessera v1.1 dClimate, Tessera v2, AlphaEarth and raw Sentinel-1/2
  at 2017. Common list L = `diagnostics/patch_manifest_v1_dclimate2017.parquet`: 204,482 / 17,752 /
  18,141 (training 0.60 of the manifest; Guangzhou and most of Jakarta lost from test).
- **2017 benchmark DONE at one seed 2026-12-22:** `diagnostics/bench2017/`; read in RESULTS.md.
  Tessera v1.1 ≈ v2 in both pipelines; both above AlphaEarth (old copy) and raw Sentinel-1/2 with
  the stronger models, only on patches every input covers. Its role in the paper is supporting
  (author, 2026-12-24): see Next, item 3. `alpha_earth_coop` needs `EO_FM_ALLOW_DEPRECATED=alpha_earth_coop`.
- **Dashboard (new, 2026-12-18):** `~/repos/lcz-mapping-dashboard` will publish `global/v1.0`;
  its `UPSTREAM.md` documents our file layout and encodings, so keep it in step (`AGENTS.md`,
  "Downstream repositories"). The v1.0 GeoTIFFs have no band descriptions or overviews.
- **Repo layout:** the root holds only the project files. Launchers are in `scripts/<group>/`
  (index and log locations: `scripts/README.md`).
- **Git:** branch `multitemporal/stage1`, backed up and tracked on `origin/multitemporal/stage1`.
  Everything was committed on 2026-12-31 at the author's request (five commits, `af60896` to
  `c7558da`: the author's staged changes, the 2017 benchmark, the documents, the author's figure
  scripts, four diagnostics tables) and pushed to `origin/multitemporal/stage1` the same day. The
  working tree is clean.

## Broken, or easy to get wrong

- **`/home` is full** (`1.9 GB` free on 2026-11-27; `/home/acz25` uses ~12 GB of 202 GB, the
  rest is other users): edits in the repo can fail mid-write. Large outputs belong under `${DATA_DIR}`.
- **Other audit-flagged item (Phase B in `docs/audit_remediation_plan_2026-11-27.md`):** report
  leak-free Test B sensitivity (4 sparse So2Sat train cities sit in `test_B`). Note `s34_w*.log`
  bypasses `check_checkpoint_provenance` (no provenance triple in `train_multisource_seg.py` checkpoints).
- **`nvidia-smi` fails since at least 2026-12-17** (driver/library version mismatch, printed on
  stdout; CUDA still works in torch). `scripts/lib/run_phase2_gpu_gate.sh` now falls back to
  `torch.cuda.mem_get_info()` (`gpu_free_mib`); before the fix a gated launcher would have
  waited forever. Job bodies with their own `nvidia-smi` loop (e.g. `baseline_body.sh`) still do.
- `~/repos/lcz-tiles` is gone, so `slides/csdg2026/build_deck.py` fails on its class icons until
  it is restored or the icons are dropped; the methodology deck does not use them.
- **`tesserav1.1_cambridge` is `deprecated` in the registry since 2026-12-24** (README examples moved to
  dClimate the same day): the older launchers under `scripts/` that name it fail unless
  `EO_FM_ALLOW_DEPRECATED=tesserav1.1_cambridge` is set. `lcz_train` still defaults to it. [agent: Claude]
- The moved launchers were checked for syntax, for landing in the repo root and for their
  calls to each other, but none was run end to end. 31 of them name the cambridge archive.
- 39 of the 74 launchers are not in git (`*.sh` is ignored); they exist on this machine only.
- Old job bodies in `/maps/acz25/logs/multitemporal/jobs/` that call `run_multitemporal_*.sh`
  by its old root path will not re-run as they are; launch from `scripts/multitemporal/`.
- `global_maps.py status` gives a wrong ETA: it sums worker-seconds (divide by the number of
  workers) and divides by the unmasked tile area (`read_km2`), not `masked_read_km2`.
- Mosaicking the per-zone 100 m grids raises the jump at a UTM-zone boundary 1.2–1.5× (the
  blend itself is in the product): a release question, open decision 1 in the plan.
- Segmentation test numbers logged before 2026-10-06 are 5–7 κ too low (TTA bug), including
  `data/seg_metrics.csv`. Re-score from the checkpoint before quoting one.
- OSM is on hold except the history used in S2.1: do not fetch or regenerate OSM features.

## Next

1. S3.5 items 1–2 DONE 2026-12-09 (test B 0.545 [0.518, 0.571]); audit B2.7 (calibration) and B2.8
   (2022 peak = decoder position effect, not data) DONE 2026-12-11. **Item 3: the 300-site change
   sample is drawn and waits for the author's labels:** `diagnostics/multitemporal_s35/change_sample.csv`
   (+ `.kml`; same per-year 2017–2026 layout as S2.5). Then `python src/diagnostics/s35_change.py
   estimate <labelled sheet>`.
2. S3.6: the author's release decisions (format, host, DOI, licence; tiles or also a mosaic).
3. **Benchmark replication: finished** (50 runs on 2026-12-30 and one more on 2026-12-31; 51 of
   51 done, 0 failed, no stop). Read in RESULTS.md, "Result: the 2017 benchmark replication,
   three seeds for the headline models" and "Result: Tessera v2 FCN-8 small with gaps masked";
   the paper's Table 3, R1, R2 and M6 carry the final scores (2026-12-31).
   - **Two score folders:** `diagnostics/bench2017r/` (nine cities; its AlphaEarth is the old copy,
     one seed, a check only) and `diagnostics/bench2017r_mosaic/` (eight cities, the paper's AlphaEarth).
   - **Tessera v1.1 against v2:** not separable with any model (within ±0.02, three seeds).
   - **Tessera against AlphaEarth:** the registered rule holds (+0.097 MobileNet small, +0.087 U-Net
     small, both intervals above 0, eight cities).
   - **Embeddings against raw Sentinel-1/2:** clear only with the linear probe (+0.15); with
     MobileNet +0.01 to +0.04, not separable. The paper must not claim more.
   - **Tessera v2 FCN-8 small, gaps masked (author's decision, 2026-12-31):** kappa 0.545 on nine
     cities and 0.579 on eight, level with Tessera v1.1 (0.544 and 0.564; differences −0.001
     [−0.051, +0.043] and −0.016 [−0.061, +0.025]). Table 3 of the paper has no empty cell.
   - **Open for the author:** the two-panel Table 3.
