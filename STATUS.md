# STATUS

Rewritten 2026-11-27 by agent (Claude) at the end of a housekeeping session: the markdown and
plans were reorganised, the launchers were moved into `scripts/`, and the Tessera key rename
was marked in the docs. No Python under `src/`, no data and no running job was touched.

## Current state

- **Live plan:** `PLAN-multitemporal.md`, stage 3. S3.0–S3.3 done; GATE S3.3 accepted 2026-11-26.
- **S3.4, the global run for release v1.0, is running:** 2,126 tiles × 2018–2025 = 17,008
  tile-years, domain = GUPPD urban centres ≥ 1 M people + 5 km.
  - tmux session `mt-stage1`: `s34_w0` (cuda), `s34_w1`–`s34_w3` (cpu), `s34_smooth` (waits
    for all four, then smooths). Output: `${DATA_DIR}/output/lcz_multitemporal/global/v1.0`.
  - Its job files and logs are in `/maps/acz25/logs/multitemporal/`, outside the repo, and
    call only `python src/global_maps.py`. Moving the launchers did not affect it.
  - About 1,300 rows in the shard manifests on 2026-11-27 12:30, all shards active. This is a
    line count, not `global_maps.py status` (404 done, none failed, on 2026-11-26 15:50).
  - The 2026-11-26 estimate of the end date was 11–12 December; the dense tiles run first.
- **Frozen for v1 (`release.json`, `57eea4b`):** R2 3-seed U-Net ensemble, T 0.912, 100 m
  gaussian; HMM with `growth` moves, bar 3 nats, change patches ≥ 9 ha; 32-component embedding
  sidecar; no 10 m maps.
- **Tessera:** the project uses `tesserav1.1_dclimate` throughout. The `/tessera/v1.1`
  "cambridge" archive is no longer used; its registry key is now `tesserav1.1_cambridge`, and
  `tesserav1.1_global` still resolves as an alias (`0c1dc3f`).
- **Benchmark track:** paused since 2026-09-04 (`docs/benchmark_backlog.md`).
- **Repo layout:** the root holds only the project files. Launchers are in `scripts/<group>/`
  (index and log locations: `scripts/README.md`).
- **Git:** branch `multitemporal/stage1`. The housekeeping session is committed (one commit
  for the launchers, one for the docs). Still uncommitted, and the author's own: five `R/`
  scripts, `src/download_lulc_clips.py`, four data files under
  `diagnostics/multitemporal_s24/` and `_s33/`, `pyproject.toml`, and the `slides/` and
  `images/` lines in `.gitignore`.

## Broken, or easy to get wrong

- **The registry still gives `tesserav1.1_cambridge` the status `canonical`,** with a comment
  calling it the canonical Tessera, although the project no longer uses it. Changing it to
  `deprecated` removes it from the CLI choices, so that is a change to make on purpose.
- Four example commands in `AGENTS.md` (and their twins in `README.md`) use
  `--embedding-name tesserav1.1`, the per-city key the registry already marks deprecated.
- The moved launchers were checked for syntax, for landing in the repo root and for their
  calls to each other, but none was run end to end. 31 of them name the cambridge archive.
- 39 of the 74 launchers are not in git (`*.sh` is ignored); they exist on this machine only.
- Old job bodies in `/maps/acz25/logs/multitemporal/jobs/` that call `run_multitemporal_*.sh`
  by its old root path will not re-run as they are; launch from `scripts/multitemporal/`.
- `global_maps.py status` sums worker-seconds: divide its ETA by 4.
- To stop S3.4, kill the `s34_smooth` body first, then each worker's bash, then python. To
  resume, re-run the same worker command.
- Mosaicking the per-zone 100 m grids raises the jump at a UTM-zone boundary 1.2–1.5× (the
  blend itself is in the product): a release question, open decision 1 in the plan.
- Segmentation test numbers logged before 2026-10-06 are 5–7 κ too low (TTA bug), including
  `data/seg_metrics.csv`. Re-score from the checkpoint before quoting one.
- OSM is on hold except the history used in S2.1: do not fetch or regenerate OSM features.

## Next

1. Let S3.4 finish (check weekly; smoothing follows by itself), then score the product
   rasters (S3.5, items 1–2).
2. S3.5, item 3: draw the third change sample (~300 sites, evaluation only) for the author.
3. S3.6: the author's release decisions (format, host, DOI, licence; tiles or also a mosaic).
