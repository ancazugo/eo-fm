"""Registry of embedding types: metadata used across the pipelines.

``in_channels`` feeds model construction; the ``zarr_*`` filename metadata
drives tile discovery without opening files (datasets.tiles.build_tile_index,
find_tiles_for_roi). CLI ``--embedding-name`` choices are derived from the
registry keys.

``nodata_predicate`` marks per-pixel missing data. Each family stores nodata
differently and none of them uses NaN, so the rule cannot be global — see
:func:`get_nodata_predicate` for the measurements behind each entry.

**Provenance** (``product``/``version``/``source``/``status``, Task 1.5.2) is
what makes two entries comparable or not. ``in_channels`` alone does not: Task
1.5.1 measured ``tesserav1.1`` and ``tesserav1.1_cambridge`` to be *different
feature bases* — same scene, matched-channel correlation ≈ 0, a linear 128→128
map recovering 89% of one from the other — while both declare 128 channels, so
``build_model`` accepts either and nothing would flag a model or normalizer
built on one and applied to the other. :func:`is_comparable` and
:func:`check_checkpoint_provenance` are the guards; see RESULTS.md
"Task 1.5.1 — Tessera product identity".

``status`` additionally gates what the training and inference CLIs offer:
``deprecated`` and ``pending`` entries keep their key, their paths and their
run history but drop out of :func:`available_embeddings`. It is metadata about
trust and scope, never about the data itself, which is why
:func:`is_comparable` ignores it.

Keys are renamed only through :data:`EMBEDDING_ALIASES`. Old names appear in
extraction paths on disk, in checkpoints and in the W&B config of every
historical run, so the old name must keep resolving: :data:`EMBEDDING_REGISTRY`
looks aliases up as their new key (``in``, ``[]``, ``.get``) but never lists
them, and :func:`resolve_embedding_name` is the ``type=`` for every
``--embedding-name`` with a fixed ``choices`` list, so the old spelling still
parses and the run records the new one. Folder names chosen with
``--output-name`` (``GeoTessera_v1.1_global``) are not keys and do not change.
"""

import re
from pathlib import Path

import numpy as np
from loguru import logger

# Vocabularies. Kept explicit so a typo in an entry is a test failure rather
# than a silently unique provenance that compares equal to nothing.
PRODUCTS = {"tessera", "alphaearth", "esd", "sentinel", "osm", "aux", "olmoearth"}
VERSIONS = {"v1", "v1.1", "v1.3", "v2", "coop", None}
SOURCES = {
    "percity_geotessera", "global_0.1deg", "source_coop", "gee_zarr", "local_tif",
    "dclimate_zarr",
}
STATUSES = {"canonical", "supported", "pending", "deprecated", "untested"}

# Statuses that keep an entry out of the training and inference CLIs. The key,
# its paths and its W&B history all stay — only the choice list shrinks. See
# :func:`available_embeddings`.
UNAVAILABLE_STATUSES = {"deprecated", "pending"}

PROVENANCE_FIELDS = ("product", "version", "source", "status")

# Old key -> current key. `tesserav1.1_global` was renamed 2026-11-27: it names
# the "cambridge" npy archive at /tessera/v1.1, not the complete global v1.1
# run, which is `tesserav1.1_dclimate` (S1.0.4: distinct products, matched r 0.66).
EMBEDDING_ALIASES: dict[str, str] = {
    "tesserav1.1_global": "tesserav1.1_cambridge",
}


def resolve_embedding_name(name: str) -> str:
    """The current registry key for ``name`` (an alias or already a key)."""
    return EMBEDDING_ALIASES.get(name, name)


class _Registry(dict):
    """A dict that looks old (aliased) keys up as their current key but never lists them."""

    def __getitem__(self, key):
        return super().__getitem__(resolve_embedding_name(key))

    def __contains__(self, key):
        return super().__contains__(resolve_embedding_name(key))

    def get(self, key, default=None):
        return super().get(resolve_embedding_name(key), default)


EMBEDDING_REGISTRY: dict[str, dict] = _Registry({
    "tessera": {
        "in_channels": 128,
        "resolution": 10,
        "description": "Tessera 128-band Sentinel-1/2 embeddings",
        "product": "tessera",
        "version": "v1",
        "source": "gee_zarr",
        # Out of scope from PLAN-v3 onward: superseded by tesserav1.1_cambridge.
        # 42 W&B runs used it (Task 1.5.4), but all of them predate the
        # open_tile ordering bug fixed in Task 1.0 (path.is_dir() tested before
        # path.suffix == ".zarr", misrouting every zarr tile to the Tessera NPY
        # reader), so nothing has been through the current code either.
        "status": "deprecated",
        # Zarr fast-path: tiles are named by center coords, 0.1° × 0.1° grid.
        # e.g. grid_0.15_52.05_2024.zarr → center (0.15, 52.05)
        "zarr_tile_size": 0.1,
        "zarr_filename_pattern": r"grid_(?P<lon>[-\d.]+)_(?P<lat>[-\d.]+)_\d+\.(zarr|tif)",
        "zarr_filename_crs": "EPSG:4326",
        "zarr_filename_is_center": True,
    },
    "alpha_earth": {
        "in_channels": 64,
        "resolution": 10,
        "description": "AlphaEarth 64-band satellite embeddings",
        "product": "alphaearth",
        "version": "v1",
        "source": "gee_zarr",
        # Out of scope from PLAN-v3 onward: superseded by alpha_earth_coop.
        # Same open_tile ordering bug as `tessera`, same caveat — 60 historical
        # runs, none of them through the current code.
        "status": "deprecated",
        # Zarr fast-path: tiles are named by bottom-left corner, 0.1° × 0.1° grid.
        # e.g. gse_2.2_48.8_2021.zarr → bottom-left (2.2, 48.8)
        "zarr_tile_size": 0.1,
        "zarr_filename_pattern": r"gse_(?P<lon>[-\d.]+)_(?P<lat>[-\d.]+)_\d+\.(zarr|tif)",
        "zarr_filename_crs": "EPSG:4326",
        "zarr_filename_is_center": False,
    },
    "seamless": {
        "in_channels": 72,  # 12 temporal months × 6 VQ levels (band 13 is QA, excluded)
        "resolution": 30,
        "description": "Embedded Seamless Data (ESD) quantized embeddings, dequantized to 72 channels",
        "product": "esd",
        "version": None,
        "source": "local_tif",
        "status": "canonical",
    },
    "alpha_earth_coop": {
        "in_channels": 64,
        "resolution": 10,
        "description": "AlphaEarth coop GeoTIFF tiles (source.coop), 64-band Int8 quantized",
        "nodata_all_channels_eq": -128.0,
        "product": "alphaearth",
        "version": "coop",
        "source": "source_coop",
        # Deprecated 2026-10-26: the local tiles (5.9 TB) were deleted for
        # quota and AlphaEarth now streams as aef_mosaic. The 101 GB of
        # So2Sat AlphaEarthCoop extractions (raw int8, dequantized at train
        # time), the checkpoints and the W&B labels all remain readable.
        "status": "deprecated",
    },
    # AlphaEarth Foundations v1 annual, streamed from tge-labs/aef-mosaic
    # (datasets/zone_zarr.py): one global EPSG:4326 zarr regridded from the
    # same UTM COGs the coop tiles were, resampled back to a 10 m UTM grid at
    # read. Measured against the COGs: 84% of vectors identical at Nairobi,
    # 26% at London (the rest are neighbour pixels, cosine ~0.99), so it is
    # deliberately NOT comparable to alpha_earth_coop -- version v1, not coop
    # -- and coop checkpoints are refused on it.
    "aef_mosaic": {
        "in_channels": 64,
        "resolution": 10,
        "description": "AlphaEarth Foundations v1 annual mosaic (tge-labs/aef-mosaic, 2017-2025), "
                       "signed-square dequantized to float32 at read. "
                       "--embedding-dir = local cache dir",
        # Dequantized nodata (-128) is NaN; 0.0 catches merge_multi_crs zero-fill.
        "nodata_all_channels_eq": 0.0,
        "product": "alphaearth",
        "version": "v1",
        "source": "source_coop",
        "status": "supported",
    },
    "tesserav1.1": {
        "in_channels": 128,
        "resolution": 10,
        "description": "Tessera v1.1 int8+scales tiles, dequantized to 128-band float32",
        "nodata_all_channels_eq": 0.0,
        "product": "tessera",
        "version": "v1.1",
        # A DIFFERENT ARCHIVE from tesserav1.1_cambridge despite the shared version
        # label, and a different feature basis (Task 1.5.1). 51 cities only:
        # 27,229 of the 352,366 cultural-split training patches.
        "source": "percity_geotessera",
        # Out of scope from PLAN-v3 onward: a separate inference run with a
        # rotated basis rather than a scale variant of the canonical archive,
        # and it has never produced a cultural-split number (Task 1.5.4).
        "status": "deprecated",
    },
    "tesserav1.1_cambridge": {
        "in_channels": 128,
        "resolution": 10,
        "description": "Tessera v1.1 \"cambridge\" npy archive at /tessera/v1.1 (global_0.1_degree_representation + tiff_all), 128-band float32; formerly tesserav1.1_global",
        "nodata_all_channels_eq": 0.0,
        "product": "tessera",
        "version": "v1.1",
        "source": "global_0.1deg",
        # Deprecated 2026-12-24 (user): only tesserav1.1_dclimate is a valid Tessera.
        # Its So2Sat extractions were deleted 2026-10-26. The key and its paths stay
        # so past checkpoints, W&B configs and records still resolve; re-score one
        # with EO_FM_ALLOW_DEPRECATED=tesserav1.1_cambridge set for that command.
        "status": "deprecated",
    },
    "tesserav1.1_dclimate": {
        "in_channels": 128,
        "resolution": 10,
        "description": "Tessera v1.1 dClimate run, streamed from the geotessera Zarr store "
                       "(source.coop, per-UTM-zone groups, 2017-2025), dequantized to "
                       "128-band float32. --embedding-dir = local zarr cache dir",
        # Dequantized reads give NaN for gaps (no landmask: water is embedded),
        # but merge_multi_crs turns NaN into 0 for zone-crossing patches and
        # infer_roi only builds the nodata predicate when this key is present.
        "nodata_all_channels_eq": 0.0,
        "product": "tessera",
        "version": "v1.1",
        # The COMPLETE global v1.1 inference run, a different run from the
        # "cambridge" npy archive behind tesserav1.1_cambridge (/tessera/v1.1).
        # Its own source keeps the two non-comparable, so a checkpoint from one
        # is refused on the other despite the shared version and channel count.
        "source": "dclimate_zarr",
        # Canonical Tessera since 2026-12-24 (user): the one Tessera product for the
        # benchmark and the multitemporal maps.
        "status": "canonical",
    },
    "tesserav2": {
        "in_channels": 128,
        "resolution": 10,
        "description": "Tessera v2 global tiles (large_student), int8+scales dequantized to 128-band float32",
        "nodata_all_channels_eq": 0.0,
        "product": "tessera",
        "version": "v2",
        "source": "global_0.1deg",
        # Promoted from "pending" 2026-09-07: the condition that gated it --
        # "extraction is still in progress (37% So2Sat coverage)" -- is resolved.
        # After the 2026-09-06 tile top-up the 2017 extraction holds 397,415
        # patches (349,114/24,114/24,187), i.e. 99.2% of So2Sat and slightly
        # AHEAD of tesserav1.1_cambridge's 390,680. Caveat for cross-embedding work:
        # v2 is missing 2,679 of patch_manifest_v1's 389,484 patches (0.69%), so
        # a manifest-filtered v2 row is not on a byte-identical population to a
        # coop or v1.1 row -- rebuild the manifest with a v2 column if that
        # matters for a given comparison.
        # "supported", not "canonical": Phase 2 still makes every cross-family
        # claim against exactly one Tessera entry (tesserav1.1_dclimate), so v2 is
        # offered by the CLIs without becoming a second canonical baseline.
        "status": "supported",
    },
    # Raw Sentinel-1/2 baseline (2026-12-17): the So2Sat LCZ42 GeoTIFF patches (S1 8 bands, S2
    # 10 bands, 32 x 32 at 10 m) stacked into one (18, 32, 32) array per patch by
    # src/extract_so2sat_sentinel.py, each band clipped to its training 0.1-99.9th percentiles.
    # Patch-only: there are no Sentinel tiles behind it, so no ROI inference or city grids.
    # Fully valid (no nodata in any split), hence no nodata sentinel.
    "sentinel12": {
        "in_channels": 18,
        "resolution": 10,
        "description": "So2Sat LCZ42 Sentinel-1 (8) + Sentinel-2 (10) patches, percentile-clipped",
        "product": "sentinel",
        "version": None,
        "source": "local_tif",
        "status": "supported",
    },
    # OlmoEarth v1.3 (Ai2), streamed from its per-UTM-zone zarr on source.coop
    # (datasets/zone_zarr.py). Matryoshka: bands 0:64 are a complete embedding
    # in their own chunks, so the d64 key reads half the bytes. Same provenance
    # for both widths on purpose -- they are the same model output -- but a
    # checkpoint can never cross widths: the input layer shapes differ, and the
    # load fails. Values are not L2-normalised (norm ~3.0-3.8 over 128 dims).
    # 2017-2022 were only partly computed at release (2017: 18 of 52 So2Sat
    # cities); the index is masked to the provenance windows, so uncovered
    # patches are skipped rather than extracted as NaN.
    "olmoearth_v1.3": {
        "in_channels": 128,
        "resolution": 10,
        "description": "OlmoEarth v1.3 annual embeddings, all 128 bands, streamed from the "
                       "source.coop zarr (2017-2025), signed-square dequantized to float32. "
                       "--embedding-dir = local cache dir",
        # Dequantized nodata (-128) is NaN; 0.0 catches merge_multi_crs zero-fill.
        "nodata_all_channels_eq": 0.0,
        "product": "olmoearth",
        "version": "v1.3",
        "source": "source_coop",
        "status": "supported",
    },
    "olmoearth_v1.3_d64": {
        "in_channels": 64,
        "resolution": 10,
        "description": "OlmoEarth v1.3, Matryoshka bands 0:64 only (half the bytes of "
                       "olmoearth_v1.3). --embedding-dir = local cache dir",
        "nodata_all_channels_eq": 0.0,
        "product": "olmoearth",
        "version": "v1.3",
        "source": "source_coop",
        "status": "supported",
    },
    "osm_evidence": {
        "in_channels": 15,
        "resolution": 10,
        "description": "Binary OSM evidence layers (buildings + height buckets, "
                       "roads, rail, landuse groups, vegetation, water, bare, "
                       "completeness mask) rasterized by build_osm_rasters.py. "
                       "--embedding-dir = .../osm_evidence/tiles",
        "product": "osm",
        "version": None,
        "source": "local_tif",
        # Code retained, generated rasters deleted when the OSM fusion pilot was
        # put on hold — nothing can run against this until they are rebuilt.
        "status": "untested",
        # 0.5° tiles named by bottom-left corner: osm_{lon}_{lat}.tif
        "zarr_tile_size": 0.5,
        "zarr_filename_pattern": r"osm_(?P<lon>[-\d.]+)_(?P<lat>[-\d.]+)\.(zarr|tif)",
        "zarr_filename_crs": "EPSG:4326",
        "zarr_filename_is_center": False,
    },
    "aux_struct": {
        "in_channels": 4,
        "resolution": 10,
        "description": "Auxiliary structural bands, normalised to ~[0,1]: GHSL ANBH/50, "
                       "built fraction, non-residential built fraction, ETH canopy height/50. "
                       "--embedding-dir = .../aux_struct/merged_aux (precompute_aux_tiles.py)",
        "product": "aux",
        "version": None,
        "source": "local_tif",
        "status": "supported",
        # 0.5° precomputed tiles named by bottom-left corner: aux_{lon}_{lat}.tif
        "zarr_tile_size": 0.5,
        "zarr_filename_pattern": r"aux_(?P<lon>[-\d.]+)_(?P<lat>[-\d.]+)\.(zarr|tif)",
        "zarr_filename_crs": "EPSG:4326",
        "zarr_filename_is_center": False,
    },
})


def get_nodata_predicate(name: str):
    """Return ``fn(arr) -> (H, W) bool`` marking invalid pixels, or None.

    ``arr`` is the ``(C, H, W)`` array exactly as it comes off disk — before
    ``nan_to_num`` and before any dequantization — so the sentinel is tested in
    the units it is actually stored in.

    Per-family rules, each measured over the So2Sat training split in Phase 0
    (see RESULTS.md, "Incidental findings" and the GATE 0 amendments):

    * ``aef_mosaic`` — NaN at read (its -128 sentinel is dequantized away), or
      all-zero where a zone-crossing merge has zero-filled it.
    * ``alpha_earth_coop`` — invalid where all 64 int8 channels equal -128.
      0.41-0.68% of pixels. -128 NEVER occurs in a single channel alone, so a
      per-channel test would be wrong; and these are not NaN, so ``nan_to_num``
      never caught them. Under the (correct) dequantization each becomes a
      vector of L2 norm 8.06 instead of 1.0.
    * ``tesserav1.1`` / ``tesserav1.1_cambridge`` / ``tesserav2`` — invalid where
      all 128 channels are exactly 0 (0.05-0.15% of pixels).
      ``tesserav1.1_dclimate`` and ``olmoearth_v1.3``/``_d64`` share the rule:
      they read NaN for gaps (caught by the NaN test below) except where a
      zone-crossing merge has zero-filled them. Tessera also has
      ~0.9% *per-channel* quantization zeros affecting 61% of pixels, which are
      valid data: testing per-channel here would discard most of the dataset.
    * ``seamless`` — none. Measured 0.0000% all-zero pixels.
    * ``sentinel1`` / ``sentinel2`` — none. The GeoTIFFs set ``nodata=None``,
      carry no NaNs and have no all-zero pixels in any of the three splits, so
      they are treated as fully valid rather than searched for a mask at read
      time.

    NaN in any channel counts as invalid for every family, even though no
    family currently contains any — it is the one rule that is always right.
    """
    sentinel = EMBEDDING_REGISTRY.get(name, {}).get("nodata_all_channels_eq")

    def predicate(arr: np.ndarray) -> np.ndarray:
        invalid = np.isnan(arr).any(axis=0)
        if sentinel is not None:
            invalid |= (arr == sentinel).all(axis=0)
        return invalid

    return predicate


def get_in_channels(name: str) -> int:
    """Return the number of input channels for a given embedding name."""
    if name not in EMBEDDING_REGISTRY:
        raise ValueError(f"Unknown embedding '{name}'. Choose from: {list(EMBEDDING_REGISTRY)}")
    return EMBEDDING_REGISTRY[name]["in_channels"]


# ── Provenance (Task 1.5.2) ──────────────────────────────────────────────────

def provenance(name: str | list[str] | tuple[str, ...]) -> dict:
    """Provenance of one embedding, or of a fused combination.

    Fused runs (several ``--embedding-name`` values) get each field joined with
    ``+`` in the given order, so the result is still a flat dict of strings that
    a checkpoint and a W&B config can carry unchanged.

    Returns ``{"embedding_name", "product", "version", "source", "status"}``,
    with ``version: None`` rendered as the string ``"none"`` — these values are
    written into checkpoints and compared as strings.
    """
    names = [resolve_embedding_name(n) for n in ([name] if isinstance(name, str) else name)]
    for n in names:
        if n not in EMBEDDING_REGISTRY:
            raise ValueError(
                f"Unknown embedding '{n}'. Choose from: {list(EMBEDDING_REGISTRY)}"
            )
    out = {"embedding_name": "+".join(names)}
    for field in PROVENANCE_FIELDS:
        out[field] = "+".join(
            str(EMBEDDING_REGISTRY[n].get(field) or "none") for n in names
        )
    return out


def available_embeddings() -> list[str]:
    """Registry keys the training and inference CLIs offer, sorted.

    Excludes ``deprecated`` and ``pending`` entries. New work uses
    ``tesserav1.1_dclimate`` as its Tessera (the cambridge archive was deprecated
    2026-12-24), with ``aef_mosaic`` and ``seamless``, and a scope restriction that only lives in a document is one
    stale shell script away from producing an out-of-scope number that looks
    like an in-scope one.

    Deliberately NOT applied to the extraction, coverage-check and diagnostics
    scripts: the tesserav2 extraction is still running and the deferred version
    comparison needs to read every archive. Those keep
    ``sorted(EMBEDDING_REGISTRY)``.

    ``EO_FM_ALLOW_DEPRECATED`` (comma-separated keys) re-admits named
    ``deprecated`` entries, for re-scoring checkpoints trained on them
    (2026-12-20: the 2017 benchmark re-scores the stored ``alpha_earth_coop``
    segmentation models from their kept extractions). Set it per command, never
    globally; ``pending`` entries stay out.
    """
    import os
    allow = {resolve_embedding_name(k.strip())
             for k in os.environ.get("EO_FM_ALLOW_DEPRECATED", "").split(",") if k.strip()}
    return sorted(
        k for k, m in EMBEDDING_REGISTRY.items()
        if m.get("status") not in UNAVAILABLE_STATUSES
        or (k in allow and m.get("status") == "deprecated")
    )


def is_comparable(a: str, b: str) -> bool:
    """True only if two registry entries are the same product, version and source.

    ``status`` is deliberately excluded: it records how much we trust an entry,
    not what the data is, and promoting an entry to ``canonical`` must not
    change whether an existing checkpoint still matches it.
    """
    pa, pb = provenance(a), provenance(b)
    return all(pa[f] == pb[f] for f in ("product", "version", "source"))


def check_checkpoint_provenance(ckpt: dict, embedding_name) -> None:
    """Refuse a checkpoint built on a different product than the one requested.

    This is the failure mode that produces a plausible wrong number instead of
    an error: ``tesserav1.1`` and ``tesserav1.1_cambridge`` both declare 128
    channels, so a checkpoint from one loads cleanly against the other and
    predicts confident nonsense (Task 1.5.1 — matched-channel correlation ≈ 0).

    Mismatch raises. **Absence only warns**: every checkpoint written before
    Task 1.5.3 carries no provenance at all, including the one the GATE 1
    bit-identity regression replays, and refusing those would break
    reproducibility of the pre-Phase-1 path for no safety gain.
    """
    want = provenance(embedding_name)
    have = {f: ckpt.get(f) for f in PROVENANCE_FIELDS if ckpt.get(f) is not None}

    if not have:
        logger.warning(
            "Checkpoint carries no provenance metadata (written before Task "
            f"1.5.3). Assuming it matches '{want['embedding_name']}' — verify "
            "against the run's W&B config if the numbers matter."
        )
        return

    differs = {f: (have[f], want[f]) for f in ("product", "version", "source")
               if f in have and have[f] != want[f]}
    if differs:
        detail = "; ".join(f"{f}: checkpoint '{h}' vs requested '{w}'"
                           for f, (h, w) in differs.items())
        raise ValueError(
            f"Checkpoint provenance does not match --embedding-name "
            f"'{want['embedding_name']}'. {detail}. The checkpoint was trained on "
            f"'{ckpt.get('embedding_name', '<unrecorded>')}'. These are different "
            "products even where the channel count matches, so the prediction "
            "would be meaningless — re-run with the embedding it was trained on."
        )


def find_tiles_for_roi(
    directory: str | Path,
    roi: tuple[float, float, float, float],
    embedding_name: str,
) -> list[Path]:
    """Return paths of tiles in *directory* that overlap *roi*.

    Bounds are derived from filenames — no file is opened.

    Args:
        directory: Folder containing ``.zarr`` or ``.tif`` tile files.
        roi: ``(west, south, east, north)`` bounding box in EPSG:4326.
        embedding_name: Key in :data:`EMBEDDING_REGISTRY` that carries
            filename-pattern metadata (``zarr_filename_pattern`` etc.).

    Returns:
        Sorted list of :class:`~pathlib.Path` objects for matching tiles.

    Raises:
        ValueError: If *embedding_name* is unknown or has no filename-pattern
            metadata.
    """
    if embedding_name not in EMBEDDING_REGISTRY:
        raise ValueError(f"Unknown embedding '{embedding_name}'. Choose from: {list(EMBEDDING_REGISTRY)}")

    meta = EMBEDDING_REGISTRY[embedding_name]
    pattern = meta.get("zarr_filename_pattern")
    tile_size = meta.get("zarr_tile_size")
    is_center = meta.get("zarr_filename_is_center")

    if pattern is None or tile_size is None or is_center is None:
        supported = sorted(
            k for k, m in EMBEDDING_REGISTRY.items() if m.get("zarr_filename_pattern")
        )
        raise ValueError(
            f"Embedding '{embedding_name}' has no filename-pattern metadata. "
            f"Embeddings supporting find_tiles_for_roi: {supported}."
        )

    directory = Path(directory)
    regex = re.compile(pattern)
    half = tile_size / 2

    qminx, qminy, qmaxx, qmaxy = roi
    matching: list[Path] = []

    for path in sorted(directory.glob("*.zarr")) + sorted(directory.glob("*.tif")):
        m = regex.match(path.name)
        if m is None:
            continue
        lon = float(m.group("lon"))
        lat = float(m.group("lat"))
        if is_center:
            tminx, tminy, tmaxx, tmaxy = lon - half, lat - half, lon + half, lat + half
        else:
            tminx, tminy, tmaxx, tmaxy = lon, lat, lon + tile_size, lat + tile_size
        if tmaxx > qminx and tminx < qmaxx and tmaxy > qminy and tminy < qmaxy:
            matching.append(path)

    return sorted(matching)
