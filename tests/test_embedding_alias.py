"""`tesserav1.1_global` was renamed `tesserav1.1_cambridge` (2026-11-27); the old key must keep working.

It is in checkpoints, W&B configs and shell scripts, so every way a name enters the
code -- registry lookup, provenance, a CLI ``--embedding-name``, the tile index --
has to accept it and treat it as the new key.
"""

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from datasets.registry import (  # noqa: E402
    EMBEDDING_ALIASES,
    EMBEDDING_REGISTRY,
    available_embeddings,
    check_checkpoint_provenance,
    get_in_channels,
    get_nodata_predicate,
    is_comparable,
    provenance,
    resolve_embedding_name,
)

OLD, NEW = "tesserav1.1_global", "tesserav1.1_cambridge"


def test_alias_resolves_and_is_not_listed(monkeypatch):
    assert EMBEDDING_ALIASES[OLD] == NEW
    assert resolve_embedding_name(OLD) == NEW
    assert resolve_embedding_name("seamless") == "seamless"
    assert OLD in EMBEDDING_REGISTRY and NEW in EMBEDDING_REGISTRY
    assert EMBEDDING_REGISTRY[OLD] is EMBEDDING_REGISTRY[NEW]
    assert EMBEDDING_REGISTRY.get(OLD) is EMBEDDING_REGISTRY[NEW]
    assert OLD not in list(EMBEDDING_REGISTRY) and OLD not in available_embeddings()
    # The cambridge archive is deprecated (2026-12-24): the CLIs offer it only when
    # re-admitted for one command, and the old spelling re-admits it too.
    assert NEW not in available_embeddings()
    monkeypatch.setenv("EO_FM_ALLOW_DEPRECATED", OLD)
    assert NEW in available_embeddings() and OLD not in available_embeddings()
    assert get_in_channels(OLD) == 128


def test_every_alias_points_at_a_real_key_and_no_key_is_an_alias():
    for old, new in EMBEDDING_ALIASES.items():
        assert new in dict.keys(EMBEDDING_REGISTRY)
        assert old not in dict.keys(EMBEDDING_REGISTRY)


def test_provenance_records_the_new_key_and_old_checkpoints_still_load():
    assert provenance(OLD) == provenance(NEW)
    assert provenance(OLD)["embedding_name"] == NEW
    assert provenance([OLD, "aux_struct"])["embedding_name"] == f"{NEW}+aux_struct"
    assert is_comparable(OLD, NEW)
    # a checkpoint written before the rename carries the old name and the same source
    old_ckpt = {"embedding_name": OLD, "product": "tessera", "version": "v1.1", "source": "global_0.1deg"}
    check_checkpoint_provenance(old_ckpt, NEW)
    check_checkpoint_provenance(old_ckpt, OLD)
    with pytest.raises(ValueError):
        check_checkpoint_provenance(old_ckpt, "tesserav1.1_dclimate")


def test_nodata_rule_follows_the_alias():
    import numpy as np

    arr = np.zeros((128, 2, 2), np.float32)
    arr[:, 0, 0] = 1.0
    assert (get_nodata_predicate(OLD)(arr) == get_nodata_predicate(NEW)(arr)).all()
    assert get_nodata_predicate(OLD)(arr).sum() == 3


def test_cli_accepts_the_old_spelling_and_records_the_new_one(monkeypatch):
    # Re-scoring an old checkpoint is the only use left for the deprecated key.
    monkeypatch.setenv("EO_FM_ALLOW_DEPRECATED", NEW)
    p = argparse.ArgumentParser()
    p.add_argument("--embedding-name", type=resolve_embedding_name, nargs="+", choices=available_embeddings())
    assert p.parse_args(["--embedding-name", OLD, "seamless"]).embedding_name == [NEW, "seamless"]


def test_tile_index_branches_on_the_resolved_name(tmp_path):
    from datasets.tiles import build_tile_index

    # an empty dir fails inside the cambridge branch (asks for tiff_all), not as "no pattern"
    for name in (OLD, NEW):
        with pytest.raises((FileNotFoundError, ValueError)) as e:
            build_tile_index(tmp_path, name, year="2017")
        assert "filename-pattern" not in str(e.value)
