"""Tests for saving and loading calibrated codecs."""

import numpy as np
import pytest

from kvflow.calibration.bit_allocation import BitAllocationConfig, allocate_bits
from kvflow.calibration.pca import PCABasisIdentifier, PCAConfig, project_onto_basis
from kvflow.codecs.kv_cache import CacheLayout
from kvflow.codecs.store import (
    build_cache_codec,
    load_calibration,
    ratio_label,
    save_calibration,
)

LAYOUT = CacheLayout(num_layers=2, num_kv_heads=1, head_dim=8)


def _calibration():
    rng = np.random.default_rng(0)
    keys = (rng.standard_normal((200, 16)) * np.linspace(5, 0.1, 16)).astype(np.float32)
    values = keys[:, ::-1].copy()
    bases = PCABasisIdentifier(PCAConfig(rank=16, backend="covariance")).fit(
        keys, values
    )
    config = BitAllocationConfig(group_sizes=(1, 4), max_rows=None)
    allocations = {
        ratio_label(ratio): {
            "key": allocate_bits(
                project_onto_basis(keys, bases.key), int(16 * 16 / ratio), config
            ),
            "value": allocate_bits(
                project_onto_basis(values, bases.value), int(16 * 16 / ratio), config
            ),
        }
        for ratio in (2, 4)
    }
    return bases, allocations


def test_ratio_label_is_compact():
    assert ratio_label(16) == "16"
    assert ratio_label(16.0) == "16"
    assert ratio_label(2.5) == "2.5"


def test_calibration_roundtrips_through_disk(tmp_path):
    bases, allocations = _calibration()

    save_calibration(tmp_path / "codec", bases, allocations)
    loaded_bases, loaded_allocations = load_calibration(tmp_path / "codec")

    assert loaded_allocations == allocations
    np.testing.assert_array_equal(loaded_bases.key.Vt, bases.key.Vt)
    np.testing.assert_array_equal(loaded_bases.value.mean, bases.value.mean)


def test_cache_codec_is_built_for_a_calibrated_ratio():
    bases, allocations = _calibration()

    codec = build_cache_codec(bases, allocations, 4, LAYOUT, sliding_window=8)

    assert codec.sliding_window == 8
    assert codec.key_codec.allocation == allocations["4"]["key"]
    assert codec.value_codec.allocation == allocations["4"]["value"]


def test_uncalibrated_ratio_is_reported_with_the_available_ones():
    bases, allocations = _calibration()

    with pytest.raises(KeyError, match="available"):
        build_cache_codec(bases, allocations, 64, LAYOUT)
