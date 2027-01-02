"""Tests for fitting, truncating and storing per-head bases."""

import numpy as np
import pytest

from kvflow.calibration.head_basis import (
    DEFAULT_KEY_RANK,
    DEFAULT_VALUE_RANK,
    HeadBases,
    HeadLayout,
    fit_head_bases,
    fit_head_basis,
)

LAYOUT = HeadLayout(num_layers=3, kv_heads=2, head_dim=8)
TOKENS = 500


def _caches(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Rows whose heads have different scales per direction and a non-zero mean."""
    rng = np.random.default_rng(seed)
    scales = np.linspace(3.0, 0.1, LAYOUT.head_dim)
    out = []
    for _ in range(2):
        mix = rng.normal(size=(LAYOUT.num_slots, LAYOUT.head_dim, LAYOUT.head_dim))
        noise = rng.normal(size=(TOKENS, LAYOUT.num_slots, LAYOUT.head_dim)) * scales
        rows = np.einsum("tsi,sij->tsj", noise, mix) + rng.normal(
            size=(LAYOUT.num_slots, LAYOUT.head_dim)
        )
        out.append(rows.reshape(TOKENS, LAYOUT.num_features))
    return out[0], out[1]


def _slot(rows: np.ndarray, layer: int, head: int) -> np.ndarray:
    start = (layer * LAYOUT.kv_heads + head) * LAYOUT.head_dim
    return rows[:, start : start + LAYOUT.head_dim]


def test_rows_of_every_basis_are_orthonormal():
    bases = fit_head_bases(*_caches(), LAYOUT)

    for components in (bases.key_components, bases.value_components):
        gram = components @ components.transpose(0, 1, 3, 2)
        np.testing.assert_allclose(
            gram, np.broadcast_to(np.eye(LAYOUT.head_dim), gram.shape), atol=1e-12
        )


def test_full_rank_round_trip_is_exact():
    keys, values = _caches()
    bases = fit_head_bases(keys, values, LAYOUT)

    for kind, rows in (("key", keys), ("value", values)):
        for layer in range(LAYOUT.num_layers):
            for head in range(LAYOUT.kv_heads):
                basis = bases.head(kind, layer, head)
                vectors = _slot(rows, layer, head)
                restored = basis.reconstruct(basis.project(vectors))
                np.testing.assert_allclose(restored, vectors, atol=1e-10)


def test_matches_a_direct_decomposition_of_each_head():
    keys, values = _caches()
    bases = fit_head_bases(keys, values, LAYOUT, chunk_rows=64)

    vectors = _slot(values, 2, 1)
    centred = vectors - vectors.mean(axis=0)
    _, singular, directions = np.linalg.svd(centred, full_matrices=False)
    basis = bases.head("value", 2, 1)

    np.testing.assert_allclose(basis.mean, vectors.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(
        bases.value_variance[2, 1], singular**2 / (TOKENS - 1), rtol=1e-8
    )
    # Directions agree up to sign.
    np.testing.assert_allclose(
        np.abs(np.sum(basis.components * directions, axis=1)), 1.0, atol=1e-8
    )


def test_chunk_size_does_not_change_the_fit():
    keys, values = _caches()

    small = fit_head_bases(keys, values, LAYOUT, chunk_rows=7)
    large = fit_head_bases(keys, values, LAYOUT, chunk_rows=10_000)

    np.testing.assert_allclose(small.key_components, large.key_components, atol=1e-8)
    np.testing.assert_allclose(small.value_mean, large.value_mean, atol=1e-12)


def test_single_head_fit_agrees_with_the_whole_model_fit():
    keys, values = _caches()
    bases = fit_head_bases(keys, values, LAYOUT)

    single = fit_head_basis(_slot(keys, 1, 0), rank=3)

    np.testing.assert_allclose(
        single.components, bases.key_components[1, 0, :3], atol=1e-8
    )
    assert single.rank == 3


def test_strongest_directions_come_first_and_truncation_keeps_them():
    bases = fit_head_bases(*_caches(), LAYOUT)

    short = bases.truncated(key_rank=3, value_rank=5)

    assert np.all(np.diff(bases.key_variance, axis=-1) <= 1e-12)
    assert (short.key_rank, short.value_rank) == (3, 5)
    np.testing.assert_array_equal(short.key_components, bases.key_components[:, :, :3])
    assert np.all(short.kept_energy("key") < 1.0)
    assert np.all(short.kept_energy("value") > short.kept_energy("key") - 1.0)
    np.testing.assert_allclose(bases.kept_energy("value"), 1.0)


def test_truncation_error_equals_the_dropped_variance():
    keys, values = _caches()
    bases = fit_head_bases(keys, values, LAYOUT).truncated(key_rank=4, value_rank=4)

    vectors = _slot(keys, 0, 1)
    basis = bases.head("key", 0, 1)
    error = np.sum((basis.reconstruct(basis.project(vectors)) - vectors) ** 2)
    centred = np.sum((vectors - vectors.mean(axis=0)) ** 2)

    np.testing.assert_allclose(
        error / centred, 1.0 - bases.kept_energy("key")[0, 1], rtol=1e-8
    )


def test_default_ranks_are_the_documented_ones():
    layout = HeadLayout(num_layers=1, kv_heads=1, head_dim=128)
    rng = np.random.default_rng(1)
    rows = rng.normal(size=(300, 128))

    short = fit_head_bases(rows, rows, layout).truncated()

    assert (short.key_rank, short.value_rank) == (DEFAULT_KEY_RANK, DEFAULT_VALUE_RANK)
    assert (DEFAULT_KEY_RANK, DEFAULT_VALUE_RANK) == (64, 96)


def test_save_and_load_round_trip(tmp_path):
    bases = fit_head_bases(*_caches(), LAYOUT).truncated(key_rank=5, value_rank=6)

    bases.save(tmp_path / "nested" / "bases.npz")
    loaded = HeadBases.load(tmp_path / "nested" / "bases.npz")

    for name in ("key_components", "key_mean", "value_components", "value_variance"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(bases, name))
    assert loaded.layout == LAYOUT


def test_half_precision_memory_mapped_rows_are_accepted(tmp_path):
    keys, values = _caches()
    path = tmp_path / "keys.npy"
    np.save(path, keys.astype(np.float16))
    mapped = np.load(path, mmap_mode="r")

    bases = fit_head_bases(mapped, values.astype(np.float16), LAYOUT, chunk_rows=100)

    assert bases.key_components.dtype == np.float64
    assert bases.layout == LAYOUT


def test_rejects_bad_inputs():
    keys, values = _caches()
    bases = fit_head_bases(keys, values, LAYOUT)
    with pytest.raises(ValueError, match="must be"):
        fit_head_bases(keys[:, :-1], values, LAYOUT)
    with pytest.raises(ValueError, match="at least two"):
        fit_head_bases(keys[:1], values[:1], LAYOUT)
    with pytest.raises(ValueError, match="at least two"):
        fit_head_basis(keys[:1, :8])
    with pytest.raises(ValueError, match="rank must be"):
        fit_head_basis(keys[:, :8], rank=9)
    with pytest.raises(ValueError, match="key rank"):
        bases.truncated(key_rank=0, value_rank=4)
    with pytest.raises(ValueError, match="value rank"):
        bases.truncated(key_rank=4, value_rank=99)
    with pytest.raises(ValueError, match="kind"):
        bases.head("query", 0, 0)
    with pytest.raises(ValueError, match="same heads"):
        HeadBases(
            bases.key_components[:2],
            bases.key_mean[:2],
            bases.key_variance[:2],
            bases.value_components,
            bases.value_mean,
            bases.value_variance,
        )
    with pytest.raises(ValueError, match="components must be"):
        HeadBases(
            bases.key_components[0],
            bases.key_mean,
            bases.key_variance,
            bases.value_components,
            bases.value_mean,
            bases.value_variance,
        )
    with pytest.raises(ValueError, match="mean must have shape"):
        HeadBases(
            bases.key_components,
            bases.key_mean[..., :4],
            bases.key_variance,
            bases.value_components,
            bases.value_mean,
            bases.value_variance,
        )
