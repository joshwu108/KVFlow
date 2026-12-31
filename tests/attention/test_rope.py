"""Tests for rotary position embedding of keys."""

import numpy as np
import pytest
import torch

from kvflow.attention.rope import rope_angles, rotate_keys, rotate_keys_torch


def _keys(seed: int = 0, shape=(3, 2, 10, 8)) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_angles_follow_the_inverse_frequency_schedule():
    angles = rope_angles(np.array([0, 1, 5]), head_dim=4, theta=100.0)

    np.testing.assert_allclose(angles[0], 0.0)
    np.testing.assert_allclose(angles[1], [1.0, 0.1, 1.0, 0.1])
    np.testing.assert_allclose(angles[2], [5.0, 0.5, 5.0, 0.5])


def test_position_zero_is_left_unchanged():
    keys = _keys(shape=(1, 8))

    np.testing.assert_allclose(rotate_keys(keys, np.array([0])), keys)


def test_rotation_preserves_norms_and_pairs_first_and_second_half():
    keys = np.zeros((1, 4), dtype=np.float32)
    keys[0, 0] = 1.0

    rotated = rotate_keys(keys, np.array([1]), theta=100.0)

    np.testing.assert_allclose(rotated[0], [np.cos(1.0), 0, np.sin(1.0), 0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(rotated), 1.0, rtol=1e-6)


def test_inverse_undoes_rotation():
    keys = _keys()
    positions = np.arange(100, 110)

    rotated = rotate_keys(keys, positions)
    restored = rotate_keys(rotated, positions, inverse=True)

    assert not np.allclose(rotated, keys, atol=1e-3)
    np.testing.assert_allclose(restored, keys, atol=1e-5)


def test_torch_matches_numpy_reference_in_both_directions():
    keys = _keys(seed=1)
    positions = np.arange(4000, 4010)

    for inverse in (False, True):
        expected = rotate_keys(keys, positions, inverse=inverse)
        actual = rotate_keys_torch(
            torch.from_numpy(keys), torch.from_numpy(positions), inverse=inverse
        )
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-4)


def test_torch_keeps_half_precision_dtype():
    keys = torch.from_numpy(_keys()).to(torch.float16)

    rotated = rotate_keys_torch(keys, torch.arange(10))

    assert rotated.dtype == torch.float16


def test_matches_the_rotation_used_by_a_transformers_model():
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    keys = torch.from_numpy(_keys(seed=2, shape=(1, 2, 6, 8)))
    positions = torch.arange(3, 9)
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, 8, 2).float() / 8))
    angles = positions[:, None].float() * inv_freq[None, :]
    emb = torch.cat([angles, angles], dim=-1)[None]

    _, expected = apply_rotary_pos_emb(keys, keys, emb.cos(), emb.sin())

    np.testing.assert_allclose(
        rotate_keys_torch(keys, positions).numpy(), expected.numpy(), atol=1e-6
    )


def test_mismatched_positions_and_odd_head_dim_are_rejected():
    with pytest.raises(ValueError, match="positions"):
        rotate_keys(_keys(), np.arange(3))
    with pytest.raises(ValueError, match="positions"):
        rotate_keys_torch(torch.zeros(2, 5, 8), torch.arange(3))
    with pytest.raises(ValueError, match="even"):
        rope_angles(np.arange(3), head_dim=5)
    with pytest.raises(ValueError, match="even"):
        rotate_keys_torch(torch.zeros(2, 3, 5), torch.arange(3))
