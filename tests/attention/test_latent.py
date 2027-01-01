"""Tests for the reference attention over a low-rank key/value cache."""

import numpy as np
import pytest
import torch

from kvflow.attention.latent import (
    HeadBasis,
    dense_attention,
    latent_attention,
    latent_scores,
)
from kvflow.attention.rope import rotate_keys_torch

HEAD_DIM = 16
TOKENS = 40
THETA = 100.0


def _fit_basis(vectors: np.ndarray, rank: int) -> HeadBasis:
    mean = vectors.mean(axis=0)
    _, _, components = np.linalg.svd(vectors - mean, full_matrices=False)
    return HeadBasis(components=components[:rank], mean=mean)


def _cache(seed: int = 0, num_queries: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    offset = rng.standard_normal(HEAD_DIM) * 3.0
    return {
        "queries": rng.standard_normal((num_queries, HEAD_DIM)),
        "keys": rng.standard_normal((TOKENS, HEAD_DIM)) + offset,
        "values": rng.standard_normal((TOKENS, HEAD_DIM)) + 1.0,
        "key_positions": np.arange(5, 5 + TOKENS),
        "query_position": 5 + TOKENS,
    }


def _latent_output(
    cache: dict, key_basis: HeadBasis, value_basis: HeadBasis
) -> np.ndarray:
    return latent_attention(
        cache["queries"],
        key_basis.project(cache["keys"]),
        value_basis.project(cache["values"]),
        key_basis,
        value_basis,
        cache["key_positions"],
        cache["query_position"],
        theta=THETA,
    )


def _dense_output(cache: dict, keys: np.ndarray, values: np.ndarray) -> np.ndarray:
    return dense_attention(
        cache["queries"],
        keys,
        values,
        cache["key_positions"],
        cache["query_position"],
        theta=THETA,
    )


def test_dense_attention_matches_the_torch_attention_primitive():
    cache = _cache()
    keys = torch.tensor(cache["keys"])
    queries = torch.tensor(cache["queries"])
    query_positions = torch.full((queries.shape[0],), cache["query_position"])
    rotated_keys = rotate_keys_torch(keys, torch.tensor(cache["key_positions"]), THETA)
    rotated_queries = rotate_keys_torch(queries, query_positions, THETA)

    expected = torch.nn.functional.scaled_dot_product_attention(
        rotated_queries, rotated_keys, torch.tensor(cache["values"])
    )

    output = _dense_output(cache, cache["keys"], cache["values"])
    np.testing.assert_allclose(output, expected.numpy(), atol=1e-5)


def test_projection_round_trips_at_full_rank():
    vectors = _cache()["keys"]
    basis = _fit_basis(vectors, rank=HEAD_DIM)

    latents = basis.project(vectors)

    assert latents.shape == (TOKENS, HEAD_DIM)
    np.testing.assert_allclose(basis.reconstruct(latents), vectors, atol=1e-10)


def test_projection_shortens_vectors_to_the_rank():
    vectors = _cache()["keys"]
    basis = _fit_basis(vectors, rank=5)

    assert basis.rank == 5
    assert basis.head_dim == HEAD_DIM
    assert basis.project(vectors).shape == (TOKENS, 5)


def test_full_rank_latent_attention_matches_dense_attention():
    cache = _cache()
    key_basis = _fit_basis(cache["keys"], rank=HEAD_DIM)
    value_basis = _fit_basis(cache["values"], rank=HEAD_DIM)

    output = _latent_output(cache, key_basis, value_basis)

    expected = _dense_output(cache, cache["keys"], cache["values"])
    assert output.shape == (3, HEAD_DIM)
    np.testing.assert_allclose(output, expected, atol=1e-9)


@pytest.mark.parametrize(("key_rank", "value_rank"), [(8, 8), (4, 12), (12, 2)])
def test_reduced_rank_matches_dense_attention_on_the_projected_cache(
    key_rank, value_rank
):
    cache = _cache()
    key_basis = _fit_basis(cache["keys"], rank=key_rank)
    value_basis = _fit_basis(cache["values"], rank=value_rank)

    output = _latent_output(cache, key_basis, value_basis)

    projected_keys = key_basis.reconstruct(key_basis.project(cache["keys"]))
    projected_values = value_basis.reconstruct(value_basis.project(cache["values"]))
    expected = _dense_output(cache, projected_keys, projected_values)
    np.testing.assert_allclose(output, expected, atol=1e-9)
    assert not np.allclose(output, _dense_output(cache, cache["keys"], cache["values"]))


def test_latent_scores_match_rotated_dot_products_at_full_rank():
    cache = _cache(num_queries=1)
    key_basis = _fit_basis(cache["keys"], rank=HEAD_DIM)
    one_hot_values = np.eye(TOKENS, HEAD_DIM)

    scores = latent_scores(
        cache["queries"],
        key_basis.project(cache["keys"]),
        key_basis,
        cache["key_positions"],
        cache["query_position"],
        theta=THETA,
    )

    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    expected = _dense_output(cache, cache["keys"], one_hot_values)
    assert scores.shape == (1, TOKENS)
    np.testing.assert_allclose((weights @ one_hot_values), expected, atol=1e-9)


def test_output_depends_only_on_relative_position():
    cache = _cache()
    key_basis = _fit_basis(cache["keys"], rank=8)
    value_basis = _fit_basis(cache["values"], rank=8)
    shifted = {
        **cache,
        "key_positions": cache["key_positions"] + 1000,
        "query_position": cache["query_position"] + 1000,
    }

    np.testing.assert_allclose(
        _latent_output(shifted, key_basis, value_basis),
        _latent_output(cache, key_basis, value_basis),
        atol=1e-8,
    )


def test_moving_the_query_changes_the_output():
    cache = _cache()
    key_basis = _fit_basis(cache["keys"], rank=8)
    value_basis = _fit_basis(cache["values"], rank=8)
    moved = {**cache, "query_position": cache["query_position"] + 7}

    assert not np.allclose(
        _latent_output(moved, key_basis, value_basis),
        _latent_output(cache, key_basis, value_basis),
    )


def test_each_query_is_answered_independently():
    cache = _cache(num_queries=4)
    key_basis = _fit_basis(cache["keys"], rank=8)
    value_basis = _fit_basis(cache["values"], rank=8)

    together = _latent_output(cache, key_basis, value_basis)

    for index in range(4):
        alone = _latent_output(
            {**cache, "queries": cache["queries"][index : index + 1]},
            key_basis,
            value_basis,
        )
        np.testing.assert_allclose(together[index], alone[0], atol=1e-12)


def test_zero_query_returns_the_average_value():
    cache = _cache(num_queries=1)
    cache["queries"] = np.zeros((1, HEAD_DIM))
    key_basis = _fit_basis(cache["keys"], rank=8)
    value_basis = _fit_basis(cache["values"], rank=HEAD_DIM)

    output = _latent_output(cache, key_basis, value_basis)

    np.testing.assert_allclose(output[0], cache["values"].mean(axis=0), atol=1e-10)


def test_key_mean_is_restored_before_rotation():
    cache = _cache(num_queries=1)
    key_basis = _fit_basis(cache["keys"], rank=4)
    mean_only_keys = np.tile(key_basis.mean, (TOKENS, 1))

    scores = latent_scores(
        cache["queries"],
        np.zeros((TOKENS, 4)),
        key_basis,
        cache["key_positions"],
        cache["query_position"],
        theta=THETA,
    )

    rotated_back = latent_scores(
        cache["queries"],
        HeadBasis(np.eye(HEAD_DIM), np.zeros(HEAD_DIM)).project(mean_only_keys),
        HeadBasis(np.eye(HEAD_DIM), np.zeros(HEAD_DIM)),
        cache["key_positions"],
        cache["query_position"],
        theta=THETA,
    )
    np.testing.assert_allclose(scores, rotated_back, atol=1e-10)
    assert np.ptp(scores) > 1e-3


def test_very_large_scores_stay_finite_and_pick_the_best_token():
    cache = _cache(num_queries=1)
    cache["queries"] = cache["queries"] * 1e5
    key_basis = _fit_basis(cache["keys"], rank=HEAD_DIM)
    value_basis = _fit_basis(cache["values"], rank=HEAD_DIM)

    scores = latent_scores(
        cache["queries"],
        key_basis.project(cache["keys"]),
        key_basis,
        cache["key_positions"],
        cache["query_position"],
        theta=THETA,
    )
    output = _latent_output(cache, key_basis, value_basis)

    assert np.all(np.isfinite(output))
    np.testing.assert_allclose(
        output[0], cache["values"][scores[0].argmax()], atol=1e-8
    )


def test_half_precision_inputs_are_computed_in_double_precision():
    cache = _cache()
    key_basis = _fit_basis(cache["keys"], rank=8)
    value_basis = _fit_basis(cache["values"], rank=8)
    key_latents = key_basis.project(cache["keys"]).astype(np.float16)
    value_latents = value_basis.project(cache["values"]).astype(np.float16)

    output = latent_attention(
        cache["queries"].astype(np.float16),
        key_latents,
        value_latents,
        key_basis,
        value_basis,
        cache["key_positions"],
        cache["query_position"],
        theta=THETA,
    )

    assert output.dtype == np.float64
    assert np.all(np.isfinite(output))


@pytest.mark.parametrize(
    ("components", "mean"),
    [
        (np.zeros((4, HEAD_DIM, 1)), np.zeros(HEAD_DIM)),
        (np.zeros((4, HEAD_DIM)), np.zeros(HEAD_DIM + 1)),
        (np.zeros((4, HEAD_DIM)), np.zeros((1, HEAD_DIM))),
        (np.zeros((HEAD_DIM + 1, HEAD_DIM)), np.zeros(HEAD_DIM)),
    ],
)
def test_basis_rejects_inconsistent_shapes(components, mean):
    with pytest.raises(ValueError):
        HeadBasis(components=components, mean=mean)


def test_basis_rejects_vectors_of_the_wrong_width():
    basis = _fit_basis(_cache()["keys"], rank=4)

    with pytest.raises(ValueError, match="head_dim"):
        basis.project(np.zeros((3, HEAD_DIM + 2)))
    with pytest.raises(ValueError, match="rank"):
        basis.reconstruct(np.zeros((3, 5)))


def test_attention_rejects_mismatched_token_counts():
    cache = _cache()
    key_basis = _fit_basis(cache["keys"], rank=8)
    value_basis = _fit_basis(cache["values"], rank=8)
    key_latents = key_basis.project(cache["keys"])
    value_latents = value_basis.project(cache["values"])

    with pytest.raises(ValueError, match="positions"):
        latent_scores(
            cache["queries"], key_latents, key_basis, cache["key_positions"][:-1], 99
        )
    with pytest.raises(ValueError, match="values"):
        latent_attention(
            cache["queries"],
            key_latents,
            value_latents[:-1],
            key_basis,
            value_basis,
            cache["key_positions"],
            99,
        )


def test_attention_rejects_an_empty_cache_and_malformed_queries():
    cache = _cache()
    key_basis = _fit_basis(cache["keys"], rank=8)

    with pytest.raises(ValueError, match="at least one"):
        latent_scores(cache["queries"], np.zeros((0, 8)), key_basis, np.arange(0), 3)
    with pytest.raises(ValueError, match="queries"):
        latent_scores(
            cache["queries"][0],
            key_basis.project(cache["keys"]),
            key_basis,
            cache["key_positions"],
            99,
        )
