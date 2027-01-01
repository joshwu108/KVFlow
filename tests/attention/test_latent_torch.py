"""Tests for the PyTorch latent attention against the NumPy reference."""

import numpy as np
import pytest
import torch

from kvflow.attention.latent import (
    HeadBasis,
    dense_attention,
    latent_attention,
    latent_scores,
)
from kvflow.attention.latent_torch import (
    LayerBasis,
    dense_attention_torch,
    latent_attention_torch,
    latent_scores_torch,
)

BATCH = 2
KV_HEADS = 2
GROUP = 3
QUERY_HEADS = KV_HEADS * GROUP
HEAD_DIM = 16
TOKENS = 40
THETA = 100.0
# Rotation angles are evaluated in single precision on the torch side.
TOLERANCE = 2e-4


def _fit_basis(vectors: np.ndarray, rank: int) -> HeadBasis:
    flat = vectors.reshape(-1, vectors.shape[-1])
    mean = flat.mean(axis=0)
    _, _, components = np.linalg.svd(flat - mean, full_matrices=False)
    return HeadBasis(components=components[:rank], mean=mean)


def _cache(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    offset = rng.standard_normal((KV_HEADS, 1, HEAD_DIM)) * 3.0
    return {
        "queries": rng.standard_normal((BATCH, QUERY_HEADS, HEAD_DIM)),
        "keys": rng.standard_normal((BATCH, KV_HEADS, TOKENS, HEAD_DIM)) + offset,
        "values": rng.standard_normal((BATCH, KV_HEADS, TOKENS, HEAD_DIM)) + 1.0,
        "key_positions": np.arange(5, 5 + TOKENS),
        "query_position": 5 + TOKENS,
    }


def _head_bases(vectors: np.ndarray, ranks: list[int]) -> list[HeadBasis]:
    return [_fit_basis(vectors[:, head], rank) for head, rank in enumerate(ranks)]


def _tensor(array: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(array, dtype=dtype)


def _torch_output(
    cache: dict, key_bases, value_bases, dtype=torch.float32
) -> torch.Tensor:
    key_basis = LayerBasis.from_head_bases(key_bases)
    value_basis = LayerBasis.from_head_bases(value_bases)
    return latent_attention_torch(
        _tensor(cache["queries"], dtype),
        key_basis.project(_tensor(cache["keys"])).to(dtype),
        value_basis.project(_tensor(cache["values"])).to(dtype),
        key_basis,
        value_basis,
        torch.tensor(cache["key_positions"]),
        cache["query_position"],
        theta=THETA,
    )


def _reference_output(cache: dict, key_bases, value_bases) -> np.ndarray:
    """Run the NumPy reference one batch entry and key/value head at a time."""
    output = np.zeros((BATCH, QUERY_HEADS, HEAD_DIM))
    for batch in range(BATCH):
        for head in range(KV_HEADS):
            readers = slice(head * GROUP, (head + 1) * GROUP)
            output[batch, readers] = latent_attention(
                cache["queries"][batch, readers],
                key_bases[head].project(cache["keys"][batch, head]),
                value_bases[head].project(cache["values"][batch, head]),
                key_bases[head],
                value_bases[head],
                cache["key_positions"],
                cache["query_position"],
                theta=THETA,
            )
    return output


def test_layer_basis_stacks_head_bases_and_round_trips():
    cache = _cache()
    bases = _head_bases(cache["keys"], [HEAD_DIM, HEAD_DIM])
    layer_basis = LayerBasis.from_head_bases(bases)
    keys = _tensor(cache["keys"])

    latents = layer_basis.project(keys)

    assert (layer_basis.kv_heads, layer_basis.rank, layer_basis.head_dim) == (2, 16, 16)
    assert latents.shape == (BATCH, KV_HEADS, TOKENS, HEAD_DIM)
    torch.testing.assert_close(
        layer_basis.reconstruct(latents), keys, atol=1e-4, rtol=0
    )


def test_layer_basis_matches_each_head_basis():
    cache = _cache()
    bases = _head_bases(cache["keys"], [6, 6])
    layer_basis = LayerBasis.from_head_bases(bases)

    latents = layer_basis.project(_tensor(cache["keys"]))

    for head, basis in enumerate(bases):
        expected = basis.project(cache["keys"][:, head])
        np.testing.assert_allclose(latents[:, head].numpy(), expected, atol=1e-4)


def test_latent_attention_matches_the_numpy_reference():
    cache = _cache()
    key_bases = _head_bases(cache["keys"], [8, 8])
    value_bases = _head_bases(cache["values"], [10, 10])

    output = _torch_output(cache, key_bases, value_bases)

    assert output.shape == (BATCH, QUERY_HEADS, HEAD_DIM)
    assert output.dtype == torch.float32
    np.testing.assert_allclose(
        output.numpy(), _reference_output(cache, key_bases, value_bases), atol=TOLERANCE
    )


def test_latent_scores_match_the_numpy_reference():
    cache = _cache()
    key_bases = _head_bases(cache["keys"], [8, 8])
    key_basis = LayerBasis.from_head_bases(key_bases)

    scores = latent_scores_torch(
        _tensor(cache["queries"]),
        key_basis.project(_tensor(cache["keys"])),
        key_basis,
        torch.tensor(cache["key_positions"]),
        cache["query_position"],
        theta=THETA,
    )

    assert scores.shape == (BATCH, QUERY_HEADS, TOKENS)
    for head in range(KV_HEADS):
        readers = slice(head * GROUP, (head + 1) * GROUP)
        expected = latent_scores(
            cache["queries"][1, readers],
            key_bases[head].project(cache["keys"][1, head]),
            key_bases[head],
            cache["key_positions"],
            cache["query_position"],
            theta=THETA,
        )
        np.testing.assert_allclose(scores[1, readers].numpy(), expected, atol=TOLERANCE)


def test_dense_attention_matches_the_numpy_reference():
    cache = _cache()

    output = dense_attention_torch(
        _tensor(cache["queries"]),
        _tensor(cache["keys"]),
        _tensor(cache["values"]),
        torch.tensor(cache["key_positions"]),
        cache["query_position"],
        theta=THETA,
    )

    for head in range(KV_HEADS):
        readers = slice(head * GROUP, (head + 1) * GROUP)
        expected = dense_attention(
            cache["queries"][0, readers],
            cache["keys"][0, head],
            cache["values"][0, head],
            cache["key_positions"],
            cache["query_position"],
            theta=THETA,
        )
        np.testing.assert_allclose(output[0, readers].numpy(), expected, atol=TOLERANCE)


def test_full_rank_latent_attention_matches_dense_attention():
    cache = _cache()
    key_bases = _head_bases(cache["keys"], [HEAD_DIM, HEAD_DIM])
    value_bases = _head_bases(cache["values"], [HEAD_DIM, HEAD_DIM])

    output = _torch_output(cache, key_bases, value_bases)

    expected = dense_attention_torch(
        _tensor(cache["queries"]),
        _tensor(cache["keys"]),
        _tensor(cache["values"]),
        torch.tensor(cache["key_positions"]),
        cache["query_position"],
        theta=THETA,
    )
    torch.testing.assert_close(output, expected, atol=TOLERANCE, rtol=0)


def test_heads_with_different_ranks_are_padded_to_a_common_width():
    cache = _cache()
    key_bases = _head_bases(cache["keys"], [4, 9])
    value_bases = _head_bases(cache["values"], [12, 5])
    key_basis = LayerBasis.from_head_bases(key_bases)

    output = _torch_output(cache, key_bases, value_bases)

    assert key_basis.rank == 9
    padded_latents = key_basis.project(_tensor(cache["keys"]))
    assert torch.count_nonzero(padded_latents[:, 0, :, 4:]) == 0
    np.testing.assert_allclose(
        output.numpy(), _reference_output(cache, key_bases, value_bases), atol=TOLERANCE
    )


def test_half_precision_cache_stays_close_to_single_precision():
    cache = _cache()
    key_bases = _head_bases(cache["keys"], [8, 8])
    value_bases = _head_bases(cache["values"], [8, 8])

    half = _torch_output(cache, key_bases, value_bases, dtype=torch.float16)

    single = _torch_output(cache, key_bases, value_bases)
    assert half.dtype == torch.float16
    torch.testing.assert_close(half.float(), single, atol=2e-2, rtol=0)


def _accelerator() -> torch.device | None:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return None


@pytest.mark.skipif(_accelerator() is None, reason="needs a CUDA or Apple GPU")
def test_accelerator_result_matches_cpu():
    cache = _cache()
    key_bases = _head_bases(cache["keys"], [8, 8])
    value_bases = _head_bases(cache["values"], [8, 8])
    device = _accelerator()
    key_basis = LayerBasis.from_head_bases(key_bases, device=device)
    value_basis = LayerBasis.from_head_bases(value_bases, device=device)

    output = latent_attention_torch(
        _tensor(cache["queries"]).to(device),
        key_basis.project(_tensor(cache["keys"]).to(device)),
        value_basis.project(_tensor(cache["values"]).to(device)),
        key_basis,
        value_basis,
        torch.tensor(cache["key_positions"], device=device),
        cache["query_position"],
        theta=THETA,
    )

    assert output.device.type == device.type
    expected = _torch_output(cache, key_bases, value_bases)
    torch.testing.assert_close(output.cpu(), expected, atol=TOLERANCE, rtol=0)


def test_from_head_bases_rejects_bad_input():
    bases = _head_bases(_cache()["keys"], [4, 4])
    other_width = HeadBasis(np.eye(8), np.zeros(8))

    with pytest.raises(ValueError, match="at least one"):
        LayerBasis.from_head_bases([])
    with pytest.raises(ValueError, match="head_dim"):
        LayerBasis.from_head_bases([bases[0], other_width])


@pytest.mark.parametrize(
    ("components_shape", "mean_shape"),
    [((2, 4), (2, 16)), ((2, 4, 16), (3, 16)), ((2, 4, 16), (2, 8))],
)
def test_layer_basis_rejects_inconsistent_shapes(components_shape, mean_shape):
    with pytest.raises(ValueError):
        LayerBasis(
            components=torch.zeros(components_shape), mean=torch.zeros(mean_shape)
        )


def test_layer_basis_rejects_tensors_of_the_wrong_shape():
    layer_basis = LayerBasis.from_head_bases(_head_bases(_cache()["keys"], [4, 4]))

    with pytest.raises(ValueError, match="head_dim"):
        layer_basis.project(torch.zeros(1, KV_HEADS, TOKENS, HEAD_DIM + 2))
    with pytest.raises(ValueError, match="rank"):
        layer_basis.reconstruct(torch.zeros(1, KV_HEADS, TOKENS, 5))
    with pytest.raises(ValueError, match="key/value heads"):
        layer_basis.project(torch.zeros(1, KV_HEADS + 1, TOKENS, HEAD_DIM))


def test_attention_rejects_inconsistent_inputs():
    cache = _cache()
    key_basis = LayerBasis.from_head_bases(_head_bases(cache["keys"], [8, 8]))
    value_basis = LayerBasis.from_head_bases(_head_bases(cache["values"], [8, 8]))
    queries = _tensor(cache["queries"])
    key_latents = key_basis.project(_tensor(cache["keys"]))
    value_latents = value_basis.project(_tensor(cache["values"]))
    positions = torch.tensor(cache["key_positions"])

    with pytest.raises(ValueError, match="multiple"):
        latent_scores_torch(queries[:, :5], key_latents, key_basis, positions, 99)
    with pytest.raises(ValueError, match="queries"):
        latent_scores_torch(queries[0], key_latents, key_basis, positions, 99)
    with pytest.raises(ValueError, match="positions"):
        latent_scores_torch(queries, key_latents, key_basis, positions[:-1], 99)
    with pytest.raises(ValueError, match="at least one"):
        latent_scores_torch(
            queries, key_latents[:, :, :0], key_basis, positions[:0], 99
        )
    with pytest.raises(ValueError, match="batch"):
        latent_scores_torch(queries[:1], key_latents, key_basis, positions, 99)
    with pytest.raises(ValueError, match="values"):
        latent_attention_torch(
            queries,
            key_latents,
            value_latents[:, :, :-1],
            key_basis,
            value_basis,
            positions,
            99,
        )
