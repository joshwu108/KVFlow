"""Tests for splitting a softmax-weighted sum into mergeable partial results."""

import itertools

import numpy as np
import pytest
import torch

from kvflow.attention.latent import HeadBasis
from kvflow.attention.latent_torch import (
    LayerBasis,
    dense_attention_torch,
    latent_attention_torch,
)
from kvflow.attention.partials import (
    Partials,
    dense_partials,
    expand_partials,
    merge_partials_torch,
)

BATCH, KV_HEADS, GROUP, HEAD_DIM, TOKENS, RANK = 2, 2, 3, 16, 40, 6
THETA = 100.0


def _cache() -> dict:
    generator = torch.Generator().manual_seed(0)
    shape = (BATCH, KV_HEADS, TOKENS, HEAD_DIM)
    return {
        "queries": torch.randn(BATCH, KV_HEADS * GROUP, HEAD_DIM, generator=generator)
        * 3,
        "keys": torch.randn(shape, generator=generator),
        "values": torch.randn(shape, generator=generator),
        "positions": torch.arange(3, 3 + TOKENS),
    }


def _basis(vectors: torch.Tensor) -> LayerBasis:
    heads = []
    for head in range(KV_HEADS):
        flat = vectors[:, head].reshape(-1, HEAD_DIM).double().numpy()
        mean = flat.mean(axis=0)
        components = np.linalg.svd(flat - mean, full_matrices=False)[2][:RANK]
        heads.append(HeadBasis(components=components, mean=mean))
    return LayerBasis.from_head_bases(heads)


def _span(cache: dict, start: int, stop: int) -> Partials:
    return dense_partials(
        cache["queries"],
        cache["keys"][:, :, start:stop],
        cache["values"][:, :, start:stop],
        cache["positions"][start:stop],
        3 + TOKENS,
        THETA,
    )


@pytest.mark.parametrize("cuts", [[0, 40], [0, 1, 40], [0, 7, 19, 33, 40]])
def test_merging_spans_equals_attention_over_all_tokens(cuts):
    cache = _cache()
    expected = dense_attention_torch(
        cache["queries"],
        cache["keys"],
        cache["values"],
        cache["positions"],
        3 + TOKENS,
        THETA,
    )

    parts = [_span(cache, a, b) for a, b in itertools.pairwise(cuts)]
    merged = merge_partials_torch(parts)

    torch.testing.assert_close(merged, expected, atol=1e-5, rtol=0)


def test_a_span_with_much_lower_scores_does_not_overflow():
    cache = _cache()
    cache["keys"][:, :, :20] *= 40.0
    expected = dense_attention_torch(
        cache["queries"],
        cache["keys"],
        cache["values"],
        cache["positions"],
        3 + TOKENS,
        THETA,
    )

    merged = merge_partials_torch([_span(cache, 0, 20), _span(cache, 20, 40)])

    assert torch.isfinite(merged).all()
    torch.testing.assert_close(merged, expected, atol=1e-4, rtol=0)


def test_latent_and_uncompressed_spans_share_one_softmax():
    cache = _cache()
    key_basis, value_basis = _basis(cache["keys"]), _basis(cache["values"])
    keys = cache["keys"].clone()
    values = cache["values"].clone()
    middle = slice(4, 30)
    keys[:, :, middle] = key_basis.reconstruct(key_basis.project(keys[:, :, middle]))
    value_latents = value_basis.project(values[:, :, middle])
    values[:, :, middle] = value_basis.reconstruct(value_latents)
    expected = dense_attention_torch(
        cache["queries"], keys, values, cache["positions"], 3 + TOKENS, THETA
    )

    scored = _span({**cache, "keys": keys, "values": values}, 4, 30)
    # Project the full-width value sum back to latent space: the inverse of
    # what expand_partials does.
    latent_acc = scored.acc @ value_basis.components[:, None].transpose(-1, -2)
    latent_acc -= (
        scored.total[..., None]
        * (value_basis.mean[:, None, :] @ value_basis.components.transpose(-1, -2))[
            :, None
        ]
    )
    latent = Partials(scored.largest, scored.total, latent_acc)
    merged = merge_partials_torch(
        [_span(cache, 0, 4), expand_partials(latent, value_basis), _span(cache, 30, 40)]
    )

    torch.testing.assert_close(merged, expected, atol=1e-4, rtol=0)


def test_expanding_latent_sums_matches_latent_attention():
    cache = _cache()
    key_basis, value_basis = _basis(cache["keys"]), _basis(cache["values"])
    key_latents = key_basis.project(cache["keys"])
    value_latents = value_basis.project(cache["values"])
    expected = latent_attention_torch(
        cache["queries"], key_latents, value_latents, key_basis, value_basis,
        cache["positions"], 3 + TOKENS, THETA,
    )  # fmt: skip

    scored = dense_partials(
        cache["queries"], key_basis.reconstruct(key_latents), value_latents,
        cache["positions"], 3 + TOKENS, THETA,
    )  # fmt: skip
    merged = merge_partials_torch([expand_partials(scored, value_basis)])

    torch.testing.assert_close(merged, expected, atol=1e-5, rtol=0)


def test_rejects_empty_input_and_wrong_width():
    cache = _cache()
    with pytest.raises(ValueError, match="at least one"):
        merge_partials_torch([])
    with pytest.raises(ValueError, match="width"):
        expand_partials(_span(cache, 0, 4), _basis(cache["values"]))
