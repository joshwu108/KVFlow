"""Tests for the cache that keeps its ends full size and its middle latent."""

import numpy as np
import pytest
import torch

from kvflow.attention.latent import HeadBasis, latent_span, mixed_attention
from kvflow.attention.latent_cache import LatentCacheConfig, LatentLayerCache
from kvflow.attention.latent_torch import LayerBasis
from kvflow.attention.partials import (
    dense_partials,
    expand_partials,
    latent_partials,
    merge_partials_torch,
)

BATCH, KV_HEADS, GROUP, HEAD_DIM, TOKENS = 2, 2, 3, 16, 30
KEY_RANK, VALUE_RANK = 5, 9
THETA = 100.0


def _tokens(seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape = (BATCH, KV_HEADS, TOKENS, HEAD_DIM)
    return {
        "keys": torch.randn(shape, generator=generator, dtype=torch.float64) + 0.5,
        "values": torch.randn(shape, generator=generator, dtype=torch.float64) - 0.5,
        "queries": torch.randn(
            BATCH, KV_HEADS * GROUP, HEAD_DIM, generator=generator, dtype=torch.float64
        ),
    }


def _head_bases(vectors: torch.Tensor, rank: int) -> list[HeadBasis]:
    heads = []
    for head in range(KV_HEADS):
        data = vectors[:, head].reshape(-1, HEAD_DIM).numpy()
        mean = data.mean(axis=0)
        components = np.linalg.svd(data - mean, full_matrices=False)[2]
        heads.append(HeadBasis(components[:rank], mean))
    return heads


def _bases(data: dict, key_rank: int = KEY_RANK, value_rank: int = VALUE_RANK):
    keys = _head_bases(data["keys"], key_rank)
    values = _head_bases(data["values"], value_rank)
    stack = lambda heads: LayerBasis.from_head_bases(heads, dtype=torch.float64)
    return keys, values, stack(keys), stack(values)


def _filled(data: dict, config: LatentCacheConfig, tokens: int = TOKENS, step: int = 1):
    _, _, key_basis, value_basis = _bases(data)
    cache = LatentLayerCache(key_basis, value_basis, config)
    for start in range(0, tokens, step):
        stop = min(start + step, tokens)
        cache.append(data["keys"][:, :, start:stop], data["values"][:, :, start:stop])
    return cache


@pytest.mark.parametrize(
    ("tokens", "sink", "window", "expected"),
    [
        (0, 4, 128, (0, 0)),
        (3, 4, 128, (3, 3)),
        (132, 4, 128, (4, 4)),
        (133, 4, 128, (4, 5)),
        (1000, 4, 128, (4, 872)),
        (10, 0, 0, (0, 10)),
        (10, 0, 3, (0, 7)),
    ],
)
def test_latent_span(tokens, sink, window, expected):
    assert latent_span(tokens, sink, window) == expected


def test_latent_span_rejects_negative_sizes():
    with pytest.raises(ValueError, match="negative"):
        latent_span(10, -1, 2)
    with pytest.raises(ValueError, match="negative"):
        LatentCacheConfig(sink_tokens=2, window_tokens=-1)


@pytest.mark.parametrize("tokens", [1, 3, 8, 9, 30])
@pytest.mark.parametrize(("sink", "window"), [(3, 5), (0, 4), (2, 0), (0, 0)])
def test_contents_after_growing_one_token_at_a_time(tokens, sink, window):
    data = _tokens()
    config = LatentCacheConfig(sink_tokens=sink, window_tokens=window)
    _, _, key_basis, value_basis = _bases(data)

    cache = _filled(data, config, tokens)

    start, end = latent_span(tokens, sink, window)
    kept = list(range(start)) + list(range(end, tokens))
    assert (cache.tokens, cache.latent_tokens) == (tokens, end - start)
    assert cache.full_tokens == len(kept)
    assert cache.full_positions().tolist() == kept
    torch.testing.assert_close(cache.full("key"), data["keys"][:, :, kept])
    torch.testing.assert_close(cache.full("value"), data["values"][:, :, kept])
    if end > start:
        assert cache.latent_positions().tolist() == list(range(start, end))
        torch.testing.assert_close(
            cache.latent("key"), key_basis.project(data["keys"][:, :, start:end])
        )
        torch.testing.assert_close(
            cache.latent("value"),
            value_basis.project(data["values"][:, :, start:end]),
        )
        assert cache.latent("key").shape[-1] == KEY_RANK
        assert cache.latent("value").shape[-1] == VALUE_RANK


@pytest.mark.parametrize("step", [2, 7, 30])
def test_appending_several_tokens_at_once_gives_the_same_cache(step):
    data = _tokens()
    config = LatentCacheConfig(sink_tokens=3, window_tokens=5)

    one_by_one = _filled(data, config)
    chunked = _filled(data, config, step=step)

    assert chunked.latent_tokens == one_by_one.latent_tokens
    torch.testing.assert_close(chunked.full("key"), one_by_one.full("key"))
    torch.testing.assert_close(chunked.latent("value"), one_by_one.latent("value"))


def test_a_token_is_projected_once_and_never_changes_afterwards():
    data = _tokens()
    config = LatentCacheConfig(sink_tokens=2, window_tokens=4)
    _, _, key_basis, value_basis = _bases(data)
    cache = LatentLayerCache(key_basis, value_basis, config)
    seen = None

    for token in range(TOKENS):
        cache.append(
            data["keys"][:, :, token : token + 1],
            data["values"][:, :, token : token + 1],
        )
        if cache.latent_tokens:
            latents = cache.latent("key").clone()
            if seen is not None:
                torch.testing.assert_close(latents[:, :, : seen.shape[2]], seen)
            seen = latents

    assert seen.shape[2] == TOKENS - 6


def test_growth_beyond_the_first_allocation_keeps_earlier_latents():
    generator = torch.Generator().manual_seed(1)
    keys = torch.randn(1, KV_HEADS, 700, HEAD_DIM, generator=generator)
    values = torch.randn(1, KV_HEADS, 700, HEAD_DIM, generator=generator)
    basis = LayerBasis(
        torch.eye(HEAD_DIM).expand(KV_HEADS, -1, -1).contiguous(),
        torch.zeros(KV_HEADS, HEAD_DIM),
    )
    cache = LatentLayerCache(basis, basis, LatentCacheConfig(0, 0))

    for start in range(0, 700, 50):
        cache.append(keys[:, :, start : start + 50], values[:, :, start : start + 50])

    torch.testing.assert_close(cache.latent("key"), keys)
    torch.testing.assert_close(cache.latent("value"), values)


def test_storage_count():
    data = _tokens()
    cache = _filled(data, LatentCacheConfig(sink_tokens=3, window_tokens=5))

    full, latent = 8, TOKENS - 8
    expected = KV_HEADS * (full * 2 * HEAD_DIM + latent * (KEY_RANK + VALUE_RANK))
    assert cache.stored_numbers() == expected


def test_half_precision_tokens_give_half_precision_latents():
    data = _tokens()
    _, _, key_basis, value_basis = _bases(data)
    cache = LatentLayerCache(
        key_basis, value_basis, LatentCacheConfig(sink_tokens=1, window_tokens=2)
    )

    cache.append(data["keys"].half(), data["values"].half())

    assert cache.latent("key").dtype == torch.float16
    assert cache.full("value").dtype == torch.float16


@pytest.mark.parametrize(("sink", "window"), [(3, 5), (0, 4), (2, 0), (40, 40)])
def test_one_softmax_over_full_and_latent_tokens_matches_the_reference(sink, window):
    data = _tokens()
    config = LatentCacheConfig(sink_tokens=sink, window_tokens=window)
    key_heads, value_heads, key_basis, value_basis = _bases(data)
    cache = _filled(data, config)
    position = TOKENS - 1

    parts = [
        dense_partials(
            data["queries"],
            cache.full("key"),
            cache.full("value"),
            cache.full_positions(),
            position,
            THETA,
        )
    ]
    if cache.latent_tokens:
        latent = latent_partials(
            data["queries"],
            cache.latent("key"),
            cache.latent("value"),
            key_basis,
            cache.latent_positions(),
            position,
            THETA,
        )
        parts.append(expand_partials(latent, value_basis))
    output = merge_partials_torch(parts)

    for batch in range(BATCH):
        for head in range(KV_HEADS):
            expected = mixed_attention(
                data["queries"][batch, head * GROUP : (head + 1) * GROUP].numpy(),
                data["keys"][batch, head].numpy(),
                data["values"][batch, head].numpy(),
                key_heads[head],
                value_heads[head],
                np.arange(TOKENS),
                position,
                sink,
                window,
                THETA,
            )
            np.testing.assert_allclose(
                output[batch, head * GROUP : (head + 1) * GROUP].numpy(),
                expected,
                atol=2e-5,
            )


def test_rejects_bad_inputs():
    data = _tokens()
    _, _, key_basis, value_basis = _bases(data)
    cache = LatentLayerCache(key_basis, value_basis)
    with pytest.raises(ValueError, match="empty"):
        cache.full("key")
    with pytest.raises(ValueError, match="no latent tokens"):
        cache.latent("key")
    assert cache.stored_numbers() == 0
    with pytest.raises(ValueError, match="keys must be"):
        cache.append(data["keys"][:, :1], data["values"][:, :1])
    with pytest.raises(ValueError, match="same shape"):
        cache.append(data["keys"], data["values"][:, :, :5])
    cache.append(data["keys"], data["values"])
    with pytest.raises(ValueError, match="sequences"):
        cache.append(data["keys"][:1], data["values"][:1])
    other = LayerBasis(torch.eye(8)[None], torch.zeros(1, 8))
    with pytest.raises(ValueError, match="same heads"):
        LatentLayerCache(key_basis, other)
    wide = LayerBasis(
        torch.eye(8).expand(KV_HEADS, -1, -1).contiguous(), torch.zeros(KV_HEADS, 8)
    )
    with pytest.raises(ValueError, match="head_dim"):
        LatentLayerCache(key_basis, wide)
