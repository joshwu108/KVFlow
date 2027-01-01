"""Tests for the value kernel and the fully fused decode kernel."""

import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from kvflow.attention.kernels.common import (
    PRECISION_HALF,
    PRECISION_TF32,
    code_latents,
    split_tokens,
)
from kvflow.attention.kernels.decode_fused import (
    fused_attention_triton,
    fused_partials,
    merge_partials,
)
from kvflow.attention.kernels.scores_latent import latent_scores_triton
from kvflow.attention.kernels.values_latent import mix_values_triton
from kvflow.attention.latent_torch import (
    dense_attention_torch,
    latent_attention_torch,
)
from kvflow.attention.partials import (
    dense_partials,
    expand_partials,
    merge_partials_torch,
)
from kvflow.calibration.bit_allocation import QuantGroup
from kvflow.codecs.hot import HotLayout
from tests.attention.kernel_support import (
    THETA,
    random_basis,
    random_cache,
)

TOLERANCE = 2e-5
KEY_LAYOUT = HotLayout.from_groups(
    (QuantGroup(0, 8, 8), QuantGroup(8, 16, 4), QuantGroup(24, 24, 2)), 64
)
VALUE_LAYOUT = HotLayout.uniform(48, bits=4, group_size=16)


def _setup(tokens: int, batch: int = 2, key_rank: int = 64, value_rank: int = 48):
    key_basis = random_basis(2, key_rank, 128, seed=1)
    value_basis = random_basis(2, value_rank, 128, seed=2)
    cache = random_cache(batch, 2, 6, tokens, key_rank, 128, first_position=11)
    cache["value_latents"] = cache["value_latents"][..., :value_rank].contiguous()
    cache["queries"] = cache["queries"] * 2.0
    return cache, key_basis, value_basis


def _reference(cache, key_basis, value_basis, keys=None, values=None):
    return latent_attention_torch(
        cache["queries"],
        cache["key_latents"] if keys is None else keys,
        cache["value_latents"] if values is None else values,
        key_basis, value_basis, cache["key_positions"], cache["query_position"], THETA,
    )  # fmt: skip


def _fused(cache, key_basis, value_basis, keys=None, values=None, **options):
    return fused_attention_triton(
        cache["queries"],
        cache["key_latents"] if keys is None else keys,
        cache["value_latents"] if values is None else values,
        key_basis, value_basis, cache["key_positions"], cache["query_position"], THETA,
        **options,
    )  # fmt: skip


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 1000])
@pytest.mark.parametrize("segments", [None, 1, 3])
def test_fused_decode_matches_reference(tokens, segments):
    cache, key_basis, value_basis = _setup(tokens)

    output = _fused(cache, key_basis, value_basis, segments=segments)

    assert output.shape == (2, 12, 128)
    expected = _reference(cache, key_basis, value_basis)
    torch.testing.assert_close(output, expected, atol=TOLERANCE, rtol=0)


def test_fused_decode_with_small_odd_shapes():
    key_basis = random_basis(3, 5, 16, seed=1)
    value_basis = random_basis(3, 7, 16, seed=2)
    cache = random_cache(3, 3, 3, 70, 5, 16)
    cache["value_latents"] = torch.randn(3, 3, 70, 7, device=cache["queries"].device)

    output = _fused(cache, key_basis, value_basis, block_n=16)

    expected = _reference(cache, key_basis, value_basis)
    torch.testing.assert_close(output, expected, atol=TOLERANCE, rtol=0)


def test_fused_decode_reads_integer_codes_for_keys_and_values():
    cache, key_basis, value_basis = _setup(700)
    keys = code_latents(cache["key_latents"], KEY_LAYOUT)
    values = code_latents(cache["value_latents"], VALUE_LAYOUT)
    expected = _reference(cache, key_basis, value_basis, keys.decode(), values.decode())

    output = _fused(cache, key_basis, value_basis, keys, values)

    torch.testing.assert_close(output, expected, atol=TOLERANCE, rtol=0)


@pytest.mark.parametrize("precision", [PRECISION_TF32, PRECISION_HALF])
def test_fast_matrix_products_stay_within_a_loose_tolerance(precision):
    cache, key_basis, value_basis = _setup(900)

    output = _fused(cache, key_basis, value_basis, precision=precision)

    expected = _reference(cache, key_basis, value_basis)
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=0)


def test_scores_far_apart_between_segments_stay_finite():
    cache, key_basis, value_basis = _setup(512)
    cache["key_latents"][:, :, :256] *= 30.0

    output = _fused(cache, key_basis, value_basis, segments=8)

    assert torch.isfinite(output).all()
    expected = _reference(cache, key_basis, value_basis)
    torch.testing.assert_close(output, expected, atol=1e-4, rtol=0)


def test_partials_merge_with_uncompressed_tokens_in_one_softmax():
    cache, key_basis, value_basis = _setup(300)
    device = cache["queries"].device
    edge_keys = torch.randn(2, 2, 20, 128, device=device)
    edge_values = torch.randn(2, 2, 20, 128, device=device)
    edge_positions = torch.arange(311, 331, device=device)
    step = 331
    all_keys = torch.cat(
        [key_basis.reconstruct(cache["key_latents"]), edge_keys], dim=2
    )
    all_values = torch.cat(
        [value_basis.reconstruct(cache["value_latents"]), edge_values], dim=2
    )
    positions = torch.cat([cache["key_positions"], edge_positions])
    expected = dense_attention_torch(
        cache["queries"], all_keys, all_values, positions, step, THETA
    )

    latent = fused_partials(
        cache["queries"], cache["key_latents"], cache["value_latents"],
        key_basis, value_basis, cache["key_positions"], step, THETA,
    )  # fmt: skip
    edge = dense_partials(
        cache["queries"], edge_keys, edge_values, edge_positions, step, THETA
    )
    output = merge_partials_torch([expand_partials(latent, value_basis), edge])

    torch.testing.assert_close(output, expected, atol=TOLERANCE, rtol=0)


@pytest.mark.parametrize("coded", [False, True], ids=["float", "coded"])
@pytest.mark.parametrize("segments", [None, 1])
def test_value_kernel_matches_reference(coded, segments):
    cache, key_basis, value_basis = _setup(700)
    values = cache["value_latents"]
    if coded:
        values = code_latents(values, VALUE_LAYOUT)
        cache["value_latents"] = values.decode()
    scores = latent_scores_triton(
        cache["queries"], cache["key_latents"], key_basis,
        cache["key_positions"], cache["query_position"], THETA,
    )  # fmt: skip

    output = mix_values_triton(
        torch.softmax(scores, dim=-1), values, value_basis, segments=segments
    )

    expected = _reference(cache, key_basis, value_basis)
    torch.testing.assert_close(output, expected, atol=TOLERANCE, rtol=0)


def test_segments_are_whole_tiles_and_never_outnumber_them():
    # Short cache: one segment per tile at most.
    assert split_tokens(100, None, sequence_heads=2, block_n=64) == (64, 2)
    # Long cache, one sequence: one full wave of 216 programs.
    assert split_tokens(65536, None, sequence_heads=2, block_n=32) == (608, 108)
    # Long cache, large batch: nine full waves, under the cap.
    assert split_tokens(65536, None, sequence_heads=64, block_n=32) == (2208, 30)
    # More sequences than programs worth launching: one segment each.
    assert split_tokens(10**6, None, sequence_heads=4096, block_n=64) == (10**6, 1)
    assert split_tokens(1000, 3, sequence_heads=1, block_n=64) == (384, 3)


def test_rejects_inconsistent_inputs():
    cache, key_basis, value_basis = _setup(50)
    with pytest.raises(ValueError, match="differ in shape"):
        _fused(cache, key_basis, value_basis, values=cache["value_latents"][:, :, :40])
    with pytest.raises(ValueError, match="Expected rank"):
        _fused(cache, key_basis, value_basis, keys=cache["key_latents"][..., :32])
    with pytest.raises(ValueError, match="width"):
        parts = fused_partials(
            cache["queries"], cache["key_latents"], cache["value_latents"],
            key_basis, value_basis, cache["key_positions"], 61, THETA,
        )  # fmt: skip
        merge_partials(parts, key_basis)
    with pytest.raises(ValueError, match="do not match"):
        mix_values_triton(
            torch.ones(2, 12, 49, device=cache["queries"].device),
            cache["value_latents"], value_basis,
        )  # fmt: skip
