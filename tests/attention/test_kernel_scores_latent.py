"""Tests for the fused latent-score kernel against the PyTorch reference."""

import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from kvflow.attention.kernels.common import (
    PRECISION_HALF,
    PRECISION_TF32,
    code_latents,
)
from kvflow.attention.kernels.scores_latent import latent_scores_triton
from kvflow.attention.latent_torch import latent_scores_torch
from kvflow.calibration.bit_allocation import QuantGroup
from kvflow.codecs.hot import HotLayout
from tests.attention.kernel_support import (
    THETA,
    random_basis,
    random_cache,
)

TOLERANCE = 2e-5


def _both(cache: dict, basis, **kernel_options) -> tuple[torch.Tensor, torch.Tensor]:
    arguments = (
        cache["queries"],
        cache["key_latents"],
        basis,
        cache["key_positions"],
        cache["query_position"],
        THETA,
    )
    return (
        latent_scores_triton(*arguments, **kernel_options),
        latent_scores_torch(*arguments),
    )


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 1000])
def test_matches_reference_for_any_token_count(tokens):
    basis = random_basis(kv_heads=2, rank=64, head_dim=128)
    cache = random_cache(1, 2, 6, tokens, 64, 128)

    scores, expected = _both(cache, basis)

    assert scores.shape == (1, 12, tokens)
    torch.testing.assert_close(scores, expected, atol=TOLERANCE, rtol=0)


@pytest.mark.parametrize(
    ("rank", "head_dim", "group"),
    [(5, 16, 3), (48, 128, 6), (24, 64, 1), (128, 128, 4)],
)
def test_ranks_widths_and_groups_that_need_padding(rank, head_dim, group):
    basis = random_basis(kv_heads=3, rank=rank, head_dim=head_dim)
    cache = random_cache(2, 3, group, 150, rank, head_dim)

    scores, expected = _both(cache, basis)

    torch.testing.assert_close(scores, expected, atol=TOLERANCE, rtol=0)


def test_positions_are_read_explicitly_not_taken_from_the_index():
    basis = random_basis(kv_heads=2, rank=32, head_dim=128)
    cache = random_cache(2, 2, 6, 200, 32, 128, first_position=4000)
    gaps = torch.cat([torch.arange(4), torch.arange(900, 1096)]).to(
        cache["key_positions"]
    )
    cache["key_positions"] = gaps

    scores, expected = _both(cache, basis)

    torch.testing.assert_close(scores, expected, atol=TOLERANCE, rtol=0)


def test_half_precision_latents():
    basis = random_basis(kv_heads=2, rank=64, head_dim=128)
    cache = random_cache(3, 2, 6, 777, 64, 128)
    cache["key_latents"] = cache["key_latents"].half()

    scores, expected = _both(cache, basis)

    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected, atol=TOLERANCE, rtol=0)


@pytest.mark.parametrize("precision", [PRECISION_TF32, PRECISION_HALF])
def test_fast_matrix_products_stay_within_a_loose_tolerance(precision):
    basis = random_basis(kv_heads=2, rank=64, head_dim=128)
    cache = random_cache(1, 2, 6, 500, 64, 128)

    scores, expected = _both(cache, basis, precision=precision)

    torch.testing.assert_close(scores, expected, atol=3e-2, rtol=0)


MIXED_WIDTHS = (
    QuantGroup(0, 8, 8),
    QuantGroup(8, 16, 4),
    QuantGroup(24, 24, 2),
    QuantGroup(52, 4, 2),
)


@pytest.mark.parametrize(
    "layout",
    [
        HotLayout.uniform(64, bits=8, group_size=16),
        HotLayout.uniform(64, bits=4, group_size=64),
        HotLayout.from_groups(MIXED_WIDTHS, 64),
    ],
    ids=["8-bit", "4-bit", "mixed-with-dropped"],
)
@pytest.mark.parametrize("tokens", [1, 65, 333])
def test_integer_codes_score_like_the_latents_they_decode_to(layout, tokens):
    basis = random_basis(kv_heads=2, rank=64, head_dim=128)
    cache = random_cache(2, 2, 6, tokens, 64, 128)
    coded = code_latents(cache["key_latents"], layout)
    cache["key_latents"] = coded.decode()
    expected = _both(cache, basis)[1]

    scores = latent_scores_triton(
        cache["queries"], coded, basis, cache["key_positions"],
        cache["query_position"], THETA,
    )  # fmt: skip

    torch.testing.assert_close(scores, expected, atol=TOLERANCE, rtol=0)


def test_tile_size_does_not_change_the_result():
    basis = random_basis(kv_heads=2, rank=64, head_dim=128)
    cache = random_cache(1, 2, 6, 333, 64, 128)

    small, expected = _both(cache, basis, block_n=16)
    large, _ = _both(cache, basis, block_n=128)

    torch.testing.assert_close(small, expected, atol=TOLERANCE, rtol=0)
    torch.testing.assert_close(large, expected, atol=TOLERANCE, rtol=0)


def test_latents_outside_the_view_are_not_read():
    basis = random_basis(kv_heads=2, rank=64, head_dim=128)
    cache = random_cache(1, 2, 6, 200, 64, 128)
    padded = torch.full((1, 2, 256, 64), float("nan"), device=cache["queries"].device)
    padded[:, :, :200] = cache["key_latents"]
    expected = _both(cache, basis)[1]
    cache["key_latents"] = padded[:, :, :200]

    scores, _ = _both(cache, basis)

    torch.testing.assert_close(scores, expected, atol=TOLERANCE, rtol=0)


def test_rejects_inconsistent_inputs():
    basis = random_basis(kv_heads=2, rank=64, head_dim=128)
    cache = random_cache(1, 2, 6, 10, 64, 128)
    with pytest.raises(ValueError, match="Expected rank"):
        latent_scores_triton(
            cache["queries"],
            cache["key_latents"][..., :32],
            basis,
            cache["key_positions"],
            10,
        )
    with pytest.raises(ValueError, match="positions"):
        latent_scores_triton(
            cache["queries"],
            cache["key_latents"],
            basis,
            cache["key_positions"][:5],
            10,
        )
    with pytest.raises(ValueError, match="multiple of kv_heads"):
        latent_scores_triton(
            cache["queries"][:, :5],
            cache["key_latents"],
            basis,
            cache["key_positions"],
            10,
        )
