"""Tests for the dense score kernel against a stock PyTorch matrix product."""

import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from kvflow.attention.kernels.scores_dense import dense_scores_triton

DEVICE = torch.device("cuda")
HEADS = 3
DIM = 128


def _inputs(tokens: int, dim: int = DIM, dtype: torch.dtype = torch.float32):
    generator = torch.Generator(device="cpu").manual_seed(tokens)
    queries = torch.randn(HEADS, dim, generator=generator).to(DEVICE, dtype)
    keys = torch.randn(HEADS, tokens, dim, generator=generator).to(DEVICE, dtype)
    return queries, keys


def _expected(queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    return torch.einsum("hd,hnd->hn", queries.float(), keys.float())


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 1000])
def test_matches_matrix_product_for_any_token_count(tokens):
    queries, keys = _inputs(tokens)

    scores = dense_scores_triton(queries, keys)

    assert scores.shape == (HEADS, tokens)
    torch.testing.assert_close(scores, _expected(queries, keys), atol=1e-4, rtol=1e-5)


def test_tokens_outside_the_view_do_not_change_the_result():
    queries, keys = _inputs(200)
    padded = torch.full((HEADS, 256, DIM), float("nan"), device=DEVICE)
    padded[:, :200] = keys

    scores = dense_scores_triton(queries, padded[:, :200])

    torch.testing.assert_close(scores, _expected(queries, keys), atol=1e-4, rtol=1e-5)


def test_output_beyond_the_last_token_is_not_written():
    queries, keys = _inputs(70)

    scores = dense_scores_triton(queries, keys, block_n=32)

    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, _expected(queries, keys), atol=1e-4, rtol=1e-5)


def test_width_that_is_not_a_power_of_two():
    queries, keys = _inputs(90, dim=48)

    scores = dense_scores_triton(queries, keys)

    torch.testing.assert_close(scores, _expected(queries, keys), atol=1e-4, rtol=1e-5)


def test_half_precision_inputs_are_accumulated_in_single_precision():
    queries, keys = _inputs(300, dtype=torch.float16)

    scores = dense_scores_triton(queries, keys)

    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, _expected(queries, keys), atol=1e-3, rtol=1e-4)


def test_strided_key_view_is_read_through_its_strides():
    queries, keys = _inputs(130)
    interleaved = torch.zeros(HEADS, 260, DIM, device=DEVICE)
    interleaved[:, ::2] = keys

    scores = dense_scores_triton(queries, interleaved[:, ::2])

    torch.testing.assert_close(scores, _expected(queries, keys), atol=1e-4, rtol=1e-5)


def test_rejects_mismatched_shapes_and_bad_block_size():
    queries, keys = _inputs(10)
    with pytest.raises(ValueError, match="queries must have shape"):
        dense_scores_triton(queries[:2], keys)
    with pytest.raises(ValueError, match="power of two"):
        dense_scores_triton(queries, keys, block_n=48)
    with pytest.raises(ValueError, match="at least one"):
        dense_scores_triton(queries, keys[:, :0])
