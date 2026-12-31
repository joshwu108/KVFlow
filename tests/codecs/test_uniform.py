"""Tests for the uniform affine group quantizer."""

import numpy as np
import pytest

from kvflow.codecs.uniform import (
    GROUP_HEADER_BITS,
    dequantize,
    quantization_error,
    quantize,
)


def _block(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((50, 8)).astype(np.float32)


@pytest.mark.parametrize("bits", [1, 2, 4, 8, 12])
def test_roundtrip_error_is_at_most_half_a_step_per_token(bits):
    block = _block()

    group = quantize(block, bits)
    restored = dequantize(group)

    assert restored.shape == block.shape
    half_step = group.scale.astype(np.float32)[:, None] / 2
    assert np.all(np.abs(restored - block) <= half_step + 1e-4)


@pytest.mark.parametrize("bits,dtype", [(2, np.uint8), (8, np.uint8), (9, np.uint16)])
def test_codes_fit_in_the_requested_bit_width(bits, dtype):
    group = quantize(_block(), bits)

    assert group.codes.dtype == dtype
    assert group.codes.min() == 0
    assert group.codes.max() <= (1 << bits) - 1
    assert group.codes.max() >= (1 << bits) - 2


def test_each_token_gets_its_own_16_bit_shift_and_scale():
    block = _block()

    group = quantize(block, 4)

    assert group.shift.shape == group.scale.shape == (50,)
    assert group.shift.dtype == group.scale.dtype == np.float16
    assert np.all(group.shift.astype(np.float32) <= block.min(axis=1))
    covered = group.shift.astype(np.float32) + 15 * group.scale.astype(np.float32)
    assert np.all(covered >= block.max(axis=1))


def test_tokens_are_quantized_independently():
    block = _block(3)

    together = dequantize(quantize(block, 4))
    alone = dequantize(quantize(block[7:8], 4))

    np.testing.assert_array_equal(together[7:8], alone)


def test_constant_rows_are_reconstructed_to_header_precision():
    block = np.full((10, 3), 2.5, dtype=np.float32)

    group = quantize(block, 2)

    np.testing.assert_array_equal(dequantize(group), block)
    assert quantization_error(block, 2) == 0.0


def test_values_beyond_the_header_range_are_clipped_not_overflowed():
    block = np.array([[-1e6, 0.0, 1e6]], dtype=np.float32)

    restored = dequantize(quantize(block, 8))

    assert np.all(np.isfinite(restored))


def test_more_bits_give_lower_error():
    block = _block(1)

    errors = [quantization_error(block, bits) for bits in (2, 4, 8)]

    assert errors[0] > errors[1] > errors[2] > 0.0


def test_quantization_error_matches_explicit_roundtrip():
    block = _block(2)

    expected = float(np.sum((block - dequantize(quantize(block, 4))) ** 2))

    assert quantization_error(block, 4) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("bits", [0, 17])
def test_out_of_range_bit_width_is_rejected(bits):
    with pytest.raises(ValueError, match="bits"):
        quantize(_block(), bits)


@pytest.mark.parametrize("shape", [(0, 4), (4,), (2, 0)])
def test_malformed_block_is_rejected(shape):
    with pytest.raises(ValueError, match="non-empty"):
        quantize(np.zeros(shape, dtype=np.float32), 4)


def test_group_header_is_shift_plus_scale():
    assert GROUP_HEADER_BITS == 32
