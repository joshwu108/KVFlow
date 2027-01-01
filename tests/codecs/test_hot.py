"""Tests for the fixed-width hot code format."""

import numpy as np
import pytest

from kvflow.calibration.bit_allocation import (
    BitAllocationConfig,
    QuantGroup,
    allocate_bits,
    apply_allocation,
)
from kvflow.codecs.hot import (
    HotLayout,
    decode_hot,
    encode_hot,
    plane_tables,
    planes_hot,
    unpack_hot,
)


def _latents(tokens: int = 50, rank: int = 32, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spectrum = np.linspace(4.0, 0.1, rank)
    return (rng.standard_normal((tokens, rank)) * spectrum).astype(np.float32)


def test_layout_places_codes_at_fixed_bit_offsets():
    layout = HotLayout.from_groups((QuantGroup(0, 2, 8), QuantGroup(2, 4, 4)), 8)

    assert layout.bytes_per_token == 4
    assert layout.kept.tolist() == [0, 1, 2, 3, 4, 5]
    assert layout.byte_index.tolist() == [0, 1, 2, 2, 3, 3]
    assert layout.bit_shift.tolist() == [0, 0, 0, 4, 0, 4]
    assert layout.bit_mask.tolist() == [255, 255, 15, 15, 15, 15]
    assert layout.group_id.tolist() == [0, 0, 1, 1, 1, 1]
    assert layout.bits_per_token == 4 * 8 + 2 * 32


def test_two_four_bit_codes_share_one_byte():
    layout = HotLayout.from_groups((QuantGroup(0, 2, 4),), 2)
    latents = np.array([[0.0, 15.0]], dtype=np.float32)

    hot = encode_hot(latents, layout)

    assert unpack_hot(hot, layout).tolist() == [[0, 15]]
    assert hot.codes.tolist() == [[0xF0]]


def test_group_with_odd_code_count_is_padded_to_a_byte():
    layout = HotLayout.from_groups((QuantGroup(0, 3, 2), QuantGroup(3, 1, 8)), 4)

    assert layout.bytes_per_token == 2
    assert layout.byte_index.tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_decode_matches_the_reference_quantizer(bits):
    latents = _latents()
    layout = HotLayout.uniform(32, bits=bits, group_size=8)

    decoded = decode_hot(encode_hot(latents, layout), layout)

    step = np.abs(latents).max() * 2 / ((1 << bits) - 1)
    assert np.abs(decoded - latents).max() <= step
    if bits == 8:
        np.testing.assert_allclose(decoded, latents, atol=0.05)


def test_decode_equals_applying_a_dynamic_programming_allocation():
    latents = _latents(tokens=300)
    config = BitAllocationConfig(group_sizes=(4, 8, 16), bit_widths=(2, 4, 8))
    allocation = allocate_bits(latents, bit_budget=160, config=config)
    layout = HotLayout.from_allocation(allocation)

    decoded = decode_hot(encode_hot(latents, layout), layout)

    assert layout.num_kept < 32
    assert layout.bits_per_token <= 160
    np.testing.assert_array_equal(decoded, apply_allocation(latents, allocation))


MIXED = (
    QuantGroup(0, 4, 8),
    QuantGroup(4, 6, 4),
    QuantGroup(12, 10, 2),
    QuantGroup(24, 8, 2),
)


@pytest.mark.parametrize(
    "layout",
    [
        HotLayout.uniform(32, bits=8, group_size=8),
        HotLayout.uniform(32, bits=4, group_size=16),
        HotLayout.uniform(32, bits=2, group_size=32),
        HotLayout.from_groups(MIXED, 32),
    ],
    ids=["8-bit", "4-bit", "2-bit", "mixed-with-gaps-and-padding"],
)
def test_planes_times_weights_equals_the_reference_decode(layout):
    latents = _latents()
    hot = encode_hot(latents, layout)

    decoded = planes_hot(hot, layout) @ plane_tables(layout).weights

    np.testing.assert_allclose(decoded, decode_hot(hot, layout), rtol=1e-5, atol=1e-5)


def test_plane_tables_of_a_four_bit_pair():
    layout = HotLayout.from_groups((QuantGroup(0, 2, 4),), 2)

    tables = plane_tables(layout)

    assert tables.weights.tolist() == [[1, 0], [4, 0], [0, 1], [0, 4]]
    assert tables.lowest.tolist() == [[1, 0, 1, 0]]
    assert tables.byte_group.tolist() == [0]


def test_rejects_unsupported_widths_and_shapes():
    with pytest.raises(ValueError, match="support"):
        HotLayout.from_groups((QuantGroup(0, 4, 1),), 4)
    with pytest.raises(ValueError, match="past the last"):
        HotLayout.from_groups((QuantGroup(2, 4, 4),), 4)
    with pytest.raises(ValueError, match="at least one group"):
        HotLayout.from_groups((), 4)
    with pytest.raises(ValueError, match="divide"):
        HotLayout.uniform(10, bits=4, group_size=4)
    layout = HotLayout.uniform(8, bits=4, group_size=4)
    with pytest.raises(ValueError, match="Expected shape"):
        encode_hot(np.zeros((3, 7), dtype=np.float32), layout)
