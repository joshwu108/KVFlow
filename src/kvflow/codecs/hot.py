"""Fixed-width integer codes for latent vectors that a GPU kernel reads directly.

A latent vector (the coefficients of a key or value in its head's basis) is
stored as small unsigned integers. Components are split into groups by a
:class:`~kvflow.calibration.bit_allocation.BitAllocation`; each group has one
bit width and, per token, one ``scale`` and one ``shift`` such that
``value = code * scale + shift``. Components outside every group are dropped.

Unlike the entropy-coded cold format, every token occupies the same number of
bytes and every code sits at a fixed bit offset, so a kernel can find the code
of any component of any token with plain arithmetic:

- each group starts on a byte boundary;
- code ``i`` of a group with ``bits`` bits lives in byte ``(i * bits) // 8`` of
  the group, ``(i * bits) % 8`` bits up from the least significant bit.

Decoding as a matrix product
----------------------------
Reading a code means shifting and masking a byte, and how far to shift depends
on the group's bit width. A kernel can avoid that per-group logic by cutting
every byte into four two-bit planes regardless of width. A code is then a
weighted sum of planes (a four-bit code is ``plane + 4 * next_plane``), so the
whole decode is one matrix product::

    latents = planes @ weights          # planes: (tokens, 4 * bytes)

where ``planes`` holds ``plane * scale``, plus ``shift`` on the lowest plane of
each code, and ``weights`` holds the place values. Folding ``weights`` into a
head's basis gives a matrix that maps planes straight to full-width vectors.

This is the NumPy reference; quantization itself is
:func:`kvflow.codecs.uniform.quantize`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kvflow.calibration.bit_allocation import BitAllocation, QuantGroup
from kvflow.codecs.uniform import (
    GROUP_HEADER_BITS,
    HEADER_DTYPE,
    QuantizedGroup,
    dequantize,
    quantize,
)

SUPPORTED_BITS = (2, 4, 8)
_BYTE = 8
# A byte is four two-bit "planes"; plane ``p`` is ``(byte >> 2 * p) & 3``.
PLANES = 4
_PLANE_BITS = 2


@dataclass(frozen=True, eq=False)
class HotLayout:
    """Where the code of every kept component sits inside a token's bytes."""

    groups: tuple[QuantGroup, ...]
    num_components: int
    kept: np.ndarray  # (kept,) component index of every stored code
    byte_index: np.ndarray  # (kept,) byte holding the code
    bit_shift: np.ndarray  # (kept,) position of the code inside that byte
    bit_mask: np.ndarray  # (kept,) (1 << bits) - 1
    group_id: np.ndarray  # (kept,) which group's scale and shift apply
    bytes_per_token: int

    @classmethod
    def from_groups(
        cls, groups: tuple[QuantGroup, ...], num_components: int
    ) -> HotLayout:
        kept, byte_index, bit_shift, bit_mask, group_id = [], [], [], [], []
        next_byte = 0
        for number, group in enumerate(groups):
            if group.bits not in SUPPORTED_BITS:
                raise ValueError(
                    f"Hot codes support {SUPPORTED_BITS} bits, got {group.bits}"
                )
            if group.start + group.size > num_components:
                raise ValueError("Group reaches past the last component")
            offsets = np.arange(group.size) * group.bits
            kept.append(group.start + np.arange(group.size))
            byte_index.append(next_byte + offsets // _BYTE)
            bit_shift.append(offsets % _BYTE)
            bit_mask.append(np.full(group.size, (1 << group.bits) - 1))
            group_id.append(np.full(group.size, number))
            next_byte += -(-group.size * group.bits // _BYTE)
        if not groups:
            raise ValueError("A hot layout needs at least one group")
        as_index = [
            np.concatenate(part).astype(np.int32)
            for part in (kept, byte_index, bit_shift, bit_mask, group_id)
        ]
        return cls(tuple(groups), num_components, *as_index, bytes_per_token=next_byte)

    @classmethod
    def from_allocation(cls, allocation: BitAllocation) -> HotLayout:
        return cls.from_groups(allocation.groups, allocation.num_components)

    @classmethod
    def uniform(cls, num_components: int, bits: int, group_size: int) -> HotLayout:
        """Every component kept at the same width, in equal-sized groups."""
        if num_components % group_size != 0:
            raise ValueError("group_size must divide num_components")
        groups = tuple(
            QuantGroup(start, group_size, bits)
            for start in range(0, num_components, group_size)
        )
        return cls.from_groups(groups, num_components)

    @property
    def num_kept(self) -> int:
        return int(self.kept.size)

    @property
    def bits_per_token(self) -> int:
        """Storage of one token: code bytes plus one header per group."""
        return self.bytes_per_token * _BYTE + len(self.groups) * GROUP_HEADER_BITS


@dataclass(frozen=True, eq=False)
class HotCodes:
    """Coded latents of a run of tokens."""

    codes: np.ndarray  # (tokens, bytes_per_token) uint8
    scale: np.ndarray  # (tokens, groups) HEADER_DTYPE
    shift: np.ndarray  # (tokens, groups) HEADER_DTYPE


def encode_hot(latents: np.ndarray, layout: HotLayout) -> HotCodes:
    """Quantize ``(tokens, num_components)`` latents and pack them."""
    latents = np.asarray(latents, dtype=np.float32)
    if latents.ndim != 2 or latents.shape[1] != layout.num_components:
        raise ValueError(
            f"Expected shape (tokens, {layout.num_components}), got {latents.shape}"
        )
    tokens = latents.shape[0]
    codes = np.zeros((tokens, layout.bytes_per_token), dtype=np.uint8)
    scale = np.zeros((tokens, len(layout.groups)), dtype=HEADER_DTYPE)
    shift = np.zeros_like(scale)
    for number, group in enumerate(layout.groups):
        quantized = quantize(
            latents[:, group.start : group.start + group.size], group.bits
        )
        scale[:, number], shift[:, number] = quantized.scale, quantized.shift
        members = layout.group_id == number
        placed = quantized.codes.astype(np.uint8) << layout.bit_shift[members].astype(
            np.uint8
        )
        for column, byte in enumerate(layout.byte_index[members]):
            codes[:, byte] |= placed[:, column]
    return HotCodes(codes=codes, scale=scale, shift=shift)


def unpack_hot(hot: HotCodes, layout: HotLayout) -> np.ndarray:
    """The integer code of every kept component, ``(tokens, num_kept)`` uint8."""
    return (hot.codes[:, layout.byte_index] >> layout.bit_shift) & layout.bit_mask


def decode_hot(hot: HotCodes, layout: HotLayout) -> np.ndarray:
    """Latents as float32, ``(tokens, num_components)``; dropped ones are zero."""
    unpacked = unpack_hot(hot, layout).astype(np.uint8)
    latents = np.zeros((hot.codes.shape[0], layout.num_components), dtype=np.float32)
    for number, group in enumerate(layout.groups):
        members = layout.group_id == number
        quantized = QuantizedGroup(
            unpacked[:, members], hot.shift[:, number], hot.scale[:, number], group.bits
        )
        latents[:, group.start : group.start + group.size] = dequantize(quantized)
    return latents


@dataclass(frozen=True, eq=False)
class PlaneTables:
    """How the two-bit planes of a token's bytes combine into latents."""

    weights: np.ndarray  # (bytes * PLANES, num_components) place value per plane
    lowest: np.ndarray  # (bytes, PLANES) 1 where a plane is the lowest of its code
    byte_group: np.ndarray  # (bytes,) group whose scale and shift apply to a byte


def plane_tables(layout: HotLayout) -> PlaneTables:
    """Tables that turn the bytes of ``layout`` into latents with one product.

    Column ``byte * PLANES + plane`` of the plane matrix pairs with the same
    row of ``weights``.
    """
    n_bytes = layout.bytes_per_token
    weights = np.zeros((n_bytes * PLANES, layout.num_components), dtype=np.float32)
    lowest = np.zeros((n_bytes, PLANES), dtype=np.float32)
    byte_group = np.zeros(n_bytes, dtype=np.int32)
    first_byte = 0
    for number, group in enumerate(layout.groups):
        group_bytes = -(-group.size * group.bits // _BYTE)
        byte_group[first_byte : first_byte + group_bytes] = number
        for plane_index in range(group_bytes * PLANES):
            bit = plane_index * _PLANE_BITS
            code, bit_in_code = divmod(bit, group.bits)
            if code >= group.size:
                continue  # padding bits after the last code of the group
            column = first_byte * PLANES + plane_index
            weights[column, group.start + code] = 1 << bit_in_code
            lowest[first_byte + plane_index // PLANES, plane_index % PLANES] = (
                bit_in_code == 0
            )
        first_byte += group_bytes
    return PlaneTables(weights=weights, lowest=lowest, byte_group=byte_group)


def planes_hot(hot: HotCodes, layout: HotLayout) -> np.ndarray:
    """Scaled planes ``(tokens, bytes * PLANES)``; ``planes @ weights`` decodes."""
    tables = plane_tables(layout)
    shifts = (np.arange(PLANES) * _PLANE_BITS).astype(np.uint8)
    raw = (hot.codes[:, :, None] >> shifts) & 3  # (tokens, bytes, PLANES)
    scale = hot.scale.astype(np.float32)[:, tables.byte_group, None]
    shift = hot.shift.astype(np.float32)[:, tables.byte_group, None]
    planes = raw.astype(np.float32) * scale + shift * tables.lowest
    return planes.reshape(hot.codes.shape[0], -1)
