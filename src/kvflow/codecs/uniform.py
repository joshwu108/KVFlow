"""Uniform affine quantization with one shared offset and step per group.

A group is any block of values that is stored with a single ``shift`` (the
smallest value in the block) and a single ``scale`` (the step between adjacent
quantization levels). Each value is then stored as an unsigned integer code of
``bits`` bits. This is the NumPy reference implementation; it defines the
quantizer that bit allocation is optimised against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHIFT_BITS = 16
SCALE_BITS = 16
# Storage overhead paid once per group, on top of the per-value codes.
GROUP_HEADER_BITS = SHIFT_BITS + SCALE_BITS

MIN_BITS = 1
MAX_BITS = 16
_UINT8_MAX_BITS = 8


@dataclass(frozen=True)
class QuantizedGroup:
    """Integer codes for one group plus the parameters needed to decode them."""

    codes: np.ndarray
    shift: float
    scale: float
    bits: int


def quantize(block: np.ndarray, bits: int) -> QuantizedGroup:
    """Quantize ``block`` to ``bits``-bit codes spanning its own value range.

    The full range ``[block.min(), block.max()]`` is mapped onto the
    ``2**bits`` available levels, so no value is clipped and the absolute
    error of every value is at most ``scale / 2``.
    """
    if not MIN_BITS <= bits <= MAX_BITS:
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}], got {bits}")
    block = np.asarray(block)
    if block.size == 0:
        raise ValueError("Cannot quantize an empty block.")

    shift = float(block.min())
    num_steps = (1 << bits) - 1
    scale = (float(block.max()) - shift) / num_steps
    code_dtype = np.uint8 if bits <= _UINT8_MAX_BITS else np.uint16

    if scale == 0.0:
        # Every value equals `shift`; a single level reproduces the block exactly.
        codes = np.zeros(block.shape, dtype=code_dtype)
    else:
        codes = np.rint((block - shift) / scale).clip(0, num_steps).astype(code_dtype)
    return QuantizedGroup(codes=codes, shift=shift, scale=scale, bits=bits)


def dequantize(group: QuantizedGroup) -> np.ndarray:
    """Reconstruct float32 values from a :class:`QuantizedGroup`."""
    return (group.codes.astype(np.float32) * group.scale + group.shift).astype(
        np.float32
    )


def quantization_error(block: np.ndarray, bits: int) -> float:
    """Sum of squared errors introduced by quantizing ``block`` to ``bits`` bits."""
    residual = np.asarray(block, dtype=np.float32) - dequantize(quantize(block, bits))
    return float(np.sum(residual.astype(np.float64) ** 2))
