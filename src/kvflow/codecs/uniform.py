"""Uniform affine quantization with one shared offset and step per group.

A group is a run of consecutive features of a single token. It is stored as
one ``shift`` (the smallest value in the run), one ``scale`` (the step between
adjacent quantization levels) and one unsigned integer code of ``bits`` bits
per feature. Shift and scale are kept at 16-bit float precision, so the
per-group overhead is ``GROUP_HEADER_BITS`` regardless of the group size.

Because every token is quantized on its own, encoding does not depend on which
other tokens happen to be in the batch. This is the NumPy reference
implementation; it defines the quantizer that bit allocation is optimised
against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HEADER_DTYPE = np.float16
SHIFT_BITS = 16
SCALE_BITS = 16
# Storage overhead paid once per group and token, on top of the codes.
GROUP_HEADER_BITS = SHIFT_BITS + SCALE_BITS

MIN_BITS = 1
MAX_BITS = 16
_UINT8_MAX_BITS = 8
_HEADER_MAX = float(np.finfo(HEADER_DTYPE).max)


@dataclass(frozen=True)
class QuantizedGroup:
    """Codes for one group of features across a batch of tokens."""

    codes: np.ndarray  # (num_tokens, group_size), unsigned integers below 2**bits
    shift: np.ndarray  # (num_tokens,), HEADER_DTYPE
    scale: np.ndarray  # (num_tokens,), HEADER_DTYPE
    bits: int


def quantize(block: np.ndarray, bits: int) -> QuantizedGroup:
    """Quantize each row of ``block`` to ``bits``-bit codes spanning its own range.

    ``block`` has shape ``(num_tokens, group_size)``. Shift is rounded down and
    scale rounded up when narrowed to 16 bits, so the representable range always
    covers the row and the absolute error of every value stays within
    ``scale / 2``.
    """
    if not MIN_BITS <= bits <= MAX_BITS:
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}], got {bits}")
    block = np.asarray(block, dtype=np.float32)
    if block.ndim != 2 or block.size == 0:
        raise ValueError(
            f"Expected a non-empty (num_tokens, group_size) block, got {block.shape}"
        )

    num_steps = (1 << bits) - 1
    shift = _narrow(block.min(axis=1), round_up=False)
    span = block.max(axis=1) - shift.astype(np.float32)
    scale = _narrow(span / num_steps, round_up=True)

    # A zero scale means the row is constant and equal to `shift`; dividing by
    # one instead leaves every code at zero, which decodes back to `shift`.
    divisor = np.where(scale > 0, scale, 1).astype(np.float32)
    levels = np.rint((block - shift.astype(np.float32)[:, None]) / divisor[:, None])
    code_dtype = np.uint8 if bits <= _UINT8_MAX_BITS else np.uint16
    codes = levels.clip(0, num_steps).astype(code_dtype)
    return QuantizedGroup(codes=codes, shift=shift, scale=scale, bits=bits)


def dequantize(group: QuantizedGroup) -> np.ndarray:
    """Reconstruct float32 values from a :class:`QuantizedGroup`."""
    scale = group.scale.astype(np.float32)[:, None]
    shift = group.shift.astype(np.float32)[:, None]
    return group.codes.astype(np.float32) * scale + shift


def quantization_error(block: np.ndarray, bits: int) -> float:
    """Sum of squared errors introduced by quantizing ``block`` to ``bits`` bits."""
    block = np.asarray(block, dtype=np.float32)
    residual = block - dequantize(quantize(block, bits))
    return float(np.sum(residual.astype(np.float64) ** 2))


def _narrow(values: np.ndarray, *, round_up: bool) -> np.ndarray:
    """Cast to the header dtype, rounding consistently towards one direction."""
    values = np.clip(values, -_HEADER_MAX, _HEADER_MAX).astype(np.float32)
    narrowed = values.astype(HEADER_DTYPE)
    as_float = narrowed.astype(np.float32)
    if round_up:
        needs_step = as_float < values
        direction = HEADER_DTYPE(np.inf)
    else:
        needs_step = as_float > values
        direction = HEADER_DTYPE(-np.inf)
    stepped = np.nextafter(narrowed, direction)
    return np.where(needs_step, stepped, narrowed).astype(HEADER_DTYPE)
