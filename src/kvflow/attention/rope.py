"""Rotary position embedding (RoPE) for attention keys.

RoPE rotates each key by an angle that depends on its position, pairing
dimension ``i`` with dimension ``i + head_dim / 2``. Rotation is orthogonal, so
it can be undone exactly: stripping it yields keys that no longer depend on
position, and re-applying it restores what the attention layer expects.

The NumPy functions are the reference; the torch function mirrors them for
tensors that live on an accelerator.
"""

from __future__ import annotations

import numpy as np

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

DEFAULT_ROPE_THETA = 10_000.0


def rope_angles(
    positions: np.ndarray, head_dim: int, theta: float = DEFAULT_ROPE_THETA
) -> np.ndarray:
    """Rotation angle per (position, dimension), shape ``(len(positions), head_dim)``."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    half = np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.concatenate([half, half], axis=-1)


def rotate_keys(
    keys: np.ndarray,
    positions: np.ndarray,
    theta: float = DEFAULT_ROPE_THETA,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Apply RoPE to ``keys`` (or remove it when ``inverse`` is set).

    ``keys`` has shape ``(..., seq, head_dim)`` and ``positions`` gives the
    absolute position of each entry along the ``seq`` axis.
    """
    head_dim = keys.shape[-1]
    if keys.shape[-2] != len(positions):
        raise ValueError(
            f"Got {len(positions)} positions for {keys.shape[-2]} keys along seq axis"
        )
    angles = rope_angles(positions, head_dim, theta)
    cos, sin = np.cos(angles), np.sin(angles)
    if inverse:
        sin = -sin
    half = head_dim // 2
    quarter_turn = np.concatenate([-keys[..., half:], keys[..., :half]], axis=-1)
    return (keys * cos + quarter_turn * sin).astype(keys.dtype)


def rotate_keys_torch(
    keys: torch.Tensor,
    positions: torch.Tensor,
    theta: float = DEFAULT_ROPE_THETA,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Torch counterpart of :func:`rotate_keys`; runs on the device of ``keys``.

    Angles are computed in float32 regardless of the dtype of ``keys`` so that
    large positions do not lose precision in half-precision caches.
    """
    head_dim = keys.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    if keys.shape[-2] != positions.shape[0]:
        raise ValueError(
            f"Got {positions.shape[0]} positions for {keys.shape[-2]} keys "
            "along seq axis"
        )
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device=keys.device)
    inv_freq = 1.0 / (theta ** (exponent / head_dim))
    half_angles = positions.to(device=keys.device, dtype=torch.float32)[:, None]
    half_angles = half_angles * inv_freq[None, :]
    angles = torch.cat([half_angles, half_angles], dim=-1)
    cos, sin = angles.cos(), angles.sin()
    if inverse:
        sin = -sin
    half = head_dim // 2
    as_float = keys.to(torch.float32)
    quarter_turn = torch.cat([-as_float[..., half:], as_float[..., :half]], dim=-1)
    return (as_float * cos + quarter_turn * sin).to(keys.dtype)
