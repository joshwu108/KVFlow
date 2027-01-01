"""PyTorch latent attention for one layer, built from stock tensor operations.

This mirrors :mod:`kvflow.attention.latent` for a whole layer at once: a batch
of sequences, every key/value head, and every query head that reads them. It
expands all latent keys to full width, rotates them, and scores them with
ordinary matrix products, so it needs no custom kernel.

It serves two purposes. It is the baseline a fused kernel has to reproduce
number for number, and it is the fallback on machines where such a kernel is
unavailable. Expanding every key costs memory proportional to the uncompressed
cache, which is exactly what a fused kernel avoids.

Tensor layout:

- queries: ``(batch, query_heads, head_dim)``, before positional rotation
- latent keys / values: ``(batch, kv_heads, tokens, rank)``
- key positions: ``(tokens,)``, shared by the batch

Query head ``h`` reads key/value head ``h // group`` where
``group = query_heads // kv_heads``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from kvflow.attention.latent import HeadBasis
from kvflow.attention.rope import DEFAULT_ROPE_THETA, rotate_keys_torch

# Scores and softmax are accumulated in single precision even when the cache
# is stored in half precision, where long sums lose accuracy.
_COMPUTE_DTYPE = torch.float32


@dataclass(frozen=True, eq=False)
class LayerBasis:
    """Bases of all key/value heads of one layer, stacked into tensors."""

    components: torch.Tensor  # (kv_heads, rank, head_dim), rows orthonormal
    mean: torch.Tensor  # (kv_heads, head_dim)

    def __post_init__(self) -> None:
        if self.components.ndim != 3:
            raise ValueError(
                "components must be (kv_heads, rank, head_dim), "
                f"got shape {tuple(self.components.shape)}"
            )
        kv_heads, _, head_dim = self.components.shape
        if self.mean.shape != (kv_heads, head_dim):
            raise ValueError(
                f"mean must have shape ({kv_heads}, {head_dim}), "
                f"got {tuple(self.mean.shape)}"
            )

    @property
    def kv_heads(self) -> int:
        return int(self.components.shape[0])

    @property
    def rank(self) -> int:
        return int(self.components.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.components.shape[2])

    @classmethod
    def from_head_bases(
        cls,
        bases: Sequence[HeadBasis],
        device: torch.device | str | None = None,
        dtype: torch.dtype = _COMPUTE_DTYPE,
    ) -> LayerBasis:
        """Stack per-head bases, padding lower-rank heads with zero directions.

        A zero direction produces a zero coefficient and contributes nothing
        when expanded, so padding changes the stored width but not the result.
        """
        if not bases:
            raise ValueError("Need at least one head basis")
        head_dim = bases[0].head_dim
        if any(basis.head_dim != head_dim for basis in bases):
            raise ValueError("All head bases must share one head_dim")
        rank = max(basis.rank for basis in bases)
        components = np.zeros((len(bases), rank, head_dim))
        for head, basis in enumerate(bases):
            components[head, : basis.rank] = basis.components
        mean = np.stack([basis.mean for basis in bases])
        return cls(
            components=torch.tensor(components, dtype=dtype, device=device),
            mean=torch.tensor(mean, dtype=dtype, device=device),
        )

    def project(self, vectors: torch.Tensor) -> torch.Tensor:
        """Map ``(..., kv_heads, n, head_dim)`` vectors to ``(..., kv_heads, n, rank)``."""
        self._require_shape(vectors, self.head_dim, "head_dim")
        centred = vectors.to(self.components.dtype) - self.mean[:, None, :]
        return centred @ self.components.transpose(-1, -2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Map ``(..., kv_heads, n, rank)`` latents to ``(..., kv_heads, n, head_dim)``."""
        self._require_shape(latents, self.rank, "rank")
        return (
            latents.to(self.components.dtype) @ self.components + self.mean[:, None, :]
        )

    def _require_shape(self, tensor: torch.Tensor, width: int, what: str) -> None:
        if tensor.ndim < 3 or tensor.shape[-3] != self.kv_heads:
            raise ValueError(
                f"Expected {self.kv_heads} key/value heads on axis -3, "
                f"got shape {tuple(tensor.shape)}"
            )
        if tensor.shape[-1] != width:
            raise ValueError(f"Expected {what} {width}, got {tensor.shape[-1]}")


def dense_attention_torch(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_positions: torch.Tensor,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> torch.Tensor:
    """One decode step of ordinary attention on an uncompressed cache.

    ``keys`` and ``values`` are ``(batch, kv_heads, tokens, head_dim)`` before
    positional rotation. Returns ``(batch, query_heads, head_dim)``.
    """
    scores = _grouped_scores(queries, keys, key_positions, query_position, theta)
    mixed = _mix_values(scores, values)
    return mixed.flatten(1, 2).to(queries.dtype)


def latent_scores_torch(
    queries: torch.Tensor,
    key_latents: torch.Tensor,
    key_basis: LayerBasis,
    key_positions: torch.Tensor,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> torch.Tensor:
    """Pre-softmax scores from latent keys, ``(batch, query_heads, tokens)``."""
    keys = key_basis.reconstruct(key_latents)
    scores = _grouped_scores(queries, keys, key_positions, query_position, theta)
    return scores.flatten(1, 2)


def latent_attention_torch(
    queries: torch.Tensor,
    key_latents: torch.Tensor,
    value_latents: torch.Tensor,
    key_basis: LayerBasis,
    value_basis: LayerBasis,
    key_positions: torch.Tensor,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> torch.Tensor:
    """One decode step of attention on a latent cache.

    Returns ``(batch, query_heads, head_dim)`` in the dtype of ``queries``.
    Values are mixed while still latent and expanded once per query head.
    """
    keys = key_basis.reconstruct(key_latents)
    scores = _grouped_scores(queries, keys, key_positions, query_position, theta)
    mixed_latents = _mix_values(scores, value_latents)
    output = value_basis.reconstruct(mixed_latents)
    return output.flatten(1, 2).to(queries.dtype)


def _grouped_scores(
    queries: torch.Tensor,
    keys: torch.Tensor,
    key_positions: torch.Tensor,
    query_position: int,
    theta: float,
) -> torch.Tensor:
    """Scaled, position-rotated scores, ``(batch, kv_heads, group, tokens)``."""
    if queries.ndim != 3:
        raise ValueError(
            "queries must be (batch, query_heads, head_dim), "
            f"got shape {tuple(queries.shape)}"
        )
    batch, query_heads, head_dim = queries.shape
    kv_heads, tokens = keys.shape[1], keys.shape[2]
    if keys.shape[0] != batch:
        raise ValueError(f"Got a batch of {batch} queries for {keys.shape[0]} caches")
    if query_heads % kv_heads != 0:
        raise ValueError(
            f"query_heads ({query_heads}) must be a multiple of kv_heads ({kv_heads})"
        )
    if tokens == 0:
        raise ValueError("Attention needs at least one cached token")
    if key_positions.shape != (tokens,):
        raise ValueError(
            f"Got {key_positions.numel()} positions for {tokens} cached tokens"
        )

    step = torch.tensor([query_position], device=queries.device)
    rotated_queries = rotate_keys_torch(
        queries.to(_COMPUTE_DTYPE).unsqueeze(-2), step, theta
    )
    rotated_keys = rotate_keys_torch(keys.to(_COMPUTE_DTYPE), key_positions, theta)
    grouped_queries = rotated_queries.reshape(batch, kv_heads, -1, head_dim)
    return grouped_queries @ rotated_keys.transpose(-1, -2) / math.sqrt(head_dim)


def _mix_values(scores: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Softmax-weighted sum of ``values`` for every query head."""
    if values.ndim != 4 or values.shape[:3] != scores.shape[:2] + scores.shape[-1:]:
        raise ValueError(
            "Expected values of shape (batch, kv_heads, tokens, width) matching "
            f"the keys, got {tuple(values.shape)}"
        )
    weights = torch.softmax(scores, dim=-1)
    return weights @ values.to(_COMPUTE_DTYPE)
