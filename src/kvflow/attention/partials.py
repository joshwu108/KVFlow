"""Partial softmax results that can be computed apart and merged exactly.

A softmax-weighted sum over tokens does not have to be computed in one go.
Any subset of the tokens can be reduced to three quantities per query head:

- ``largest``: the largest score in the subset,
- ``total``: the sum of ``exp(score - largest)``,
- ``acc``: the sum of ``exp(score - largest) * value``.

Two subsets merge by rescaling both to the larger ``largest`` and adding, and
``acc / total`` of the merged result is the ordinary attention output over all
the tokens. This is what lets a cache be scored in independent segments, and
lets tokens kept uncompressed share one softmax with tokens scored from a
compressed representation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from kvflow.attention.latent_torch import LayerBasis, _grouped_scores
from kvflow.attention.rope import DEFAULT_ROPE_THETA


@dataclass(frozen=True, eq=False)
class Partials:
    """What each segment of tokens contributes to a softmax-weighted sum."""

    largest: torch.Tensor  # (batch, kv_heads, segments, group)
    total: torch.Tensor  # (batch, kv_heads, segments, group)
    acc: torch.Tensor  # (batch, kv_heads, segments, group, width)


def dense_partials(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_positions: torch.Tensor,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> Partials:
    """One segment covering an uncompressed run of tokens.

    ``keys`` and ``values`` are ``(batch, kv_heads, tokens, head_dim)`` before
    positional rotation; the value sum is full width.
    """
    scores = _grouped_scores(queries, keys, key_positions, query_position, theta)
    largest = scores.amax(dim=-1)
    weights = torch.exp(scores - largest[..., None])
    acc = weights @ values.to(weights.dtype)
    return Partials(
        largest.unsqueeze(2), weights.sum(dim=-1).unsqueeze(2), acc.unsqueeze(2)
    )


def latent_partials(
    queries: torch.Tensor,
    key_latents: torch.Tensor,
    value_latents: torch.Tensor,
    key_basis: LayerBasis,
    key_positions: torch.Tensor,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> Partials:
    """One segment covering a run of latent tokens.

    Keys are expanded and rotated only to be scored; values are summed while
    still latent, so the value sum is ``value_rank`` wide and needs
    :func:`expand_partials` before it can be merged with full-width sums.
    """
    keys = key_basis.reconstruct(key_latents)
    scores = _grouped_scores(queries, keys, key_positions, query_position, theta)
    largest = scores.amax(dim=-1)
    weights = torch.exp(scores - largest[..., None])
    acc = weights @ value_latents.to(weights.dtype)
    return Partials(
        largest.unsqueeze(2), weights.sum(dim=-1).unsqueeze(2), acc.unsqueeze(2)
    )


def expand_partials(parts: Partials, value_basis: LayerBasis) -> Partials:
    """Turn latent value sums into full-width ones.

    Every value is ``latent @ basis + mean``, so a weighted sum of values is
    the weighted sum of latents expanded, plus the mean once per unit weight.
    """
    if parts.acc.shape[-1] != value_basis.rank:
        raise ValueError(
            f"Expected value sums of width {value_basis.rank}, "
            f"got {parts.acc.shape[-1]}"
        )
    components = value_basis.components[:, None].to(parts.acc.dtype)
    mean = value_basis.mean[:, None, None, :].to(parts.acc.dtype)
    acc = parts.acc @ components + parts.total[..., None] * mean
    return Partials(parts.largest, parts.total, acc)


def merge_partials_torch(parts: Sequence[Partials]) -> torch.Tensor:
    """Attention output ``(batch, query_heads, width)`` from any set of partials.

    All partials must hold value sums of the same width.
    """
    if not parts:
        raise ValueError("Need at least one partial result")
    largest = torch.cat([part.largest for part in parts], dim=2)
    total = torch.cat([part.total for part in parts], dim=2)
    acc = torch.cat([part.acc for part in parts], dim=2)
    scale = torch.exp(largest - largest.amax(dim=2, keepdim=True))
    merged = (acc * scale[..., None]).sum(dim=2) / (total * scale).sum(dim=2)[..., None]
    return merged.flatten(1, 2)
