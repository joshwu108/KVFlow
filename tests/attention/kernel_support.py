"""Shared fixtures for the GPU kernel tests: synthetic caches and bases."""

from __future__ import annotations

import os

# Decide the floating-point contraction setting explicitly so that results do
# not change, and no warning is raised, when the compiler's default does.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch

from kvflow.attention.latent_torch import LayerBasis

DEVICE = torch.device("cuda")
THETA = 10_000.0


def random_basis(kv_heads: int, rank: int, head_dim: int, seed: int = 0) -> LayerBasis:
    """A basis with orthonormal rows and a non-zero mean for every head."""
    generator = torch.Generator().manual_seed(seed)
    square = torch.randn(kv_heads, head_dim, head_dim, generator=generator)
    components = torch.linalg.qr(square)[0].transpose(1, 2)[:, :rank].contiguous()
    mean = torch.randn(kv_heads, head_dim, generator=generator)
    return LayerBasis(components=components.to(DEVICE), mean=mean.to(DEVICE))


def random_cache(
    batch: int,
    kv_heads: int,
    group: int,
    tokens: int,
    rank: int,
    head_dim: int,
    seed: int = 0,
    first_position: int = 0,
) -> dict:
    """Queries, latent keys and values, and positions for one decode step."""
    generator = torch.Generator().manual_seed(seed + 1)
    queries = torch.randn(batch, kv_heads * group, head_dim, generator=generator)
    latents = torch.randn(batch, kv_heads, tokens, rank, generator=generator)
    value_latents = torch.randn(batch, kv_heads, tokens, rank, generator=generator)
    positions = torch.arange(first_position, first_position + tokens)
    return {
        "queries": queries.to(DEVICE),
        "key_latents": latents.to(DEVICE),
        "value_latents": value_latents.to(DEVICE),
        "key_positions": positions.to(DEVICE),
        "query_position": first_position + tokens,
    }
