"""Softmax-weighted sum of latent values, as a GPU kernel.

Given attention weights for every cached token, the output of a head is the
weighted sum of its values. With latent values the sum can be taken over the
short latent vectors and expanded to full width once at the end. With
floating-point latents a stock matrix product already does that; this kernel
matters when values are stored as integer codes, which it turns into numbers
a tile at a time instead of decoding the whole cache to memory first.

Tokens are split into segments. Each program sums one segment for every query
head of its key head; the per-segment sums are added up afterwards.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from kvflow.attention.kernels.common import (
    DEFAULT_BLOCK_N,
    PRECISION_EXACT,
    CodedLatents,
    Stored,
    block,
    fit_block_n,
    load_stored,
    matmul,
    run_kernel,
    split_tokens,
)
from kvflow.attention.latent_torch import LayerBasis


@triton.jit
def _values_kernel(
    w_ptr,  # (batch, kv_heads, group, tokens) float32
    v_ptr, scale_ptr, shift_ptr, table_ptr,
    out_ptr,  # (batch, kv_heads, segments, group, rank) float32
    tokens, segment_tokens, segments,
    GROUP: tl.constexpr, RANK: tl.constexpr, BYTES: tl.constexpr,
    GROUPS: tl.constexpr, CODED: tl.constexpr, PRECISION: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    sequence_head = tl.program_id(0).to(tl.int64)
    segment = tl.program_id(1).to(tl.int64)
    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < GROUP
    w_row = w_ptr + (sequence_head * GROUP + offs_g[:, None]) * tokens

    acc = tl.zeros([BLOCK_G, BLOCK_R], dtype=tl.float32)
    first = segment * segment_tokens
    last = tl.minimum(first + segment_tokens, tokens)
    for start in range(first, last, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < last
        weights = tl.load(
            w_row + offs_n[None, :], mask=mask_g[:, None] & mask_n[None, :], other=0.0
        )
        v = load_stored(
            v_ptr, scale_ptr, shift_ptr, table_ptr, sequence_head,
            offs_n, mask_n, tokens, RANK, BYTES, GROUPS, CODED, BLOCK_R,
        )  # fmt: skip
        acc += matmul(weights, v, PRECISION)

    offs_r = tl.arange(0, BLOCK_R)
    row = (sequence_head * segments + segment) * GROUP + offs_g
    tl.store(
        out_ptr + row[:, None] * RANK + offs_r[None, :],
        acc,
        mask=mask_g[:, None] & (offs_r < RANK)[None, :],
    )


def mix_values_triton(
    weights: torch.Tensor,
    values: torch.Tensor | CodedLatents,
    value_basis: LayerBasis,
    block_n: int = DEFAULT_BLOCK_N,
    precision: int = PRECISION_EXACT,
    segments: int | None = None,
    **launch: int,
) -> torch.Tensor:
    """Attention output from weights and latent values.

    ``weights`` is ``(batch, query_heads, tokens)`` and sums to one over
    tokens. Returns ``(batch, query_heads, dim)`` float32.
    """
    stored = Stored.of(values, value_basis)
    batch, kv_heads, tokens = stored.lead
    if weights.ndim != 3 or weights.shape[0] != batch or weights.shape[2] != tokens:
        raise ValueError(
            f"weights {tuple(weights.shape)} do not match {batch} caches of "
            f"{tokens} tokens"
        )
    if weights.shape[1] % kv_heads != 0:
        raise ValueError(
            f"query_heads ({weights.shape[1]}) must be a multiple of "
            f"kv_heads ({kv_heads})"
        )
    group, rank = weights.shape[1] // kv_heads, stored.basis.rank
    block_n = fit_block_n(block_n, rank)
    segment_tokens, segments = split_tokens(tokens, segments, batch * kv_heads, block_n)
    sums = torch.empty(
        batch,
        kv_heads,
        segments,
        group,
        rank,
        dtype=torch.float32,
        device=weights.device,
    )
    run_kernel(
        _values_kernel, (batch * kv_heads, segments),
        weights.float().contiguous(), *stored.pointers, sums,
        tokens, segment_tokens, segments,
        GROUP=group, RANK=rank, BYTES=stored.n_bytes, GROUPS=stored.n_groups,
        CODED=stored.coded, PRECISION=precision,
        BLOCK_G=block(group), BLOCK_R=block(rank), BLOCK_N=block_n, **launch,
    )  # fmt: skip
    return stored.basis.reconstruct(sums.sum(dim=2)).flatten(1, 2)
