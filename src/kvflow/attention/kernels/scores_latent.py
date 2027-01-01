"""Attention scores straight from latent keys, as one fused GPU kernel.

A latent key is a short coefficient vector. Scoring it needs three steps:
expand it to full width with the head's basis, rotate it by its position, and
take dot products with the queries. Stock tensor code writes the full-width
keys to memory between those steps, which costs as much memory traffic as an
uncompressed cache. Here one program does all three for a tile of tokens and
only ever writes the scores.

Each program handles one sequence, one key head and one segment of tokens,
walking the segment a tile at a time and scoring every tile against every
query head sharing the key head. A program reads the head's basis once and
reuses it for all of its tiles, which is why a program covers many tiles
rather than one. Latents are read either as floating-point numbers or as
packed integer codes.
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
    check_step,
    expand_and_rotate,
    fit_block_n,
    load_basis,
    load_queries,
    load_rotation,
    load_stored,
    matmul,
    prepare_queries,
    rope_inverse_frequencies,
    run_kernel,
    split_tokens,
)
from kvflow.attention.latent_torch import LayerBasis
from kvflow.attention.rope import DEFAULT_ROPE_THETA


@triton.jit
def _scores_kernel(
    q_ptr,
    c_ptr,  # latents, or packed codes when CODED
    scale_ptr,
    shift_ptr,
    table_ptr,
    u_ptr,
    mean_ptr,
    pos_ptr,
    freq_ptr,
    out_ptr,  # (batch, kv_heads, group, tokens) float32
    tokens,
    segment_tokens,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    RANK: tl.constexpr,
    HALF: tl.constexpr,
    BYTES: tl.constexpr,
    GROUPS: tl.constexpr,
    CODED: tl.constexpr,
    PRECISION: tl.constexpr,
    FAST_TRIG: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    sequence_head = tl.program_id(0).to(tl.int64)
    segment = tl.program_id(1).to(tl.int64)
    head = sequence_head % KV_HEADS
    u_lo, u_hi, mean_lo, mean_hi = load_basis(
        u_ptr, mean_ptr, head, RANK, HALF, BLOCK_R, BLOCK_H
    )
    q_lo, q_hi = load_queries(q_ptr, sequence_head, GROUP, HALF, BLOCK_G, BLOCK_H)
    offs_g = tl.arange(0, BLOCK_G)
    out_row = out_ptr + (sequence_head * GROUP + offs_g[None, :]) * tokens

    first = segment * segment_tokens
    last = tl.minimum(first + segment_tokens, tokens)
    for start in range(first, last, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < last
        c = load_stored(
            c_ptr, scale_ptr, shift_ptr, table_ptr, sequence_head,
            offs_n, mask_n, tokens, RANK, BYTES, GROUPS, CODED, BLOCK_R,
        )  # fmt: skip
        position, inv_freq = load_rotation(
            pos_ptr, freq_ptr, offs_n, mask_n, HALF, BLOCK_H
        )
        r_lo, r_hi = expand_and_rotate(
            c, u_lo, u_hi, mean_lo, mean_hi, position, inv_freq, PRECISION, FAST_TRIG
        )
        scores = matmul(r_lo, q_lo, PRECISION) + matmul(r_hi, q_hi, PRECISION)
        tl.store(
            out_row + offs_n[:, None],
            scores,
            mask=mask_n[:, None] & (offs_g < GROUP)[None, :],
        )


def latent_scores_triton(
    queries: torch.Tensor,
    key_latents: torch.Tensor | CodedLatents,
    key_basis: LayerBasis,
    key_positions: torch.Tensor,
    query_position: int | None,
    theta: float = DEFAULT_ROPE_THETA,
    block_n: int = DEFAULT_BLOCK_N,
    precision: int = PRECISION_EXACT,
    fast_trig: bool = False,
    segments: int | None = None,
    **launch: int,
) -> torch.Tensor:
    """Pre-softmax scores from latent keys, ``(batch, query_heads, tokens)``.

    Same contract as :func:`kvflow.attention.latent_torch.latent_scores_torch`,
    but full-width keys are never written to memory. Integer-coded latents are
    turned into numbers inside the kernel, a tile at a time, and give the
    scores of ``key_latents.decode()``. ``precision`` trades accuracy of the
    matrix products for speed; ``launch`` passes compiler options such as
    ``num_warps`` through.
    """
    stored = Stored.of(key_latents, key_basis)
    check_step(queries, stored, key_positions)
    batch, kv_heads, tokens = stored.lead
    basis = stored.basis
    device = queries.device
    block_n = fit_block_n(block_n, basis.rank)
    grouped = prepare_queries(queries, kv_heads, query_position, theta)
    group, half = grouped.shape[2], basis.head_dim // 2
    positions = key_positions.to(device=device, dtype=torch.int32).contiguous()
    inv_freq = rope_inverse_frequencies(basis.head_dim, theta, device)
    out = torch.empty(
        batch, kv_heads, group, tokens, dtype=torch.float32, device=device
    )
    segment_tokens, segments = split_tokens(tokens, segments, batch * kv_heads, block_n)
    run_kernel(
        _scores_kernel, (batch * kv_heads, segments),
        grouped, *stored.pointers, basis.components.contiguous(), basis.mean.contiguous(),
        positions, inv_freq, out, tokens, segment_tokens,
        KV_HEADS=kv_heads, GROUP=group, RANK=basis.rank, HALF=half,
        BYTES=stored.n_bytes, GROUPS=stored.n_groups, CODED=stored.coded,
        PRECISION=precision, FAST_TRIG=fast_trig, BLOCK_G=block(group), BLOCK_R=block(basis.rank),
        BLOCK_H=block(half), BLOCK_N=block_n, **launch,
    )  # fmt: skip
    return out.flatten(1, 2)
