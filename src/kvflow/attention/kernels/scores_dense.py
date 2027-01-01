"""Dot-product scores between one query and every cached key, as a GPU kernel.

This is the simplest kernel in the package and exists to pin down the
mechanics the others share: a grid of programs, pointer arithmetic with
strides, and masks for the partly filled last tile.

Each program handles one head and one tile of ``block_n`` consecutive tokens.
It reads the head's query and the tile's keys, and writes one score per token.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

DEFAULT_BLOCK_N = 64


@triton.jit
def _scores_kernel(
    q_ptr,
    k_ptr,
    out_ptr,
    stride_q_h,
    stride_k_h,
    stride_k_n,
    stride_out_h,
    tokens,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    offs_n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < tokens
    mask_d = offs_d < DIM

    q = tl.load(q_ptr + head * stride_q_h + offs_d, mask=mask_d, other=0.0)
    k = tl.load(
        k_ptr + head * stride_k_h + offs_n[:, None] * stride_k_n + offs_d[None, :],
        mask=mask_n[:, None] & mask_d[None, :],
        other=0.0,
    )
    scores = tl.sum(k.to(tl.float32) * q.to(tl.float32)[None, :], axis=1)
    tl.store(out_ptr + head * stride_out_h + offs_n, scores, mask=mask_n)


def dense_scores_triton(
    queries: torch.Tensor, keys: torch.Tensor, block_n: int = DEFAULT_BLOCK_N
) -> torch.Tensor:
    """Scores ``queries[h] . keys[h, n]`` as float32, shape ``(heads, tokens)``.

    ``queries`` is ``(heads, dim)`` and ``keys`` is ``(heads, tokens, dim)``.
    The last axis of both must be contiguous in memory; the other axes may be
    strided views.
    """
    if queries.ndim != 2 or keys.ndim != 3:
        raise ValueError(
            "Expected queries (heads, dim) and keys (heads, tokens, dim), got "
            f"{tuple(queries.shape)} and {tuple(keys.shape)}"
        )
    heads, tokens, dim = keys.shape
    if queries.shape != (heads, dim):
        raise ValueError(
            f"queries must have shape ({heads}, {dim}), got {tuple(queries.shape)}"
        )
    if tokens == 0:
        raise ValueError("Attention needs at least one cached token")
    if block_n <= 0 or block_n & (block_n - 1):
        raise ValueError(f"block_n must be a power of two, got {block_n}")
    if queries.stride(-1) != 1 or keys.stride(-1) != 1:
        raise ValueError("The last axis of queries and keys must be contiguous")

    out = torch.empty(heads, tokens, dtype=torch.float32, device=keys.device)
    grid = (heads, triton.cdiv(tokens, block_n))
    _scores_kernel[grid](
        queries,
        keys,
        out,
        queries.stride(0),
        keys.stride(0),
        keys.stride(1),
        out.stride(0),
        tokens,
        DIM=dim,
        BLOCK_D=triton.next_power_of_2(dim),
        BLOCK_N=block_n,
    )
    return out
