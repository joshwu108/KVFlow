"""One decode step of attention on a latent cache without writing the scores.

The score kernel still hands a score per token back to stock tensor code for
the softmax and the weighted sum of values. Here a program walks its share of
the tokens once and keeps only three running quantities per query head: the
largest score so far, the sum of ``exp(score - largest)``, and the matching
weighted sum of latent values. Whenever a larger score appears the two sums
are scaled down to the new reference, so the result equals an ordinary
softmax.

A single program per head would leave most of the GPU idle, so the tokens are
split into segments. Each program reduces one segment to its three partial
quantities, and a second, tiny kernel merges the segments of a head, divides
by the total and expands the mixed latent value to full width.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from kvflow.attention.kernels.common import (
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
from kvflow.attention.partials import Partials
from kvflow.attention.rope import DEFAULT_ROPE_THETA

# Measured best on an A100: this kernel keeps a tile of keys and a tile of
# values live at once, and runs out of registers with larger tiles or deeper
# load pipelining.
FUSED_BLOCK_N = 32
FUSED_NUM_STAGES = 2


@triton.jit
def _segment_kernel(
    q_ptr, k_ptr, k_scale_ptr, k_shift_ptr, k_table_ptr,
    v_ptr, v_scale_ptr, v_shift_ptr, v_table_ptr,
    u_ptr, mean_ptr, pos_ptr, freq_ptr,
    max_ptr,  # (batch, kv_heads, segments, group)
    sum_ptr,  # (batch, kv_heads, segments, group)
    acc_ptr,  # (batch, kv_heads, segments, group, value_rank)
    tokens, segment_tokens, segments,
    KV_HEADS: tl.constexpr, GROUP: tl.constexpr, HALF: tl.constexpr,
    K_RANK: tl.constexpr, K_BYTES: tl.constexpr, K_GROUPS: tl.constexpr,
    K_CODED: tl.constexpr,
    V_RANK: tl.constexpr, V_BYTES: tl.constexpr, V_GROUPS: tl.constexpr,
    V_CODED: tl.constexpr,
    PRECISION: tl.constexpr, FAST_TRIG: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_KR: tl.constexpr,
    BLOCK_VR: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    sequence_head = tl.program_id(0).to(tl.int64)
    segment = tl.program_id(1).to(tl.int64)
    head = sequence_head % KV_HEADS
    u_lo, u_hi, mean_lo, mean_hi = load_basis(
        u_ptr, mean_ptr, head, K_RANK, HALF, BLOCK_KR, BLOCK_H
    )
    q_lo, q_hi = load_queries(q_ptr, sequence_head, GROUP, HALF, BLOCK_G, BLOCK_H)

    largest = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    total = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_VR], dtype=tl.float32)
    first = segment * segment_tokens
    last = tl.minimum(first + segment_tokens, tokens)
    for start in range(first, last, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < last
        c = load_stored(
            k_ptr, k_scale_ptr, k_shift_ptr, k_table_ptr, sequence_head,
            offs_n, mask_n, tokens, K_RANK, K_BYTES, K_GROUPS, K_CODED, BLOCK_KR,
        )  # fmt: skip
        position, inv_freq = load_rotation(
            pos_ptr, freq_ptr, offs_n, mask_n, HALF, BLOCK_H
        )
        r_lo, r_hi = expand_and_rotate(
            c, u_lo, u_hi, mean_lo, mean_hi, position, inv_freq, PRECISION, FAST_TRIG
        )
        scores = matmul(r_lo, q_lo, PRECISION) + matmul(r_hi, q_hi, PRECISION)
        scores = tl.where(mask_n[:, None], scores, float("-inf"))

        new_largest = tl.maximum(largest, tl.max(scores, axis=0))
        shrink = tl.exp(largest - new_largest)
        weights = tl.exp(scores - new_largest[None, :])  # (BLOCK_N, BLOCK_G)
        v = load_stored(
            v_ptr, v_scale_ptr, v_shift_ptr, v_table_ptr, sequence_head,
            offs_n, mask_n, tokens, V_RANK, V_BYTES, V_GROUPS, V_CODED, BLOCK_VR,
        )  # fmt: skip
        acc = acc * shrink[:, None] + matmul(tl.trans(weights), v, PRECISION)
        total = total * shrink + tl.sum(weights, axis=0)
        largest = new_largest

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < GROUP
    offs_r = tl.arange(0, BLOCK_VR)
    row = (sequence_head * segments + segment) * GROUP + offs_g
    tl.store(max_ptr + row, largest, mask=mask_g)
    tl.store(sum_ptr + row, total, mask=mask_g)
    tl.store(
        acc_ptr + row[:, None] * V_RANK + offs_r[None, :],
        acc,
        mask=mask_g[:, None] & (offs_r < V_RANK)[None, :],
    )


@triton.jit
def _merge_kernel(
    max_ptr, sum_ptr, acc_ptr, u_ptr, mean_ptr,
    out_ptr,  # (batch, kv_heads, group, dim) float32
    segments,
    KV_HEADS: tl.constexpr, GROUP: tl.constexpr, HALF: tl.constexpr,
    V_RANK: tl.constexpr, PRECISION: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_VR: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    sequence_head = tl.program_id(0).to(tl.int64)
    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < GROUP
    offs_r = tl.arange(0, BLOCK_VR)
    mask_acc = mask_g[:, None] & (offs_r < V_RANK)[None, :]

    largest = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    total = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_VR], dtype=tl.float32)
    for segment in range(segments):
        row = (sequence_head * segments + segment) * GROUP + offs_g
        part_largest = tl.load(max_ptr + row, mask=mask_g, other=0.0)
        part_total = tl.load(sum_ptr + row, mask=mask_g, other=1.0)
        part_acc = tl.load(
            acc_ptr + row[:, None] * V_RANK + offs_r[None, :], mask=mask_acc, other=0.0
        )
        new_largest = tl.maximum(largest, part_largest)
        shrink = tl.exp(largest - new_largest)
        part_shrink = tl.exp(part_largest - new_largest)
        acc = acc * shrink[:, None] + part_acc * part_shrink[:, None]
        total = total * shrink + part_total * part_shrink
        largest = new_largest

    mixed = acc / total[:, None]
    u_lo, u_hi, mean_lo, mean_hi = load_basis(
        u_ptr, mean_ptr, sequence_head % KV_HEADS, V_RANK, HALF, BLOCK_VR, BLOCK_H
    )
    offs_d = tl.arange(0, BLOCK_H)
    out = (
        out_ptr
        + (sequence_head * GROUP + offs_g[:, None]) * (2 * HALF)
        + offs_d[None, :]
    )
    mask_out = mask_g[:, None] & (offs_d < HALF)[None, :]
    tl.store(out, matmul(mixed, u_lo, PRECISION) + mean_lo[None, :], mask=mask_out)
    tl.store(
        out + HALF, matmul(mixed, u_hi, PRECISION) + mean_hi[None, :], mask=mask_out
    )


def fused_partials(
    queries: torch.Tensor,
    keys: torch.Tensor | CodedLatents,
    values: torch.Tensor | CodedLatents,
    key_basis: LayerBasis,
    value_basis: LayerBasis,
    key_positions: torch.Tensor,
    query_position: int | None,
    theta: float = DEFAULT_ROPE_THETA,
    block_n: int = FUSED_BLOCK_N,
    precision: int = PRECISION_EXACT,
    segments: int | None = None,
    fast_trig: bool = False,
    **launch: int,
) -> Partials:
    """Reduce every segment of the cache to its partial softmax quantities.

    The value sums are in the latent space of the stored value components.
    """
    launch.setdefault("num_stages", FUSED_NUM_STAGES)
    k, v = Stored.of(keys, key_basis), Stored.of(values, value_basis)
    check_step(queries, k, key_positions)
    if v.lead != k.lead:
        raise ValueError(
            f"Keys {tuple(k.lead)} and values {tuple(v.lead)} differ in shape"
        )
    batch, kv_heads, tokens = k.lead
    device = queries.device
    block_n = fit_block_n(block_n, k.basis.rank, v.basis.rank)
    grouped = prepare_queries(queries, kv_heads, query_position, theta)
    group, half = grouped.shape[2], k.basis.head_dim // 2
    segment_tokens, segments = split_tokens(tokens, segments, batch * kv_heads, block_n)
    shape = (batch, kv_heads, segments, group)
    parts = Partials(
        *(torch.empty(s, device=device) for s in (shape, shape, (*shape, v.basis.rank)))
    )
    run_kernel(
        _segment_kernel, (batch * kv_heads, segments),
        grouped, *k.pointers, *v.pointers,
        k.basis.components.contiguous(), k.basis.mean.contiguous(),
        key_positions.to(device=device, dtype=torch.int32).contiguous(),
        rope_inverse_frequencies(k.basis.head_dim, theta, device),
        parts.largest, parts.total, parts.acc, tokens, segment_tokens, segments,
        KV_HEADS=kv_heads, GROUP=group, HALF=half,
        K_RANK=k.basis.rank, K_BYTES=k.n_bytes, K_GROUPS=k.n_groups, K_CODED=k.coded,
        V_RANK=v.basis.rank, V_BYTES=v.n_bytes, V_GROUPS=v.n_groups, V_CODED=v.coded,
        PRECISION=precision, FAST_TRIG=fast_trig,
        BLOCK_G=block(group), BLOCK_KR=block(k.basis.rank),
        BLOCK_VR=block(v.basis.rank), BLOCK_H=block(half), BLOCK_N=block_n, **launch,
    )  # fmt: skip
    return parts


def merge_partials(
    parts: Partials, value_basis: LayerBasis, precision: int = PRECISION_EXACT
) -> torch.Tensor:
    """Combine segments and expand to full width: ``(batch, query_heads, dim)``.

    ``value_basis`` must hold exactly the components the value sums refer to.
    """
    batch, kv_heads, segments, group, rank = parts.acc.shape
    if rank != value_basis.rank:
        raise ValueError(f"Expected value sums of width {value_basis.rank}, got {rank}")
    half = value_basis.head_dim // 2
    out = torch.empty(
        batch, kv_heads, group, 2 * half, dtype=torch.float32, device=parts.acc.device
    )
    run_kernel(
        _merge_kernel, (batch * kv_heads,),
        parts.largest, parts.total, parts.acc,
        value_basis.components.contiguous(), value_basis.mean.contiguous(), out, segments,
        KV_HEADS=kv_heads, GROUP=group, HALF=half, V_RANK=rank, PRECISION=precision,
        BLOCK_G=block(group), BLOCK_VR=block(rank), BLOCK_H=block(half),
    )  # fmt: skip
    return out.flatten(1, 2)


def fused_attention_triton(
    queries: torch.Tensor,
    keys: torch.Tensor | CodedLatents,
    values: torch.Tensor | CodedLatents,
    key_basis: LayerBasis,
    value_basis: LayerBasis,
    key_positions: torch.Tensor,
    query_position: int | None,
    theta: float = DEFAULT_ROPE_THETA,
    **options: int | None,
) -> torch.Tensor:
    """One decode step on a latent cache; ``(batch, query_heads, dim)``.

    Same contract as
    :func:`kvflow.attention.latent_torch.latent_attention_torch`. ``options``
    are those of :func:`fused_partials`.
    """
    parts = fused_partials(
        queries, keys, values, key_basis, value_basis,
        key_positions, query_position, theta, **options,
    )  # fmt: skip
    stored_values = Stored.of(values, value_basis)
    precision = options.get("precision") or PRECISION_EXACT
    return merge_partials(parts, stored_values.basis, precision).to(queries.dtype)
