"""Building blocks shared by the latent attention kernels.

The ``@triton.jit`` helpers are inlined into whichever kernel calls them. All
of them assume contiguous tensors in the layouts below, so an element is found
from shapes alone:

- queries ``(batch, kv_heads, group, dim)`` float32, rotated and scaled
- basis ``(kv_heads, rank, dim)`` and mean ``(kv_heads, dim)`` float32
- latents ``(batch, kv_heads, tokens, rank)`` float16 or float32
- codes ``(batch, kv_heads, tokens, bytes)`` uint8, with
  scale and shift ``(batch, kv_heads, tokens, groups)`` float16
- code table ``(1 + 4, bytes)`` int32: the group of every byte, then for each
  of a byte's four two-bit planes whether it is the lowest plane of its code

Integer codes are never turned into latents. Each byte is cut into four
two-bit planes, every plane is scaled, and the planes take the place of the
latents in the matrix product, against a basis that has the place values of
the planes folded in (see :mod:`kvflow.codecs.hot`).
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, field

# Decide the floating-point contraction setting explicitly so that results do
# not change, and no warning is raised, when the compiler's default does.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.runtime.errors import OutOfResources

from kvflow.attention.latent_torch import LayerBasis
from kvflow.attention.rope import rotate_keys_torch
from kvflow.codecs.hot import (
    PLANES,
    HotCodes,
    HotLayout,
    decode_hot,
    encode_hot,
    plane_tables,
)

# How matrix products treat their operands.
PRECISION_EXACT = 0  # float32 operands, full precision
PRECISION_TF32 = 1  # float32 operands rounded to a 10-bit mantissa
PRECISION_HALF = 2  # operands cast to float16, sums kept in float32

# Matrix products need an inner dimension of at least this size.
MIN_DOT_SIZE = 16
DEFAULT_BLOCK_N = 64
# Segment sizing, measured on an A100: see split_tokens. The GPU has 108
# processors and fits two programs of these kernels on each at once.
TILES_PER_PROGRAM = 32
PROGRAMS_PER_WAVE = 216
MAX_PROGRAMS = 2048
# Largest tile, in tokens times block width, that fits a program's scratch memory.
MAX_TILE_ELEMENTS = 64 * 128


@triton.jit
def matmul(a, b, PRECISION: tl.constexpr):
    """Matrix product of two float32 blocks under the chosen precision."""
    if PRECISION == 0:
        return tl.dot(a, b, input_precision="ieee")
    elif PRECISION == 1:
        return tl.dot(a, b)
    else:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)


@triton.jit
def load_basis(
    u_ptr,
    mean_ptr,
    head,
    RANK: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Both halves of one head's basis ``(BLOCK_R, BLOCK_H)`` and mean ``(BLOCK_H,)``."""
    offs_r = tl.arange(0, BLOCK_R)
    offs_d = tl.arange(0, BLOCK_H)
    mask_d = offs_d < HALF
    mask = (offs_r < RANK)[:, None] & mask_d[None, :]
    row = u_ptr + (head * RANK + offs_r[:, None]) * (2 * HALF) + offs_d[None, :]
    u_lo = tl.load(row, mask=mask, other=0.0).to(tl.float32)
    u_hi = tl.load(row + HALF, mask=mask, other=0.0).to(tl.float32)
    mean_row = mean_ptr + head * (2 * HALF) + offs_d
    mean_lo = tl.load(mean_row, mask=mask_d, other=0.0).to(tl.float32)
    mean_hi = tl.load(mean_row + HALF, mask=mask_d, other=0.0).to(tl.float32)
    return u_lo, u_hi, mean_lo, mean_hi


@triton.jit
def load_queries(
    q_ptr,
    sequence_head,
    GROUP: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Both halves of one key head's queries, one query per column."""
    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, BLOCK_H)
    mask = (offs_d < HALF)[:, None] & (offs_g < GROUP)[None, :]
    column = q_ptr + (sequence_head * GROUP + offs_g[None, :]) * (2 * HALF)
    q_lo = tl.load(column + offs_d[:, None], mask=mask, other=0.0)
    q_hi = tl.load(column + HALF + offs_d[:, None], mask=mask, other=0.0)
    return q_lo, q_hi


@triton.jit
def load_latents(
    c_ptr,
    sequence_head,
    offs_n,
    mask_n,
    tokens,
    RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Floating-point latents of a tile of tokens, ``(BLOCK_N, BLOCK_R)`` float32."""
    offs_r = tl.arange(0, BLOCK_R)
    row = c_ptr + (sequence_head * tokens + offs_n[:, None]) * RANK + offs_r[None, :]
    mask = mask_n[:, None] & (offs_r < RANK)[None, :]
    return tl.load(row, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def decode_codes(
    code_ptr,
    scale_ptr,
    shift_ptr,
    table_ptr,
    sequence_head,
    offs_n,
    mask_n,
    tokens,
    BYTES: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Scaled two-bit planes of a tile of coded tokens, ``(BLOCK_N, 4 * BLOCK_B)``.

    Column ``4 * byte + plane`` holds ``plane * scale``, plus ``shift`` where
    the plane is the lowest of its code.
    """
    offs_b = tl.arange(0, BLOCK_B)
    mask_b = offs_b < BYTES
    mask = mask_n[:, None] & mask_b[None, :]
    token = sequence_head * tokens + offs_n[:, None]
    raw = tl.load(code_ptr + token * BYTES + offs_b[None, :], mask=mask, other=0).to(
        tl.int32
    )
    header = token * GROUPS + tl.load(table_ptr + offs_b, mask=mask_b, other=0)[None, :]
    scale = tl.load(scale_ptr + header, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + header, mask=mask, other=0.0).to(tl.float32)

    # Single precision on purpose: the same arithmetic in half precision was
    # measured to be slower, since the GPU has no native half-precision adder.
    low_0 = tl.load(table_ptr + BYTES + offs_b, mask=mask_b, other=0).to(tl.float32)
    low_1 = tl.load(table_ptr + 2 * BYTES + offs_b, mask=mask_b, other=0).to(tl.float32)
    low_2 = tl.load(table_ptr + 3 * BYTES + offs_b, mask=mask_b, other=0).to(tl.float32)
    low_3 = tl.load(table_ptr + 4 * BYTES + offs_b, mask=mask_b, other=0).to(tl.float32)
    plane_0 = (raw & 3).to(tl.float32) * scale + shift * low_0[None, :]
    plane_1 = ((raw >> 2) & 3).to(tl.float32) * scale + shift * low_1[None, :]
    plane_2 = ((raw >> 4) & 3).to(tl.float32) * scale + shift * low_2[None, :]
    plane_3 = ((raw >> 6) & 3).to(tl.float32) * scale + shift * low_3[None, :]
    # join() appends an axis of length two, so joining (0, 2) with (1, 3) and
    # flattening puts plane p of byte i at column 4 * i + p.
    stacked = tl.join(tl.join(plane_0, plane_2), tl.join(plane_1, plane_3))
    return tl.reshape(stacked, (offs_n.shape[0], 4 * BLOCK_B))


@triton.jit
def load_stored(
    ptr,
    scale_ptr,
    shift_ptr,
    table_ptr,
    sequence_head,
    offs_n,
    mask_n,
    tokens,
    RANK: tl.constexpr,
    BYTES: tl.constexpr,
    GROUPS: tl.constexpr,
    CODED: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """What multiplies the basis for a tile: latents, or planes when ``CODED``."""
    if CODED:
        return decode_codes(
            ptr, scale_ptr, shift_ptr, table_ptr, sequence_head,
            offs_n, mask_n, tokens, BYTES, GROUPS, BLOCK_R // 4,
        )  # fmt: skip
    else:
        return load_latents(ptr, sequence_head, offs_n, mask_n, tokens, RANK, BLOCK_R)


@triton.jit
def expand_and_rotate(
    c,
    u_lo,
    u_hi,
    mean_lo,
    mean_hi,
    position,
    inv_freq,
    PRECISION: tl.constexpr,
    FAST_TRIG: tl.constexpr,
):
    """Full-width keys from latents, rotated by position; returns both halves.

    Dimension ``j`` of the first half pairs with dimension ``j`` of the second.
    ``FAST_TRIG`` uses the GPU's quicker, slightly less accurate sine and cosine.
    """
    k_lo = matmul(c, u_lo, PRECISION) + mean_lo[None, :]
    k_hi = matmul(c, u_hi, PRECISION) + mean_hi[None, :]
    angle = position[:, None] * inv_freq[None, :]
    if FAST_TRIG:
        cos = libdevice.fast_cosf(angle)
        sin = libdevice.fast_sinf(angle)
    else:
        cos = tl.cos(angle)
        sin = tl.sin(angle)
    return k_lo * cos - k_hi * sin, k_hi * cos + k_lo * sin


@triton.jit
def load_rotation(
    pos_ptr, freq_ptr, offs_n, mask_n, HALF: tl.constexpr, BLOCK_H: tl.constexpr
):
    """Positions of a tile as float32 and the rotation frequencies."""
    offs_d = tl.arange(0, BLOCK_H)
    position = tl.load(pos_ptr + offs_n, mask=mask_n, other=0).to(tl.float32)
    inv_freq = tl.load(freq_ptr + offs_d, mask=offs_d < HALF, other=0.0)
    return position, inv_freq


def run_kernel(kernel, grid: tuple[int, ...], *args, **options) -> None:
    """Launch ``kernel``, shrinking its appetite for scratch memory if needed.

    The compiler stages blocks in a small per-program scratch memory: upcoming
    loads (``num_stages`` tiles deep) and the operands of matrix products.
    When that does not fit, pipelining is dropped first and the tile is then
    halved. Segments are whole tiles of the original size, so they stay whole
    tiles of a halved one and the grid does not change.
    """
    while True:
        try:
            kernel[grid](*args, **options)
            return
        except OutOfResources:
            if options.get("num_stages") != 1:
                options = {**options, "num_stages": 1}
            elif options.get("BLOCK_N", 0) > MIN_DOT_SIZE:
                options = {**options, "BLOCK_N": options["BLOCK_N"] // 2}
            else:
                raise


def fit_block_n(block_n: int, *widths: int) -> int:
    """Shrink the tile so that a tile of the widest block still fits.

    A program keeps a ``block_n`` by ``width`` block in its scratch memory for
    each matrix product. Wide blocks (many planes of coded bytes) only fit
    with fewer tokens per tile.
    """
    if block_n <= 0 or block_n & (block_n - 1):
        raise ValueError(f"block_n must be a power of two, got {block_n}")
    widest = max(block(width) for width in widths)
    return max(MIN_DOT_SIZE, min(block_n, MAX_TILE_ELEMENTS // widest))


def split_tokens(
    tokens: int, segments: int | None, sequence_heads: int, block_n: int
) -> tuple[int, int]:
    """Tokens per segment (a whole number of tiles) and the segment count.

    Two measured effects set the count when the caller does not. Every
    program pays a fixed price before its first tile (it reads the head's
    basis and the queries), so programs get at least
    :data:`TILES_PER_PROGRAM` tiles where the cache is long enough. And the
    GPU runs :data:`PROGRAMS_PER_WAVE` programs at a time: a count just above
    a multiple of that leaves a nearly empty last wave, so the count is
    rounded down to a whole number of waves.
    """
    tiles = triton.cdiv(tokens, block_n)
    if segments is None:
        programs = sequence_heads * tiles // TILES_PER_PROGRAM
        programs = min(max(programs, PROGRAMS_PER_WAVE), MAX_PROGRAMS)
        programs -= programs % PROGRAMS_PER_WAVE
        segments = max(1, programs // sequence_heads)
    segments = min(segments, tiles)
    segment_tokens = triton.cdiv(triton.cdiv(tokens, segments), block_n) * block_n
    return segment_tokens, triton.cdiv(tokens, segment_tokens)


def block(size: int) -> int:
    """Smallest block that holds ``size`` entries and satisfies the product minimum."""
    return max(MIN_DOT_SIZE, triton.next_power_of_2(size))


@functools.lru_cache(maxsize=32)
def rope_inverse_frequencies(
    head_dim: int, theta: float, device: torch.device
) -> torch.Tensor:
    """The ``head_dim / 2`` rotation frequencies, matching the reference."""
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    return 1.0 / (theta ** (exponent / head_dim))


def prepare_queries(
    queries: torch.Tensor, kv_heads: int, query_position: int | None, theta: float
) -> torch.Tensor:
    """Rotate and scale queries; returns ``(batch, kv_heads, group, dim)`` float32.

    With ``query_position`` of ``None`` the queries are taken to be the result
    of an earlier call and are passed through, which saves a decode loop from
    repeating the rotation for every layer's kernel.
    """
    if query_position is None:
        if queries.ndim != 4 or queries.shape[1] != kv_heads:
            raise ValueError(
                "prepared queries must be (batch, kv_heads, group, head_dim), "
                f"got shape {tuple(queries.shape)}"
            )
        return queries.float().contiguous()
    if queries.ndim != 3:
        raise ValueError(
            "queries must be (batch, query_heads, head_dim), "
            f"got shape {tuple(queries.shape)}"
        )
    batch, query_heads, head_dim = queries.shape
    if query_heads % kv_heads != 0:
        raise ValueError(
            f"query_heads ({query_heads}) must be a multiple of kv_heads ({kv_heads})"
        )
    step = torch.tensor([query_position], device=queries.device)
    rotated = rotate_keys_torch(queries.float().unsqueeze(-2), step, theta)
    scaled = rotated / math.sqrt(head_dim)
    return scaled.reshape(batch, kv_heads, -1, head_dim).contiguous()


@dataclass(frozen=True, eq=False)
class CodedLatents:
    """Integer-coded latents of one layer, laid out for the kernels."""

    codes: torch.Tensor  # (batch, kv_heads, tokens, bytes) uint8
    scale: torch.Tensor  # (batch, kv_heads, tokens, groups) float16
    shift: torch.Tensor  # (batch, kv_heads, tokens, groups) float16
    table: torch.Tensor  # (1 + PLANES, bytes) int32
    weights: torch.Tensor  # (planes, rank) float32, zero rows for padding bytes
    layout: HotLayout
    _plane_bases: dict = field(default_factory=dict, repr=False)

    @property
    def tokens(self) -> int:
        return int(self.codes.shape[2])

    def plane_basis(self, basis: LayerBasis) -> LayerBasis:
        """``basis`` with the place values of the planes folded in.

        Planes times this basis, plus its mean, gives full-width vectors. The
        product is computed once per basis and kept.
        """
        if basis.rank != self.weights.shape[1]:
            raise ValueError(f"Expected rank {self.weights.shape[1]}, got {basis.rank}")
        key = id(basis)
        if key not in self._plane_bases:
            folded = self.weights.to(basis.components.dtype) @ basis.components
            self._plane_bases[key] = (
                basis,
                LayerBasis(folded.contiguous(), basis.mean),
            )
        return self._plane_bases[key][1]

    def decode(self) -> torch.Tensor:
        """Reference decode to float32 latents ``(batch, kv_heads, tokens, rank)``."""
        batch, kv_heads, tokens, _ = self.codes.shape
        flat = HotCodes(
            codes=self.codes.flatten(0, 2).cpu().numpy(),
            scale=self.scale.flatten(0, 2).cpu().numpy(),
            shift=self.shift.flatten(0, 2).cpu().numpy(),
        )
        latents = decode_hot(flat, self.layout)
        shaped = latents.reshape(batch, kv_heads, tokens, -1)
        return torch.from_numpy(shaped).to(self.codes.device)


def layout_tensors(layout: HotLayout, device: torch.device) -> tuple[torch.Tensor, ...]:
    """The kernel's code table and padded plane weights for ``layout``."""
    tables = plane_tables(layout)
    table = np.concatenate([tables.byte_group[None], tables.lowest.T.astype(np.int32)])
    padded_bytes = max(
        MIN_DOT_SIZE // PLANES, triton.next_power_of_2(layout.bytes_per_token)
    )
    weights = np.zeros((padded_bytes * PLANES, layout.num_components), dtype=np.float32)
    weights[: tables.weights.shape[0]] = tables.weights
    return (
        torch.from_numpy(table.astype(np.int32)).to(device).contiguous(),
        torch.from_numpy(weights).to(device),
    )


def code_latents(latents: torch.Tensor, layout: HotLayout) -> CodedLatents:
    """Quantize ``(batch, kv_heads, tokens, rank)`` latents with the reference coder."""
    if latents.ndim != 4 or latents.shape[-1] != layout.num_components:
        raise ValueError(
            f"Expected (batch, kv_heads, tokens, {layout.num_components}) latents, "
            f"got {tuple(latents.shape)}"
        )
    lead = latents.shape[:3]
    hot = encode_hot(latents.flatten(0, 2).float().cpu().numpy(), layout)
    device = latents.device
    table, weights = layout_tensors(layout, device)
    return CodedLatents(
        codes=torch.from_numpy(hot.codes).to(device).reshape(*lead, -1).contiguous(),
        scale=torch.from_numpy(hot.scale).to(device).reshape(*lead, -1).contiguous(),
        shift=torch.from_numpy(hot.shift).to(device).reshape(*lead, -1).contiguous(),
        table=table,
        weights=weights,
        layout=layout,
    )


@dataclass(frozen=True, eq=False)
class Stored:
    """Latents as the kernels take them, whether floating-point or coded."""

    pointers: tuple[torch.Tensor, ...]  # data, scale, shift, table
    basis: LayerBasis  # what the kernel multiplies the stored rows with
    n_bytes: int
    n_groups: int
    coded: bool

    @property
    def lead(self) -> torch.Size:
        """``(batch, kv_heads, tokens)``."""
        return self.pointers[0].shape[:3]

    @classmethod
    def of(cls, latents: torch.Tensor | CodedLatents, basis: LayerBasis) -> Stored:
        if isinstance(latents, CodedLatents):
            layout = latents.layout
            pointers = (latents.codes, latents.scale, latents.shift, latents.table)
            planes = latents.plane_basis(basis)
            return cls(
                pointers, planes, layout.bytes_per_token, len(layout.groups), True
            )
        if latents.ndim != 4 or latents.shape[1] != basis.kv_heads:
            raise ValueError(
                "latents must be (batch, kv_heads, tokens, rank), "
                f"got shape {tuple(latents.shape)}"
            )
        if latents.shape[-1] != basis.rank:
            raise ValueError(f"Expected rank {basis.rank}, got {latents.shape[-1]}")
        data = latents.contiguous()
        return cls((data,) * 4, basis, 0, 0, False)


def check_step(queries: torch.Tensor, stored: Stored, positions: torch.Tensor) -> None:
    """Validate one decode step's queries and positions against the cache."""
    batch, kv_heads, tokens = stored.lead
    basis = stored.basis
    if kv_heads != basis.kv_heads:
        raise ValueError(f"Expected {basis.kv_heads} key heads, got {kv_heads}")
    if queries.shape[0] != batch or queries.shape[-1] != basis.head_dim:
        raise ValueError(
            f"queries {tuple(queries.shape)} do not match a batch of {batch} "
            f"caches of width {basis.head_dim}"
        )
    if tokens == 0:
        raise ValueError("Attention needs at least one cached token")
    if positions.shape != (tokens,):
        raise ValueError(
            f"Got {positions.numel()} positions for {tokens} cached tokens"
        )
