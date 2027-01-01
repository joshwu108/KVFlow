"""Time one decode step of attention under different kernel fusion strategies.

Every strategy computes the same thing: the attention output of one new token
over a cache of ``tokens`` earlier tokens, for one layer. They differ in how
the cache is stored and in how much of the work happens inside one GPU kernel:

- ``dense``            uncompressed half-precision cache, stock matrix products
- ``dense_sdpa``       the same cache through PyTorch's built-in attention
- ``unfused``          compressed cache, stock PyTorch: decode, expand, rotate,
                       score, softmax, mix values, each as its own operation
- ``scores``           one kernel decodes, expands, rotates and scores the
                       keys; softmax and the value sum stay in PyTorch
- ``scores_values``    as above, plus a second kernel for the value sum
- ``fused``            one kernel does everything per segment of tokens, a
                       tiny second kernel merges the segments

Tensors are synthetic but shaped like a real model's cache, so timings are
valid while outputs are meaningless. Each strategy is also checked against
``unfused`` on the same inputs before it is timed.

Example:

    python benchmarks/bench_decode_kernel.py \\
        --out artifacts/qwen-r1-1.5b/results/kernel_bench.json
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from triton.runtime.errors import OutOfResources

from kvflow.attention.kernels.common import (
    PRECISION_EXACT,
    PRECISION_HALF,
    PRECISION_TF32,
    CodedLatents,
    layout_tensors,
    prepare_queries,
)
from kvflow.attention.kernels.decode_fused import fused_attention_triton
from kvflow.attention.kernels.scores_latent import latent_scores_triton
from kvflow.attention.kernels.values_latent import mix_values_triton
from kvflow.attention.latent_torch import LayerBasis
from kvflow.attention.rope import rotate_keys_torch
from kvflow.calibration.bit_allocation import QuantGroup
from kvflow.codecs.hot import HotLayout

logger = logging.getLogger("bench_decode_kernel")

THETA = 10_000.0
DEVICE = torch.device("cuda")
PRECISIONS = {"exact": PRECISION_EXACT, "tf32": PRECISION_TF32, "half": PRECISION_HALF}
# (kv_heads, query heads per kv head, head_dim)
MODELS = {"qwen-1.5b": (2, 6, 128), "llama-8b": (8, 4, 128)}
# Used when no measured layout is supplied: 8, 4 and 2 bits over 80 components.
FALLBACK_GROUPS = ((0, 16, 8), (16, 32, 4), (48, 32, 2))

Strategy = Callable[[], torch.Tensor]


@dataclass(frozen=True, eq=False)
class Workload:
    """One decode step's inputs in every storage format being compared."""

    queries: torch.Tensor  # (batch, kv_heads, group, dim) float32, rotated and scaled
    positions: torch.Tensor  # (tokens,) int32
    key_basis: LayerBasis
    value_basis: LayerBasis
    key_latents: torch.Tensor | CodedLatents
    value_latents: torch.Tensor | CodedLatents
    dense_keys: torch.Tensor  # (batch, kv_heads, tokens, dim) float16, rotated
    dense_values: torch.Tensor  # (batch, kv_heads, tokens, dim) float16

    @property
    def tokens(self) -> int:
        return int(self.positions.numel())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen-1.5b")
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 16384, 65536])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--format", choices=("float", "coded"), default="coded")
    parser.add_argument("--rank", type=int, default=64, help="rank of float latents")
    parser.add_argument(
        "--layouts", type=Path, help="JSON written by evaluate_kernel_path.py"
    )
    parser.add_argument("--layout-layer", type=int, default=14)
    parser.add_argument("--layout-ratio", default="6x")
    parser.add_argument("--precision", choices=sorted(PRECISIONS), default="half")
    parser.add_argument("--exact-trig", action="store_true")
    parser.add_argument("--strategies", nargs="+", default=None)
    parser.add_argument("--sweep", action="store_true", help="also vary kernel options")
    parser.add_argument("--reps", type=int, default=30)
    return parser.parse_args()


def load_layouts(args: argparse.Namespace, dim: int) -> tuple[HotLayout, HotLayout]:
    """Key and value code layouts: measured ones if given, else a fixed mix."""
    if args.layouts is None:
        groups = tuple(QuantGroup(*group) for group in FALLBACK_GROUPS)
        return HotLayout.from_groups(groups, dim), HotLayout.from_groups(groups, dim)
    stored = json.loads(args.layouts.read_text())["layouts"][args.layout_layer]
    return tuple(
        HotLayout.from_groups(
            tuple(QuantGroup(*g) for g in stored[f"{kind}_{args.layout_ratio}"]), dim
        )
        for kind in ("k", "v")
    )


def random_basis(kv_heads: int, rank: int, dim: int, seed: int) -> LayerBasis:
    generator = torch.Generator().manual_seed(seed)
    square = torch.randn(kv_heads, dim, dim, generator=generator)
    components = torch.linalg.qr(square)[0].transpose(1, 2)[:, :rank].contiguous()
    mean = torch.randn(kv_heads, dim, generator=generator) * 0.1
    return LayerBasis(components.to(DEVICE), mean.to(DEVICE))


def random_codes(lead: tuple[int, int, int], layout: HotLayout) -> CodedLatents:
    """Random bytes with plausible headers; fast to make for very long caches."""
    groups = len(layout.groups)
    table, weights = layout_tensors(layout, DEVICE)
    codes = torch.randint(
        0, 256, (*lead, layout.bytes_per_token), dtype=torch.uint8, device=DEVICE
    )
    scale = torch.rand(*lead, groups, device=DEVICE).mul_(0.02).half()
    shift = torch.randn(*lead, groups, device=DEVICE).mul_(0.5).half()
    return CodedLatents(codes, scale, shift, table, weights, layout)


_GATHER_TABLES: dict[int, tuple[torch.Tensor, ...]] = {}


def decode_codes_torch(coded: CodedLatents) -> torch.Tensor:
    """Stock-PyTorch decode of integer codes to float16 latents of the kept rows."""
    layout = coded.layout
    if id(layout) not in _GATHER_TABLES:
        rows = (layout.byte_index, layout.bit_shift, layout.bit_mask, layout.group_id)
        _GATHER_TABLES[id(layout)] = tuple(
            torch.from_numpy(r).to(DEVICE).long() for r in rows
        )
    byte_index, bit_shift, bit_mask, group_id = _GATHER_TABLES[id(layout)]
    code = (coded.codes[..., byte_index] >> bit_shift.to(torch.uint8)) & bit_mask.to(
        torch.uint8
    )
    return code.half() * coded.scale[..., group_id] + coded.shift[..., group_id]


def as_latents(stored: torch.Tensor | CodedLatents) -> torch.Tensor:
    return decode_codes_torch(stored) if isinstance(stored, CodedLatents) else stored


_KEPT_BASES: dict[tuple[int, int], LayerBasis] = {}


def kept(stored: torch.Tensor | CodedLatents, basis: LayerBasis) -> LayerBasis:
    """``basis`` restricted to the components that ``stored`` keeps."""
    if not isinstance(stored, CodedLatents):
        return basis
    key = (id(stored.layout), id(basis))
    if key not in _KEPT_BASES:
        rows = torch.from_numpy(stored.layout.kept).to(DEVICE).long()
        _KEPT_BASES[key] = LayerBasis(
            basis.components[:, rows].contiguous(), basis.mean
        )
    return _KEPT_BASES[key]


def build_workload(args: argparse.Namespace, batch: int, tokens: int) -> Workload:
    kv_heads, group, dim = MODELS[args.model]
    lead = (batch, kv_heads, tokens)
    _GATHER_TABLES.clear()  # keyed by object identity, which a new workload may reuse
    _KEPT_BASES.clear()
    positions = torch.arange(tokens, device=DEVICE, dtype=torch.int32)
    raw_queries = torch.randn(batch, kv_heads * group, dim, device=DEVICE)
    queries = prepare_queries(raw_queries, kv_heads, tokens, THETA)
    if args.format == "coded":
        key_layout, value_layout = load_layouts(args, dim)
        key_basis, value_basis = random_basis(kv_heads, dim, dim, 1), random_basis(
            kv_heads, dim, dim, 2
        )
        keys, values = random_codes(lead, key_layout), random_codes(lead, value_layout)
    else:
        key_basis = random_basis(kv_heads, args.rank, dim, 1)
        value_basis = random_basis(kv_heads, args.rank, dim, 2)
        keys = torch.randn(*lead, args.rank, device=DEVICE).mul_(0.3).half()
        values = torch.randn(*lead, args.rank, device=DEVICE).half()
    dense_keys = torch.empty(*lead, dim, dtype=torch.float16, device=DEVICE)
    dense_values = torch.empty_like(dense_keys)
    for row in range(batch):  # one sequence at a time keeps the temporaries small
        full = kept(keys, key_basis).reconstruct(as_latents(_row(keys, row)).float())
        dense_keys[row] = rotate_keys_torch(full, positions, THETA)[0].half()
        full = kept(values, value_basis).reconstruct(
            as_latents(_row(values, row)).float()
        )
        dense_values[row] = full[0].half()
    return Workload(
        queries,
        positions,
        key_basis,
        value_basis,
        keys,
        values,
        dense_keys,
        dense_values,
    )


def _row(stored: torch.Tensor | CodedLatents, row: int) -> torch.Tensor | CodedLatents:
    if not isinstance(stored, CodedLatents):
        return stored[row : row + 1]
    one = slice(row, row + 1)
    return CodedLatents(
        stored.codes[one], stored.scale[one], stored.shift[one],
        stored.table, stored.weights, stored.layout,
    )  # fmt: skip


def dense(work: Workload, sdpa: bool) -> torch.Tensor:
    """Ordinary attention on the uncompressed cache, in half precision."""
    queries = work.queries.half()
    if sdpa:
        out = torch.nn.functional.scaled_dot_product_attention(
            queries, work.dense_keys, work.dense_values, scale=1.0
        )
    else:
        scores = queries @ work.dense_keys.transpose(-1, -2)
        out = (
            torch.softmax(scores, dim=-1, dtype=torch.float32).half()
            @ work.dense_values
        )
    return out.flatten(1, 2)


def unfused(work: Workload, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Compressed cache through stock PyTorch, one operation per step."""
    key_basis = kept(work.key_latents, work.key_basis)
    value_basis = kept(work.value_latents, work.value_basis)
    keys = as_latents(work.key_latents).to(dtype) @ key_basis.components.to(dtype)
    keys = rotate_keys_torch(
        keys + key_basis.mean[:, None].to(dtype), work.positions, THETA
    )
    scores = work.queries.to(dtype) @ keys.transpose(-1, -2)
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
    mixed = weights @ as_latents(work.value_latents).to(dtype)
    return value_basis.reconstruct(mixed.float()).flatten(1, 2)


def scores_then_torch(work: Workload, values_kernel: bool, **options) -> torch.Tensor:
    scores = latent_scores_triton(
        work.queries,
        work.key_latents,
        work.key_basis,
        work.positions,
        None,
        THETA,
        **options,
    )
    weights = torch.softmax(scores, dim=-1)
    if values_kernel:
        keep = {
            k: v
            for k, v in options.items()
            if k in ("precision", "block_n", "num_stages")
        }
        return mix_values_triton(weights, work.value_latents, work.value_basis, **keep)
    grouped = weights.unflatten(1, work.queries.shape[1:3])
    mixed = grouped.to(torch.float16) @ as_latents(work.value_latents)
    return (
        kept(work.value_latents, work.value_basis)
        .reconstruct(mixed.float())
        .flatten(1, 2)
    )


def fused(work: Workload, **options) -> torch.Tensor:
    return fused_attention_triton(
        work.queries, work.key_latents, work.value_latents, work.key_basis,
        work.value_basis, work.positions, None, THETA, **options,
    )  # fmt: skip


def strategies(work: Workload, options: dict) -> dict[str, Strategy]:
    return {
        "dense": lambda: dense(work, sdpa=False),
        "dense_sdpa": lambda: dense(work, sdpa=True),
        "unfused": lambda: unfused(work),
        "unfused_half": lambda: unfused(work, torch.float16),
        "scores": lambda: scores_then_torch(work, False, **options),
        "scores_values": lambda: scores_then_torch(work, True, **options),
        "fused_one_segment": lambda: fused(work, segments=1, **options),
        "fused": lambda: fused(work, **options),
    }


def sweep(work: Workload, options: dict) -> dict[str, Strategy]:
    """The fused kernel with one option changed at a time, then a joint grid."""
    batch, kv_heads = work.dense_keys.shape[:2]
    out: dict[str, Strategy] = {}

    def add(label: str, **changed) -> None:
        merged = {**options, **changed}
        out[f"fused {label}"] = lambda: fused(work, **merged)

    for name, value in PRECISIONS.items():
        add(f"precision={name}", precision=value)
    add("exact_trig", fast_trig=False)
    add("fast_trig", fast_trig=True)
    for warps in (2, 8):
        add(f"num_warps={warps}", num_warps=warps)
    for programs in (2, 32, 108, 216, 432, 1024, 4096):
        segments = max(1, programs // (batch * kv_heads))
        add(f"programs~{programs}", segments=segments)
    for block_n in (16, 32, 64, 128):
        for stages in (1, 2, 3, 4):
            add(
                f"block_n={block_n} num_stages={stages}",
                block_n=block_n,
                num_stages=stages,
            )
    return out


def measure(run: Strategy, reps: int) -> dict[str, float]:
    """Median and best time of ``run`` in milliseconds, and its extra peak memory."""
    for _ in range(3):  # the first call compiles the kernel
        run()
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        run()
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop))
    peak = torch.cuda.max_memory_allocated() - held
    return {
        "median_ms": float(np.median(times)),
        "best_ms": float(np.min(times)),
        "extra_peak_mb": peak / 2**20,
    }


def stored_megabytes(work: Workload) -> dict[str, float]:
    """Memory held by the cache itself in each format."""

    def size(stored: torch.Tensor | CodedLatents) -> int:
        if isinstance(stored, CodedLatents):
            return sum(
                t.numel() * t.element_size()
                for t in (stored.codes, stored.scale, stored.shift)
            )
        return stored.numel() * stored.element_size()

    dense_bytes = 2 * work.dense_keys.numel() * work.dense_keys.element_size()
    compressed = size(work.key_latents) + size(work.value_latents)
    return {
        "dense_mb": dense_bytes / 2**20,
        "compressed_mb": compressed / 2**20,
        "ratio": dense_bytes / compressed,
    }


def run_cell(args: argparse.Namespace, batch: int, tokens: int) -> dict:
    work = build_workload(args, batch, tokens)
    options = {
        "precision": PRECISIONS[args.precision],
        "fast_trig": not args.exact_trig,
    }
    candidates = strategies(work, options)
    if args.sweep:
        candidates.update(sweep(work, options))
    if args.strategies:
        candidates = {
            k: v for k, v in candidates.items() if k.split()[0] in args.strategies
        }
    reference = unfused(work) if tokens * batch <= 2**21 else None
    cell = {"batch": batch, "tokens": tokens, **stored_megabytes(work), "results": {}}
    for name, run in candidates.items():
        try:
            result = measure(run, args.reps)
        except OutOfResources:
            logger.info(
                "B=%-3d T=%-7d %-36s does not fit scratch memory", batch, tokens, name
            )
            continue
        if reference is not None and not name.startswith("dense"):
            result["max_gap"] = float((run().float() - reference).abs().max())
        cell["results"][name] = result
        logger.info(
            "B=%-3d T=%-7d %-36s %8.3f ms  (+%.0f MB)", batch, tokens, name,
            result["median_ms"], result["extra_peak_mb"],
        )  # fmt: skip
    return cell


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    report = {"settings": {k: str(v) for k, v in vars(args).items()}, "cells": []}
    report["gpu"] = torch.cuda.get_device_name(0)
    for batch in args.batches:
        for tokens in args.tokens:
            report["cells"].append(run_cell(args, batch, tokens))
            torch.cuda.empty_cache()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=1))
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
