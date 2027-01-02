"""Check the kernel attention path against the real model, layer by layer.

For every layer this script

1. fits a per-head basis for keys and for values on calibration text,
2. lets the bit allocator choose a fixed-width code layout for a storage budget,
   and separately keeps only the leading directions of each basis (rank only,
   numbers left as they are),
3. replays one decode step on held-out text through the fused kernel, and
4. compares the result with the attention output the model itself computed.

Two numbers come out per layer and setting. ``model_error`` is how far the
compressed attention output is from the model's, relative to its norm: the
price of compression. ``kernel_gap`` is the largest difference between the
kernel and the stock PyTorch path on identical inputs: it should be rounding
noise, and anything larger is a kernel bug rather than a compression effect.

Example:

    python benchmarks/evaluate_kernel_path.py \\
        --out artifacts/qwen-r1-1.5b/results/kernel_fidelity.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvflow.attention.kernels.common import CodedLatents, code_latents
from kvflow.attention.kernels.decode_fused import fused_partials
from kvflow.attention.latent import HeadBasis
from kvflow.attention.latent_torch import LayerBasis, latent_attention_torch
from kvflow.attention.partials import (
    dense_partials,
    expand_partials,
    merge_partials_torch,
)
from kvflow.calibration.bit_allocation import (
    BitAllocationConfig,
    allocate_bits_for_budgets,
)
from kvflow.codecs.hot import HotLayout

logger = logging.getLogger("evaluate_kernel_path")

DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
SOURCE_BITS = 16
HOT_CONFIG = BitAllocationConfig(group_sizes=(8, 16, 32, 64), bit_widths=(2, 4, 8))
# Smaller budgets tried when the allocation for the full budget pads badly.
BUDGET_STEP_BITS = 16
BUDGET_STEPS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--calibration-tokens", type=int, default=16384)
    parser.add_argument("--chunk-tokens", type=int, default=1024)
    parser.add_argument("--eval-tokens", type=int, default=2048)
    parser.add_argument("--ratios", type=float, nargs="+", default=[4.0, 6.0, 8.0])
    parser.add_argument("--ranks", type=int, nargs="+", default=[96, 64, 48, 32])
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--window-tokens", type=int, default=64)
    return parser.parse_args()


def token_chunks(tokenizer, split: str, total: int, chunk: int) -> torch.Tensor:
    """``(total // chunk, chunk)`` token ids of running text from one split."""
    rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)[
        "text"
    ]
    ids, text = [], []
    for row in rows:
        text.append(row)
        if len(text) % 200 == 0:
            ids = tokenizer("".join(text), return_tensors="pt").input_ids[0]
            if ids.numel() >= total:
                break
    return ids[: total - total % chunk].reshape(-1, chunk)


def capture(model, ids: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    """Per layer: queries, keys, values and the attention output of one pass.

    Keys and values are ``(tokens, kv_heads, dim)`` before positional
    rotation; queries and outputs are ``(tokens, query_heads, dim)``.
    """
    config = model.config
    dim = config.hidden_size // config.num_attention_heads
    got: list[dict[str, torch.Tensor]] = [{} for _ in model.model.layers]
    hooks = []
    for layer, store in zip(model.model.layers, got, strict=True):
        attention = layer.self_attn
        for name, module in (
            ("q", attention.q_proj),
            ("k", attention.k_proj),
            ("v", attention.v_proj),
        ):
            hooks.append(
                module.register_forward_hook(
                    lambda _m, _i, out, store=store, name=name: store.__setitem__(
                        name, out[0].detach().reshape(out.shape[1], -1, dim)
                    )
                )
            )
        hooks.append(
            attention.o_proj.register_forward_pre_hook(
                lambda _m, args, store=store: store.__setitem__(
                    "o", args[0][0].detach().reshape(args[0].shape[1], -1, dim)
                )
            )
        )
    with torch.no_grad():
        model(ids[None].to(model.device))
    for hook in hooks:
        hook.remove()
    return got


def fit_basis(vectors: torch.Tensor) -> LayerBasis:
    """Full-rank per-head basis of ``(tokens, kv_heads, dim)`` vectors."""
    heads = []
    for head in range(vectors.shape[1]):
        data = vectors[:, head].double()
        mean = data.mean(dim=0)
        components = torch.linalg.svd(data - mean, full_matrices=False)[2]
        heads.append(HeadBasis(components.cpu().numpy(), mean.cpu().numpy()))
    return LayerBasis.from_head_bases(heads, device=vectors.device)


def choose_layout(basis: LayerBasis, vectors: torch.Tensor, ratio: float) -> HotLayout:
    """Code layout for one layer that stores a token in ``1 / ratio`` of its bits.

    The kernel works on a power-of-two number of code bytes, so a layout that
    needs 34 bytes would be processed as 64. Among the allocations for this
    budget and slightly smaller ones, take the largest that wastes nothing.
    """
    latents = basis.project(vectors.transpose(0, 1)[None])[
        0
    ]  # (kv_heads, tokens, rank)
    pooled = latents.reshape(-1, latents.shape[-1]).cpu().numpy()
    budget = int(basis.head_dim * SOURCE_BITS / ratio)
    budgets = [budget - step * BUDGET_STEP_BITS for step in range(BUDGET_STEPS)]
    allocations = allocate_bits_for_budgets(
        pooled, [b for b in budgets if b > 0], HOT_CONFIG
    )
    cap = 1 << ((budget // 8).bit_length() - 1)
    for candidate in sorted(allocations, reverse=True):
        layout = HotLayout.from_allocation(allocations[candidate])
        if layout.bytes_per_token <= cap:
            return layout
    raise ValueError(f"No allocation within {budget} bits fits {cap} code bytes")


def calibrate(model, chunks: torch.Tensor, ratios: list[float]) -> list[dict]:
    """Bases and code layouts for every layer."""
    passes = [capture(model, chunk) for chunk in chunks]
    layers = []
    for index in range(len(model.model.layers)):
        entry: dict = {"layouts": {}}
        for kind in ("k", "v"):
            vectors = torch.cat([one[index][kind] for one in passes])
            entry[kind] = fit_basis(vectors)
            for ratio in ratios:
                entry["layouts"][kind, ratio] = choose_layout(
                    entry[kind], vectors, ratio
                )
        layers.append(entry)
        logger.info("calibrated layer %d", index)
    return layers


def truncated(basis: LayerBasis, rank: int) -> LayerBasis:
    """The basis cut down to its ``rank`` strongest directions."""
    return LayerBasis(basis.components[:, :rank].contiguous(), basis.mean)


def relative_error(output: torch.Tensor, expected: torch.Tensor) -> float:
    return float((output - expected).norm() / expected.norm())


def _mixed_kernel(step: dict, keys, values, entry: dict, middle: slice) -> torch.Tensor:
    """Kernel on the middle tokens, exact attention on the protected ones."""
    latent = fused_partials(
        step["q"], keys, values, entry["k"], entry["v"],
        step["positions"][middle], step["position"], step["theta"],
    )  # fmt: skip
    value_basis = (
        values.plane_basis(entry["v"])
        if isinstance(values, CodedLatents)
        else entry["v"]
    )
    parts = [expand_partials(latent, value_basis)]
    tokens = step["k"].shape[2]
    for edge in (slice(0, middle.start), slice(middle.stop, tokens)):
        if edge.stop > edge.start:
            parts.append(
                dense_partials(
                    step["q"],
                    step["k"][:, :, edge],
                    step["v"][:, :, edge],
                    step["positions"][edge],
                    step["position"],
                    step["theta"],
                )
            )
    return merge_partials_torch(parts)


def _mixed_reference(
    step: dict, keys, values, entry: dict, middle: slice
) -> torch.Tensor:
    """Stock PyTorch on the same stored numbers, expanded to full width."""
    k, v = step["k"].clone(), step["v"].clone()
    k[:, :, middle] = entry["k"].reconstruct(keys)
    v[:, :, middle] = entry["v"].reconstruct(values)
    full = LayerBasis.from_head_bases(
        [HeadBasis(np.eye(k.shape[-1]), np.zeros(k.shape[-1]))] * k.shape[1],
        device=k.device,
    )
    return latent_attention_torch(
        step["q"], k, v, full, full, step["positions"], step["position"], step["theta"]
    )


def _settings(
    step: dict, entry: dict, ratios: list[float], ranks: list[int], middle: slice
) -> dict[str, tuple]:
    """Every way of storing the middle tokens: name -> (keys, values, bases)."""
    k_lat = entry["k"].project(step["k"][:, :, middle]).contiguous()
    v_lat = entry["v"].project(step["v"][:, :, middle]).contiguous()
    settings = {"full_rank": (k_lat, v_lat, entry)}
    for ratio in ratios:
        settings[f"coded_{ratio:g}x"] = (
            code_latents(k_lat, entry["layouts"]["k", ratio]),
            code_latents(v_lat, entry["layouts"]["v", ratio]),
            entry,
        )
    for rank in ranks:
        short = {"k": truncated(entry["k"], rank), "v": truncated(entry["v"], rank)}
        k_short = k_lat[..., :rank].contiguous()
        v_short = v_lat[..., :rank].contiguous()
        settings[f"rank_{rank}"] = (k_short, v_short, short)
        settings[f"rank_{rank}_keys"] = (k_short, v_lat, {**entry, "k": short["k"]})
        settings[f"rank_{rank}_values"] = (k_lat, v_short, {**entry, "v": short["v"]})
    return settings


def evaluate_layer(
    step: dict,
    entry: dict,
    ratios: list[float],
    ranks: list[int],
    edges: tuple[int, int],
) -> dict:
    """Errors of one layer for full-rank, rank-only and coded storage."""
    tokens = step["k"].shape[2]
    results = {}
    for protect in (False, True):
        sink, window = edges if protect else (0, 0)
        middle = slice(sink, tokens - window)
        settings = _settings(step, entry, ratios, ranks, middle)
        for name, (keys, values, bases) in settings.items():
            output = _mixed_kernel(step, keys, values, bases, middle)
            decoded = [
                x.decode() if isinstance(x, CodedLatents) else x for x in (keys, values)
            ]
            reference = _mixed_reference(step, *decoded, bases, middle)
            results[f"{name}{'_protected' if protect else ''}"] = {
                "model_error": relative_error(output, step["o"]),
                "kernel_gap": float((output - reference).abs().max()),
            }
    return results


def decode_step(captured: dict, position: int, theta: float) -> dict:
    """Inputs of the decode step that produces the token at ``position``."""
    cache = slice(0, position + 1)
    return {
        "q": captured["q"][position][None],
        "k": captured["k"][cache].transpose(0, 1)[None].contiguous(),
        "v": captured["v"][cache].transpose(0, 1)[None].contiguous(),
        "o": captured["o"][position][None],
        "positions": torch.arange(position + 1, device=captured["q"].device),
        "position": position,
        "theta": theta,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model = model.to("cuda").eval()
    rope = getattr(model.config, "rope_parameters", None) or {}
    theta = float(rope.get("rope_theta", getattr(model.config, "rope_theta", 10000.0)))

    chunks = token_chunks(
        tokenizer, "validation", args.calibration_tokens, args.chunk_tokens
    )
    layers = calibrate(model, chunks, args.ratios)
    held_out = token_chunks(tokenizer, "test", args.eval_tokens, args.eval_tokens)[0]
    captured = capture(model, held_out)
    positions = [args.eval_tokens // 2, args.eval_tokens - 1]

    report = {"model": args.model, "theta": theta, "layers": [], "layouts": []}
    for index, entry in enumerate(layers):
        per_position = [
            evaluate_layer(
                decode_step(captured[index], position, theta),
                entry,
                args.ratios,
                args.ranks,
                (args.sink_tokens, args.window_tokens),
            )
            for position in positions
        ]
        merged = {
            name: {
                metric: float(np.max([one[name][metric] for one in per_position]))
                for metric in ("model_error", "kernel_gap")
            }
            for name in per_position[0]
        }
        report["layers"].append(merged)
        report["layouts"].append(
            {
                f"{kind}_{ratio:g}x": [[g.start, g.size, g.bits] for g in layout.groups]
                for (kind, ratio), layout in entry["layouts"].items()
            }
        )
        logger.info("layer %2d  %s", index, json.dumps(merged["coded_6x_protected"]))
    report["settings"] = {
        key: value for key, value in vars(args).items() if key != "out"
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str))
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
