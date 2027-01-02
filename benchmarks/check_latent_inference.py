"""Gate: at full rank, the latent path must reproduce the unmodified model.

With every direction kept, a latent token holds exactly what the full-size
token held, so the logits can differ from the stock model only by rounding.
Anything larger is a wiring mistake (wrong head order, wrong positions, a
missing mean), not an effect of compression.

The check feeds held-out text through both paths and compares the logits at
every position, once with all tokens stepped through the latent cache and
once with an ordinary prefill followed by latent steps.

Example:

    python benchmarks/check_latent_inference.py \\
        --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \\
        --bases artifacts/qwen-r1-1.5b/latent/head_bases.npz
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from common import (
    configure_logging,
    load_model,
    pick_device,
    sample_documents,
    write_json,
)

from kvflow.attention.latent_cache import LatentCacheConfig
from kvflow.attention.latent_model import attach_latent_attention
from kvflow.calibration.head_basis import HeadBases

logger = logging.getLogger("check_latent_inference")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--bases", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--prefill-tokens", type=int, default=768)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--tolerance", type=float, default=2e-3)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--window-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def compare(logits: torch.Tensor, expected: torch.Tensor) -> dict:
    """How far two sets of ``(tokens, vocab)`` logits are apart."""
    logits, expected = logits.float(), expected.float()
    return {
        "max_abs_logit_difference": float((logits - expected).abs().max()),
        "logit_scale": float(expected.abs().max()),
        "top1_agreement": float(
            (logits.argmax(-1) == expected.argmax(-1)).float().mean()
        ),
    }


def main() -> None:
    configure_logging()
    args = parse_args()
    device = pick_device(args.device)
    model, tokenizer = load_model(args.model, device, args.dtype)
    doc = sample_documents(
        args.model,
        tokenizer,
        total_tokens=2 * args.tokens,
        min_len=args.tokens,
        max_len=8192,
        seed=args.seed,
    )[0]
    ids = torch.from_numpy(doc.token_ids[: args.tokens])[None].to(device)
    with torch.no_grad():
        expected = model(input_ids=ids).logits[0]

    bases = HeadBases.load(args.bases)
    config = LatentCacheConfig(args.sink_tokens, args.window_tokens)
    latent = attach_latent_attention(model, bases, config)
    report = {"stepped": compare(latent.step(ids)[0], expected)}
    latent.reset()
    split = args.prefill_tokens
    latent.prefill(ids[:, :split])
    report["prefill_then_steps"] = compare(
        latent.step(ids[:, split:])[0], expected[split:]
    )
    report["latent_tokens_per_layer"] = latent.layers[0].cache.latent_tokens

    worst = max(
        report[name]["max_abs_logit_difference"]
        for name in ("stepped", "prefill_then_steps")
    )
    report.update(
        ranks=[bases.key_rank, bases.value_rank],
        passed=worst <= args.tolerance,
        settings={key: str(value) for key, value in vars(args).items()},
    )
    logger.info("%s", report)
    if args.out is not None:
        write_json(args.out, report)
    if not report["passed"]:
        logger.error(
            "largest logit difference %.3g exceeds %.3g", worst, args.tolerance
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
