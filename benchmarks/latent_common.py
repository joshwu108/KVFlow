"""Helpers shared by the scripts that run the model on latent caches."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

from kvflow.attention.latent_cache import LatentCacheConfig
from kvflow.attention.latent_model import LatentInference, attach_latent_attention
from kvflow.calibration.head_basis import HeadBases

DEFAULT_RANKS = ["128/128", "96/112", "64/96", "48/64"]
MODES = ("prefill", "stepped")


def add_latent_arguments(
    parser: argparse.ArgumentParser, flag: str = "--bases", required: bool = True
) -> None:
    """Options of the latent path; ``flag`` names the per-head bases file."""
    parser.add_argument(flag, dest="bases", required=required, type=Path, default=None)
    parser.add_argument(
        "--ranks",
        nargs="+",
        default=DEFAULT_RANKS,
        help="key/value ranks to measure, for example 64/96",
    )
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--window-tokens", type=int, default=128)


def parse_ranks(label: str) -> tuple[int, int]:
    """``"64/96"`` -> ``(64, 96)``: coefficients per key and per value."""
    key_rank, _, value_rank = label.partition("/")
    return int(key_rank), int(value_rank)


def cache_config(args: argparse.Namespace) -> LatentCacheConfig:
    return LatentCacheConfig(args.sink_tokens, args.window_tokens)


@contextmanager
def latent_model(
    model, bases: HeadBases, label: str, config: LatentCacheConfig
) -> Iterator[LatentInference]:
    """The model switched to latent caches at one rank setting, then restored."""
    latent = attach_latent_attention(
        model, bases.truncated(*parse_ranks(label)), config
    )
    try:
        yield latent
    finally:
        latent.detach()


def size_ratio(bases: HeadBases, label: str) -> float:
    """How many times smaller a latent token is than a full-size one."""
    key_rank, value_rank = parse_ranks(label)
    return 2 * bases.layout.head_dim / (key_rank + value_rank)


def cache_ratio(latent: LatentInference, bases: HeadBases, tokens: int) -> float:
    """How many times smaller the whole cache is, protected tokens included."""
    layout = bases.layout
    full = layout.num_layers * layout.kv_heads * tokens * 2 * layout.head_dim
    return full / latent.stored_numbers()


def latent_logits(
    latent: LatentInference, mode: str, context: torch.Tensor, inputs: torch.Tensor
) -> torch.Tensor:
    """Logits for ``inputs`` decoded on latent caches that hold ``context``.

    ``prefill`` processes the context in one ordinary pass on full-size
    tokens and then holds it in latent form. ``stepped`` decodes every token
    of the context on the latent cache as well, so earlier approximation
    errors feed into later keys and values.
    """
    latent.reset()
    if mode == "prefill":
        latent.prefill(context)
        return latent.step(inputs)[0].float()
    logits = latent.step(torch.cat([context, inputs], dim=1))
    return logits[0, context.shape[1] :].float()


def latent_document_metrics(
    model,
    bases: HeadBases,
    args: argparse.Namespace,
    tokens: dict[str, torch.Tensor],
    score: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], dict],
) -> dict[str, dict]:
    """Metrics of one document for every rank setting and mode.

    ``tokens`` holds the ``context``, the teacher-forced ``inputs``, their
    ``targets`` and the unmodified model's ``baseline`` logits. ``score``
    turns logits into metrics, so latent and codec results share one
    definition.
    """
    results = {}
    cached = tokens["context"].shape[1] + tokens["inputs"].shape[1]
    for label in args.ranks:
        with latent_model(model, bases, label, cache_config(args)) as latent:
            for mode in args.modes:
                started = time.perf_counter()
                logits = latent_logits(
                    latent, mode, tokens["context"], tokens["inputs"]
                )
                metrics = score(logits, tokens["baseline"], tokens["targets"])
                metrics["seconds"] = time.perf_counter() - started
                metrics["cache_ratio"] = cache_ratio(latent, bases, cached)
                metrics["latent_token_ratio"] = size_ratio(bases, label)
                results[f"latent {label} {mode}"] = metrics
    return results
