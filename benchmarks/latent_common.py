"""Helpers shared by the scripts that run the model on latent caches."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from kvflow.attention.latent_cache import LatentCacheConfig
from kvflow.attention.latent_model import LatentInference, attach_latent_attention
from kvflow.calibration.head_basis import HeadBases

DEFAULT_RANKS = ["128/128", "96/112", "64/96", "48/64"]


def add_latent_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bases", required=True, type=Path)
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
