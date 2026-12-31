"""On-disk layout for calibrated codecs.

A calibration directory holds everything needed to build a
:class:`~kvflow.codecs.kv_cache.KVCacheCodec` for any calibrated compression
ratio:

* ``basis.npz`` - PCA bases for keys and values (shared by all ratios)
* ``allocations.json`` - per compression ratio, the bit allocation for keys
  and for values
"""

from __future__ import annotations

import json
from pathlib import Path

from kvflow.calibration.bit_allocation import BitAllocation
from kvflow.calibration.pca import PCABasisIdentifier, PCAFitResult
from kvflow.codecs.kv_cache import (
    DEFAULT_SINK_TOKENS,
    DEFAULT_SLIDING_WINDOW,
    CacheLayout,
    KVCacheCodec,
)
from kvflow.codecs.transform import DEFAULT_DEFLATE_LEVEL, TransformCodec

BASIS_FILE = "basis.npz"
ALLOCATIONS_FILE = "allocations.json"

Allocations = dict[str, dict[str, BitAllocation]]  # ratio label -> {"key", "value"}


def ratio_label(compression_ratio: float) -> str:
    """Stable dictionary key for a compression ratio, e.g. ``16`` -> ``"16"``."""
    return f"{compression_ratio:g}"


def save_calibration(
    directory: Path, bases: PCAFitResult, allocations: Allocations
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    PCABasisIdentifier().save(bases, str(directory / BASIS_FILE))
    serialised = {
        label: {kind: allocation.to_dict() for kind, allocation in pair.items()}
        for label, pair in allocations.items()
    }
    (directory / ALLOCATIONS_FILE).write_text(json.dumps(serialised, indent=1))


def load_calibration(directory: Path) -> tuple[PCAFitResult, Allocations]:
    bases = PCABasisIdentifier.load(str(directory / BASIS_FILE))
    raw = json.loads((directory / ALLOCATIONS_FILE).read_text())
    allocations = {
        label: {kind: BitAllocation.from_dict(data) for kind, data in pair.items()}
        for label, pair in raw.items()
    }
    return bases, allocations


def build_cache_codec(
    bases: PCAFitResult,
    allocations: Allocations,
    compression_ratio: float,
    layout: CacheLayout,
    *,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    sliding_window: int = DEFAULT_SLIDING_WINDOW,
    deflate_level: int = DEFAULT_DEFLATE_LEVEL,
) -> KVCacheCodec:
    """Assemble the cache codec for one calibrated compression ratio."""
    label = ratio_label(compression_ratio)
    if label not in allocations:
        raise KeyError(
            f"No allocation calibrated for ratio {label}; "
            f"available: {sorted(allocations, key=float)}"
        )
    pair = allocations[label]
    return KVCacheCodec(
        TransformCodec.from_basis(bases.key, pair["key"], deflate_level),
        TransformCodec.from_basis(bases.value, pair["value"], deflate_level),
        layout,
        sink_tokens=sink_tokens,
        sliding_window=sliding_window,
    )
