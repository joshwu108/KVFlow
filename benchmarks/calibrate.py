"""Fit PCA bases and bit allocations from extracted calibration caches.

Reads ``keys.npy`` / ``values.npy`` written by ``extract_calibration.py`` and
writes a codec directory (see :mod:`kvflow.codecs.store`) plus
``calibration_report.json`` with spectra, allocations and timings.

Example::

    python benchmarks/calibrate.py \\
        --calibration artifacts/qwen-r1-1.5b/calibration \\
        --out artifacts/qwen-r1-1.5b/codec --ratios 8 16 32 64 128
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from kvflow.calibration import (
    BitAllocationConfig,
    PCABasis,
    PCABasisIdentifier,
    PCAConfig,
    PCAFitResult,
    allocate_bits_for_budgets,
    bit_budget_for_ratio,
    project_onto_basis,
)
from kvflow.codecs.store import ratio_label, save_calibration

logger = logging.getLogger("calibrate")
VARIANCE_THRESHOLDS = (0.5, 0.9, 0.95, 0.99, 0.999)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ratios", type=float, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--rank", type=int, default=None, help="default: full rank")
    parser.add_argument("--allocation-rows", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def spectrum_summary(basis: PCABasis) -> dict:
    cumulative = np.cumsum(basis.explained_variance_ratio.astype(np.float64))
    return {
        "rank": basis.rank,
        "components_for_variance": {
            str(threshold): int(np.searchsorted(cumulative, threshold) + 1)
            for threshold in VARIANCE_THRESHOLDS
        },
        "explained_variance_top": {
            str(count): float(cumulative[min(count, basis.rank) - 1])
            for count in (1, 16, 64, 256, 1024, 2048, 4096)
        },
    }


def allocation_summary(allocation) -> dict:
    bits = allocation.bits_per_component()
    return {
        "bits_used": allocation.bits_used,
        "bit_budget": allocation.bit_budget,
        "relative_error": allocation.relative_error,
        "effective_rank": allocation.effective_rank,
        "num_groups": len(allocation.groups),
        "components_by_bits": {
            str(width): int(np.count_nonzero(bits == width))
            for width in np.unique(bits)
        },
        "groups_by_size": {
            str(size): sum(1 for g in allocation.groups if g.size == size)
            for size in sorted({g.size for g in allocation.groups})
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    tensors = {
        kind: np.load(args.calibration / f"{kind}s.npy", mmap_mode="r")
        for kind in ("key", "value")
    }
    num_rows, num_features = tensors["key"].shape
    rank = args.rank or num_features
    report: dict = {"rows": num_rows, "num_features": num_features, "rank": rank}

    started = time.perf_counter()
    identifier = PCABasisIdentifier(PCAConfig(rank=rank, backend="covariance"))
    bases: PCAFitResult = identifier.fit(tensors["key"], tensors["value"])
    report["pca_seconds"] = round(time.perf_counter() - started, 1)
    logger.info("PCA fitted in %.1fs", report["pca_seconds"])

    rng = np.random.default_rng(args.seed)
    sample_rows = np.sort(
        rng.choice(num_rows, size=min(args.allocation_rows, num_rows), replace=False)
    )
    budgets = {
        ratio_label(ratio): bit_budget_for_ratio(num_features, ratio)
        for ratio in args.ratios
    }
    allocations: dict = {label: {} for label in budgets}
    report["tensors"] = {}
    for kind, basis in (("key", bases.key), ("value", bases.value)):
        started = time.perf_counter()
        sample = np.asarray(tensors[kind][sample_rows], dtype=np.float32)
        projected = project_onto_basis(sample, basis)
        solved = allocate_bits_for_budgets(
            projected, list(budgets.values()), BitAllocationConfig(max_rows=None)
        )
        seconds = round(time.perf_counter() - started, 1)
        logger.info("%s bit allocation solved in %.1fs", kind, seconds)
        report["tensors"][kind] = {
            "spectrum": spectrum_summary(basis),
            "allocation_seconds": seconds,
            "allocations": {},
        }
        for label, budget in budgets.items():
            allocations[label][kind] = solved[budget]
            report["tensors"][kind]["allocations"][label] = allocation_summary(
                solved[budget]
            )

    save_calibration(args.out, bases, allocations)
    (args.out / "calibration_report.json").write_text(json.dumps(report, indent=2))
    logger.info("wrote codec to %s", args.out)


if __name__ == "__main__":
    main()
