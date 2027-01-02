"""Fit one key basis and one value basis per head from calibration caches.

Reads the caches written by ``extract_calibration.py`` and stores full-rank
bases. Ranks are chosen later, when the bases are loaded, so one file serves
every rank setting.

Example:

    python benchmarks/fit_head_bases.py \\
        --calibration artifacts/qwen-r1-1.5b/calibration \\
        --out artifacts/qwen-r1-1.5b/latent/head_bases.npz
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from common import configure_logging, write_json

from kvflow.calibration.head_basis import HeadLayout, fit_head_bases

logger = logging.getLogger("fit_head_bases")
REPORT_RANKS = (128, 112, 96, 64, 48, 32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def open_rows(path: Path) -> np.ndarray:
    """Memory-map a ``.npy`` matrix, keeping the whole rows of a cut-off file.

    A file that was copied only in part still starts with a valid header and
    whole rows. Those rows are usable, so they are mapped and the shortfall is
    logged rather than treated as an error.
    """
    with path.open("rb") as handle:
        version = np.lib.format.read_magic(handle)
        read_header = getattr(
            np.lib.format, f"read_array_header_{version[0]}_{version[1]}"
        )
        shape, _, dtype = read_header(handle)
        offset = handle.tell()
    row_bytes = shape[1] * dtype.itemsize
    present = min(shape[0], (path.stat().st_size - offset) // row_bytes)
    if present < shape[0]:
        logger.warning(
            "%s holds %d of %d rows; using the rows that are there",
            path,
            present,
            shape[0],
        )
    return np.memmap(
        path, dtype=dtype, mode="r", offset=offset, shape=(present, shape[1])
    )


def documents_covered(documents: list[dict], rows: int) -> dict[str, int]:
    """How many calibration documents of each source lie fully inside ``rows``."""
    counts: dict[str, int] = {}
    for record in documents:
        if record["row_end"] <= rows:
            counts[record["source"]] = counts.get(record["source"], 0) + 1
    return counts


def main() -> None:
    configure_logging()
    args = parse_args()
    metadata = json.loads((args.calibration / "documents.json").read_text())
    extraction = metadata["extraction"]
    layout = HeadLayout(
        extraction["num_layers"], extraction["num_kv_heads"], extraction["head_dim"]
    )
    keys = open_rows(args.calibration / "keys.npy")
    values = open_rows(args.calibration / "values.npy")
    rows = min(len(keys), len(values))
    logger.info("fitting %d heads on %d tokens", layout.num_slots, rows)
    bases = fit_head_bases(keys[:rows], values[:rows], layout)
    bases.save(args.out)

    energy = {}
    for rank in (r for r in REPORT_RANKS if r <= layout.head_dim):
        short = bases.truncated(rank, rank)
        energy[str(rank)] = {
            kind: float(short.kept_energy(kind).mean()) for kind in ("key", "value")
        }
    write_json(
        args.out.with_suffix(".json"),
        {
            "calibration": str(args.calibration),
            "rows_used": rows,
            "rows_extracted": extraction["rows"],
            "documents_used": documents_covered(metadata["documents"], rows),
            "layout": vars(layout),
            "mean_kept_energy_by_rank": energy,
        },
    )
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
