"""Sample calibration documents and extract their KV caches to disk.

Writes, under ``--out``:

* ``keys.npy`` / ``values.npy`` - float16 arrays of shape ``(tokens, features)``
  holding position-free keys and values, all layers concatenated per token
* ``documents.json`` - sampling configuration, per-document metadata and the
  row range each document occupies in the arrays

Example::

    python benchmarks/extract_calibration.py \\
        --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \\
        --out artifacts/qwen-r1-1.5b/calibration
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from kvflow.calibration import (
    CalibrationDataset,
    CalibrationDoc,
    KVCacheConfig,
    KVCacheExtractor,
    build_calibration_config,
    concat_layer_features,
    summarize_documents,
)

logger = logging.getLogger("extract_calibration")
STORAGE_DTYPE = np.float16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--max-len-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--sliding-window", type=int, default=128)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def sample_documents(args: argparse.Namespace) -> tuple[list[CalibrationDoc], dict]:
    config = build_calibration_config(
        args.model, total_tokens=args.total_tokens, seed=args.seed
    )
    if args.max_len_tokens is not None:
        config.max_len_tokens = args.max_len_tokens
    started = time.perf_counter()
    docs = list(CalibrationDataset(config).iter_documents())
    logger.info(
        "sampled %d documents in %.1fs: %s",
        len(docs),
        time.perf_counter() - started,
        summarize_documents(docs),
    )
    return docs, asdict(config)


def release_device_memory(device: str) -> None:
    if device == "mps":
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()


def extract_to_disk(
    docs: list[CalibrationDoc], args: argparse.Namespace
) -> tuple[list[dict], dict]:
    """Run every document through the model, appending rows to the output arrays."""
    extractor = KVCacheExtractor(
        KVCacheConfig(
            model_name=args.model,
            sink_tokens=args.sink_tokens,
            sliding_window=args.sliding_window,
            dtype=args.dtype,
            device=args.device,
        )
    )
    extractor.load_model()
    excluded = args.sink_tokens + args.sliding_window
    total_rows = sum(max(doc.num_tokens - excluded, 0) for doc in docs)

    keys_out = values_out = None
    records: list[dict] = []
    row = 0
    started = time.perf_counter()
    for index, doc in enumerate(docs):
        keys, values = concat_layer_features(extractor.extract(doc.token_ids))
        if not (np.isfinite(keys).all() and np.isfinite(values).all()):
            raise FloatingPointError(f"Non-finite cache values in document {index}")
        if keys_out is None:
            shape = (total_rows, keys.shape[1])
            keys_out = np.lib.format.open_memmap(
                args.out / "keys.npy", mode="w+", dtype=STORAGE_DTYPE, shape=shape
            )
            values_out = np.lib.format.open_memmap(
                args.out / "values.npy", mode="w+", dtype=STORAGE_DTYPE, shape=shape
            )
        end = row + keys.shape[0]
        keys_out[row:end] = keys
        values_out[row:end] = values
        records.append(
            {
                "doc_id": doc.doc_id,
                "source": doc.source,
                "is_long": doc.is_long,
                "num_tokens": doc.num_tokens,
                "row_start": row,
                "row_end": end,
            }
        )
        row = end
        release_device_memory(extractor.device)
        logger.info(
            "doc %d/%d (%s, %d tokens) -> rows %d",
            index + 1,
            len(docs),
            doc.source,
            doc.num_tokens,
            row,
        )
    keys_out.flush()
    values_out.flush()

    hf_config = extractor.hf_config
    model_info = {
        "num_layers": int(hf_config.num_hidden_layers),
        "num_kv_heads": int(hf_config.num_key_value_heads),
        "head_dim": int(keys.shape[1])
        // (int(hf_config.num_hidden_layers) * int(hf_config.num_key_value_heads)),
        "num_features": int(keys.shape[1]),
        "rows": row,
        "device": extractor.device,
        "extraction_seconds": round(time.perf_counter() - started, 1),
    }
    return records, model_info


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    docs, sampling_config = sample_documents(args)
    records, model_info = extract_to_disk(docs, args)
    metadata = {
        "sampling": sampling_config,
        "buckets": summarize_documents(docs),
        "extraction": {
            "sink_tokens": args.sink_tokens,
            "sliding_window": args.sliding_window,
            "model_dtype": args.dtype,
            **model_info,
        },
        "documents": records,
    }
    (args.out / "documents.json").write_text(json.dumps(metadata, indent=2))
    logger.info(
        "wrote %d rows x %d features", model_info["rows"], model_info["num_features"]
    )


if __name__ == "__main__":
    main()
