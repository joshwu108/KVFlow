"""Time each compression stage and compare restoring a cache with recomputing it.

For every context length and compression ratio this reports the median wall
time of each stage of compression and decompression, the time to rebuild the
cache by running the model over the context again, and the storage used.
"""

from __future__ import annotations

import argparse
import functools
import logging
import statistics
import time
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from common import (
    calibration_doc_ids,
    configure_logging,
    load_cache_codecs,
    load_model,
    pick_device,
    prefill,
    release_memory,
    sample_documents,
    storage_stats,
    synchronize,
    write_json,
)

from kvflow.codecs.kv_cache import CacheLayout, KVCacheCodec
from kvflow.codecs.transform import TransformCodec

logger = logging.getLogger("measure_latency")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--codec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--ratios", type=float, nargs="+", default=[16])
    parser.add_argument("--contexts", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def median_ms(function: Callable[[], object], repeats: int, device: str) -> float:
    timings = []
    for _ in range(repeats):
        synchronize(device)
        started = time.perf_counter()
        function()
        synchronize(device)
        timings.append((time.perf_counter() - started) * 1000)
    return statistics.median(timings)


def time_stages(
    codec: KVCacheCodec, cache, device: str, dtype: torch.dtype, repeats: int
) -> dict:
    """Median milliseconds per stage, summed over the key and value tensors."""
    stacked = codec._stack_cache(cache)
    start, end = codec.compressed_span(stacked.shape[-2])
    span = stacked[..., start:end, :]
    pairs: list[tuple[TransformCodec, np.ndarray]] = list(
        zip(
            (codec.key_codec, codec.value_codec),
            codec.to_features(span, start),
            strict=True,
        )
    )
    projected = [c.project(x) for c, x in pairs]
    payloads = [c.pack(p) for (c, _), p in zip(pairs, projected, strict=True)]
    deflated = [
        zlib.compress(payload, c.deflate_level)
        for (c, _), payload in zip(pairs, payloads, strict=True)
    ]
    num_tokens = end - start
    unpacked = [
        c.unpack(payload, num_tokens)
        for (c, _), payload in zip(pairs, payloads, strict=True)
    ]
    restored = [c.reconstruct(u) for (c, _), u in zip(pairs, unpacked, strict=True)]

    def each(function: Callable) -> Callable[[], None]:
        return lambda: [function(index) for index in range(len(pairs))] and None

    compress = {
        "gather": median_ms(lambda: codec.to_features(span, start), repeats, device),
        "project": median_ms(
            each(lambda i: pairs[i][0].project(pairs[i][1])), repeats, device
        ),
        "quantize": median_ms(
            each(lambda i: pairs[i][0].pack(projected[i])), repeats, device
        ),
        "entropy_code": median_ms(
            each(lambda i: zlib.compress(payloads[i], pairs[i][0].deflate_level)),
            repeats,
            device,
        ),
    }
    decompress = {
        "entropy_decode": median_ms(
            each(lambda i: zlib.decompress(deflated[i])), repeats, device
        ),
        "dequantize": median_ms(
            each(lambda i: pairs[i][0].unpack(payloads[i], num_tokens)), repeats, device
        ),
        "reconstruct": median_ms(
            each(lambda i: pairs[i][0].reconstruct(unpacked[i])), repeats, device
        ),
        "scatter": median_ms(
            lambda: codec.from_features(restored[0], restored[1], start, device, dtype),
            repeats,
            device,
        ),
    }
    compress["total"] = sum(compress.values())
    decompress["total"] = sum(decompress.values())
    return {"compress_ms": compress, "decompress_ms": decompress}


def main() -> None:
    configure_logging()
    args = parse_args()
    device = pick_device(args.device)
    model, tokenizer = load_model(args.model, device)
    layout = CacheLayout.from_model_config(model.config)
    codecs = load_cache_codecs(args.codec, args.ratios, layout)
    dtype = next(model.parameters()).dtype

    docs = sample_documents(
        args.model,
        tokenizer,
        total_tokens=2 * max(args.contexts),
        min_len=1024,
        max_len=8192,
        seed=args.seed,
        exclude_ids=calibration_doc_ids(args.calibration),
        openr1_share=0.0,
    )
    tokens = np.concatenate([doc.token_ids for doc in docs])
    if tokens.shape[0] < max(args.contexts):
        raise RuntimeError("Not enough sampled text for the longest context.")

    results = []
    for context in args.contexts:
        token_ids = torch.from_numpy(tokens[:context])[None].to(device)
        prefill(model, token_ids)  # warm-up
        recompute_ms = median_ms(
            functools.partial(prefill, model, token_ids), args.repeats, device
        )
        cache = prefill(model, token_ids)
        for label, codec in codecs.items():
            entry = {
                "context_tokens": context,
                "ratio": label,
                "recompute_ms": recompute_ms,
                **time_stages(codec, cache, device, dtype, args.repeats),
                **storage_stats(codec.compress(cache), layout),
            }
            results.append(entry)
            logger.info(
                "ctx %d ratio %s: recompute %.0f ms, compress %.0f ms, decompress %.0f ms",
                context,
                label,
                recompute_ms,
                entry["compress_ms"]["total"],
                entry["decompress_ms"]["total"],
            )
        del cache
        release_memory(device)

    write_json(args.out, {"model": args.model, "device": device, "results": results})
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
