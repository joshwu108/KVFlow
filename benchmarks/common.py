"""Helpers shared by the benchmark scripts."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from kvflow.calibration import CalibrationConfig, CalibrationDataset, CalibrationDoc
from kvflow.codecs.kv_cache import CacheLayout, CompressedKVCache, KVCacheCodec
from kvflow.codecs.store import build_cache_codec, load_calibration, ratio_label
from kvflow.codecs.transform import inspect_blob

BYTES_PER_CACHE_VALUE = 2  # caches are held in half precision
TENSORS_PER_CACHE = 2  # keys and values


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def synchronize(device: str) -> None:
    """Block until queued accelerator work has finished, for honest timings."""
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def release_memory(device: str) -> None:
    if device == "mps":
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()


def load_model(name: str, device: str, dtype: str = "float16"):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype))
    return model.to(device).eval(), tokenizer


def load_cache_codecs(
    codec_dir: Path, ratios: list[float], layout: CacheLayout, **codec_kwargs
) -> dict[str, KVCacheCodec]:
    """One cache codec per requested compression ratio, keyed by ratio label."""
    bases, allocations = load_calibration(codec_dir)
    return {
        ratio_label(ratio): build_cache_codec(
            bases, allocations, ratio, layout, **codec_kwargs
        )
        for ratio in ratios
    }


@torch.no_grad()
def prefill(model, token_ids: torch.Tensor) -> DynamicCache:
    """Run the model over ``token_ids`` (shape ``(1, seq)``) and return its cache."""
    return model(input_ids=token_ids, use_cache=True).past_key_values


@torch.no_grad()
def continue_from(model, cache: DynamicCache, token_ids: torch.Tensor) -> torch.Tensor:
    """Logits for ``token_ids`` decoded on top of ``cache``; ``cache`` is left intact."""
    logits = model(input_ids=token_ids, past_key_values=copy.deepcopy(cache)).logits
    return logits[0].float()


def storage_stats(compressed: CompressedKVCache, layout: CacheLayout) -> dict:
    """Sizes and compression ratios for one compressed cache."""
    per_token = layout.num_features * TENSORS_PER_CACHE * BYTES_PER_CACHE_VALUE
    region_raw = compressed.num_compressed_tokens * per_token
    payload = sum(
        inspect_blob(blob).payload_bytes
        for blob in (compressed.key_blob, compressed.value_blob)
        if blob is not None
    )
    total_raw = compressed.seq_len * per_token
    return {
        "seq_len": compressed.seq_len,
        "compressed_tokens": compressed.num_compressed_tokens,
        "raw_bytes": total_raw,
        "stored_bytes": compressed.nbytes,
        "region_raw_bytes": region_raw,
        "region_quantized_bytes": payload,
        "region_stored_bytes": compressed.blob_bytes,
        "key_blob_bytes": len(compressed.key_blob or b""),
        "value_blob_bytes": len(compressed.value_blob or b""),
    }


def sample_documents(
    model_name: str,
    tokenizer,
    *,
    total_tokens: int,
    min_len: int,
    max_len: int,
    seed: int,
    exclude_ids: set[str] = frozenset(),
    openr1_share: float = 0.5,
) -> list[CalibrationDoc]:
    """Sample evaluation documents, skipping any used for calibration."""
    config = CalibrationConfig(
        model_name=model_name,
        total_tokens=total_tokens,
        openr1_share=openr1_share,
        long_share=0.0,
        min_len_tokens=min_len,
        max_len_tokens=max_len,
        short_long_boundary=max_len + 1,
        seed=seed,
    )
    docs = CalibrationDataset(config, tokenizer).iter_documents()
    return [doc for doc in docs if doc.doc_id not in exclude_ids]


def calibration_doc_ids(calibration_dir: Path | None) -> set[str]:
    if calibration_dir is None:
        return set()
    metadata = json.loads((calibration_dir / "documents.json").read_text())
    return {record["doc_id"] for record in metadata["documents"]}


def mean_and_stderr(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return float(array.mean()), 0.0
    return float(array.mean()), float(array.std(ddof=1) / np.sqrt(array.size))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
