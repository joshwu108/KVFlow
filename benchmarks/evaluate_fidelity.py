"""Compare decoding from compressed caches against uncompressed decoding.

For each held-out document the model prefills a context, the cache is
compressed and restored at every requested ratio, and the model is then
teacher-forced over the document's final tokens. Reported per ratio:

* cache reconstruction error (keys and values, position-free feature space)
* next-token loss / perplexity, and how often the top prediction is unchanged
* KL divergence from the uncompressed predictive distribution
* achieved storage ratios, before and after entropy coding

With ``--latent-bases`` the same documents are also decoded by the model
reading a low-rank cache directly, with no restore step, at each pair of
key/value ranks in ``--ranks``. Those rows are labelled ``latent K/V mode``
and are scored by the same code. ``--codec`` may then be left out.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import (
    calibration_doc_ids,
    configure_logging,
    continue_from,
    load_cache_codecs,
    load_model,
    mean_and_stderr,
    pick_device,
    prefill,
    release_memory,
    sample_documents,
    storage_stats,
    write_json,
)
from latent_common import MODES, add_latent_arguments, latent_document_metrics

from kvflow.calibration.head_basis import HeadBases
from kvflow.codecs.kv_cache import CacheLayout, KVCacheCodec

logger = logging.getLogger("evaluate_fidelity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--codec", type=Path, default=None)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--ratios", type=float, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--total-tokens", type=int, default=80_000)
    parser.add_argument("--min-len", type=int, default=2_304)
    parser.add_argument("--max-len", type=int, default=8_192)
    parser.add_argument("--continuation", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument(
        "--doc-indices",
        type=int,
        nargs="+",
        default=None,
        help="evaluate only these documents of the sample (0-based)",
    )
    parser.add_argument("--modes", nargs="+", default=["prefill"], choices=MODES)
    add_latent_arguments(parser, flag="--latent-bases", required=False)
    args = parser.parse_args()
    if args.codec is None and args.bases is None:
        parser.error("give --codec, --latent-bases, or both")
    return args


def relative_error(
    original: np.ndarray, restored: np.ndarray, mean: np.ndarray
) -> float:
    """Squared error as a fraction of the energy around the calibration mean.

    Measuring against centred energy matches what bit allocation optimises, and
    keeps a large constant offset in the features from hiding the error.
    """
    return float(np.sum((original - restored) ** 2) / np.sum((original - mean) ** 2))


def span_features(codec: KVCacheCodec, cache) -> tuple[np.ndarray, np.ndarray]:
    stacked = codec._stack_cache(cache)
    start, end = codec.compressed_span(stacked.shape[-2])
    return codec.to_features(stacked[..., start:end, :], start)


def prediction_metrics(
    logits: torch.Tensor, baseline_logits: torch.Tensor, targets: torch.Tensor
) -> dict:
    """Metrics for logits that predict ``targets`` position by position."""
    log_probs = F.log_softmax(logits, dim=-1)
    baseline_log_probs = F.log_softmax(baseline_logits, dim=-1)
    kl = (baseline_log_probs.exp() * (baseline_log_probs - log_probs)).sum(-1)
    return {
        "nll": float(F.nll_loss(log_probs, targets)),
        "kl_from_uncompressed": float(kl.mean()),
        "top1_agreement": float(
            (logits.argmax(-1) == baseline_logits.argmax(-1)).float().mean()
        ),
        "top1_accuracy": float((logits.argmax(-1) == targets).float().mean()),
    }


def evaluate_document(
    model, codecs, token_ids: torch.Tensor, continuation: int, latent=None
) -> dict:
    context, tail = token_ids[:, :-continuation], token_ids[:, -continuation:]
    inputs, targets = tail[:, :-1], tail[0, 1:]
    cache = prefill(model, context)
    baseline_logits = continue_from(model, cache, inputs)
    results = {
        "uncompressed": prediction_metrics(baseline_logits, baseline_logits, targets)
    }
    if latent is not None:
        bases, args = latent
        tokens = {
            "context": context,
            "inputs": inputs,
            "targets": targets,
            "baseline": baseline_logits,
        }
        results.update(
            latent_document_metrics(model, bases, args, tokens, prediction_metrics)
        )
    if not codecs:
        return results
    reference_codec = next(iter(codecs.values()))
    original_keys, original_values = span_features(reference_codec, cache)

    for label, codec in codecs.items():
        restored, compressed = codec.roundtrip(cache)
        restored_keys, restored_values = span_features(codec, restored)
        metrics = prediction_metrics(
            continue_from(model, restored, inputs), baseline_logits, targets
        )
        metrics["key_relative_error"] = relative_error(
            original_keys, restored_keys, codec.key_codec.mean
        )
        metrics["value_relative_error"] = relative_error(
            original_values, restored_values, codec.value_codec.mean
        )
        metrics.update(storage_stats(compressed, codec.layout))
        results[label] = metrics
        del restored
    return results


def aggregate(per_document: list[dict], labels: list[str]) -> dict:
    summary = {}
    for label in labels:
        rows = [doc["metrics"][label] for doc in per_document]
        entry = {}
        for name in ("nll", "kl_from_uncompressed", "top1_agreement", "top1_accuracy"):
            entry[name], entry[f"{name}_stderr"] = mean_and_stderr(
                [row[name] for row in rows]
            )
        entry["perplexity"] = float(np.exp(entry["nll"]))
        for name in ("cache_ratio", "latent_token_ratio"):
            if name in rows[0]:
                entry[name] = float(np.mean([row[name] for row in rows]))
        if "raw_bytes" in rows[0]:
            for name in ("key_relative_error", "value_relative_error"):
                entry[name] = float(np.mean([row[name] for row in rows]))
            totals = {
                key: sum(row[key] for row in rows)
                for key in (
                    "raw_bytes",
                    "stored_bytes",
                    "region_raw_bytes",
                    "region_quantized_bytes",
                    "region_stored_bytes",
                    "key_blob_bytes",
                    "value_blob_bytes",
                )
            }
            entry["ratio_quantized"] = (
                totals["region_raw_bytes"] / totals["region_quantized_bytes"]
            )
            entry["ratio_stored"] = (
                totals["region_raw_bytes"] / totals["region_stored_bytes"]
            )
            entry["entropy_coding_gain"] = (
                totals["region_quantized_bytes"] / totals["region_stored_bytes"]
            )
            entry["ratio_whole_cache"] = totals["raw_bytes"] / totals["stored_bytes"]
            entry["key_ratio_stored"] = (
                totals["region_raw_bytes"] / 2 / totals["key_blob_bytes"]
            )
            entry["value_ratio_stored"] = (
                totals["region_raw_bytes"] / 2 / totals["value_blob_bytes"]
            )
        summary[label] = entry
    return summary


def held_out_documents(args: argparse.Namespace, tokenizer) -> list:
    """Evaluation documents: never seen in calibration, optionally a subset."""
    docs = sample_documents(
        args.model,
        tokenizer,
        total_tokens=args.total_tokens,
        min_len=args.min_len,
        max_len=args.max_len,
        seed=args.seed,
        exclude_ids=calibration_doc_ids(args.calibration),
    )
    if args.doc_indices is not None:
        docs = [docs[index] for index in args.doc_indices]
    return docs


def main() -> None:
    configure_logging()
    args = parse_args()
    device = pick_device(args.device)
    model, tokenizer = load_model(args.model, device, args.dtype)
    codecs = {}
    if args.codec is not None:
        layout = CacheLayout.from_model_config(model.config)
        codecs = load_cache_codecs(args.codec, args.ratios, layout)
    latent = None if args.bases is None else (HeadBases.load(args.bases), args)
    docs = held_out_documents(args, tokenizer)
    logger.info("evaluating %d documents", len(docs))

    per_document = []
    for index, doc in enumerate(docs):
        token_ids = torch.from_numpy(doc.token_ids)[None].to(device)
        metrics = evaluate_document(model, codecs, token_ids, args.continuation, latent)
        per_document.append(
            {"source": doc.source, "num_tokens": doc.num_tokens, "metrics": metrics}
        )
        release_memory(device)
        logger.info(
            "doc %d/%d (%s, %d tokens)",
            index + 1,
            len(docs),
            doc.source,
            doc.num_tokens,
        )

    labels = list(per_document[0]["metrics"])
    summary = {"all": aggregate(per_document, labels)}
    for source in sorted({doc["source"] for doc in per_document}):
        subset = [doc for doc in per_document if doc["source"] == source]
        summary[source] = aggregate(subset, labels)
    write_json(
        args.out,
        {
            "model": args.model,
            "num_documents": len(docs),
            "continuation_tokens": args.continuation,
            "summary": summary,
            "documents": per_document,
        },
    )
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
