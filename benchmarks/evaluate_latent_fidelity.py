"""Next-token quality when the model reads a low-rank cache directly.

Same held-out documents, same split and same metrics as
``evaluate_fidelity.py``: the model is teacher-forced over each document's
final tokens and compared with the unmodified model. Here nothing is
compressed and restored. The attention layers read latent keys and values as
they are, at each requested pair of ranks.

Two ways of getting the context into the cache are measured:

* ``prefill``: the context is processed in one ordinary pass on full-size
  tokens, then held in latent form while the final tokens are decoded. This
  matches how ``evaluate_fidelity.py`` treats the codec.
* ``stepped``: every token of the document is decoded through the latent
  cache, so earlier approximation errors feed into later keys and values.

Example:

    python benchmarks/evaluate_latent_fidelity.py \\
        --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \\
        --bases artifacts/qwen-r1-1.5b/latent/head_bases.npz \\
        --calibration artifacts/qwen-r1-1.5b/calibration \\
        --out artifacts/qwen-r1-1.5b/results/latent_fidelity.json
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
from common import (
    calibration_doc_ids,
    configure_logging,
    continue_from,
    load_model,
    mean_and_stderr,
    pick_device,
    prefill,
    release_memory,
    sample_documents,
    write_json,
)
from evaluate_fidelity import prediction_metrics
from latent_common import (
    add_latent_arguments,
    cache_config,
    cache_ratio,
    latent_model,
    size_ratio,
)

from kvflow.calibration.head_basis import HeadBases

logger = logging.getLogger("evaluate_latent_fidelity")
MODES = ("prefill", "stepped")
METRICS = ("nll", "kl_from_uncompressed", "top1_agreement", "top1_accuracy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--total-tokens", type=int, default=80_000)
    parser.add_argument("--min-len", type=int, default=2_304)
    parser.add_argument("--max-len", type=int, default=8_192)
    parser.add_argument("--continuation", type=int, default=256)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument(
        "--doc-indices",
        type=int,
        nargs="+",
        default=None,
        help="evaluate only these documents of the sample (0-based)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default=None)
    add_latent_arguments(parser)
    return parser.parse_args()


def latent_logits(latent, mode: str, context: torch.Tensor, inputs: torch.Tensor):
    """Logits for ``inputs`` decoded on latent caches that hold ``context``."""
    latent.reset()
    if mode == "prefill":
        latent.prefill(context)
        return latent.step(inputs)[0].float()
    logits = latent.step(torch.cat([context, inputs], dim=1))
    return logits[0, context.shape[1] :].float()


def evaluate_document(
    model, bases: HeadBases, token_ids: torch.Tensor, args: argparse.Namespace
) -> dict:
    split = token_ids.shape[1] - args.continuation
    context, tail = token_ids[:, :split], token_ids[:, split:]
    inputs, targets = tail[:, :-1], tail[0, 1:]
    baseline = continue_from(model, prefill(model, context), inputs)
    results = {"uncompressed": prediction_metrics(baseline, baseline, targets)}
    for label in args.ranks:
        with latent_model(model, bases, label, cache_config(args)) as latent:
            for mode in args.modes:
                started = time.perf_counter()
                logits = latent_logits(latent, mode, context, inputs)
                metrics = prediction_metrics(logits, baseline, targets)
                metrics["seconds"] = time.perf_counter() - started
                metrics["cache_ratio"] = cache_ratio(
                    latent, bases, token_ids.shape[1] - 1
                )
                results[f"{label} {mode}"] = metrics
    return results


def aggregate(per_document: list[dict], labels: list[str]) -> dict:
    summary = {}
    for label in labels:
        rows = [doc["metrics"][label] for doc in per_document]
        entry = {}
        for name in METRICS:
            entry[name], entry[f"{name}_stderr"] = mean_and_stderr(
                [row[name] for row in rows]
            )
        entry["perplexity"] = float(np.exp(entry["nll"]))
        if "cache_ratio" in rows[0]:
            entry["cache_ratio"] = float(np.mean([row["cache_ratio"] for row in rows]))
        summary[label] = entry
    return summary


def summarize_sources(per_document: list[dict]) -> dict:
    """Averages over all documents and over each kind of document."""
    labels = list(per_document[0]["metrics"])
    summary = {"all": aggregate(per_document, labels)}
    for source in sorted({doc["source"] for doc in per_document}):
        subset = [doc for doc in per_document if doc["source"] == source]
        summary[source] = aggregate(subset, labels)
    return summary


def main() -> None:
    configure_logging()
    args = parse_args()
    device = pick_device(args.device)
    model, tokenizer = load_model(args.model, device, args.dtype)
    bases = HeadBases.load(args.bases)
    docs = sample_documents(
        args.model,
        tokenizer,
        total_tokens=args.total_tokens,
        min_len=args.min_len,
        max_len=args.max_len,
        seed=args.seed,
        exclude_ids=calibration_doc_ids(args.calibration),
    )[: args.max_docs]
    if args.doc_indices is not None:
        docs = [docs[index] for index in args.doc_indices]
    logger.info("evaluating %d documents", len(docs))

    per_document = []
    for index, doc in enumerate(docs):
        token_ids = torch.from_numpy(doc.token_ids)[None].to(device)
        metrics = evaluate_document(model, bases, token_ids, args)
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

    settings = {key: str(value) for key, value in vars(args).items() if key != "out"}
    write_json(
        args.out,
        {
            "model": args.model,
            "num_documents": len(docs),
            "continuation_tokens": args.continuation,
            "latent_token_size_ratio": {r: size_ratio(bases, r) for r in args.ranks},
            "settings": settings,
            "summary": summarize_sources(per_document),
            "documents": per_document,
        },
    )
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
