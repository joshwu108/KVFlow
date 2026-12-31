"""Key-value retrieval from a long context when decoding from compressed caches.

The prompt is a JSON object of random UUID pairs followed by a request for the
value of one key. Retrieval needs the model to attend precisely to a single
earlier position, which makes it sensitive to cache distortion. Scoring is
teacher-forced: an answer counts as retrieved when every token of the correct
value is the model's top prediction.
"""

from __future__ import annotations

import argparse
import logging
import random
import uuid
from pathlib import Path

import numpy as np
import torch
from common import (
    configure_logging,
    continue_from,
    load_cache_codecs,
    load_model,
    pick_device,
    prefill,
    release_memory,
    write_json,
)

from kvflow.codecs.kv_cache import CacheLayout

logger = logging.getLogger("evaluate_retrieval")
INSTRUCTION = (
    "Extract the value corresponding to the specified key in the JSON object below.\n\n"
    "JSON data:\n"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--codec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ratios", type=float, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--num-pairs", type=int, default=75)
    parser.add_argument("--num-examples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def make_example(
    rng: random.Random, num_pairs: int, target_index: int
) -> tuple[str, str]:
    """Return ``(prompt, answer)`` asking for the value at ``target_index``."""
    pairs = [
        (
            str(uuid.UUID(int=rng.getrandbits(128))),
            str(uuid.UUID(int=rng.getrandbits(128))),
        )
        for _ in range(num_pairs)
    ]
    body = ",\n".join(f' "{key}": "{value}"' for key, value in pairs)
    key, value = pairs[target_index]
    prompt = f'{INSTRUCTION}{{\n{body}\n}}\n\nKey: "{key}"\nCorresponding value: "'
    return prompt, value


def score(logits: torch.Tensor, answer_ids: torch.Tensor) -> tuple[bool, float]:
    hits = logits.argmax(-1) == answer_ids
    return bool(hits.all()), float(hits.float().mean())


def main() -> None:
    configure_logging()
    args = parse_args()
    device = pick_device(args.device)
    model, tokenizer = load_model(args.model, device)
    layout = CacheLayout.from_model_config(model.config)
    codecs = load_cache_codecs(args.codec, args.ratios, layout)
    rng = random.Random(args.seed)

    labels = ["uncompressed", *codecs]
    exact = {label: [] for label in labels}
    token_accuracy = {label: [] for label in labels}
    prompt_lengths = []
    for index in range(args.num_examples):
        # Spread the queried key evenly over the context across examples.
        target_index = (index * args.num_pairs) // args.num_examples
        prompt, answer = make_example(rng, args.num_pairs, target_index)
        prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        answer_ids = tokenizer(answer, add_special_tokens=False, return_tensors="pt")
        answer_ids = answer_ids["input_ids"].to(device)
        prompt_lengths.append(prompt_ids.shape[1])

        cache = prefill(model, prompt_ids[:, :-1])
        inputs = torch.cat([prompt_ids[:, -1:], answer_ids[:, :-1]], dim=1)
        caches = {"uncompressed": cache}
        for label, codec in codecs.items():
            caches[label] = codec.roundtrip(cache)[0]
        for label, active_cache in caches.items():
            is_exact, accuracy = score(
                continue_from(model, active_cache, inputs), answer_ids[0]
            )
            exact[label].append(is_exact)
            token_accuracy[label].append(accuracy)
        del caches
        release_memory(device)
        if (index + 1) % 10 == 0:
            logger.info("%d/%d examples", index + 1, args.num_examples)

    summary = {}
    for label in labels:
        rate = float(np.mean(exact[label]))
        summary[label] = {
            "exact_match": rate,
            "stderr": float(np.sqrt(rate * (1 - rate) / args.num_examples)),
            "token_accuracy": float(np.mean(token_accuracy[label])),
        }
    write_json(
        args.out,
        {
            "model": args.model,
            "num_examples": args.num_examples,
            "num_pairs": args.num_pairs,
            "prompt_tokens_mean": float(np.mean(prompt_lengths)),
            "summary": summary,
        },
    )
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
