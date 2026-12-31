"""Multiple-choice accuracy (MMLU) when decoding from compressed caches.

Each question is presented after five worked examples from the same subject.
The model prefills the whole prompt except its last token, the cache is
compressed and restored, and the answer is read from the next-token scores of
the four option letters.
"""

from __future__ import annotations

import argparse
import logging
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
from datasets import load_dataset

from kvflow.codecs.kv_cache import CacheLayout

logger = logging.getLogger("evaluate_mmlu")
LETTERS = ("A", "B", "C", "D")
DATASET = "cais/mmlu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--codec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ratios", type=float, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--num-questions", type=int, default=300)
    parser.add_argument("--num-shots", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def format_question(row: dict, with_answer: bool) -> str:
    options = "\n".join(
        f"{letter}. {choice}"
        for letter, choice in zip(LETTERS, row["choices"], strict=True)
    )
    answer = f" {LETTERS[row['answer']]}\n\n" if with_answer else ""
    return f"{row['question'].strip()}\n{options}\nAnswer:{answer}"


def build_prompt(question: dict, shots: list[dict]) -> str:
    subject = question["subject"].replace("_", " ")
    header = f"The following are multiple choice questions (with answers) about {subject}.\n\n"
    examples = "".join(format_question(shot, with_answer=True) for shot in shots)
    return header + examples + format_question(question, with_answer=False)


def letter_token_ids(tokenizer) -> list[int]:
    ids = []
    for letter in LETTERS:
        encoded = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Option letter {letter!r} is not a single token.")
        ids.append(encoded[0])
    return ids


def predict(model, cache, last_token: torch.Tensor, option_ids: list[int]) -> int:
    """Index of the option letter the model scores highest."""
    scores = continue_from(model, cache, last_token)[-1, option_ids]
    return int(scores.argmax())


def accuracy_with_stderr(correct: list[bool]) -> dict:
    rate = float(np.mean(correct))
    return {
        "accuracy": rate,
        "stderr": float(np.sqrt(rate * (1 - rate) / len(correct))),
    }


def main() -> None:
    configure_logging()
    args = parse_args()
    device = pick_device(args.device)
    model, tokenizer = load_model(args.model, device)
    layout = CacheLayout.from_model_config(model.config)
    codecs = load_cache_codecs(args.codec, args.ratios, layout)
    option_ids = letter_token_ids(tokenizer)

    test = load_dataset(DATASET, "all", split="test").shuffle(seed=args.seed)
    dev_by_subject: dict[str, list[dict]] = {}
    for row in load_dataset(DATASET, "all", split="dev"):
        dev_by_subject.setdefault(row["subject"], []).append(row)

    labels = ["uncompressed", *codecs]
    correct = {label: [] for label in labels}
    unchanged = {label: [] for label in codecs}
    prompt_lengths = []
    for index, question in enumerate(test.select(range(args.num_questions))):
        shots = dev_by_subject[question["subject"]][: args.num_shots]
        token_ids = tokenizer(build_prompt(question, shots), return_tensors="pt")
        token_ids = token_ids["input_ids"].to(device)
        prompt_lengths.append(token_ids.shape[1])
        cache = prefill(model, token_ids[:, :-1])
        last_token = token_ids[:, -1:]

        baseline = predict(model, cache, last_token, option_ids)
        correct["uncompressed"].append(baseline == question["answer"])
        for label, codec in codecs.items():
            restored, _ = codec.roundtrip(cache)
            prediction = predict(model, restored, last_token, option_ids)
            correct[label].append(prediction == question["answer"])
            unchanged[label].append(prediction == baseline)
        release_memory(device)
        if (index + 1) % 50 == 0:
            logger.info("%d/%d questions", index + 1, args.num_questions)

    summary = {label: accuracy_with_stderr(correct[label]) for label in labels}
    for label in codecs:
        summary[label]["agreement_with_uncompressed"] = float(np.mean(unchanged[label]))
    write_json(
        args.out,
        {
            "model": args.model,
            "num_questions": args.num_questions,
            "num_shots": args.num_shots,
            "prompt_tokens_mean": float(np.mean(prompt_lengths)),
            "prompt_tokens_min": int(np.min(prompt_lengths)),
            "prompt_tokens_max": int(np.max(prompt_lengths)),
            "summary": summary,
        },
    )
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
