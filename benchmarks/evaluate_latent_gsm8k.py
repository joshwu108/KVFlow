"""Greedy generation on GSM8K word problems, stock model versus latent caches.

Perplexity scores one token at a time with the right history always given.
Generation is harsher: the model reads its own earlier output, so a small
error can send the whole answer somewhere else. Each question is answered by
the unmodified model and by the model on latent caches at every requested
pair of ranks, and the final number is compared with the reference answer.

The prompt is processed in one ordinary pass; from then on every generated
token is decoded on the latent cache, which grows as the answer grows.

Questions are answered in batches. A batch holds questions whose prompts have
the same number of tokens, so no padding is needed and no question sees
anything but its own text. The questions used are therefore the ones with the
most common prompt lengths, taken in dataset order.

With greedy decoding this model sometimes repeats itself until the token
limit and never states an answer. ``--force-from results.json`` takes such
runs from an earlier result file, replays them to the point where they were
cut off, appends "The final answer is" and reads the number the model then
writes. Every question then has a final answer.

Example:

    python benchmarks/evaluate_latent_gsm8k.py \\
        --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \\
        --bases artifacts/qwen-r1-1.5b/latent/head_bases.npz \\
        --out artifacts/qwen-r1-1.5b/results/latent_gsm8k.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import torch
from common import configure_logging, load_model, pick_device, write_json
from datasets import load_dataset
from latent_common import add_latent_arguments, cache_config, latent_model

from kvflow.calibration.head_basis import HeadBases

logger = logging.getLogger("evaluate_latent_gsm8k")
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")
STOCK = "stock"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--questions", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--skip-stock", action="store_true")
    parser.add_argument("--force-from", type=Path, default=None)
    parser.add_argument("--force-tokens", type=int, default=12)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default=None)
    add_latent_arguments(parser)
    return parser.parse_args()


def to_number(text: str) -> float | None:
    """The last number written in ``text``, or ``None`` if there is none."""
    found = NUMBER.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def final_answer(text: str) -> float | None:
    """The number the model settled on.

    The last ``\\boxed{...}`` wins. Without one, the last number after the
    reasoning block is used, so an answer stated in plain words still counts.
    """
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if boxed:
        return to_number(boxed[-1])
    return to_number(text.rsplit("</think>", 1)[-1])


def is_correct(answer: float | None, reference: float) -> bool:
    return answer is not None and abs(answer - reference) < 1e-4


def build_prompt(tokenizer, question: str) -> list[int]:
    messages = [{"role": "user", "content": f"{question}\n{INSTRUCTION}"}]
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True
    )
    return list(encoded["input_ids"])


def choose_batches(prompts: list[list[int]], count: int, size: int) -> list[list[int]]:
    """Indices of ``count`` questions, grouped into batches of equal prompt length.

    Lengths are taken from the most common downwards, and questions of one
    length in dataset order, so the choice depends only on the dataset.
    """
    by_length: dict[int, list[int]] = {}
    for index, prompt in enumerate(prompts):
        by_length.setdefault(len(prompt), []).append(index)
    groups = sorted(by_length.values(), key=lambda group: (-len(group), group[0]))
    batches: list[list[int]] = []
    remaining = count
    for group in groups:
        for start in range(0, len(group), size):
            batch = group[start : start + min(size, remaining)]
            if batch:
                batches.append(batch)
                remaining -= len(batch)
            if remaining == 0:
                return batches
    return batches


def stock_generate(model, ids: torch.Tensor, limit: int, stop_id: int) -> torch.Tensor:
    with torch.no_grad():
        output = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=limit,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=stop_id,
            pad_token_id=stop_id,
        )
    return output[:, ids.shape[1] :]


def record(tokenizer, generated: list[int], reference: float, stop_id: int) -> dict:
    """One answer; ``generated`` may run on past the stop token."""
    finished = stop_id in generated
    tokens = generated[: generated.index(stop_id) + 1] if finished else generated
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    answer = final_answer(text)
    return {
        "answer": answer,
        "correct": is_correct(answer, reference),
        "new_tokens": len(tokens),
        "finished": finished,
        "gave_boxed_answer": "\\boxed" in text,
        "token_ids": tokens,
    }


def answer_batch(model, tokenizer, bases, items: list[dict], args) -> list[dict]:
    """Every setting's answers to one batch of equal-length prompts."""
    device = next(model.parameters()).device
    ids = torch.tensor([item["prompt"] for item in items], device=device)
    stop_id = tokenizer.eos_token_id
    outputs = {}
    if not args.skip_stock:
        outputs[STOCK] = stock_generate(model, ids, args.max_new_tokens, stop_id)
    for label in args.ranks:
        with latent_model(model, bases, label, cache_config(args)) as latent:
            outputs[label] = latent.generate(
                ids, args.max_new_tokens, stop_ids=[stop_id], exact_prefill=True
            )
    rows = []
    for row, item in enumerate(items):
        runs = {
            label: record(tokenizer, tokens[row].tolist(), item["reference"], stop_id)
            for label, tokens in outputs.items()
        }
        rows.append(
            {
                "question_index": item["index"],
                "prompt_tokens": len(item["prompt"]),
                "reference": item["reference"],
                "runs": runs,
            }
        )
    return rows


def forcing_suffix(tokenizer, text: str) -> list[int]:
    """Tokens that make the model state its answer, closing the reasoning if open."""
    close = "" if "</think>" in text else "\n</think>\n"
    return tokenizer.encode(
        f"{close}\n\nThe final answer is \\boxed{{", add_special_tokens=False
    )


def forced_tokens(model, latent, rows: list[dict], label: str, args) -> torch.Tensor:
    """What a group of cut-off runs writes once told to give the answer.

    Every row has the same prompt length and the same forcing suffix. The
    latent path replays the run as it happened: an ordinary pass over the
    prompt, then one decode step per generated token.
    """
    device = next(model.parameters()).device
    prompts = torch.tensor([row["prompt"] for row in rows], device=device)
    history = torch.tensor(
        [row["runs"][label]["token_ids"] + row["suffix"] for row in rows], device=device
    )
    if latent is None:
        ids = torch.cat([prompts, history], dim=1)
        return stock_generate(model, ids, args.force_tokens, model.config.eos_token_id)
    latent.reset()
    latent.prefill(prompts)
    logits = latent.step(history)
    written = []
    for _ in range(args.force_tokens):
        written.append(logits[:, -1].argmax(dim=-1, keepdim=True))
        logits = latent.step(written[-1])
    return torch.cat(written, dim=1)


def force_answers(model, tokenizer, bases, rows: list[dict], label: str, args) -> None:
    """Add ``forced_answer`` to every run of ``label`` that never finished."""
    groups: dict[tuple[int, int, int], list[dict]] = {}
    for row in rows:
        run = row["runs"][label]
        if run["finished"]:
            continue
        text = tokenizer.decode(run["token_ids"], skip_special_tokens=True)
        row["suffix"] = forcing_suffix(tokenizer, text)
        key = (len(row["prompt"]), len(run["token_ids"]), len(row["suffix"]))
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        if label == STOCK:
            written = forced_tokens(model, None, group, label, args)
        else:
            with latent_model(model, bases, label, cache_config(args)) as latent:
                written = forced_tokens(model, latent, group, label, args)
        for row, tokens in zip(group, written.tolist(), strict=True):
            text = tokenizer.decode(tokens, skip_special_tokens=True).split("}")[0]
            run = row["runs"][label]
            run["forced_answer"] = to_number(text)
            run["forced_correct"] = is_correct(run["forced_answer"], row["reference"])
        logger.info("%s: forced %d answers", label, len(group))


def final_scores(rows: list[dict], label: str) -> dict:
    """Accuracy when a run that never finished is scored by its forced answer."""
    runs = [row["runs"][label] for row in rows]
    final = [
        run["correct"] if run["finished"] else run["forced_correct"] for run in runs
    ]
    return {
        "final_accuracy": float(np.mean(final)),
        "finished": int(sum(run["finished"] for run in runs)),
        "finished_correct": int(sum(run["correct"] for run in runs if run["finished"])),
        "forced": int(sum(not run["finished"] for run in runs)),
        "forced_correct": int(
            sum(run["forced_correct"] for run in runs if not run["finished"])
        ),
    }


def force_from(model, tokenizer, bases, args: argparse.Namespace) -> None:
    """Second pass over a result file: give every cut-off run a final answer."""
    report = json.loads(args.force_from.read_text())
    data = load_dataset("openai/gsm8k", "main", split="test")
    rows = report["questions"]
    for row in rows:
        question = data[row["question_index"]]["question"]
        row["prompt"] = build_prompt(tokenizer, question)
    for label in rows[0]["runs"]:
        force_answers(model, tokenizer, bases, rows, label, args)
        report["summary"][label].update(final_scores(rows, label))
    for row in rows:
        row.pop("suffix", None)
    write_json(args.out, report)
    logger.info("wrote %s", args.out)


def summarize(rows: list[dict], label: str) -> dict:
    """Accuracy of one setting, and how closely it follows the stock model."""
    mine = [row["runs"][label] for row in rows]
    correct = np.array([run["correct"] for run in mine], dtype=np.float64)
    entry = {
        "accuracy": float(correct.mean()),
        "accuracy_stderr": float(
            np.sqrt(correct.mean() * (1 - correct.mean()) / len(mine))
        ),
        "finished": float(np.mean([run["finished"] for run in mine])),
        "gave_boxed_answer": float(np.mean([run["gave_boxed_answer"] for run in mine])),
        "correct_given_boxed_answer": float(
            np.mean(
                [run["correct"] for run in mine if run["gave_boxed_answer"]] or [0.0]
            )
        ),
        "mean_new_tokens": float(np.mean([run["new_tokens"] for run in mine])),
    }
    if STOCK in rows[0]["runs"] and label != STOCK:
        stock = [row["runs"][STOCK] for row in rows]
        pairs = list(zip(mine, stock, strict=True))
        entry["same_answer_as_stock"] = float(
            np.mean([a["answer"] == b["answer"] for a, b in pairs])
        )
        entry["same_text_as_stock"] = float(
            np.mean([a["token_ids"] == b["token_ids"] for a, b in pairs])
        )
        entry["right_to_wrong"] = int(
            sum(b["correct"] and not a["correct"] for a, b in pairs)
        )
        entry["wrong_to_right"] = int(
            sum(a["correct"] and not b["correct"] for a, b in pairs)
        )
    return entry


def main() -> None:
    configure_logging()
    args = parse_args()
    device = pick_device(args.device)
    model, tokenizer = load_model(args.model, device, args.dtype)
    bases = HeadBases.load(args.bases)
    if args.force_from is not None:
        force_from(model, tokenizer, bases, args)
        return
    data = load_dataset("openai/gsm8k", "main", split="test")
    prompts = [build_prompt(tokenizer, item["question"]) for item in data]
    batches = choose_batches(prompts, args.questions, args.batch_size)
    settings = {key: str(value) for key, value in vars(args).items() if key != "out"}

    rows: list[dict] = []
    for number, batch in enumerate(batches):
        items = [
            {
                "index": index,
                "prompt": prompts[index],
                "reference": float(
                    data[index]["answer"].split("####")[-1].strip().replace(",", "")
                ),
            }
            for index in batch
        ]
        rows.extend(answer_batch(model, tokenizer, bases, items, args))
        summary = {label: summarize(rows, label) for label in rows[0]["runs"]}
        write_json(
            args.out,
            {
                "model": args.model,
                "num_questions": len(rows),
                "settings": settings,
                "summary": summary,
                "questions": rows,
            },
        )
        logger.info(
            "batch %d/%d (%d questions, %d prompt tokens)  %s",
            number + 1,
            len(batches),
            len(batch),
            len(prompts[batch[0]]),
            {label: round(entry["accuracy"], 3) for label, entry in summary.items()},
        )
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
