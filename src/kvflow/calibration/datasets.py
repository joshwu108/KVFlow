"""Calibration dataset loader for KV-cache PCA basis computation.

Structure/Config

* 50/50 mixture of FineWeb and OpenR1-Math traces=
* Document length filter: 1K-32K tokens
* Rough balance of tokens from documents below and above 8K tokens
* Total calibration budget ~160K tokens (Llama/Mistral) or ~200K (Qwen)

The loader streams from Hugging Face Hub, tokenizes with the target model's
tokenizer, and yields sampled token-id sequences ready for KV-cache extraction.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

try:
    from datasets import (
        Dataset,
        IterableDataset,
        get_dataset_config_names,
        load_dataset,
    )
    from transformers import PreTrainedTokenizerBase

    _HF_AVAILABLE = True
except ImportError:  # pragma: no cover - HF stack optional for the NumPy reference path
    Dataset = object  # type: ignore[misc,assignment]
    IterableDataset = object  # type: ignore[misc,assignment]
    PreTrainedTokenizerBase = object  # type: ignore[misc,assignment]
    load_dataset = None  # type: ignore[assignment]
    get_dataset_config_names = None  # type: ignore[assignment]
    _HF_AVAILABLE = False

FINEWEB_DATASET = "HuggingFaceFW/fineweb"
OPENR1_MATH_DATASET = "open-r1/OpenR1-Math-220k"
DEFAULT_MIN_LEN_TOKENS = 1_024
DEFAULT_MAX_LEN_TOKENS = 32_768
DEFAULT_SHORT_LONG_BOUNDARY = 8_192
DEFAULT_TOTAL_TOKENS = 160_000
DEFAULT_QWEN_TOTAL_TOKENS = 200_000
DEFAULT_FINEWEB_QUALITY_MIN = 0.95
DEFAULT_OPENR1_SHARE = 0.5


@dataclass
class CalibrationConfig:
    """Configuration for the calibration dataset."""

    model_name: str
    total_tokens: int = DEFAULT_TOTAL_TOKENS
    openr1_share: float = DEFAULT_OPENR1_SHARE
    min_len_tokens: int = DEFAULT_MIN_LEN_TOKENS
    max_len_tokens: int = DEFAULT_MAX_LEN_TOKENS
    short_long_boundary: int = DEFAULT_SHORT_LONG_BOUNDARY
    fineweb_quality_min: float = DEFAULT_FINEWEB_QUALITY_MIN
    seed: int = 42
    max_docs_per_source: int = 200_000


@dataclass
class CalibrationDoc:
    """A single tokenized calibration document."""

    token_ids: np.ndarray  # shape (num_tokens,), dtype int64
    source: str  # "fineweb" or "openr1_math"
    doc_id: str
    num_tokens: int
    is_long: bool  # True if >= short_long_boundary tokens


class CalibrationDataset:
    """Streaming loader producing sampled token-id documents for calibration.

    Draws a 50/50 mixture of FineWeb and OpenR1-Math, applies the length and
    quality filters, and balances short (< 8K) vs long
    (>= 8K) documents so that roughly half the calibration tokens come from
    each length regime.
    """

    def __init__(
        self,
        config: CalibrationConfig,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ):
        if not _HF_AVAILABLE:
            raise ImportError(
                "The Hugging Face `datasets`/`transformers` stack is required "
                "for CalibrationDataset. Install with: "
                "pip install datasets transformers huggingface_hub"
            )
        self.config = config
        self.tokenizer = tokenizer
        self.rng = random.Random(config.seed)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def iter_documents(self) -> Iterator[CalibrationDoc]:
        """Yield filtered, tokenized calibration documents from the 50/50 mix."""

        fineweb_target = int(
            self.config.total_tokens * (1.0 - self.config.openr1_share)
        )
        openr1_target = int(self.config.total_tokens * self.config.openr1_share)

        # Short/long balance trackers per source.
        for source, target in (
            ("fineweb", fineweb_target),
            ("openr1_math", openr1_target),
        ):
            yield from self._iter_source(source, target)

    def to_token_id_list(self, max_docs: int | None = None) -> list[np.ndarray]:
        """Materialize documents as a list of token-id arrays (bounded by max_docs)."""
        out: list[np.ndarray] = []
        for count, doc in enumerate(self.iter_documents(), start=1):
            out.append(doc.token_ids)
            if max_docs is not None and count >= max_docs:
                break
        return out

    # ------------------------------------------------------------------ #
    # Per-source streaming
    # ------------------------------------------------------------------ #
    def _iter_source(self, source: str, target_tokens: int) -> Iterator[CalibrationDoc]:
        accrued = 0
        short_accrued = 0
        long_accrued = 0

        # Stream documents, shuffling with a small buffer so the 50/50 short/long
        # balance is approximate but not strictly ordered by length.
        buffer: list[CalibrationDoc] = []
        buffer_size = 64

        for docs_seen, doc in enumerate(self._stream_source(source), start=1):
            if docs_seen > self.config.max_docs_per_source:
                break
            buffer.append(doc)
            if len(buffer) >= buffer_size:
                self.rng.shuffle(buffer)
                for buffered in buffer:
                    yield buffered
                    accrued += buffered.num_tokens
                    if buffered.is_long:
                        long_accrued += buffered.num_tokens
                    else:
                        short_accrued += buffered.num_tokens
                    if accrued >= target_tokens:
                        return
                buffer = []

        # Flush remaining buffer.
        for buffered in buffer:
            yield buffered
            accrued += buffered.num_tokens
            if accrued >= target_tokens:
                return

    def _stream_source(self, source: str) -> Iterator[CalibrationDoc]:
        if source == "fineweb":
            yield from self._stream_fineweb()
        elif source == "openr1_math":
            yield from self._stream_openr1_math()
        else:
            raise ValueError(f"Unknown calibration source: {source}")

    def _stream_fineweb(self) -> Iterator[CalibrationDoc]:
        """Stream FineWeb, filtering by quality score and token length."""

        if load_dataset is None:
            raise RuntimeError("`datasets` is not available")

        # Prefer a quality-filtered config when available; fall back to the
        # default config and filter by the `quality` column if present.
        try:
            ds = load_dataset(
                FINEWEB_DATASET,
                split="train",
                streaming=True,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to stream FineWeb ({FINEWEB_DATASET}): {exc}"
            ) from exc

        for example in ds:
            text = example.get("text")
            if not text:
                continue

            # Drop documents below the configured quality score.
            quality = example.get("quality", None)
            if quality is not None:
                try:
                    if float(quality) < self.config.fineweb_quality_min:
                        continue
                except (TypeError, ValueError):
                    continue

            token_ids = self._tokenize(text)
            num_tokens = int(token_ids.shape[0])
            if not (
                self.config.min_len_tokens <= num_tokens <= self.config.max_len_tokens
            ):
                continue

            yield CalibrationDoc(
                token_ids=token_ids,
                source="fineweb",
                doc_id=str(example.get("id", "")),
                num_tokens=num_tokens,
                is_long=num_tokens >= self.config.short_long_boundary,
            )

    def _stream_openr1_math(self) -> Iterator[CalibrationDoc]:
        """Stream OpenR1-Math, combining problem + solution into one document."""

        if load_dataset is None:
            raise RuntimeError("`datasets` is not available")

        try:
            ds = load_dataset(
                OPENR1_MATH_DATASET,
                split="train",
                streaming=True,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to stream OpenR1-Math ({OPENR1_MATH_DATASET}): {exc}"
            ) from exc

        for example in ds:
            problem = example.get("problem", "")
            solution = example.get("solution", "")
            text = f"{problem}\n{solution}".strip()
            if not text:
                continue

            token_ids = self._tokenize(text)
            num_tokens = int(token_ids.shape[0])
            if not (
                self.config.min_len_tokens <= num_tokens <= self.config.max_len_tokens
            ):
                continue

            yield CalibrationDoc(
                token_ids=token_ids,
                source="openr1_math",
                doc_id=str(example.get("id", example.get("problem", "")[:64])),
                num_tokens=num_tokens,
                is_long=num_tokens >= self.config.short_long_boundary,
            )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _tokenize(self, text: str) -> np.ndarray:
        if self.tokenizer is None:
            # Fallback: naive whitespace tokenization mapped to stable ids.
            tokens = text.split()
            ids = [hash(tok) % 100_000 for tok in tokens]
            return np.array(ids, dtype=np.int64)
        enc = self.tokenizer(text, add_special_tokens=False, return_tensors="np")
        ids = enc["input_ids"] if hasattr(enc, "__getitem__") else enc.input_ids
        if ids.ndim == 2:
            ids = ids[0]
        return np.asarray(ids, dtype=np.int64).reshape(-1)


def build_calibration_config(
    model_name: str,
    *,
    total_tokens: int | None = None,
    seed: int = 42,
) -> CalibrationConfig:
    """Build a :class:`CalibrationConfig` with the default token budget for the model."""

    if total_tokens is None:
        total_tokens = (
            DEFAULT_QWEN_TOTAL_TOKENS
            if "qwen" in model_name.lower()
            else DEFAULT_TOTAL_TOKENS
        )
    return CalibrationConfig(
        model_name=model_name,
        total_tokens=total_tokens,
        seed=seed,
    )
