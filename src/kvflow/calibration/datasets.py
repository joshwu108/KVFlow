"""Calibration dataset loader for KV-cache PCA basis computation.

Builds a token budget out of two sources and two document-length regimes:

* sources: FineWeb (general web text) and OpenR1-Math (reasoning traces),
  split by ``openr1_share``
* regimes: "short" documents below ``short_long_boundary`` tokens and "long"
  documents at or above it, split by ``long_share``

Each (source, regime) pair is a bucket with its own token target. Documents
are streamed from the Hugging Face Hub, tokenized with the target model's
tokenizer, filtered by length (and by language score for FineWeb), and
accepted only while they bring their bucket closer to its target.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from datasets import load_dataset
    from transformers import AutoTokenizer, PreTrainedTokenizerBase

    _HF_AVAILABLE = True
except ImportError:  # pragma: no cover - HF stack optional for the NumPy reference path
    PreTrainedTokenizerBase = object  # type: ignore[misc,assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    load_dataset = None  # type: ignore[assignment]
    _HF_AVAILABLE = False

logger = logging.getLogger(__name__)

FINEWEB_DATASET = "HuggingFaceFW/fineweb"
FINEWEB_SUBSET = "sample-10BT"
FINEWEB_SCORE_COLUMN = "language_score"
FINEWEB_TOKEN_COUNT_COLUMN = "token_count"
OPENR1_MATH_DATASET = "open-r1/OpenR1-Math-220k"
SOURCE_FINEWEB = "fineweb"
SOURCE_OPENR1_MATH = "openr1_math"

DEFAULT_MIN_LEN_TOKENS = 1_024
DEFAULT_MAX_LEN_TOKENS = 32_768
DEFAULT_SHORT_LONG_BOUNDARY = 8_192
DEFAULT_TOTAL_TOKENS = 160_000
DEFAULT_QWEN_TOTAL_TOKENS = 200_000
DEFAULT_FINEWEB_QUALITY_MIN = 0.95
DEFAULT_OPENR1_SHARE = 0.5
DEFAULT_LONG_SHARE = 0.5
DEFAULT_SHUFFLE_BUFFER = 1_000

# Rough characters-per-token ratio, used only to skip documents that are
# obviously the wrong length before paying for tokenization.
_CHARS_PER_TOKEN_ESTIMATE = 3.5
# A document is tokenized unless its estimated length is off by more than this
# factor from the range still needed, so a poor estimate cannot reject a
# document that would actually fit.
_ESTIMATE_SLACK = 2.0


@dataclass
class CalibrationConfig:
    """Configuration for the calibration dataset."""

    model_name: str
    total_tokens: int = DEFAULT_TOTAL_TOKENS
    openr1_share: float = DEFAULT_OPENR1_SHARE
    long_share: float = DEFAULT_LONG_SHARE
    min_len_tokens: int = DEFAULT_MIN_LEN_TOKENS
    max_len_tokens: int = DEFAULT_MAX_LEN_TOKENS
    short_long_boundary: int = DEFAULT_SHORT_LONG_BOUNDARY
    fineweb_quality_min: float = DEFAULT_FINEWEB_QUALITY_MIN
    fineweb_subset: str = FINEWEB_SUBSET
    seed: int = 42
    shuffle_buffer: int = DEFAULT_SHUFFLE_BUFFER
    # Upper bound on documents read per source, so an unfillable bucket cannot
    # keep the stream open indefinitely.
    max_docs_per_source: int = 200_000


@dataclass
class CalibrationDoc:
    """A single tokenized calibration document."""

    token_ids: np.ndarray  # shape (num_tokens,), dtype int64
    source: str  # SOURCE_FINEWEB or SOURCE_OPENR1_MATH
    doc_id: str
    num_tokens: int
    is_long: bool  # True if >= short_long_boundary tokens


@dataclass
class _Bucket:
    """Token accounting for one (source, length regime) pair."""

    min_len: int  # inclusive
    max_len: int  # inclusive
    target: int
    accrued: int = 0

    @property
    def remaining(self) -> int:
        return self.target - self.accrued

    @property
    def is_closed(self) -> bool:
        # Once the shortfall is under half the shortest admissible document,
        # no further document can bring the bucket closer to its target.
        return self.remaining <= self.min_len / 2

    def accepts(self, num_tokens: int) -> bool:
        if self.is_closed or not self.min_len <= num_tokens <= self.max_len:
            return False
        return abs(self.remaining - num_tokens) < self.remaining


class CalibrationDataset:
    """Streaming loader producing sampled token-id documents for calibration."""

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
        _validate_config(config)
        self.config = config
        self._tokenizer = tokenizer

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """The target model's tokenizer, loaded on first use if not supplied."""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        return self._tokenizer

    def iter_documents(self) -> Iterator[CalibrationDoc]:
        """Yield accepted documents, FineWeb first and then OpenR1-Math."""
        openr1_tokens = int(self.config.total_tokens * self.config.openr1_share)
        fineweb_tokens = self.config.total_tokens - openr1_tokens
        yield from self._iter_source(SOURCE_FINEWEB, fineweb_tokens)
        yield from self._iter_source(SOURCE_OPENR1_MATH, openr1_tokens)

    def to_token_id_list(self, max_docs: int | None = None) -> list[np.ndarray]:
        """Materialize documents as a list of token-id arrays (bounded by max_docs)."""
        out: list[np.ndarray] = []
        for count, doc in enumerate(self.iter_documents(), start=1):
            out.append(doc.token_ids)
            if max_docs is not None and count >= max_docs:
                break
        return out

    # ------------------------------------------------------------------ #
    # Bucket filling
    # ------------------------------------------------------------------ #
    def _iter_source(self, source: str, target_tokens: int) -> Iterator[CalibrationDoc]:
        buckets = self._make_buckets(target_tokens)
        if all(bucket.is_closed for bucket in buckets.values()):
            return

        examples = self._stream_examples(source)
        for docs_seen, example in enumerate(examples, start=1):
            if docs_seen > self.config.max_docs_per_source:
                break
            doc = self._example_to_doc(source, example, buckets)
            if doc is None:
                continue
            buckets[doc.is_long].accrued += doc.num_tokens
            yield doc
            if all(bucket.is_closed for bucket in buckets.values()):
                return

        for is_long, bucket in buckets.items():
            if not bucket.is_closed:
                logger.warning(
                    "%s %s bucket under-filled: %d of %d tokens",
                    source,
                    "long" if is_long else "short",
                    bucket.accrued,
                    bucket.target,
                )

    def _make_buckets(self, target_tokens: int) -> dict[bool, _Bucket]:
        """Buckets for one source, keyed by ``is_long``."""
        config = self.config
        long_target = int(target_tokens * config.long_share)
        return {
            False: _Bucket(
                min_len=config.min_len_tokens,
                max_len=min(config.short_long_boundary - 1, config.max_len_tokens),
                target=target_tokens - long_target,
            ),
            True: _Bucket(
                min_len=max(config.short_long_boundary, config.min_len_tokens),
                max_len=config.max_len_tokens,
                target=long_target,
            ),
        }

    def _example_to_doc(
        self, source: str, example: dict[str, Any], buckets: dict[bool, _Bucket]
    ) -> CalibrationDoc | None:
        """Turn a raw dataset row into a document, or None if it is not wanted."""
        if source == SOURCE_FINEWEB:
            parsed = self._parse_fineweb(example)
        else:
            parsed = self._parse_openr1_math(example)
        if parsed is None:
            return None
        text, doc_id, estimated_tokens = parsed

        open_buckets = [b for b in buckets.values() if not b.is_closed]
        if not _may_fit(estimated_tokens, open_buckets):
            return None

        token_ids = self._tokenize(text)
        num_tokens = int(token_ids.shape[0])
        is_long = num_tokens >= self.config.short_long_boundary
        if not buckets[is_long].accepts(num_tokens):
            return None
        return CalibrationDoc(
            token_ids=token_ids,
            source=source,
            doc_id=doc_id,
            num_tokens=num_tokens,
            is_long=is_long,
        )

    # ------------------------------------------------------------------ #
    # Source-specific parsing
    # ------------------------------------------------------------------ #
    def _parse_fineweb(self, example: dict[str, Any]) -> tuple[str, str, float] | None:
        text = example.get("text")
        if not text:
            return None
        if FINEWEB_SCORE_COLUMN not in example:
            raise KeyError(
                f"FineWeb rows are expected to carry `{FINEWEB_SCORE_COLUMN}`; "
                f"got columns {sorted(example)}"
            )
        if float(example[FINEWEB_SCORE_COLUMN]) < self.config.fineweb_quality_min:
            return None
        estimated = example.get(FINEWEB_TOKEN_COUNT_COLUMN)
        if estimated is None:
            estimated = len(text) / _CHARS_PER_TOKEN_ESTIMATE
        return text, str(example.get("id", "")), float(estimated)

    @staticmethod
    def _parse_openr1_math(example: dict[str, Any]) -> tuple[str, str, float] | None:
        """Join the problem with its first complete reasoning trace."""
        problem = example.get("problem") or ""
        generations = example.get("generations") or []
        completeness = example.get("is_reasoning_complete") or [True] * len(generations)
        trace = next(
            (
                generation
                for generation, is_complete in zip(
                    generations, completeness, strict=False
                )
                if generation and is_complete
            ),
            None,
        )
        if not problem or trace is None:
            return None
        text = f"{problem}\n\n{trace}"
        return (
            text,
            str(example.get("uuid", "")),
            len(text) / _CHARS_PER_TOKEN_ESTIMATE,
        )

    # ------------------------------------------------------------------ #
    # Streaming and tokenization
    # ------------------------------------------------------------------ #
    def _stream_examples(self, source: str) -> Iterable[dict[str, Any]]:
        if source == SOURCE_FINEWEB:
            name, subset = FINEWEB_DATASET, self.config.fineweb_subset
        elif source == SOURCE_OPENR1_MATH:
            name, subset = OPENR1_MATH_DATASET, None
        else:
            raise ValueError(f"Unknown calibration source: {source}")

        try:
            stream = load_dataset(name, subset, split="train", streaming=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to stream {name}: {exc}") from exc
        return stream.shuffle(
            seed=self.config.seed, buffer_size=self.config.shuffle_buffer
        )

    def _tokenize(self, text: str) -> np.ndarray:
        # Special tokens are kept so documents start the way the model sees
        # real prompts (e.g. with a beginning-of-sequence token).
        encoded = self.tokenizer(text, add_special_tokens=True, return_tensors="np")
        return np.asarray(encoded["input_ids"], dtype=np.int64).reshape(-1)


def summarize_documents(docs: Iterable[CalibrationDoc]) -> dict[str, dict[str, int]]:
    """Document and token counts per ``"<source>/<short|long>"`` bucket."""
    summary: dict[str, dict[str, int]] = {}
    for doc in docs:
        key = f"{doc.source}/{'long' if doc.is_long else 'short'}"
        bucket = summary.setdefault(key, {"docs": 0, "tokens": 0})
        bucket["docs"] += 1
        bucket["tokens"] += doc.num_tokens
    return summary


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


def _may_fit(estimated_tokens: float, open_buckets: list[_Bucket]) -> bool:
    """Whether a document of roughly this length could land in an open bucket."""
    return any(
        bucket.min_len / _ESTIMATE_SLACK
        <= estimated_tokens
        <= bucket.max_len * _ESTIMATE_SLACK
        for bucket in open_buckets
    )


def _validate_config(config: CalibrationConfig) -> None:
    if config.total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {config.total_tokens}")
    if not 0.0 <= config.openr1_share <= 1.0:
        raise ValueError(f"openr1_share must be in [0, 1], got {config.openr1_share}")
    if not 0.0 <= config.long_share <= 1.0:
        raise ValueError(f"long_share must be in [0, 1], got {config.long_share}")
    if not 0 < config.min_len_tokens <= config.max_len_tokens:
        raise ValueError(
            "Expected 0 < min_len_tokens <= max_len_tokens, got "
            f"{config.min_len_tokens} and {config.max_len_tokens}"
        )
