"""Tests for the calibration dataset loader (no network required).

The Hugging Face Hub is replaced with in-memory row lists, and tokenization
with a whitespace tokenizer, so document lengths are exact word counts.
"""

import logging

import numpy as np
import pytest

import kvflow.calibration.datasets as datasets_mod
from kvflow.calibration.datasets import (
    FINEWEB_DATASET,
    OPENR1_MATH_DATASET,
    SOURCE_FINEWEB,
    SOURCE_OPENR1_MATH,
    CalibrationConfig,
    CalibrationDataset,
    CalibrationDoc,
    build_calibration_config,
    summarize_documents,
)

MIN_LEN = 10
BOUNDARY = 100
MAX_LEN = 400


class _WordTokenizer:
    """One token per whitespace-separated word."""

    def __call__(self, text, add_special_tokens=False, return_tensors="np"):
        ids = [len(word) for word in text.split()]
        return {"input_ids": np.array([ids], dtype=np.int64)}


class _FakeStream:
    def __init__(self, rows):
        self.rows = rows
        self.shuffle_kwargs = None

    def shuffle(self, **kwargs):
        self.shuffle_kwargs = kwargs
        return self

    def __iter__(self):
        return iter(self.rows)


def _words(count: int) -> str:
    return " ".join(["w"] * count)


def _fineweb_row(num_words: int, score: float = 0.99, row_id: str = "fw") -> dict:
    return {
        "text": _words(num_words),
        "id": row_id,
        "language_score": score,
        "token_count": num_words,
    }


def _openr1_row(num_words: int, complete=(True,), row_id: str = "r1") -> dict:
    # The problem contributes one word; the first complete trace the rest.
    traces = [_words(num_words - 1) for _ in complete]
    return {
        "problem": "problem",
        "generations": traces,
        "is_reasoning_complete": list(complete),
        "uuid": row_id,
    }


def _config(**overrides) -> CalibrationConfig:
    defaults = {
        "model_name": "x",
        "total_tokens": 1200,
        "min_len_tokens": MIN_LEN,
        "max_len_tokens": MAX_LEN,
        "short_long_boundary": BOUNDARY,
    }
    return CalibrationConfig(**{**defaults, **overrides})


@pytest.fixture
def hub(monkeypatch):
    """Install fake datasets; returns the dict of rows to populate and call log."""
    state = {"rows": {FINEWEB_DATASET: [], OPENR1_MATH_DATASET: []}, "calls": []}

    def fake_load_dataset(name, subset=None, **kwargs):
        stream = _FakeStream(state["rows"][name])
        state["calls"].append((name, subset, kwargs, stream))
        return stream

    monkeypatch.setattr(datasets_mod, "load_dataset", fake_load_dataset)
    return state


def _collect(config: CalibrationConfig) -> list[CalibrationDoc]:
    return list(CalibrationDataset(config, _WordTokenizer()).iter_documents())


def test_build_calibration_config_defaults():
    config = build_calibration_config("meta-llama/Llama-3.1-8B")
    assert config.model_name == "meta-llama/Llama-3.1-8B"
    assert config.total_tokens == 160_000
    assert config.openr1_share == 0.5
    assert config.long_share == 0.5
    assert config.min_len_tokens == 1_024
    assert config.max_len_tokens == 32_768
    assert config.short_long_boundary == 8_192
    assert config.fineweb_quality_min == 0.95
    assert config.seed == 42


def test_build_calibration_config_qwen_total_tokens():
    config = build_calibration_config("Qwen/Qwen2.5-7B-Instruct")
    assert config.total_tokens == 200_000

    override = build_calibration_config("Qwen/Qwen2.5-7B-Instruct", total_tokens=50_000)
    assert override.total_tokens == 50_000


def test_constructing_the_dataset_does_not_touch_the_hub(hub):
    CalibrationDataset(_config(), _WordTokenizer())

    assert hub["calls"] == []


def test_tokens_are_balanced_across_sources_and_length_regimes(hub):
    hub["rows"][FINEWEB_DATASET] = [_fineweb_row(50), _fineweb_row(150)] * 20
    hub["rows"][OPENR1_MATH_DATASET] = [_openr1_row(60), _openr1_row(300)] * 20

    summary = summarize_documents(_collect(_config()))

    # 1200 tokens -> 300 per (source, regime) bucket.
    assert summary == {
        "fineweb/short": {"docs": 6, "tokens": 300},
        "fineweb/long": {"docs": 2, "tokens": 300},
        "openr1_math/short": {"docs": 5, "tokens": 300},
        "openr1_math/long": {"docs": 1, "tokens": 300},
    }


def test_documents_carry_source_length_class_and_token_ids(hub):
    hub["rows"][FINEWEB_DATASET] = [_fineweb_row(50, row_id="a")]
    hub["rows"][OPENR1_MATH_DATASET] = [_openr1_row(150, row_id="b")]

    docs = _collect(_config())

    assert [(d.source, d.doc_id, d.num_tokens, d.is_long) for d in docs] == [
        (SOURCE_FINEWEB, "a", 50, False),
        (SOURCE_OPENR1_MATH, "b", 150, True),
    ]
    assert docs[0].token_ids.dtype == np.int64
    assert docs[0].token_ids.shape == (50,)


def test_a_document_is_skipped_when_it_would_overshoot_more_than_it_helps(hub):
    # Short bucket target is 300. After 250 tokens, a 110-token document would
    # land 60 over (worse than 50 under) but a 60-token one lands 10 over.
    hub["rows"][FINEWEB_DATASET] = [
        _fineweb_row(50, row_id=f"s{i}") for i in range(5)
    ] + [_fineweb_row(110, row_id="too-big"), _fineweb_row(60, row_id="fits")]

    docs = _collect(_config(openr1_share=0.0, long_share=0.0, total_tokens=300))

    assert [d.doc_id for d in docs] == ["s0", "s1", "s2", "s3", "s4", "fits"]


def test_fineweb_rows_below_the_quality_threshold_are_dropped(hub):
    hub["rows"][FINEWEB_DATASET] = [
        _fineweb_row(50, score=0.94, row_id="low"),
        _fineweb_row(50, score=0.95, row_id="edge"),
        _fineweb_row(50, score=0.99, row_id="high"),
    ]

    docs = _collect(_config(openr1_share=0.0))

    assert [d.doc_id for d in docs] == ["edge", "high"]


def test_fineweb_rows_without_a_quality_score_raise(hub):
    hub["rows"][FINEWEB_DATASET] = [{"text": _words(50), "id": "x"}]

    with pytest.raises(KeyError, match="language_score"):
        _collect(_config(openr1_share=0.0))


def test_documents_outside_the_length_limits_are_dropped(hub):
    hub["rows"][FINEWEB_DATASET] = [
        _fineweb_row(MIN_LEN - 1, row_id="short"),
        _fineweb_row(MAX_LEN + 1, row_id="long"),
        _fineweb_row(MIN_LEN, row_id="min"),
        {"text": "", "id": "empty", "language_score": 1.0},
    ]

    docs = _collect(_config(openr1_share=0.0))

    assert [d.doc_id for d in docs] == ["min"]


def test_length_estimate_avoids_tokenizing_hopeless_documents(hub):
    tokenized = []

    class _CountingTokenizer(_WordTokenizer):
        def __call__(self, text, **kwargs):
            tokenized.append(text)
            return super().__call__(text, **kwargs)

    hub["rows"][FINEWEB_DATASET] = [
        {**_fineweb_row(50, row_id="tiny"), "token_count": 2},
        {**_fineweb_row(50, row_id="huge"), "token_count": 10 * MAX_LEN},
        _fineweb_row(50, row_id="plausible"),
    ]

    docs = list(
        CalibrationDataset(
            _config(openr1_share=0.0), _CountingTokenizer()
        ).iter_documents()
    )

    assert [d.doc_id for d in docs] == ["plausible"]
    assert len(tokenized) == 1


def test_openr1_document_is_problem_plus_first_complete_trace(hub):
    row = {
        "problem": "p1 p2",
        "generations": ["bad " * 30, _words(40), _words(70)],
        "is_reasoning_complete": [False, True, True],
        "uuid": "u",
    }
    hub["rows"][OPENR1_MATH_DATASET] = [row]

    docs = _collect(_config(openr1_share=1.0))

    assert len(docs) == 1
    assert docs[0].num_tokens == 2 + 40
    assert docs[0].doc_id == "u"


def test_openr1_rows_without_a_usable_trace_are_dropped(hub):
    hub["rows"][OPENR1_MATH_DATASET] = [
        _openr1_row(50, complete=(False,), row_id="incomplete"),
        {"problem": "p", "generations": [], "uuid": "none"},
        {"problem": "", "generations": [_words(50)], "uuid": "no-problem"},
        _openr1_row(50, row_id="ok"),
    ]

    docs = _collect(_config(openr1_share=1.0))

    assert [d.doc_id for d in docs] == ["ok"]


def test_streams_are_requested_with_subset_and_seeded_shuffle(hub):
    hub["rows"][FINEWEB_DATASET] = [_fineweb_row(50)]
    hub["rows"][OPENR1_MATH_DATASET] = [_openr1_row(50)]

    _collect(_config(seed=7, shuffle_buffer=11, fineweb_subset="sample-10BT"))

    (fw_name, fw_subset, fw_kwargs, fw_stream), (r1_name, r1_subset, _, _) = hub[
        "calls"
    ]
    assert (fw_name, fw_subset) == (FINEWEB_DATASET, "sample-10BT")
    assert (r1_name, r1_subset) == (OPENR1_MATH_DATASET, None)
    assert fw_kwargs == {"split": "train", "streaming": True}
    assert fw_stream.shuffle_kwargs == {"seed": 7, "buffer_size": 11}


def test_scan_stops_at_the_per_source_document_cap(hub, caplog):
    hub["rows"][FINEWEB_DATASET] = [_fineweb_row(50, row_id=str(i)) for i in range(50)]

    with caplog.at_level(logging.WARNING):
        docs = _collect(_config(openr1_share=0.0, max_docs_per_source=3))

    assert [d.doc_id for d in docs] == ["0", "1", "2"]
    assert "under-filled" in caplog.text


def test_a_source_with_zero_share_is_never_streamed(hub):
    hub["rows"][FINEWEB_DATASET] = [_fineweb_row(50)]

    _collect(_config(openr1_share=0.0))

    assert [call[0] for call in hub["calls"]] == [FINEWEB_DATASET]


def test_stream_failure_is_reported_with_the_dataset_name(monkeypatch):
    def failing_load_dataset(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(datasets_mod, "load_dataset", failing_load_dataset)

    with pytest.raises(RuntimeError, match="HuggingFaceFW/fineweb"):
        _collect(_config())


def test_to_token_id_list_honours_max_docs(hub):
    hub["rows"][FINEWEB_DATASET] = [_fineweb_row(50)] * 10

    dataset = CalibrationDataset(_config(openr1_share=0.0), _WordTokenizer())

    arrays = dataset.to_token_id_list(max_docs=2)
    assert [a.shape for a in arrays] == [(50,), (50,)]


def test_tokenizer_is_loaded_from_the_model_name_when_not_supplied(monkeypatch):
    loaded = []

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name):
            loaded.append(name)
            return _WordTokenizer()

    monkeypatch.setattr(datasets_mod, "AutoTokenizer", _FakeAutoTokenizer)
    dataset = CalibrationDataset(_config(model_name="some/model"))

    assert dataset._tokenize("a b c").tolist() == [1, 1, 1]
    assert dataset._tokenize("a").tolist() == [1]
    assert loaded == ["some/model"]


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"total_tokens": 0}, "total_tokens"),
        ({"openr1_share": 1.5}, "openr1_share"),
        ({"long_share": -0.1}, "long_share"),
        ({"min_len_tokens": 500, "max_len_tokens": 400}, "min_len_tokens"),
    ],
)
def test_invalid_config_is_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        CalibrationDataset(_config(**overrides), _WordTokenizer())
