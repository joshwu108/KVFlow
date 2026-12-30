"""Tests for the calibration dataset loader (no network required).

Exercises config construction and the mock-tokenizer path of
``CalibrationDataset`` without touching Hugging Face Hub.
"""

from types import SimpleNamespace

import numpy as np

from kvflow.calibration.datasets import (
    CalibrationConfig,
    CalibrationDataset,
    CalibrationDoc,
    build_calibration_config,
)


class _MockTokenizer:
    """Deterministic mock tokenizer: char-based ids, no special tokens."""

    def __call__(self, text, add_special_tokens=False, return_tensors="np"):
        ids = [ord(c) % 1000 for c in text]
        arr = np.array([ids], dtype=np.int64)
        return SimpleNamespace(input_ids=arr)


def test_build_calibration_config_defaults():
    config = build_calibration_config("meta-llama/Llama-3.1-8B")
    assert config.model_name == "meta-llama/Llama-3.1-8B"
    assert config.total_tokens == 160_000
    assert config.openr1_share == 0.5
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


def test_calibration_config_is_dataclass():
    config = CalibrationConfig(model_name="x", total_tokens=1000)
    assert config.model_name == "x"
    assert config.total_tokens == 1000


def test_dataset_tokenize_mock():
    config = CalibrationConfig(model_name="x", total_tokens=1000, seed=7)
    ds = CalibrationDataset(config, tokenizer=_MockTokenizer())

    ids = ds._tokenize("abc")
    assert ids.dtype == np.int64
    assert ids.shape == (3,)
    assert ids.tolist() == [ord("a") % 1000, ord("b") % 1000, ord("c") % 1000]


def test_calibration_doc_fields():
    doc = CalibrationDoc(
        token_ids=np.array([1, 2, 3], dtype=np.int64),
        source="fineweb",
        doc_id="doc-1",
        num_tokens=3,
        is_long=False,
    )
    assert doc.source == "fineweb"
    assert doc.num_tokens == 3
    assert doc.is_long is False

    long_doc = CalibrationDoc(
        token_ids=np.zeros(9000, dtype=np.int64),
        source="openr1_math",
        doc_id="doc-2",
        num_tokens=9000,
        is_long=True,
    )
    assert long_doc.is_long is True


def test_dataset_instantiation():
    config = CalibrationConfig(model_name="x", total_tokens=1000, seed=1)
    ds = CalibrationDataset(config, tokenizer=_MockTokenizer())
    assert ds.config is config
    assert ds.rng is not None


def test_no_network_called(monkeypatch):
    """Ensure instantiation does not attempt to stream from Hugging Face Hub."""
    import kvflow.calibration.datasets as datasets_mod

    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("should not reach HF Hub in this test")

    monkeypatch.setattr(datasets_mod, "load_dataset", fake_load_dataset)

    config = CalibrationConfig(model_name="x", total_tokens=100, seed=1)
    CalibrationDataset(config, tokenizer=_MockTokenizer())
    # Simply constructing must not call load_dataset.
    assert calls == []
