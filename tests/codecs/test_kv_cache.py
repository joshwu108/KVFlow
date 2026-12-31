"""Tests for KV-cache compression against a tiny randomly initialised model."""

import numpy as np
import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from kvflow.calibration.bit_allocation import BitAllocation, QuantGroup
from kvflow.calibration.kv_extractor import (
    KVCacheConfig,
    KVCacheExtractor,
    concat_layer_features,
)
from kvflow.calibration.pca import PCABasis
from kvflow.codecs.kv_cache import CacheLayout, KVCacheCodec
from kvflow.codecs.transform import TransformCodec

NUM_LAYERS = 2
KV_HEADS = 2
HEAD_DIM = 8
NUM_FEATURES = NUM_LAYERS * KV_HEADS * HEAD_DIM
SEQ_LEN = 40
SINK = 2
WINDOW = 6


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=KV_HEADS,
        max_position_embeddings=128,
    )
    return LlamaForCausalLM(config).eval()


def _token_ids(length: int = SEQ_LEN) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(0).integers(0, 64, (1, length)))


def _prefill(model, token_ids: torch.Tensor) -> DynamicCache:
    with torch.no_grad():
        return model(input_ids=token_ids, use_cache=True).past_key_values


def _identity_codec(bits: int) -> TransformCodec:
    """Codec with an identity basis, so only quantization changes the data."""
    basis = PCABasis(
        Vt=np.eye(NUM_FEATURES, dtype=np.float32),
        mean=np.zeros(NUM_FEATURES, dtype=np.float32),
        singular_values=np.ones(NUM_FEATURES, dtype=np.float32),
        explained_variance_ratio=np.full(NUM_FEATURES, 1 / NUM_FEATURES),
        rank=NUM_FEATURES,
        num_features=NUM_FEATURES,
    )
    allocation = BitAllocation(
        groups=tuple(QuantGroup(i, 4, bits) for i in range(0, NUM_FEATURES, 4)),
        num_components=NUM_FEATURES,
        bit_budget=0,
        bits_used=0,
        relative_error=0.0,
    )
    return TransformCodec.from_basis(basis, allocation)


def _codec(
    model, bits: int = 16, sink: int = SINK, window: int = WINDOW
) -> KVCacheCodec:
    return KVCacheCodec(
        _identity_codec(bits),
        _identity_codec(bits),
        CacheLayout.from_model_config(model.config),
        sink_tokens=sink,
        sliding_window=window,
    )


def _max_cache_difference(a: DynamicCache, b: DynamicCache) -> float:
    return max(
        float((x - y).abs().max())
        for la, lb in zip(a.layers, b.layers, strict=True)
        for x, y in ((la.keys, lb.keys), (la.values, lb.values))
    )


def test_layout_is_read_from_the_model_config(model):
    layout = CacheLayout.from_model_config(model.config)

    assert (layout.num_layers, layout.num_kv_heads, layout.head_dim) == (2, 2, 8)
    assert layout.num_features == NUM_FEATURES
    assert layout.rope_theta == 10_000.0


def test_high_precision_roundtrip_restores_the_cache(model):
    cache = _prefill(model, _token_ids())

    restored, compressed = _codec(model, bits=16).roundtrip(cache)

    assert compressed.seq_len == SEQ_LEN
    assert compressed.num_compressed_tokens == SEQ_LEN - SINK - WINDOW
    assert restored.get_seq_length() == SEQ_LEN
    assert _max_cache_difference(cache, restored) < 2e-3


def test_sink_and_window_tokens_are_stored_verbatim(model):
    cache = _prefill(model, _token_ids())

    restored, compressed = _codec(model, bits=2).roundtrip(cache)

    assert compressed.head.shape == (NUM_LAYERS, 2, KV_HEADS, SINK, HEAD_DIM)
    assert compressed.tail.shape == (NUM_LAYERS, 2, KV_HEADS, WINDOW, HEAD_DIM)
    for original, new in zip(cache.layers, restored.layers, strict=True):
        torch.testing.assert_close(
            new.keys[..., :SINK, :], original.keys[..., :SINK, :]
        )
        torch.testing.assert_close(
            new.values[..., -WINDOW:, :], original.values[..., -WINDOW:, :]
        )
    assert _max_cache_difference(cache, restored) > 1e-2


def test_features_match_the_position_free_keys_used_for_calibration(model):
    token_ids = _token_ids()
    cache = _prefill(model, token_ids)
    codec = _codec(model)
    stacked = codec._stack_cache(cache)
    start, end = codec.compressed_span(SEQ_LEN)

    keys, values = codec.to_features(stacked[..., start:end, :], start)

    extractor = KVCacheExtractor(
        KVCacheConfig("tiny", SINK, WINDOW, dtype="float32", device="cpu")
    )
    extractor._model, extractor._config = model, model.config
    expected_keys, expected_values = concat_layer_features(
        extractor.extract(token_ids[0].numpy())
    )
    np.testing.assert_allclose(keys, expected_keys, atol=1e-5)
    np.testing.assert_allclose(values, expected_values, atol=1e-6)


def test_model_continues_from_a_restored_cache(model):
    token_ids = _token_ids(SEQ_LEN + 5)
    prefix, continuation = token_ids[:, :SEQ_LEN], token_ids[:, SEQ_LEN:]
    with torch.no_grad():
        expected = model(input_ids=token_ids).logits[:, SEQ_LEN:]
        restored, _ = _codec(model, bits=16).roundtrip(_prefill(model, prefix))
        actual = model(input_ids=continuation, past_key_values=restored).logits

    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=0)


def test_sequences_shorter_than_the_uncompressed_spans_pass_through(model):
    cache = _prefill(model, _token_ids(5))

    restored, compressed = _codec(model, bits=2).roundtrip(cache)

    assert compressed.key_blob is None and compressed.value_blob is None
    assert compressed.num_compressed_tokens == 0
    assert compressed.blob_bytes == 0
    assert _max_cache_difference(cache, restored) == 0.0


def test_storage_accounting_counts_blobs_and_verbatim_spans(model):
    cache = _prefill(model, _token_ids())

    compressed = _codec(model, bits=4).compress(cache)

    verbatim_values = NUM_LAYERS * 2 * KV_HEADS * (SINK + WINDOW) * HEAD_DIM
    assert compressed.blob_bytes == len(compressed.key_blob) + len(
        compressed.value_blob
    )
    assert compressed.nbytes == compressed.blob_bytes + verbatim_values * 4


def test_decompress_honours_requested_dtype(model):
    compressed = _codec(model).compress(_prefill(model, _token_ids()))

    restored = _codec(model).decompress(compressed, "cpu", torch.float16)

    assert restored.layers[0].keys.dtype == torch.float16
    assert restored.layers[0].keys.shape == (1, KV_HEADS, SEQ_LEN, HEAD_DIM)


def test_incompatible_inputs_are_rejected(model):
    layout = CacheLayout.from_model_config(model.config)
    codec = _codec(model)
    with pytest.raises(ValueError, match="features"):
        KVCacheCodec(
            _identity_codec(4),
            _identity_codec(4),
            CacheLayout(NUM_LAYERS + 1, KV_HEADS, HEAD_DIM),
        )
    with pytest.raises(ValueError, match=">= 0"):
        KVCacheCodec(_identity_codec(4), _identity_codec(4), layout, sink_tokens=-1)
    with pytest.raises(ValueError, match="batch size 1"):
        codec.compress(_prefill(model, _token_ids().repeat(2, 1)))
    with pytest.raises(ValueError, match="layers"):
        short = DynamicCache(ddp_cache_data=[(torch.zeros(1, 2, 4, 8),) * 2])
        codec.compress(short)


def test_unsupported_rotation_type_is_rejected(model):
    config = LlamaConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_parameters={"rope_type": "yarn", "rope_theta": 10_000.0, "factor": 2.0},
    )
    with pytest.raises(ValueError, match="rotation type"):
        CacheLayout.from_model_config(config)
