"""Tests for the KV-cache extractor (no network required).

Exercises config, tensor conversion, layer-pair iteration, and the
past_key_values parser using synthetic cache tensors.
"""

import numpy as np

from kvflow.calibration.kv_extractor import (
    DEFAULT_SINK_TOKENS,
    DEFAULT_SLIDING_WINDOW,
    ExtractedKVCaches,
    KVCacheConfig,
    KVCacheExtractor,
    LayerKVCache,
)


class _FakeHFConfig:
    num_hidden_layers = 4
    num_key_value_heads = 8
    num_attention_heads = 32
    hidden_size = 4096
    head_dim = 128


def _make_cache_tensor(num_heads, seq_len, head_dim, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((1, num_heads, seq_len, head_dim)).astype(np.float32)


def _fake_extractor():
    extractor = KVCacheExtractor(KVCacheConfig(model_name="x"))
    extractor._config = _FakeHFConfig()
    extractor.device = "cpu"
    return extractor


def test_kv_cache_config_defaults():
    config = KVCacheConfig(model_name="meta-llama/Llama-3.1-8B")
    assert config.model_name == "meta-llama/Llama-3.1-8B"
    assert config.sink_tokens == DEFAULT_SINK_TOKENS
    assert config.sliding_window == DEFAULT_SLIDING_WINDOW
    assert config.dtype == "float16"
    assert config.max_seq_len is None


def test_tensor_to_numpy_torch():
    import torch

    t = torch.from_numpy(np.zeros((2, 3), dtype=np.float32))
    out = KVCacheExtractor._tensor_to_numpy(t)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, np.zeros((2, 3), dtype=np.float32))


def test_tensor_to_numpy_numpy():
    arr = np.ones((4, 5), dtype=np.float32)
    out = KVCacheExtractor._tensor_to_numpy(arr)
    np.testing.assert_array_equal(out, arr)


def test_iter_layer_pairs_tuple_format():
    pairs = []
    for k, v in KVCacheExtractor._iter_layer_pairs(
        ((_make_cache_tensor(8, 10, 128, 0), _make_cache_tensor(8, 10, 128, 1)),) * 4,
        4,
    ):
        pairs.append((k, v))
    assert len(pairs) == 4
    assert pairs[0][0].shape == (1, 8, 10, 128)


def test_iter_layer_pairs_dynamic_cache_style():

    class _DynamicCache:
        def __init__(self):
            self.key_cache = [_make_cache_tensor(8, 10, 128, i) for i in range(4)]
            self.value_cache = [
                _make_cache_tensor(8, 10, 128, i + 100) for i in range(4)
            ]

    pairs = list(KVCacheExtractor._iter_layer_pairs(_DynamicCache(), 4))
    assert len(pairs) == 4
    assert pairs[0][0].shape == (1, 8, 10, 128)
    assert pairs[0][1].shape == (1, 8, 10, 128)


def test_parse_past_key_values_excludes_sink_and_window():
    extractor = _fake_extractor()
    num_layers = 4
    seq_len = 200
    past = tuple(
        (
            _make_cache_tensor(8, seq_len, 128, i),
            _make_cache_tensor(8, seq_len, 128, i + 1000),
        )
        for i in range(num_layers)
    )

    caches = extractor._parse_past_key_values(past, num_input_tokens=seq_len)

    assert isinstance(caches, ExtractedKVCaches)
    assert caches.num_layers == num_layers
    assert caches.num_kv_heads == 8
    assert caches.head_dim == 128
    assert caches.num_features_per_layer == 8 * 128
    assert caches.total_features == num_layers * 8 * 128

    # Expected kept tokens: seq - sink(4) - window(128) = 68
    expected_tokens = seq_len - DEFAULT_SINK_TOKENS - DEFAULT_SLIDING_WINDOW
    for layer_idx in range(num_layers):
        layer = caches.layers[layer_idx]
        assert isinstance(layer, LayerKVCache)
        assert layer.layer_idx == layer_idx
        assert layer.key.shape == (expected_tokens, caches.num_features_per_layer)
        assert layer.value.shape == (expected_tokens, caches.num_features_per_layer)
        assert layer.num_tokens == expected_tokens
        assert layer.key.dtype == np.float32


def test_parse_short_sequence_keeps_between_exclusions():
    """When seq <= sink + window, keep tokens between the two excluded regions."""
    extractor = _fake_extractor()
    seq_len = 10  # less than sink(4) + window(128)
    past = tuple(
        (
            _make_cache_tensor(8, seq_len, 128, i),
            _make_cache_tensor(8, seq_len, 128, i + 1000),
        )
        for i in range(4)
    )
    caches = extractor._parse_past_key_values(past, num_input_tokens=seq_len)
    # start=4, end=max(4, 10-128)=4 -> end==start -> keep [4:10] = 6 tokens
    expected_tokens = seq_len - DEFAULT_SINK_TOKENS
    for layer in caches.layers.values():
        assert layer.num_tokens == expected_tokens
        assert layer.key.shape[0] == expected_tokens


def test_extracted_kvcaches_dataclass():
    layer = LayerKVCache(
        layer_idx=0,
        key=np.zeros((10, 16), dtype=np.float32),
        value=np.zeros((10, 16), dtype=np.float32),
        num_tokens=10,
    )
    caches = ExtractedKVCaches(
        layers={0: layer},
        num_layers=1,
        num_kv_heads=8,
        head_dim=128,
        num_features_per_layer=16,
        total_features=16,
    )
    assert caches.num_layers == 1
    assert caches.total_features == 16
    assert caches.layers[0].num_tokens == 10
