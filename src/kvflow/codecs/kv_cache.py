"""Compression of a model's KV cache for storage or transfer.

The cache of one sequence is split along the token axis into three spans:

* the first ``sink_tokens`` positions, which attention relies on heavily,
* the last ``sliding_window`` positions, which are the most recently written,
* everything in between.

Only the middle span is compressed; the other two are kept verbatim. For the
middle span, keys have their positional rotation removed, then keys and values
are each flattened to one feature vector per token (all layers and heads
concatenated) and passed through a :class:`TransformCodec`. Decompression
reverses this and re-applies the positional rotation, producing a cache the
model can continue decoding from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import DynamicCache

from kvflow.attention.rope import DEFAULT_ROPE_THETA, rotate_keys_torch
from kvflow.codecs.transform import TransformCodec

DEFAULT_SINK_TOKENS = 4
DEFAULT_SLIDING_WINDOW = 128


@dataclass(frozen=True)
class CacheLayout:
    """Shape of a model's KV cache and the parameters of its key rotation."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float = DEFAULT_ROPE_THETA

    @property
    def num_features(self) -> int:
        return self.num_layers * self.num_kv_heads * self.head_dim

    @classmethod
    def from_model_config(cls, config) -> CacheLayout:
        rope = getattr(config, "rope_parameters", None) or {}
        rope_type = rope.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(f"Unsupported positional rotation type: {rope_type}")
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        return cls(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(head_dim),
            rope_theta=float(rope.get("rope_theta", DEFAULT_ROPE_THETA)),
        )


@dataclass(frozen=True)
class CompressedKVCache:
    """A KV cache with its middle span stored as two compressed blobs.

    Structure: head(0-3) -> compressed key + value blob(4-871) -> tail (872-999)

    Arguments:
        seq_len: the total number of tokens
        head: the first four tokens untouched
        tail: last 128 tokens untouched
        key_blob: all middle keys compressed into one byte string
        value_blob: all middle values comrpessed into one byte string
    """

    seq_len: int
    head: torch.Tensor
    tail: torch.Tensor
    key_blob: bytes | None
    value_blob: bytes | None

    @property
    def num_compressed_tokens(self) -> int:
        return self.seq_len - self.head.shape[-2] - self.tail.shape[-2]

    @property
    def blob_bytes(self) -> int:
        return len(self.key_blob or b"") + len(self.value_blob or b"")

    @property
    def nbytes(self) -> int:
        """Total storage: both blobs plus the uncompressed spans."""
        verbatim = sum(t.numel() * t.element_size() for t in (self.head, self.tail))
        return self.blob_bytes + verbatim


class KVCacheCodec:
    """Compresses and restores single-sequence KV caches."""

    def __init__(
        self,
        key_codec: TransformCodec,
        value_codec: TransformCodec,
        layout: CacheLayout,
        sink_tokens: int = DEFAULT_SINK_TOKENS,
        sliding_window: int = DEFAULT_SLIDING_WINDOW,
    ):
        for name, codec in (("key", key_codec), ("value", value_codec)):
            if codec.num_features != layout.num_features:
                raise ValueError(
                    f"{name} codec expects {codec.num_features} features but the "
                    f"cache layout has {layout.num_features}"
                )
        if sink_tokens < 0 or sliding_window < 0:
            raise ValueError("sink_tokens and sliding_window must be >= 0")
        self.key_codec = key_codec
        self.value_codec = value_codec
        self.layout = layout
        self.sink_tokens = sink_tokens
        self.sliding_window = sliding_window

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def compress(self, cache: DynamicCache) -> CompressedKVCache:
        stacked = self._stack_cache(cache)  # turn model cache into this format(layers, 2, heads, seq, head_dim)
        seq_len = stacked.shape[-2]
        start, end = self.compressed_span(seq_len)
        head = stacked[..., :start, :].cpu()
        tail = stacked[..., end:, :].cpu()
        if end == start:
            return CompressedKVCache(seq_len, head, tail, None, None)

        keys, values = self.to_features(stacked[..., start:end, :], start) #undo rotation
        return CompressedKVCache(
            seq_len=seq_len,
            head=head,
            tail=tail,
            key_blob=self.key_codec.encode(keys),
            value_blob=self.value_codec.encode(values),
        )

    def decompress(
        self,
        compressed: CompressedKVCache,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> DynamicCache:
        spans = [compressed.head.to(device=device, dtype=dtype)]
        if compressed.key_blob is not None and compressed.value_blob is not None:
            keys = self.key_codec.decode(compressed.key_blob)
            values = self.value_codec.decode(compressed.value_blob)
            start = compressed.head.shape[-2]
            spans.append(self.from_features(keys, values, start, device, dtype))
        spans.append(compressed.tail.to(device=device, dtype=dtype))
        stacked = torch.cat(spans, dim=-2)
        return DynamicCache(
            ddp_cache_data=[
                (layer[0].unsqueeze(0), layer[1].unsqueeze(0)) for layer in stacked
            ]
        )

    def roundtrip(self, cache: DynamicCache) -> tuple[DynamicCache, CompressedKVCache]:
        """Compress then immediately restore ``cache`` on its own device and dtype."""
        reference = cache.layers[0].keys
        compressed = self.compress(cache)
        restored = self.decompress(compressed, reference.device, reference.dtype)
        return restored, compressed

    def compressed_span(self, seq_len: int) -> tuple[int, int]:
        """Half-open token range ``[start, end)`` that gets compressed."""
        start = min(self.sink_tokens, seq_len)
        end = max(start, seq_len - self.sliding_window)
        return start, end

    # ------------------------------------------------------------------ #
    # Cache <-> feature matrices
    # ------------------------------------------------------------------ #
    def to_features(
        self, span: torch.Tensor, first_position: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Method to undo rotation before compression"""
        """Cache span -> position-free ``(tokens, num_features)`` keys and values."""
        num_tokens = span.shape[-2]
        positions = torch.arange(first_position, first_position + num_tokens)
        keys = rotate_keys_torch(
            span[:, 0].to(torch.float32),
            positions,
            self.layout.rope_theta,
            inverse=True,
        )
        values = span[:, 1].to(torch.float32)
        return self._flatten(keys), self._flatten(values)

    def from_features(
        self,
        keys: np.ndarray,
        values: np.ndarray,
        first_position: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Method to redo the rotation after compression"""
        """Inverse of :meth:`to_features`; returns ``(layers, 2, heads, tokens, dim)``."""
        num_tokens = keys.shape[0]
        positions = torch.arange(first_position, first_position + num_tokens)
        key_tensor = rotate_keys_torch(
            self._unflatten(keys, device), positions, self.layout.rope_theta
        )
        value_tensor = self._unflatten(values, device)
        return torch.stack([key_tensor, value_tensor], dim=1).to(dtype)

    def _stack_cache(self, cache: DynamicCache) -> torch.Tensor:
        layers = cache.layers
        if len(layers) != self.layout.num_layers:
            raise ValueError(
                f"Cache has {len(layers)} layers, expected {self.layout.num_layers}"
            )
        if layers[0].keys.shape[0] != 1:
            raise ValueError(
                "Only single-sequence caches (batch size 1) are supported."
            )
        return torch.stack(
            [torch.stack([layer.keys[0], layer.values[0]]) for layer in layers]
        )

    def _flatten(self, tensor: torch.Tensor) -> np.ndarray:
        # CRUCIAL for PCA basis projection we need(868, 7168) instead of (28, 2, 868, 128)
        """``(layers, heads, tokens, dim)`` -> ``(tokens, layers * heads * dim)``."""
        num_tokens = tensor.shape[-2]
        return (
            tensor.permute(2, 0, 1, 3) #reorder the way the axes are grouped
            .reshape(num_tokens, self.layout.num_features)
            .cpu()
            .numpy()
        )

    def _unflatten(
        self, features: np.ndarray, device: torch.device | str
    ) -> torch.Tensor:
        layout = self.layout
        tensor = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        return (
            tensor.to(device)
            .reshape(-1, layout.num_layers, layout.num_kv_heads, layout.head_dim)
            .permute(1, 2, 0, 3)
        )
