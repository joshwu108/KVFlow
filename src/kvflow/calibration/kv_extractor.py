"""KV-cache extraction from an open-source causal LM.

Runs a prefill pass over calibration token-id sequences and captures the
per-layer key/value caches

Protocol

* capture keys *before* the rotary position embedding (RoPE) is applied, by
  hooking each attention layer's ``k_proj`` / ``v_proj`` output. Hugging Face
  caches keys after rotation, so ``past_key_values`` cannot be used directly
* exclude the first ``s = 4`` attention-sink tokens and the last
  ``w = 128`` sliding-window tokens from compression
* flatten each token's key/value across heads and concatenate across layers
  into one feature vector per token position
* return stacked (num_tokens, num_features) matrices ready for PCA

The extractor is framework-isolated: the reference capture path uses NumPy
arrays; the GPU path runs the model in PyTorch (MPS/CUDA) and converts the
captured caches to NumPy for the downstream PCA stage.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

try:
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        PreTrainedModel,
        PreTrainedTokenizerBase,
    )

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch optional for pure-NumPy reference
    torch = None  # type: ignore[assignment]
    AutoConfig = object  # type: ignore[misc,assignment]
    AutoModelForCausalLM = object  # type: ignore[misc,assignment]
    PreTrainedModel = object  # type: ignore[misc,assignment]
    PreTrainedTokenizerBase = object  # type: ignore[misc,assignment]
    _TORCH_AVAILABLE = False

# Tokens left uncompressed at each end of a sequence, so excluded from calibration.
DEFAULT_SINK_TOKENS = 4
DEFAULT_SLIDING_WINDOW = 128
KEY_PROJ_SUFFIX = "k_proj"
VALUE_PROJ_SUFFIX = "v_proj"


@dataclass
class KVCacheConfig:
    """Configuration for KV-cache extraction."""

    model_name: str
    sink_tokens: int = DEFAULT_SINK_TOKENS
    sliding_window: int = DEFAULT_SLIDING_WINDOW
    dtype: str = "float16"  # model weight dtype
    device: str | None = None  # None -> auto (mps/cuda/cpu)
    max_seq_len: int | None = None  # truncate docs longer than this
    # True: keys captured before RoPE (the default). False: keys read from
    # the model's cache, i.e. with positional rotations still applied.
    remove_rope: bool = True


@dataclass
class LayerKVCache:
    """Captured key/value cache for a single layer."""

    layer_idx: int
    key: np.ndarray  # shape (num_tokens, num_features) after exclusion/reshape
    value: np.ndarray  # shape (num_tokens, num_features) after exclusion/reshape
    num_tokens: int


@dataclass
class ExtractedKVCaches:
    """All extracted per-layer caches, keyed by layer index."""

    layers: dict[int, LayerKVCache]
    num_layers: int
    num_kv_heads: int
    head_dim: int
    num_features_per_layer: int  # num_kv_heads * head_dim
    total_features: int  # num_layers * num_features_per_layer


def concat_layer_features(caches: ExtractedKVCaches) -> tuple[np.ndarray, np.ndarray]:
    """Join per-layer caches into one feature vector per token.

    Returns ``(keys, values)``, each of shape ``(num_tokens, total_features)``
    with layers laid out in ascending order along the feature axis.
    """
    ordered = [caches.layers[i] for i in sorted(caches.layers)]
    keys = np.concatenate([layer.key for layer in ordered], axis=1)
    values = np.concatenate([layer.value for layer in ordered], axis=1)
    return keys, values


class KVCacheExtractor:
    """Extracts per-layer KV caches from a causal language model."""

    def __init__(self, config: KVCacheConfig):
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch + transformers are required for KVCacheExtractor. "
                "Install with: pip install torch transformers"
            )
        self.config = config
        self.device = config.device or (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.torch_dtype = getattr(torch, config.dtype, torch.float16)
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._config: AutoConfig | None = None

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    def load_model(
        self, tokenizer: PreTrainedTokenizerBase | None = None
    ) -> PreTrainedModel:
        if self._model is not None:
            return self._model
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        model.to(self.device)
        model.eval()
        self._model = model
        self._config = model.config
        if tokenizer is not None:
            self._tokenizer = tokenizer
        return self._model

    @property
    def model(self) -> PreTrainedModel:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model

    @property
    def hf_config(self) -> AutoConfig:
        if self._config is None:
            self.load_model()
        return self._config  # type: ignore[return-value]

    # ------------------------------------------------------------------ #
    # Public extraction API
    # ------------------------------------------------------------------ #
    def extract(self, token_ids: np.ndarray) -> ExtractedKVCaches:
        """Run a single prefill pass and extract per-layer K/V caches.

        Parameters
        ----------
        token_ids:
            1-D int array of token ids for one document.

        Returns
        -------
        ExtractedKVCaches with per-layer (num_tokens, num_features) K/V arrays
        after sink-token and sliding-window exclusion.
        """
        self.load_model()
        token_ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if (
            self.config.max_seq_len is not None
            and token_ids.shape[0] > self.config.max_seq_len
        ):
            token_ids = token_ids[: self.config.max_seq_len]

        input_ids = torch.from_numpy(token_ids).unsqueeze(0).to(self.device)  # (1, seq)

        if self.config.remove_rope:
            past = self._forward_capturing_projections(input_ids)
        else:
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids, use_cache=True, return_dict=True
                )
            past = outputs.past_key_values
        return self._parse_past_key_values(past, num_input_tokens=token_ids.shape[0])

    # ------------------------------------------------------------------ #
    # Internal: pre-RoPE capture via projection hooks
    # ------------------------------------------------------------------ #
    def _forward_capturing_projections(
        self, input_ids: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Run a prefill pass and return per-layer pre-RoPE (key, value) pairs.

        RoPE rotates keys after ``k_proj`` and before they are cached, so the
        ``k_proj`` output is exactly the key with positional rotations undone.
        Values are never rotated; ``v_proj`` output equals the cached value.
        Each returned tensor has the cache layout ``(1, kv_heads, seq, head_dim)``.
        """
        key_modules = self._find_projection_modules(KEY_PROJ_SUFFIX)
        value_modules = self._find_projection_modules(VALUE_PROJ_SUFFIX)

        with (
            self._capture_outputs(key_modules) as keys,
            self._capture_outputs(value_modules) as values,
            torch.no_grad(),
        ):
            self.model(input_ids=input_ids, use_cache=False, return_dict=True)

        if len(keys) != len(key_modules) or len(values) != len(value_modules):
            raise RuntimeError(
                "Projection hooks did not fire once per layer "
                f"(keys={len(keys)}, values={len(values)}, "
                f"layers={len(key_modules)})."
            )
        return tuple(
            (self._split_heads(keys[i]), self._split_heads(values[i]))
            for i in range(len(key_modules))
        )

    def _find_projection_modules(self, suffix: str) -> list[torch.nn.Module]:
        """Return the per-layer projection modules named ``suffix``, in layer order."""
        modules = [
            module
            for name, module in self.model.named_modules()
            if name.split(".")[-1] == suffix
        ]
        num_layers = int(self.hf_config.num_hidden_layers)
        if len(modules) != num_layers:
            raise RuntimeError(
                f"Expected {num_layers} `{suffix}` modules (one per layer) but "
                f"found {len(modules)} in {self.config.model_name}. Pre-RoPE "
                "capture needs separate key/value projections; set "
                "remove_rope=False to read the rotated cache instead."
            )
        return modules

    @staticmethod
    @contextmanager
    def _capture_outputs(
        modules: list[torch.nn.Module],
    ) -> Iterator[dict[int, torch.Tensor]]:
        """Record each module's forward output, keyed by its index in ``modules``."""
        captured: dict[int, torch.Tensor] = {}

        def make_hook(index: int):
            def hook(_module, _inputs, output) -> None:
                captured[index] = output.detach()

            return hook

        handles = [
            module.register_forward_hook(make_hook(i))
            for i, module in enumerate(modules)
        ]
        try:
            yield captured
        finally:
            for handle in handles:
                handle.remove()

    def _split_heads(self, projected: torch.Tensor) -> torch.Tensor:
        """``(1, seq, kv_heads * head_dim)`` -> ``(1, kv_heads, seq, head_dim)``."""
        batch, seq_len, width = projected.shape
        num_kv_heads = self._num_kv_heads()
        return projected.view(
            batch, seq_len, num_kv_heads, width // num_kv_heads
        ).transpose(1, 2)

    def _num_kv_heads(self) -> int:
        hf_config = self.hf_config
        return int(
            getattr(
                hf_config,
                "num_key_value_heads",
                getattr(hf_config, "num_attention_heads", 8),
            )
        )

    def extract_many(
        self,
        token_id_docs: Iterable[np.ndarray],
        accumulate: bool = True,
    ) -> ExtractedKVCaches | list[ExtractedKVCaches]:
        """Extract caches for many documents.

        If ``accumulate`` (default), concatenates the per-token feature rows
        across documents into a single :class:`ExtractedKVCaches`, suitable for
        PCA calibration. Otherwise returns a list of per-document caches.
        """
        if accumulate:
            layer_keys: dict[int, list[np.ndarray]] = {}
            layer_values: dict[int, list[np.ndarray]] = {}
            total_tokens = 0
            ref: ExtractedKVCaches | None = None

            for doc_ids in token_id_docs:
                doc_cache = self.extract(doc_ids)
                if ref is None:
                    ref = doc_cache
                for layer_idx, layer_cache in doc_cache.layers.items():
                    layer_keys.setdefault(layer_idx, []).append(layer_cache.key)
                    layer_values.setdefault(layer_idx, []).append(layer_cache.value)
                total_tokens += layer_cache.num_tokens

            if ref is None:
                raise ValueError("No documents provided to extract_many.")

            merged_layers = {}
            for layer_idx in ref.layers:
                k = np.concatenate(layer_keys[layer_idx], axis=0)
                v = np.concatenate(layer_values[layer_idx], axis=0)
                merged_layers[layer_idx] = LayerKVCache(
                    layer_idx=layer_idx,
                    key=k,
                    value=v,
                    num_tokens=int(k.shape[0]),
                )

            return ExtractedKVCaches(
                layers=merged_layers,
                num_layers=ref.num_layers,
                num_kv_heads=ref.num_kv_heads,
                head_dim=ref.head_dim,
                num_features_per_layer=ref.num_features_per_layer,
                total_features=ref.total_features,
            )
        else:
            return [self.extract(doc_ids) for doc_ids in token_id_docs]

    # ------------------------------------------------------------------ #
    # Internal: parse past_key_values into per-layer matrices
    # ------------------------------------------------------------------ #
    def _parse_past_key_values(
        self,
        past_key_values,
        num_input_tokens: int,
    ) -> ExtractedKVCaches:
        hf_config = self.hf_config
        num_layers = int(getattr(hf_config, "num_hidden_layers", len(past_key_values)))
        num_kv_heads = self._num_kv_heads()
        head_dim = int(
            getattr(hf_config, "head_dim", None)
            or getattr(hf_config, "hidden_size", 4096)
            // getattr(hf_config, "num_attention_heads", 32)
        )
        num_features_per_layer = num_kv_heads * head_dim
        total_features = num_layers * num_features_per_layer

        # Normalize to a per-layer iterable of (key, value) tensors.
        layer_pairs = self._iter_layer_pairs(past_key_values, num_layers)

        sink = self.config.sink_tokens
        window = self.config.sliding_window

        layers: dict[int, LayerKVCache] = {}
        for layer_idx, (key_tensor, value_tensor) in enumerate(layer_pairs):
            if layer_idx >= num_layers:
                break
            key = self._tensor_to_numpy(key_tensor)  # (1, kv_heads, seq, head_dim)
            value = self._tensor_to_numpy(value_tensor)

            # Remove batch dim -> (kv_heads, seq, head_dim)
            key = key[0]
            value = value[0]

            seq_len = key.shape[1]
            start = sink
            end = max(start, seq_len - window)
            if end <= start:
                # Not enough tokens to exclude both sinks and window; keep what
                # lies between the two excluded regions.
                key_trim = key[:, start:seq_len, :]
                value_trim = value[:, start:seq_len, :]
            else:
                key_trim = key[:, start:end, :]
                value_trim = value[:, start:end, :]

            num_kept = key_trim.shape[1]
            # Flatten heads & head_dim -> (num_kept, kv_heads * head_dim)
            key_flat = key_trim.transpose(1, 0, 2).reshape(
                num_kept, num_features_per_layer
            )
            value_flat = value_trim.transpose(1, 0, 2).reshape(
                num_kept, num_features_per_layer
            )

            layers[layer_idx] = LayerKVCache(
                layer_idx=layer_idx,
                key=key_flat.astype(np.float32),
                value=value_flat.astype(np.float32),
                num_tokens=num_kept,
            )

        return ExtractedKVCaches(
            layers=layers,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_features_per_layer=num_features_per_layer,
            total_features=total_features,
        )

    @staticmethod
    def _iter_layer_pairs(past_key_values, num_layers: int):
        """Yield (key, value) tensor pairs per layer from past_key_values.

        Handles the plain-tuple format and both Hugging Face ``DynamicCache``
        layouts (``.layers[i].keys`` and the older ``.key_cache[i]``).
        """
        cache_layers = getattr(past_key_values, "layers", None)
        if cache_layers is not None:
            for i in range(num_layers):
                yield cache_layers[i].keys, cache_layers[i].values
            return

        # DynamicCache (transformers >= 4.46 style).
        key_cache = getattr(past_key_values, "key_cache", None)
        value_cache = getattr(past_key_values, "value_cache", None)
        if key_cache is not None and value_cache is not None:
            for i in range(num_layers):
                yield key_cache[i], value_cache[i]
            return

        # Plain tuple of tuples: ((k, v), (k, v), ...)
        if isinstance(past_key_values, (tuple, list)):
            for i in range(num_layers):
                pair = past_key_values[i]
                if isinstance(pair, (tuple, list)) and len(pair) == 2:
                    yield pair[0], pair[1]
                else:
                    yield pair, None
            return

        # Fallback: try mapping-like access.
        for i in range(num_layers):
            yield past_key_values[i][0], past_key_values[i][1]

    @staticmethod
    def _tensor_to_numpy(tensor) -> np.ndarray:
        if torch is not None and isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
        return np.asarray(tensor)
