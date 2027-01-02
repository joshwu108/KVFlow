"""Run a language model with every attention layer reading a latent cache.

Each attention module of the model is replaced by a wrapper that keeps the
module's own projections and swaps only the part in between::

    hidden state of the new token
        |  q_proj, k_proj, v_proj            (the model's weights, unchanged)
        v
    query, key, value
        |  key and value join the layer's LatentLayerCache
        v
    one softmax over   full-size tokens (sink and window)
                     + latent tokens    (scored from their coefficients)
        |  o_proj                            (unchanged)
        v
    attention output

The model's weights are not modified and the bases are not folded into them,
so the same wrapper works whatever mix of full-size and latent tokens the
cache holds. The wrappers own the caches; the model is called without its
built-in cache, one new token (or a run of new tokens) at a time.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from kvflow.attention.latent_cache import LatentCacheConfig, LatentLayerCache
from kvflow.attention.latent_torch import LayerBasis
from kvflow.attention.partials import (
    dense_partials,
    expand_partials,
    latent_partials,
    merge_partials_torch,
)
from kvflow.attention.rope import DEFAULT_ROPE_THETA, rotate_keys_torch
from kvflow.calibration.head_basis import HeadBases

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_COMPUTE_DTYPE = torch.float32


def cached_attention(
    queries: torch.Tensor,
    cache: LatentLayerCache,
    theta: float = DEFAULT_ROPE_THETA,
) -> torch.Tensor:
    """Attention output for the newest token of ``cache``.

    ``queries`` is ``(batch, query_heads, head_dim)`` before rotation and
    belongs to the last token appended. Full-size and latent tokens are each
    reduced to a partial result and merged, which is one softmax over all of
    them. Returns ``(batch, query_heads, head_dim)``.
    """
    position = cache.tokens - 1
    device = queries.device
    parts = [
        dense_partials(
            queries,
            cache.full("key"),
            cache.full("value"),
            cache.full_positions(device),
            position,
            theta,
        )
    ]
    if cache.latent_tokens:
        latent = latent_partials(
            queries,
            cache.latent("key"),
            cache.latent("value"),
            cache.bases["key"],
            cache.latent_positions(device),
            position,
            theta,
        )
        parts.append(expand_partials(latent, cache.bases["value"]))
    return merge_partials_torch(parts)


class LatentAttention(nn.Module):
    """Stands in for one attention module and reads a latent cache."""

    def __init__(
        self,
        inner: nn.Module,
        key_basis: LayerBasis,
        value_basis: LayerBasis,
        query_heads: int,
        theta: float = DEFAULT_ROPE_THETA,
        config: LatentCacheConfig | None = None,
    ) -> None:
        super().__init__()
        if query_heads % key_basis.kv_heads != 0:
            raise ValueError(
                f"query_heads ({query_heads}) must be a multiple of "
                f"kv_heads ({key_basis.kv_heads})"
            )
        self.inner = inner
        self.key_basis = key_basis
        self.value_basis = value_basis
        self.query_heads = query_heads
        self.theta = theta
        self.config = config or LatentCacheConfig()
        self.exact_prefill = False
        self.cache = self._empty_cache()

    def _empty_cache(self) -> LatentLayerCache:
        return LatentLayerCache(self.key_basis, self.value_basis, self.config)

    def reset(self) -> None:
        """Forget every cached token."""
        self.cache = self._empty_cache()

    def forward(
        self, hidden_states: torch.Tensor, *_args: object, **_kwargs: object
    ) -> tuple[torch.Tensor, None]:
        """Attend for a run of new tokens, ``(batch, steps, hidden)``.

        Tokens are handled in order, one decode step each. Everything else the
        model passes (masks, its own position tables, its own cache) is
        ignored: causality and positions follow from the cache itself.
        """
        batch, steps, _ = hidden_states.shape
        dim = self.key_basis.head_dim
        queries = self.inner.q_proj(hidden_states).view(batch, steps, -1, dim)
        keys, values = (
            proj(hidden_states).view(batch, steps, -1, dim).transpose(1, 2)
            for proj in (self.inner.k_proj, self.inner.v_proj)
        )
        if self.exact_prefill:
            mixed = self._prefill(queries, keys, values)
        else:
            mixed = torch.stack(
                [
                    self._step(
                        queries[:, i], keys[:, :, i : i + 1], values[:, :, i : i + 1]
                    )
                    for i in range(steps)
                ],
                dim=1,
            )
        mixed = mixed.reshape(batch, steps, -1).to(hidden_states.dtype)
        return self.inner.o_proj(mixed), None

    def _step(
        self, queries: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        self.cache.append(key, value)
        return cached_attention(queries, self.cache, self.theta)

    def _prefill(
        self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        """Ordinary causal attention over a fresh run of tokens.

        Every token attends to full-size tokens, as in the unmodified model.
        Only afterwards do the tokens join the cache, where all but the sink
        and the window become latent.
        """
        if self.cache.tokens:
            raise ValueError("Exact prefill needs an empty cache")
        steps = queries.shape[1]
        positions = torch.arange(steps, device=queries.device)
        group = self.query_heads // self.key_basis.kv_heads
        rotated_queries = rotate_keys_torch(
            queries.transpose(1, 2).to(_COMPUTE_DTYPE), positions, self.theta
        )
        rotated_keys = rotate_keys_torch(keys.to(_COMPUTE_DTYPE), positions, self.theta)
        mixed = F.scaled_dot_product_attention(
            rotated_queries,
            rotated_keys.repeat_interleave(group, dim=1),
            values.to(_COMPUTE_DTYPE).repeat_interleave(group, dim=1),
            is_causal=True,
        )
        self.cache.append(keys, values)
        return mixed.transpose(1, 2)


class LatentInference:
    """A model whose attention layers have been switched to latent caches."""

    def __init__(
        self, model: nn.Module, owners: Sequence[nn.Module], name: str = "self_attn"
    ) -> None:
        self.model = model
        self._owners = list(owners)
        self._name = name

    @property
    def layers(self) -> list[LatentAttention]:
        return [getattr(owner, self._name) for owner in self._owners]

    def reset(self) -> None:
        """Empty every layer's cache, ready for a new sequence."""
        for layer in self.layers:
            layer.reset()

    def detach(self) -> None:
        """Put the model's own attention modules back."""
        for owner in self._owners:
            setattr(owner, self._name, getattr(owner, self._name).inner)

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Logits ``(batch, n, vocab)`` for ``n`` more tokens, one step each."""
        return self.model(input_ids=token_ids, use_cache=False).logits

    @torch.no_grad()
    def prefill(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Logits for a first run of tokens computed on full-size tokens.

        This is the usual way a prompt is processed: in one pass, with every
        token full size. The caches then hold the prompt in latent form and
        :meth:`step` continues from there.
        """
        for layer in self.layers:
            layer.exact_prefill = True
        try:
            return self.step(token_ids)
        finally:
            for layer in self.layers:
                layer.exact_prefill = False

    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        stop_ids: Sequence[int] = (),
        exact_prefill: bool = False,
    ) -> torch.Tensor:
        """Greedy continuation, ``(batch, n)`` -> ``(batch, generated)``.

        All prompts of a batch have the same length. A sequence that has
        produced a stop token keeps repeating it, so its answer ends at the
        first stop token in its row. Generation ends when every sequence has
        stopped or after ``max_new_tokens``.
        """
        self.reset()
        logits = (self.prefill if exact_prefill else self.step)(token_ids)
        stops = torch.tensor(list(stop_ids), device=token_ids.device)
        done = torch.zeros(token_ids.shape[0], dtype=torch.bool, device=stops.device)
        generated: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            if generated:
                token = torch.where(done[:, None], generated[-1], token)
            generated.append(token)
            done = done | torch.isin(token[:, 0], stops)
            if bool(done.all()):
                break
            logits = self.step(token)
        return torch.cat(generated, dim=1) if generated else token_ids[:, :0]

    def stored_numbers(self) -> int:
        """Numbers currently held per sequence across all layers."""
        return sum(layer.cache.stored_numbers() for layer in self.layers)


def attach_latent_attention(
    model: nn.Module,
    bases: HeadBases,
    config: LatentCacheConfig | None = None,
) -> LatentInference:
    """Switch every attention layer of ``model`` to a latent cache.

    ``bases`` decides how many coefficients a latent key and value have; pass
    ``bases.truncated(...)`` to choose the ranks. Head counts and the rotation
    base are read from ``model.config``. Undo with :meth:`LatentInference.detach`.
    """
    owners = [
        module
        for module in model.modules()
        if all(hasattr(getattr(module, "self_attn", None), p) for p in _PROJECTIONS)
    ]
    layout = bases.layout
    settings = model.config
    if len(owners) != layout.num_layers:
        raise ValueError(
            f"The model has {len(owners)} attention layers, "
            f"the bases cover {layout.num_layers}"
        )
    if settings.num_key_value_heads != layout.kv_heads:
        raise ValueError(
            f"The model has {settings.num_key_value_heads} key/value heads, "
            f"the bases cover {layout.kv_heads}"
        )
    rope = getattr(settings, "rope_parameters", None) or {}
    theta = float(
        rope.get("rope_theta", getattr(settings, "rope_theta", DEFAULT_ROPE_THETA))
    )
    device = next(model.parameters()).device
    for index, owner in enumerate(owners):
        key_basis, value_basis = (
            LayerBasis.from_head_bases(
                [bases.head(kind, index, head) for head in range(layout.kv_heads)],
                device=device,
            )
            for kind in ("key", "value")
        )
        owner.self_attn = LatentAttention(
            owner.self_attn,
            key_basis,
            value_basis,
            settings.num_attention_heads,
            theta,
            config,
        )
    return LatentInference(model, owners)
