"""A key/value cache for one layer that is latent in its middle.

The cache grows by one token per decode step. Its first few tokens and its
most recent tokens are kept full size; every other token is held only as
latent coefficients in the layer's per-head bases::

    position   0 .. sink-1 | sink ............ T-window-1 | T-window .. T-1
    held as    full size   | latents                      | full size
               "sink"      | never expanded in storage    | "window"

A new token always enters the window. Once the window is over its size, its
oldest token is projected onto the bases and moves to the latent part, where
it stays. Nothing here is ever decompressed back into the cache: attention
reads the latent part as it is.

Tensors are ``(batch, kv_heads, tokens, width)`` and keys are held before
positional rotation, so a token's stored numbers never depend on its position.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from kvflow.attention.latent import latent_span
from kvflow.attention.latent_torch import LayerBasis

DEFAULT_SINK_TOKENS = 4
DEFAULT_WINDOW_TOKENS = 128
_INITIAL_CAPACITY = 256
_KINDS = ("key", "value")


@dataclass(frozen=True)
class LatentCacheConfig:
    """How many tokens at each end of the cache stay full size."""

    sink_tokens: int = DEFAULT_SINK_TOKENS
    window_tokens: int = DEFAULT_WINDOW_TOKENS

    def __post_init__(self) -> None:
        if self.sink_tokens < 0 or self.window_tokens < 0:
            raise ValueError("sink_tokens and window_tokens must not be negative")


class _Growing:
    """A tensor that is appended to along the token axis without recopying."""

    def __init__(self) -> None:
        self.buffer: torch.Tensor | None = None
        self.tokens = 0

    def append(self, rows: torch.Tensor) -> None:
        needed = self.tokens + rows.shape[2]
        if self.buffer is None or needed > self.buffer.shape[2]:
            capacity = max(needed, 2 * self.tokens, _INITIAL_CAPACITY)
            shape = (*rows.shape[:2], capacity, rows.shape[3])
            grown = torch.empty(shape, dtype=rows.dtype, device=rows.device)
            if self.buffer is not None:
                grown[:, :, : self.tokens] = self.buffer[:, :, : self.tokens]
            self.buffer = grown
        self.buffer[:, :, self.tokens : needed] = rows
        self.tokens = needed

    def view(self) -> torch.Tensor | None:
        return None if self.buffer is None else self.buffer[:, :, : self.tokens]


class LatentLayerCache:
    """Keys and values of one layer: full size at both ends, latent between."""

    def __init__(
        self,
        key_basis: LayerBasis,
        value_basis: LayerBasis,
        config: LatentCacheConfig | None = None,
    ) -> None:
        if key_basis.kv_heads != value_basis.kv_heads:
            raise ValueError("Key and value bases must cover the same heads")
        if key_basis.head_dim != value_basis.head_dim:
            raise ValueError("Key and value bases must share one head_dim")
        self.bases = {"key": key_basis, "value": value_basis}
        self.config = config or LatentCacheConfig()
        self.tokens = 0
        self._full: dict[str, torch.Tensor] | None = None
        self._latent = {kind: _Growing() for kind in _KINDS}

    @property
    def latent_tokens(self) -> int:
        return self._latent["key"].tokens

    @property
    def sink_tokens(self) -> int:
        return min(self.config.sink_tokens, self.tokens)

    @property
    def full_tokens(self) -> int:
        return self.tokens - self.latent_tokens

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Add the newest tokens, ``(batch, kv_heads, n, head_dim)`` each.

        Tokens pushed out of the window by the new ones are projected and
        moved to the latent part.
        """
        self._check(keys, values)
        new = {"key": keys, "value": values}
        if self._full is not None:
            new = {
                kind: torch.cat([self._full[kind], new[kind]], dim=2) for kind in _KINDS
            }
        self.tokens += keys.shape[2]
        start, end = latent_span(
            self.tokens, self.config.sink_tokens, self.config.window_tokens
        )
        leaving = (end - start) - self.latent_tokens
        first = self.sink_tokens
        for kind in _KINDS:
            held = new[kind]
            if leaving > 0:
                moved = held[:, :, first : first + leaving]
                latents = self.bases[kind].project(moved).to(held.dtype)
                self._latent[kind].append(latents)
                held = torch.cat(
                    [held[:, :, :first], held[:, :, first + leaving :]], dim=2
                )
            new[kind] = held
        self._full = new

    def full(self, kind: str) -> torch.Tensor:
        """Full-size tokens: the sink followed by the window."""
        if self._full is None:
            raise ValueError("The cache is empty")
        return self._full[kind]

    def latent(self, kind: str) -> torch.Tensor:
        """Latent tokens, ``(batch, kv_heads, latent_tokens, rank)``."""
        view = self._latent[kind].view()
        if view is None:
            raise ValueError("The cache holds no latent tokens yet")
        return view

    def full_positions(self, device: torch.device | str | None = None) -> torch.Tensor:
        """Positions of the tokens returned by :meth:`full`."""
        sink = torch.arange(self.sink_tokens, device=device)
        window = torch.arange(
            self.sink_tokens + self.latent_tokens, self.tokens, device=device
        )
        return torch.cat([sink, window])

    def latent_positions(
        self, device: torch.device | str | None = None
    ) -> torch.Tensor:
        """Positions of the tokens returned by :meth:`latent`."""
        first = self.sink_tokens
        return torch.arange(first, first + self.latent_tokens, device=device)

    def stored_numbers(self) -> int:
        """Numbers held per sequence, over both keys and values."""
        if self._full is None:
            return 0
        head_dim = self.bases["key"].head_dim
        heads = self.bases["key"].kv_heads
        ranks = self.bases["key"].rank + self.bases["value"].rank
        return heads * (self.full_tokens * 2 * head_dim + self.latent_tokens * ranks)

    def _check(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        basis = self.bases["key"]
        expected = (basis.kv_heads, basis.head_dim)
        for name, rows in (("keys", keys), ("values", values)):
            if rows.ndim != 4 or (rows.shape[1], rows.shape[3]) != expected:
                raise ValueError(
                    f"{name} must be (batch, {expected[0]}, n, {expected[1]}), "
                    f"got shape {tuple(rows.shape)}"
                )
        if keys.shape != values.shape:
            raise ValueError("keys and values must have the same shape")
        if self._full is not None and keys.shape[0] != self._full["key"].shape[0]:
            raise ValueError(
                f"The cache holds {self._full['key'].shape[0]} sequences, "
                f"got {keys.shape[0]}"
            )
