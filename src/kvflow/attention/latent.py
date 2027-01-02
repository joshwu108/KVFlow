"""Reference attention over a low-rank (latent) key/value cache.

A cached key or value of ``head_dim`` numbers is stored as ``rank`` coefficients
in a fixed orthonormal basis. One decode step then works as follows:

1. expand every latent key back to ``head_dim`` numbers and restore its mean,
2. rotate keys and queries by their positions,
3. score each key against each query and normalise the scores with a softmax,
4. take the weighted sum of the *latent* values and expand the result once.

Step 4 never expands individual values: the attention weights sum to one, so
the weighted sum commutes with the expansion and with adding the mean.

Everything here covers a single key/value head. Several queries may read that
head in the same step, which is how grouped-query attention shares one cache
between query heads. This is the NumPy reference: it is written for clarity
and defines the numbers that faster implementations must reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kvflow.attention.rope import DEFAULT_ROPE_THETA, rotate_keys

_FLOAT = np.float64


@dataclass(frozen=True, eq=False)
class HeadBasis:
    """Orthonormal basis and mean that map one head's vectors to latents."""

    components: np.ndarray  # (rank, head_dim), rows are orthonormal directions
    mean: np.ndarray  # (head_dim,)

    def __post_init__(self) -> None:
        if self.components.ndim != 2:
            raise ValueError(
                f"components must be (rank, head_dim), got shape {self.components.shape}"
            )
        rank, head_dim = self.components.shape
        if rank > head_dim:
            raise ValueError(f"rank {rank} exceeds head_dim {head_dim}")
        if self.mean.shape != (head_dim,):
            raise ValueError(
                f"mean must have shape ({head_dim},), got {self.mean.shape}"
            )

    @property
    def rank(self) -> int:
        return int(self.components.shape[0])

    @property
    def head_dim(self) -> int:
        return int(self.components.shape[1])

    def project(self, vectors: np.ndarray) -> np.ndarray:
        """Map ``(..., head_dim)`` vectors to ``(..., rank)`` latents."""
        vectors = np.asarray(vectors, dtype=_FLOAT)
        if vectors.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected vectors of head_dim {self.head_dim}, got {vectors.shape[-1]}"
            )
        return (vectors - self.mean) @ self.components.T.astype(_FLOAT)

    def reconstruct(self, latents: np.ndarray) -> np.ndarray:
        """Map ``(..., rank)`` latents back to ``(..., head_dim)`` vectors."""
        latents = np.asarray(latents, dtype=_FLOAT)
        if latents.shape[-1] != self.rank:
            raise ValueError(
                f"Expected latents of rank {self.rank}, got {latents.shape[-1]}"
            )
        return latents @ self.components.astype(_FLOAT) + self.mean


def dense_attention(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    key_positions: np.ndarray,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> np.ndarray:
    """One decode step of ordinary attention on an uncompressed cache.

    ``queries`` is ``(num_queries, head_dim)`` and ``keys`` / ``values`` are
    ``(tokens, head_dim)``, all before positional rotation. Returns the
    attended values, ``(num_queries, head_dim)``.
    """
    values = np.asarray(values, dtype=_FLOAT)
    scores = _rotated_scores(queries, keys, key_positions, query_position, theta)
    _require_one_row_per_token(values, scores.shape[1], "values")
    return _softmax(scores) @ values


def latent_scores(
    queries: np.ndarray,
    key_latents: np.ndarray,
    key_basis: HeadBasis,
    key_positions: np.ndarray,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> np.ndarray:
    """Pre-softmax attention scores from latent keys, ``(num_queries, tokens)``.

    Keys are expanded before they are rotated because the rotation acts on
    pairs of the original ``head_dim`` coordinates, which a latent does not have.
    """
    keys = key_basis.reconstruct(key_latents)
    return _rotated_scores(queries, keys, key_positions, query_position, theta)


def latent_attention(
    queries: np.ndarray,
    key_latents: np.ndarray,
    value_latents: np.ndarray,
    key_basis: HeadBasis,
    value_basis: HeadBasis,
    key_positions: np.ndarray,
    query_position: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> np.ndarray:
    """One decode step of attention on a latent cache.

    ``key_latents`` is ``(tokens, key_rank)`` and ``value_latents`` is
    ``(tokens, value_rank)``. Returns ``(num_queries, head_dim)``, equal to
    :func:`dense_attention` run on the keys and values the latents expand to.
    """
    value_latents = np.asarray(value_latents, dtype=_FLOAT)
    scores = latent_scores(
        queries, key_latents, key_basis, key_positions, query_position, theta
    )
    _require_one_row_per_token(value_latents, scores.shape[1], "values")
    mixed_latents = _softmax(scores) @ value_latents
    return value_basis.reconstruct(mixed_latents)


def latent_span(tokens: int, sink_tokens: int, window_tokens: int) -> tuple[int, int]:
    """Half-open range of cached tokens that are held as latents.

    The first ``sink_tokens`` and the last ``window_tokens`` of a cache stay
    full size; everything between them is latent. A short cache has no latent
    tokens, which shows as an empty range.
    """
    if sink_tokens < 0 or window_tokens < 0:
        raise ValueError("sink_tokens and window_tokens must not be negative")
    start = min(sink_tokens, tokens)
    return start, max(start, tokens - window_tokens)


def mixed_attention(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    key_basis: HeadBasis,
    value_basis: HeadBasis,
    key_positions: np.ndarray,
    query_position: int,
    sink_tokens: int,
    window_tokens: int,
    theta: float = DEFAULT_ROPE_THETA,
) -> np.ndarray:
    """One decode step on a cache that is latent only in its middle.

    ``keys`` and ``values`` are the full-size ``(tokens, head_dim)`` vectors
    the model produced. The tokens in :func:`latent_span` are replaced by what
    their latents expand to, and all tokens then share one softmax. This is
    the reference for a cache that stores that middle as latents.
    """
    keys = np.array(keys, dtype=_FLOAT)
    values = np.array(values, dtype=_FLOAT)
    start, end = latent_span(keys.shape[0], sink_tokens, window_tokens)
    keys[start:end] = key_basis.reconstruct(key_basis.project(keys[start:end]))
    values[start:end] = value_basis.reconstruct(value_basis.project(values[start:end]))
    return dense_attention(queries, keys, values, key_positions, query_position, theta)


def _rotated_scores(
    queries: np.ndarray,
    keys: np.ndarray,
    key_positions: np.ndarray,
    query_position: int,
    theta: float,
) -> np.ndarray:
    """Scaled dot products between position-rotated queries and keys."""
    queries = np.asarray(queries, dtype=_FLOAT)
    keys = np.asarray(keys, dtype=_FLOAT)
    key_positions = np.asarray(key_positions)
    if queries.ndim != 2:
        raise ValueError(
            f"queries must be (num_queries, head_dim), got shape {queries.shape}"
        )
    if keys.ndim != 2 or keys.shape[0] == 0:
        raise ValueError(
            f"Attention needs at least one cached token, got keys of shape {keys.shape}"
        )
    if key_positions.shape != (keys.shape[0],):
        raise ValueError(
            f"Got {key_positions.size} positions for {keys.shape[0]} cached tokens"
        )

    query_positions = np.full(queries.shape[0], query_position)
    rotated_queries = rotate_keys(queries, query_positions, theta)
    rotated_keys = rotate_keys(keys, key_positions, theta)
    return rotated_queries @ rotated_keys.T / np.sqrt(keys.shape[1])


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Row-wise softmax that stays finite for arbitrarily large scores."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def _require_one_row_per_token(rows: np.ndarray, tokens: int, what: str) -> None:
    if rows.ndim != 2 or rows.shape[0] != tokens:
        raise ValueError(
            f"Expected one row of {what} per cached token ({tokens}), got shape {rows.shape}"
        )
