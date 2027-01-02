"""One basis per key/value head, fitted on calibration caches.

A head's keys (or values) are ``head_dim`` numbers per token, but most of
their variation lies along a few directions. Those directions, strongest
first, are the head's basis: a token is stored as its coefficients along the
first ``rank`` of them, and the rest is dropped.

Every head of every layer gets its own basis, so an attention layer can use
it without looking at any other layer. Calibration caches arrive as one row
per token holding every head side by side::

    row = [ layer 0 head 0 | layer 0 head 1 | layer 1 head 0 | ... ]
            head_dim cols    head_dim cols    head_dim cols

Fitting needs only the mean and the second moment of each slice, which are
accumulated a block of rows at a time so the caches never have to fit in
memory at once. Everything here is NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kvflow.attention.latent import HeadBasis

DEFAULT_KEY_RANK = 64
DEFAULT_VALUE_RANK = 96
DEFAULT_CHUNK_ROWS = 4096
KINDS = ("key", "value")


@dataclass(frozen=True)
class HeadLayout:
    """How many heads one calibration row holds, and how wide each is."""

    num_layers: int
    kv_heads: int
    head_dim: int

    @property
    def num_slots(self) -> int:
        return self.num_layers * self.kv_heads

    @property
    def num_features(self) -> int:
        return self.num_slots * self.head_dim


def fit_head_basis(vectors: np.ndarray, rank: int | None = None) -> HeadBasis:
    """Basis of one head from its ``(tokens, head_dim)`` vectors."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] < 2:
        raise ValueError(
            f"Need at least two (tokens, head_dim) rows, got shape {vectors.shape}"
        )
    components, mean, _ = _decompose(
        vectors.shape[0], vectors.sum(axis=0), vectors.T @ vectors
    )
    keep = components.shape[0] if rank is None else rank
    if not 1 <= keep <= components.shape[0]:
        raise ValueError(f"rank must be in [1, {components.shape[0]}], got {rank}")
    return HeadBasis(components[:keep].copy(), mean)


def _decompose(
    count: int, total: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directions (rows, strongest first), mean and variance per direction.

    ``total`` is the sum of the vectors and ``second`` the sum of their outer
    products. The sign of each direction is fixed so that its largest entry is
    positive, which makes a fit reproducible.
    """
    mean = total / count
    covariance = (second - count * np.outer(mean, mean)) / (count - 1)
    variance, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    order = np.argsort(variance)[::-1]
    components = vectors[:, order].T
    largest = np.abs(components).argmax(axis=1)
    signs = np.sign(components[np.arange(len(components)), largest])
    return components * signs[:, None], mean, np.clip(variance[order], 0.0, None)


class _Moments:
    """Running count, sum and sum of outer products for every head of a row."""

    def __init__(self, layout: HeadLayout) -> None:
        self.layout = layout
        self.count = 0
        self.total = np.zeros((layout.num_slots, layout.head_dim))
        self.second = np.zeros((layout.num_slots, layout.head_dim, layout.head_dim))

    def update(self, rows: np.ndarray) -> None:
        layout = self.layout
        block = np.asarray(rows, dtype=np.float64).reshape(
            len(rows), layout.num_slots, layout.head_dim
        )
        self.count += len(block)
        self.total += block.sum(axis=0)
        per_slot = block.transpose(1, 0, 2)
        self.second += per_slot.transpose(0, 2, 1) @ per_slot

    def decompose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stacked components, means and variances, shaped per (layer, head)."""
        if self.count < 2:
            raise ValueError("Need at least two calibration rows to fit a basis")
        parts = [
            _decompose(self.count, self.total[slot], self.second[slot])
            for slot in range(self.layout.num_slots)
        ]
        lead = (self.layout.num_layers, self.layout.kv_heads)
        return tuple(  # type: ignore[return-value]
            np.stack([part[index] for part in parts]).reshape(
                *lead, *parts[0][index].shape
            )
            for index in range(3)
        )


@dataclass(frozen=True, eq=False)
class HeadBases:
    """Key and value bases of every head of a model.

    ``*_components`` are ``(layers, kv_heads, rank, head_dim)`` with
    orthonormal rows, strongest direction first. ``*_mean`` are
    ``(layers, kv_heads, head_dim)``. ``*_variance`` are
    ``(layers, kv_heads, head_dim)``: the calibration variance along every
    direction, including the ones a truncated basis no longer stores.
    """

    key_components: np.ndarray
    key_mean: np.ndarray
    key_variance: np.ndarray
    value_components: np.ndarray
    value_mean: np.ndarray
    value_variance: np.ndarray

    def __post_init__(self) -> None:
        for kind in KINDS:
            components = getattr(self, f"{kind}_components")
            if components.ndim != 4:
                raise ValueError(
                    f"{kind} components must be (layers, kv_heads, rank, head_dim), "
                    f"got shape {components.shape}"
                )
            expected = components.shape[:2] + components.shape[3:]
            for name in ("mean", "variance"):
                if getattr(self, f"{kind}_{name}").shape != expected:
                    raise ValueError(
                        f"{kind} {name} must have shape {expected}, "
                        f"got {getattr(self, f'{kind}_{name}').shape}"
                    )
        if self.key_components.shape[:2] != self.value_components.shape[:2]:
            raise ValueError("Key and value bases must cover the same heads")

    @property
    def layout(self) -> HeadLayout:
        layers, heads, _, head_dim = self.key_components.shape
        return HeadLayout(layers, heads, head_dim)

    @property
    def key_rank(self) -> int:
        return int(self.key_components.shape[2])

    @property
    def value_rank(self) -> int:
        return int(self.value_components.shape[2])

    def head(self, kind: str, layer: int, head: int) -> HeadBasis:
        """Basis of one head; ``kind`` is ``"key"`` or ``"value"``."""
        _require_kind(kind)
        return HeadBasis(
            getattr(self, f"{kind}_components")[layer, head],
            getattr(self, f"{kind}_mean")[layer, head],
        )

    def truncated(
        self, key_rank: int = DEFAULT_KEY_RANK, value_rank: int = DEFAULT_VALUE_RANK
    ) -> HeadBases:
        """The same bases keeping only the strongest directions of each head."""
        for kind, rank in (("key", key_rank), ("value", value_rank)):
            available = getattr(self, f"{kind}_rank")
            if not 1 <= rank <= available:
                raise ValueError(f"{kind} rank must be in [1, {available}], got {rank}")
        return HeadBases(
            self.key_components[:, :, :key_rank],
            self.key_mean,
            self.key_variance,
            self.value_components[:, :, :value_rank],
            self.value_mean,
            self.value_variance,
        )

    def kept_energy(self, kind: str) -> np.ndarray:
        """Share of calibration variance the stored directions hold, per head."""
        _require_kind(kind)
        variance = getattr(self, f"{kind}_variance")
        rank = getattr(self, f"{kind}_rank")
        return variance[..., :rank].sum(axis=-1) / variance.sum(axis=-1)

    def save(self, path: Path | str) -> None:
        """Write the bases to one ``.npz`` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{name: getattr(self, name) for name in _FIELDS})

    @classmethod
    def load(cls, path: Path | str) -> HeadBases:
        with np.load(Path(path)) as stored:
            return cls(**{name: stored[name] for name in _FIELDS})


_FIELDS = (
    "key_components",
    "key_mean",
    "key_variance",
    "value_components",
    "value_mean",
    "value_variance",
)


def fit_head_bases(
    keys: np.ndarray,
    values: np.ndarray,
    layout: HeadLayout,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> HeadBases:
    """Full-rank bases for every head from ``(tokens, num_features)`` caches.

    Keys must be free of positional rotation. Both arrays may be memory-mapped;
    they are read ``chunk_rows`` rows at a time.
    """
    fitted = []
    for kind, rows in zip(KINDS, (keys, values), strict=True):
        if rows.ndim != 2 or rows.shape[1] != layout.num_features:
            raise ValueError(
                f"{kind}s must be (tokens, {layout.num_features}), "
                f"got shape {rows.shape}"
            )
        moments = _Moments(layout)
        for start in range(0, rows.shape[0], chunk_rows):
            moments.update(rows[start : start + chunk_rows])
        fitted.extend(moments.decompose())
    return HeadBases(*fitted)


def _require_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
