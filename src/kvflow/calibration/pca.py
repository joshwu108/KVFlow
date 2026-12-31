"""SVD / PCA basis identifier for KV-cache calibration.

Computes the orthonormal PCA projection matrix ``V`` (stored as ``V.T``) used to
decorrelate KV-cache features.

* center the calibration matrix: ``C_centered = C - mu``
* randomized SVD with subspace iteration: ``SVD(C_centered) = U Sigma V.T``
* truncate to the top-``rank`` principal components
* store ``V.T`` (shape ``rank x num_features``) separately for keys and values

Two compute paths are provided:

* ``numpy`` reference implementation (CPU, deterministic)
* ``torch`` GPU implementation (MPS / CUDA) for full-size calibration runs

A third backend, ``covariance``, computes the exact decomposition from the
feature covariance matrix. It reads the data in chunks, so it works on arrays
larger than memory (e.g. ``numpy.memmap``), and is the better choice whenever
the feature count is small enough to hold a ``features x features`` matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from kvflow.calibration.kv_extractor import concat_layer_features

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

ComputeBackend = Literal["numpy", "torch", "covariance"]

# Default truncation ranks and randomized-SVD settings.
DEFAULT_RANK = 10_000  # principal components kept (Llama/Mistral/MN-Minitron)
DEFAULT_QWEN_RANK = 8_000  # principal components kept (Qwen)
DEFAULT_N_ITER = 8  # subspace (power) iterations for randomized SVD
DEFAULT_OVERSAMPLE = 10  # extra random probes beyond rank
DEFAULT_CHUNK_ROWS = 8_192  # rows per pass for the covariance backend


@dataclass
class PCAConfig:
    """Configuration for PCA basis identification."""

    rank: int = DEFAULT_RANK
    n_iter: int = DEFAULT_N_ITER
    oversample: int = DEFAULT_OVERSAMPLE
    backend: ComputeBackend = "numpy"
    center: bool = True
    dtype: str = "float32"
    device: str | None = None  # None -> auto (mps/cuda/cpu) for torch backend
    chunk_rows: int = DEFAULT_CHUNK_ROWS


@dataclass
class PCABasis:
    """A fitted PCA basis for one tensor (key or value), optionally per-layer."""

    Vt: np.ndarray  # shape (rank, num_features) or (num_layers, rank, num_features)
    mean: np.ndarray  # shape (num_features,) or (num_layers, num_features)
    singular_values: np.ndarray  # shape (rank,) or (num_layers, rank)
    explained_variance_ratio: np.ndarray  # shape (rank,) or (num_layers, rank)
    rank: int
    num_features: int
    per_layer: bool = False
    num_layers: int | None = None


@dataclass
class PCAFitResult:
    """Fitted PCA bases for keys and values."""

    key: PCABasis
    value: PCABasis
    config: PCAConfig


def project_onto_basis(matrix: np.ndarray, basis: PCABasis) -> np.ndarray:
    """Map ``(num_tokens, num_features)`` rows to PCA coordinates ``(num_tokens, rank)``.

    Only shared (non per-layer) bases are supported, since a per-layer basis
    has no single coordinate system for a concatenated feature vector.
    """
    if basis.per_layer:
        raise ValueError("project_onto_basis requires a basis shared by all layers.")
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != basis.num_features:
        raise ValueError(
            f"Expected shape (num_tokens, {basis.num_features}), got {matrix.shape}"
        )
    return (matrix - basis.mean) @ basis.Vt.T


class PCABasisIdentifier:
    """Identifies the PCA decorrelation basis from calibrated KV-cache matrices."""

    def __init__(self, config: PCAConfig | None = None):
        self.config = config or PCAConfig()
        if self.config.n_iter < 0:
            raise ValueError(f"n_iter must be >= 0, got {self.config.n_iter}")
        if self.config.backend == "torch" and not _TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for the 'torch' backend.")
        self.device = self.config.device or (
            "mps"
            if _TORCH_AVAILABLE and torch.backends.mps.is_available()
            else ("cuda" if _TORCH_AVAILABLE and torch.cuda.is_available() else "cpu")
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def fit(
        self,
        key_matrix: np.ndarray,
        value_matrix: np.ndarray,
        *,
        per_layer: bool = False,
        num_layers: int | None = None,
    ) -> PCAFitResult:
        """Fit PCA bases for keys and values.

        Parameters
        ----------
        key_matrix, value_matrix:
            Calibration matrices of shape ``(num_tokens, num_features)`` when
            ``per_layer=False`` (global basis across layers), or
            ``(num_layers, num_tokens, num_features_per_layer)`` when
            ``per_layer=True``.
        per_layer:
            Whether to fit a separate basis per layer.
        num_layers:
            Number of layers (required when ``per_layer=True``).
        """
        if self.config.backend != "covariance":
            # The covariance backend converts chunk by chunk instead, so that
            # on-disk arrays are never loaded whole.
            key_matrix = np.asarray(key_matrix, dtype=np.float32)
            value_matrix = np.asarray(value_matrix, dtype=np.float32)

        key_basis = self._fit_one(
            key_matrix, per_layer=per_layer, num_layers=num_layers
        )
        value_basis = self._fit_one(
            value_matrix, per_layer=per_layer, num_layers=num_layers
        )
        return PCAFitResult(key=key_basis, value=value_basis, config=self.config)

    def fit_from_extracted(
        self,
        caches,
        *,
        per_layer: bool = False,
    ) -> PCAFitResult:
        """Fit PCA bases directly from an :class:`ExtractedKVCaches`.

        When ``per_layer=False`` (default, one basis shared by all layers),
        per-layer feature matrices are concatenated along the feature axis into
        a single ``(num_tokens, total_features)`` matrix before fitting.
        """
        if per_layer:
            ordered = [caches.layers[i] for i in sorted(caches.layers)]
            key_matrix = np.stack([layer.key for layer in ordered], axis=0)
            value_matrix = np.stack([layer.value for layer in ordered], axis=0)
        else:
            key_matrix, value_matrix = concat_layer_features(caches)
        return self.fit(
            key_matrix,
            value_matrix,
            per_layer=per_layer,
            num_layers=caches.num_layers,
        )

    # ------------------------------------------------------------------ #
    # Single-matrix fit
    # ------------------------------------------------------------------ #
    def _fit_one(
        self,
        matrix: np.ndarray,
        *,
        per_layer: bool,
        num_layers: int | None,
    ) -> PCABasis:
        if per_layer:
            if num_layers is None:
                num_layers = matrix.shape[0]
            bases = []
            for layer_idx in range(num_layers):
                layer = np.asarray(matrix[layer_idx], dtype=np.float32)
                bases.append(self._fit_single_layer(layer))
            return self._stack_bases(bases, num_layers=num_layers, per_layer=True)
        return self._fit_single_layer(matrix)

    def _fit_single_layer(self, matrix: np.ndarray) -> PCABasis:
        num_tokens, num_features = matrix.shape
        rank = min(self.config.rank, num_features, num_tokens)

        if self.config.backend == "covariance":
            Vt, mean, singular_values, evr = self._covariance_eig(matrix, rank)
        elif self.config.backend == "torch":
            Vt, mean, singular_values, evr = self._randomized_svd_torch(matrix, rank)
        else:
            Vt, mean, singular_values, evr = self._randomized_svd_numpy(matrix, rank)

        return PCABasis(
            Vt=Vt,
            mean=mean,
            singular_values=singular_values,
            explained_variance_ratio=evr,
            rank=rank,
            num_features=num_features,
            per_layer=False,
        )

    def _stack_bases(
        self,
        bases: list[PCABasis],
        *,
        num_layers: int,
        per_layer: bool,
    ) -> PCABasis:
        Vt = np.stack([b.Vt for b in bases], axis=0)
        mean = np.stack([b.mean for b in bases], axis=0)
        singular_values = np.stack([b.singular_values for b in bases], axis=0)
        evr = np.stack([b.explained_variance_ratio for b in bases], axis=0)
        return PCABasis(
            Vt=Vt,
            mean=mean,
            singular_values=singular_values,
            explained_variance_ratio=evr,
            rank=bases[0].rank,
            num_features=bases[0].num_features,
            per_layer=True,
            num_layers=num_layers,
        )

    # ------------------------------------------------------------------ #
    # Randomized SVD backends
    # ------------------------------------------------------------------ #
    def _randomized_svd_numpy(
        self, matrix: np.ndarray, rank: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """NumPy reference implementation of randomized SVD."""

        mean = matrix.mean(axis=0) if self.config.center else np.zeros(matrix.shape[1])
        centered = matrix - mean

        num_features = matrix.shape[1]
        l = min(rank + self.config.oversample, num_features)
        rng = np.random.default_rng(0)
        omega = rng.standard_normal((num_features, l)).astype(np.float32)

        # Range capture Q = orth(A @ Omega), then randomized subspace iteration
        # each pass multiplies by A.T then A,
        # sharpening Q towards the top singular subspace. Re-orthonormalizing
        # after every multiply keeps small singular directions from being lost
        # to float32 round-off.
        Q, _ = np.linalg.qr(centered @ omega, mode="reduced")  # (num_tokens, l)
        for _ in range(self.config.n_iter):
            Z, _ = np.linalg.qr(centered.T @ Q, mode="reduced")  # (num_features, l)
            Q, _ = np.linalg.qr(centered @ Z, mode="reduced")

        # Small SVD of Q.T @ A
        B = Q.T @ centered  # (l, num_features)
        _, s, Vt = np.linalg.svd(B, full_matrices=False)  # Vt: (l, num_features)

        # The right singular vectors of A are approximated by Vt (l,
        # num_features); the top-rank ones give the projection basis.
        # The top-rank right singular vectors are Vt[:rank] (rank, num_features).
        Vt_rank = Vt[:rank].astype(np.float32)  # (rank, num_features)
        s_rank = s[:rank].astype(np.float32)

        total_var = float((centered**2).sum()) + 1e-12
        evr = (s_rank**2) / total_var

        return Vt_rank, mean.astype(np.float32), s_rank, evr

    def _randomized_svd_torch(
        self, matrix: np.ndarray, rank: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """GPU (MPS/CUDA) randomized SVD; mirrors the NumPy reference."""

        assert _TORCH_AVAILABLE
        device = torch.device(self.device)
        dtype = getattr(torch, self.config.dtype, torch.float32)

        A = torch.from_numpy(matrix).to(device=device, dtype=dtype)
        mean = (
            A.mean(dim=0)
            if self.config.center
            else torch.zeros(A.shape[1], device=device, dtype=dtype)
        )
        centered = A - mean

        num_features = A.shape[1]
        l = min(rank + self.config.oversample, num_features)
        rng = torch.Generator(device=device).manual_seed(0)
        omega = torch.randn(
            (num_features, l), device=device, dtype=dtype, generator=rng
        )

        # Same subspace iteration as the NumPy reference.
        Q, _ = torch.linalg.qr(centered @ omega, mode="reduced")  # (num_tokens, l)
        for _ in range(self.config.n_iter):
            Z, _ = torch.linalg.qr(centered.T @ Q, mode="reduced")
            Q, _ = torch.linalg.qr(centered @ Z, mode="reduced")

        B = Q.T @ centered  # (l, num_features)
        _, s, Vt = torch.linalg.svd(B, full_matrices=False)

        Vt_rank = Vt[:rank].to(dtype=torch.float32).cpu().numpy()
        s_rank = s[:rank].to(dtype=torch.float32)

        total_var = float((centered**2).sum().cpu()) + 1e-12
        evr = (s_rank**2 / total_var).cpu().numpy()

        return (
            Vt_rank,
            mean.to(dtype=torch.float32).cpu().numpy(),
            s_rank.cpu().numpy(),
            evr,
        )

    def _covariance_eig(
        self, matrix: np.ndarray, rank: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact PCA via eigendecomposition of the chunk-accumulated Gram matrix."""
        num_tokens, num_features = matrix.shape
        chunk_rows = self.config.chunk_rows
        starts = range(0, num_tokens, chunk_rows)

        mean = np.zeros(num_features, dtype=np.float64)
        if self.config.center:
            for start in starts:
                chunk = np.asarray(matrix[start : start + chunk_rows], dtype=np.float32)
                mean += chunk.sum(axis=0, dtype=np.float64)
            mean /= num_tokens
        mean32 = mean.astype(np.float32)

        # Centring before the product keeps the float32 chunk Grams accurate;
        # they are summed in float64 so many chunks do not accumulate error.
        gram = np.zeros((num_features, num_features), dtype=np.float64)
        for start in starts:
            chunk = np.asarray(matrix[start : start + chunk_rows], dtype=np.float32)
            centered = chunk - mean32
            gram += centered.T @ centered

        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues)[::-1][:rank]
        top = np.clip(eigenvalues[order], 0.0, None)
        total_var = float(np.trace(gram)) + 1e-12
        return (
            eigenvectors[:, order].T.astype(np.float32),
            mean32,
            np.sqrt(top).astype(np.float32),
            (top / total_var).astype(np.float32),
        )

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, result: PCAFitResult, path: str) -> None:
        """Save fitted bases to a ``.npz`` file for reuse at inference."""

        arrays = {}
        for tensor_name in ("key", "value"):
            basis = getattr(result, tensor_name)
            prefix = f"{tensor_name}_"
            arrays[f"{prefix}Vt"] = basis.Vt
            arrays[f"{prefix}mean"] = basis.mean
            arrays[f"{prefix}singular_values"] = basis.singular_values
            arrays[f"{prefix}explained_variance_ratio"] = basis.explained_variance_ratio
            arrays[f"{prefix}rank"] = np.array([basis.rank], dtype=np.int64)
            arrays[f"{prefix}num_features"] = np.array(
                [basis.num_features], dtype=np.int64
            )
            arrays[f"{prefix}per_layer"] = np.array(
                [1 if basis.per_layer else 0], dtype=np.int64
            )
            if basis.num_layers is not None:
                arrays[f"{prefix}num_layers"] = np.array(
                    [basis.num_layers], dtype=np.int64
                )

        arrays["config_rank"] = np.array([result.config.rank], dtype=np.int64)
        arrays["config_n_iter"] = np.array([result.config.n_iter], dtype=np.int64)
        arrays["config_oversample"] = np.array(
            [result.config.oversample], dtype=np.int64
        )
        arrays["config_backend"] = np.array([result.config.backend], dtype="<U16")
        arrays["config_center"] = np.array(
            [1 if result.config.center else 0], dtype=np.int64
        )

        np.savez(path, **arrays)

    @staticmethod
    def load(path: str) -> PCAFitResult:
        """Load fitted bases from a ``.npz`` file."""

        data = np.load(path)
        config = PCAConfig(
            rank=int(data["config_rank"][0]),
            n_iter=int(data["config_n_iter"][0]),
            oversample=int(data["config_oversample"][0]),
            backend=str(data["config_backend"][0]),
            center=bool(int(data["config_center"][0])),
        )

        def _basis(tensor_name: str) -> PCABasis:
            prefix = f"{tensor_name}_"
            per_layer = bool(int(data[f"{prefix}per_layer"][0]))
            num_layers = (
                int(data[f"{prefix}num_layers"][0])
                if f"{prefix}num_layers" in data
                else None
            )
            return PCABasis(
                Vt=data[f"{prefix}Vt"],
                mean=data[f"{prefix}mean"],
                singular_values=data[f"{prefix}singular_values"],
                explained_variance_ratio=data[f"{prefix}explained_variance_ratio"],
                rank=int(data[f"{prefix}rank"][0]),
                num_features=int(data[f"{prefix}num_features"][0]),
                per_layer=per_layer,
                num_layers=num_layers,
            )

        return PCAFitResult(key=_basis("key"), value=_basis("value"), config=config)
