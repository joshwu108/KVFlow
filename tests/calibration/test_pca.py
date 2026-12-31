"""Tests for the PCA basis identifier (no network required)."""

import numpy as np
import pytest

from kvflow.calibration.pca import (
    PCABasisIdentifier,
    PCAConfig,
    PCAFitResult,
)


def _make_low_rank_matrix(num_tokens: int, num_features: int, rank: int, seed: int = 0):
    """Create a synthetic low-rank matrix plus small noise."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((num_tokens, rank)).astype(np.float32)
    Vt = rng.standard_normal((rank, num_features)).astype(np.float32)
    # Orthonormalize Vt rows for a clean subspace
    Q, _ = np.linalg.qr(Vt.T, mode="reduced")
    Vt = Q.T[:rank]
    S = np.diag(np.linspace(10.0, 1.0, rank)).astype(np.float32)
    signal = U @ S @ Vt
    noise = 0.05 * rng.standard_normal((num_tokens, num_features)).astype(np.float32)
    return signal + noise, Vt


def test_pca_numpy_recovers_subspace():
    num_tokens, num_features, rank = 2000, 500, 20
    matrix, true_Vt = _make_low_rank_matrix(num_tokens, num_features, rank)

    identifier = PCABasisIdentifier(PCAConfig(rank=rank, backend="numpy", n_iter=2))
    result = identifier.fit(matrix, matrix.copy())

    # Key and value bases should be identical since we passed the same matrix.
    for basis in (result.key, result.value):
        assert basis.Vt.shape == (rank, num_features)
        assert basis.mean.shape == (num_features,)
        assert basis.singular_values.shape == (rank,)
        assert basis.explained_variance_ratio.shape == (rank,)
        assert basis.rank == rank
        assert basis.num_features == num_features
        assert not basis.per_layer

        # The learned subspace should align with the true top-`rank` subspace.
        # Compute principal angles via projection Frobenius norm.
        proj = basis.Vt @ basis.Vt.T  # (rank, rank) projector onto learned subspace
        true_proj = true_Vt @ true_Vt.T
        alignment = np.trace(proj @ true_proj) / rank
        assert alignment > 0.9, f"subspace alignment {alignment:.3f} too low"

    # Explained variance should be concentrated in the top components.
    evr = result.key.explained_variance_ratio
    assert np.all(np.diff(evr) <= 1e-3), "explained variance should be non-increasing"
    assert evr.sum() > 0.5


def test_pca_torch_recovers_subspace():
    num_tokens, num_features, rank = 2000, 500, 20
    matrix, true_Vt = _make_low_rank_matrix(num_tokens, num_features, rank)

    identifier = PCABasisIdentifier(PCAConfig(rank=rank, backend="torch", n_iter=2))
    result = identifier.fit(matrix, matrix.copy())

    basis = result.key
    assert basis.Vt.shape == (rank, num_features)
    proj = basis.Vt @ basis.Vt.T
    true_proj = true_Vt @ true_Vt.T
    alignment = np.trace(proj @ true_proj) / rank
    assert alignment > 0.9, f"torch subspace alignment {alignment:.3f} too low"


def test_pca_per_layer():
    num_layers, num_tokens, num_features, rank = 4, 500, 256, 8
    rng = np.random.default_rng(1)
    matrix = rng.standard_normal((num_layers, num_tokens, num_features)).astype(
        np.float32
    )

    identifier = PCABasisIdentifier(PCAConfig(rank=rank, backend="numpy", n_iter=2))
    result = identifier.fit(
        matrix, matrix.copy(), per_layer=True, num_layers=num_layers
    )

    for basis in (result.key, result.value):
        assert basis.per_layer
        assert basis.num_layers == num_layers
        assert basis.Vt.shape == (num_layers, rank, num_features)
        assert basis.mean.shape == (num_layers, num_features)


def test_pca_truncation_respects_rank_limits():
    # rank cannot exceed num_features or num_tokens
    matrix = np.random.default_rng(3).standard_normal((50, 30)).astype(np.float32)
    identifier = PCABasisIdentifier(PCAConfig(rank=1000, backend="numpy"))
    result = identifier.fit(matrix, matrix.copy())
    assert result.key.rank <= min(1000, 30, 50)


def test_pca_save_load_roundtrip(tmp_path):
    num_tokens, num_features, rank = 300, 100, 10
    matrix, _ = _make_low_rank_matrix(num_tokens, num_features, rank)

    identifier = PCABasisIdentifier(PCAConfig(rank=rank, backend="numpy", n_iter=2))
    result = identifier.fit(matrix, matrix.copy())

    path = tmp_path / "pca_basis.npz"
    identifier.save(result, str(path))

    loaded = PCABasisIdentifier.load(str(path))
    for attr in ("Vt", "mean", "singular_values", "explained_variance_ratio"):
        np.testing.assert_allclose(
            getattr(result.key, attr), getattr(loaded.key, attr), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            getattr(result.value, attr),
            getattr(loaded.value, attr),
            rtol=1e-5,
            atol=1e-5,
        )
    assert result.key.rank == loaded.key.rank
    assert result.key.num_features == loaded.key.num_features
    assert result.config.backend == loaded.config.backend


def test_pca_config_defaults():
    config = PCAConfig()
    assert config.rank == 10_000
    assert config.n_iter == 8
    assert config.oversample == 10
    assert config.backend == "numpy"
    assert config.center is True

    qwen_config = PCAConfig(rank=8_000)
    assert qwen_config.rank == 8_000


def test_pca_fit_result_is_dataclass():
    from kvflow.calibration.pca import PCABasis

    key = PCABasis(
        Vt=np.zeros((5, 10)),
        mean=np.zeros(10),
        singular_values=np.ones(5),
        explained_variance_ratio=np.ones(5) / 5,
        rank=5,
        num_features=10,
    )
    value = PCABasis(
        Vt=np.zeros((5, 10)),
        mean=np.zeros(10),
        singular_values=np.ones(5),
        explained_variance_ratio=np.ones(5) / 5,
        rank=5,
        num_features=10,
    )
    result = PCAFitResult(key=key, value=value, config=PCAConfig())
    assert result.key is key
    assert result.value is value


def _flat_spectrum_matrix(seed: int = 7) -> np.ndarray:
    """Matrix whose singular values decay slowly, where a single pass is inaccurate."""
    rng = np.random.default_rng(seed)
    num_tokens, num_features = 600, 300
    U, _ = np.linalg.qr(rng.standard_normal((num_tokens, num_features)))
    V, _ = np.linalg.qr(rng.standard_normal((num_features, num_features)))
    spectrum = np.linspace(2.0, 1.0, num_features)
    return ((U * spectrum) @ V.T).astype(np.float32)


def _top_singular_value_error(backend: str, n_iter: int, rank: int = 10) -> float:
    matrix = _flat_spectrum_matrix()
    config = PCAConfig(
        rank=rank, backend=backend, n_iter=n_iter, center=False, device="cpu"
    )
    basis = PCABasisIdentifier(config).fit(matrix, matrix).key
    exact = np.linalg.svd(matrix, compute_uv=False)[:rank]
    return float(np.max(np.abs(basis.singular_values - exact) / exact))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_power_iterations_improve_singular_value_accuracy(backend):
    single_pass_error = _top_singular_value_error(backend, n_iter=0)
    iterated_error = _top_singular_value_error(backend, n_iter=30)

    assert single_pass_error > 0.05, "test matrix should be hard for a single pass"
    assert iterated_error < single_pass_error / 5
    assert iterated_error < 0.02


def test_numpy_and_torch_backends_agree_with_power_iterations():
    matrix, _ = _make_low_rank_matrix(400, 120, 8)
    bases = [
        PCABasisIdentifier(PCAConfig(rank=8, backend=backend, n_iter=3, device="cpu"))
        .fit(matrix, matrix)
        .key
        for backend in ("numpy", "torch")
    ]

    np.testing.assert_allclose(
        bases[0].singular_values, bases[1].singular_values, rtol=1e-3
    )
    # Singular vectors are defined up to sign, so compare the projectors.
    np.testing.assert_allclose(
        bases[0].Vt.T @ bases[0].Vt, bases[1].Vt.T @ bases[1].Vt, atol=1e-3
    )


def test_negative_n_iter_is_rejected():
    with pytest.raises(ValueError, match="n_iter"):
        PCABasisIdentifier(PCAConfig(n_iter=-1))


def test_covariance_backend_matches_exact_svd():
    matrix, _ = _make_low_rank_matrix(700, 60, 12, seed=3)
    matrix = matrix + 5.0  # non-zero mean, so centring matters
    config = PCAConfig(rank=12, backend="covariance", chunk_rows=128)

    basis = PCABasisIdentifier(config).fit(matrix, matrix).key

    centered = matrix - matrix.mean(axis=0)
    _, exact_s, exact_vt = np.linalg.svd(centered, full_matrices=False)
    np.testing.assert_allclose(basis.mean, matrix.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(basis.singular_values, exact_s[:12], rtol=1e-3)
    np.testing.assert_allclose(
        basis.Vt.T @ basis.Vt, exact_vt[:12].T @ exact_vt[:12], atol=1e-3
    )
    assert basis.explained_variance_ratio.sum() == pytest.approx(
        (exact_s[:12] ** 2).sum() / (exact_s**2).sum(), rel=1e-3
    )


def test_covariance_backend_reads_half_precision_memmaps(tmp_path):
    matrix, _ = _make_low_rank_matrix(300, 40, 6, seed=4)
    path = tmp_path / "features.npy"
    np.save(path, matrix.astype(np.float16))
    on_disk = np.load(path, mmap_mode="r")
    config = PCAConfig(rank=6, backend="covariance", chunk_rows=64)

    basis = PCABasisIdentifier(config).fit(on_disk, on_disk).key

    in_memory = (
        PCABasisIdentifier(config)
        .fit(matrix.astype(np.float16).astype(np.float32), matrix)
        .key
    )
    np.testing.assert_allclose(
        basis.singular_values, in_memory.singular_values, rtol=1e-5
    )
    assert basis.Vt.shape == (6, 40)
