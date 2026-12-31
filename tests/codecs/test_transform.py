"""Tests for the project / quantize / entropy-code transform codec."""

import numpy as np
import pytest

from kvflow.calibration.bit_allocation import (
    BitAllocation,
    BitAllocationConfig,
    QuantGroup,
    allocate_bits,
    apply_allocation,
)
from kvflow.calibration.pca import PCABasisIdentifier, PCAConfig, project_onto_basis
from kvflow.codecs.transform import (
    TransformCodec,
    inspect_blob,
    pack_codes,
    packed_size,
    unpack_codes,
)

NUM_FEATURES = 24
ALLOCATION_CONFIG = BitAllocationConfig(
    group_sizes=(1, 4, 8), bit_widths=(2, 4, 8), max_rows=None
)


def _features(num_tokens: int, seed: int = 0) -> np.ndarray:
    """Correlated features with a decaying spectrum and a non-zero mean."""
    rng = np.random.default_rng(seed)
    scales = 8.0 * 0.75 ** np.arange(NUM_FEATURES)
    # The mixing matrix is shared by every call so all sets have one distribution.
    mixing_rng = np.random.default_rng(1234)
    mixing = np.linalg.qr(mixing_rng.standard_normal((NUM_FEATURES, NUM_FEATURES)))[0]
    latent = rng.standard_normal((num_tokens, NUM_FEATURES)) * scales
    return (latent @ mixing + 2.0).astype(np.float32)


@pytest.fixture(scope="module")
def calibrated():
    train = _features(400)
    basis = (
        PCABasisIdentifier(PCAConfig(rank=NUM_FEATURES, backend="covariance"))
        .fit(train, train)
        .key
    )
    allocation = allocate_bits(project_onto_basis(train, basis), 160, ALLOCATION_CONFIG)
    return basis, allocation


def test_decode_matches_the_allocation_applied_in_pca_space(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)
    features = _features(50, seed=1)

    decoded = codec.decode(codec.encode(features))

    projected = project_onto_basis(features, basis)
    expected = apply_allocation(projected, allocation) @ basis.Vt + basis.mean
    assert decoded.shape == features.shape
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, expected, atol=1e-4)


def test_reconstruction_error_is_close_to_the_calibration_estimate(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)
    features = _features(300, seed=2)

    decoded = codec.decode(codec.encode(features))

    centered = features - basis.mean
    relative_error = np.sum((features - decoded) ** 2) / np.sum(centered**2)
    assert 0.0 < relative_error < 3 * allocation.relative_error + 1e-3


def test_payload_size_matches_the_allocated_bits_per_token(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)
    num_tokens = 64

    info = inspect_blob(codec.encode(_features(num_tokens, seed=3)))

    assert info.num_tokens == num_tokens
    assert info.payload_bytes * 8 == allocation.bits_used * num_tokens
    assert allocation.bits_used <= 160


def test_components_are_trimmed_to_those_the_allocation_stores(calibrated):
    basis, allocation = calibrated

    codec = TransformCodec.from_basis(basis, allocation)

    assert 0 < allocation.effective_rank < NUM_FEATURES
    assert codec.rank == allocation.effective_rank
    assert codec.num_features == NUM_FEATURES


def test_stages_compose_to_encode_and_decode(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)
    features = _features(20, seed=4)

    projected = codec.project(features)
    payload = codec.pack(projected)
    staged = codec.reconstruct(codec.unpack(payload, 20))

    np.testing.assert_array_equal(staged, codec.decode(codec.encode(features)))


def test_entropy_coding_shrinks_repetitive_content(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)
    repeated = np.tile(_features(1, seed=5), (500, 1))

    info = inspect_blob(codec.encode(repeated))

    assert info.stored_bytes < info.payload_bytes / 5


def test_an_allocation_that_drops_everything_decodes_to_the_mean(calibrated):
    basis, _ = calibrated
    empty = BitAllocation(
        groups=(),
        num_components=NUM_FEATURES,
        bit_budget=0,
        bits_used=0,
        relative_error=1.0,
    )
    codec = TransformCodec.from_basis(basis, empty)

    decoded = codec.decode(codec.encode(_features(7, seed=6)))

    np.testing.assert_allclose(decoded, np.tile(basis.mean, (7, 1)), atol=1e-6)


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 7, 8, 9, 12, 16])
def test_code_packing_roundtrips_and_is_dense(bits):
    dtype = np.uint8 if bits <= 8 else np.uint16
    codes = (
        np.random.default_rng(bits).integers(0, 1 << bits, size=(13, 5)).astype(dtype)
    )

    packed = pack_codes(codes, bits)
    restored = unpack_codes(packed, codes.size, bits)

    assert len(packed) == packed_size(codes.size, bits) == -(-codes.size * bits // 8)
    assert restored.dtype == dtype
    np.testing.assert_array_equal(restored, codes.reshape(-1))


def test_malformed_blobs_are_rejected(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)
    blob = codec.encode(_features(5))

    with pytest.raises(ValueError, match="shorter"):
        codec.decode(blob[:3])
    with pytest.raises(ValueError, match="magic"):
        codec.decode(b"XXXX" + blob[4:])
    with pytest.raises(ValueError, match="version"):
        codec.decode(blob[:4] + b"\x63" + blob[5:])


def test_payload_that_disagrees_with_the_allocation_is_rejected(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)
    payload = codec.pack(codec.project(_features(5)))

    with pytest.raises(ValueError, match="allocation describes"):
        codec.unpack(payload + b"\x00", 5)


def test_wrong_feature_count_is_rejected(calibrated):
    basis, allocation = calibrated
    codec = TransformCodec.from_basis(basis, allocation)

    with pytest.raises(ValueError, match="Expected shape"):
        codec.encode(np.zeros((3, NUM_FEATURES + 1), dtype=np.float32))


def test_from_basis_rejects_incompatible_inputs(calibrated):
    basis, allocation = calibrated
    too_wide = BitAllocation(
        groups=(QuantGroup(0, 1, 2),),
        num_components=NUM_FEATURES + 1,
        bit_budget=10,
        bits_used=2,
        relative_error=0.5,
    )
    with pytest.raises(ValueError, match="components"):
        TransformCodec.from_basis(basis, too_wide)

    per_layer = type(basis)(**{**basis.__dict__, "per_layer": True})
    with pytest.raises(ValueError, match="shared"):
        TransformCodec.from_basis(per_layer, allocation)
