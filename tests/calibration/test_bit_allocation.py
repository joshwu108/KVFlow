"""Tests for dynamic-programming bit allocation."""

import itertools

import numpy as np
import pytest

from kvflow.calibration.bit_allocation import (
    BitAllocation,
    BitAllocationConfig,
    QuantGroup,
    allocate_bits,
    allocate_bits_for_budgets,
    apply_allocation,
    bit_budget_for_ratio,
)
from kvflow.codecs.uniform import quantization_error


def _projected(num_tokens: int, num_components: int, seed: int = 0) -> np.ndarray:
    """Uncorrelated columns with geometrically decaying variance, like PCA output."""
    rng = np.random.default_rng(seed)
    scales = 10.0 * 0.7 ** np.arange(num_components)
    return (rng.standard_normal((num_tokens, num_components)) * scales).astype(
        np.float32
    )


def _energy(data: np.ndarray) -> float:
    return float(np.sum(data.astype(np.float64) ** 2))


def _brute_force_min_error(
    data: np.ndarray, budget: int, config: BitAllocationConfig
) -> float:
    """Minimum squared error over every allocation, by exhaustive enumeration."""
    num_components = data.shape[1]

    def best_from(start: int, remaining: int) -> float:
        if start == num_components:
            return 0.0
        best = _energy(data[:, start : start + 1]) + best_from(start + 1, remaining)
        for size in config.group_sizes:
            for bits in config.bit_widths:
                cost = size * bits + config.group_header_bits
                if start + size > num_components or cost > remaining:
                    continue
                error = quantization_error(data[:, start : start + size], bits)
                best = min(best, error + best_from(start + size, remaining - cost))
        return best

    return best_from(0, budget)


SMALL_CONFIG = BitAllocationConfig(
    group_sizes=(1, 2, 3), bit_widths=(2, 4), group_header_bits=3, max_rows=None
)


@pytest.mark.parametrize("budget", [0, 4, 9, 14, 23, 40, 200])
def test_allocation_matches_exhaustive_search(budget):
    data = _projected(40, 7)

    allocation = allocate_bits(data, budget, SMALL_CONFIG)

    expected = _brute_force_min_error(data, budget, SMALL_CONFIG) / _energy(data)
    assert allocation.relative_error == pytest.approx(expected, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("budget", [0, 5, 17, 64, 500])
def test_allocation_never_exceeds_the_budget(budget):
    allocation = allocate_bits(_projected(40, 12), budget, SMALL_CONFIG)

    payload = sum(g.size * g.bits for g in allocation.groups)
    headers = len(allocation.groups) * SMALL_CONFIG.group_header_bits
    assert allocation.bits_used == payload + headers
    assert allocation.bits_used <= budget


def test_zero_budget_drops_every_component():
    allocation = allocate_bits(_projected(40, 6), 0, SMALL_CONFIG)

    assert allocation.groups == ()
    assert allocation.effective_rank == 0
    assert allocation.relative_error == pytest.approx(1.0)
    np.testing.assert_array_equal(allocation.bits_per_component(), np.zeros(6))


def test_reported_error_matches_applying_the_allocation():
    data = _projected(60, 10, seed=3)

    allocation = allocate_bits(data, 45, SMALL_CONFIG)
    restored = apply_allocation(data, allocation)

    assert allocation.groups, "budget should be large enough to keep something"
    actual = _energy(data - restored) / _energy(data)
    assert allocation.relative_error == pytest.approx(actual, rel=1e-5)


def test_error_does_not_increase_with_budget():
    data = _projected(40, 12, seed=4)

    errors = [
        allocate_bits(data, budget, SMALL_CONFIG).relative_error
        for budget in (0, 10, 20, 40, 80, 160)
    ]

    assert all(
        later <= earlier + 1e-12 for earlier, later in itertools.pairwise(errors)
    )
    assert errors[-1] < errors[0]


def test_high_variance_components_receive_at_least_as_many_bits():
    config = BitAllocationConfig(
        group_sizes=(4,), bit_widths=(2, 4, 8), group_header_bits=0, max_rows=None
    )

    allocation = allocate_bits(_projected(200, 24, seed=5), 4 * (8 + 4 + 2), config)

    bits = allocation.bits_per_component()
    assert bits[0] > 0
    assert bits[-1] == 0, "tail components should be dropped under a tight budget"
    assert np.all(np.diff(bits) <= 0)
    assert allocation.effective_rank == int(np.count_nonzero(bits))


def test_group_header_cost_favours_larger_groups():
    data = np.random.default_rng(6).standard_normal((100, 8)).astype(np.float32)
    config = BitAllocationConfig(
        group_sizes=(1, 8), bit_widths=(4,), group_header_bits=32, max_rows=None
    )

    allocation = allocate_bits(data, 8 * 4 + 32, config)

    assert allocation.groups == (QuantGroup(start=0, size=8, bits=4),)


def test_groups_are_ordered_and_do_not_overlap():
    allocation = allocate_bits(_projected(40, 12, seed=7), 60, SMALL_CONFIG)

    position = 0
    for group in allocation.groups:
        assert group.start >= position
        position = group.start + group.size
    assert position <= allocation.num_components


def test_coarse_budget_resolution_stays_within_budget():
    data = _projected(40, 12, seed=8)
    coarse = BitAllocationConfig(
        group_sizes=(1, 2, 3),
        bit_widths=(2, 4),
        group_header_bits=3,
        budget_resolution_bits=4,
        max_rows=None,
    )

    exact = allocate_bits(data, 50, SMALL_CONFIG)
    rounded = allocate_bits(data, 50, coarse)

    assert rounded.bits_used <= 50
    assert rounded.relative_error >= exact.relative_error - 1e-12


def test_row_subsampling_is_deterministic():
    data = _projected(500, 6, seed=9)
    config = BitAllocationConfig(
        group_sizes=(1, 2), bit_widths=(2, 4), group_header_bits=3, max_rows=64
    )

    assert allocate_bits(data, 30, config) == allocate_bits(data, 30, config)


def test_all_zero_data_reports_zero_error():
    allocation = allocate_bits(np.zeros((10, 4), dtype=np.float32), 20, SMALL_CONFIG)

    assert allocation.relative_error == 0.0


def test_default_config_handles_wide_input():
    data = _projected(64, 40, seed=10)

    allocation = allocate_bits(data, 400)

    assert isinstance(allocation, BitAllocation)
    assert 0 < allocation.bits_used <= 400
    assert allocation.relative_error < 0.05


def test_apply_allocation_rejects_mismatched_width():
    allocation = allocate_bits(_projected(20, 6), 20, SMALL_CONFIG)

    with pytest.raises(ValueError, match="Expected shape"):
        apply_allocation(np.zeros((5, 7), dtype=np.float32), allocation)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"group_sizes": ()}, "group_sizes"),
        ({"group_sizes": (0, 4)}, "group_sizes"),
        ({"bit_widths": (0,)}, "bit_widths"),
        ({"bit_widths": (32,)}, "bit_widths"),
        ({"group_header_bits": -1}, "group_header_bits"),
        ({"budget_resolution_bits": 0}, "budget_resolution_bits"),
        ({"max_rows": 0}, "max_rows"),
        (
            {"group_sizes": tuple(range(1, 40)), "bit_widths": tuple(range(1, 9))},
            "Too many",
        ),
    ],
)
def test_invalid_config_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        allocate_bits(_projected(10, 4), 10, BitAllocationConfig(**kwargs))


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="bit_budget"):
        allocate_bits(_projected(10, 4), -1)
    with pytest.raises(ValueError, match="non-empty"):
        allocate_bits(np.zeros(5, dtype=np.float32), 10)
    with pytest.raises(ValueError, match="non-empty"):
        allocate_bits(np.zeros((0, 5), dtype=np.float32), 10)


def test_bit_budget_for_ratio():
    assert bit_budget_for_ratio(32768, 16) == 32768
    assert bit_budget_for_ratio(1000, 8, source_bits=32) == 4000
    with pytest.raises(ValueError, match="num_features"):
        bit_budget_for_ratio(0, 8)
    with pytest.raises(ValueError, match="compression_ratio"):
        bit_budget_for_ratio(100, 0)


def test_pca_to_allocation_end_to_end_reconstruction_error():
    """Error predicted in PCA space equals error after mapping back to features."""
    from kvflow.calibration.pca import (
        PCABasisIdentifier,
        PCAConfig,
        project_onto_basis,
    )

    rng = np.random.default_rng(11)
    mixing = rng.standard_normal((16, 16))
    features = (_projected(300, 16, seed=11) @ mixing + 3.0).astype(np.float32)
    basis = PCABasisIdentifier(PCAConfig(rank=16, n_iter=4)).fit(features, features).key

    projected = project_onto_basis(features, basis)
    allocation = allocate_bits(projected, 60, SMALL_CONFIG)
    restored = apply_allocation(projected, allocation) @ basis.Vt + basis.mean

    centered_energy = _energy(features - basis.mean)
    actual = _energy(features - restored) / centered_energy
    assert 0.0 < allocation.relative_error < 0.2
    assert actual == pytest.approx(allocation.relative_error, rel=1e-2)


def test_project_onto_basis_rejects_bad_input():
    from kvflow.calibration.pca import PCABasis, project_onto_basis

    basis = PCABasis(
        Vt=np.eye(4, dtype=np.float32),
        mean=np.zeros(4, dtype=np.float32),
        singular_values=np.ones(4),
        explained_variance_ratio=np.ones(4) / 4,
        rank=4,
        num_features=4,
    )
    with pytest.raises(ValueError, match="Expected shape"):
        project_onto_basis(np.zeros((3, 5), dtype=np.float32), basis)

    per_layer = PCABasis(**{**basis.__dict__, "per_layer": True})
    with pytest.raises(ValueError, match="shared"):
        project_onto_basis(np.zeros((3, 4), dtype=np.float32), per_layer)


def test_solving_several_budgets_at_once_matches_solving_each_alone():
    data = _projected(40, 12, seed=12)
    budgets = [0, 9, 30, 75]

    together = allocate_bits_for_budgets(data, budgets, SMALL_CONFIG)

    assert set(together) == set(budgets)
    for budget in budgets:
        alone = allocate_bits(data, budget, SMALL_CONFIG)
        assert together[budget].relative_error == pytest.approx(alone.relative_error)
        assert together[budget].bits_used <= budget


def test_empty_budget_list_is_rejected():
    with pytest.raises(ValueError, match="bit_budgets"):
        allocate_bits_for_budgets(_projected(10, 4), [])


def test_allocation_survives_a_json_roundtrip():
    import json

    allocation = allocate_bits(_projected(40, 12, seed=13), 60, SMALL_CONFIG)

    restored = BitAllocation.from_dict(json.loads(json.dumps(allocation.to_dict())))

    assert restored == allocation
