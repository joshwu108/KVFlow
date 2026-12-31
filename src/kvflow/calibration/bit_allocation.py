"""Bit allocation across principal components under a fixed storage budget.

Given calibration data already projected onto a PCA basis, this module decides
how many bits each principal component is stored with. Components are split
into contiguous groups; every group shares one quantizer (offset and step) and
one bit width, and pays a fixed header for those shared parameters. Components
left out of every group are dropped, i.e. stored with zero bits.

The split is chosen by dynamic programming so that the squared reconstruction
error on the calibration sample is minimal among all allocations that fit the
budget. Because the PCA basis is orthonormal, error measured in the projected
space equals error in the original key/value space.

The budget is expressed in bits per token: the storage one row of projected
data may occupy, group headers included.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from kvflow.codecs.uniform import (
    GROUP_HEADER_BITS,
    MAX_BITS,
    MIN_BITS,
    dequantize,
    quantization_error,
    quantize,
)

DEFAULT_GROUP_SIZES = (1, 16, 64, 256, 1024)
DEFAULT_BIT_WIDTHS = (2, 4, 8)
DEFAULT_MAX_ROWS = 4096
DEFAULT_SOURCE_BITS = 16
# Decisions are stored one byte per DP state; 0 is reserved for "drop component".
_MAX_CANDIDATES = np.iinfo(np.uint8).max
_DROP = 0


@dataclass(frozen=True)
class BitAllocationConfig:
    """Search space and cost model for bit allocation."""

    group_sizes: tuple[int, ...] = DEFAULT_GROUP_SIZES
    bit_widths: tuple[int, ...] = DEFAULT_BIT_WIDTHS
    group_header_bits: int = GROUP_HEADER_BITS
    # Budget granularity. Group costs are rounded up to a multiple of this, so
    # the budget is never exceeded; larger values shrink the DP tables at the
    # price of a slightly conservative allocation.
    budget_resolution_bits: int = 1
    # Rows used to estimate quantization error. None uses every row.
    max_rows: int | None = DEFAULT_MAX_ROWS
    seed: int = 0


@dataclass(frozen=True)
class QuantGroup:
    """A run of consecutive principal components sharing one quantizer."""

    start: int
    size: int
    bits: int


@dataclass(frozen=True)
class BitAllocation:
    """Result of bit allocation for one projected tensor (keys or values)."""

    groups: tuple[QuantGroup, ...]  # ascending by start; dropped components omitted
    num_components: int
    bit_budget: int
    bits_used: int  # payload plus group headers, per token
    relative_error: float  # squared error / total energy on the calibration sample

    def bits_per_component(self) -> np.ndarray:
        """Bit width of every component; 0 marks a dropped component."""
        bits = np.zeros(self.num_components, dtype=np.int64)
        for group in self.groups:
            bits[group.start : group.start + group.size] = group.bits
        return bits

    @property
    def effective_rank(self) -> int:
        """Number of leading components that must be kept to decode this allocation."""
        if not self.groups:
            return 0
        last = self.groups[-1]
        return last.start + last.size

    def to_dict(self) -> dict:
        """JSON-serialisable form; inverse of :meth:`from_dict`."""
        return {
            "groups": [[g.start, g.size, g.bits] for g in self.groups],
            "num_components": self.num_components,
            "bit_budget": self.bit_budget,
            "bits_used": self.bits_used,
            "relative_error": self.relative_error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BitAllocation:
        return cls(
            groups=tuple(QuantGroup(*group) for group in data["groups"]),
            num_components=int(data["num_components"]),
            bit_budget=int(data["bit_budget"]),
            bits_used=int(data["bits_used"]),
            relative_error=float(data["relative_error"]),
        )


@dataclass(frozen=True)
class _Candidate:
    """One way to end a prefix of components: a group of `size` at `bits` bits."""

    size: int
    bits: int
    cost_bits: int
    cost_units: int


def bit_budget_for_ratio(
    num_features: int,
    compression_ratio: float,
    source_bits: int = DEFAULT_SOURCE_BITS,
) -> int:
    """Per-token bit budget that compresses ``num_features`` values by the given ratio.

    ``num_features`` is the width of the uncompressed tensor (before PCA
    truncation) and ``source_bits`` the precision it is normally stored at.
    """
    if num_features <= 0:
        raise ValueError(f"num_features must be positive, got {num_features}")
    if compression_ratio <= 0:
        raise ValueError(f"compression_ratio must be positive, got {compression_ratio}")
    return int(num_features * source_bits / compression_ratio)


def allocate_bits(
    projected: np.ndarray,
    bit_budget: int,
    config: BitAllocationConfig | None = None,
) -> BitAllocation:
    """Find the error-minimising bit allocation that fits ``bit_budget``.

    Parameters
    ----------
    projected:
        Calibration data in PCA coordinates, shape ``(num_tokens,
        num_components)``, with components ordered by decreasing variance.
    bit_budget:
        Maximum storage per token, in bits, including group headers.

    Runtime is dominated by simulating the quantizer for every group size at
    every component offset: roughly ``rows * num_components * sum(group_sizes)
    * len(bit_widths)`` element operations. Memory is one byte per
    ``(component, budget unit)`` state.
    """
    return allocate_bits_for_budgets(projected, [bit_budget], config)[bit_budget]


def allocate_bits_for_budgets(
    projected: np.ndarray,
    bit_budgets: Sequence[int],
    config: BitAllocationConfig | None = None,
) -> dict[int, BitAllocation]:
    """Optimal allocations for several budgets at the cost of solving one.

    The DP table for the largest budget already contains the optimum for every
    smaller one, so quantizer simulation and the table fill happen once and
    each budget only needs its own backtrack.
    """
    config = config or BitAllocationConfig()
    if not bit_budgets:
        raise ValueError("bit_budgets must not be empty.")
    _validate(projected, min(bit_budgets), config)

    # pick the rows to estimate error on
    sample = _subsample_rows(np.asarray(projected, dtype=np.float32), config)
    num_components = sample.shape[1]
    max_units = max(bit_budgets) // config.budget_resolution_bits
    candidates = _build_candidates(config, num_components, max_units)

    component_energy = np.sum(sample.astype(np.float64) ** 2, axis=0)
    total_energy = float(component_energy.sum())
    error_deltas = _group_error_deltas(sample, component_energy, candidates)
    decisions, best_deltas = _solve(error_deltas, candidates, max_units)

    allocations = {}
    for bit_budget in bit_budgets:
        budget_units = bit_budget // config.budget_resolution_bits
        groups = _backtrack(decisions, candidates, num_components, budget_units)
        remaining_error = max(total_energy + float(best_deltas[budget_units]), 0.0)
        allocations[bit_budget] = BitAllocation(
            groups=groups,
            num_components=num_components,
            bit_budget=bit_budget,
            bits_used=sum(g.size * g.bits + config.group_header_bits for g in groups),
            relative_error=remaining_error / total_energy if total_energy > 0 else 0.0,
        )
    return allocations


def apply_allocation(projected: np.ndarray, allocation: BitAllocation) -> np.ndarray:
    """Quantize and reconstruct ``projected`` exactly as ``allocation`` prescribes.

    Dropped components come back as zeros. The result is what a decoder would
    hand to the inverse PCA projection.
    """
    projected = np.asarray(projected, dtype=np.float32)
    if projected.ndim != 2 or projected.shape[1] != allocation.num_components:
        raise ValueError(
            f"Expected shape (num_tokens, {allocation.num_components}), "
            f"got {projected.shape}"
        )
    reconstructed = np.zeros_like(projected)
    for group in allocation.groups:
        columns = slice(group.start, group.start + group.size)
        reconstructed[:, columns] = dequantize(
            quantize(projected[:, columns], group.bits)
        )
    return reconstructed


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #
def _validate(
    projected: np.ndarray, bit_budget: int, config: BitAllocationConfig
) -> None:
    if np.ndim(projected) != 2 or 0 in np.shape(projected):
        raise ValueError(
            "projected must be a non-empty (num_tokens, num_components) matrix, "
            f"got shape {np.shape(projected)}"
        )
    if bit_budget < 0:
        raise ValueError(f"bit_budget must be >= 0, got {bit_budget}")
    if not config.group_sizes or min(config.group_sizes) < 1:
        raise ValueError(f"group_sizes must be positive, got {config.group_sizes}")
    if not config.bit_widths or not all(
        MIN_BITS <= bits <= MAX_BITS for bits in config.bit_widths
    ):
        raise ValueError(
            f"bit_widths must lie in [{MIN_BITS}, {MAX_BITS}], "
            f"got {config.bit_widths}"
        )
    if config.group_header_bits < 0:
        raise ValueError("group_header_bits must be >= 0")
    if config.budget_resolution_bits < 1:
        raise ValueError("budget_resolution_bits must be >= 1")
    if config.max_rows is not None and config.max_rows < 1:
        raise ValueError("max_rows must be >= 1 or None")
    if len(config.group_sizes) * len(config.bit_widths) > _MAX_CANDIDATES:
        raise ValueError(
            "Too many (group size, bit width) combinations: at most "
            f"{_MAX_CANDIDATES} are supported."
        )


def _subsample_rows(projected: np.ndarray, config: BitAllocationConfig) -> np.ndarray:
    if config.max_rows is None or projected.shape[0] <= config.max_rows:
        return projected
    rng = np.random.default_rng(config.seed)
    rows = rng.choice(projected.shape[0], size=config.max_rows, replace=False)
    return projected[np.sort(rows)]


def _build_candidates(
    config: BitAllocationConfig, num_components: int, budget_units: int
) -> tuple[_Candidate, ...]:
    """Enumerate group shapes that could appear in a feasible allocation."""
    candidates = []
    for size in sorted(set(config.group_sizes)):
        for bits in sorted(set(config.bit_widths)):
            cost_bits = size * bits + config.group_header_bits
            cost_units = math.ceil(cost_bits / config.budget_resolution_bits)
            if size <= num_components and cost_units <= budget_units:
                candidates.append(_Candidate(size, bits, cost_bits, cost_units))
    return tuple(candidates)


def _group_error_deltas(
    sample: np.ndarray,
    component_energy: np.ndarray,
    candidates: tuple[_Candidate, ...],
) -> np.ndarray:
    """Change in squared error from quantizing a group instead of dropping it.

    Entry ``[c, end]`` covers candidate ``c`` applied to components
    ``[end - size, end)``. Values are normally negative (quantizing beats
    dropping); positions where the group does not fit are ``+inf``.
    """
    num_components = sample.shape[1]
    energy_prefix = np.concatenate([[0.0], np.cumsum(component_energy)])
    deltas = np.full((len(candidates), num_components + 1), np.inf)

    # construct the cost table for error change for every group at every position
    for size in sorted({c.size for c in candidates}):
        same_size = [(i, c) for i, c in enumerate(candidates) if c.size == size]
        for end in range(size, num_components + 1):
            block = sample[:, end - size : end]
            dropped_error = energy_prefix[end] - energy_prefix[end - size]
            for index, candidate in same_size:
                deltas[index, end] = (
                    quantization_error(block, candidate.bits) - dropped_error
                )
    return deltas


def _solve(
    error_deltas: np.ndarray,
    candidates: tuple[_Candidate, ...],
    budget_units: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the DP; return the decision table and the best error delta per budget.

    State ``(i, b)`` is the lowest error delta reachable using only the first
    ``i`` components and at most ``b`` budget units. It is reached either by
    dropping component ``i - 1`` or by ending a candidate group there.
    ``decisions[i, b]`` records which: ``_DROP`` or ``candidate index + 1``.

    A state only ever looks back ``max group size`` components, so error rows
    are kept in a ring buffer rather than a full table.
    """
    num_components = error_deltas.shape[1] - 1
    decisions = np.zeros((num_components + 1, budget_units + 1), dtype=np.uint8)
    ring_size = max((c.size for c in candidates), default=1) + 1
    ring = np.zeros((ring_size, budget_units + 1))  # stores the best delta rows

    # build the table indexed by (i, b)
    # finds best total delta over first i components using at most b budget units
    for end in range(1, num_components + 1):
        row = ring[(end - 1) % ring_size].copy()
        for index, candidate in enumerate(candidates):
            if candidate.size > end:
                continue
            cost = candidate.cost_units
            previous = ring[(end - candidate.size) % ring_size]
            proposal = previous[: budget_units + 1 - cost] + error_deltas[index, end]
            improved = proposal < row[cost:]
            row[cost:][improved] = proposal[improved]
            decisions[end, cost:][improved] = index + 1
        ring[end % ring_size] = row

    return decisions, ring[num_components % ring_size].copy()


def _backtrack(
    decisions: np.ndarray,
    candidates: tuple[_Candidate, ...],
    num_components: int,
    budget_units: int,
) -> tuple[QuantGroup, ...]:
    """Walk the decision table from the final state back to the first component."""
    groups = []
    end, budget = num_components, budget_units
    while end > 0:
        decision = int(decisions[end, budget])
        if decision == _DROP:
            end -= 1
            continue
        candidate = candidates[decision - 1]
        end -= candidate.size
        budget -= candidate.cost_units
        groups.append(QuantGroup(start=end, size=candidate.size, bits=candidate.bits))
    return tuple(reversed(groups))
