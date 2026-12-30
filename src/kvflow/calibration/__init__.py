"""KV-cache compression calibration routines.

Dataset sampling, KV-cache extraction, PCA basis fitting, and bit allocation.
"""

from kvflow.calibration.bit_allocation import (
    BitAllocation,
    BitAllocationConfig,
    QuantGroup,
    allocate_bits,
    apply_allocation,
    bit_budget_for_ratio,
)
from kvflow.calibration.datasets import (
    CalibrationConfig,
    CalibrationDataset,
    CalibrationDoc,
    build_calibration_config,
)
from kvflow.calibration.kv_extractor import (
    ExtractedKVCaches,
    KVCacheConfig,
    KVCacheExtractor,
    LayerKVCache,
)
from kvflow.calibration.pca import (
    PCABasis,
    PCABasisIdentifier,
    PCAConfig,
    PCAFitResult,
    project_onto_basis,
)

__all__ = [
    "BitAllocation",
    "BitAllocationConfig",
    "CalibrationConfig",
    "CalibrationDataset",
    "CalibrationDoc",
    "ExtractedKVCaches",
    "KVCacheConfig",
    "KVCacheExtractor",
    "LayerKVCache",
    "PCABasis",
    "PCABasisIdentifier",
    "PCAConfig",
    "PCAFitResult",
    "QuantGroup",
    "allocate_bits",
    "apply_allocation",
    "bit_budget_for_ratio",
    "build_calibration_config",
    "project_onto_basis",
]
