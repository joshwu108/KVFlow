"""Encode/decode for compressed KV representations.

Submodules:

* ``uniform`` - the per-token group quantizer (re-exported here)
* ``transform`` - project / quantize / entropy-code codec for feature matrices
* ``kv_cache`` - compression of a model's KV cache built on ``transform``

``transform`` and ``kv_cache`` depend on calibration results and are imported
by their full path to keep this package importable from calibration code.
"""

from kvflow.codecs.uniform import (
    GROUP_HEADER_BITS,
    QuantizedGroup,
    dequantize,
    quantization_error,
    quantize,
)

__all__ = [
    "GROUP_HEADER_BITS",
    "QuantizedGroup",
    "dequantize",
    "quantization_error",
    "quantize",
]
