"""Transform codec for KV-cache feature matrices.

Encoding runs three stages:

1. **Project** - centre the features and project them onto a PCA basis, which
   concentrates energy in the leading components.
2. **Quantize** - store each group of components at the bit width chosen by
   bit allocation; components outside every group are dropped.
3. **Entropy-code** - pack the quantized groups into one byte string and
   compress it losslessly with DEFLATE.

Decoding reverses the stages. Stages 1 and 2 are lossy; stage 3 is not.

Blob layout: a fixed header (magic, version, token count, payload length)
followed by the DEFLATE stream. The uncompressed payload holds, for each group
in order: per-token shifts, per-token scales, then bit-packed codes.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from kvflow.calibration.bit_allocation import BitAllocation
from kvflow.calibration.pca import PCABasis
from kvflow.codecs.uniform import (
    HEADER_DTYPE,
    QuantizedGroup,
    dequantize,
    quantize,
)

MAGIC = b"KVTC"
FORMAT_VERSION = 1
DEFAULT_DEFLATE_LEVEL = 6
_HEADER = struct.Struct("<4sBIQ")  # magic, version, num_tokens, payload bytes
_BITS_PER_BYTE = 8
_HEADER_ITEM_BYTES = np.dtype(HEADER_DTYPE).itemsize


@dataclass(frozen=True)
class BlobInfo:
    """Sizes recorded in an encoded blob."""

    num_tokens: int
    payload_bytes: int  # quantized size, before entropy coding
    stored_bytes: int  # full blob size, header included


@dataclass(frozen=True)
class TransformCodec:
    """Encoder/decoder for one tensor kind (keys or values)."""

    mean: np.ndarray  # (num_features,)
    components: np.ndarray  # (rank, num_features), orthonormal rows
    allocation: BitAllocation
    deflate_level: int = DEFAULT_DEFLATE_LEVEL

    @classmethod
    def from_basis(
        cls,
        basis: PCABasis,
        allocation: BitAllocation,
        deflate_level: int = DEFAULT_DEFLATE_LEVEL,
    ) -> TransformCodec:
        """Build a codec, keeping only the components the allocation stores."""
        if basis.per_layer:
            raise ValueError("TransformCodec requires a basis shared by all layers.")
        if allocation.num_components > basis.rank:
            raise ValueError(
                f"Allocation covers {allocation.num_components} components but "
                f"the basis only has {basis.rank}"
            )
        rank = allocation.effective_rank
        return cls(
            mean=np.asarray(basis.mean, dtype=np.float32),
            components=np.ascontiguousarray(basis.Vt[:rank], dtype=np.float32),
            allocation=allocation,
            deflate_level=deflate_level,
        )

    @property
    def num_features(self) -> int:
        return int(self.mean.shape[0])

    @property
    def rank(self) -> int:
        return int(self.components.shape[0])

    # ------------------------------------------------------------------ #
    # Full pipeline
    # ------------------------------------------------------------------ #
    def encode(self, features: np.ndarray) -> bytes:
        """Compress ``(num_tokens, num_features)`` features into a byte string."""
        # project features onto PCA basis then pack/quantize latents and write out as bytes
        payload = self.pack(self.project(features))
        body = zlib.compress(payload, self.deflate_level) # lossless compression
        header = _HEADER.pack(MAGIC, FORMAT_VERSION, features.shape[0], len(payload))
        return header + body # return token count so decode can cut bytes back up

    def decode(self, blob: bytes) -> np.ndarray:
        """Reconstruct float32 features from a blob produced by :meth:`encode`."""
        info = inspect_blob(blob) # get header info
        payload = zlib.decompress(blob[_HEADER.size :])
        if len(payload) != info.payload_bytes:
            raise ValueError(
                f"Corrupt blob: expected {info.payload_bytes} payload bytes, "
                f"got {len(payload)}"
            )
        return self.reconstruct(self.unpack(payload, info.num_tokens))

    # ------------------------------------------------------------------ #
    # Stages, exposed individually so each can be measured
    # ------------------------------------------------------------------ #
    def project(self, features: np.ndarray) -> np.ndarray:
        """Features -> PCA coordinates, shape ``(num_tokens, rank)``."""
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != self.num_features:
            raise ValueError(
                f"Expected shape (num_tokens, {self.num_features}), "
                f"got {features.shape}"
            )
        # pca projection
        return (features - self.mean) @ self.components.T

    def reconstruct(self, projected: np.ndarray) -> np.ndarray:
        """PCA coordinates -> features, shape ``(num_tokens, num_features)``."""
        return projected @ self.components + self.mean

    def pack(self, projected: np.ndarray) -> bytes:
        """Quantize PCA coordinates and serialise them (not yet entropy-coded)."""
        sections: list[bytes] = []
        for group in self.allocation.groups:
            columns = slice(group.start, group.start + group.size)
            quantized = quantize(projected[:, columns], group.bits)
            sections.append(quantized.shift.tobytes())
            sections.append(quantized.scale.tobytes())
            sections.append(pack_codes(quantized.codes, group.bits))
        return b"".join(sections)

    def unpack(self, payload: bytes, num_tokens: int) -> np.ndarray:
        """Inverse of :meth:`pack`; dropped components come back as zeros."""
        projected = np.zeros((num_tokens, self.rank), dtype=np.float32)
        header_bytes = num_tokens * _HEADER_ITEM_BYTES
        offset = 0
        for group in self.allocation.groups:
            # read 868 shifts
            shift = np.frombuffer(payload, HEADER_DTYPE, num_tokens, offset)
            offset += header_bytes
            # read 868 scales
            scale = np.frombuffer(payload, HEADER_DTYPE, num_tokens, offset)
            offset += header_bytes
            num_codes = num_tokens * group.size
            code_bytes = packed_size(num_codes, group.bits)
            codes = unpack_codes(
                payload[offset : offset + code_bytes], num_codes, group.bits
            ).reshape(num_tokens, group.size)
            offset += code_bytes
            projected[:, group.start : group.start + group.size] = dequantize(
                QuantizedGroup(codes=codes, shift=shift, scale=scale, bits=group.bits)
            )
        if offset != len(payload):
            raise ValueError(
                f"Payload has {len(payload)} bytes but the allocation describes {offset}"
            )
        return projected


def inspect_blob(blob: bytes) -> BlobInfo:
    """Read the header of an encoded blob without decoding it."""
    if len(blob) < _HEADER.size:
        raise ValueError("Blob is shorter than its header.")
    magic, version, num_tokens, payload_bytes = _HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError(f"Not a transform-codec blob (magic {magic!r}).")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported blob format version {version}.")
    return BlobInfo(
        num_tokens=num_tokens, payload_bytes=payload_bytes, stored_bytes=len(blob)
    )


def packed_size(num_codes: int, bits: int) -> int:
    """Bytes needed to store ``num_codes`` codes of ``bits`` bits each."""
    return (num_codes * bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE


def pack_codes(codes: np.ndarray, bits: int) -> bytes:
    """Pack unsigned integer codes densely, ``bits`` bits per code."""
    flat = np.ascontiguousarray(codes).reshape(-1)
    if bits == _BITS_PER_BYTE and flat.dtype == np.uint8:
        return flat.tobytes()
    width = flat.dtype.itemsize * _BITS_PER_BYTE
    big_endian = flat.astype(flat.dtype.newbyteorder(">"), copy=False)
    all_bits = np.unpackbits(
        big_endian.view(np.uint8).reshape(-1, flat.dtype.itemsize), axis=1
    )
    return np.packbits(all_bits[:, width - bits :]).tobytes()


def unpack_codes(data: bytes, num_codes: int, bits: int) -> np.ndarray:
    """Inverse of :func:`pack_codes`; returns a flat array of ``num_codes`` codes."""
    dtype = np.dtype(np.uint8 if bits <= _BITS_PER_BYTE else np.uint16)
    if bits == _BITS_PER_BYTE:
        return np.frombuffer(data, np.uint8, num_codes)
    width = dtype.itemsize * _BITS_PER_BYTE
    code_bits = np.unpackbits(np.frombuffer(data, np.uint8))[: num_codes * bits]
    padded = np.zeros((num_codes, width), dtype=np.uint8)
    padded[:, width - bits :] = code_bits.reshape(num_codes, bits)
    return (
        np.packbits(padded, axis=1)
        .view(dtype.newbyteorder(">"))
        .reshape(-1)
        .astype(dtype)
    )
