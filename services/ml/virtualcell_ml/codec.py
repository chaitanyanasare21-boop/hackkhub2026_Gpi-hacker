"""Binary bundle codec shared by ML artifacts and the API.

Wire format (little-endian):
    [uint32 header_len][JSON header (utf-8)][payload: float32 vectors, little-endian]

Every numeric vector travels as Float32Array; metadata travels as a small JSON header.
The codec is symmetric: ``pack_bundle`` / ``unpack_bundle`` round-trip exactly.
"""

from __future__ import annotations

import json
import struct
from typing import Any, Mapping, Sequence

import numpy as np

HEADER_LENGTH_STRUCT = struct.Struct("<I")
MAGIC_VERSION = 1


class CodecError(ValueError):
    """Raised on malformed bundles."""


def pack_bundle(header: Mapping[str, Any], arrays: Mapping[str, np.ndarray] | Sequence[np.ndarray]) -> bytes:
    """Pack a JSON header and named/unnamed float32 arrays into a single byte bundle.

    The header's ``vectors`` descriptors (name/label/dtype/length/offset) and
    ``payload_bytes`` are recomputed from ``arrays`` to guarantee consistency.
    """
    if isinstance(arrays, Mapping):
        items = list(arrays.items())
    else:
        # unnamed: locate names from header["vectors"] order
        names = [v["name"] for v in header.get("vectors", [])]
        items = list(zip(names, arrays))
        if len(items) != len(arrays):
            raise CodecError("header.vectors is missing names for unnamed arrays")

    out_header = dict(header)
    descriptors: list[dict[str, Any]] = []
    existing = {v["name"]: v for v in header.get("vectors", [])}
    chunks: list[bytes] = []
    offset_floats = 0
    for name, arr in items:
        a = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        if a.ndim != 1:
            raise CodecError(f"array {name} must be 1-D after flattening")
        prev = existing.get(name, {})
        desc: dict[str, Any] = {
            "name": name,
            "label": prev.get("label", "PREDICTED"),
            "dtype": "float32",
            "length": int(a.shape[0]),
            "offset": int(offset_floats),
            "description": prev.get("description", ""),
        }
        if "components" in prev:
            desc["components"] = int(prev["components"])
        descriptors.append(desc)
        chunks.append(a.tobytes())
        offset_floats += int(a.shape[0])

    payload = b"".join(chunks)
    out_header["vectors"] = descriptors
    out_header["payload_bytes"] = len(payload)
    out_header["header_version"] = MAGIC_VERSION
    header_bytes = json.dumps(out_header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return HEADER_LENGTH_STRUCT.pack(len(header_bytes)) + header_bytes + payload


def unpack_bundle(data: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Inverse of ``pack_bundle``. Returns ``(header, {name: float32 array})``."""
    if len(data) < HEADER_LENGTH_STRUCT.size:
        raise CodecError("bundle too short for header length prefix")
    (header_len,) = HEADER_LENGTH_STRUCT.unpack_from(data, 0)
    start = HEADER_LENGTH_STRUCT.size
    end = start + header_len
    if end > len(data):
        raise CodecError("header length exceeds bundle size")
    try:
        header = json.loads(data[start:end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:  # pragma: no cover - defensive
        raise CodecError(f"invalid JSON header: {exc}") from exc
    payload = data[end:]
    if len(payload) != int(header.get("payload_bytes", -1)):
        raise CodecError("payload size does not match header.payload_bytes")
    payload_view = np.frombuffer(payload, dtype="<f4") if payload else np.zeros(0, dtype="<f4")
    total_floats = int(payload_view.shape[0])
    arrays: dict[str, np.ndarray] = {}
    for desc in header.get("vectors", []):
        if desc.get("dtype") != "float32":
            raise CodecError(f"unsupported dtype {desc.get('dtype')!r}")
        off = int(desc["offset"])
        length = int(desc["length"])
        if off < 0 or length < 0 or off + length > total_floats:
            raise CodecError(f"vector {desc.get('name')} out of payload bounds")
        arrays[desc["name"]] = payload_view[off : off + length].copy()
    return header, arrays


def peek_header(data: bytes) -> dict[str, Any]:
    """Decode only the JSON header (used when vectors are not needed immediately)."""
    if len(data) < HEADER_LENGTH_STRUCT.size:
        raise CodecError("bundle too short")
    (header_len,) = HEADER_LENGTH_STRUCT.unpack_from(data, 0)
    start = HEADER_LENGTH_STRUCT.size
    end = start + header_len
    if end > len(data):
        raise CodecError("header length exceeds bundle size")
    return json.loads(data[start:end].decode("utf-8"))
