"""`SVE3` embedding records: write, read, validate.

A record is what the audio runtime produces and what a host engine consumes: one layer's
full four-stream residual bundle, as float32 rows, for a contiguous run of prompt positions.
See SVE3_CONTRACT.md for the format and the semantics an engine must implement.

    header: 5 x int32 little-endian = (magic, n_rows, inject_layer, flags, width)
    body:   n_rows x width float32, C order

The first 5 and last 2 rows are trained boundary soft tokens, so n_rows = audio_tokens + 7.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

SVE3_MAGIC = 0x33455653  # 'SVE3' little-endian
FLAG_1D_ROPE = 1         # bit 0: positions are linear 1-D RoPE (required)
FLAG_L0_ZERO = 2         # bit 1: the layer-0 embedding row for these positions is zero

HEADER_FIELDS = "<5i"
HEADER_BYTES = struct.calcsize(HEADER_FIELDS)  # 20

# Boundary soft tokens carried in the weight package: 5 before the audio, 2 after it.
SOFT_TOKEN_ROWS = (5, 2)


class SVE3Error(ValueError):
    """Raised when a record violates the format contract."""


def write_sve3(path, full_hc_tensor, *, inject_layer: int = 2, l0_zero: bool = True) -> int:
    """Write [n_rows, hc * n_embd] float32 rows as one SVE3 record. Returns n_rows."""
    arr = np.asarray(full_hc_tensor, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise SVE3Error(f"SVE3 expects 2D [n_rows, width] rows, got {arr.shape}")
    if not 1 <= int(inject_layer) <= 7:
        raise SVE3Error(f"SVE3 inject_layer must be 1..7, got {inject_layer}")
    if not np.isfinite(arr).all():
        raise SVE3Error("SVE3 tensor contains non-finite values")

    n_rows, width = int(arr.shape[0]), int(arr.shape[1])
    flags = FLAG_1D_ROPE | (FLAG_L0_ZERO if l0_zero else 0)
    data = np.ascontiguousarray(arr, dtype="<f4")
    header = struct.pack(HEADER_FIELDS, SVE3_MAGIC, n_rows, int(inject_layer), flags, width)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(data.tobytes(order="C"))
    os.replace(tmp, out)
    return n_rows


def read_header(path) -> dict:
    """Parse and structurally validate the 20-byte header."""
    with open(path, "rb") as f:
        blob = f.read(HEADER_BYTES)
    if len(blob) != HEADER_BYTES:
        raise SVE3Error(f"{path}: short header ({len(blob)} bytes)")
    magic, n_rows, inject_layer, flags, width = struct.unpack(HEADER_FIELDS, blob)
    if magic != SVE3_MAGIC:
        raise SVE3Error(f"{path}: bad magic 0x{magic:08x}, expected 0x{SVE3_MAGIC:08x} ('SVE3')")
    if n_rows < 1:
        raise SVE3Error(f"{path}: n_rows={n_rows}")
    if not 1 <= inject_layer <= 7:
        raise SVE3Error(f"{path}: inject_layer={inject_layer} outside 1..7")
    if not flags & FLAG_1D_ROPE:
        raise SVE3Error(f"{path}: flags={flags} missing the 1-D RoPE bit")
    if width < 1:
        raise SVE3Error(f"{path}: width={width}")
    return {
        "n_rows": n_rows,
        "inject_layer": inject_layer,
        "flags": flags,
        "l0_zero": bool(flags & FLAG_L0_ZERO),
        "width": width,
    }


def read_rows(path, *, header: dict | None = None, mmap: bool = True) -> np.ndarray:
    """Read the record body as [n_rows, width] float32."""
    head = header or read_header(path)
    rows = np.memmap(path, dtype="<f4", mode="r", offset=HEADER_BYTES,
                     shape=(head["n_rows"], head["width"])) if mmap else \
        np.fromfile(path, dtype="<f4", offset=HEADER_BYTES).reshape(head["n_rows"], head["width"])
    return np.asarray(rows)


def validate(path, *, expect_width: int | None = None, expect_layer: int | None = None,
             expect_rows: int | None = None) -> dict:
    """Full acceptance check: header, file size, finiteness, and the requested expectations.

    Returns the header plus the measured body statistics; raises SVE3Error on any violation.
    """
    head = read_header(path)
    size = os.path.getsize(path)
    want = HEADER_BYTES + head["n_rows"] * head["width"] * 4
    if size != want:
        raise SVE3Error(f"{path}: size {size} != {HEADER_BYTES} + {head['n_rows']}*{head['width']}*4 = {want}")
    if expect_width is not None and head["width"] != expect_width:
        raise SVE3Error(f"{path}: width={head['width']} != hc*n_embd={expect_width}")
    if expect_layer is not None and head["inject_layer"] != expect_layer:
        raise SVE3Error(f"{path}: inject_layer={head['inject_layer']} != {expect_layer}")
    if expect_rows is not None and head["n_rows"] != expect_rows:
        raise SVE3Error(f"{path}: n_rows={head['n_rows']} != {expect_rows}")

    rows = read_rows(path, header=head)
    if not np.isfinite(rows).all():
        raise SVE3Error(f"{path}: non-finite values in the body")
    head.update({
        "path": str(path),
        "bytes": size,
        "audio_tokens": head["n_rows"] - sum(SOFT_TOKEN_ROWS),
        "row_norm_median": float(np.median(np.linalg.norm(rows, axis=1))),
    })
    return head


def whole_clip_cosine(a, b) -> float:
    """Cosine between two records flattened to one vector (the number we publish)."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise SVE3Error(f"shape mismatch {x.shape} vs {y.shape}")
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def boundary_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The trained soft-token rows: (first 5, last 2). Clip-independent for one weight package."""
    left, right = SOFT_TOKEN_ROWS
    if rows.shape[0] < left + right + 1:
        raise SVE3Error(f"record has {rows.shape[0]} rows, too short to contain the boundary tokens")
    return rows[:left], rows[-right:]
