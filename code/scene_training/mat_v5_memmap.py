"""Read uncompressed numeric MATLAB v5 arrays without loading whole files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np


MI_MATRIX = 14
MI_COMPRESSED = 15
DTYPES = {
    1: "i1",
    2: "u1",
    3: "i2",
    4: "u2",
    5: "i4",
    6: "u4",
    7: "f4",
    9: "f8",
    12: "i8",
    13: "u8",
}


@dataclass(frozen=True)
class Tag:
    data_type: int
    size: int
    data_offset: int
    next_offset: int


def _tag(handle, endian: str) -> Tag | None:
    offset = handle.tell()
    raw = handle.read(8)
    if len(raw) < 8:
        return None
    first, second = struct.unpack(endian + "II", raw)
    small_size = first >> 16
    if small_size:
        return Tag(
            data_type=first & 0xFFFF,
            size=small_size,
            data_offset=offset + 4,
            next_offset=offset + 8,
        )
    padded = (second + 7) // 8 * 8
    return Tag(
        data_type=first,
        size=second,
        data_offset=offset + 8,
        next_offset=offset + 8 + padded,
    )


def _payload(handle, tag: Tag) -> bytes:
    handle.seek(tag.data_offset)
    return handle.read(tag.size)


def _matrix_info(handle, matrix: Tag, endian: str) -> dict[str, object]:
    cursor = matrix.data_offset
    end = matrix.data_offset + matrix.size
    dimensions: tuple[int, ...] = ()
    name = ""
    real: Tag | None = None
    element = 0
    while cursor < end:
        handle.seek(cursor)
        tag = _tag(handle, endian)
        if tag is None:
            break
        if element == 1:  # dimensions follow array flags
            payload = _payload(handle, tag)
            dimensions = struct.unpack(
                endian + "i" * (len(payload) // 4), payload
            )
        elif element == 2:  # array name
            name = _payload(handle, tag).decode("utf-8", errors="replace")
        elif element == 3:  # real numeric payload
            real = tag
            break
        element += 1
        cursor = tag.next_offset
    return {"name": name, "shape": dimensions, "real": real}


def open_numeric_array(path: Path, variable: str) -> np.memmap:
    """Open one real numeric variable from an uncompressed MATLAB v5 file."""
    path = Path(path)
    with path.open("rb") as handle:
        header = handle.read(128)
        if len(header) != 128:
            raise ValueError(f"not a MATLAB v5 file: {path}")
        indicator = header[126:128]
        endian = "<" if indicator == b"IM" else ">" if indicator == b"MI" else ""
        if not endian:
            raise ValueError(f"unknown MATLAB endian marker {indicator!r}: {path}")
        while True:
            tag = _tag(handle, endian)
            if tag is None:
                break
            if tag.data_type == MI_COMPRESSED:
                raise ValueError(
                    f"compressed MATLAB variable cannot be memory-mapped: {path}"
                )
            if tag.data_type == MI_MATRIX:
                info = _matrix_info(handle, tag, endian)
                if info["name"] == variable:
                    real = info["real"]
                    if not isinstance(real, Tag) or real.data_type not in DTYPES:
                        raise ValueError(f"unsupported numeric payload for {variable}")
                    dtype = np.dtype(endian + DTYPES[real.data_type])
                    return np.memmap(
                        path,
                        dtype=dtype,
                        mode="r",
                        offset=real.data_offset,
                        shape=tuple(int(value) for value in info["shape"]),
                        order="F",
                    )
            handle.seek(tag.next_offset)
    raise KeyError(f"variable {variable!r} not found in {path}")
