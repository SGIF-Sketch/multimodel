"""Fetch and reduce the synchronized PhysioNet EEG/eye recordings.

Only p01--p24 have eye tracking sampled synchronously with EEG at 250 Hz.  The
script range-downloads those ZIP members, validates their CRC, and retains only
the timestamp, four portable EEG channels, two coarse gaze-direction channels,
and event-marker row.  Pupil diameter and fNIRS are deliberately discarded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
from pathlib import Path
import shutil
import struct
import subprocess
import time
import zipfile
import zlib

import numpy as np
import requests


ZIP_URL = (
    "https://physionet.org/content/"
    "neuro-stress-resilience-hci/get-zip/1.0.0/"
)
ZIP_SIZE = 4_979_989_467
SUBJECTS = tuple(f"p{index:02d}" for index in range(1, 25) if index not in {14, 23})
# One-based rows in the source CSV. AF3/AF4/P7/P8 are the closest available
# four-channel aggregate to the local Fp1/Fp2/TP9/TP10 Ganglion montage.
SOURCE_ROWS = {
    1: "timestamp",
    34: "eeg_af3",
    35: "eeg_af4",
    56: "eeg_p7",
    60: "eeg_p8",
    68: "gaze_right_x",
    69: "gaze_right_y",
    74: "event",
}


class HTTPRangeReader(io.RawIOBase):
    """Small seekable reader used only to inspect the remote ZIP directory."""

    def __init__(self, url: str, size: int) -> None:
        self.url = url
        self.size = size
        self.position = 0
        self.session = requests.Session()
        self.cache_start = -1
        self.cache = b""

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        elif whence == io.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        return self.position

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = self.size - self.position
        if size <= 0:
            return b""
        end = min(self.size, self.position + size)
        cache_end = self.cache_start + len(self.cache)
        if not (self.cache_start <= self.position and end <= cache_end):
            start = max(
                0,
                self.position - 1024 * 1024
                if self.position > self.size - 2 * 1024 * 1024
                else self.position,
            )
            request_end = min(
                self.size - 1, max(end - 1, start + 4 * 1024 * 1024 - 1)
            )
            response = self.session.get(
                self.url,
                headers={"Range": f"bytes={start}-{request_end}"},
                timeout=180,
            )
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError(f"range request returned HTTP {response.status_code}")
            self.cache_start = start
            self.cache = response.content
        lower = self.position - self.cache_start
        upper = end - self.cache_start
        result = self.cache[lower:upper]
        self.position += len(result)
        return result


def synchronized_members() -> dict[str, zipfile.ZipInfo]:
    reader = HTTPRangeReader(ZIP_URL, ZIP_SIZE)
    with zipfile.ZipFile(reader) as archive:
        found = {}
        for info in archive.infolist():
            subject = Path(info.filename).stem
            if (
                subject in SUBJECTS
                and info.filename.endswith(f"/{subject}/{subject}.csv")
                and "EEGfNIRSeye_" in info.filename
            ):
                found[subject] = info
    missing = sorted(set(SUBJECTS) - set(found))
    if missing:
        raise RuntimeError(f"synchronized ZIP members missing: {', '.join(missing)}")
    return found


def _member_data_start(info: zipfile.ZipInfo) -> int:
    response = requests.get(
        ZIP_URL,
        headers={"Range": f"bytes={info.header_offset}-{info.header_offset + 29}"},
        timeout=120,
    )
    response.raise_for_status()
    header = response.content
    if len(header) != 30:
        raise RuntimeError(f"short local header for {info.filename}")
    fields = struct.unpack("<IHHHHHIIIHH", header)
    if fields[0] != 0x04034B50:
        raise RuntimeError(f"bad local header signature for {info.filename}")
    filename_length, extra_length = fields[-2:]
    return info.header_offset + 30 + filename_length + extra_length


def _download_compressed_member(
    info: zipfile.ZipInfo, destination: Path, data_start: int
) -> Path:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required for resumable PhysioNet member downloads")
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = int(info.compress_size)
    for attempt in range(30):
        current = destination.stat().st_size if destination.exists() else 0
        if current == expected:
            return destination
        if current > expected:
            destination.unlink()
            current = 0
        range_start = data_start + current
        range_end = data_start + expected - 1
        remaining = expected - current
        with destination.open("ab") as output:
            result = subprocess.run(
                [
                    curl,
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "5",
                    "--retry-all-errors",
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "60",
                    "--max-time",
                    "900",
                    "--max-filesize",
                    str(remaining),
                    "--range",
                    f"{range_start}-{range_end}",
                    ZIP_URL,
                ],
                stdout=output,
                stderr=subprocess.PIPE,
                check=False,
            )
        if result.returncode == 0 and destination.stat().st_size == expected:
            return destination
        print(
            f"{Path(info.filename).stem}: range retry {attempt + 1}/30 "
            f"({destination.stat().st_size if destination.exists() else 0}/{expected})",
            flush=True,
        )
        time.sleep(min(10, attempt + 1))
    raise RuntimeError(f"compressed member did not complete: {info.filename}")


def _parse_numeric_row(raw: bytes) -> np.ndarray:
    raw = raw.rstrip(b"\r")
    delimiter = "," if raw.count(b",") >= raw.count(b";") else ";"
    values = np.fromstring(raw.decode("ascii"), sep=delimiter, dtype=np.float64)
    if not len(values):
        raise RuntimeError("numeric row parsed as empty")
    return values


def _reduce_member(
    info: zipfile.ZipInfo, compressed: Path, destination: Path
) -> Path:
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise RuntimeError(f"unsupported ZIP compression type: {info.compress_type}")
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
    buffer = b""
    line_number = 0
    selected: dict[str, np.ndarray] = {}
    crc = 0
    uncompressed_size = 0

    def consume(chunk: bytes, final: bool = False) -> None:
        nonlocal buffer, line_number
        buffer += chunk
        parts = buffer.split(b"\n")
        buffer = parts.pop()
        if final and buffer:
            parts.append(buffer)
            buffer = b""
        for line in parts:
            line_number += 1
            key = SOURCE_ROWS.get(line_number)
            if key:
                selected[key] = _parse_numeric_row(line)

    with compressed.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            raw = decompressor.decompress(chunk)
            crc = zlib.crc32(raw, crc)
            uncompressed_size += len(raw)
            consume(raw)
    raw = decompressor.flush()
    crc = zlib.crc32(raw, crc)
    uncompressed_size += len(raw)
    consume(raw, final=True)
    if (crc & 0xFFFFFFFF) != info.CRC:
        raise RuntimeError(f"CRC mismatch for {info.filename}")
    if uncompressed_size != info.file_size:
        raise RuntimeError(
            f"size mismatch for {info.filename}: {uncompressed_size}/{info.file_size}"
        )
    missing = sorted(set(SOURCE_ROWS.values()) - set(selected))
    if missing:
        raise RuntimeError(f"selected rows missing from {info.filename}: {missing}")
    lengths = {key: len(value) for key, value in selected.items()}
    sample_lengths = {value for key, value in lengths.items() if key != "event"}
    if len(sample_lengths) != 1:
        raise RuntimeError(f"synchronized row length mismatch: {lengths}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **selected)
    temporary.replace(destination)
    return destination


def prepare_subject(
    subject: str,
    info: zipfile.ZipInfo,
    compressed_root: Path,
    output_root: Path,
    keep_compressed: bool,
) -> Path:
    destination = output_root / f"{subject}.npz"
    if destination.exists() and destination.stat().st_size:
        try:
            with np.load(destination) as values:
                if set(SOURCE_ROWS.values()).issubset(values.files):
                    return destination
        except (OSError, ValueError, zipfile.BadZipFile):
            destination.unlink(missing_ok=True)
    start = _member_data_start(info)
    compressed = _download_compressed_member(
        info, compressed_root / f"{subject}.deflate.part", start
    )
    result = _reduce_member(info, compressed, destination)
    if not keep_compressed:
        compressed.unlink(missing_ok=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--compressed-root",
        type=Path,
        default=Path("data/public_scene_training/downloads/physionet_members"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/public_scene_training/extracted/physionet_three_device"),
    )
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument(
        "--subject",
        action="append",
        choices=SUBJECTS,
        default=[],
        help="prepare only the selected synchronized subject(s)",
    )
    parser.add_argument("--keep-compressed", action="store_true")
    args = parser.parse_args()
    members = synchronized_members()
    if args.subject:
        members = {subject: members[subject] for subject in args.subject}
    with ThreadPoolExecutor(max_workers=min(args.workers, len(members))) as pool:
        futures = {
            pool.submit(
                prepare_subject,
                subject,
                info,
                args.compressed_root,
                args.output_root,
                args.keep_compressed,
            ): subject
            for subject, info in members.items()
        }
        for number, future in enumerate(as_completed(futures), 1):
            subject = futures[future]
            path = future.result()
            print(f"prepared {subject} ({number}/{len(futures)}): {path}", flush=True)


if __name__ == "__main__":
    main()
