"""Download and verify public CLARE/CL-Drive multimodal data from Borealis."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil
import subprocess


BASE_URL = "https://borealisdata.ca/api/access/datafile/{file_id}"
CLARE_FILES = {
    "EEG.rar": (446034, 135_197_778, "9ad251a86902b27688f1a4c6d31ee25e"),
    "ECG.rar": (446035, 464_556_950, "417e5c00184cb2a7bdc2a3a4fa27d1c2"),
    "Gaze.rar": (446036, 177_211_579, "6a69eefb9669b8cacf3ea4f90b5bddca"),
    "EDA.rar": (446037, 103_945_348, "72778de74c0f03c1b49ddce13d2edcc4"),
    "Labels.rar": (446038, 4_991, "cab4ae13aa3ca25c93a8667eee5d2968"),
    "README.txt": (446039, 3_789, "aa7113db3d3f3aa6d0b09ec1a4187c18"),
}
CLDRIVE_FILES = {
    "EEG.rar": (684566, 150_600_476, "18adb66abd95937a118f2b842cc34947"),
    "ECG.rar": (684565, 679_220_242, "8580958608c05495309f9ffcb5385b6b"),
    "Gaze.rar": (684564, 298_966_944, "56690ba82ec7a5a4d10c26622bb81bf3"),
    "EDA.rar": (684563, 157_351_894, "5a7ff97f47c33b3d9b952fb4a708fcb2"),
    "Labels.rar": (684562, 4_588, "45f5a0d33f5336d288c291971c6a62c9"),
    "README.txt": (444255, 3_994, "6490e88c8ad9d8199bb403b1e8fac21a"),
}
DATASETS = {"clare": CLARE_FILES, "cldrive": CLDRIVE_FILES}


def md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - repository-published integrity value
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(
    root: Path, name: str, files: dict[str, tuple[int, int, str]]
) -> Path:
    file_id, expected_size, expected_md5 = files[name]
    destination = root / name
    if (
        destination.is_file()
        and destination.stat().st_size == expected_size
        and md5(destination) == expected_md5
    ):
        return destination
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required for resumable CLARE downloads")
    root.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            curl,
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "8",
            "--retry-all-errors",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1024",
            "--speed-time",
            "60",
            "--continue-at",
            "-",
            BASE_URL.format(file_id=file_id),
            "--output",
            str(destination),
        ],
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"download failed for {name}: curl {result.returncode}")
    if destination.stat().st_size != expected_size:
        raise RuntimeError(
            f"size mismatch for {name}: {destination.stat().st_size}/{expected_size}"
        )
    actual_md5 = md5(destination)
    if actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {name}: {actual_md5}/{expected_md5}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="clare")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root or Path("data/public_scene_training/downloads") / args.dataset
    files = DATASETS[args.dataset]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(download_one, root, name, files): name for name in files
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            name = futures[future]
            print(
                f"verified {name} ({completed}/{len(futures)}): {future.result()}",
                flush=True,
            )


if __name__ == "__main__":
    main()
