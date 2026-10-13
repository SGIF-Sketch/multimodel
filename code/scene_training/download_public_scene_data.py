"""Download the public inputs used by the scene-model training pipeline.

Large archives are resumable. For PhysioNet only the Empatica files required by
the wrist-only validated variants are downloaded, instead of the complete
19.1 GB multimodal collection.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil
import subprocess
import urllib.request


MPD_DF_URL = "https://ndownloader.figshare.com/files/60269246"
MPD_DF_MD5 = "298be44b1de5c7f52af14936ca9a274b"
BBBD_URL = "https://zenodo.org/api/records/19241964/files/experiment2.zip/content"
BBBD_MD5 = "e9671316f97e1c3ec1d86a03e0a1ab28"
DRYAD_STRESS_URL = "https://datadryad.org/downloads/file_stream/2195848"
DRYAD_STRESS_SHA256 = (
    "e572435b05ef03a1573a4b69d8d6406357a8d207e8be245ec262477a78a74b80"
)
PHYSIONET_ROOT = (
    "https://physionet.org/files/neuro-stress-resilience-hci/1.0.0/PPG"
)
PHYSIONET_ZIP_URL = (
    "https://physionet.org/content/neuro-stress-resilience-hci/get-zip/1.0.0/"
)
PHYSIONET_SUBJECTS = tuple(
    f"p{index:02d}" for index in range(1, 38) if index not in {14, 23}
)
PHYSIONET_FILES = ("ACC.csv", "EDA.csv", "HR.csv", "tags.csv", "info.txt")
WESAD_URL = "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"
# DANS currently protects automated downloads with a browser challenge on some
# networks. Keep this explicit source for a manual/retry-only download rather
# than making the default `all` workflow fail after the other archives finish.
SWELL_KW_PHYSIOLOGY_URL = "https://ssh.datastations.nl/api/access/datafile/189473?format=original"
SWELL_KW_PHYSIOLOGY_SHA1 = "c027c3f25891871873d0e782cefc042b0e225f5c"
QOL_STRESS_URL = "https://zenodo.org/records/20757481/files/QoL_Stress.zip?download=1"
QOL_STRESS_MD5 = "24212a80bf7fe4532ec1a205b997d4c7"
COGWEAR_URL = (
    "https://physionet.org/content/consumer-grade-wearables/get-zip/1.0.0/"
)
COGWEAR_SHA256 = (
    "4c11225f6b220221624b45bd0d43cd30de98675cf1c885883d4652d168abc082"
)


def md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to match provider checksum
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha1(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha1()  # noqa: S324 - required to match provider checksum
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url)
    if start:
        request.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        append = start and response.status == 206
        mode = "ab" if append else "wb"
        with partial.open(mode) as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(destination)
    return destination


def download_archive(url: str, destination: Path, expected_md5: str) -> Path:
    if destination.exists() and md5(destination) == expected_md5:
        return destination
    path = download(url, destination)
    actual = md5(path)
    if actual != expected_md5:
        raise RuntimeError(f"checksum mismatch for {path.name}: {actual}")
    return path


def download_archive_sha256(
    url: str, destination: Path, expected_sha256: str
) -> Path:
    if destination.exists() and sha256(destination) == expected_sha256:
        return destination
    path = download(url, destination)
    actual = sha256(path)
    if actual != expected_sha256:
        raise RuntimeError(f"checksum mismatch for {path.name}: {actual}")
    return path


def download_archive_sha1(
    url: str, destination: Path, expected_sha1: str
) -> Path:
    if destination.exists() and sha1(destination) == expected_sha1:
        return destination
    path = download(url, destination)
    actual = sha1(path)
    if actual != expected_sha1:
        raise RuntimeError(f"checksum mismatch for {path.name}: {actual}")
    return path


def download_ranged(url: str, destination: Path, workers: int = 8) -> Path:
    """Download a large range-capable file using independent resumable parts."""
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=120) as response:  # noqa: S310
        size = int(response.headers["Content-Length"])
        if "bytes" not in response.headers.get("Accept-Ranges", "").lower():
            raise RuntimeError(f"server does not support byte ranges: {url}")
    if destination.exists() and destination.stat().st_size == size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    part_root = destination.with_suffix(destination.suffix + ".parts")
    part_root.mkdir(parents=True, exist_ok=True)
    part_size = (size + workers - 1) // workers

    def fetch_part(index: int) -> Path:
        start = index * part_size
        end = min(size - 1, start + part_size - 1)
        part = part_root / f"{index:03d}.part"
        expected = end - start + 1
        if part.exists() and part.stat().st_size == expected:
            return part
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=180) as response:  # noqa: S310
            if response.status != 206:
                raise RuntimeError(f"range {index} returned HTTP {response.status}")
            with part.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        if part.stat().st_size != expected:
            raise RuntimeError(f"incomplete range {index}: {part.stat().st_size}/{expected}")
        return part

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_part, index) for index in range(workers)]
        parts = [future.result() for future in as_completed(futures)]
    parts.sort()
    temporary = destination.with_suffix(destination.suffix + ".assembling")
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    if temporary.stat().st_size != size:
        raise RuntimeError("assembled file length mismatch")
    temporary.replace(destination)
    shutil.rmtree(part_root)
    return destination


def download_ranged_curl(url: str, destination: Path, workers: int = 8) -> Path:
    """Parallel range download using Windows' curl with per-part resume.

    PhysioNet's multi-gigabyte ZIP occasionally resets long urllib TLS streams.
    Independent curl ranges make each part resumable without trusting a partial
    assembled archive.
    """
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        return download_ranged(url, destination, workers)
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=120) as response:  # noqa: S310
        size = int(response.headers["Content-Length"])
        if "bytes" not in response.headers.get("Accept-Ranges", "").lower():
            raise RuntimeError(f"server does not support byte ranges: {url}")
    if destination.exists() and destination.stat().st_size == size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    part_root = destination.with_suffix(destination.suffix + ".parts")
    part_root.mkdir(parents=True, exist_ok=True)
    part_size = (size + workers - 1) // workers

    def fetch_part(index: int) -> Path:
        start = index * part_size
        end = min(size - 1, start + part_size - 1)
        expected = end - start + 1
        part = part_root / f"{index:03d}.part"
        for attempt in range(20):
            current = part.stat().st_size if part.exists() else 0
            if current == expected:
                return part
            if current > expected:
                part.unlink()
                current = 0
            request_start = start + current
            with part.open("ab") as output:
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
                        "--range",
                        f"{request_start}-{end}",
                        url,
                    ],
                    stdout=output,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if result.returncode == 0 and part.stat().st_size == expected:
                return part
            print(
                f"range {index} retry {attempt + 1}/20: "
                f"{part.stat().st_size if part.exists() else 0}/{expected}",
                flush=True,
            )
        raise RuntimeError(f"range {index} did not complete")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_part, index) for index in range(workers)]
        parts = [future.result() for future in as_completed(futures)]
    parts.sort()
    temporary = destination.with_suffix(destination.suffix + ".assembling")
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    if temporary.stat().st_size != size:
        raise RuntimeError("assembled file length mismatch")
    temporary.replace(destination)
    shutil.rmtree(part_root)
    return destination


def download_physionet_ppg(root: Path, workers: int = 8) -> None:
    jobs = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for subject in PHYSIONET_SUBJECTS:
            for name in PHYSIONET_FILES:
                destination = root / "physionet_ppg" / subject / name
                if destination.exists() and destination.stat().st_size:
                    continue
                url = f"{PHYSIONET_ROOT}/{subject}/{name}"
                jobs.append(pool.submit(download, url, destination))
        for future in as_completed(jobs):
            print(f"downloaded {future.result()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/public_scene_training/downloads"),
    )
    parser.add_argument(
        "--only",
        choices=(
            "all",
            "mpddf",
            "bbbd",
            "dryad-stress",
            "physionet",
            "physionet-full",
            "wesad",
            "swell-kw",
            "qol-stress",
            "cogwear",
        ),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.only in {"all", "mpddf"}:
        download_archive(
            MPD_DF_URL, args.root / "mpddf_preprocessed.7z", MPD_DF_MD5
        )
    if args.only in {"all", "bbbd"}:
        download_archive(BBBD_URL, args.root / "bbbd_experiment2.zip", BBBD_MD5)
    if args.only in {"all", "dryad-stress"}:
        download_archive_sha256(
            DRYAD_STRESS_URL,
            args.root / "stress_eeg_ecg_features.zip",
            DRYAD_STRESS_SHA256,
        )
    if args.only in {"all", "physionet"}:
        download_physionet_ppg(args.root, args.workers)
    if args.only == "physionet-full":
        download_ranged_curl(
            PHYSIONET_ZIP_URL, args.root / "physionet_stress.zip", args.workers
        )
    if args.only in {"all", "wesad"}:
        download(WESAD_URL, args.root / "WESAD.zip")
    if args.only == "swell-kw":
        download_archive_sha1(
            SWELL_KW_PHYSIOLOGY_URL,
            args.root / "swell_kw_physiology_features.csv",
            SWELL_KW_PHYSIOLOGY_SHA1,
        )
    if args.only in {"all", "qol-stress"}:
        download_archive(
            QOL_STRESS_URL,
            args.root / "qol_stress.zip",
            QOL_STRESS_MD5,
        )
    if args.only == "cogwear":
        # Although this endpoint advertises byte ranges, some PhysioNet/CDN
        # paths keep parallel range connections open without returning data.
        # A single resumable stream is slower but reliable here.
        download_archive_sha256(
            COGWEAR_URL,
            args.root / "cogwear.zip",
            COGWEAR_SHA256,
        )


if __name__ == "__main__":
    main()
