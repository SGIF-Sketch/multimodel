"""Download the public MILimbEEG OpenBCI dataset from Mendeley Data.

The script uses the same anonymous public API endpoints as the Mendeley Data
web UI. It downloads files into a normal folder tree and writes a manifest so
interrupted runs can resume without re-downloading completed files.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "public_openbci_test" / "milimbeeg_mendeley_x8psbz3f6x"

PUBLIC_API_ROOT = "https://data.mendeley.com/public-api"
DEFAULT_DATASET_ID = "x8psbz3f6x"
DEFAULT_VERSION = 2
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/vnd.mendeley-public-dataset.1+json",
}


def get_json(url: str, retries: int = 4) -> object:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers=HEADERS)
            with urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(min(10.0, 1.5 * attempt))
    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


def fetch_folder_files(dataset_id: str, version: int, folder: Dict[str, object]) -> List[Dict[str, object]]:
    folder_id = str(folder["id"])
    folder_name = str(folder["name"])
    files_url = f"{PUBLIC_API_ROOT}/datasets/{dataset_id}/files?folder_id={folder_id}&version={version}"
    files = get_json(files_url)
    if not isinstance(files, list):
        raise RuntimeError(f"Unexpected files response for {folder_name}: {type(files)}")

    records: List[Dict[str, object]] = []
    for file_info in files:
        content = file_info.get("content_details") or {}
        records.append(
            {
                "folder_name": folder_name,
                "folder_id": folder_id,
                "filename": file_info.get("filename", ""),
                "file_id": file_info.get("id", ""),
                "size": int(file_info.get("size") or content.get("size") or 0),
                "sha256_hash": content.get("sha256_hash", ""),
                "content_type": content.get("content_type", ""),
                "download_url": content.get("download_url", ""),
                "status": file_info.get("status", ""),
            }
        )
    return records


def fetch_metadata(dataset_id: str, version: int, workers: int = 8) -> List[Dict[str, object]]:
    folders_url = f"{PUBLIC_API_ROOT}/datasets/{dataset_id}/folders/{version}"
    folders = get_json(folders_url)
    if not isinstance(folders, list):
        raise RuntimeError(f"Unexpected folders response: {type(folders)}")

    records: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [
            executor.submit(fetch_folder_files, dataset_id, version, folder)
            for folder in folders
        ]
        for future in as_completed(futures):
            records.extend(future.result())
    return records


def write_manifest(records: Iterable[Dict[str, object]], manifest_path: Path) -> None:
    records = list(records)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    csv_path = manifest_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "folder_name",
                "folder_id",
                "filename",
                "file_id",
                "size",
                "sha256_hash",
                "content_type",
                "download_url",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(records)


def download_one(record: Dict[str, object], output_dir: Path, retries: int = 4) -> Dict[str, object]:
    folder = str(record["folder_name"])
    filename = str(record["filename"])
    url = str(record["download_url"])
    expected_size = int(record.get("size") or 0)
    target = output_dir / "data" / folder / filename
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and (expected_size <= 0 or target.stat().st_size == expected_size):
        return {"status": "skipped", "path": str(target), "filename": filename}

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
            with urlopen(request, timeout=120) as response:
                data = response.read()
            tmp_path = target.with_suffix(target.suffix + ".tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(target)
            if expected_size > 0 and target.stat().st_size != expected_size:
                raise RuntimeError(
                    f"Size mismatch for {filename}: expected {expected_size}, got {target.stat().st_size}"
                )
            return {"status": "downloaded", "path": str(target), "filename": filename}
        except Exception as exc:
            last_error = exc
            time.sleep(min(10.0, 1.5 * attempt))
    return {"status": "failed", "filename": filename, "error": str(last_error)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--version", type=int, default=DEFAULT_VERSION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--csv-only", action="store_true")
    args = parser.parse_args()

    records = fetch_metadata(args.dataset_id, args.version, workers=args.workers)
    if args.csv_only:
        records = [record for record in records if str(record["filename"]).lower().endswith(".csv")]

    manifest_path = args.output_dir / "manifest.json"
    write_manifest(records, manifest_path)
    total_size = sum(int(record.get("size") or 0) for record in records)
    print(
        json.dumps(
            {
                "dataset_id": args.dataset_id,
                "version": args.version,
                "records": len(records),
                "csv_records": sum(1 for record in records if str(record["filename"]).lower().endswith(".csv")),
                "total_size_bytes": total_size,
                "manifest": str(manifest_path),
                "metadata_only": bool(args.metadata_only),
            },
            indent=2,
        )
    )
    if args.metadata_only:
        return

    counts: Dict[str, int] = {"downloaded": 0, "skipped": 0, "failed": 0}
    failures: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(download_one, record, args.output_dir) for record in records]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            status = str(result.get("status", "failed"))
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                failures.append(result)
            if index % 250 == 0 or index == len(futures):
                print(f"progress {index}/{len(futures)} {counts}")

    summary = {"counts": counts, "failures": failures[:50]}
    (args.output_dir / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
