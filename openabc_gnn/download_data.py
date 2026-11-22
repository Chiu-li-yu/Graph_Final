"""Selectively download the OpenABC-D files this benchmark needs.

The public OpenABC-D record on Zenodo ships one 18.56 GB archive
(``OPENABC2_DATASET.zip``) that contains 63k+ members: every synthesis step of
every design.  This project needs only ~60 MB of it:

* ``synthesisStatistics.pickle`` and ``origAIGNodesDict.pickle`` -- the QoR
  labels (node count / depth / area / delay per recipe) and original AIG sizes;
* the ``train_data_*`` / ``test_data_*`` CSVs -- the official set1/set2 splits
  and the related area/NCSU variants;
* ``processed/<design>_syn0_step0.pt.zip`` for the 27 benchmark designs -- the
  *initial* AIG of each design, which is the only graph the benchmark uses.

Downloading 18.56 GB to train on 60 MB is wasteful on a remote box, so this
script reads the remote zip's central directory and fetches individual members
with HTTP Range requests through the ``remotezip`` package.  Nothing else in
the archive is touched.

The design list is not hardcoded: it is parsed from the four official split
CSVs, so the script always matches whatever the released splits contain.
Because a ``RemoteZip`` handle owns one HTTP connection it is not thread-safe,
so every worker opens its own handle.

If you use this dataset, cite the record DOI 10.5281/zenodo.6399454
(OpenABC-D: A Large-Scale Dataset For Machine Learning Guided Integrated
Circuit Synthesis).

Usage::

    python3 download_data.py                       # into openabc_data/
    python3 download_data.py --jobs 16
    python3 download_data.py --list-only
    python3 download_data.py --dest /tmp/openabc_dl_test
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:  # allow `python3 path/to/download_data.py`
    sys.path.insert(0, str(PACKAGE_DIR))

from prepare_data import OPENABC_DIR  # noqa: E402

ZENODO_URL = "https://zenodo.org/records/6399454/files/OPENABC2_DATASET.zip?download=1"
ZENODO_DOI = "10.5281/zenodo.6399454"

ROOT_DIRNAME = "OPENABC2_DATASET"  # top-level folder inside the archive
ROOT_PICKLES = ("synthesisStatistics.pickle", "origAIGNodesDict.pickle")
ROOT_CSV_PREFIXES = ("train_data_", "test_data_")

# The four CSVs that define which designs the benchmark uses (train/test, both
# splits).  Parsed with the same pattern as prepare_data.py / train.py.
SPLIT_CSVS = ("train_data_set1.csv", "test_data_set1.csv", "train_data_set2.csv", "test_data_set2.csv")
FILE_NAME_PATTERN = re.compile(r"^(.+)_syn(\d+)_step0")

GRAPH_TEMPLATE = "processed/{design}_syn0_step0.pt.zip"

RETRIES = 5
RETRY_DELAY_SEC = 3.0


@dataclass(frozen=True)
class RemoteFile:
    """One archive member to fetch, plus where it belongs locally."""

    member: str
    local_path: Path
    size: int

    @property
    def label(self) -> str:
        """Short progress label, e.g. ``root/train_data_set1.csv``."""
        parent = self.local_path.parent.name
        if parent == "processed":
            return f"processed/{self.local_path.name}"
        return f"root/{self.local_path.name}"


def require_remotezip():
    """Import ``remotezip`` or exit with an install hint (exit code 2)."""
    try:
        import remotezip  # noqa: PLC0415 - deliberate lazy import
    except ImportError:
        print(
            "remotezip is not installed; run: pip install remotezip",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return remotezip


def human_mb(num_bytes: int) -> str:
    """Format a byte count as ``x.xMB``."""
    return f"{num_bytes / 1e6:.2f}MB"


def is_root_member(member: str) -> bool:
    """True for files directly inside ``OPENABC2_DATASET/`` (not subfolders)."""
    if member.endswith("/"):
        return False
    parent, _, name = member.rpartition("/")
    if parent != ROOT_DIRNAME:
        return False
    return name in ROOT_PICKLES or (name.endswith(".csv") and name.startswith(ROOT_CSV_PREFIXES))


def plan_root_files(remote_zip, dest: Path) -> List[RemoteFile]:
    """Root-level labels and split CSVs that must land in ``root/OPENABC2_DATASET``."""
    root_dir = dest / "root" / ROOT_DIRNAME
    wanted = sorted(name for name in remote_zip.namelist() if is_root_member(name))
    files = []
    for member in wanted:
        info = remote_zip.getinfo(member)
        files.append(RemoteFile(member, root_dir / Path(member).name, int(info.file_size)))
    return files


def plan_design_files(remote_zip, designs: Sequence[str], dest: Path) -> List[RemoteFile]:
    """One initial-AIG zip per design."""
    processed_dir = dest / ROOT_DIRNAME / "processed"
    files = []
    for design in designs:
        member = f"{ROOT_DIRNAME}/{GRAPH_TEMPLATE.format(design=design)}"
        info = remote_zip.getinfo(member)  # raises KeyError on a missing design
        files.append(RemoteFile(member, processed_dir / Path(member).name, int(info.file_size)))
    return files


def read_designs_from_csv_bytes(payload: bytes, source: str) -> List[str]:
    """Extract design names from one split CSV (single ``fileName`` column)."""
    import pandas as pd  # local import keeps the listing path light

    frame = pd.read_csv(io.BytesIO(payload))
    designs = []
    for name in frame["fileName"].astype(str):
        match = FILE_NAME_PATTERN.match(name)
        if match is None:
            raise ValueError(f"{source}: unparsable fileName {name!r}")
        designs.append(match.group(1))
    return designs


def designs_from_local_csvs(root_dir: Path) -> List[str]:
    """Union of designs over the four official split CSVs already on disk."""
    designs: set[str] = set()
    for name in SPLIT_CSVS:
        path = root_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        designs.update(read_designs_from_csv_bytes(path.read_bytes(), str(path)))
    return sorted(designs)


def designs_from_remote_csvs(remote_zip, dest: Path) -> List[str]:
    """Union of designs read straight out of the remote archive (``--list-only``)."""
    root_dir = dest / "root" / ROOT_DIRNAME
    designs: set[str] = set()
    for name in SPLIT_CSVS:
        local = root_dir / name
        if local.exists():
            payload = local.read_bytes()
            source = str(local)
        else:
            member = f"{ROOT_DIRNAME}/{name}"
            with remote_zip.open(member) as handle:
                payload = handle.read()
            source = member
        designs.update(read_designs_from_csv_bytes(payload, source))
    return sorted(designs)


def is_complete(item: RemoteFile, force: bool) -> bool:
    """True when the destination file already exists with the expected size."""
    return (
        not force
        and item.local_path.exists()
        and item.local_path.stat().st_size == item.size
    )


def fetch_with_handle(remote_zip, item: RemoteFile) -> None:
    """Stream one member from an already-open ``RemoteZip`` to disk."""
    item.local_path.parent.mkdir(parents=True, exist_ok=True)
    partial = item.local_path.with_name(item.local_path.name + ".part")
    try:
        with remote_zip.open(item.member) as source, open(partial, "wb") as target:
            shutil.copyfileobj(source, target)
        written = partial.stat().st_size
        if written != item.size:
            raise IOError(f"size mismatch: got {written} bytes, expected {item.size}")
        partial.replace(item.local_path)
    finally:
        partial.unlink(missing_ok=True)


def download_bucket(remotezip_module, url: str, items: Sequence[RemoteFile], force: bool) -> List[Tuple[RemoteFile, str]]:
    """Fetch a group of members with ONE ``RemoteZip`` handle (not thread-safe).

    A fresh handle is opened for every retry round, so a dropped HTTP connection
    only costs one round, and the (multi-megabyte) central directory is fetched
    once per worker instead of once per file.
    """
    results: List[Tuple[RemoteFile, str]] = []
    remaining: List[RemoteFile] = []
    for item in items:
        if is_complete(item, force):
            results.append((item, "skip"))
        else:
            remaining.append(item)

    for attempt in range(1, RETRIES + 1):
        if not remaining:
            break
        failed: List[RemoteFile] = []
        try:
            with remotezip_module.RemoteZip(url) as remote_zip:
                for item in remaining:
                    try:
                        fetch_with_handle(remote_zip, item)
                    except Exception as exc:  # noqa: BLE001 - retried below
                        print(
                            f"[download] {item.label} attempt {attempt}/{RETRIES} "
                            f"failed: {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        failed.append(item)
                    else:
                        results.append((item, "ok"))
                        print(f"[download] {item.label} ({human_mb(item.size)}) ok", flush=True)
        except Exception as exc:  # noqa: BLE001 - could not even open the archive
            print(
                f"[download] archive open failed (attempt {attempt}/{RETRIES}): "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            failed = list(remaining)
        remaining = failed
        if remaining and attempt < RETRIES:
            time.sleep(RETRY_DELAY_SEC)

    for item in remaining:
        print(f"[download] {item.label} FAILED after {RETRIES} attempts", file=sys.stderr)
        results.append((item, "fail"))
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selectively download the OpenABC-D benchmark files.")
    parser.add_argument("--jobs", type=int, default=8, help="parallel downloads (default 8)")
    parser.add_argument(
        "--dest",
        type=Path,
        default=OPENABC_DIR,
        help=f"destination root for the data layout (default: {OPENABC_DIR})",
    )
    parser.add_argument("--list-only", action="store_true", help="print the download plan and exit")
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    return parser.parse_args(argv)


def print_plan(files: Sequence[RemoteFile]) -> None:
    """Print one line per planned file plus a total."""
    for item in files:
        print(f"  {item.label:<52s} {human_mb(item.size):>9s}  <- {item.member}")
    total = sum(item.size for item in files)
    print(f"[download] {len(files)} files, {human_mb(total)} total")


def run_downloads(remotezip_module, url: str, files: Sequence[RemoteFile], jobs: int, force: bool) -> Tuple[int, int, int, int]:
    """Download ``files`` in parallel buckets; return ``(ok, skipped, failed, bytes)``."""
    if not files:
        return 0, 0, 0, 0

    workers = max(1, min(jobs, len(files)))
    buckets: List[List[RemoteFile]] = [[] for _ in range(workers)]
    for index, item in enumerate(files):
        # Interleaved buckets spread the large graphs across workers.
        buckets[index % workers].append(item)

    results: List[Tuple[RemoteFile, str]] = []
    if workers == 1:
        results.extend(download_bucket(remotezip_module, url, buckets[0], force))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(download_bucket, remotezip_module, url, bucket, force)
                for bucket in buckets
                if bucket
            ]
            for future in as_completed(futures):
                results.extend(future.result())

    fetched = sum(1 for _, status in results if status == "ok")
    skipped = sum(1 for _, status in results if status == "skip")
    failed = sum(1 for _, status in results if status == "fail")
    fetched_bytes = sum(item.size for item, status in results if status == "ok")
    return fetched, skipped, failed, fetched_bytes


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    remotezip_module = require_remotezip()
    dest = args.dest

    # Phase 1/2 planning: one handle lists the central directory and reads the
    # split CSVs; the actual transfers below each use their own handle.
    with remotezip_module.RemoteZip(ZENODO_URL) as remote_zip:
        root_files = plan_root_files(remote_zip, dest)
        designs = designs_from_remote_csvs(remote_zip, dest)
        design_files = plan_design_files(remote_zip, designs, dest)

    print(f"[download] source: {ZENODO_URL}")
    print(f"[download] destination: {dest}")

    if args.list_only:
        print_plan(root_files)
        print_plan(design_files)
        print(
            f"[download] list-only: {len(designs)} designs "
            f"({', '.join(designs)})"
        )
        return 0

    # Phase 1: labels and split CSVs.
    ok1, skip1, fail1, bytes1 = run_downloads(remotezip_module, ZENODO_URL, root_files, args.jobs, args.force)
    print(f"[download] root files: {ok1} fetched, {skip1} skipped, {fail1} failed", flush=True)

    # Phase 2: initial AIG graphs for the designs referenced by the splits.
    ok2, skip2, fail2, bytes2 = run_downloads(remotezip_module, ZENODO_URL, design_files, args.jobs, args.force)
    print(f"[download] design graphs: {ok2} fetched, {skip2} skipped, {fail2} failed", flush=True)

    fetched, skipped, failed = ok1 + ok2, skip1 + skip2, fail1 + fail2
    total_bytes = bytes1 + bytes2
    print(
        f"[download] {fetched} files fetched ({human_mb(total_bytes)}), "
        f"{skipped} skipped, {failed} failed"
    )
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
