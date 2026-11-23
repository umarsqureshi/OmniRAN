"""Download checksum-verified Z+jets shards from Zenodo record 3548091."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

RECORD_ID = 3548091
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
VALID_DATASETS = ("Pythia26", "Herwig")


def _request(url: str, timeout: int = 120, range_start: int = 0):
    headers = {"User-Agent": "OmniRAN/1.0"}
    if range_start:
        headers["Range"] = f"bytes={range_start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def fetch_manifest(timeout: int = 120) -> dict:
    """Read the canonical Zenodo file manifest; checksums come from this record."""
    with _request(API_URL, timeout=timeout) as response:
        record = json.load(response)
    files = {}
    for item in record["files"]:
        name = item["key"]
        if name.endswith(".npz"):
            files[name] = {
                "url": item["links"]["self"],
                "size": int(item["size"]),
                "checksum": item["checksum"],
            }
    return {"record_id": RECORD_ID, "doi": "10.5281/zenodo.3548091", "files": files}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, metadata: dict) -> bool:
    if not path.is_file() or path.stat().st_size != metadata["size"]:
        return False
    algorithm, expected = metadata["checksum"].split(":", 1)
    if algorithm != "md5":
        raise ValueError(f"Unsupported Zenodo checksum: {algorithm}")
    return md5(path) == expected


def download_file(path: Path, metadata: dict, timeout: int = 120, retries: int = 4) -> None:
    """Resume a partial transfer where supported, then verify and atomically install it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if verify(path, metadata):
        print(f"verified cached {path.name}", flush=True)
        return
    partial = path.with_name(path.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            with _request(metadata["url"], timeout=timeout, range_start=offset) as response:
                resumed = response.status == 206 and offset > 0
                mode = "ab" if resumed else "wb"
                with partial.open(mode) as output:
                    while block := response.read(8 * 1024 * 1024):
                        output.write(block)
            if not verify(partial, metadata):
                raise IOError(f"checksum or size mismatch for {path.name}")
            partial.replace(path)
            print(f"downloaded and verified {path.name} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        except (OSError, urllib.error.URLError) as error:
            print(f"attempt {attempt}/{retries} failed for {path.name}: {error}", flush=True)
            if partial.exists() and partial.stat().st_size >= metadata["size"]:
                partial.unlink()
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 16))


def select_files(manifest: dict, datasets: list[str], shards: int) -> list[str]:
    selected = []
    for sample in datasets:
        if sample not in VALID_DATASETS:
            raise ValueError(f"Unknown dataset {sample}; choose from {VALID_DATASETS}")
        expression = re.compile(rf"^{re.escape(sample)}_Zjet_pTZ-200GeV_(\d+)\.npz$")
        names = [(int(match.group(1)), name) for name in manifest["files"] if (match := expression.match(name))]
        names.sort()
        if not names:
            raise RuntimeError(f"No Zenodo shards found for {sample}")
        selected.extend(name for _, name in (names if shards == -1 else names[:shards]))
    return selected


def download(raw_dir: str | Path, datasets: list[str] | tuple[str, ...] = ("Pythia26", "Herwig"),
             shards: int = -1, timeout: int = 120, retries: int = 4, dry_run: bool = False,
             workers: int = 4) -> list[Path]:
    if shards == 0 or shards < -1:
        raise ValueError("shards must be positive or -1 for all shards")
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8")
    raw_dir = Path(raw_dir)
    manifest = fetch_manifest(timeout=timeout)
    names = select_files(manifest, list(datasets), shards)
    total = sum(manifest["files"][name]["size"] for name in names)
    print(f"Selected {len(names)} shards, {total / 1e9:.2f} GB from Zenodo {RECORD_ID}", flush=True)
    if not dry_run:
        raw_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(download_file, raw_dir / name, manifest["files"][name],
                                       timeout, retries): name for name in names}
            for future in as_completed(futures):
                future.result()
        (raw_dir / "zenodo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        for name in names:
            print(name)
    return [raw_dir / name for name in names]
