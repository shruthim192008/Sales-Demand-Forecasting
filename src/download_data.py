"""Download and validate the Sample Superstore dataset."""

from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

from src.config import RAW_DATA_PATH, REQUIRED_RAW_COLUMNS, SUPERSTORE_MIRROR_URLS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_header_with_fallback(path: Path) -> tuple[list[str], str]:
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                first_line = f.readline().strip()
            cols = [c.strip().strip('"') for c in first_line.split(",")]
            return cols, enc
        except UnicodeDecodeError as exc:
            last_err = exc
    raise ValueError(f"Could not decode {path} with any supported encoding") from last_err


def validate_raw_csv(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Dataset file missing or empty: {path}")
    cols, enc = read_header_with_fallback(path)
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"CSV at {path} is missing required columns: {missing}. Found: {cols}")
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "encoding": enc,
        "columns": cols,
        "sha256": sha256_file(path),
    }


def download_superstore(
    dest: Path = RAW_DATA_PATH,
    urls: list[str] | None = None,
    force: bool = False,
) -> dict:
    """Ensure raw Superstore CSV is present locally and passes header validation."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        info = validate_raw_csv(dest)
        print(f"Using existing dataset: {info['path']} ({info['size_bytes']:,} bytes, {info['encoding']})")
        return info

    candidate_urls = urls or SUPERSTORE_MIRROR_URLS
    errors: list[str] = []
    for url in candidate_urls:
        try:
            print(f"Attempting download from: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Sales-Demand-Forecasting/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            info = validate_raw_csv(tmp)
            tmp.replace(dest)
            info["path"] = str(dest)
            info["source_url"] = url
            print(
                f"Downloaded & validated: {dest} "
                f"({info['size_bytes']:,} bytes, encoding={info['encoding']}, sha256={info['sha256'][:12]}...)"
            )
            return info
        except (urllib.error.URLError, ValueError, OSError) as exc:
            errors.append(f"{url} -> {exc}")
            tmp = dest.with_suffix(".tmp")
            if tmp.exists():
                tmp.unlink()

    msg = "\n".join(errors)
    raise RuntimeError(
        "Failed to download Sample Superstore dataset from all mirrors.\n"
        f"{msg}\n"
        f"Please manually place 'Sample - Superstore.csv' at: {dest}"
    )


if __name__ == "__main__":
    download_superstore()
