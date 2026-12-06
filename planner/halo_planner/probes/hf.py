"""Pinned, cached access to public Hugging Face datasets, using only the standard library and pyarrow.

Files are fetched from `https://huggingface.co/datasets/<repo>/resolve/<revision>/<path>` at a pinned
commit hash and kept under `$HALO_PROBES_CACHE` (default `~/.cache/halo_probes`), so a second run, or a
run without network after a first one, reads from disk. pyarrow ships with `datasets`, which Halo's image
has. No token is sent or needed: the datasets are public.
"""

from __future__ import annotations

import os
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

HF_URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


class DatasetUnavailable(RuntimeError):
    """A dataset file could not be fetched or read (no network and no cached copy, or no pyarrow)."""


def cache_dir() -> Path:
    base = Path(os.environ.get("HALO_PROBES_CACHE") or Path.home() / ".cache" / "halo_probes")
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "halo_probes_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def fetch(repo: str, revision: str, path: str, *, retries: int = 3, timeout: float = 60.0) -> Path:
    """Local path of one dataset file at a pinned revision, downloading it once."""
    dest = cache_dir() / repo.replace("/", "__") / revision / path
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = HF_URL.format(repo=repo, revision=revision, path=path)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:  # noqa: S310 - fixed https host
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # network errors are all handled the same way: retry, then report
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise DatasetUnavailable(f"could not download {url}: {last!r}")


def load_rows(repo: str, revision: str, path: str, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """All rows of one parquet file, as dicts."""
    local = fetch(repo, revision, path)
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415 - not in the dev venv; present wherever `datasets` is
    except ImportError as e:
        raise DatasetUnavailable("pyarrow is not installed (it ships with `datasets`)") from e
    return pq.read_table(str(local), columns=columns).to_pylist()
