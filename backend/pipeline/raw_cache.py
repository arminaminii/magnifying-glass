"""Zero-Accuracy-Loss Short-TTL Raw-Byte Cache across Celery worker stages."""
import hashlib
import os
import tempfile
import time
from pathlib import Path
from typing import Callable

CACHE_DIR = Path(os.getenv("DOCFORENSICS_RAW_CACHE_DIR", str(Path(tempfile.gettempdir()) / "docforensics_raw_cache")))
DEFAULT_TTL_SEC = int(os.getenv("DOCFORENSICS_RAW_CACHE_TTL_SEC", "600"))


def get_cached_raw_bytes(object_key: str, loader: Callable[[], bytes], ttl_sec: int = DEFAULT_TTL_SEC) -> bytes:
    """Read raw master bytes from local TTL cache when fresh; otherwise fetch via `loader` and cache."""
    if ttl_sec <= 0:
        return loader()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(object_key.encode("utf-8")).hexdigest()
    path = CACHE_DIR / f"{digest}.bin"
    if path.is_file():
        age = time.time() - path.stat().st_mtime
        if age <= ttl_sec:
            try:
                return path.read_bytes()
            except Exception:
                pass
    data = loader()
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    except Exception:
        pass
    return data
