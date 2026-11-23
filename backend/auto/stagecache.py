"""Results of expensive stages, kept so a second run of the same video does only what changed.

Running Auto Edit again with one option changed (music on, a different picture style) used to repeat every stage: cleaning
the sound, writing the subtitles, planning, painting. Each stage's result is now stored under a key made from *everything
that result depends on* (the input file's path, size and time, the options the stage reads, what the memory taught, the
results of the stages before it). Ask for the same key again and the stored result comes back; change anything the stage
depends on and the key is different, so nothing stale is ever reused.

    cache/auto/stages/<key>/data.json      the stage's result (anything JSON can hold)
    cache/auto/stages/<key>/<name>         files that belong to it (the clean sound, a picture)

`key()` hashes its parts as JSON, so the caller lists the dependencies in plain sight. `save()` writes into a temporary folder
and renames it, so a crash never leaves half an entry. `prune()` deletes the entries used longest ago once the folder is
larger than `MAX_GB`, and anything not used for `MAX_DAYS`. Files are hard-linked in and out when the disk allows (no copy,
no extra space) and copied otherwise.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache" / "auto" / "stages"
VERSION = 1                 # raise it when a stage's output changes shape: every older entry is then ignored
MAX_GB = 6.0
MAX_DAYS = 30.0

_dir: Path = CACHE_DIR


def configure(path: Optional[Path]) -> None:
    """Keep the cache somewhere else (tests); None puts it back."""
    global _dir
    _dir = Path(path) if path else CACHE_DIR


def file_id(path: Path) -> str:
    """A file's identity for a key: its path, size and modification time (a re-encode or another take is another file)."""
    try:
        st = Path(path).stat()
        return f"{Path(path).resolve()}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        return f"{path}|missing"


def stamp(path: Path) -> str:
    """When a file the stage reads was last changed ("" when it does not exist): put it in a key so editing that file retires the entry."""
    try:
        st = Path(path).stat()
        return f"{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        return ""


def code(*modules: Any) -> list:
    """The identity of the code that makes a stage's result: the size and time of each module's source file. Put it in the key
    and an entry made by an older version of that code is never reused."""
    return [stamp(Path(getattr(m, "__file__", "") or "")) for m in modules]


def key(stage: str, *parts: Any) -> str:
    """The cache key of a stage's result: `stage` plus a hash of everything it depends on."""
    blob = json.dumps([VERSION, stage, *parts], ensure_ascii=False, sort_keys=True, default=str)
    return f"{stage}_{hashlib.sha1(blob.encode('utf-8')).hexdigest()[:20]}"


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load(k: str) -> Optional[Any]:
    """The stored result for a key, or None. Reading an entry marks it as used now, so `prune` keeps it."""
    path = _dir / k / "data.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        os.utime(_dir / k)
    except OSError:
        pass
    return data


def save(k: str, data: Any, files: Optional[Dict[str, Path]] = None) -> bool:
    """Store a result and its files (`{name: path}`). False (and nothing stored) when the data cannot be written as JSON or a file is missing."""
    try:
        blob = json.dumps(data, ensure_ascii=False)
    except (TypeError, ValueError):
        return False
    files = files or {}
    if any(not Path(p).is_file() for p in files.values()):
        return False
    tmp = _dir / f".{k}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        for name, src in files.items():
            _link(Path(src), tmp / name)
        (tmp / "data.json").write_text(blob, encoding="utf-8")
        shutil.rmtree(_dir / k, ignore_errors=True)
        tmp.rename(_dir / k)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        return False
    return True


def fetch(k: str, name: str, dst: Path) -> bool:
    """Put a stored file where a job expects it; False when the entry does not have it."""
    src = _dir / k / name
    if not src.is_file():
        return False
    _link(src, Path(dst))
    return True


def prune(max_gb: float = MAX_GB, max_days: float = MAX_DAYS) -> Dict[str, Any]:
    """Delete entries not used for `max_days`, then the least recently used until the folder is under `max_gb`."""
    if not _dir.is_dir():
        return {"entries": 0, "removed": 0, "gb": 0.0}
    rows = []
    for d in _dir.iterdir():
        if not d.is_dir():
            continue
        if d.name.startswith("."):                       # a write that never finished
            if time.time() - d.stat().st_mtime > 3600:
                shutil.rmtree(d, ignore_errors=True)
            continue
        rows.append([d, d.stat().st_mtime, sum(f.stat().st_size for f in d.iterdir() if f.is_file())])
    rows.sort(key=lambda r: r[1])
    total = sum(r[2] for r in rows)
    removed = 0
    for d, used, size in rows:
        if time.time() - used > max_days * 86400 or total > max_gb * 1e9:
            shutil.rmtree(d, ignore_errors=True)
            total -= size
            removed += 1
    return {"entries": len(rows) - removed, "removed": removed, "gb": round(total / 1e9, 2)}
