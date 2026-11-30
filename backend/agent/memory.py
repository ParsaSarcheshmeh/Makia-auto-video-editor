"""What the agent remembers about a video between requests.

Storage is one JSON line per fact in `cache/agent/memory.jsonl` (or `memory.json` under another root):

    {"video": "<resolved video path>", "kind": "note" | "acceptance" | "turn", "text": "...", "at": 1796000000.0}

Every line carries the video it is about, so one file serves every project; `recall()` filters by video. Reading
loads the whole file (it is small: 300 lines at most) and rewriting trims the oldest lines of all videos first, so
no video can keep a session's worth of notes from crowding out the others.

The API is small on purpose: `remember(video, text)`, `note(video, ...)`, `acceptance(video, reply, summary)`,
`recall(video)`, `forget(video, line=None)` (one line by id, or all of a video's).
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
MAX_LINES = 300
MAX_TEXT = 400

_lock = threading.RLock()


def path_for(root: Optional[Path] = None) -> Path:
    """Where the memory lives: `<root>/memory.jsonl` (default `cache/agent/memory.jsonl`); `root` must be a folder."""
    return (Path(root) if root else ROOT / "cache" / "agent") / "memory.jsonl"


@contextlib.contextmanager
def _store(root: Optional[Path] = None):
    """Hold the lock and yield (path, lines). Writes through `_save` while the lock is held."""
    with _lock:
        path = path_for(root)
        lines: List[Dict[str, Any]] = []
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(item, dict) and item.get("text"):
                    lines.append(item)
        except FileNotFoundError:
            pass
        except OSError:
            pass
        yield path, lines


_seq = 0


def _save(path: Path, lines: List[Dict[str, Any]]) -> None:
    """Write at most the newest MAX_LINES lines, giving each one a unique id if it lacks one."""
    global _seq
    lines = lines[-MAX_LINES:]
    for item in lines:
        if not item.get("id"):
            _seq += 1
            item["id"] = f"m{int(float(item.get('at', 0)) * 1000)}-{_seq}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)


def _video(video: Any) -> str:
    return str(Path(str(video or "")).expanduser().resolve())


def _add(video: Any, kind: str, text: str, root: Optional[Path] = None) -> Dict[str, Any]:
    clean = " ".join(str(text or "").split())[:MAX_TEXT]
    if not clean:
        raise ValueError("Nothing to remember")
    with _store(root) as (path, lines):
        item = {"video": _video(video), "kind": kind, "text": clean, "at": round(time.time(), 3)}
        lines.append(item)
        _save(path, lines)
        return dict(item)


def remember(video: Any, text: str, root: Optional[Path] = None) -> Dict[str, Any]:
    """Save a note the user or the model asked to keep."""
    return _add(video, "note", text, root)


def acceptance(video: Any, reply: str, summary: str, root: Optional[Path] = None) -> Dict[str, Any]:
    """Save what the user asked for and what was done, so a later turn can refer to it."""
    line = summary or reply
    return _add(video, "acceptance", line, root)


def recall(video: Any, limit: int = 30, root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """This video's facts, newest last, at most `limit`."""
    with _store(root) as (_path, lines):
        mine = [dict(x, id=x.get("id") or f"m{n}") for n, x in enumerate(lines) if x.get("video") == _video(video)]
    return mine[-limit:]


def as_prompt(video: Any, limit: int = 12, root: Optional[Path] = None) -> str:
    """The memory as short lines for the system prompt (or "" when there is nothing)."""
    notes = recall(video, limit=limit, root=root)
    if not notes:
        return ""
    lines = []
    for n in notes:
        label = "did earlier" if n.get("kind") == "acceptance" else "preference"
        lines.append(f"- ({label}) {n.get('text')}")
    return "\n".join(lines)


def forget(video: Any, line: Optional[str] = None, root: Optional[Path] = None) -> int:
    """Remove one fact (by its `id`) or every fact of this video. Returns how many lines went."""
    target = _video(video)
    with _store(root) as (path, lines):
        keep = [x for x in lines if not (x.get("video") == target and (line is None or x.get("id") == line))]
        removed = len(lines) - len(keep)
        _save(path, keep)
        return removed
