"""The pictures this user kept: a library the next videos take from before anything is painted.

A picture that survived a review is a picture the user looked at and wanted. When a later lesson calls for the same subject
(the lessons of one presenter keep returning to the same things: the stomach, a pinch of salt, a blood-pressure cuff), that
picture is used again instead of a new one being painted and judged: it costs nothing, and it is known to be liked. A picture
the user deleted is remembered too, by its content, so the stage cache never hands that very picture back.

    remember(job_id, slots, kept, deleted, options)     after a review (the `outcome` call): file the kept, note the deleted
    find(slot, options, width, height)                  the kept picture for this slot's subject, or None
    refused(path)                                       was exactly this picture deleted by the user before?

Two subjects are "the same" when their content words are (director._stems: plurals and fillers folded) and they are of the
same kind (a thing / an action), painted in the same style for the same frame size. Close is not enough: "a bowl of soup" must
not bring back "a bowl of rice". Pictures with writing set on them (lettering.py) are never filed: their writing belongs to
one sentence.

Everything lives in memory/pictures: the files, named by their content, and index.json. Nothing here needs a model.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "memory" / "pictures"
MAX_KEPT = 400              # pictures kept; beyond that the ones not used for longest go
MAX_REFUSED = 2000          # content names of deleted pictures remembered
_lock = threading.Lock()


def configure(folder: Optional[Path]) -> None:
    """Keep the library somewhere else (tests)."""
    global FOLDER
    FOLDER = Path(folder) if folder else ROOT / "memory" / "pictures"


def _load() -> Dict[str, Any]:
    try:
        data = json.loads((FOLDER / "index.json").read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("kept"), list) and isinstance(data.get("refused"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"version": 1, "kept": [], "refused": []}


def _save(data: Dict[str, Any]) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    tmp = FOLDER / "index.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(FOLDER / "index.json")


def content_name(path: Path) -> str:
    """A name for exactly this picture: the start of the SHA-1 of its bytes ("" when it cannot be read)."""
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:20]
    except OSError:
        return ""


def subject(concept: str) -> List[str]:
    """What a concept is about, as a sorted list of its content words."""
    from . import director

    return sorted(director._stems(str(concept or "")))


def _look(options: Any, width: int, height: int) -> List[Any]:
    return [str(getattr(options, "image_flavor", "")), str(getattr(options, "image_quality", "")), int(width), int(height)]


def remember(job_dir: Path, slots: List[Dict[str, Any]], kept: Iterable[str], deleted: Iterable[str], options: Any, width: int, height: int,
             paths: Optional[Dict[str, str]] = None, lettered: Iterable[str] = ()) -> Dict[str, int]:
    """File the pictures of a reviewed job. `kept` / `deleted` are slot ids; a kept picture's file is `paths[id]` when given
    (the user may have had it painted again in Review) and inside the job's folder, else `images/<id>.png` there. `lettered`
    are the ids whose picture carries writing: those are not filed. Returns how many were filed and how many noted as refused."""
    job_dir = Path(job_dir).resolve()
    by_id = {str(s.get("id")): s for s in slots}
    skip = set(lettered)
    out = {"filed": 0, "refused": 0}
    with _lock:
        data = _load()
        refused = list(data["refused"])
        for sid in deleted:
            name = content_name(job_dir / "images" / f"{sid}.png")
            if name and name not in refused:
                refused.append(name)
                out["refused"] += 1
            data["kept"] = [k for k in data["kept"] if k.get("name") != name]
        for sid in kept:
            slot = by_id.get(str(sid))
            if not slot or sid in skip:
                continue
            src = Path((paths or {}).get(str(sid)) or job_dir / "images" / f"{sid}.png").resolve()
            if not src.is_relative_to(job_dir) or src.suffix.lower() != ".png" or src.name.endswith("_no.png"):
                src = job_dir / "images" / f"{sid}.png"       # only the job's own plain pictures are ever filed
            name, words = content_name(src), subject(slot.get("concept", ""))
            if not name or not words or name in refused:
                continue
            row = next((k for k in data["kept"] if k.get("name") == name), None)
            if row is None:
                FOLDER.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, FOLDER / f"{name}.png")
                row = {"name": name, "at": round(time.time(), 1), "used": 0}
                data["kept"].append(row)
                out["filed"] += 1
            row.update(subject=words, concept=str(slot.get("concept", ""))[:120], kind=str(slot.get("kind", "object")), prompt=str(slot.get("prompt", ""))[:400],
                       look=_look(options, width, height), last=round(time.time(), 1))
        data["refused"] = refused[-MAX_REFUSED:]
        for old in sorted(data["kept"], key=lambda k: k.get("last", 0))[:-MAX_KEPT] if len(data["kept"]) > MAX_KEPT else []:
            data["kept"].remove(old)
            (FOLDER / f"{old['name']}.png").unlink(missing_ok=True)
        _save(data)
    return out


def find(slot: Dict[str, Any], options: Any, width: int, height: int) -> Optional[Dict[str, Any]]:
    """The kept picture for this slot: `{path, concept, prompt, name}`, or None. The newest one when several fit."""
    words = subject(slot.get("concept", ""))
    if not words:
        return None
    look, kind = _look(options, width, height), str(slot.get("kind", "object"))
    with _lock:
        fits = [k for k in _load()["kept"] if k.get("subject") == words and k.get("kind") == kind and k.get("look") == look and (FOLDER / f"{k['name']}.png").is_file()]
    if not fits:
        return None
    best = max(fits, key=lambda k: k.get("at", 0))
    return {"path": str(FOLDER / f"{best['name']}.png"), "concept": best.get("concept", ""), "prompt": best.get("prompt", ""), "name": best["name"]}


def used(name: str) -> None:
    """Note that a kept picture went into another video (so the ones in use are the last to be cleared out)."""
    with _lock:
        data = _load()
        for k in data["kept"]:
            if k.get("name") == name:
                k["used"], k["last"] = int(k.get("used", 0)) + 1, round(time.time(), 1)
                _save(data)
                return


def refused(path: Path) -> bool:
    """Did the user delete exactly this picture in an earlier review?"""
    name = content_name(path)
    with _lock:
        return bool(name) and name in _load()["refused"]


def overview() -> Dict[str, Any]:
    """What the library holds, for the memory panel: counts and the kept pictures, newest first."""
    with _lock:
        data = _load()
    return {"kept": len(data["kept"]), "refused": len(data["refused"]),
            "pictures": [{k: p.get(k) for k in ("name", "concept", "kind", "used", "at")} for p in sorted(data["kept"], key=lambda k: -k.get("at", 0))[:200]]}


def forget(name: str = "") -> int:
    """Remove one kept picture by its name, or with no name everything (kept and refused). Returns how many pictures went."""
    with _lock:
        data = _load()
        gone = [k for k in data["kept"] if not name or k.get("name") == name]
        data["kept"] = [k for k in data["kept"] if k not in gone]
        if not name:
            data["refused"] = []
        for k in gone:
            (FOLDER / f"{k['name']}.png").unlink(missing_ok=True)
        _save(data)
    return len(gone)
