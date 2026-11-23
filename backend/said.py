"""Words the user added to the subtitles by hand: where they are in the sound, and remembering them.

A recogniser sometimes drops a word. When the user types it into a subtitle the studio has no time for it, so it used to be
squeezed between its neighbours. This module does three things about that:

1. **`place`** listens again to the few seconds around the subtitle, this time knowing the sentence (the subtitle's text is
   given to Whisper as its prompt, which makes it write the words the user wrote), and lines the result up with the
   subtitle's words. A new word that is heard gets its real start and end; its neighbours give way where they overlap it.
   A word that still is not heard keeps the time it was given and is reported as not heard.
2. **`remember`** keeps the word for that video (`memory/said.json`): its text, its time, and the words before and after
   it. When the same video is transcribed again (`restore`), a remembered word that is missing is put back at its time,
   so re-running the subtitles or Auto Edit does not lose what the user fixed.
3. It also keeps the pattern "between «prev» and «next» the word «word» was missing". `wanted` answers whether a word a
   second listener heard, which the first one dropped, is such a pattern; ai/ctc.py then adds it. A word is never added
   from the pattern alone: somebody has to have heard it.

Times here are seconds of the media file, not of the timeline.
"""
from __future__ import annotations

import difflib
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
MEMORY_FILE = ROOT / "memory" / "said.json"
PAD = 1.0                   # seconds heard on each side of the subtitle
NEAR = 0.6                  # a remembered word counts as present when the same word starts within this many seconds
MAX_PER_VIDEO = 400
MAX_PATTERNS = 500

_lock = threading.RLock()
_path: Path = MEMORY_FILE


def configure(path: Optional[Path]) -> None:
    """Point the memory at another file (tests); None puts it back."""
    global _path
    _path = Path(path) if path else MEMORY_FILE


def _key(word: str) -> str:
    from ai import ctc

    return ctc._key(word)


def video_key(video: Path) -> str:
    """The same file under the same name is the same video; a re-encode or another take is not."""
    try:
        return f"{Path(video).name}:{Path(video).stat().st_size}"
    except OSError:
        return Path(video).name


def _load() -> Dict[str, Any]:
    try:
        data = json.loads(_path.read_text(encoding="utf-8"))
        return {"videos": dict(data.get("videos") or {}), "patterns": list(data.get("patterns") or [])}
    except (OSError, ValueError):
        return {"videos": {}, "patterns": []}


def _save(data: Dict[str, Any]) -> None:
    _path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(_path)


# ─────────────────────────────────────────────────────────────
# Finding an added word in the sound
# ─────────────────────────────────────────────────────────────
def line_up(words: List[Dict[str, Any]], new_ids: List[str], heard: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Times for the new words from what was `heard`: `[{"id", "start", "end", "heard"}]` for every word that changes.

    `words` are the subtitle's words in order (`id`, `text`, `start`, `end`), `heard` what the listener wrote with its
    times. A new word the listener wrote too takes its time. A run of words the listener wrote differently shares the
    time of what it wrote there, and the new words in it take their share. Otherwise the word is not heard and nothing
    is returned for it. The old word on each side of a placed word is trimmed where they overlap, never below 0.04 s.
    """
    new = set(new_ids)
    out: Dict[str, Dict[str, Any]] = {}
    sm = difflib.SequenceMatcher(None, [_key(w["text"]) for w in words], [_key(h["text"]) for h in heard], autojunk=False)
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "equal":
            for k in range(a2 - a1):
                w, h = words[a1 + k], heard[b1 + k]
                if w["id"] in new:
                    out[w["id"]] = {"id": w["id"], "start": h["start"], "end": h["end"], "heard": True}
        elif op == "replace" and any(w["id"] in new for w in words[a1:a2]):
            lo, hi = heard[b1]["start"], heard[b2 - 1]["end"]
            sizes = [max(1, len(_key(w["text"]))) for w in words[a1:a2]]
            at = lo
            for w, size in zip(words[a1:a2], sizes):
                end = at + (hi - lo) * size / sum(sizes)
                if w["id"] in new:
                    out[w["id"]] = {"id": w["id"], "start": at, "end": end, "heard": True}
                at = end
    # A placed word may not leave its place in the sentence: keep it between the old words around it, and trim those.
    for i, w in enumerate(words):
        got = out.get(w["id"])
        if not got or w["id"] not in new:
            continue
        before = next((x for x in reversed(words[:i]) if x["id"] not in new), None)
        after = next((x for x in words[i + 1:] if x["id"] not in new), None)
        lo = before["start"] + 0.04 if before else 0.0
        hi = after["end"] - 0.04 if after else float("inf")
        got["start"] = min(max(got["start"], lo), max(lo, hi - 0.04))
        got["end"] = max(got["start"] + 0.04, min(got["end"], hi))
        if before and before["end"] > got["start"]:
            out.setdefault(before["id"], {"id": before["id"], "start": before["start"], "end": before["end"], "heard": True})["end"] = got["start"]
        if after and after["start"] < got["end"]:
            out.setdefault(after["id"], {"id": after["id"], "start": after["start"], "end": after["end"], "heard": True})["start"] = got["end"]
    return [{**v, "start": round(v["start"], 3), "end": round(v["end"], 3)} for v in out.values()]


def place(video: Path, words: List[Dict[str, Any]], new_ids: List[str]) -> Dict[str, Any]:
    """Listen around a subtitle and time its new words. Returns `{"words": [...], "heard": n, "listener": name}`.

    `words` are in the media file's seconds. Nothing is changed when Whisper is not installed or hears nothing.
    """
    from ai import ctc

    if not words or not new_ids:
        return {"words": [], "heard": 0, "listener": ""}
    lo = max(0.0, min(w["start"] for w in words) - PAD)
    hi = max(w["end"] for w in words) + PAD
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "around.wav"
        done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{lo:.3f}", "-t", f"{hi - lo:.3f}", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
                              capture_output=True, text=True, timeout=120)
        if done.returncode != 0 or not wav.is_file():
            return {"words": [], "heard": 0, "listener": ""}
        heard = ctc.second_opinion(wav, prompt=" ".join(w["text"] for w in words))
    heard = [{**h, "start": h["start"] + lo, "end": h["end"] + lo} for h in heard]
    if not heard:
        return {"words": [], "heard": 0, "listener": ""}
    placed = line_up(words, new_ids, heard)
    return {"words": placed, "heard": sum(1 for p in placed if p["id"] in set(new_ids)), "listener": ctc.SECOND}


# ─────────────────────────────────────────────────────────────
# Remembering
# ─────────────────────────────────────────────────────────────
def remember(video: Path, words: List[Dict[str, Any]], new_ids: List[str]) -> int:
    """Keep the new words of a subtitle for this video, and the pattern each one fills. Returns how many were kept."""
    new = set(new_ids)
    kept = 0
    with _lock:
        data = _load()
        mine: List[Dict[str, Any]] = data["videos"].setdefault(video_key(video), [])
        for i, w in enumerate(words):
            if w["id"] not in new or not _key(w["text"]):
                continue
            prev = words[i - 1]["text"] if i > 0 else ""
            nxt = words[i + 1]["text"] if i + 1 < len(words) else ""
            mine[:] = [m for m in mine if not (_key(m["text"]) == _key(w["text"]) and abs(m["start"] - w["start"]) < NEAR)]
            mine.append({"text": w["text"], "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3), "prev": prev, "next": nxt})
            kept += 1
            if prev and nxt:
                pattern = (_key(prev), _key(w["text"]), _key(nxt))
                found = next((p for p in data["patterns"] if (p["prev"], p["word"], p["next"]) == pattern), None)
                if found:
                    found["count"], found["last"] = found.get("count", 1) + 1, int(time.time())
                else:
                    data["patterns"].append({"prev": pattern[0], "word": pattern[1], "next": pattern[2], "text": w["text"], "count": 1, "last": int(time.time())})
        mine.sort(key=lambda m: m["start"])
        del mine[:-MAX_PER_VIDEO]
        data["patterns"] = sorted(data["patterns"], key=lambda p: p.get("last", 0))[-MAX_PATTERNS:]
        _save(data)
    return kept


def remembered(video: Path) -> List[Dict[str, Any]]:
    with _lock:
        return list(_load()["videos"].get(video_key(video), []))


def wanted(prev: str, word: str, nxt: str) -> bool:
    """Has the user ever added `word` between these two words? (compared without marks, half-spaces or letter variants)"""
    pattern = (_key(prev), _key(word), _key(nxt))
    if not all(pattern):
        return False
    with _lock:
        return any((p["prev"], p["word"], p["next"]) == pattern for p in _load()["patterns"])


def restore(video: Path, captions: List[Any]) -> int:
    """Put this video's remembered words back into freshly made captions; returns how many were added.

    `captions` are `transcriber.CaptionData` (changed in place). A word is added only when no word spelled the same starts
    within NEAR seconds of where it was. It goes into the caption on screen at that time (else the nearest one), in order
    of time, and takes room from the words around it when they overlap.
    """
    from transcriber import WordData

    mine = remembered(video)
    if not mine or not captions:
        return 0
    added = 0
    for m in mine:
        if any(_key(w.text) == _key(m["text"]) and abs(w.start - m["start"]) < NEAR for c in captions for w in c.words):
            continue
        cap = min(captions, key=lambda c: 0.0 if c.start <= m["start"] <= c.end else min(abs(c.start - m["start"]), abs(c.end - m["start"])))
        at = sum(1 for w in cap.words if w.start <= m["start"])
        word = WordData(id=f"{cap.id}_said{added}", text=m["text"], start=m["start"], end=m["end"], confidence=1.0)
        if at > 0 and cap.words[at - 1].end > word.start:
            cap.words[at - 1].end = max(cap.words[at - 1].start + 0.04, word.start)
        if at < len(cap.words) and cap.words[at].start < word.end:
            word.end = max(word.start + 0.04, cap.words[at].start)
        cap.words.insert(at, word)
        cap.text = " ".join(w.text for w in cap.words)
        cap.start, cap.end = min(cap.start, word.start), max(cap.end, word.end)
        added += 1
    return added


def fill_from(words: List[Dict[str, Any]], heard: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Add words a second listener heard and the first one dropped, where the user has taught that pattern.

    `words` (first listener) and `heard` (second) are `{"text", "start", "end"}` lists. Only a single extra word standing
    between two words both listeners agree on is considered, and only when `wanted` knows that exact pattern.
    Returns the new word list and how many were added.
    """
    with _lock:
        if not _load()["patterns"]:
            return words, 0
    sm = difflib.SequenceMatcher(None, [_key(w["text"]) for w in words], [_key(h["text"]) for h in heard], autojunk=False)
    out: List[Dict[str, Any]] = []
    added = 0
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "insert" and b2 - b1 == 1 and 0 < b1 and b2 < len(heard) and out and a1 < len(words):
            extra = heard[b1]
            if wanted(out[-1]["text"], extra["text"], words[a1]["text"]):
                out.append({"text": extra["text"].strip(".،,؛:!؟?…"), "start": extra["start"], "end": extra["end"]})
                added += 1
        out += [dict(w) for w in words[a1:a2]]
    return out, added
