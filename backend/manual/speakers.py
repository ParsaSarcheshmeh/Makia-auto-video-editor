# -*- coding: utf-8 -*-
"""
speakers.py — who is speaking when.

For a video with two or more people (an interview, a podcast, a conversation) the studio can colour each person's subtitles, name
them, split subtitles where the speaker changes, cut one person's parts, and cut the picture at the changes. All of that starts from
a list of turns: "speaker 1 from 3.2 s to 9.8 s, speaker 2 from 10.1 s to 14.0 s".

The turns come from NVIDIA's Nemotron 3 Diarization (a 99 M parameter streaming Sortformer; up to eight speakers; commercial use
allowed; `models/ai/ears/Nemotron-3-Diarization.q8_0.gguf`, 0.1 GB), run with NVIDIA's own native runtime NeMo-Speech.cpp
(`engines/nemo-speech/*/bin/nemo-speech`, 7 MB, no Python and no PyTorch). The model is small enough to run on the processor in a
fraction of the recording's length, so it never competes with Whisper or Gemma for the graphics card.

Pipeline: the sound of the file is made mono 16 kHz, the runtime writes an RTTM file (one line per turn), `parse_rttm` reads it, and
`clean_turns` tidies it: speakers are numbered 1, 2, ... in the order they first speak, turns shorter than 0.3 s are dropped, and
two turns of the same speaker with less than 0.4 s between them become one. The result is saved in `cache/` under a name made from the
file's path, size and modification time, so asking again is instant.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_FILE = PROJECT_ROOT / "models" / "ai" / "ears" / "Nemotron-3-Diarization.q8_0.gguf"
ENGINE_DIR = PROJECT_ROOT / "engines" / "nemo-speech"
CACHE = PROJECT_ROOT / "cache"
MIN_TURN = 0.3        # seconds: a shorter turn is a cough or a click
MERGE_GAP = 0.4       # seconds: two turns of one person closer than this are one turn
MAX_SPEAKERS = 8


def binary() -> Optional[Path]:
    """The nemo-speech program, or None when it is not unpacked in engines/nemo-speech."""
    found = sorted(ENGINE_DIR.glob("*/bin/nemo-speech")) if ENGINE_DIR.is_dir() else []
    return found[-1] if found else None


def available() -> bool:
    """Whether both the program and the model file are on this computer (the model file must be complete: 107 MB)."""
    return binary() is not None and MODEL_FILE.is_file() and MODEL_FILE.stat().st_size >= 107_000_000


def parse_rttm(text: str) -> List[Dict[str, Any]]:
    """Turns from RTTM text: lines "SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>". The speaker name is kept as
    written (for example "speaker_0"); `clean_turns` numbers them."""
    turns: List[Dict[str, Any]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        try:
            start, length = float(parts[3]), float(parts[4])
        except ValueError:
            continue
        if length > 0:
            turns.append({"start": start, "end": start + length, "who": parts[7]})
    return sorted(turns, key=lambda t: (t["start"], t["end"]))


def clean_turns(raw: List[Dict[str, Any]], min_turn: float = MIN_TURN, merge_gap: float = MERGE_GAP) -> Dict[str, Any]:
    """Tidy turns and number the speakers.

    1. Speakers are numbered 1, 2, ... by who speaks first (so "speaker 1" is the same person every time the file is scanned).
    2. Two turns of the same speaker with a gap under `merge_gap` seconds join (a breath is not a change of speaker).
    3. Turns shorter than `min_turn` seconds are dropped, after joining.
    Returns {"turns": [{"start", "end", "speaker"}], "speakers": [{"id", "seconds", "turns"}]}. Turns of different speakers may overlap
    (people talking over each other); they are kept as they are.
    """
    order: Dict[str, int] = {}
    for t in sorted(raw, key=lambda x: (x["start"], x["end"])):
        order.setdefault(str(t["who"]), len(order) + 1)
    per: Dict[int, List[List[float]]] = {}
    for t in sorted(raw, key=lambda x: (x["start"], x["end"])):
        s = order[str(t["who"])]
        if s > MAX_SPEAKERS:
            continue
        lst = per.setdefault(s, [])
        if lst and t["start"] - lst[-1][1] < merge_gap:
            lst[-1][1] = max(lst[-1][1], t["end"])
        else:
            lst.append([float(t["start"]), float(t["end"])])
    turns = [{"start": round(a, 3), "end": round(b, 3), "speaker": s} for s, lst in per.items() for a, b in lst if b - a >= min_turn]
    turns.sort(key=lambda t: (t["start"], t["end"]))
    speakers = []
    for s in sorted({t["speaker"] for t in turns}):
        mine = [t for t in turns if t["speaker"] == s]
        speakers.append({"id": s, "seconds": round(sum(t["end"] - t["start"] for t in mine), 2), "turns": len(mine)})
    # number again after dropping: a speaker whose every turn was too short is gone, the rest keep their order
    renumber = {sp["id"]: i + 1 for i, sp in enumerate(speakers)}
    return {"turns": [{**t, "speaker": renumber[t["speaker"]]} for t in turns], "speakers": [{**sp, "id": renumber[sp["id"]]} for sp in speakers]}


def _key(path: Path) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}|v1".encode()).hexdigest()[:16]


def diarize(path: Path, cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Who speaks when in a media file: {"turns", "speakers", "duration"} (seconds of that file). Raises RuntimeError with a plain
    message when the program or model is missing or fails."""
    if not available():
        raise RuntimeError("The speaker model is not installed (engines/nemo-speech and models/ai/ears/Nemotron-3-Diarization.q8_0.gguf).")
    cache_dir = Path(cache_dir) if cache_dir else CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    saved = cache_dir / f"speakers_{_key(path)}.json"
    if saved.is_file():
        try:
            return json.loads(saved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if "audio" not in probe.stdout:
        raise RuntimeError("This file has no sound, so there is no one to hear.")
    wav = cache_dir / f"speakers_{_key(path)}.wav"
    rttm = cache_dir / f"speakers_{_key(path)}.rttm"
    try:
        done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(wav)], capture_output=True, text=True, timeout=900)
        if done.returncode != 0 or not wav.is_file():
            raise RuntimeError("Could not read the sound of this file: " + done.stderr[-200:])
        rttm.unlink(missing_ok=True)
        run = subprocess.run([str(binary()), "diarize", str(wav), "--model", str(MODEL_FILE), "--device", "cpu", "--format", "rttm", "--output", str(rttm), "--force"],
                             capture_output=True, text=True, timeout=3600)
        if run.returncode != 0 or not rttm.is_file():
            raise RuntimeError("The speaker model could not listen to this file: " + (run.stderr or run.stdout)[-300:])
        result = clean_turns(parse_rttm(rttm.read_text(encoding="utf-8")))
        seconds = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)], capture_output=True, text=True).stdout or 0)
        result["duration"] = round(seconds, 2)
    finally:
        wav.unlink(missing_ok=True)
        rttm.unlink(missing_ok=True)
    tmp = saved.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(saved)
    return result
