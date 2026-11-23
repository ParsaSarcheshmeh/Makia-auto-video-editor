"""Accurate subtitles for the studio: the Auto Edit transcript method, minus everything else.

Two Whisper builds and the small model's own ears each write the words; where they disagree, the small
model votes with calibrated probabilities (see `auto.transcript`). What the vote could not settle is
returned as a list of *doubtful words* with the alternatives, so the person fixes a handful of words
with one click instead of reading every line. Words the vote changed are returned too, so any of them can
be put back.

Returned word positions are looked up by time in the final captions, because captions are cut after the
words are decided and a word's index changes when words are merged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ai import subtitles as ai_subs
from auto import transcript
from auto.decisions import Ledger
from auto.options import Options

Progress = Optional[Callable[[float, str], None]]


def _locate(captions: List[Dict[str, Any]], t: float, text: str) -> Optional[Dict[str, Any]]:
    """The caption and word at time `t`: the closest start within a short window, preferring the same text."""
    best: Optional[tuple] = None
    for cap in captions:
        for word in cap.get("words") or []:
            gap = abs(float(word["start"]) - t)
            if gap > 0.35:
                continue
            rank = (word.get("text", "").strip(".,،؛:!؟?…") != text.strip(".,،؛:!؟?…"), gap)
            if best is None or rank < best[0]:
                best = (rank, cap, word)
    return {"caption_id": best[1]["id"], "word_id": best[2]["id"]} if best else None


def accurate(video: Path, work: Path, language: str, *, listen: bool = True, highlight: bool = True, density: float = 0.35, pacing: str = "rapid",
             ledger: Optional[Ledger] = None, progress: Progress = None) -> Dict[str, Any]:
    """Subtitles for `video` with the AI vote. Returns {captions, doubtful, fixed, topic, terms, sources, stats}."""
    say = lambda f, m: progress and progress(f, m)
    options = Options.from_dict({"language": language, "two_pass": True, "ai_correct": True, "listen_check": listen})
    result = transcript.transcribe(video, work, options, ledger or Ledger(), progress=lambda f, m: say(f * 0.9, m), pacing=pacing, source=video)
    captions: List[Dict[str, Any]] = result["captions"]
    if highlight and captions:
        say(0.92, "choosing the words to highlight")
        wav = work / "asr16.wav"
        try:
            captions = ai_subs.emphasize(captions, language, mode="auto", density=density, wav=wav if wav.exists() else None, replace=True)["captions"]
        except Exception:                      # highlighting is a nicety: plain subtitles are still the subtitles
            pass
    doubtful: List[Dict[str, Any]] = []
    for n, u in enumerate(result.get("unsure", [])):
        where = _locate(captions, u["t"], u["text"])
        if where:
            doubtful.append({"id": f"d{n}", **where, "t": u["t"], "text": u["text"], "options": u["options"], "probs": u["probs"]})
    fixed: List[Dict[str, Any]] = []
    for n, c in enumerate(result.get("changes", [])):
        where = _locate(captions, c["t"], c["after"])
        if where:
            fixed.append({"id": f"f{n}", **where, "t": c["t"], "before": c["before"], "after": c["after"], "p": c["p"], "heard_by": c["heard_by"]})
    say(1.0, "done")
    return {"captions": captions, "doubtful": doubtful, "fixed": fixed, "topic": result.get("topic", ""), "terms": result.get("terms", []),
            "sources": result.get("sources", []), "stats": result.get("stats", {}), "language": language}
