"""A second opinion on the cuts the tighten step is not sure of.

The scanner (manual/tidy.py) marks each thing it finds "high" or "medium". Auto Edit is not reviewed cut by cut, so only the
"high" ones are cut. This module lets the Auto Edit model settle the "medium" ones instead of throwing them all away:

* **A thinking sound the detector half-heard** (kind "filler" / "stretch"): the model listens to the two seconds around it and
  answers yes or no to "is there a hesitation sound here?". Measured on real recordings it said yes to 17 of 24 thinking
  sounds and stayed under 0.07 on plain speech, so it is a tie-breaker, never the detector: it only ever sees moments the
  detector already pointed at.
* **A sentence said twice** (kind "retake"): the model reads both takes and answers "does the second contain everything the
  first says?". On real retakes it was above 0.9 for most and under 0.06 for sentences that only look alike. It can confirm a
  medium one and veto a high one. A first take that has words the second lacks (`lost`) is never cut here, whatever the
  model says: it is listed for the Review tab instead.

Every answer goes into the job's ledger. Without a model nothing is changed.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import brain
from .decisions import Ledger

RATE = 16000
AROUND = 1.0                 # seconds of sound given to the model on each side of the moment
HEARD = 0.5                  # "yes, a hesitation sound" at or above this cuts a medium thinking sound
SAME = 0.7                   # "the second take has everything" at or above this cuts a medium second take
NOT_SAME = 0.1               # ... and below this even a sure-looking one is left for the user

_HESITATION = ("Listen to the whole recording. Does the speaker make a hesitation sound with no meaning, such as «اِ», «امم», «اوم», «اه», «ممم», "
               "«ایی», um or uh, between or inside words?")
_HESITATION_ANY = "Listen to the whole recording. Does the speaker make a hesitation sound with no meaning, such as um, uh, er or a drawn-out vowel, between or inside words?"
_COVERS = "Does the second sentence contain everything the first one says (the same words or the same meaning, maybe corrected or with more added)?"


def _clip(audio: np.ndarray, start: float, end: float) -> bytes:
    import soundfile as sf

    mid = (start + end) / 2
    piece = audio[int(max(0.0, mid - AROUND) * RATE): int((mid + AROUND) * RATE)]
    buf = io.BytesIO()
    sf.write(buf, piece, RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def hesitation(audio: np.ndarray, start: float, end: float, ledger: Optional[Ledger] = None, language: str = "fa") -> Optional[float]:
    """How sure the model is that a hesitation sound is heard around [start, end] (None without a model)."""
    d = brain.yes_no("cut.filler", f"{start:.2f}", "The recording is a few seconds of someone talking.",
                     _HESITATION if (language or "fa").startswith("fa") else _HESITATION_ANY, ledger=ledger,
                     audios=[_clip(audio, start, end)], language=language, note=f"{start:.2f}-{end:.2f}s")
    return None if d is None else d.p_yes()


def same_sentence(first: str, second: str, ledger: Optional[Ledger] = None, language: str = "fa") -> Optional[float]:
    """How sure the model is that `second` says everything `first` does (None without a model)."""
    state = ("A person recording a video said these two things one after the other. Speech recognition wrote them down, so some words are misspelled.\n"
             f"First: «{first[:400]}»\nSecond: «{second[:400]}»")
    d = brain.yes_no("cut.retake", first[:40], state, _COVERS, ledger=ledger, language=language, note=first[:80])
    return None if d is None else d.p_yes()


def settle(items: List[Dict[str, Any]], audio: Optional[np.ndarray], ledger: Optional[Ledger] = None, language: str = "fa") -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """The scanner's items with the doubtful ones decided: each asked item gets `judged` (the model's probability) and its
    `confidence` becomes "high" (cut it) or stays / becomes "medium". Returns the items and a count of what happened."""
    counts = {"asked": 0, "fillers_confirmed": 0, "retakes_confirmed": 0, "retakes_vetoed": 0}
    out: List[Dict[str, Any]] = []
    heard = lambda it: it.get("kind") in ("filler", "stretch") and it.get("confidence") == "medium" and audio is not None and len(audio)  # noqa: E731
    again = lambda it: it.get("kind") == "retake" and not it.get("lost")  # noqa: E731

    def ask(it: Dict[str, Any]) -> Optional[float]:
        if heard(it):
            return hesitation(audio, float(it["start"]), float(it["end"]), ledger, language)
        return same_sentence(str(it.get("removed") or ""), str(it.get("kept") or ""), ledger, language)

    # Every doubtful item is its own question, so they are asked together; what each answer means is settled below, in order.
    doubtful = [it for it in items if heard(it) or again(it)]
    answers = dict(zip(map(id, doubtful), brain.together(ask, doubtful)))
    for item in items:
        it = dict(item)
        kind, medium = it.get("kind"), it.get("confidence") == "medium"
        if heard(item):
            p = answers[id(item)]
            if p is not None:
                counts["asked"] += 1
                it["judged"] = round(p, 3)
                if p >= HEARD:
                    it["confidence"] = "high"
                    counts["fillers_confirmed"] += 1
        elif again(item):
            p = answers[id(item)]
            if p is not None:
                counts["asked"] += 1
                it["judged"] = round(p, 3)
                if medium and p >= SAME:
                    it["confidence"] = "high"
                    counts["retakes_confirmed"] += 1
                elif not medium and p < NOT_SAME:
                    it["confidence"] = "medium"
                    counts["retakes_vetoed"] += 1
        out.append(it)
    return out, counts
