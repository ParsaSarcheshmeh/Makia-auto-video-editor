#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for finding who speaks when (manual/speakers.py): reading and tidying the runtime's turns, and, when the speaker model and two
Persian voices are on this computer, a real recording of two voices taking turns."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path

os.environ["VS_NO_SEED"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from manual import speakers, speech  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="speakers_test_"))
RTTM = """SPEAKER f 1 5.000 4.000 <NA> <NA> speaker_1 <NA> <NA>
SPEAKER f 1 0.000 4.500 <NA> <NA> speaker_0 <NA> <NA>
SPEAKER f 1 9.200 3.000 <NA> <NA> speaker_0 <NA> <NA>
SPEAKER f 1 4.600 0.100 <NA> <NA> speaker_1 <NA> <NA>
SPEAKER f 1 13.000 0.2 <NA> <NA> speaker_3 <NA> <NA>
SPEAKER f 1 12.4 2.0 <NA> <NA> speaker_0 <NA> <NA>
not a turn line
"""


def test_rttm_is_read_and_tidied() -> None:
    raw = speakers.parse_rttm(RTTM)
    assert len(raw) == 6 and raw[0]["who"] == "speaker_0" and raw[0]["start"] == 0.0 and raw[-1]["start"] == 13.0 and raw[-1]["end"] == 13.2, raw
    got = speakers.clean_turns(raw)
    # speaker_0 spoke first, so it is speaker 1; 4.6 + 0.1 s of speaker_1 joins the turn that starts at 5.0 (gap 0.3 < 0.4)
    assert [(t["speaker"], t["start"], t["end"]) for t in got["turns"]] == [(1, 0.0, 4.5), (2, 4.6, 9.0), (1, 9.2, 14.4)], got["turns"]
    assert [(s["id"], s["turns"]) for s in got["speakers"]] == [(1, 2), (2, 1)]
    assert abs(got["speakers"][0]["seconds"] - (4.5 + 5.2)) < 0.01
    # a speaker whose only turn is a blip disappears and the rest keep their numbers
    only = speakers.clean_turns([{"start": 0, "end": 2, "who": "a"}, {"start": 3, "end": 3.1, "who": "b"}, {"start": 4, "end": 6, "who": "c"}])
    assert [(t["speaker"], t["start"]) for t in only["turns"]] == [(1, 0), (2, 4)]
    assert speakers.clean_turns([])["turns"] == []
    # people talking over each other keep both turns
    over = speakers.clean_turns([{"start": 0, "end": 5, "who": "a"}, {"start": 3, "end": 6, "who": "b"}])
    assert len(over["turns"]) == 2


def say(text: str, voice: str) -> np.ndarray:
    out = speech.say(text, voice, TMP)
    with wave.open(out["path"], "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        rate = w.getframerate()
    idx = np.linspace(0, len(data) - 1, int(len(data) * 16000 / rate))
    return np.interp(idx, np.arange(len(data)), data).astype(np.float32)


def test_two_voices_taking_turns() -> None:
    voices = [v for v in speech.VOICES if speech.installed(v) and speech.VOICES[v][1] == "fa"]
    if len(voices) < 2 or not speech.engine_ready() or not speakers.available():
        print("  (the speaker model or two Persian voices are not on this computer: skipped the two-voice check)")
        return
    a, b = voices[0], voices[1]
    gap = np.zeros(int(0.6 * 16000), dtype=np.float32)
    lines = [(a, "سلام به همه، امروز می‌خوام درباره غذای سالم صحبت کنم."), (b, "خیلی ممنون که دعوتم کردید، من هم خوشحالم که اینجا هستم."),
             (a, "اول از همه باید بدونیم که چی می‌خوریم و چرا."), (b, "درسته، ما هر روز چیزهایی می‌خوریم که اصلا نمی‌دونیم توشون چیه.")]
    parts, bounds, t = [], [], 0.0
    for voice, text in lines:
        x = say(text, voice)
        parts += [x, gap]
        bounds.append((voice, t, t + len(x) / 16000))
        t += (len(x) + len(gap)) / 16000
    audio = np.concatenate(parts)
    path = TMP / "talk.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    result = speakers.diarize(path, TMP / "cache")
    assert len(result["speakers"]) == 2, result
    # each sentence belongs to one person, the first voice is speaker 1, and the same voice is the same number each time
    who = []
    for voice, a0, b0 in bounds:
        inside = [x for x in result["turns"] if x["start"] < b0 - 0.3 and x["end"] > a0 + 0.3]
        total = {s: sum(min(b0, x["end"]) - max(a0, x["start"]) for x in inside if x["speaker"] == s) for s in (1, 2)}
        who.append(max(total, key=total.get))
    assert who[0] == who[2] == 1 and who[1] == who[3] == 2, (who, result["turns"])
    again = speakers.diarize(path, TMP / "cache")
    assert again == result and (TMP / "cache").glob("speakers_*.json"), "the second ask comes from the saved file"


def main() -> None:
    try:
        test_rttm_is_read_and_tidied()
        test_two_voices_taking_turns()
        print("speaker checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
