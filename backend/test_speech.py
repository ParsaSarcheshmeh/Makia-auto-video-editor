#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for text to speech (manual/speech.py). The pieces that need no voice always run; if a voice has been downloaded,
a real line is spoken and its length and pace are checked. Nothing is downloaded by this test."""
from __future__ import annotations

import shutil
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import download  # noqa: E402
from manual import speech  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="speech_test_"))


def expect_error(fn, words: str) -> None:
    try:
        fn()
    except ValueError as exc:
        assert words in str(exc), (words, str(exc))
        return
    raise AssertionError(f"expected an error mentioning {words!r}")


def test_catalog_and_rules() -> None:
    state = speech.status()
    assert state["engine"] in (True, False) and len(state["voices"]) >= 4
    assert {v["language"] for v in state["voices"]} == {"fa", "en"}
    for vid, (_, _, folder, mb) in speech.VOICES.items():
        assert download._host_ok(f"{speech.BASE}{folder}/{vid}.onnx"), "voices come only from an allowed address"
        assert vid.startswith(folder.split("/")[1]) and mb > 10
    expect_error(lambda: speech.install("../../etc/passwd"), "not in the list")
    expect_error(lambda: speech.say("", "fa_IR-amir-medium", TMP), "Write what")
    expect_error(lambda: speech.say("x" * (speech.MAX_CHARS + 1), "fa_IR-amir-medium", TMP), "too long")
    expect_error(lambda: speech.say("salam", "nobody", TMP), "not in the list")
    for vid in speech.VOICES:
        if not speech.installed(vid) and speech.engine_ready():
            expect_error(lambda v=vid: speech.say("salam", v, TMP), "Download this voice first")
            break


def test_a_real_voice_speaks() -> None:
    ready = [v for v in speech.VOICES if speech.installed(v)]
    if not ready or not speech.engine_ready():
        print("  (no voice downloaded: skipped the spoken checks)")
        return
    vid = ready[0]
    text = "سلام دنیا، این یک آزمایش است." if speech.VOICES[vid][1] == "fa" else "Hello world, this is a test of the voice."
    normal = speech.say(text, vid, TMP)
    fast = speech.say(text, vid, TMP, speed=1.6)
    slow = speech.say(text, vid, TMP, speed=0.7)
    assert 1.0 < normal["duration"] < 12, normal
    assert fast["duration"] < normal["duration"] < slow["duration"], (fast["duration"], normal["duration"], slow["duration"])
    with wave.open(normal["path"], "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() >= 16000
        frames = w.readframes(w.getnframes())
    assert max(abs(int.from_bytes(frames[i:i + 2], "little", signed=True)) for i in range(0, min(len(frames), 200000), 2)) > 1500, "it is not silence"


def main() -> None:
    try:
        test_catalog_and_rules()
        test_a_real_voice_speaks()
        print("speech checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
