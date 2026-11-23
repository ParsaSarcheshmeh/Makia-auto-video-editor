#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for hearing the spoken language (spoken_language.py) and how Auto Edit settles its language (pipeline._hear_language).

The rules (where to listen, when a guess may override the page) always run. When Whisper small and a Piper voice are on this
machine, a real spoken Persian sentence is also heard and must come out as Persian, and silence must give no guess.
Everything runs on the processor; nothing is downloaded."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import spoken_language as sl  # noqa: E402
from auto import pipeline  # noqa: E402
from auto.options import Options  # noqa: E402
from manual import speech  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="spoken_language_test_"))


def test_where_it_listens() -> None:
    assert sl.starts(20) == [0.0], "a short file is heard once, from the start"
    assert sl.starts(45) == [0.0], "up to one and a half windows: still once"
    assert sl.starts(300) == [0.0, 100.0, 200.0]
    late = sl.starts(70)
    assert late[0] == 0.0 and all(s + sl.WINDOW <= 70 + 1e-6 for s in late), "never listens past the end"


def _fake(language: str, probability: float):
    return lambda _path, *a, **k: sl.Guess(language, probability, {language: probability})


def test_the_page_or_the_sound_decides() -> None:
    real = sl.guess_file
    video = TMP / "any.mp4"
    try:
        # Persian heard, page says English, "detect" on: the sound wins and the report says so.
        sl.guess_file = _fake("fa", 0.98)
        o = Options.from_dict({"language": "en", "language_auto": True})
        info = pipeline._hear_language(video, o)
        assert o.language == "fa" and info["used"] == "fa" and info["from"] == "audio" and "Persian" in info["note"], info

        # Same, but the person chose English by hand: English is kept, and a note points at the mismatch.
        o = Options.from_dict({"language": "en", "language_auto": False})
        info = pipeline._hear_language(video, o)
        assert o.language == "en" and info["from"] == "setting" and "sounds like Persian" in info["note"], info

        # Music or noise (an unsure guess) never overrides anything and adds no note.
        sl.guess_file = _fake("en", 0.34)
        o = Options.from_dict({"language": "fa", "language_auto": True})
        info = pipeline._hear_language(video, o)
        assert o.language == "fa" and info["from"] == "setting" and "note" not in info, info

        # Nothing heard (no model, no sound): the page's language stays.
        sl.guess_file = lambda *_a, **_k: None
        o = Options.from_dict({"language": "de", "language_auto": True})
        info = pipeline._hear_language(video, o)
        assert o.language == "de" and info["heard"] is None and "note" not in info, info

        # Agreement: nothing changes, no note; with "detect" on the report says the sound confirmed it.
        sl.guess_file = _fake("fa", 0.99)
        o = Options.from_dict({"language": "fa", "language_auto": True})
        info = pipeline._hear_language(video, o)
        assert o.language == "fa" and info["from"] == "audio" and "note" not in info, info
    finally:
        sl.guess_file = real

    assert Options.from_dict({}).language_auto is False, "old saved options and other callers keep the language they send"


def test_real_speech_and_silence() -> None:
    if not sl.available():
        print("  (Whisper small is not on this machine: skipped the listening checks)")
        return
    silent = TMP / "silent.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "4", str(silent)], check=True)
    assert sl.guess_file(silent) is None, "silence is no language"

    voices = [v for v, spec in speech.VOICES.items() if spec[1] == "fa" and speech.installed(v)]
    if not voices or not speech.engine_ready():
        print("  (no Persian Piper voice: skipped the spoken check)")
        return
    said = speech.say("سلام، امروز درباره‌ی غذاهای مناسب برای روزهای اول بیماری صحبت می‌کنیم و می‌گوییم چه چیزهایی بخوریم.",
                      voices[0], TMP, steady=True)
    clip = Path(said["path"])
    video = TMP / "lesson.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=160x120:d=8", "-i", str(clip),
                    "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video)], check=True)
    guess = sl.guess_file(video)
    assert guess is not None and guess.language == "fa" and guess.probability >= pipeline.LANGUAGE_SURE, guess
    assert sl.guess_file(video) is guess, "the same file is not listened to twice"


def main() -> None:
    try:
        test_where_it_listens()
        test_the_page_or_the_sound_decides()
        test_real_speech_and_silence()
        print("spoken language checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
