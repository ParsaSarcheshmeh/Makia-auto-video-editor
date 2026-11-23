#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for finding dead air and hiccups (manual/tidy.py). Hiccups are checked on word lists with times; dead air on real
sound: a Persian voice (when one is downloaded) with silences and room noise put between the sentences."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from manual import speech, tidy  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="tidy_test_"))


def words(spec: str, start: float = 0.0, step: float = 0.35, pauses: Dict[int, float] | None = None) -> List[Dict[str, Any]]:
    """Words with times: each lasts 0.3 s, `step` apart, with extra pauses (seconds) before the word at the given index."""
    out: List[Dict[str, Any]] = []
    t = start
    for i, text in enumerate(spec.split()):
        t += (pauses or {}).get(i, 0.0)
        out.append({"id": f"w{i}", "text": text, "start": round(t, 3), "end": round(t + 0.3, 3)})
        t += step
    return out


def cut(ws: List[Dict[str, Any]], **kw: Any) -> List[Dict[str, Any]]:
    return tidy.find_hiccups(ws, **kw)


def removed(ws: List[Dict[str, Any]], **kw: Any) -> List[str]:
    return [h["removed"] for h in cut(ws, **kw)]


def test_a_repeated_phrase_after_a_pause_is_a_hiccup() -> None:
    ws = words("من فکر می‌کنم من فکر می‌کنم که این درسته", pauses={3: 0.5})
    found = cut(ws)
    assert [h["removed"] for h in found] == ["من فکر می‌کنم"], found
    h = found[0]
    assert h["kept"] == "من فکر می‌کنم" and h["confidence"] == "high" and h["kind"] == "restart"
    assert ws[0]["start"] - 0.05 <= h["start"] <= ws[0]["start"] and ws[3]["start"] - 0.1 <= h["end"] < ws[3]["start"], h
    # the cut lies between the end of what comes before and the start of the repeat: nothing the speaker says well is touched
    assert h["end"] <= ws[3]["start"]


def test_the_flawed_first_try_with_one_wrong_word_is_a_hiccup() -> None:
    ws = words("امروز می‌خوام درباره غذا حرف بزنم امروز می‌خوام درباره غذای سالم حرف بزنم", pauses={6: 0.6})
    found = cut(ws)
    assert len(found) == 1 and found[0]["removed"].startswith("امروز می‌خوام درباره غذا"), found
    assert found[0]["removed"].endswith("بزنم") or found[0]["kept"].startswith("امروز")


def test_a_word_broken_off_and_said_again() -> None:
    ws = words("ما باید خیلی مراق مراقب باشیم", pauses={4: 0.3})
    found = cut(ws)
    assert [h["removed"] for h in found] == ["مراق"] and found[0]["confidence"] == "high" and found[0]["kind"] == "stutter", found
    ws = words("و بعد ب ب بعدش رفتیم", pauses={})
    assert [h["removed"] for h in cut(ws)] == ["ب", "ب"], cut(ws)


def test_two_word_restart_and_chains() -> None:
    ws = words("می‌خوام می‌خوام بگم که این این موضوع مهمه", pauses={1: 0.3, 5: 0.3})
    assert removed(ws) == ["می‌خوام", "این"], cut(ws)
    ws = words("بعد از اون بعد از اون بعد از اون رفتیم خونه", pauses={3: 0.3, 6: 0.3})
    assert removed(ws) == ["بعد از اون", "بعد از اون"], cut(ws)


def test_ordinary_speech_is_left_alone() -> None:
    for spec, pauses in [
        ("خیلی خیلی خوب بود", {}),                      # emphasis, no pause
        ("من اومدم من رفتم بیرون", {}),                  # same first word, different sentence
        ("من اومدم و من رفتم", {2: 0.2}),
        ("این کار رو می‌کنم و اون کار رو هم می‌کنم", {}),  # a phrase that comes back much later
        ("بله بله", {}),
        ("سلام به همه خوش اومدید", {}),
    ]:
        assert cut(words(spec, pauses=pauses), fillers=False) == [], (spec, cut(words(spec, pauses=pauses), fillers=False))
    assert cut([]) == [] and cut(words("سلام")) == []


def test_filler_sounds_and_limits() -> None:
    ws = words("خب اوم من فکر می‌کنم", pauses={1: 0.2})
    found = cut(ws)
    assert [h["kind"] for h in found] == ["filler"] and found[0]["removed"] == "اوم"
    assert cut(ws, fillers=False) == []
    far = words("من فکر می‌کنم " + "بعد از اون خیلی چیزها گفتم و رفتم " + "من فکر می‌کنم که", pauses={})
    assert cut(far, fillers=False) == [], "a phrase that returns many words later is not a hiccup"
    slow = words("من فکر می‌کنم من فکر می‌کنم", pauses={3: 4.0})
    assert cut(slow) == [], "a pause of several seconds is a new thought, not a stumble"


def test_ranges_merge() -> None:
    assert tidy.merge_ranges([(5, 6), (1, 2), (1.5, 3), (6, 7)]) == [(1, 3), (5, 7)]
    assert tidy.merge_ranges([]) == []


def speak(text: str, voice: str, name: str) -> np.ndarray:
    out = speech.say(text, voice, TMP, steady=True)       # the same word must sound the same in every run: the checks below measure it
    with wave.open(out["path"], "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        rate = w.getframerate()
    if rate != tidy.RATE:
        idx = np.linspace(0, len(data) - 1, int(len(data) * tidy.RATE / rate))
        data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
    live = np.nonzero(np.abs(data) > 0.01)[0]  # the voice's own silence at either end is cut off, so where the speech starts and ends is exact
    return data[live[0]: live[-1] + 1]


def test_dead_air_in_real_sound() -> None:
    voices = [v for v in speech.VOICES if speech.installed(v) and speech.VOICES[v][1] == "fa"]
    if not voices or not speech.engine_ready():
        print("  (no Persian voice downloaded: skipped the dead-air check on speech)")
        return
    rng = np.random.default_rng(1)
    a = speak("سلام به همه، امروز می‌خوام درباره غذای سالم صحبت کنم.", voices[0], "a")
    b = speak("اول از همه باید بدونیم که چی می‌خوریم.", voices[0], "b")
    sr = tidy.RATE
    quiet = lambda s: rng.normal(0, 0.0008, int(s * sr)).astype(np.float32)          # room tone, almost silent
    noisy = lambda s: (rng.normal(0, 0.012, int(s * sr)) * np.hanning(int(s * sr)) ** 0.2).astype(np.float32)  # a cough-level rumble that is not speech
    parts = [quiet(2.5), a, quiet(1.8), b, noisy(1.6), a, quiet(2.2)]
    audio = np.concatenate(parts)
    path = TMP / "dead.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    res = tidy.dead_air(path, min_gap=0.7, keep=0.3)
    cuts = res["cuts"]
    spans = []
    t = 0.0
    for p in parts:
        spans.append((t, t + len(p) / sr))
        t += len(p) / sr
    dead_ranges = [spans[0], spans[2], spans[4], spans[6]]
    assert len(cuts) == 4, (cuts, dead_ranges)
    for c, (lo, hi) in zip(cuts, dead_ranges):
        assert lo - 0.5 <= c["gap"][0] and c["gap"][1] <= hi + 0.3, (c, (lo, hi))
        assert c["end"] - c["start"] >= 0.5
    assert cuts[0]["kind"] == "start" and cuts[-1]["kind"] == "end" and cuts[1]["kind"] == "pause"
    for c in cuts:  # no cut touches speech
        for sp in (spans[1], spans[3], spans[5]):
            assert c["end"] <= sp[0] + 0.12 or c["start"] >= sp[1] - 0.12, (c, sp)
    assert res["seconds"] > 5.0 and res["has_audio"]
    # nothing is proposed for a recording with no long pause
    tight = np.concatenate([a, quiet(0.3), b])
    p2 = TMP / "tight.wav"
    with wave.open(str(p2), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(tight, -1, 1) * 32767).astype(np.int16).tobytes())
    assert tidy.dead_air(p2)["cuts"] == []
    silent = TMP / "none.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "4", str(silent)], check=True)
    only = tidy.dead_air(silent)
    assert len(only["cuts"]) == 1 and only["cuts"][0]["end"] - only["cuts"][0]["start"] > 3.5


def test_auto_edit_tightens_and_the_render_is_shorter() -> None:
    """Auto Edit's step: cuts for the long pauses and the certain hiccups, the hiccup's words dropped from the captions, and a real render that is shorter by the cuts."""
    voices = [v for v in speech.VOICES if speech.installed(v) and speech.VOICES[v][1] == "fa"]
    if not voices or not speech.engine_ready():
        print("  (no Persian voice downloaded: skipped the Auto Edit tighten check)")
        return
    from auto import pipeline, render

    rng = np.random.default_rng(2)
    sr = tidy.RATE
    a = speak("سلام به همه، امروز می‌خوام درباره غذای سالم صحبت کنم.", voices[0], "a")
    gap = (rng.normal(0, 0.0008, int(2.4 * sr))).astype(np.float32)
    audio = np.concatenate([a, gap, a])
    wav = TMP / "lesson.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    video = TMP / "lesson.mp4"
    total = len(audio) / sr
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=blue:s=180x320:d={total:.2f}:r=25", "-i", str(wav), "-shortest", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(video)], check=True)
    first_end = len(a) / sr
    ws = words("من فکر می‌کنم من فکر می‌کنم که درسته", start=first_end + 2.4 + 0.2, pauses={3: 0.5})
    caps = [{"id": "c1", "start": ws[0]["start"], "end": ws[-1]["end"], "text": " ".join(w["text"] for w in ws), "words": ws}]
    trimmed, cuts, report = pipeline.tighten(video, caps, verbatim=False)
    assert report["dead_air"] == 1 and report["hiccups"] == 1, report
    assert [w["text"] for w in trimmed[0]["words"]] == ["من", "فکر", "می‌کنم", "که", "درسته"], "the stumbled first try is gone from the subtitles"
    assert len(cuts) == 2 and report["seconds"] > 2.5, (cuts, report)
    out = TMP / "tight.mp4"
    project = {"video": str(video), "captions": trimmed, "overlays": [], "texts": [], "tracks": [], "preset": {}, "edit": {"trimStart": 0, "trimEnd": 0, "zooms": [], "volume": 1, "cuts": cuts, "output": {"format": "mp4", "resolution": "source", "fps": 0, "quality": "small"}}}
    render.render_video(project, out, total)
    got = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout)
    assert abs(got - (total - report["seconds"])) < 0.4, (got, total, report)


def hum(seconds: float, f0: float = 125.0, formants: Tuple[Tuple[float, float], ...] = ((500, 90), (1400, 120), (2500, 180))) -> np.ndarray:
    """A thinking sound («امممم»): a steady voiced tone with a vowel's formants and a faint vibrato, fading in and out."""
    sr = tidy.RATE
    t = np.arange(int(seconds * sr)) / sr
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.004 * np.sin(2 * np.pi * 5 * t)) / sr)
    out = np.zeros_like(t)
    for k in range(1, 28):
        amp = sum(np.exp(-(((k * f0) - fc) / bw) ** 2) for fc, bw in formants) + 0.02
        out += amp * np.sin(k * phase)
    out *= np.minimum(1.0, np.minimum(t / 0.04, (seconds - t) / 0.05))
    return (out / np.abs(out).max() * 0.3).astype(np.float32)


def voice() -> str | None:
    voices = [v for v in speech.VOICES if speech.installed(v) and speech.VOICES[v][1] == "fa"]
    return voices[0] if voices and speech.engine_ready() else None


def word_sound(text: str, name: str) -> np.ndarray:
    """One spoken word with the silence the voice puts around it trimmed off."""
    x = speak(text, voice(), name)
    live = np.flatnonzero(np.abs(x) > 0.02)
    return x[live[0]: live[-1] + 1] if len(live) else x


class Talk:
    """A recording built word by word so every word's true time is known. `whisper_early` moves a word's reported start earlier,
    the way Whisper does after a pause; `then(sound)` adds a sound with no word of its own."""

    def __init__(self) -> None:
        self.parts: List[np.ndarray] = []
        self.t = 0.0
        self.words: List[Dict[str, Any]] = []
        self.real: List[Tuple[float, float]] = []
        self.cache: Dict[str, np.ndarray] = {}

    def silence(self, seconds: float) -> "Talk":
        rng = np.random.default_rng(len(self.parts))
        self.parts.append(rng.normal(0, 0.0008, int(seconds * tidy.RATE)).astype(np.float32))
        self.t += seconds
        return self

    def say(self, text: str, early: float = 0.0, listed: bool = True, extra: np.ndarray | None = None) -> "Talk":
        if text not in self.cache:
            self.cache[text] = word_sound(text, f"w{len(self.cache)}")
        x = self.cache[text]
        if extra is not None:
            x = np.concatenate([x, extra])
        end = self.t + len(x) / tidy.RATE
        if listed:
            self.words.append({"id": f"w{len(self.words)}", "text": text, "start": round(max(0.0, self.t - early), 3), "end": round(end, 3)})
        self.real.append((self.t, end))
        self.parts.append(x)
        self.t = end
        return self

    def sound(self, x: np.ndarray) -> "Talk":
        self.parts.append(x)
        self.real.append((self.t, self.t + len(x) / tidy.RATE))
        self.t += len(x) / tidy.RATE
        return self

    def audio(self) -> np.ndarray:
        return np.concatenate(self.parts)


def test_thinking_sounds_are_found_in_the_sound_and_in_the_words() -> None:
    if not voice():
        print("  (no Persian voice downloaded: skipped the thinking-sound check)")
        return
    tk = Talk()
    tk.silence(0.3)
    for w in ("امروز", "می‌خوام"):
        tk.say(w).silence(0.07)
    start_h1 = tk.t
    tk.sound(hum(0.65)).silence(0.1)             # an «ummm» Whisper left out of the words
    tk.say("درباره").silence(0.07)
    tk.say("غذا").silence(0.07)
    fill_word_at = tk.t
    tk.sound(hum(0.5, f0=150, formants=((350, 70), (1000, 100), (2300, 160))))
    tk.words.append({"id": "wf", "text": "امممم", "start": round(fill_word_at, 3), "end": round(tk.t, 3)})  # one Whisper did write
    tk.silence(0.1)
    tk.say("صحبت").silence(0.07)
    tk.say("کنم").silence(0.4)
    res = tidy.scan(tk.audio(), tk.words, dead_air=False, hiccups=False)
    items = res["items"]
    fillers = [i for i in items if i["kind"] == "filler"]
    assert len(fillers) == 2, items
    for it, (lo, hi) in zip(fillers, [(start_h1, start_h1 + 0.65), (fill_word_at, fill_word_at + 0.5)]):
        assert it["confidence"] == "high"
        assert it["start"] <= lo + 0.2 and it["end"] >= hi - 0.2, (it, lo, hi)
        assert it["start"] >= lo - 0.2 and it["end"] <= hi + 0.2, (it, lo, hi)
    for w in tk.words:
        if w["text"] != "امممم":  # every real word is untouched
            for it in items:
                assert it["end"] <= w["start"] + 0.12 or it["start"] >= w["end"] - 0.12, (it, w)


def test_ordinary_speech_has_no_thinking_sounds() -> None:
    if not voice():
        return
    tk = Talk()
    for w in "سلام به همه امروز می‌خوام درباره غذای سالم صحبت کنم".split():
        tk.say(w).silence(0.08)
    items = tidy.scan(tk.audio(), tk.words, dead_air=False, hiccups=False)["items"]
    assert items == [], items


def test_a_drawn_out_sound_is_shortened_not_deleted() -> None:
    if not voice():
        return
    tk = Talk().silence(0.3).say("و").silence(0.07)
    tk.say("خیلی", extra=hum(0.9, f0=140)).silence(0.08)
    tk.say("خوب").silence(0.3)
    items = [i for i in tidy.scan(tk.audio(), tk.words, dead_air=False, hiccups=False)["items"] if i["kind"] == "stretch"]
    assert len(items) == 1 and items[0]["confidence"] == "high", items
    word = next(w for w in tk.words if w["text"] == "خیلی")
    assert word["start"] < items[0]["start"] and items[0]["end"] <= word["end"] + 0.05
    assert items[0]["end"] - items[0]["start"] > 0.45, "most of the held sound goes"
    assert items[0]["start"] - word["start"] >= 0.2, "the word itself stays"


def test_whispers_early_starts_do_not_hide_pauses_or_hiccups() -> None:
    """Whisper starts a word as the pause before it ends in its own timing. With the words fitted to the sound the pause is real again."""
    if not voice():
        return
    tk = Talk().silence(0.2)
    for w in ("من", "فکر", "می‌کنم"):
        tk.say(w).silence(0.07)
    tk.silence(0.7)
    for i, w in enumerate(("من", "فکر", "می‌کنم")):
        tk.say(w, early=0.65 if i == 0 else 0.0).silence(0.07)
    tk.say("که").silence(0.07)
    tk.say("درسته").silence(0.4)
    res = tidy.scan(tk.audio(), tk.words, dead_air=False, fillers=False)
    hic = [i for i in res["items"] if i["kind"] == "restart"]
    assert len(hic) == 1 and hic[0]["confidence"] == "high", res["items"]
    second = tk.words[3]
    assert hic[0]["end"] <= second["start"] + 0.7, hic
    first = tk.real[0][0]
    assert abs(hic[0]["start"] - first) < 0.15, (hic, first)
    assert hic[0]["end"] > tk.real[2][1], "the whole first try goes"
    assert hic[0]["end"] < tk.real[3][0], "the retry stays"


def test_pauses_inside_speech_and_quick_cuts() -> None:
    if not voice():
        return
    tk = Talk().silence(0.2)
    for w in "امروز می‌خوام".split():
        tk.say(w).silence(0.08)
    tk.silence(0.75)
    for w in "درباره غذا".split():
        tk.say(w).silence(0.08)
    tk.silence(0.45)
    tk.say("صحبت").silence(0.08).say("کنم").silence(0.2)
    pauses = [i for i in tidy.scan(tk.audio(), tk.words, hiccups=False, fillers=False, min_gap=0.4, keep=0.15)["items"] if i["kind"] == "pause"]
    assert len(pauses) == 2, pauses
    assert pauses[0]["end"] - pauses[0]["start"] > 0.2
    for c in pauses:  # no word is touched
        for a, b in tk.real:
            assert c["end"] <= a + 0.02 or c["start"] >= b - 0.02, (c, (a, b))


def test_cuts_do_not_click() -> None:
    """A tone with two pieces cut out of it: the pieces meet at different phases, which a plain select turns into a click. The join must
    stay as smooth as the tone itself."""
    from auto import render

    sr = 44100
    t = np.arange(int(4.0 * sr)) / sr
    tone = (0.8 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wav = TMP / "tone.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((tone * 32767).astype(np.int16).tobytes())
    video = TMP / "tone.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:d=4:r=25", "-i", str(wav), "-shortest", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(video)], check=True)
    out = TMP / "tone_cut.mp4"
    project = {"video": str(video), "captions": [], "overlays": [], "texts": [], "tracks": [], "preset": {}, "edit": {"trimStart": 0, "trimEnd": 0, "zooms": [], "volume": 1, "cuts": [[1.003, 1.5], [2.2, 2.9]], "output": {"format": "mp4", "resolution": "source", "fps": 0, "quality": "small"}}}
    render.render_video(project, out, 4.0)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vn", "-ac", "1", "-ar", "44100", "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    assert abs(len(x) / sr - (4.0 - 0.497 - 0.7)) < 0.15, len(x) / sr
    assert float(np.max(np.abs(np.diff(x)))) < 0.12, "a jump in the sound where two pieces were joined (a click)"


def test_the_verbatim_listen_is_used_cached_and_falls_back() -> None:
    """scan_file asks for a word-by-word transcript, keeps it for the next scan of the same file, and uses the given words if listening fails."""
    import types

    import transcriber
    from manual import verbatim

    calls: List[Dict[str, Any]] = []

    class Fake:
        def __init__(self, model_size: str = "small", device: str = "cuda") -> None:
            self.size = model_size

        def transcribe(self, path: Any, cache: Any, **kw: Any) -> Any:
            calls.append({"size": self.size, **kw})
            w = types.SimpleNamespace
            words_ = [w(text="آیا", start=0.5, end=0.8), w(text="می‌دونید", start=0.9, end=1.4), w(text="آیا", start=2.0, end=2.3), w(text="می‌دونید", start=2.4, end=2.9)]
            return w(captions=[w(words=words_)])

    real = transcriber.VideoTranscriber
    transcriber.VideoTranscriber = Fake  # type: ignore[misc]
    old_cache = verbatim.CACHE
    verbatim.CACHE = TMP / "vcache"
    try:
        media = TMP / "some.wav"
        sr = tidy.RATE
        rng = np.random.default_rng(3)
        with wave.open(str(media), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((rng.normal(0, 0.0008, 4 * sr) * 32767).astype(np.int16).tobytes())
        first = verbatim.words(media, "fa")
        again = verbatim.words(media, "fa")
        assert first == again and len(calls) == 1, "the second ask is answered from the saved file"
        assert "اوم" in calls[0]["initial_prompt"] and calls[0]["auto_emoji"] is False
        res = tidy.scan_file(media, [], verbatim=True, dead_air=False, fillers=False)
        assert res["notes"] == [] and len(calls) == 1
        # listening that fails leaves the given words in charge and says so
        class Broken(Fake):
            def transcribe(self, *a: Any, **k: Any) -> Any:
                raise RuntimeError("no graphics card")

        transcriber.VideoTranscriber = Broken  # type: ignore[misc]
        other = TMP / "other.wav"
        shutil.copy(media, other)
        given = [{"id": "g", "text": "x", "start": 0.1, "end": 0.3}]
        res = tidy.scan_file(other, given, verbatim=True, dead_air=False, fillers=False)
        assert res["notes"] and "no graphics card" in res["notes"][0]
    finally:
        transcriber.VideoTranscriber = real  # type: ignore[misc]
        verbatim.CACHE = old_cache


def test_the_filled_pause_model_plumbing() -> None:
    """The model itself is replaced by a stand-in that says "filled pause" for a chosen stretch: what is checked is the code around it
    (input features, pieces, runs of frames, and how its answer is joined with the words and the measuring)."""
    from manual import ear

    # the input the network was trained on: 160 numbers per 20 ms, normalised
    audio = np.random.default_rng(5).normal(0, 0.05, 3 * tidy.RATE).astype(np.float32)
    f = ear.features(audio)
    assert f.shape == (149, 160) and abs(float(f.mean())) < 0.05 and abs(float(f.std()) - 1.0) < 0.1, f.shape
    # long recordings are cut into pieces of at most 20 s, at the quietest spot, covering everything exactly once
    long = np.concatenate([np.random.default_rng(6).normal(0, 0.1, 18 * tidy.RATE), np.zeros(tidy.RATE // 2), np.random.default_rng(7).normal(0, 0.1, 30 * tidy.RATE)]).astype(np.float32)
    pieces = ear._pieces(long)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(long) and all(b - a <= 20 * tidy.RATE for a, b in pieces) and all(p[1] == q[0] for p, q in zip(pieces, pieces[1:]))
    assert 18 * tidy.RATE <= pieces[0][1] <= 18.6 * tidy.RATE, "the cut falls in the quiet half second"
    # runs of frames: a one-frame dip is bridged, a short blip is dropped
    p = np.zeros(100, dtype=np.float32)
    p[10:20] = 0.9
    p[21:30] = 0.8      # 20 ms gap: one event 10..30
    p[60:62] = 0.95     # 40 ms: too short
    assert ear.events(p) == [(0.2, 0.6, 0.9)], ear.events(p)

    class Fake:
        def __init__(self, on: Tuple[float, float]) -> None:
            self.on = on

        def get_inputs(self) -> List[Any]:
            return [types.SimpleNamespace(name="input_features")]

        def run(self, _: Any, inputs: Dict[str, np.ndarray]) -> List[np.ndarray]:
            n = inputs["input_features"].shape[1]
            logits = np.zeros((1, n, 2), dtype=np.float32)
            logits[0, :, 0] = 4.0
            a, b = int(self.on[0] / ear.FRAME), int(self.on[1] / ear.FRAME)
            logits[0, a:b, 0], logits[0, a:b, 1] = -4.0, 4.0
            return [logits]

    import types

    old_session, old_available = ear._session, ear.available
    ear._session, ear.available = Fake((1.0, 1.15)), lambda: True
    try:
        found = ear.filled_pauses(audio)
        assert found and abs(found[0][0] - 1.0) < 0.03 and abs(found[0][1] - 1.15) < 0.03 and found[0][2] > 0.99, found
        # a short sound with no word: the measuring alone would drop it (under 0.22 s); with the model's word it is cut and marked heard
        fr = tidy.ac.analyse(audio)
        words_ = [{"id": "a", "text": "سلام", "start": 0.2, "end": 0.7}, {"id": "b", "text": "خوبی", "start": 1.4, "end": 1.9}]
        alone = tidy.fillers_in(fr, words_)
        with_ear = tidy.fillers_in(fr, words_, ear=found)
        assert alone == [] and len(with_ear) == 1 and with_ear[0]["kind"] == "filler" and with_ear[0]["heard"] is True, (alone, with_ear)
        assert with_ear[0]["start"] >= 0.7 and with_ear[0]["end"] <= 1.4, with_ear
        # a model that is not installed leaves a note and the rest still works
        ear.available = lambda: False
        quiet = TMP / "quiet.wav"
        with wave.open(str(quiet), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(tidy.RATE)
            w.writeframes((np.random.default_rng(8).normal(0, 0.0008, 3 * tidy.RATE) * 32767).astype(np.int16).tobytes())
        res = tidy.scan_file(quiet, [], dead_air=False, hiccups=False)
        assert res["ear"] is False and any("not installed" in n for n in res["notes"]), res
    finally:
        ear._session, ear.available = old_session, old_available


def test_a_word_written_over_silence_is_a_ghost_and_does_not_block_a_pause() -> None:
    if not voice():
        return
    tk = Talk().silence(0.2).say("سلام").silence(0.1)
    ghost_start = tk.t
    tk.silence(1.4)
    tk.words.append({"id": "ghost", "text": "و", "start": round(ghost_start + 0.3, 3), "end": round(ghost_start + 1.0, 3)})   # written over the quiet
    tk.say("خوبی").silence(0.3)
    path = TMP / "ghost.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(tidy.RATE)
        w.writeframes((np.clip(tk.audio(), -1, 1) * 32767).astype(np.int16).tobytes())
    assert tidy.ghost_ids(path, tk.words) == ["ghost"]
    pauses = [i for i in tidy.scan(tk.audio(), tk.words, hiccups=False, fillers=False)["items"] if i["kind"] == "pause"]
    assert len(pauses) == 1 and pauses[0]["end"] - pauses[0]["start"] > 0.8, pauses


def main() -> None:
    try:
        test_a_repeated_phrase_after_a_pause_is_a_hiccup()
        test_the_flawed_first_try_with_one_wrong_word_is_a_hiccup()
        test_a_word_broken_off_and_said_again()
        test_two_word_restart_and_chains()
        test_ordinary_speech_is_left_alone()
        test_filler_sounds_and_limits()
        test_ranges_merge()
        test_dead_air_in_real_sound()
        test_auto_edit_tightens_and_the_render_is_shorter()
        test_thinking_sounds_are_found_in_the_sound_and_in_the_words()
        test_ordinary_speech_has_no_thinking_sounds()
        test_a_drawn_out_sound_is_shortened_not_deleted()
        test_whispers_early_starts_do_not_hide_pauses_or_hiccups()
        test_pauses_inside_speech_and_quick_cuts()
        test_cuts_do_not_click()
        test_the_verbatim_listen_is_used_cached_and_falls_back()
        test_the_filled_pause_model_plumbing()
        test_a_word_written_over_silence_is_a_ghost_and_does_not_block_a_pause()
        print("tidy checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
