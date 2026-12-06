#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for Auto Edit that need no GPU and no downloaded model.

The small model is replaced by a scripted stand-in (`FakeBrain`), so what is tested is the
code around it: option clamping, the typed-decision rules, the picture cadence, the
word-vote gates, the noise-removal judge, job state on disk, the single-pass render and the
HTTP layer. Run:  python3 backend/test_auto.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["VS_NO_SEED"] = "1"
BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from auto import assets, audio_clean, brain, decisions, jobs, planner, render, transcript  # noqa: E402
from auto.options import Options  # noqa: E402
from transcriber import WordData  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="auto_test_"))


class FakeBrain:
    """Scripted replacement for `brain.decide`: `rules` maps a substring of the question/state to probabilities."""

    def __init__(self, rules: Optional[Dict[str, List[float]]] = None, default: Optional[List[float]] = None):
        self.rules, self.default, self.calls = rules or {}, default, []

    def __call__(self, kind, subject, state, question, options, *, ledger=None, **kw):
        self.calls.append((kind, question, options))
        probs = self.default if self.default and len(self.default) == len(options) else [1.0 / len(options)] * len(options)
        for needle, p in self.rules.items():
            if needle in question or needle in state or any(needle == o for o in options):
                probs = p if len(p) == len(options) else probs
        d = decisions.Decision(kind=kind, subject=subject, question=question, options=options, probs=list(probs), note=kw.get("note", ""))
        if ledger is not None:
            ledger.add(d)
        return d


def _caption(cid: str, start: float, words: List[str], per: float = 0.4) -> Dict[str, Any]:
    ws = [{"id": f"{cid}_w{i}", "text": w, "start": round(start + i * per, 3), "end": round(start + (i + 1) * per, 3), "confidence": 0.9} for i, w in enumerate(words)]
    return {"id": cid, "start": start, "end": ws[-1]["end"], "text": " ".join(words), "words": ws}


# ─────────────────────────────────────────────────────────────
def test_options_are_clamped() -> None:
    o = Options.from_dict({"image_min_gap": 1, "image_max_gap": 3, "emphasis_density": 9, "quality": "ultra", "denoise": "magic",
                           "image_retries": 99, "unknown_key": 1, "target_lufs": "abc", "music_volume": -3})
    assert o.image_min_gap == 4 and o.image_max_gap >= o.image_min_gap + 2, o
    assert o.emphasis_density == 0.8 and o.quality == "standard" and o.denoise == "ai"
    assert o.image_retries == 4 and o.target_lufs == -16.0 and o.music_volume == 0.02
    assert Options.from_dict(None) == Options()


def test_decision_verdicts() -> None:
    yes = decisions.Decision("k", "s", "q", ["yes", "no"], [0.9, 0.1])
    assert yes.verdict() == "yes" and yes.p_yes() == 0.9
    assert decisions.Decision("k", "s", "q", ["yes", "no"], [0.5, 0.5]).verdict() == "unsure"
    assert decisions.Decision("k", "s", "q", ["yes", "no"], [0.2, 0.8]).verdict() == "no"
    multi = decisions.Decision("k", "s", "q", ["a", "b", "c"], [0.5, 0.4, 0.1])
    assert multi.verdict() == "unsure" and multi.margin < decisions.MIN_MARGIN
    assert decisions.Decision("k", "s", "q", ["a", "b", "c"], [0.8, 0.1, 0.1]).verdict() == "a"
    ledger = decisions.Ledger()
    ledger.add(yes)
    ledger.add(multi)
    assert ledger.summary()["unsure"] == 1
    ledger.save(TMP / "d.jsonl")
    assert len((TMP / "d.jsonl").read_text().splitlines()) == 2


# ─────────────────────────────────────────────────────────────
def _units(n: int, step: float = 6.0) -> List[Dict[str, Any]]:
    return [{"i": i, "start": i * step, "end": i * step + 5.0, "text": f"جمله {i}", "words": [("جمله", i * step, i * step + 0.5)]} for i in range(n)]


def _cand(sentence: int, strength: str, concept: str) -> Dict[str, Any]:
    return {"sentence": sentence, "keyword": "جمله", "strength": strength, "concept": concept, "prompt": f"a clear photo of {concept} on a table, soft light"}


def test_picture_cadence() -> None:
    o = Options(image_min_gap=10, image_max_gap=25, image_seconds=4)
    duration = 100.0
    units = _units(16)
    cands = [_cand(i, "idea", f"concept{chr(97 + i) * 5}") for i in range(1, 16)]
    slots, _ = planner.select(cands, units, duration, o)
    assert slots, "no pictures chosen"
    marks = [0.0] + [s["start"] for s in slots] + [duration]
    assert all(b - a <= o.image_max_gap + 1 for a, b in zip(marks, marks[1:])), marks
    assert not planner.validate(slots, duration, o), planner.validate(slots, duration, o)
    assert all(a["end"] <= b["start"] for a, b in zip(slots, slots[1:]))
    assert slots[0]["start"] >= planner.EDGE_START and slots[-1]["end"] <= duration

    # explicit references each get a picture, even closer than the cadence minimum (but not flicker-close)
    explicit = [_cand(2, "explicit", "applesxxxx"), _cand(3, "explicit", "orangesyyy"), _cand(4, "explicit", "bananaszzz")]
    wide = _units(16, 8.0)       # sentences 8 s apart: farther than the flicker limit (MIN_SEPARATION)
    chosen, notes = planner.select(explicit, wide, 130.0, Options(image_min_gap=20, image_max_gap=60))
    assert len(chosen) == 3, (chosen, notes)
    crowded, notes = planner.select(explicit, units, duration, Options(image_min_gap=20, image_max_gap=60))     # 6 s apart: one is too close
    assert len(crowded) == 2 and any("too close" in n for n in notes), (crowded, notes)
    near = [_cand(2, "explicit", "applesxxxx"), {**_cand(2, "explicit", "pearsxxxxx"), "keyword": "جمله"}]
    one, _ = planner.select(near, units, duration, o)
    assert len(one) == 1, one      # same instant: only one picture

    # the presenter stays on screen: coverage is capped and the weakest (idea) pictures go first
    many = [_cand(i, "idea", f"thing{chr(97 + i) * 6}") for i in range(1, 15)] + [_cand(1, "explicit", "explicitttt")]
    capped, _ = planner.select(many, _units(16, 3.0), 48.0, Options(image_min_gap=4, image_max_gap=6, image_seconds=4))
    assert sum(s["end"] - s["start"] for s in capped) <= planner.MAX_COVERAGE * 48.0 + 0.01
    assert any(s["concept"] == "explicitttt" for s in capped)


def test_gap_filling() -> None:
    o = Options(image_min_gap=10, image_max_gap=25)
    units = _units(16)
    slots = [{"id": "img_01", "start": 3.0, "end": 7.0}]
    assert planner.open_gaps(slots, 100.0, o) == [(7.0 - 4.0, 100.0)] or planner.open_gaps(slots, 100.0, o)[0][1] == 100.0
    asked: List[str] = []

    def fake(system, user, schema, **kw):
        asked.append(user)
        return {"keyword": "جمله", "concept": "a wooden table", "prompt": "a wooden table with a single apple on it, sharp focus, plain wall"}, {}

    orig = brain.ask_json
    brain.ask_json = fake
    try:
        extra = planner.gap_candidates(slots, units, 100.0, o)
        assert extra and extra[0]["strength"] == "idea" and extra[0]["sentence"] > 1
        chosen, _ = planner.select([_cand(0, "explicit", "applesxxxx")] + extra, units, 100.0, o)
        assert any(c["concept"] == "a wooden table" for c in chosen)
        # an answer in Persian, or nothing usable, adds no candidate
        brain.ask_json = lambda *a, **k: ({"keyword": "x", "concept": "y", "prompt": "یک میز چوبی با سیب روی آن در اتاق"}, {})
        assert planner.gap_candidates(slots, units, 100.0, o) == []
        brain.ask_json = lambda *a, **k: (None, {"error": "down"})
        assert planner.gap_candidates(slots, units, 100.0, o) == []
    finally:
        brain.ask_json = orig


def test_keyword_time_and_zooms() -> None:
    unit = {"i": 0, "start": 10.0, "end": 16.0, "text": "x", "words": [("آیا", 10.0, 10.3), ("غذاهای", 11.0, 11.5), ("شور", 11.5, 12.0)]}
    assert planner._keyword_time(unit, "غذاهای") == 11.0
    assert planner._keyword_time(unit, "نامعلوم") == 10.0
    caps = [_caption("c1", 5.0, ["الف", "ب"]), _caption("c2", 30.0, ["الف", "ب"])]
    for c in caps:
        c["words"][0]["is_important"] = True
    slots = [{"start": 4.0, "end": 8.0}]
    zooms = planner.zoom_moments(caps, slots, 60.0, Options())
    assert zooms and all(z["start"] >= 0 for z in zooms)
    assert not any(z["start"] < 8.3 and z["end"] > 3.7 for z in zooms), "a zoom runs under a full-screen picture"
    assert planner.zoom_moments(caps, slots, 60.0, Options(zooms=False)) == []


# ─────────────────────────────────────────────────────────────
def test_word_comparison_gates() -> None:
    f = transcript._fold
    assert f("میپسندید؟") == f("می‌پسندید") and f("كتاب") == f("کتاب")
    assert transcript._register_key("ندارند") == transcript._register_key("ندارن")
    assert transcript._inflection_only("بتونن", "بتونم") and not transcript._inflection_only("طعم", "تعم")
    assert transcript._plausible("قضاهای", "غذاهای") and transcript._plausible("تعم", "طعم") and transcript._plausible("رتوبات", "رطوبات")
    assert not transcript._plausible("غذا", "درخت"), "unrelated words must never be offered as a fix"
    v = transcript.sound_variants("قضاهای")
    assert "غذاهای" in v and "قضاهای" not in v and len(v) <= 14, v


def test_candidates_gates() -> None:
    base = "آیا قضاهای شور رو که بتونن غذا بخورن ندارن".split()
    other = "آیا غذاهای شور رو که بتونم غذا بخورند ندارند".split()
    got = transcript.candidates_for(base, other)
    assert got.get(1) == ("غذاهای", 1), got
    assert 7 not in got and 8 not in got, "formal endings are a register change, not a mistake"
    assert got.get(5) == ("بتونم", 1), "inflection-only candidates are offered; the vote decides whether two listeners back them"
    assert transcript.candidates_for(["الف", "ب"], ["الف", "ب", "اضافه"]) == {}, "spill-over words are ignored"


def _words(texts: List[str]) -> List[WordData]:
    return [WordData(id=f"w{i}", text=t, start=i * 0.5, end=i * 0.5 + 0.4, confidence=0.9) for i, t in enumerate(texts)]


class Judge:
    """Stand-in for `brain.yes_no` that answers "is «word» right here?" from a table (unknown words: 0.03)."""

    def __init__(self, table: Dict[str, float]):
        self.table, self.asked = table, []

    def __call__(self, kind, subject, state, question, *, ledger=None, **kw):
        word = question.split("«")[1].split("»")[0]
        self.asked.append(word)
        p = self.table.get(word, 0.03)
        d = decisions.Decision(kind, subject, question, ["yes", "no"], [p, 1 - p])
        if ledger is not None:
            ledger.add(d)
        return d


def _with_judge(table: Dict[str, float], fn, multi: Optional[Dict[str, float]] = None) -> Any:
    """Run `fn` with the yes/no judge scripted by `table` and the multiple-choice judge by `multi` (None: unavailable)."""
    orig_yes, orig_decide = brain.yes_no, brain.decide

    def choice(kind, subject, state, question, options, *, ledger=None, **kw):
        if multi is None:
            return None
        probs = [multi.get(o, 0.02) for o in options]
        total = sum(probs)
        d = decisions.Decision(kind, subject, question, options, [p / total for p in probs])
        if ledger is not None:
            ledger.add(d)
        return d

    brain.yes_no, brain.decide = Judge(table), choice
    try:
        return fn()
    finally:
        brain.yes_no, brain.decide = orig_yes, orig_decide


def test_vote_accepts_only_clear_wins() -> None:
    led = decisions.Ledger()

    def vote(words, cands, table):
        return _with_judge(table, lambda: transcript.vote(words, cands, "salty food", led, "fa"))

    words = _words("آیا قضاهای شور رو میپسندید".split())
    changes, unsure = vote(words, {1: [("غذاهای", "gemma-audio", 1)]}, {"قضاهای": 0.05, "غذاهای": 0.9})
    assert words[1].text == "غذاهای" and changes[0]["p"] == 0.9 and not unsure

    # a possible-but-not-convincing candidate changes nothing and goes to the Review list
    words2 = _words("آیا قضاهای شور".split())
    changes, unsure = vote(words2, {1: [("غذاهای", "gemma-audio", 1)]}, {"قضاهای": 0.3, "غذاهای": 0.45})
    assert words2[1].text == "قضاهای" and not changes and unsure and unsure[0]["word"] == 1 and unsure[0]["options"][0] == "قضاهای"

    # two listeners writing the same word lower the bar (0.4 / gap 0.15)
    words2b = _words("آیا قضاهای شور".split())
    changes, _ = vote(words2b, {1: [("غذاهای", "gemma-audio", 1), ("غذاهای", "whisper-persian", 1)]}, {"قضاهای": 0.1, "غذاهای": 0.45})
    assert words2b[1].text == "غذاهای" and changes[0]["heard_by"] == ["gemma-audio", "whisper-persian"]

    # an inflection-only change («بتونن» -> «بتونم») needs two listeners
    words3 = _words("که بتونن غذا".split())
    changes, _ = vote(words3, {1: [("بتونم", "gemma-audio", 1)]}, {"بتونن": 0.2, "بتونم": 0.95})
    assert words3[1].text == "بتونن" and not changes
    changes, _ = vote(words3, {1: [("بتونم", "gemma-audio", 1), ("بتونم", "whisper-persian", 1)]}, {"بتونن": 0.2, "بتونم": 0.95})
    assert words3[1].text == "بتونم" and changes

    # two Whisper words heard as one word by another listener: the pair is replaced, not just its first half
    words2d = _words("خیلی خوش مزد تمام".split())
    changes, _ = _with_judge({"خوش مزد": 0.05, "خوشمزه": 0.95}, lambda: transcript.vote(words2d, {1: [("خوشمزه", "gemma-audio", 2)]}, "", led, "fa"))
    assert changes and [w.text for w in words2d] == ["خیلی", "خوشمزه", "", "تمام"] and words2d[1].end == words2d[2].end, [w.text for w in words2d]
    assert transcript.candidates_for(["خیلی", "خوش", "مزد"], ["خیلی", "خوشمزه"]).get(1) == ("خوشمزه", 2)

    # the multiple-choice readout can win where yes/no is lukewarm (and the other way round)
    words2c = _words("و کازب رو".split())
    changes, _ = _with_judge({"کازب": 0.03, "کاذب": 0.04}, lambda: transcript.vote(words2c, {1: [("کاذب", "gemma-audio", 1)]}, "", led, "fa"),
                             multi={"کازب": 0.02, "کاذب": 0.96, "none of these": 0.02})
    assert words2c[1].text == "کاذب" and changes, changes

    # punctuation glued to the word survives a fix, and a word already judged right is never touched
    words4 = _words("آیا قضاهای؟ شور".split())
    vote(words4, {1: [("غذاهای", "x", 1)]}, {"قضاهای": 0.05, "غذاهای": 0.9})
    assert words4[1].text == "غذاهای؟", words4[1].text
    words5 = _words("آیا غذاهای شور".split())
    changes, _ = vote(words5, {1: [("قضاهای", "x", 1)]}, {"غذاهای": 0.95, "قضاهای": 0.2})
    assert words5[1].text == "غذاهای" and not changes


def test_repair_and_propagate() -> None:
    led = decisions.Ledger()
    words = _words("آیا قضاهای شور و این قضاهای هم و دائما قضاها و قضا".split())
    table = {"غذاهای": 0.95, "غذاها": 0.9, "غذا": 0.9}
    item = {"word": 1, "p_orig": 0.03, "probs": [0.03], "options": ["قضاهای"], "text": "قضاهای", "t": 0.5}
    fixed = _with_judge(table, lambda: transcript.repair_unresolved(words, [item], "food", led, "fa"))
    assert fixed and words[1].text == "غذاهای", (fixed, words[1].text)
    later = _with_judge(table, lambda: transcript.propagate(words, fixed, "food", led, "fa"))
    assert {c["word"] for c in later} == {5, 9, 11}, later
    assert [w.text for w in words if "قضا" in w.text] == [], [w.text for w in words]
    assert words[9].text == "غذاها" and words[11].text == "غذا", "the suffix is kept"

    # two equally good spellings: nothing is guessed
    w2 = _words("آیا قضاهای شور".split())
    both = {"غذاهای": 0.9, "غزاهای": 0.8}
    assert not _with_judge(both, lambda: transcript.repair_unresolved(w2, [dict(item, word=1)], "", led, "fa")) and w2[1].text == "قضاهای"
    # a word that is right where it stands (judged better than the replacement) is left alone
    w3 = _words("غذاهای قضاها".split())
    keep = {"غذاها": 0.2, "قضاها": 0.85}
    assert not _with_judge(keep, lambda: transcript.propagate(w3, [{"word": 0, "before": "قضاهای", "after": "غذاهای", "p": 0.9}], "", led, "fa")) and w3[1].text == "قضاها"
    # music hallucinations at the edges of a recording are dropped
    assert [w.text for w in transcript.drop_noise_words(_words("موسیقی سلام دنیا موسیقی در موسیقی".split()))] == ["سلام", "دنیا"]


# ─────────────────────────────────────────────────────────────
def _tone_video(path: Path, seconds: float = 6.0, noise: float = 0.04) -> None:
    """A test clip: a 'voice' (amplitude-modulated 220/440 Hz bursts) over steady hiss, quiet like a phone recording."""
    rate = 48000
    t = np.arange(int(seconds * rate)) / rate
    rng = np.random.default_rng(1)
    gate = (np.sin(2 * np.pi * 0.7 * t) > -0.2).astype(float)
    voice = gate * (0.5 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1320 * t))
    audio = 0.05 * voice + noise * 0.1 * rng.standard_normal(len(t))
    wav = path.with_suffix(".wav")
    sf.write(str(wav), audio.astype("float32"), rate)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=0x3060a0:s=360x640:r=30:d={seconds}", "-i", str(wav), "-shortest",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)


def test_audio_cleaning_improves_and_keeps_the_voice() -> None:
    video = TMP / "tone.mp4"
    _tone_video(video)
    assert audio_clean.has_audio(video)
    for mode in ("classic", "ai") if audio_clean.deepfilter_bin() else ("classic",):
        out = TMP / f"clean_{mode}"
        res = audio_clean.clean_audio(video, out, mode=mode, target_lufs=-16.0)
        assert Path(res["path"]).is_file()
        assert abs(res["after"]["lufs"] - (-16.0)) < 1.5, res["after"]
        assert res["after"]["true_peak"] <= -1.0
        assert res["verdict"]["ok"] or res["engine"] == "none", res["verdict"]
        assert res["after"]["clipped"] == 0
    # off: level only, never claims a denoise engine
    off = audio_clean.clean_audio(video, TMP / "clean_off", mode="off")
    assert off["engine"] == "none" and abs(off["after"]["lufs"] + 16.0) < 1.5
    # the judge refuses a "denoiser" that destroyed the voice
    wav = TMP / "clean_off" / "clean.wav"
    silent = TMP / "silent.wav"
    sf.write(str(silent), np.zeros(48000 * 6, dtype="float32") + 1e-5, 48000)
    noisy = audio_clean.measure(wav)
    verdict = audio_clean.judge(wav, silent, noisy, audio_clean.measure(silent))
    assert not verdict["ok"], verdict
    # a video without sound is handled, not crashed on
    mute = TMP / "mute.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1", "-an", str(mute)], check=True)
    assert audio_clean.clean_audio(mute, TMP / "mute")["path"] == ""


# ─────────────────────────────────────────────────────────────
def test_jobs_progress_cancel_and_restart() -> None:
    job = jobs.create("/x.mp4", Options().to_dict())
    seen: List[float] = []
    job.emit = lambda jid, d: seen.append(d["percent"])
    job.progress("audio", 50, "half")
    job.finish_stage("audio", 1.0)
    job.progress("transcribe", 10)
    assert seen == sorted(seen) and 0 < seen[0] < seen[-1] < 100
    assert jobs.load(job.id)["stages"]["audio"]["status"] == "done"
    job.cancel_flag.set()
    try:
        job.progress("plan", 1)
        raise AssertionError("cancel was not honoured")
    except jobs.Cancelled:
        pass
    done = jobs.create("/y.mp4", {})
    jobs.run_exclusive(done, lambda j: j.progress("audio", 100))
    assert jobs.load(done.id)["status"] == "done" and jobs.load(done.id)["percent"] == 100.0
    failing = jobs.create("/z.mp4", {})
    import logging
    logging.getLogger("videostudio.auto").setLevel(logging.CRITICAL)      # the failure below is expected; keep the output clean
    jobs.run_exclusive(failing, lambda j: (_ for _ in ()).throw(RuntimeError("boom")))
    assert jobs.load(failing.id)["status"] == "error" and "boom" in jobs.load(failing.id)["error"]
    # a job that was "running" when the studio died is reported as an error, not as running forever
    ghost = jobs.job_dir("auto_ghost01")
    ghost.mkdir(parents=True, exist_ok=True)
    (ghost / "job.json").write_text(json.dumps({"id": "auto_ghost01", "status": "running", "options": {}, "stages": {}}))
    assert jobs.load("auto_ghost01")["status"] == "error"
    shutil.rmtree(ghost)
    for bad in ("../etc", "a/b", "", "x" * 80):
        try:
            jobs.job_dir(bad)
            raise AssertionError(f"accepted unsafe id {bad!r}")
        except KeyError:
            pass
    for j in (job, done, failing):
        shutil.rmtree(j.dir, ignore_errors=True)
        jobs._active.pop(j.id, None)


# ─────────────────────────────────────────────────────────────
def test_project_and_single_pass_render() -> None:
    video = TMP / "tone.mp4"
    if not video.exists():
        _tone_video(video)
    img = TMP / "pic.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0xc04020:s=576x1024:d=1", "-frames:v", "1", str(img)], check=True)
    caps = [_caption("cap_1", 0.8, ["سلام", "دنیا"], per=0.8), _caption("cap_2", 3.0, ["غذاهای", "شور"], per=0.8)]
    caps[1]["words"][0]["is_important"] = True
    slots = [{"id": "img_01", "start": 2.0, "end": 3.0, "concept": "a table", "keyword": "x", "prompt": "a table", "sentence_text": "s"}]
    preset = render.subtitle_preset("")
    assert preset["important_font_size"] >= preset["font_size"] * 1.39 and preset["font_size"] >= render.MIN_FONT
    opts = Options(trim_dead_air=True)
    project = render.assemble_project(video=video, duration=6.0, captions=caps, slots=slots, images={"img_01": {"path": str(img), "score": 0.9, "prompt": "a table"}},
                                      zooms=[{"start": 0.5, "end": 1.7, "amount": 0.3}], tracks=[], options=opts, preset=preset, flags={"count": 0})
    ov = project["overlays"][0]
    assert ov["x"] == 50 and ov["scale"] >= 100 and ov["ai"]["concept"] == "a table" and ov["url"].startswith("/api/media/stream")
    assert 0 <= project["edit"]["trimStart"] <= 0.8 and project["edit"]["trimEnd"] <= 6.0
    edit, overlays, tracks = render.export_payload(project)
    assert overlays[0]["fade_in"] > 0 and edit["subtitles"]["captions"] == caps and tracks == []
    out = TMP / "final.mp4"
    render.render_video(project, out, 6.0)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout)
    want = project["edit"]["trimEnd"] - project["edit"]["trimStart"]
    assert abs(dur - want) < 0.3, (dur, want)
    # the same project without captions renders a different picture where a caption is shown: subtitles really are burned in
    bare = dict(project, captions=[])
    out2 = TMP / "bare.mp4"
    render.render_video(bare, out2, 6.0)

    def frame(path: Path, t: float) -> np.ndarray:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1", "-vf", "scale=180:-2,format=gray", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.uint8).astype(float)

    t_cap = 3.4 - project["edit"]["trimStart"]
    assert np.abs(frame(out, t_cap) - frame(out2, t_cap)).mean() > 0.5, "subtitles were not drawn"
    # and the full-screen picture covers the frame while it is shown
    t_pic = 2.5 - project["edit"]["trimStart"]
    reddish = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t_pic), "-i", str(out2), "-frames:v", "1", "-vf", "scale=8:8,format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
    px = np.frombuffer(reddish, dtype=np.uint8).reshape(-1, 3).mean(0)
    assert px[0] > 140 and px[2] < 100, px

    # the final check measures, not asks: the rendered frame matches the picture only while it is shown
    pic2 = TMP / "pic2.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=576x1024:d=1", "-frames:v", "1", str(pic2)], check=True)
    project2 = dict(project, overlays=[render.overlay_for(slots[0], {"path": str(pic2)}, 360, 640, opts)])
    out3 = TMP / "pic2.mp4"
    render.render_video(project2, out3, 6.0)
    off = project2["edit"]["trimStart"]
    assert render.picture_on_screen(out3, 2.5 - off, pic2) > 0.6
    assert render.picture_on_screen(out3, 4.4 - off, pic2) < 0.45


def test_picture_checks_without_a_model() -> None:
    flat = TMP / "flat.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=256x256:d=1", "-frames:v", "1", str(flat)], check=True)
    assert assets.objective(flat)["blank"]
    noisy = TMP / "noisy.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=256x256:d=1", "-frames:v", "1", str(noisy)], check=True)
    assert assets.objective(noisy)["ok"]
    assert assets.aspect_for(1080, 1920) == "portrait" and assets.aspect_for(1920, 1080) == "landscape" and assets.aspect_for(1000, 1000) == "square"

    slot = {"id": "img_01", "concept": "a bowl of salt", "prompt": "a bowl of salt", "sentence_text": "نمک"}
    orig = brain.yes_no
    try:
        # good picture: matches/fits/attractive yes, text/people/broken no
        answers = {"matches": 0.9, "concrete": 0.9, "fits": 0.8, "has_text": 0.05, "has_people": 0.03, "broken": 0.04, "attractive": 0.85}

        def good(kind, subject, state, question, **kw):
            key = kind.split(".")[1]
            d = decisions.Decision(kind, subject, question, ["yes", "no"], [answers[key], 1 - answers[key]])
            kw["ledger"].add(d)
            return d

        brain.yes_no = good
        verdict = assets.judge(slot, noisy, decisions.Ledger(), "fa")
        assert verdict["passed"] and verdict["score"] > 0.8, verdict
        answers.update(has_text=0.9)
        bad = assets.judge(slot, noisy, decisions.Ledger(), "fa")
        assert not bad["passed"] and "contains text or letters" in bad["failed"], bad
        answers.update(has_text=0.05, matches=0.1)
        assert "does not show the subject" in assets.judge(slot, noisy, decisions.Ledger(), "fa")["failed"]
        answers.update(matches=0.9, concrete=0.1)
        assert "is abstract, not a recognisable subject" in assets.judge(slot, noisy, decisions.Ledger(), "fa")["failed"]
        answers.update(concrete=0.9)
        blank = assets.judge(slot, flat, decisions.Ledger(), "fa")
        assert not blank["passed"] and any("blank" in f for f in blank["failed"]), blank
    finally:
        brain.yes_no = orig


# ─────────────────────────────────────────────────────────────
def test_http_layer() -> None:
    from fastapi.testclient import TestClient

    import api as app_module

    client = TestClient(app_module.app)
    status = client.get("/api/auto/status").json()
    assert {"brain", "models", "audio", "defaults"} <= set(status) and len(status["models"]) >= 3 and all(m.get("id") and "installed" in m for m in status["models"])
    assert status["defaults"]["images"] is True
    assert client.get("/api/auto/jobs/does_not_exist").status_code == 404
    assert client.get("/api/auto/jobs/..%2F..%2Fetc").status_code in (404, 422)
    assert client.post("/api/auto/start", json={"video_path": "/etc/passwd", "options": {}}).status_code in (400, 403, 404, 422)
    assert client.post("/api/auto/jobs/nope/stop").status_code == 404
    assert client.post("/api/auto/jobs/nope/retry").status_code == 404
    assert client.post("/api/auto/feedback", json={"job_id": "nope", "subject": "x", "kind": "image", "action": "accepted"}).status_code == 404
    assert "jobs" in client.get("/api/auto/jobs").json()
    # a guest (another device on the home network) can use Auto Edit; the owner-only rule still guards sharing and the AI settings.
    # The test client runs the app in another thread, so "this request came from a guest" is simulated by patching the check itself.
    import sharing
    from fastapi import HTTPException

    real_is_guest = sharing.is_guest
    sharing.is_guest = lambda: True
    try:
        try:
            app_module._owner_only()
            raise AssertionError("the owner-only check should refuse a guest")
        except HTTPException as exc:
            assert exc.status_code == 403
        assert client.post("/api/auto/jobs/nope/stop").status_code == 404                     # not 403 "only the laptop owner"
        assert client.post("/api/auto/feedback", json={"job_id": "nope", "subject": "x", "kind": "image", "action": "accepted"}).status_code == 404
        assert client.post("/api/auto/jobs/nope/outcome", json={"overlays": []}).status_code == 404
        assert client.post("/api/auto/jobs/nope/picture", json={"slot_id": "img_01"}).status_code == 404
        assert client.delete("/api/auto/jobs/nope").status_code != 403
        guest_start = client.post("/api/auto/start", json={"video_path": "/etc/passwd", "options": {}})
        assert guest_start.status_code in (400, 403, 404) and "laptop owner" not in guest_start.text, guest_start.text   # refused for the path, not for being a guest
    finally:
        sharing.is_guest = real_is_guest
    # the studio's own export now accepts captions to burn in
    assert "subtitles" in app_module.EditExportRequest.model_fields


def test_flags_follow_the_final_subtitles() -> None:
    caps = [{"words": [{"start": 1.0, "text": "غذاهای"}, {"start": 2.0, "text": "بکنه"}, {"start": 3.0, "text": "عرقی"}]}]
    unsure = [{"t": 1.0, "text": "قضاهای", "options": ["قضاهای", "غذاهای"]},       # fixed later to what a listener heard: settled
              {"t": 2.0, "text": "بکنه", "options": ["بکنه", "بکنیم"]},            # unchanged: still flagged
              {"t": 3.0, "text": "آروق", "options": ["آروق", "آروغ"]}]              # changed to something nobody heard: flagged as it reads now
    left = transcript.still_unsure(unsure, caps)
    assert [u["text"] for u in left] == ["بکنه", "عرقی"], left


def test_two_words_heard_wrong_together_are_fixed_together() -> None:
    """transcript.pair_read: the model's pair is only a place to look. It is used when it is made of the same sounds as the
    old pair and the judge finds the old pair unlikely and the new one sure; a pair that already reads well stays."""
    assert transcript._same_sounds("شروعور", "شوررو") and not transcript._same_sounds("شروعور", "کتابخانه")
    led = decisions.Ledger()
    real = brain.ask_json

    def read(words, named, table):
        brain.ask_json = lambda *a, **k: ({"pairs": named}, {})
        try:
            return _with_judge(table, lambda: transcript.pair_read(words, "salty food", [], led, "fa"))
        finally:
            brain.ask_json = real

    words = _words("آیا غذاهای شرو عور می‌پسندید،".split())
    changes = read(words, [{"line": 1, "words": "شرو عور", "said": "شور رو"}], {"شرو عور": 0.15, "شور رو": 0.99})
    assert [w.text for w in words[2:4]] == ["شور", "رو"] and len(changes) == 2 and words[4].text == "می‌پسندید،"
    # the old pair reads well enough: left alone, however much the judge likes the new one
    kept = _words("باید اصلاح کنه دیگه".split())
    assert not read(kept, [{"line": 1, "words": "اصلاح کنه", "said": "اصلاح بکنه"}], {"اصلاح کنه": 0.56, "اصلاح بکنه": 0.91}) and kept[2].text == "کنه"
    # other sounds altogether, or not two words for two: never asked
    other = _words("آیا غذاهای شرو عور".split())
    assert not read(other, [{"line": 1, "words": "شرو عور", "said": "کتاب خانه"}, {"line": 1, "words": "شرو عور", "said": "شور"}], {"شرو عور": 0.0, "کتاب خانه": 1.0})


def test_still_pictures_get_a_slow_move() -> None:
    """render.picture_push: longer on screen moves further but never past the limit, neighbours go opposite ways, a card
    moves half as much, the option switches it off; and the renderer writes the move as a per-frame size (editor.py)."""
    import editor

    opts = Options()
    slot = lambda n, a, b: {"id": f"img_{n:02d}", "start": a, "end": b}  # noqa: E731
    one, two, long = render.picture_push(slot(1, 0, 4), "cutaway", opts), render.picture_push(slot(2, 0, 4), "cutaway", opts), render.picture_push(slot(1, 0, 30), "cutaway", opts)
    assert one > 0 > two and abs(one) == abs(two) == round(4 * render.PUSH_PER_SECOND, 4) and long == render.PUSH_MOST
    assert render.picture_push(slot(1, 0, 4), "card", opts) == round(one / 2, 4)
    opts.image_motion = False
    assert render.picture_push(slot(1, 0, 4), "cutaway", opts) == 0.0
    filters, _ = editor._layer_segments(1, {"path": "p.png", "kind": "image", "start": 2, "end": 6, "scale": 50, "push": 0.06}, "v", 1000, _timing(editor), 30.0)
    assert "eval=frame" in filters[0] and "0.0600" in filters[0] and "(t-2.000)/4.000" in filters[0]
    still, _ = editor._layer_segments(1, {"path": "p.png", "kind": "image", "start": 2, "end": 6, "scale": 50}, "v", 1000, _timing(editor), 30.0)
    assert "eval=frame" not in still[0]
    # the move resizes the picture on every frame, and `fade` stops the whole export on a stream whose size changes under
    # it ("Frame size or format changed without filter graph reinitialization"): the fades have to run before the scale.
    faded, _ = editor._layer_segments(1, {"path": "p.png", "kind": "image", "start": 2, "end": 6, "scale": 50, "push": 0.06, "fade_in": 0.4, "fade_out": 0.4}, "v", 1000, _timing(editor), 30.0)
    assert faded[0].index("fade=t=in") < faded[0].index("fade=t=out") < faded[0].index("eval=frame")


def _timing(editor: Any) -> Any:
    """A ten second edit with nothing trimmed."""
    return editor.Timing({}, 10.0)


def test_work_beside_the_stages_and_questions_asked_together() -> None:
    """`pipeline.Beside` runs its work while the caller goes on, hands back its result (or what it raised) on `wait`, and
    stops at its next check once the job is over. `brain.together` gives the answers in the order of the questions and never has more questions in the model than it has slots."""
    import threading
    import time

    from auto import pipeline

    job = jobs.Job("auto_beside_test", "x.mp4", {})
    seen: List[Any] = []
    lane = pipeline.Beside(job, lambda b: (b.progress(0.5, "half"), time.sleep(0.7), "done")[-1])
    assert lane.wait(lambda f, m: seen.append((f, m))) == "done" and seen and seen[-1] == (0.5, "half") and lane.seconds >= 0.6

    def fails(b: Any) -> None:
        raise pipeline.CardBusy("no room")

    try:
        pipeline.Beside(job, fails).wait(lambda f, m: None)
        raise AssertionError("what the work raised must come out of wait")
    except pipeline.CardBusy:
        pass

    def loops(b: Any) -> None:
        while True:
            b.check()
            time.sleep(0.02)

    lane = pipeline.Beside(job, loops)
    lane.stop()
    try:
        lane.wait(lambda f, m: None)
        raise AssertionError("a stopped lane must end with Cancelled")
    except jobs.Cancelled:
        pass
    shutil.rmtree(job.dir, ignore_errors=True)

    real = brain.slots
    inside, most, order = [0], [0], []
    lock = threading.Lock()

    def ask(n: int) -> int:
        with lock:
            inside[0] += 1
            most[0] = max(most[0], inside[0])
            order.append(n)
        time.sleep(0.05)
        with lock:
            inside[0] -= 1
        return n * n

    try:
        brain.slots = lambda *a, **k: 3
        assert brain.together(ask, range(8)) == [n * n for n in range(8)] and sorted(order) == list(range(8)) and 2 <= most[0] <= 3
        most[0] = 0
        assert brain.together(ask, range(5), at_once=2) == [0, 1, 4, 9, 16] and most[0] == 2
        brain.slots = lambda *a, **k: 1
        most[0] = 0
        assert brain.together(ask, range(4)) == [0, 1, 4, 9] and most[0] == 1
    finally:
        brain.slots = real


def test_bg_replace_switch() -> None:
    """BG Replace off keeps the room even when a background is still remembered; old saved options without the switch keep working."""
    off = Options.from_dict({"bg_replace": False, "backdrop": "studio_blue"})
    assert off.backdrop == "" and not off.bg_replace
    on = Options.from_dict({"bg_replace": True, "backdrop": "studio_blue"})
    assert on.backdrop == "studio_blue" and on.bg_replace
    legacy = Options.from_dict({"backdrop": "studio_blue"})            # saved before the switch existed: a picture meant "on"
    assert legacy.bg_replace and legacy.backdrop == "studio_blue"
    assert not Options().bg_replace and Options().backdrop == ""       # off by default
    assert Options.from_dict({"bg_replace": True, "backdrop": "x", "draft": True}).drafted().backdrop == ""


def test_prompts_follow_the_language() -> None:
    """Persian prompts are sent as written; for another language the name changes and Persian-only examples go."""
    from auto import director, lang, transcript

    assert lang.adapt(director._UNDERSTAND_SYSTEM, "fa") == director._UNDERSTAND_SYSTEM
    assert lang.adapt(director._UNDERSTAND_SYSTEM, "") == director._UNDERSTAND_SYSTEM
    for code, name in (("es", "Spanish"), ("en", "English"), ("ar", "Arabic")):
        for prompt in (director._GLOSS_SYSTEM, director._UNDERSTAND_SYSTEM, director._VERIFY_SYSTEM, transcript._READ_SYSTEM, transcript._PAIR_SYSTEM):
            out = lang.adapt(prompt, code)
            assert "Persian" not in out and "PERSIAN" not in out and name in out, (code, out[:200])
            assert not lang._ARABIC_SCRIPT.search(out), (code, out[:300])
            assert len(out) > 0.6 * len(prompt), (code, len(out), len(prompt))
    assert "an English talk" in lang.adapt("You proof-read the subtitles of a Persian talk.", "en")
    # The subtitles themselves are never cut, even in the same letters as Persian.
    assert lang.adapt("Subtitle line (Persian): «مرحبا بكم»", "ar", examples=True) == "Subtitle line (Arabic): «مرحبا بكم»"
    assert lang.FOREIGN.search("نمک") and lang.FOREIGN.search("соль") and not lang.FOREIGN.search("a café with crème brûlée")


def test_encoder_choice_falls_back() -> None:
    """Without a working NVIDIA encoder every family falls back to the processor's encoder, and a missing family to H.264."""
    import hwenc

    real = hwenc.usable
    try:
        hwenc.usable = lambda: frozenset({"libx264", "libx265"})          # a machine without the card and without SVT-AV1
        assert hwenc.pick("h264") == "libx264" and hwenc.pick("h264_nvenc") == "libx264"
        assert hwenc.pick("hevc_nvenc") == "libx265" and hwenc.pick("av1") == "libx264"
        hwenc.usable = lambda: frozenset({"h264_nvenc", "hevc_nvenc", "libx264"})
        assert hwenc.pick("h264") == "h264_nvenc" and hwenc.pick("libx264") == "libx264" and hwenc.pick("hevc") == "hevc_nvenc"
    finally:
        hwenc.usable = real
    assert "libx264" in hwenc.usable() or not hwenc._listed()


def main() -> None:
    try:
        test_options_are_clamped()
        test_bg_replace_switch()
        test_prompts_follow_the_language()
        test_encoder_choice_falls_back()
        test_decision_verdicts()
        test_picture_cadence()
        test_gap_filling()
        test_keyword_time_and_zooms()
        test_word_comparison_gates()
        test_candidates_gates()
        test_vote_accepts_only_clear_wins()
        test_repair_and_propagate()
        test_flags_follow_the_final_subtitles()
        test_audio_cleaning_improves_and_keeps_the_voice()
        test_jobs_progress_cancel_and_restart()
        test_project_and_single_pass_render()
        test_picture_checks_without_a_model()
        test_two_words_heard_wrong_together_are_fixed_together()
        test_still_pictures_get_a_slow_move()
        test_work_beside_the_stages_and_questions_asked_together()
        test_http_layer()
        print("auto edit checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
