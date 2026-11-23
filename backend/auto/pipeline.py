"""Run one Auto Edit job from raw video to a finished video plus an editable project.

Stage order and what each leaves on disk (all inside the job folder unless noted):

    audio       clean.wav (denoised, normalised)  +  output/<name>_clean.mp4 (the video with that sound)
    transcribe  subtitles, with every uncertain word listed; highlighted words chosen and double-checked
    analyze     pace, silences and a look at a few frames
    plan        which pictures go where, which moments get a punch-in zoom
    assets      the pictures, each judged and remade until good  (and music, when asked for)
    render      sound effects, then output/<name>_auto.mp4 in one ffmpeg pass  +  project.json
    verify      frames of the finished file checked; title, description, tags and thumbnail; report.json written

The stages follow one another, but work that needs only the processor does not wait for the stages that need the graphics
card: it runs beside them (`Beside`) and is collected where its result is needed. That is the picture work (colour, new
room, new light: started once the cuts are known, collected by the render), the thinking-sound model (beside the subtitles),
the presenter's place and the chapter titles (beside the plan) and the title, description and thumbnail (beside the render).

Three things run through every stage. The cache (stagecache.py): a stage whose inputs are what they were in an earlier run of
the same video gives its stored result back, so changing one option repeats only the stages that depend on it. The memory
(profile.py): what earlier reviews taught sets how tight the cuts are, how many words are highlighted, how loud music and
effects are, how pictures are timed. And at the end the job itself is remembered, to be compared with what the user changes.

Failure policy: a stage that cannot use the AI model (not installed, engine crashed) records
that in the report and the job carries on with what code alone can do (subtitles without the
vote, no pictures). Only losing the *input* (unreadable video) or the *output* (render failed)
stops a job. Stop is honoured between every step.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from concurrent.futures import Future, TimeoutError as StillWorking
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ai import router, runtimes, subtitles as ai_subs

from . import assets, audio_clean, brain, director, framing, planner, render, transcript, watch
from .decisions import Ledger
from .jobs import Cancelled, Job
from .options import Options

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "output"


def _probe_duration(video: Path) -> float:
    import subprocess

    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)], capture_output=True, text=True, timeout=30).stdout.strip()
    return float(out or 0.0)


class Timer:
    """Wall-clock time per stage, for the report."""

    def __init__(self, job: Job, stage: str):
        self.job, self.stage = job, stage

    def __enter__(self) -> "Timer":
        self.t0 = time.time()
        self.job.progress(self.stage, 0.0)
        return self

    def __exit__(self, *exc: Any) -> None:
        if not exc[0]:
            self.job.finish_stage(self.stage, time.time() - self.t0)


def tighten(video: Path, captions: List[Dict[str, Any]], language: str = "fa", verbatim: bool = True, ledger: Optional[Ledger] = None,
            judge: bool = False, prefs: Optional[Dict[str, Any]] = None) -> tuple[List[Dict[str, Any]], List[List[float]], Dict[str, Any]]:
    """Cuts that remove pauses, thinking sounds (umm, emm), drawn-out sounds, hiccups and first takes of a sentence said twice
    (seconds of `video`), and the captions without the words that were cut.

    The recording is listened to again word by word (manual/verbatim.py), because the subtitles' own words have the hiccups and
    thinking sounds already taken out. Only what the scanner is sure of is cut (confidence "high"); with `judge` the Auto Edit model
    settles the doubtful thinking sounds and second takes first (cutcheck.py). Pauses longer than `min_gap` lose all but a short
    breath, since Auto Edit is not reviewed pause by pause; `prefs` (profile.tighten_prefs) carries what this user's reviews
    taught: `min_gap` / `keep` for pauses and the kinds of cut they keep putting back (`avoid`). The start and end of the video
    are left to `trim_range`. `verbatim=False` uses the captions' own words instead (for tests with made-up words). A caption
    word goes when most of it lies inside a cut that removes speech, so the subtitles never show words that are no longer said.

    The report lists every cut with its kind (`items`) so the Review tab can show and undo them, and the doubtful second takes
    that were left alone (`maybe`).
    """
    from manual import tidy

    from . import cutcheck

    prefs = prefs or {}
    avoid = set(prefs.get("avoid") or [])
    words = [w for c in captions for w in c.get("words") or []]
    ghosts = set(tidy.ghost_ids(video, words))
    scanned = tidy.scan_file(video, words, verbatim=verbatim, language=language, dead_air=True, hiccups=True, fillers=True, stretches=True, retakes=True,
                             min_gap=float(prefs.get("min_gap", 0.6)), keep=float(prefs.get("keep", 0.22)))
    items = [i for i in scanned["items"] if i["kind"] not in ("start", "end")]
    judged: Dict[str, int] = {}
    if judge and any(i["confidence"] == "medium" or i["kind"] == "retake" for i in items):
        try:
            items, judged = cutcheck.settle(items, tidy._decode(video), ledger, language)
        except Exception as exc:  # the second opinion is an extra: without it only the sure cuts are made
            scanned.setdefault("notes", []).append(f"The doubtful cuts were not double-checked ({exc}).")
    found = [i for i in items if i["confidence"] == "high" and i["kind"] not in avoid]
    maybe = [i for i in items if i["kind"] == "retake" and i not in found]
    spoken = tidy.merge_ranges([(i["start"], i["end"]) for i in found if i["kind"] in tidy.SAID_AGAIN + ("filler",)])

    def mostly_cut(w: Dict[str, Any]) -> bool:
        a, b = float(w["start"]), float(w["end"])
        return b > a and sum(max(0.0, min(b, y) - max(a, x)) for x, y in spoken) >= 0.6 * (b - a)

    gone = {w.get("id") for w in words if mostly_cut(w)} | ghosts
    trimmed: List[Dict[str, Any]] = []
    if gone:
        for c in captions:
            kept = [w for w in c.get("words") or [] if w.get("id") not in gone]
            if kept:
                trimmed.append({**c, "words": kept, "text": " ".join(str(w["text"]) for w in kept), "start": float(kept[0]["start"]), "end": float(kept[-1]["end"])} if len(kept) != len(c.get("words") or []) else c)
    else:
        trimmed = captions
    ranges = tidy.merge_ranges([(i["start"], i["end"]) for i in found])
    cuts = [[round(a, 2), round(b, 2)] for a, b in ranges if b - a >= 0.1]
    count = lambda *kinds: sum(1 for i in found if i["kind"] in kinds)  # noqa: E731
    brief = lambda i: {"kind": i["kind"], "start": round(float(i["start"]), 2), "end": round(float(i["end"]), 2), "removed": str(i.get("removed") or "")[:200],  # noqa: E731
                       "kept": str(i.get("kept") or "")[:200], **({"judged": i["judged"]} if "judged" in i else {}), **({"lost": i["lost"]} if i.get("lost") else {})}
    return trimmed, cuts, {"dead_air": count("pause"), "hiccups": count("restart", "stutter"), "fillers": count("filler"), "stretches": count("stretch"),
                           "retakes": count("retake"), "ghost_words": len(ghosts), "seconds": round(sum(b - a for a, b in cuts), 2),
                           "removed_words": sorted(str(x) for x in gone), "ear": bool(scanned.get("ear")), "notes": scanned.get("notes", []), "judged": judged,
                           "items": [brief(i) for i in found], "maybe": [brief(i) for i in maybe], "prefs": prefs}


class Stages:
    """Runs a stage through the cache (stagecache.py) and notes in the report whether its result was made or reused.

    `do(name, parts, make, files)` returns `(result, key)`: the stored result when one exists for exactly these `parts` (and
    every file it came with can be put back at its path), else `make()`'s, which is then stored. `files` maps a name in the
    cache to the path the job expects the file at. With `fresh` nothing is read, only written.
    """

    def __init__(self, report: Dict[str, Any], fresh: bool):
        self.report, self.fresh = report, fresh
        report["cache"] = {}

    def do(self, name: str, parts: List[Any], make: Callable[[], Any], files: Optional[Dict[str, Path]] = None, label: Optional[str] = None) -> tuple[Any, str]:
        from . import stagecache

        files = files or {}
        key = stagecache.key(name, *parts)
        if not self.fresh:
            stored = stagecache.load(key)
            if isinstance(stored, dict) and "data" in stored and all(stagecache.fetch(key, n, files[n]) for n in stored.get("files", []) if n in files) \
                    and all(n in files for n in stored.get("files", [])):
                self.report["cache"][label or name] = "reused"
                return stored["data"], key
        data = make()
        have = {n: p for n, p in files.items() if Path(p).is_file()}
        stagecache.save(key, {"data": data, "files": sorted(have)}, have)
        self.report["cache"][label or name] = "made"
        return data, key


class CardBusy(Exception):
    """Picture work that ran beside the planning could not get its encoder on the graphics card. It is done again alone."""


class Beside:
    """Work that runs beside the stages instead of between them, in its own thread.

    The planning and the painting keep the graphics card busy and leave the processor almost idle; changing the room behind
    the presenter is the opposite. Run one after the other they each waste half the machine, so the picture work is started
    as soon as it is known which seconds of the video are shown, and the render waits for it:

        lane = Beside(job, lambda lane: work(progress=lane.progress, cancel=lane.check))
        ...                                  # the stages go on
        result = lane.wait(show)             # `show(fraction, message)` is called twice a second until it is done

    The work reports through `lane.progress` (never through the job, whose progress bar belongs to the stage that is
    running) and calls `lane.check()` often: it raises Cancelled when the user pressed Stop or when the job ended without
    waiting (`stop()`). What the work raised comes out of `wait`."""

    def __init__(self, job: Job, work: Callable[["Beside"], Any]):
        self.job, self.fraction, self.message, self.seconds = job, 0.0, "", 0.0
        self.stopped = threading.Event()
        self.result: Future = Future()
        threading.Thread(target=self._run, args=(work,), daemon=True, name="auto-edit-beside").start()

    def _run(self, work: Callable[["Beside"], Any]) -> None:
        t0 = time.time()
        try:        # the stages come first: this thread, and every thread and program it starts, yields the processor to them
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (OSError, AttributeError):
            pass
        try:
            self.result.set_result(work(self))
        except BaseException as exc:  # noqa: BLE001 - handed to whoever waits
            self.result.set_exception(exc)
        finally:
            self.seconds = round(time.time() - t0, 1)

    def progress(self, fraction: float, message: str = "") -> None:
        self.fraction, self.message = fraction, message or self.message

    def check(self) -> None:
        if self.stopped.is_set():
            raise Cancelled()
        self.job.check()

    def stop(self) -> None:
        self.stopped.set()

    def wait(self, show: Callable[[float, str], None]) -> Any:
        while True:
            try:
                return self.result.result(timeout=0.5)
            except StillWorking:
                show(self.fraction, self.message)


def run(job: Job, video: Path) -> None:
    """One job, start to finish (`_run`). Whatever was started beside the stages is told to stop when the job ends, also
    when it ends by failing or by Stop, so no thread keeps working on a video nobody is waiting for."""
    beside: List[Beside] = []
    try:
        _run(job, video, beside)
    finally:
        for lane in beside:
            lane.stop()


# How sure the guess must be before it overrides the language chosen on the page. Speech scores 0.86-0.995 on the
# lessons tried; music and other non-speech sound tops out around 0.45.
LANGUAGE_SURE = 0.6


def _hear_language(video: Path, opts: Options) -> Dict[str, Any]:
    """Settle `opts.language` before anything uses it, and say how it was settled (for the report).

    With `language_auto` the video is listened to (`spoken_language`, on the processor, about a second); a sure guess
    replaces the page's language, otherwise the page's language stays. Without it the page's choice is used as is, but a
    sure guess that disagrees is still written down as a note, so a wrong setting does not go unnoticed.
        {"used": "fa", "from": "audio", "heard": "fa", "probability": 0.99, "asked": "en", "note": "..."}"""
    import spoken_language
    from . import lang

    asked = opts.language
    guess = spoken_language.guess_file(video)
    info: Dict[str, Any] = {"used": asked, "from": "setting", "asked": asked, "heard": guess.language if guess else None,
                            "probability": round(guess.probability, 3) if guess else 0.0}
    sure = guess is not None and guess.probability >= LANGUAGE_SURE
    if not sure or lang.code(guess.language) == lang.code(asked):
        if opts.language_auto and sure:
            info["from"] = "audio"
        return info
    heard_name, asked_name = lang.name(guess.language), lang.name(asked)
    if opts.language_auto:
        opts.language = guess.language
        info["used"], info["from"] = guess.language, "audio"
        info["note"] = f"The video is spoken in {heard_name}, so it was handled as {heard_name} (the page was set to {asked_name})."
    else:
        info["note"] = (f"The video sounds like {heard_name} (sure {guess.probability:.0%}), but the language was set to {asked_name}. "
                        f"If the subtitles look wrong, choose {heard_name} or \"Detect from the video\" and run it again.")
    return info


def _run(job: Job, video: Path, beside: List[Beside]) -> None:
    from . import cutcheck as cutcheck_code
    from . import kit as kit_maker
    from . import profile, sfx, stagecache, taste

    opts = Options.from_dict(job.state["options"]).drafted()
    ledger = Ledger()
    heard = _hear_language(video, opts)
    report: Dict[str, Any] = {"options": opts.to_dict(), "notes": [], "flags": [], "timings": {}, "language": heard}
    note = report["notes"].append
    if heard.get("note"):
        note(heard["note"])
    if opts.draft:
        note("This is a draft: the planner did not think before each step, every picture was painted once and is not sharpened, the room, "
             "light and colour are as filmed, and no title or thumbnail was written. Run it again with Draft off for the finished video; "
             "the sound, the subtitles and the cuts are kept, so that run starts at the plan.")
    stem = video.stem
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    stages = Stages(report, opts.fresh)

    ai_ready = bool(brain.available(opts.language).get("ok"))
    image_state = router.describe("image", None)
    if opts.images and not image_state.get("ok"):
        opts.images = False
        report["notes"].append("No picture model is installed, so no pictures were added. Install Qwen-Image 2.1 Turbo in AI Models.")
    if not ai_ready:
        note("No AI model is set up for Auto Edit: subtitles come from Whisper alone and no pictures are made. Download one in AI Models.")
    report["brain"] = brain.label(opts.language)
    report["planner"] = brain.planner_label()

    # What earlier reviews taught (profile.py). Each number starts at its default and moves only as reviews pile up.
    cut_prefs = profile.tighten_prefs()
    density = profile.emphasis_density(opts.emphasis_density)
    music_volume = profile.music_prefs(opts.music_volume)["volume"]
    sfx_prefs = profile.sfx_prefs()
    trim_prefs = profile.trim_prefs()
    report["memory"] = {"tighten": {k: cut_prefs[k] for k in ("min_gap", "keep", "avoid")}, "emphasis_density": density, "music_volume": music_volume,
                        "sfx": sfx_prefs, "trim": trim_prefs, "videos": len(profile.entries()), "lessons": profile.lessons()}
    models = [report["brain"], report["planner"]]

    # ── 1. sound ────────────────────────────────────────────
    with Timer(job, "audio"):
        def clean() -> Dict[str, Any]:
            return audio_clean.clean_audio(video, job.dir, mode=opts.denoise, target_lufs=opts.target_lufs, focus=opts.voice_focus,
                                           progress=lambda d: job.progress("audio", d.get("percent", 0) * 0.8, d.get("message", "")))

        from . import voice_focus

        cleaned, k_audio = stages.do("audio", [stagecache.code(audio_clean, voice_focus), stagecache.file_id(video), opts.denoise, opts.target_lufs, opts.voice_focus, stagecache.stamp(voice_focus.PRINT_FILE)],
                                     clean, {"clean.wav": job.dir / "clean.wav"})
        if cleaned.get("path"):
            cleaned["path"] = str(job.dir / "clean.wav")
        report["audio"] = {k: cleaned.get(k) for k in ("engine", "setting", "pregain_db", "before", "after", "verdict", "attempts", "focus")}
        base = OUTPUT_DIR / f"{stem}_clean.mp4" if cleaned.get("path") else video
        if not (cleaned.get("verdict") or {}).get("ok", True):
            report["flags"].append({"kind": "audio", "id": "audio", "text": "Noise removal was skipped or reduced", "reason": (cleaned.get("verdict") or {}).get("note", "")})
    # Two things are done beside the subtitle stage, which only needs the clean sound. First the clean sound is put back on
    # the picture (ten seconds of the card's video encoder, which the speech models do not use). Then the thinking-sound
    # model (manual/ear.py) hears that file: half a minute of the processor for a 90 second video, nothing from the card,
    # and what it hears is kept under the file's name, so the tighten step finds its answer waiting. Stage 3 is the first to
    # need the file and waits for it there; the listening is waited for by the tighten step.
    preparing: Optional[Beside] = None
    listening: Optional[Beside] = None
    if cleaned.get("path"):
        preparing = Beside(job, lambda b: audio_clean.mux_clean_video(video, Path(cleaned["path"]), base, stamp=k_audio))
        beside.append(preparing)
    if opts.tighten:
        listening = Beside(job, lambda b: (preparing.result.result() if preparing else None, _listen_ahead(base))[-1])
        beside.append(listening)

    # ── 2. subtitles ────────────────────────────────────────
    with Timer(job, "transcribe"):
        wav16 = job.dir / "asr" / "asr16.wav"
        (job.dir / "asr").mkdir(parents=True, exist_ok=True)

        def write_subtitles() -> Dict[str, Any]:
            return transcript.transcribe(Path(cleaned["path"] or base), job.dir / "asr", opts, ledger, progress=lambda f, m: job.progress("transcribe", f * 85, m), source=video)

        import learn
        import persian_voice
        import said
        import subtitle_notes

        from ai import ctc

        from . import tier

        result, k_words = stages.do("transcribe", [stagecache.code(transcript, ctc, learn, said, persian_voice, tier), k_audio, opts.language, opts.two_pass, opts.ai_correct, opts.listen_check, ai_ready, models,
                                                   stagecache.stamp(learn.MEMORY_FILE), stagecache.stamp(said.MEMORY_FILE), profile.hotwords(), subtitle_notes.describe()],
                                    write_subtitles, {"asr16.wav": wav16})
        captions = result["captions"]
        if not captions:
            raise RuntimeError("No speech was found in this video.")
        job.progress("transcribe", 88, "choosing the words to highlight")

        def highlight() -> Dict[str, Any]:
            marked = ai_subs.emphasize(captions, opts.language, mode="auto", density=density, wav=wav16 if wav16.exists() else None, replace=True)
            caps = _check_emphasis(marked["captions"], ledger, opts.language, ai_ready)
            caps, topped = ai_subs.top_up_emphasis(caps, opts.language, density, wav16 if wav16.exists() else None)
            return {"captions": caps, "report": {**marked["report"], "topped_up": topped}}

        k_marked = k_words
        try:
            marked, k_marked = stages.do("emphasis", [stagecache.code(ai_subs), k_words, density, ai_ready], highlight)
            captions, report["emphasis"] = marked["captions"], marked["report"]
        except Exception as exc:  # emphasis is a nicety: keep plain subtitles rather than fail the job
            note(f"Word highlighting failed ({exc}); subtitles are plain.")
        report["transcript"] = {k: result.get(k) for k in ("topic", "terms", "sources", "changes", "unsure", "stats", "model", "memory_refused")}
        for u in result.get("unsure", []):
            report["flags"].append({"kind": "subtitle", "id": f"w{u['word']}", "t": u["t"], "text": u["text"], "reason": "the word may be wrong; options: " + ", ".join(u["options"]), "probs": u["probs"]})
        job.write("captions.json", captions)
    topic = result.get("topic") or ""

    # ── 3. understand ───────────────────────────────────────
    with Timer(job, "analyze"):
        import analyzer

        if preparing is not None:           # a failure here is the job's: without this file there is nothing to edit
            preparing.wait(lambda f, m: job.progress("analyze", 5, "putting the clean sound back on the picture"))
        job.state["outputs"]["clean_video"] = str(base)
        job.save()
        duration = _probe_duration(base)

        job.progress("analyze", 20, "measuring pace and silences")
        try:
            analysis = analyzer.analyze(base, duration)
            report["analysis"] = {"pace_score": analysis.get("pace_score"), "silent_seconds": (analysis.get("audio") or {}).get("silent_seconds"),
                                  "speech_ratio": (analysis.get("audio") or {}).get("speech_ratio")}
        except Exception as exc:
            note(f"Pace analysis skipped: {exc}")
        seen: Dict[str, Any] = {"events": []}
        if opts.watch:
            job.progress("analyze", 40, "watching the footage")
            try:
                seen, _ = stages.do("watch", [stagecache.code(watch), stagecache.file_id(video), opts.quality, round(duration, 1)],
                                    lambda: watch.find(base, duration, progress=lambda f, m: job.progress("analyze", 40 + f * 55, m)))
            except Exception as exc:  # watching is an extra: the edit goes on from the subtitles and the sound alone
                seen = {"events": [], "error": str(exc)[:200]}
            report["watch"] = seen

    # ── 3b. tighten: dead air, hiccups and first takes inside the lesson ──
    cuts: List[List[float]] = []
    k_tight = k_marked
    if opts.tighten:
        try:
            if listening is not None:
                try:
                    listening.wait(lambda f, m: job.progress("analyze", 99, "listening for thinking sounds"))
                except Cancelled:
                    raise
                except Exception:       # the scan below listens itself, or says in its notes why it could not
                    pass

            def tighter() -> Dict[str, Any]:
                caps, made, rep = tighten(base, captions, opts.language, ledger=ledger, judge=ai_ready, prefs={k: cut_prefs[k] for k in ("min_gap", "keep", "avoid")})
                return {"captions": caps, "cuts": made, "report": rep}

            from manual import tidy as tidy_code, verbatim as verbatim_code

            tight, k_tight = stages.do("tighten", [stagecache.code(tidy_code, verbatim_code, cutcheck_code), k_marked, opts.language, ai_ready, cut_prefs["min_gap"], cut_prefs["keep"], cut_prefs["avoid"]], tighter)
            captions, cuts, tighten_report = tight["captions"], tight["cuts"], tight["report"]
            report["tighten"] = tighten_report
            for m in tighten_report.get("maybe", []):
                report["flags"].append({"kind": "retake", "id": f"retake{m['start']}", "t": m["start"], "end": m["end"], "text": m["removed"],
                                        "reason": "this may be a first take of the next sentence: «" + m["kept"] + "»" + (" (only it says: " + "، ".join(m["lost"]) + ")" if m.get("lost") else "")})
            for line in tighten_report.get("notes", []):
                note(line)
            job.write("captions.json", captions)
        except Exception as exc:  # tightening is an extra: the video is simply left as it is
            note(f"Tightening skipped: {exc}")

    # ── 3c. what the picture showed: trim past it, cut it, or flag it ──
    trim = render.trim_range(captions, duration, opts)
    if trim != (0.0, duration) and captions:
        # The start and end this user keeps moving to (profile.trim_prefs), never into the first or last word.
        trim = (max(0.0, min(trim[0] + trim_prefs["start"], float(captions[0]["start"]) - 0.1)), min(duration, max(trim[1] + trim_prefs["end"], float(captions[-1]["end"]) + 0.15)))
    if seen.get("events") and opts.trim_dead_air:
        decided = watch.apply(seen["events"], captions, trim, cuts, cut_inside=opts.tighten)
        trim, cuts = decided["trim"], decided["cuts"]
        report["watch"] = {**report.get("watch", {}), "decisions": decided["notes"]}
        report["flags"] += decided["flags"]
        for line in decided["notes"]:
            note(line)

    # ── 3d. the picture itself, started beside the planning ──
    # Everything above decided the edit on the footage as it was shot. From here it is known which part of the video is shown,
    # so the picture can be worked on (colour and sharpness, the new room, the new light): the seconds before the first word
    # and after the last, where the presenter leans in to start and stop the camera, are neither studied nor changed, so they
    # cost no time and cannot confuse the cut-out. A second of margin is worked on at both ends, so the start and the end can
    # still be nudged in Review. This work runs on the processor while the planning and the painting below use the graphics
    # card (`Beside`); the render waits for it. Only the AI upscale ("max") needs the card to itself and stays in its old place.
    finishing = opts.quality in ("high", "max") or bool(opts.backdrop) or opts.relight != "off"
    shown = (max(0.0, trim[0] - SCENE_MARGIN), min(duration, trim[1] + SCENE_MARGIN))
    clean = base

    def picture_work(progress: Callable[[float, str], None], cancel: Callable[[], None], alone: bool) -> Path:
        return _picture_work(clean, video, opts, stages, k_audio, report, duration, shown, progress, cancel, alone)

    lane: Optional[Beside] = None
    if finishing and opts.quality != "max":
        lane = Beside(job, lambda b: picture_work(b.progress, b.check, False))
        beside.append(lane)

    # ── 4. plan ─────────────────────────────────────────────
    slots: List[Dict[str, Any]] = []
    zooms: List[Dict[str, float]] = []
    with Timer(job, "plan"):
        # Two things the plan needs that do not depend on it are started now and collected at the end of the stage: where the
        # presenter's face is (frames looked at on the processor) and the chapter titles (one question to the model, answered
        # in a free slot while the director is thinking; when the director plans with a different model than the one that
        # writes, the titles wait until it is done, so the two models are not swapped in and out of the card).
        t0 = max(0.0, float(captions[0]["start"]) - render.TRIM_LEAD) if captions else 0.0
        t_end = min(duration, float(captions[-1]["end"]) + render.TRIM_TAIL) if captions else duration
        name_chapters = lambda b: stages.do("chapters", [k_tight, cuts, list(trim), topic, opts.language, models[0]],  # noqa: E731
                                            lambda: _name_chapters(captions, cuts, duration, opts, topic, trim))[0]
        facing = Beside(job, lambda b: framing.find_presenter(clean, t0, t_end)) if opts.zooms and opts.framing else None
        naming = Beside(job, name_chapters) if opts.chapters and models[0] == models[1] else None
        beside.extend(x for x in (facing, naming) if x)
        units = planner.sentence_units(captions)
        directed = False
        if opts.director and ai_ready and (opts.images or opts.zooms):
            def directing() -> Dict[str, Any]:
                s, z, d = director.direct(captions, duration, opts, ledger, topic=topic, cancel=job.check, cuts=cuts,
                                          progress=lambda f, m: job.progress("plan", 5 + f * 90, m))
                return {"slots": s, "zooms": z, "direction": d}

            planned, _ = stages.do("director", [stagecache.code(director, taste, profile), k_tight, cuts, round(duration, 2), topic, models, opts.images, opts.zooms, opts.director_think, opts.image_max_hold,
                                                opts.image_style, opts.image_flavor, taste.profile(), profile.picture_prefs(), profile.lessons()], directing)
            slots, zooms, direction = planned["slots"], planned["zooms"], planned["direction"]
            report["director"] = direction
            directed = bool(direction["answered"])
            if directed:
                note(f"The model edited step by step: {len(slots)} pictures (average {direction['summary']['mean_hold']:.1f}s each) and {len(zooms)} zooms.")
            else:
                note("The director model gave no usable answer" + (f" ({direction['steps'][0]['error']})" if direction["steps"] and direction["steps"][0].get("error") else "") + ": using the rule-based plan.")
        if directed:
            report["plan"] = {"topic": topic, "candidates": len(slots), "notes": (report["director"].get("refused") or [])[:20]}
        elif opts.images and ai_ready:
            job.progress("plan", 30, "choosing where pictures help")
            cands, info = planner.propose(units, duration, opts, topic_hint=topic)
            if not cands:
                note("The AI model proposed no usable picture moments" + (f" ({info['error']})" if info.get("error") else "") + ".")
            slots, plan_notes = planner.select(cands, units, duration, opts)
            for _ in range(2):      # a thin first proposal leaves long stretches bare: ask about the sentence in the middle of each
                extra = planner.gap_candidates(slots, units, duration, opts)
                if not extra:
                    break
                cands += extra
                slots, plan_notes = planner.select(cands, units, duration, opts)
            report["plan"] = {"topic": info.get("topic"), "candidates": len(cands), "notes": plan_notes}
        elif opts.images:
            note("Pictures skipped: no AI model.")
        if not directed:
            zooms = planner.zoom_moments(captions, slots, duration, opts)
        waiting = lambda f, m: job.progress("plan", 97, "finishing the plan")  # noqa: E731
        if facing is not None:
            zooms = _frame_the_video(facing.wait(waiting), (t0, t_end), captions, cuts, slots, zooms, opts, report)
        if opts.chapters:
            try:
                naming = naming or Beside(job, name_chapters)
                report["chapters"] = naming.wait(waiting)
            except Cancelled:
                raise
            except Exception as exc:  # chapters are a nicety
                note(f"Chapters skipped: {exc}")
        issues = director.check(slots, duration, opts) if directed else planner.validate(slots, duration, opts)
        report["plan_issues"] = issues
        report["slots"] = slots
        report["zooms"] = zooms
        job.write("plan.json", {"slots": slots, "zooms": zooms, "issues": issues})

    # ── 5. pictures (and music) ─────────────────────────────
    images: Dict[str, Dict[str, Any]] = {}
    tracks: List[Dict[str, Any]] = []
    with Timer(job, "assets"):
        if slots:
            width, height = render._probe_size(base)
            made = _pictures(slots, job, opts, ledger, width, height, stages, lambda f, m: job.progress("assets", f * (70 if opts.music else 100), m))
            images = {m["id"]: m for m in made}
            for m in made:
                if m["flagged"]:
                    report["flags"].append({"kind": "image", "id": m["id"], "text": next((s["concept"] for s in slots if s["id"] == m["id"]), ""),
                                            "reason": "; ".join(m.get("failed") or []) or "the picture is only an acceptable match", "score": m["score"]})
            report["images"] = [{k: m.get(k) for k in ("id", "path", "score", "passed", "flagged", "answers", "failed", "attempts", "reused", "library", "lettering")} for m in made]
        if opts.music and ai_ready:
            from . import music as auto_music

            job.progress("assets", 75, "composing background music")
            opts.music_volume = music_volume
            track, music_report = auto_music.make_music(duration, topic, opts, ledger, job.dir / "music", progress=lambda f, m: job.progress("assets", 75 + 25 * f, m))
            report["music"] = music_report
            if track:
                tracks.append(track)
            elif music_report.get("flag"):
                report["flags"].append({"kind": "music", "id": "music", "text": "Background music", "reason": music_report["flag"]})

    # ── 6. the finished picture, then the render ────────────
    with Timer(job, "render"):
        lead = 45.0 if finishing else 0.0
        if finishing:
            show = lambda f, m: job.progress("render", 2 + (lead - 3) * f, m)  # noqa: E731
            try:
                if lane is None:
                    raise CardBusy()
                base = lane.wait(show)          # usually long done: it had the whole planning and painting to itself
                report["timings"]["picture_beside"] = lane.seconds
            except CardBusy:
                base = picture_work(show, job.check, True)
            job.state["outputs"]["clean_video"] = str(base)
            job.save()
        preset = render.subtitle_preset(opts.preset_id)
        project = render.assemble_project(video=base, duration=duration, captions=captions, slots=slots, images=images, zooms=zooms, tracks=tracks,
                                          options=opts, preset=preset, flags={"count": len(report["flags"])}, cuts=cuts, trim=trim)
        if opts.sfx and not sfx_prefs["off"]:
            try:
                shown = [s for s in slots if images.get(s["id"], {}).get("path")]
                track, report["sfx"] = sfx.make_track(project, shown, duration, job.dir / "sfx.wav", sfx_prefs["volume"],
                                                      lambda t: render.output_time(project, t, duration), render.media_url)
                if track:
                    project["tracks"].append(track)
            except Exception as exc:  # the effects are a finish: a video without them is still the video
                note(f"Sound effects skipped: {exc}")
        elif opts.sfx:
            note("Sound effects were left out: you muted or removed them in your earlier reviews.")
        job.write("project.json", project)
        job.write("project.auto.json", project)        # the edit as the editor made it: what the user's version is compared with later
        final = OUTPUT_DIR / f"{stem}_auto.mp4"
        # The title, description and thumbnail are made from the plan and the footage, not from the finished file, so the model
        # writes them while ffmpeg renders.
        kit: Optional[Beside] = None
        if opts.kit and ai_ready:
            kit = Beside(job, lambda b: kit_maker.make(base, stem, captions, cuts, slots, topic, opts.language, OUTPUT_DIR, chapters_text=(report.get("chapters") or {}).get("text", ""),
                                                       voice=profile.describe("kit"), media_url=render.media_url))
            beside.append(kit)
        render.render_video(project, final, duration, progress=lambda f, m: job.progress("render", lead + f * (100 - lead), m))
        job.state["outputs"].update(video=str(final), project=str(job.dir / "project.json"))
        job.save()

    # ── 7. final check ──────────────────────────────────────
    with Timer(job, "verify"):
        if ai_ready and not opts.draft:
            check = render.verify_render(final, project, ledger, opts.language, progress=lambda f, m: job.progress("verify", f * 45, m), duration=duration)
            # Whether a subtitle is cut off is measured (render.subtitle_reaches_edge), not asked of the model; either way a problem found here is
            # shown as a flag in Review and never re-renders the video by itself.
            report["render_check"] = check
            for issue in check["issues"]:
                report["flags"].append({"kind": "render", "id": "render", "text": issue, "reason": "found in the finished video"})
        if kit is not None:
            try:
                report["kit"] = kit.wait(lambda f, m: job.progress("verify", 60, "writing the title, description and thumbnail"))
                for line in report["kit"].get("notes", []):
                    note(line)
                if (report["kit"].get("thumbnail") or {}).get("path"):
                    job.state["outputs"]["thumbnail"] = report["kit"]["thumbnail"]["path"]
            except Cancelled:
                raise
            except Exception as exc:  # the kit is an extra
                note(f"The publishing kit was skipped: {exc}")
        ledger.save(job.dir / "decisions.jsonl")
        report["decisions"] = ledger.summary()
        report["seconds"] = round(time.time() - started, 1)
        report["flags"] = sorted(report["flags"], key=lambda f: (f.get("t") is None, f.get("t") or 0))
        job.write("report.json", report)
        try:        # remember this video: how the presenter spoke and what the editor did (the account of it is written later, when idle)
            profile.observe(job.id, str(video), captions, report, project)
        except Exception as exc:
            note(f"The memory was not updated: {exc}")
        stagecache.prune()
        runtimes.stop_all()
        runtimes.release_whisper()      # the speech model lives in this process: left alone it holds 2 GB of the card until the next job


SCENE_MARGIN = 1.0          # seconds of footage studied before the first and after the last second the edit shows ...
WORK_MARGIN = 6.0           # ... and seconds changed there, so the start and the end can be moved that far out in Review


def _listen_ahead(video: Path) -> None:
    """Have the thinking-sound model hear `video` now, so the tighten step finds what it heard already stored
    (ear.filled_pauses_of_file keeps it under the file's name, size and time)."""
    from manual import ear, tidy

    if ear.available():
        ear.filled_pauses_of_file(video, tidy._decode(video))


def _picture_work(base: Path, source: Path, opts: Options, stages: Stages, k_video: str, report: Dict[str, Any], duration: float, shown: tuple,
                  progress: Callable[[float, str], None], cancel: Callable[[], None], alone: bool) -> Path:
    """The video the render is made from: `base` with its colour and sharpness improved (quality "high" / "max") and then
    its room and light changed (`_new_scene`), whichever of these the options ask for. `progress(fraction, message)` covers
    both steps. `alone` False means the graphics card is in use by the planning or the painting meanwhile: nothing here may
    stop those models, and a step whose encoder finds no room on the card raises CardBusy instead of giving up."""
    stem = source.stem
    scene = bool(opts.backdrop) or opts.relight != "off"
    if scene and opts.quality == "high":
        # Both are asked for: the colour and sharpness filters are put on the frames as they are read for the new room, so the
        # video is decoded and encoded once instead of twice (one loss of quality fewer, and half a minute a video).
        progress(0.0, "measuring the picture")
        filters, notes = _look(base, duration)
        made = _new_scene(base, source, opts, stages, k_video, report, OUTPUT_DIR / f"{stem}_scene.mp4", shown,
                          lambda f, m: progress(0.05 + 0.95 * f, m), cancel, alone, look=",".join(filters))
        if made != base:
            report["quality"] = {"level": opts.quality, "steps": notes, "pass": "with the new scene"}
            return made
        scene = False               # the room and the light could not be changed (the notes say why): the picture is still improved
    if opts.quality in ("high", "max"):
        progress(0.0, "improving the picture quality")
        try:
            base, report["quality"] = _improve_picture(base, OUTPUT_DIR / f"{stem}_clean_hq.mp4", opts.quality, duration=duration)
        except RuntimeError as exc:
            if alone:
                raise
            raise CardBusy(str(exc)) from exc
    cancel()
    if scene:
        base = _new_scene(base, source, opts, stages, k_video, report, OUTPUT_DIR / f"{stem}_scene.mp4", shown,
                          lambda f, m: progress(0.1 + 0.9 * f, m), cancel, alone)
    return base


def _new_scene(base: Path, source: Path, opts: Options, stages: Stages, k_video: str, report: Dict[str, Any], out: Path,
               shown: tuple, progress: Callable[[float, str], None], cancel: Callable[[], None], alone: bool = True, look: str = "") -> Path:
    """The clean video with the room behind the presenter replaced by the chosen picture and/or the presenter relit (backdrop.py,
    relight.py: one pass over the frames does both), or `base` itself when that cannot be done well: the reason then goes into
    the notes and the edit carries on with the video as it was filmed.

    Everything after this step (zooms, pictures, subtitles, the thumbnail) is made from the returned video, so the new room and
    the new light are simply what the video looks like from here on. `shown` is the part of the video the edit shows (start,
    end in seconds): only it is studied and changed, and it is looked at again afterwards (`backdrop.check`). `source` is the
    video the job was started on: the things the user marked to keep or to remove in the tune window are stored under it.
    `alone` False: the models of other stages are on the graphics card right now and stay there; if the encoder then finds
    no room, CardBusy is raised (and nothing is stored), so the caller can do this again once the card is free. In that case
    the encoding is done on the processor, which is idle then, so the card and its memory stay with those models. `look` is a
    chain of ffmpeg filters put on every frame as it is read (see `_look`)."""
    from ai import improve

    from . import backdrop, backdrop_paint, relight, stagecache

    note = report["notes"].append
    picture = backdrop.find(opts.backdrop) if opts.backdrop else None
    if opts.backdrop and not picture:
        note(f"The background «{opts.backdrop}» is not in the backdrops folder, so the room was left as it is.")
    light: Any = "auto" if opts.relight == "auto" else opts.light if opts.relight == "custom" and not relight.is_neutral(relight.clean(opts.light)) else None
    if not picture and light is None:
        return base
    if not backdrop.available():
        note("The background and the light were not changed: the subject models are not installed (AI Models, Subject tools).")
        return base

    length = _probe_duration(base)
    worked = (max(0.0, shown[0] - (WORK_MARGIN - SCENE_MARGIN)), min(length, shown[1] + (WORK_MARGIN - SCENE_MARGIN)))

    def make() -> Dict[str, Any]:
        if alone:
            runtimes.free_gpu()     # the encoder wants room on the card, and so does the person model, which may now use it
            backdrop.return_to_card()
        made = backdrop.replace(base, picture, out, blur=opts.backdrop_blur, marks_of=source, light=light, span=shown, work=worked, card=alone, look=look,
                                progress=progress, cancel=cancel)
        if made.get("encoder_failed"):          # not an answer about this video: never stored, so the next try really tries
            raise (RuntimeError if alone else CardBusy)(made.get("why") or "the encoder stopped")
        return made

    try:
        done, _ = stages.do("scene", [stagecache.code(backdrop, relight, improve), k_video, opts.quality, stagecache.file_id(picture) if picture else "", opts.backdrop_blur,
                                      backdrop.tweaks_stamp(source), light, [round(t, 1) for t in shown], [round(t, 1) for t in worked], look], make, {"scene.mp4": out})
    except (Cancelled, CardBusy):
        raise
    except Exception as exc:        # a new room and new light are extras: the edit goes on without them
        note(f"The background and the light were not changed ({exc}).")
        return base
    finally:
        backdrop.release()
    ok = bool(done.get("ok")) and out.is_file()
    if picture:
        report["backdrop"] = {**{k: done.get(k) for k in ("why", "frames", "seconds", "moved", "background_share", "marks", "following")}, "ok": ok, "id": opts.backdrop}
        if ok:
            backdrop_paint.chose(opts.backdrop)
    if light is not None:
        report["relight"] = {"ok": ok, "why": done.get("why", ""), "mode": opts.relight, "light": done.get("light"), "reasons": done.get("light_why", [])}
    if not ok:
        note(f"The {'background' if picture else 'light'} was not changed: {done.get('why') or 'the new video is missing'}.")
        return base
    if picture and done.get("following"):
        note("The camera was held in the hand: the new background moves with it, as a real room would.")
    elif picture:
        # Looked at again before it goes into the render: the new room has to be there from the first shown second to the last.
        # (Not for a hand-held video: there the background is somewhere else in every frame, so it cannot be compared.)
        try:
            seen = backdrop.check(out, picture, blur=opts.backdrop_blur, span=shown, share=float(done.get("background_share") or 0.0))
            report["backdrop"]["check"] = seen
            for t in seen["bad"]:
                report["flags"].append({"kind": "backdrop", "id": f"backdrop{t}", "t": t, "text": "The old room may still show here",
                                        "reason": "little of the new background was found in this frame; mark what should go in Tune what stays"})
        except Exception as exc:
            note(f"The new background could not be checked ({exc}).")
    if worked[0] > 0.05 or worked[1] < length - 0.05:
        note(f"The room and the light were changed from {worked[0]:.1f}s to {worked[1]:.1f}s: the part this edit shows and {WORK_MARGIN:.0f} seconds either side. If you move the start or the end further out than that in Review, run the edit again.")
    return out


def _pictures(slots: List[Dict[str, Any]], job: Job, opts: Options, ledger: Ledger, width: int, height: int, stages: Stages,
              progress: Callable[[float, str], None]) -> List[Dict[str, Any]]:
    """Every slot's picture: one the user kept for the same subject in an earlier video when there is one (gallery.py), else
    the one painted for the same prompt in an earlier run (unless the user deleted that very picture), and only the rest
    are painted and judged.

    A picture is the same when its prompt, subject, kind, style, size and frame shape are (not its time or its id), so changing
    the plan or another option repaints only what really changed. Results come back in the order of `slots`."""
    from . import stagecache

    folder = job.dir / "images"
    folder.mkdir(parents=True, exist_ok=True)
    from . import gallery, lettering

    keys = {s["id"]: stagecache.key("picture", stagecache.code(assets, lettering), opts.draft, opts.lettering, opts.language, s.get("sentence_text"), s.get("prompt"), s.get("concept"), s.get("kind"), s.get("sense"), opts.image_quality, opts.image_flavor, opts.image_retries,
                                    assets.aspect_for(width, height), width, height) for s in slots}
    made: Dict[str, Dict[str, Any]] = {}
    for s in slots:
        kept = gallery.find(s, opts, width, height)
        if not kept:
            continue
        final = folder / f"{s['id']}.png"
        shutil.copy(kept["path"], final)
        crossed = ""
        if s.get("sense") == "negated":
            try:
                crossed = str(assets.stamp_no(final))
            except (OSError, ValueError):
                crossed = ""
        made[s["id"]] = {"id": s["id"], "path": str(final), "crossed": crossed, "score": 1.0, "passed": True, "flagged": False, "answers": {}, "failed": [],
                         "attempts": [], "prompt": kept["prompt"] or s.get("prompt", ""), "lettering": None, "reused": True, "library": True}
        gallery.used(kept["name"])
    if not opts.fresh:
        for s in slots:
            if s["id"] in made:
                continue
            stored = stagecache.load(keys[s["id"]])
            if not isinstance(stored, dict) or not stored.get("path"):
                continue
            final = folder / f"{s['id']}.png"
            if not stagecache.fetch(keys[s["id"]], "picture.png", final):
                continue
            if gallery.refused(final):          # the user threw exactly this picture out before: paint the subject anew
                final.unlink(missing_ok=True)
                continue
            crossed = folder / f"{s['id']}_no.png"
            has_cross = stagecache.fetch(keys[s["id"]], "crossed.png", crossed)
            made[s["id"]] = {**stored, "id": s["id"], "path": str(final), "crossed": str(crossed) if has_cross else "", "reused": True}
    todo = [s for s in slots if s["id"] not in made]
    if todo:
        for m in assets.make_images(todo, folder, opts, ledger, frame_w=width, frame_h=height, progress=progress, cancel=job.check):
            made[m["id"]] = m
            if m.get("path"):
                files = {"picture.png": Path(m["path"])}
                if m.get("crossed"):
                    files["crossed.png"] = Path(m["crossed"])
                stagecache.save(keys[m["id"]], {k: m.get(k) for k in ("path", "score", "passed", "flagged", "answers", "failed", "prompt", "lettering")}, files)
    job.state.setdefault("outputs", {})
    reused = sum(1 for m in made.values() if m.get("reused"))
    if reused:
        mine = sum(1 for m in made.values() if m.get("library"))
        stages.report["cache"]["pictures"] = f"{reused} of {len(slots)} reused" + (f" ({mine} from the pictures you kept before)" if mine else "")
    return [made[s["id"]] for s in slots if s["id"] in made]


def _frame_the_video(face: Optional[Dict[str, float]], span: tuple, captions: List[Dict[str, Any]], cuts: List[List[float]], slots: List[Dict[str, Any]],
                     emphasis: List[Dict[str, float]], opts: Options, report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The zooms of the whole video: the emphasis zooms already chosen plus a schedule of wide / push-in shots (framing.py).
    `face` is where the presenter is (framing.find_presenter, or None), `span` the (first, last) second that is framed."""
    from . import framing, taste

    t0, t_end = span
    cutaways = [(float(s["start"]), float(s["end"])) for s in slots if (s.get("layout") or ("cutaway" if opts.image_style == "auto" else opts.image_style)) == "cutaway"]
    lines = [(float(c["start"]), float(c["end"])) for c in captions]
    zooms, info = framing.plan(lines, cuts, cutaways, emphasis, t0, t_end, style=opts.framing_style, face=face, zoom_scale=taste.zoom_scale())
    report["framing"] = info
    return zooms


def _name_chapters(captions: List[Dict[str, Any]], cuts: List[List[float]], duration: float, opts: Options, topic: str,
                   trim: Optional[tuple] = None) -> Dict[str, Any]:
    """Chapter titles for the lesson, with their seconds in the finished video (after the trim and the cuts)."""
    from . import chapters

    start, end = trim or render.trim_range(captions, duration, opts)
    project = {"edit": {"trimStart": start, "trimEnd": end, "cuts": cuts}}
    to_output = lambda t: render.output_time(project, t, duration)  # noqa: E731
    return chapters.make([{"start": c["start"], "text": c["text"]} for c in captions], to_output, to_output(end), opts.language, topic)


def _look(video: Path, duration: float) -> tuple[List[str], List[str]]:
    """The ffmpeg filters of quality "high" for this video, and what each does in words: an exposure and colour fix measured
    on the video itself (ai/improve.py; nothing when it needs none), a light denoise and a gentle sharpen."""
    from ai import improve

    chain, notes = improve.enhance_filter(improve.measure(video, duration))
    return ([chain] if chain else []) + ["hqdn3d=1.2:1.2:2.0:2.0", "cas=strength=0.30"], notes + ["light denoise", "gentle sharpen"]


def _improve_picture(src: Path, out: Path, level: str, duration: float) -> tuple[Path, Dict[str, Any]]:
    """"high": one pass with a measured exposure/colour fix, a light denoise and a gentle sharpen.
    "max": the same after an AI 2x upscale of every frame (slow: minutes per minute of video).

    The footage is already good, so the filters are mild: they remove phone-sensor noise and soft
    edges without a visible "processed" look. Returns (new file, what was done).
    """
    import subprocess

    from ai import improve
    from editor import _video_encoder_args

    done: Dict[str, Any] = {"level": level, "steps": []}
    work = src
    if level == "max":
        up = out.with_name(out.stem + "_up.mp4")
        improve.upscale(src, up, scale=2, model="photo", start=0.0, length=0.0, cb=None)
        work = up
        done["steps"].append("AI upscale 2x (Real-ESRGAN)")
    filters, notes = _look(work, duration)
    done["steps"] += notes
    proc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work), "-vf", ",".join(filters), *_video_encoder_args("mp4", "high"),
                           "-c:a", "copy", "-movflags", "+faststart", str(out)], capture_output=True, text=True, timeout=7200)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError("Improving the picture failed: " + proc.stderr[-300:])
    return out, done


def _check_emphasis(captions: List[Dict[str, Any]], ledger: Ledger, language: str, ai_ready: bool) -> List[Dict[str, Any]]:
    """Ask "is this word really worth highlighting?" of each chosen word; drop the ones the model doubts."""
    if not ai_ready:
        return captions
    chosen = [(cap, w) for cap in captions for w in cap.get("words", []) if w.get("is_important")]
    answers = brain.together(lambda cw: brain.yes_no("subtitle.emphasis", cw[1].get("id", ""), f"Subtitle line (Persian): {cw[0]['text']}",
                                                     f"Is «{cw[1]['text']}» a key word of this line that deserves to be shown bigger to draw attention?",
                                                     ledger=ledger, language=language, note=cw[1]["text"]), chosen)
    for (_, w), d in zip(chosen, answers):
        if d is not None and d.p_yes() < 0.3:
            w["is_important"] = False
    return captions


def regenerate_picture(job_id: str, slot_id: str, prompt: Optional[str] = None, progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, Any]:
    """Remake one picture of a finished job (optionally from a new prompt) and put it into the saved project.

    The picture goes through the same paint -> judge -> remake loop as in the job. The project's layer
    keeps its id and time range, so anything the user already changed in the Review tab stays.
    """
    from . import jobs

    plan = jobs.read_json(job_id, "plan.json")
    project = jobs.read_json(job_id, "project.json")
    if not plan or not project:
        raise KeyError("This job has no finished plan yet")
    slot = next((s for s in plan["slots"] if s["id"] == slot_id), None)
    if slot is None:
        raise KeyError("Unknown picture")
    if prompt and prompt.strip():
        slot["prompt"] = " ".join(prompt.split())[:400]
    opts = Options.from_dict(project["ai"]["options"])
    video = Path(project["video"])
    width, height = render._probe_size(video)
    ledger = Ledger()
    folder = jobs.job_dir(job_id) / "images" / f"remake_{int(time.time())}"
    result = assets.make_images([slot], folder, opts, ledger, frame_w=width, frame_h=height, progress=progress)[0]
    if not result.get("path"):
        raise RuntimeError("The picture could not be made. Check that the image model is installed.")
    made = render.overlays_for(slot, result, width, height, opts)
    overlay = made[0]
    kept = [o for o in project["overlays"] if o["id"] not in {m["id"] for m in made}]
    old = next((o for o in project["overlays"] if o["id"] == slot_id), None)
    if old:                       # keep the user's own timing / position / size
        overlay.update({k: old[k] for k in ("x", "y", "scale", "start", "end", "opacity", "fadeIn", "fadeOut") if k in old})
        for extra in made[1:]:    # the "do not" mark sits exactly on its picture and leaves with it
            extra.update({k: old[k] for k in ("x", "y", "scale", "end", "opacity", "fadeOut") if k in old})
    project["overlays"] = sorted(kept + made, key=lambda o: o["start"])
    jobs_dir = jobs.job_dir(job_id)
    (jobs_dir / "project.json").write_text(__import__("json").dumps(project, ensure_ascii=False), encoding="utf-8")
    (jobs_dir / "plan.json").write_text(__import__("json").dumps(plan, ensure_ascii=False), encoding="utf-8")
    runtimes.stop_all()
    return overlay
