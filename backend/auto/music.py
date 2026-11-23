"""Optional background music: pick a style, make it, listen to it, remake if it is wrong.

Educational speech needs music that stays out of the way, so the checks are about
*not interfering*: no singing (it would fight the narrator), calm enough to sit under
a voice, no glitches, steady loudness, long enough. Numbers are measured first
(`measure`), then the small model listens to a slice of the track and answers typed
questions. Up to `MAX_TRIES` tracks are made; the best one is kept, and a track that never
passed is still used (quietly, ducked under the voice) but flagged for the Review tab.
"""
from __future__ import annotations

import io
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import soundfile as sf

from ai import music as ai_music

from . import brain
from .decisions import Ledger
from .options import Options
from .render import media_url

Progress = Optional[Callable[[float, str], None]]
MAX_TRIES = 2
CALM_STYLES = ["calm_ambient", "chill_lofi", "nature_meditation", "sad_piano", "romantic", "corporate", "jazz_cafe", "happy_acoustic"]


def pick_style(topic: str, options: Options) -> str:
    """The user's choice, or the model's pick among calm styles that suit the topic and this presenter.

    What the memory knows goes into the choice (profile.music_prefs): a style the user removed in two or more reviews is not
    offered again, and the model is told which styles they kept and how fast the presenter speaks."""
    if options.music_style not in ("", "auto") and ai_music.mood(options.music_style):
        return options.music_style
    from . import profile

    prefs = profile.music_prefs()
    styles = [s for s in CALM_STYLES if s not in prefs["disliked"]] or CALM_STYLES
    known = profile.describe("music")
    schema = {"type": "object", "properties": {"style": {"type": "string", "enum": styles}}, "required": ["style"]}
    data, _ = brain.ask_json("You choose quiet background music for a spoken educational video. Reply with the best `style`.",
                             f"Lesson topic: {topic or 'an educational lesson'}\n" + (f"About this presenter: {known}\n" if known else "") + "Styles: " + ", ".join(styles),
                             schema, temperature=0.2, max_tokens=60, language=options.language)
    style = data.get("style") if isinstance(data, dict) else None
    return style if style in styles else (prefs["liked"][0] if prefs["liked"] and prefs["liked"][0] in styles else styles[0] if "calm_ambient" not in styles else "calm_ambient")


def measure(path: Path, wanted_seconds: float) -> Dict[str, Any]:
    """Loudness, true peak, share of near-silence and length, from ffmpeg."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true,silencedetect=n=-50dB:d=1.0", "-f", "null", "-"],
                         capture_output=True, text=True, timeout=300).stderr
    lufs = re.findall(r"I:\s+(-?[\d.]+) LUFS", out)
    peak = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", out)
    silent = sum(float(x) for x in re.findall(r"silence_duration: ([\d.]+)", out))
    seconds = ai_music._probe_seconds(path)
    return {"lufs": float(lufs[-1]) if lufs else -70.0, "true_peak": float(peak[-1]) if peak else 0.0, "seconds": round(seconds, 1),
            "silent_share": round(silent / max(1.0, seconds), 3), "long_enough": seconds >= wanted_seconds * 0.9}


def listen(path: Path, ledger: Ledger, language: str) -> Dict[str, float]:
    """Ask three typed questions about a 20 s slice from the middle of the track."""
    data, sr = sf.read(str(path), dtype="int16")
    mid = len(data) // 2
    clip = data[max(0, mid - 10 * sr): mid + 10 * sr]
    if clip.ndim > 1:
        clip = clip.mean(axis=1).astype("int16")
    buf = io.BytesIO()
    sf.write(buf, clip, sr, format="WAV", subtype="PCM_16")
    wav = buf.getvalue()
    qs = [("instrumental", "Is this music purely instrumental, with no singing or spoken voice?", True),
          ("calm", "Is this music calm and soft enough to play quietly behind a person talking without distracting?", True),
          ("glitchy", "Does this audio contain noise, glitches, clicks or distortion?", False)]
    answers: Dict[str, float] = {}
    for key, question, _ in qs:
        d = brain.yes_no(f"music.{key}", path.name, "Listen to the audio clip.", question, ledger=ledger, audios=[wav], language=language)
        if d is not None:
            answers[key] = d.p_yes()
    return answers


def make_music(duration: float, topic: str, options: Options, ledger: Ledger, out_dir: Path, progress: Progress = None) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Returns (studio track dict or None, report). The track loops under the voice and ducks while it speaks."""
    say = lambda f, m: progress and progress(f, m)
    style = pick_style(topic, options)
    report: Dict[str, Any] = {"style": style, "tries": []}
    best: Optional[Dict[str, Any]] = None
    styles = [style] + [s for s in CALM_STYLES if s != style][:MAX_TRIES]
    for k in range(MAX_TRIES):
        say(k / MAX_TRIES, f"composing ({styles[k].replace('_', ' ')})")
        try:
            made = ai_music.generate("", min(300.0, duration + 6.0), out_dir, mood_id=styles[k], variations=1, seed=-1)
        except Exception as exc:
            report["tries"].append({"style": styles[k], "error": str(exc)[:300]})
            report["flag"] = f"Music could not be made: {exc}"
            continue
        path = Path(made[0]["path"])
        nums = measure(path, min(300.0, duration))
        heard = listen(path, ledger, options.language)
        bad: List[str] = []
        if not nums["long_enough"]:
            bad.append("too short")
        if nums["silent_share"] > 0.2:
            bad.append("long silences")
        if nums["true_peak"] > 1.0:       # a decoded mp3 often reads 0..+0.5 dB between samples; only gross overs matter
            bad.append("clipping")
        if heard.get("instrumental", 1.0) < 0.25:   # the audio listener is a weak judge of "voice vs pad": only clear cases count
            bad.append("has singing or voice")
        if heard.get("calm", 1.0) < 0.35:
            bad.append("too busy under a voice")
        if heard.get("glitchy", 0.0) > 0.6:
            bad.append("glitches")
        score = 1.0 - 0.25 * len(bad) + 0.3 * heard.get("calm", 0.5) + 0.2 * heard.get("instrumental", 0.5)
        entry = {"style": styles[k], "engine": made[0].get("engine", ""), "path": str(path), "measure": nums, "heard": {a: round(b, 3) for a, b in heard.items()}, "problems": bad, "score": round(score, 3)}
        report["tries"].append(entry)
        if best is None or score > best["score"]:
            best = entry
        if not bad:
            break
    if best is None:
        return None, report
    report["chosen"] = best["path"]
    if best["problems"]:
        report["flag"] = "The music was kept but may be imperfect: " + ", ".join(best["problems"])
    path = Path(best["path"])
    track = {"id": "music_auto", "name": f"AI music · {best['style'].replace('_', ' ')}", "path": str(path), "url": media_url(path), "kind": "music", "style": best["style"], "start": 0, "trimIn": 0,
             "duration": 0, "mediaDuration": best["measure"]["seconds"], "volume": options.music_volume, "fadeIn": 1.5, "fadeOut": 3.0, "loop": True, "duck": True,
             "duckAmount": 0.6, "speed": 1, "muted": False, "fx": {"preset": "none", "bass": 0, "mid": 0, "treble": 0, "pitch": 0, "denoise": False, "normalize": False},
             "credit": "AI generated with " + (best.get("engine") or "a local music model")}
    return track, report
