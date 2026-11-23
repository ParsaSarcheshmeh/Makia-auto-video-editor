#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyzer.py — "Where does this video need work?" analysis.

It scans a clip once for sound and once for picture, then turns the raw
measurements into editing suggestions the studio can apply in one click:

  sound    ffmpeg decodes mono 16 kHz PCM → numpy RMS per 50 ms window →
           silent stretches (below a threshold relative to the speech level),
           loudness per second, peaks.
  picture  ffmpeg decodes tiny 64×36 grey frames at 5 fps → frame-to-frame
           difference → motion per second, scene cuts (big jumps), static
           stretches (almost no change), black frames (very dark).

Suggestions carry a `kind`, a time range in source seconds and an `action`
the UI knows how to run (cut, title, image, music, zoom). Nothing here edits
the video — it only reports.

Beat detection for music tracks lives here too (`detect_beats`) because it
reuses the same PCM decoder.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PCM_RATE = 16000
WINDOW = 0.05          # seconds per RMS window
VIDEO_FPS = 5.0
THUMB_W, THUMB_H = 64, 36


def _decode_pcm(path: Path, rate: int = PCM_RATE, max_seconds: float = 3 * 3600) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-t", f"{max_seconds:.0f}", "-vn", "-ac", "1",
         "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True, check=False,
    )
    if proc.returncode != 0 and not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _decode_frames(path: Path, max_seconds: float = 3 * 3600) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-t", f"{max_seconds:.0f}", "-an",
         "-vf", f"fps={VIDEO_FPS},scale={THUMB_W}:{THUMB_H},format=gray", "-f", "rawvideo", "-"],
        capture_output=True, check=False,
    )
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    frames = raw.size // (THUMB_W * THUMB_H)
    return raw[: frames * THUMB_W * THUMB_H].reshape(frames, THUMB_H, THUMB_W).astype(np.float32)


def _runs(mask: np.ndarray, step: float, min_len: float) -> List[Tuple[float, float]]:
    """Contiguous True runs of a boolean array as (start, end) seconds."""
    out: List[Tuple[float, float]] = []
    start: Optional[int] = None
    for i, flag in enumerate(list(mask) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            a, b = start * step, i * step
            if b - a >= min_len:
                out.append((round(a, 2), round(b, 2)))
            start = None
    return out


def analyze_audio(path: Path, silence_db: Optional[float] = None, min_silence: float = 0.6) -> Dict[str, Any]:
    pcm = _decode_pcm(path)
    if pcm.size < PCM_RATE // 2:
        return {"has_audio": False, "silences": [], "loudness": [], "speech_ratio": 0.0}
    hop = int(PCM_RATE * WINDOW)
    n = pcm.size // hop
    frames = pcm[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    # Threshold relative to the talking level: 25 dB under the 90th percentile,
    # never above -30 dBFS, never below -60 dBFS.
    speech_level = float(np.percentile(db, 90))
    threshold = silence_db if silence_db is not None else max(-60.0, min(-30.0, speech_level - 25.0))
    quiet = db < threshold
    # A click or breath shorter than 150 ms must not break a silence in two.
    blip = int(0.15 / WINDOW)
    i = 0
    while i < n:
        if not quiet[i]:
            j = i
            while j < n and not quiet[j]:
                j += 1
            if 0 < i and j < n and j - i <= blip:
                quiet[i:j] = True
            i = j
        else:
            i += 1
    silences = _runs(quiet, WINDOW, min_silence)
    per_sec = max(1, int(1 / WINDOW))
    secs = n // per_sec
    loud = [round(float(np.max(db[i * per_sec:(i + 1) * per_sec])), 1) for i in range(secs)]
    silent_total = sum(b - a for a, b in silences)
    total = n * WINDOW
    return {
        "has_audio": True,
        "threshold_db": round(threshold, 1),
        "speech_level_db": round(speech_level, 1),
        "silences": [{"start": a, "end": b} for a, b in silences],
        "silent_seconds": round(silent_total, 2),
        "speech_ratio": round(1.0 - silent_total / max(0.1, total), 3),
        "loudness": loud,
        "peak_db": round(float(np.max(db)), 1),
    }


def analyze_video(path: Path) -> Dict[str, Any]:
    frames = _decode_frames(path)
    if frames.shape[0] < 2:
        return {"scenes": [], "static": [], "black": [], "motion": []}
    diff = np.mean(np.abs(np.diff(frames, axis=0)), axis=(1, 2))  # 0..255 per step
    step = 1.0 / VIDEO_FPS
    brightness = np.mean(frames, axis=(1, 2))
    # A scene cut is a jump far above the local motion level.
    med = float(np.median(diff)) + 1e-3
    scenes: List[float] = []
    last = -10.0
    for i, d in enumerate(diff):
        t = (i + 1) * step
        if d > max(22.0, med * 6) and t - last > 0.8:
            scenes.append(round(t, 2))
            last = t
    static = _runs(np.concatenate([[False], diff < 1.2]), step, 3.0)
    black = _runs(brightness < 18, step, 0.4)
    per_sec = int(VIDEO_FPS)
    motion = [round(float(np.mean(diff[i * per_sec:(i + 1) * per_sec])), 2)
              for i in range(len(diff) // per_sec)]
    return {
        "scenes": scenes,
        "static": [{"start": a, "end": b} for a, b in static],
        "black": [{"start": a, "end": b} for a, b in black],
        "motion": motion,
        "avg_motion": round(float(np.mean(diff)), 2),
    }


def _suggest(audio: Dict[str, Any], video: Dict[str, Any], duration: float,
             pad: float) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def add(kind: str, start: float, end: float, title: str, detail: str, action: str, severity: str = "medium") -> None:
        out.append({
            "id": f"{kind}_{len(out)}", "kind": kind, "start": round(max(0.0, start), 2),
            "end": round(min(duration, end), 2), "title": title, "detail": detail,
            "action": action, "severity": severity,
        })

    for s in audio.get("silences", []):
        a, b = s["start"], s["end"]
        length = b - a
        if a < 0.2 and length < 3:
            add("dead_start", a, b - pad, "Slow start", f"{length:.1f}s of quiet before anyone speaks — viewers swipe away in the first second.", "cut", "high")
        elif b > duration - 0.2:
            add("dead_end", a + pad, b, "Quiet ending", f"The last {length:.1f}s are silent.", "cut", "medium")
        elif length >= 2.5:
            add("long_pause", a, b, "Long pause", f"{length:.1f}s without speech. Cut it, or cover it with a picture, music or a title.", "image", "high")
        elif a + pad < b - pad:
            add("pause", a + pad, b - pad, "Pause", f"{length:.1f}s gap — a jump cut keeps the pace up.", "cut", "low")

    for s in video.get("black", []):
        add("black", s["start"], s["end"], "Black frames", f"{s['end'] - s['start']:.1f}s of black picture.", "cut", "high")

    for s in video.get("static", []):
        length = s["end"] - s["start"]
        add("static", s["start"], s["end"], "Static shot",
            f"The frame hardly changes for {length:.1f}s. A zoom, sticker, image or title here holds attention.",
            "zoom" if length < 8 else "image", "medium")

    # Long shots with no cut (talking-head fatigue).
    cuts = [0.0] + list(video.get("scenes", [])) + [duration]
    for a, b in zip(cuts, cuts[1:]):
        if b - a > 12:
            mid = a + (b - a) / 2
            add("long_shot", mid - 1, mid + 1, "Long single shot",
                f"{b - a:.0f}s without a cut. A zoom punch-in or B-roll around {mid:.0f}s breaks it up.", "zoom", "low")

    if duration > 3:
        add("hook", 0.0, min(3.0, duration), "Add a hook title",
            "Reels and Shorts decide in the first 3 seconds — a big title here helps.", "title", "medium")
    if audio.get("has_audio") and audio.get("speech_ratio", 1) < 0.35 and duration > 5:
        add("music", 0.0, duration, "Mostly quiet video", "Less than a third has sound — background music would help.", "music", "medium")
    if not audio.get("has_audio") and duration > 2:
        add("music", 0.0, duration, "Silent video", "This clip has no sound track. Add music from the library.", "music", "high")
    peak = audio.get("peak_db")
    if audio.get("has_audio") and peak is not None and peak < -12:
        add("quiet", 0.0, duration, "Sound is quiet", f"Loudest moment is only {peak:.0f} dBFS — turn on Normalize in Audio.", "normalize", "medium")
    if duration > 90:
        add("length", 0.0, duration, "Long for Reels", f"{duration:.0f}s — Instagram Reels and Shorts work best under 90s.", "none", "low")
    order = {"high": 0, "medium": 1, "low": 2}
    out.sort(key=lambda s: (order.get(s["severity"], 3), s["start"]))
    return out


def analyze(path: Path, duration: float, pad: float = 0.12, min_silence: float = 0.6,
            silence_db: Optional[float] = None) -> Dict[str, Any]:
    audio = analyze_audio(path, silence_db=silence_db, min_silence=min_silence)
    video = analyze_video(path)
    suggestions = _suggest(audio, video, duration, pad)
    # Pace score: rewards speech density and cuts, penalises dead air/static.
    speech = audio.get("speech_ratio", 0.5) if audio.get("has_audio") else 0.5
    cuts_per_min = len(video.get("scenes", [])) / max(1 / 60, duration / 60)
    static_ratio = sum(s["end"] - s["start"] for s in video.get("static", [])) / max(0.1, duration)
    score = 40 * speech + min(30, cuts_per_min * 3) + 30 * (1 - static_ratio)
    return {
        "duration": round(duration, 2),
        "audio": audio,
        "video": video,
        "suggestions": suggestions,
        "pace_score": int(round(max(0, min(100, score)))),
        "cuts_per_minute": round(cuts_per_min, 1),
    }


def silence_cuts(analysis: Dict[str, Any], pad: float = 0.12, min_len: float = 0.5) -> List[List[float]]:
    """Cut ranges that remove every silence, keeping `pad` seconds of air."""
    cuts: List[List[float]] = []
    for s in analysis.get("audio", {}).get("silences", []):
        a, b = s["start"] + pad, s["end"] - pad
        if b - a >= min_len:
            cuts.append([round(a, 2), round(b, 2)])
    return cuts


def detect_beats(path: Path, max_seconds: float = 600) -> Dict[str, Any]:
    """Beat times (seconds) and tempo of a music file, using librosa."""
    import librosa  # heavy import, only when asked

    pcm = _decode_pcm(path, rate=22050, max_seconds=max_seconds)
    if pcm.size < 22050:
        return {"tempo": 0.0, "beats": []}
    tempo, frames = librosa.beat.beat_track(y=pcm.astype(np.float32), sr=22050)
    beats = librosa.frames_to_time(frames, sr=22050)
    tempo_val = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
    return {"tempo": round(tempo_val, 1), "beats": [round(float(b), 3) for b in beats]}
