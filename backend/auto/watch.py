"""Watching the footage: moments where the presenter is not presenting.

A talking-head recording has a few seconds nobody should see: reaching for the phone to start or stop it, fixing a scarf or
collar, turning to look at something, walking out of the frame. The subtitles cannot find them (nothing is said) and the
sound detectors only see "a pause". This step looks at the picture.

Two witnesses, because each alone is wrong too often:

1. **The video model proposes** (`ai/video.py`, TimeLens2-2B). It is asked a few questions about things a viewer can see and
   answers in seconds. Measured on a real lesson it is good at finding THAT something unusual happens and when, and poor at
   telling WHICH thing (four different questions all pointed at the same two seconds), so every span is one kind of event
   here, "not presenting", and the questions that found it are only kept as a label.
2. **Movement confirms** (`motion_profile`). Per second, the mean change between small grey frames, relative to the video's
   own median. Talking stayed at 0.5-1.6x on the same lesson while reaching for the phone was 4-9x. A span is kept only when
   movement inside it reaches `CONFIRM` times the median, and it is widened to the whole stretch of raised movement.
   (The small chat model was tried as the second witness and failed: asked about single frames it said "adjusting clothes"
   with 0.7-0.9 for every moment of the video.)

What Auto Edit does with a confirmed moment (`apply`):

* at the very start or end, before the first word or after the last: the trim moves past it;
* in the middle, with no word spoken during it: it is cut, like dead air (when tightening is on);
* in the middle, while the presenter is speaking: nothing is cut; it is listed in Review with its time.

No video model installed, or it fails: the step reports that and the edit goes on without it.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ai import clients, router, runtimes, video as ai_video

QUERIES: List[Tuple[str, str]] = [
    ("reaches for the camera", "The person reaches toward the camera."),
    ("adjusts clothes or hair", "The person adjusts their clothes, hair or headscarf."),
    ("looks away", "The person looks away from the camera."),
    ("leaves the frame", "The person leaves the frame."),
]
CONFIRM = 2.5               # movement (x the video's median) a proposed moment must reach to be believed
RAISED = 1.8                # ... and the level that still belongs to it when it is widened
MOTION_FPS = 5              # frames per second compared for movement
MAX_EVENT = 12.0            # a longer "moment" is a different kind of video (walking, a demonstration): not ours to cut
EDGE = 0.15                 # seconds kept clear of the first and last spoken word

Progress = Optional[Callable[[float, str], None]]


def motion_profile(video: Path, duration: float) -> List[float]:
    """Movement in every second of the video, as a multiple of the video's median second (1.0 = an ordinary second).

    Frames are shrunk to 64 x 112 grey so lighting noise and compression grain average out and only real movement is left.
    Returns [] when the video cannot be decoded.
    """
    w, h = 64, 112
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={MOTION_FPS},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                          capture_output=True, timeout=max(120, int(duration * 4)))
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = raw.size // (w * h)
    if n < MOTION_FPS * 3:
        return []
    frames = raw[: n * w * h].reshape(n, h, w).astype(np.float32)
    change = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    seconds = [float(change[i: i + MOTION_FPS].mean()) for i in range(0, len(change), MOTION_FPS)]
    median = float(np.median(seconds)) or 1.0
    return [round(s / median, 2) for s in seconds]


def confirm(span: List[float], motion: List[float]) -> Optional[List[float]]:
    """The span widened to the stretch of raised movement around it, or None when nothing in it moves enough.

    The model's seconds are rough (whole seconds, sometimes a second early), so the seconds next to the span count too.
    """
    if not motion:
        return None
    a, b = max(0, int(span[0]) - 1), min(len(motion), int(np.ceil(span[1])) + 1)
    if a >= b or max(motion[a:b]) < CONFIRM:
        return None
    peak = a + int(np.argmax(motion[a:b]))
    lo = hi = peak
    while lo > 0 and motion[lo - 1] >= RAISED:
        lo -= 1
    while hi + 1 < len(motion) and motion[hi + 1] >= RAISED:
        hi += 1
    return [float(lo), float(hi + 1)]


def find(video: Path, duration: float, progress: Progress = None) -> Dict[str, Any]:
    """Confirmed "not presenting" moments of the video: `{"events": [{start, end, labels, motion}], "proposed": n, "model", "error"}`.

    Times are seconds of the file. `proposed` counts what the video model suggested before movement was checked.
    """
    out: Dict[str, Any] = {"events": [], "proposed": 0, "model": "", "error": "", "motion_peak": 0.0}
    state = ai_video.available()
    if not state.get("ok"):
        out["error"] = "no video model installed"
        return out
    out["model"] = state.get("label", "")
    try:
        found = ai_video.ground(video, [q for _, q in QUERIES], duration=duration, progress=progress)
    except (router.NoRoute, clients.ProviderCallError, runtimes.EngineError, ValueError, OSError, subprocess.SubprocessError) as exc:
        out["error"] = str(exc)[:200]
        return out
    motion = motion_profile(video, duration)
    out["motion_peak"] = max(motion) if motion else 0.0
    events: List[Dict[str, Any]] = []
    for label, query in QUERIES:
        for span in found.get(query, []):
            out["proposed"] += 1
            sure = confirm(span, motion)
            if sure is None or sure[1] - sure[0] > MAX_EVENT:
                continue
            sure[1] = min(sure[1], duration)
            same = next((e for e in events if sure[0] < e["end"] + 0.5 and sure[1] > e["start"] - 0.5), None)
            if same:
                same["start"], same["end"] = min(same["start"], sure[0]), max(same["end"], sure[1])
                if label not in same["labels"]:
                    same["labels"].append(label)
            else:
                events.append({"start": sure[0], "end": sure[1], "labels": [label]})
    for e in events:
        e["motion"] = max(motion[int(e["start"]): max(int(e["start"]) + 1, int(np.ceil(e["end"])))])
    out["events"] = sorted(events, key=lambda e: e["start"])
    return out


def apply(events: List[Dict[str, Any]], captions: List[Dict[str, Any]], trim: Tuple[float, float], cuts: List[List[float]],
          cut_inside: bool = True) -> Dict[str, Any]:
    """Turn confirmed moments into edit decisions. Returns `{"trim": (start, end), "cuts": [...], "flags": [...], "notes": [...]}`.

    Speech is never cut: the trim stops EDGE seconds short of the first and last word, and a moment in the middle is only cut
    when no word is spoken during it (and `cut_inside` is on); otherwise it becomes a Review flag. `cuts` is the list the
    tighten step made; new cuts are added to a copy of it and overlapping ones are joined.
    """
    words = [(float(w.get("start", 0)), float(w.get("end", 0))) for c in captions for w in (c.get("words") or [{"start": c["start"], "end": c["end"]}])]
    if not words:
        return {"trim": trim, "cuts": cuts, "flags": [], "notes": []}
    first, last = min(a for a, _ in words), max(b for _, b in words)
    start, end = trim
    new_cuts = [list(c) for c in cuts]
    flags: List[Dict[str, Any]] = []
    notes: List[str] = []
    for e in events:
        what = ", ".join(e["labels"])
        if e["start"] <= first and e["end"] > start:                 # before the lesson starts
            moved = min(e["end"], first - EDGE)
            if moved > start + 0.05:
                notes.append(f"The start moves from {start:.1f}s to {moved:.1f}s: the presenter {what} there.")
                start = moved
        elif e["end"] >= last and e["start"] < end:                  # after the lesson ends
            moved = max(e["start"], last + EDGE)
            if moved < end - 0.05:
                notes.append(f"The end moves from {end:.1f}s to {moved:.1f}s: the presenter {what} there.")
                end = moved
        elif e["start"] >= start and e["end"] <= end:
            spoken = any(a < e["end"] and b > e["start"] for a, b in words)
            if not spoken and cut_inside:
                new_cuts.append([round(e["start"], 2), round(e["end"], 2)])
                notes.append(f"Cut {e['start']:.1f}-{e['end']:.1f}s: the presenter {what} and says nothing.")
            else:
                flags.append({"kind": "video", "id": f"watch_{e['start']:.0f}", "t": round(e["start"], 2),
                              "text": f"The presenter {what} ({e['start']:.0f}-{e['end']:.0f}s)",
                              "reason": "seen in the picture while speaking: a picture over this moment, or a retake, would hide it"})
    merged: List[List[float]] = []
    for a, b in sorted(new_cuts):
        if merged and a <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return {"trim": (round(start, 2), round(end, 2)), "cuts": merged, "flags": flags, "notes": notes}
