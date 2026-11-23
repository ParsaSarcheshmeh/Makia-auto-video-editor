"""Sound effects: a soft whoosh as a picture arrives, a small pop on a highlighted word, a low thud when a "do not" mark lands.

The sounds are made here from noise and sine waves (no sample files to ship or license) and written as ONE sound track for the
whole video, `sfx.wav`, placed on the timeline of the finished video. One track keeps the studio's timeline readable: the user
can turn the effects down, mute them or delete the track in the Review tab, and that choice is remembered (profile.sfx_prefs).

`plan()` decides where effects go and is plain arithmetic, so it is tested without sound (backend/test_sfx.py):

* every picture gets a whoosh that peaks as it appears;
* a highlighted word gets a pop, but pops stay at least `POP_APART` seconds from each other and clear of any whoosh, so the
  effects underline the edit instead of ticking along with the speech;
* nothing in the first second (the hook is the presenter's) or the last one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

RATE = 48000
POP_APART = 2.5             # seconds between two pops
CLEAR_OF_WHOOSH = 0.5       # a pop this close to a whoosh is dropped
WHOOSH_LEAD = 0.16          # the whoosh starts this long before the picture, so its loudest part meets the picture
LEVELS = {"whoosh": 0.42, "pop": 0.30, "thud": 0.5}


def whoosh(seconds: float = 0.42, seed: int = 7) -> np.ndarray:
    """Air moving past: noise whose pitch rises and falls, loudest two fifths of the way in."""
    n = int(seconds * RATE)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n + 2048).astype(np.float32)
    size, hop = 1024, 256
    window = np.hanning(size).astype(np.float32)
    out = np.zeros(n + 2048, dtype=np.float32)
    freqs = np.fft.rfftfreq(size, 1.0 / RATE)
    for k, at in enumerate(range(0, n + 1024, hop)):
        frac = min(1.0, at / max(1, n))
        centre = 350.0 + 2600.0 * np.sin(np.pi * frac) ** 1.5          # sweeps up, then back down
        shape = np.exp(-0.5 * ((freqs - centre) / (0.45 * centre + 120.0)) ** 2)
        frame = np.fft.irfft(np.fft.rfft(noise[at:at + size] * window) * shape, size).astype(np.float32)
        out[at:at + size] += frame * window
    out = out[:n]
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    env = np.where(t < 0.4, (t / 0.4) ** 2, ((1 - t) / 0.6) ** 1.6)
    out *= env
    return out / (np.abs(out).max() + 1e-9)


def pop(seconds: float = 0.09) -> np.ndarray:
    """A soft, round click: a sine that drops in pitch and dies quickly."""
    n = int(seconds * RATE)
    t = np.arange(n, dtype=np.float32) / RATE
    freq = 520.0 * np.exp(-t * 14.0) + 180.0
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    out = np.sin(phase) * np.exp(-t * 55.0)
    out[: int(0.002 * RATE)] *= np.linspace(0, 1, int(0.002 * RATE))
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def thud(seconds: float = 0.22) -> np.ndarray:
    """A low stamp: a short bass note with a little noise at its start."""
    n = int(seconds * RATE)
    t = np.arange(n, dtype=np.float32) / RATE
    freq = 95.0 * np.exp(-t * 9.0) + 48.0
    out = np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.exp(-t * 20.0)
    out[: int(0.012 * RATE)] += 0.25 * np.random.default_rng(3).standard_normal(int(0.012 * RATE)) * np.linspace(1, 0, int(0.012 * RATE))
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def plan(pictures: List[Dict[str, Any]], highlights: List[float], stamps: List[float], total: float) -> List[Dict[str, Any]]:
    """Where each effect goes, in seconds of the FINISHED video: `[{"t", "kind"}]` in time order.

    `pictures` are `{start}` of each picture, `highlights` the starts of the highlighted words, `stamps` the moments a "do not"
    mark lands, `total` the length of the finished video.
    """
    inside = lambda t: 1.0 <= t <= total - 1.0  # noqa: E731
    events = [{"t": round(max(0.0, float(p["start"]) - WHOOSH_LEAD), 3), "kind": "whoosh"} for p in pictures if inside(float(p["start"]))]
    events += [{"t": round(float(t), 3), "kind": "thud"} for t in stamps if inside(float(t))]
    busy = [e["t"] + (WHOOSH_LEAD if e["kind"] == "whoosh" else 0.0) for e in events]
    last = -1e9
    for t in sorted(float(x) for x in highlights):
        if not inside(t) or t - last < POP_APART or any(abs(t - b) < CLEAR_OF_WHOOSH for b in busy):
            continue
        events.append({"t": round(t, 3), "kind": "pop"})
        last = t
    return sorted(events, key=lambda e: e["t"])


def build(events: List[Dict[str, Any]], total: float, out: Path) -> Dict[str, Any]:
    """Write the effects of `events` into one mono 48 kHz file of `total` seconds. Returns counts per kind and the peak level."""
    import soundfile as sf

    sounds = {"whoosh": whoosh(), "pop": pop(), "thud": thud()}
    mix = np.zeros(int((total + 0.5) * RATE), dtype=np.float32)
    counts: Dict[str, int] = {}
    for e in events:
        sound = sounds.get(e["kind"])
        at = int(float(e["t"]) * RATE)
        if sound is None or at < 0 or at >= len(mix):
            continue
        piece = sound[: len(mix) - at] * LEVELS[e["kind"]]
        mix[at:at + len(piece)] += piece
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
    peak = float(np.abs(mix).max()) if len(mix) else 0.0
    if peak > 0.95:
        mix *= 0.95 / peak
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), mix, RATE, subtype="PCM_16")
    return {"count": sum(counts.values()), "kinds": counts, "peak": round(min(peak, 0.95), 3)}


def make_track(project: Dict[str, Any], slots: List[Dict[str, Any]], duration: float, out: Path, volume: float, to_output: Callable[[float], float],
               media_url: Callable[[Path], str]) -> tuple[Dict[str, Any] | None, Dict[str, Any]]:
    """The effects track for a project, or None when there is nothing to underline. `to_output(t)` turns a second of the source
    video into a second of the finished one; `volume` is the track's level (what the user's earlier reviews settled on)."""
    edit = project["edit"]
    total = to_output(float(edit.get("trimEnd") or duration))
    pictures = [{"start": to_output(float(s["start"]))} for s in slots]
    stamps = [to_output(float(s["stamp_at"])) for s in slots if s.get("stamp_at")]
    highlights = [to_output(float(w["start"])) for c in project.get("captions") or [] for w in c.get("words") or [] if w.get("is_important")]
    events = plan(pictures, highlights, stamps, total)
    if not events:
        return None, {"count": 0, "kinds": {}}
    report = build(events, total, out)
    track = {"id": "sfx_auto", "name": "Sound effects", "path": str(out), "url": media_url(out), "kind": "sfx", "start": round(float(edit.get("trimStart") or 0.0), 2),
             "trimIn": 0, "duration": 0, "mediaDuration": round(total + 0.5, 2), "volume": round(volume, 2), "fadeIn": 0, "fadeOut": 0, "loop": False, "duck": False,
             "duckAmount": 0, "speed": 1, "muted": False, "fx": {"preset": "none", "bass": 0, "mid": 0, "treble": 0, "pitch": 0, "denoise": False, "normalize": False},
             "credit": "made by the studio"}
    return track, {**report, "volume": round(volume, 2), "events": events[:200]}
