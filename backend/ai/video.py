"""Finding WHEN something happens in a video: temporal grounding with a small video model.

    spans = video.ground(path, ["The person reaches toward the camera."])
    # {"The person reaches toward the camera.": [[0.0, 2.0]]}

The model is TimeLens2-2B (a Qwen3-VL-2B fine-tune for temporal grounding, Apache-2.0), run by the same llama.cpp server as
every other chat model. Qwen3-VL reads a video as frames, each preceded by its time written as text ("<12.0 seconds>"), so a
video is sent as that exact sequence of text and image parts; nothing video-specific is needed from the engine. Checked on a real
render: a full-screen picture shown at 2.3-4.6 s was found at [2, 5].

What it can and cannot do (measured, not assumed):

* It sees frames, not sound. "Speaking" and "silent, mouth closed" both came back as the whole clip, so pauses, hiccups and
  restarts stay with the audio detectors (manual/tidy.py). Ask it about things a viewer can SEE: reaching for the camera,
  fixing clothes, looking away, holding something up, leaving the frame.
* It always answers. For an event that never happens ("a dog runs across the room") it returns the whole clip, so a span that
  covers most of the window is treated as "not found" (`MAX_SHARE`), and callers verify what is left on the frames themselves
  (auto/watch.py asks the Auto Edit brain a yes/no question).
* It does not always list every instance of a repeated event.

The clip is cut into windows of `WINDOW` seconds at `FPS` frames per second so a window fits the model's context; all questions
about one window reuse the same frames, which the server keeps cached (the first question costs seconds, each further one a
fraction of a second).
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import clients, router

TASK = "watch"
FPS = 1.0                   # frames per second shown to the model: its answers are whole seconds anyway
WINDOW = 90.0               # seconds per request (90 frames of ~120 tokens fit a 16k context with room to spare)
OVERLAP = 4.0               # windows share this much, so an event on a boundary is seen whole by one of them
FRAME_HEIGHT = 448          # px; the model was trained at up to 480 x 480 pixels per frame
MAX_SHARE = 0.8             # a span covering more than this share of a window means "everywhere", i.e. not found

Progress = Optional[Callable[[float, str], None]]


def available() -> Dict[str, Any]:
    """Which model would watch the video, or why none can."""
    return router.describe(TASK, None)


def frames(video: Path, start: float, end: float, fps: float = FPS) -> List[tuple[float, bytes]]:
    """`(seconds from `start`, JPEG bytes)` for every sampled frame of [start, end), decoded in one ffmpeg run."""
    out: List[tuple[float, bytes]] = []
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.1, end - start):.3f}", "-i", str(video),
                               "-vf", f"fps={fps},scale=-2:{FRAME_HEIGHT}", "-q:v", "4", str(Path(tmp) / "%05d.jpg")], capture_output=True, timeout=600)
        if proc.returncode != 0:
            return out
        for k, f in enumerate(sorted(Path(tmp).glob("*.jpg"))):
            out.append((k / fps, f.read_bytes()))
    return out


def _message(shots: List[tuple[float, bytes]], query: str) -> Dict[str, Any]:
    """One user message: every frame after its time, then the grounding question in the wording the model was trained on."""
    parts: List[Dict[str, Any]] = []
    for t, jpg in shots:
        parts.append({"type": "text", "text": f"<{t:.1f} seconds>"})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")}})
    parts.append({"type": "text", "text": f'Given the query: "{query}", return ALL time spans (in seconds) where the query is relevant.\n'
                                          "Output format MUST be a JSON array of [start, end] pairs.\n"})
    return {"role": "user", "content": parts}


def parse_spans(text: str, length: float) -> List[List[float]]:
    """The `[start, end]` pairs in a model answer, clamped to the window and in order; anything unreadable gives none."""
    found = re.search(r"\[\s*\[.*?\]\s*\]", text or "", re.S)
    try:
        raw = json.loads(found.group(0)) if found else []
    except ValueError:
        return []
    out: List[List[float]] = []
    for pair in raw if isinstance(raw, list) else []:
        try:
            a, b = max(0.0, float(pair[0])), min(length, float(pair[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if b > a:
            out.append([a, b])
    return sorted(out)


def merge(spans: List[List[float]], gap: float = 1.0) -> List[List[float]]:
    """Spans joined when they overlap or lie within `gap` seconds of each other."""
    out: List[List[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def ground(video: Path, queries: List[str], *, start: float = 0.0, end: Optional[float] = None, duration: Optional[float] = None,
           progress: Progress = None) -> Dict[str, List[List[float]]]:
    """Seconds of `video` (file time) where each query is seen: `{query: [[start, end], ...]}`.

    A query the model places "everywhere" (see MAX_SHARE) gets no spans. Raises router.NoRoute when no video model is
    installed and EngineError / ProviderCallError when it cannot run; callers treat watching as optional.
    """
    target = router.resolve(TASK, None)
    stop = float(end if end is not None else (duration or 0.0))
    if stop <= start:
        raise ValueError("ground() needs the end of the range or the video's duration")
    found: Dict[str, List[List[float]]] = {q: [] for q in queries}
    windows: List[tuple[float, float]] = []
    a = start
    while a < stop - 0.5:
        windows.append((a, min(stop, a + WINDOW)))
        a += WINDOW - OVERLAP
    with target.session(vision=True) as conn:
        model = target.model if target.kind == "provider" else (target.entry or {}).get("id", "local")
        for n, (w0, w1) in enumerate(windows):
            shots = frames(video, w0, w1)
            if len(shots) < 2:
                continue
            for k, q in enumerate(queries):
                if progress:
                    progress((n + k / max(1, len(queries))) / len(windows), f"watching {w0:.0f}-{w1:.0f}s")
                text = clients.chat(conn, model, [_message(shots, q)], temperature=0.0, max_tokens=200, sampling=target.sampling)
                for s, e in parse_spans(text, w1 - w0):
                    if (e - s) <= MAX_SHARE * (w1 - w0):
                        found[q].append([round(w0 + s, 2), round(w0 + e, 2)])
    return {q: merge(spans) for q, spans in found.items()}

