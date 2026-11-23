"""The publishing kit: what is typed and uploaded beside a finished video.

    titles        three titles to choose from, in the language of the narration
    description   a few sentences about the video, then the chapter list ("0:00 ...") when there is one
    tags          words people would search for
    thumbnail     a frame of the presenter with a few big words on it (`<name>_thumbnail.jpg`)

`write()` asks the Auto Edit model for the words. It is told how this presenter opens their videos and what their recent
videos were about (profile.describe("kit")), and for Persian how a person writes as opposed to a machine
(persian_voice.WRITER), so the titles sound like theirs. Code gates the answer: lengths, no empty or
repeated titles, tags as single short phrases.

`best_frame()` picks the thumbnail's frame without a model: moments in the middle of a sentence (the mouth is open, the eyes
are on the camera more often than at a pause), not inside a cut and not under a full-screen picture; of those, the frames
where the presenter is found (the pose model already used for framing) and that are sharpest win.

`thumbnail()` draws the words with the same subtitle engine the export uses (libass), so Persian joins and reads right to
left as it should, in the big display font, over a shade that fades toward the middle of the frame.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import persian_voice

from . import brain

_SCHEMA = {
    "type": "object",
    "properties": {
        "titles": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "string", "maxLength": 80}},
        "description": {"type": "string", "maxLength": 600},
        "tags": {"type": "array", "minItems": 5, "maxItems": 12, "items": {"type": "string", "maxLength": 30}},
        "thumbnail_text": {"type": "string", "maxLength": 28},
    },
    "required": ["titles", "description", "tags", "thumbnail_text"],
}
_SYSTEM = (
    "You write what goes beside a short educational video when it is published. Write in the language of the narration (Persian narration: Persian). "
    "`titles`: three different titles of at most 60 characters: one that states the subject plainly, one that asks the question the video answers, one "
    "that names the benefit for the viewer. No clickbait, no emoji, no quotation marks. `description`: two to four sentences saying what the viewer "
    "learns, in the presenter's own voice. `tags`: 5 to 12 search words or two-word phrases, no '#'. `thumbnail_text`: two to four words, the "
    "strongest short phrase of the video, to be printed big on the cover. Use only what the narration says: never add a fact."
)


def _clean(text: Any, n: int) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip(" \"'«»")[:n]


def write(captions: List[Dict[str, Any]], topic: str, language: str = "fa", chapters_text: str = "", voice: str = "") -> Dict[str, Any]:
    """The words of the kit: `{titles, description, tags, thumbnail_text, error}`. `voice` is what the memory says about this
    presenter. Empty lists and "" when the model is unavailable (the job carries on without a kit)."""
    out: Dict[str, Any] = {"titles": [], "description": "", "tags": [], "thumbnail_text": "", "error": ""}
    narration = " ".join(str(c.get("text", "")) for c in captions)
    if len(narration) < 40:
        return out
    user = (f"Topic: {topic}\n" if topic else "") + (f"About the presenter: {voice}\n" if voice else "") + f"\nNarration:\n{narration[:6000]}"
    data, meta = brain.ask_json(_SYSTEM + (" " + persian_voice.WRITER if language == "fa" else ""), user, _SCHEMA, temperature=0.5, max_tokens=700, language=language, think=300)
    out["error"] = meta.get("error", "")
    if not isinstance(data, dict):
        return out
    seen: List[str] = []
    for t in data.get("titles") or []:
        t = _clean(t, 80)
        if len(t) >= 6 and t not in seen:
            seen.append(t)
    out["titles"] = seen[:3]
    out["description"] = _clean(data.get("description"), 600) + (("\n\n" + chapters_text) if chapters_text else "")
    tags: List[str] = []
    for t in data.get("tags") or []:
        t = _clean(t, 30).lstrip("#")
        if 2 <= len(t) and len(t.split()) <= 3 and t not in tags:
            tags.append(t)
    out["tags"] = tags[:12]
    words = _clean(data.get("thumbnail_text"), 28).split()
    out["thumbnail_text"] = " ".join(words[:4])
    return out


def as_text(kit: Dict[str, Any]) -> str:
    """The kit as a plain text file, ready to copy from."""
    rows = ["TITLES"] + [f"{k + 1}. {t}" for k, t in enumerate(kit.get("titles") or [])]
    rows += ["", "DESCRIPTION", kit.get("description", ""), "", "TAGS", "، ".join(kit.get("tags") or [])]
    return "\n".join(rows) + "\n"


def candidate_times(captions: List[Dict[str, Any]], cuts: List[List[float]], busy: List[Tuple[float, float]], count: int = 10) -> List[float]:
    """Moments to try for the thumbnail: the middle of the longest word of evenly spread subtitles, never inside a cut or under a
    full-screen picture, and not in the first or last tenth of the video (people are still settling, or already saying goodbye)."""
    caps = [c for c in captions if c.get("words")]
    if not caps:
        return []
    lo, hi = float(caps[0]["start"]), float(caps[-1]["end"])
    edge = 0.1 * (hi - lo)
    out: List[float] = []
    step = max(1, len(caps) // (count * 2))
    for c in caps[::step]:
        w = max(c["words"], key=lambda w: float(w["end"]) - float(w["start"]))
        t = (float(w["start"]) + float(w["end"])) / 2
        if not lo + edge <= t <= hi - edge:
            continue
        if any(a - 0.1 <= t <= b + 0.1 for a, b in cuts) or any(a - 0.2 <= t <= b + 0.2 for a, b in busy):
            continue
        out.append(round(t, 2))
    return out[:count]


def sharpness(rgb: np.ndarray) -> float:
    """How sharp a frame is: the variance of its second derivative (a blurred or moving face scores low)."""
    g = rgb.astype(np.float32).mean(axis=2)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def best_frame(video: Path, times: List[float], look: Optional[Callable[[np.ndarray], Optional[Dict[str, float]]]] = None,
               grab: Optional[Callable[[Path, float], Optional[np.ndarray]]] = None) -> Optional[Dict[str, Any]]:
    """The moment to use: `{"t", "face", "sharp"}`, or None when no frame could be read. A frame with the presenter in it always beats
    one without; among those the sharpest wins. `look` and `grab` default to the framing module's person finder and frame reader."""
    from . import framing

    look = look or framing.presenter_in
    grab = grab or framing._grab
    best: Optional[Dict[str, Any]] = None
    for t in times:
        rgb = grab(video, t)
        if rgb is None:
            continue
        try:
            face = look(rgb)
        except Exception:
            face = None
        row = {"t": t, "face": face, "sharp": round(sharpness(rgb), 1)}
        if best is None or (bool(row["face"]), row["sharp"]) > (bool(best["face"]), best["sharp"]):
            best = row
    return best


def thumbnail(video: Path, at: float, text: str, out: Path, face: Optional[Dict[str, float]] = None) -> Path:
    """Write the cover: the frame at `at` seconds, a little richer in colour, darkened toward the side the words sit on, with `text`
    drawn big. The words go to the bottom of the frame, or to the top when the presenter's face is in the lower half."""
    from editor import FONTS_DIR, _filter_path

    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
                          capture_output=True, text=True, timeout=30).stdout.strip().split(",")
    w, h = int(size[0]), int(size[1])
    top = bool(face) and float(face.get("fy", 0.3)) > 0.55
    # Big enough to read when the cover is a thumb-sized tile: a fifth of the frame's shorter side for a few words, less for more.
    font = max(56, int(min(w, h) * (0.21 if len(text) <= 12 else 0.17 if len(text) <= 18 else 0.14)))
    with tempfile.TemporaryDirectory() as tmp:
        ass = Path(tmp) / "cover.ass"
        ass.write_text(
            "[Script Info]\nScriptType: v4.00+\n" + f"PlayResX: {w}\nPlayResY: {h}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
            "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Cover,Lalezar,{font},&H0030E6FF,&H000000FF,&H00101010,&H96000000,0,0,0,0,100,100,0,0,1,{max(5, font // 9)},{max(2, font // 20)},"
            f"{8 if top else 2},{int(w * 0.05)},{int(w * 0.05)},{int(h * 0.09)},1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            f"Dialogue: 0,0:00:00.00,0:00:10.00,Cover,,0,0,0,,{text.replace('{', '').replace('}', '')}\n", encoding="utf-8")
        # The side the words sit on is darkened in two dozen thin steps, so the shade fades out instead of ending in a line.
        steps = 24
        shade = ",".join(f"drawbox=x=0:y={'0' if top else f'ih*{1 - 0.46 * (k + 1) / steps:.4f}'}:w=iw:h=ih*{0.46 * (k + 1) / steps:.4f}:color=black@0.03:t=fill" for k in range(steps))
        vf = f"eq=saturation=1.18:contrast=1.06,{shade},ass=filename={_filter_path(ass)}:fontsdir={_filter_path(FONTS_DIR)}" if text else "eq=saturation=1.18:contrast=1.06"
        out.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1", "-vf", vf, "-q:v", "2", str(out)],
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError("The thumbnail could not be drawn: " + proc.stderr[-300:])
    return out


def make(video: Path, stem: str, captions: List[Dict[str, Any]], cuts: List[List[float]], slots: List[Dict[str, Any]], topic: str, language: str, out_dir: Path,
         chapters_text: str = "", voice: str = "", media_url: Optional[Callable[[Path], str]] = None) -> Dict[str, Any]:
    """The whole kit for a finished job: the words, the thumbnail and a text file with both. Each part that fails is left out and named
    in `notes`; the others are still made."""
    kit = write(captions, topic, language, chapters_text, voice)
    kit["notes"] = [f"The titles could not be written ({kit['error']})."] if kit["error"] and not kit["titles"] else []
    busy = [(float(s["start"]), float(s["end"])) for s in slots if s.get("layout", "cutaway") == "cutaway"]
    try:
        pick = best_frame(video, candidate_times(captions, cuts, busy))
        if pick:
            path = thumbnail(video, pick["t"], kit["thumbnail_text"], out_dir / f"{stem}_thumbnail.jpg", pick["face"])
            kit["thumbnail"] = {"path": str(path), "url": media_url(path) if media_url else "", "t": pick["t"], "presenter": bool(pick["face"])}
    except Exception as exc:
        kit["notes"].append(f"The thumbnail could not be made ({exc}).")
    if kit["titles"]:
        text = out_dir / f"{stem}_kit.txt"
        text.write_text(as_text(kit), encoding="utf-8")
        kit["text_file"] = str(text)
    return kit
