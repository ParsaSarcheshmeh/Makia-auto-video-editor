"""From decisions to a finished video, and the project the studio can reopen.

`assemble_project()` writes everything Auto Edit decided in the shape the studio
already saves (captions, picture layers, titles, sound tracks, edit state), so
the Review tab, every editing tab and the normal Export keep working on it.

`render_video()` turns that same project into a file in ONE ffmpeg pass: trim,
punch-in zooms, picture layers with fades, music with ducking, and the
captions drawn by libass on top of everything. One pass means one re-encode:
no generation loss from burning subtitles into an already edited file.

`verify_render()` looks at frames of the finished file with the small model and
asks typed questions (is the picture on screen, are the subtitles readable and
inside the frame, is the presenter visible the rest of the time).
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

import numpy as np

from ai import frames as ai_frames

from . import brain
from . import decisions
from .decisions import Ledger
from .options import Options

Progress = Optional[Callable[[float, str], None]]

IMPORTANT_SCALE = 1.4         # highlighted words are this much bigger than ordinary subtitle words
MIN_FONT = 78                 # px on a 1080-wide frame: readable on a phone held at arm's length
TRIM_LEAD, TRIM_TAIL = 0.45, 0.7
END_FADE = 0.6                # seconds the picture and the sound fade out at the very end


def _gray_pixels(source: str | Path, at: float = 0.0, size: tuple[int, int] = (45, 80)) -> np.ndarray:
    """A tiny grayscale thumbnail as a flat float array (a frame of a video at `at` seconds, or a still picture).

    The picture is scaled to cover the thumbnail and cropped, the way a full-screen layer covers the frame, so a 3:4 picture and the
    9:16 frame that shows it line up instead of being squashed differently."""
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", f"{max(0.0, at):.3f}"] if Path(source).suffix.lower() in (".mp4", ".mov", ".mkv", ".webm") else []) + [
        "-i", str(source), "-frames:v", "1", "-vf", f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=increase,crop={size[0]}:{size[1]},format=gray", "-f", "rawvideo", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, timeout=60).stdout, dtype=np.uint8).astype(np.float32)


def picture_on_screen(video: Path, at: float, picture: Path) -> float:
    """How closely the rendered frame at `at` matches the picture it should be showing (correlation, -1..1).

    A full-screen picture hides the presenter, so the frame and the picture must look alike (the
    subtitles and the fade are a small difference). This is measured, not asked of a model, because
    "is a picture visible?" is a question about pixels.
    """
    a, b = _gray_pixels(video, at), _gray_pixels(picture)
    if a.size == 0 or a.size != b.size or a.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def media_url(path: str | Path) -> str:
    return "/api/media/stream?path=" + quote(str(path), safe="")


def _probe_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, timeout=30).stdout.strip().split(",")
    return int(out[0]), int(out[1])


# ─────────────────────────────────────────────────────────────
# Subtitle style: some words big
# ─────────────────────────────────────────────────────────────
def subtitle_preset(preset_id: str) -> Dict[str, Any]:
    """The chosen studio style with its highlighted words made clearly bigger.

    The stock presets make highlighted words only ~7% bigger and use a small base size; for
    attention-drawing words 40% reads as intentional, and the base is lifted to a phone-friendly size. Falls back to the studio's default style when `preset_id` is empty or unknown.
    """
    from preset_manager import PresetManager

    presets = PresetManager().get_all_presets()
    chosen = next((p for p in presets if p.get("id") == preset_id), None) or next((p for p in presets if p.get("id") == "shifting_box_solar_yellow"), presets[0])
    preset = dict(chosen)
    base = max(float(preset.get("font_size", 56)), MIN_FONT)
    preset["font_size"] = base
    preset["important_font_size"] = round(base * IMPORTANT_SCALE)
    preset["max_words_per_line"] = min(int(preset.get("max_words_per_line", 4) or 4), 3)
    preset["important_font_family"] = preset.get("important_font_family") or "Lalezar"
    try:        # what this user changed the same way in earlier reviews of this style (a bigger font, a higher position) is applied from the start
        from . import profile

        for field, value in profile.style_prefs(str(preset.get("id") or "")).items():
            if field in preset or field in profile.STYLE_FIELDS:
                preset[field] = value
    except Exception:
        pass
    return preset


# ─────────────────────────────────────────────────────────────
# Project
# ─────────────────────────────────────────────────────────────
def trim_range(captions: List[Dict[str, Any]], duration: float, options: Options) -> tuple[float, float]:
    """Cut dead air at the start and end only (never inside the lesson): a breath before the first word, a beat after the last."""
    if not options.trim_dead_air or not captions:
        return 0.0, duration
    start = max(0.0, float(captions[0]["start"]) - TRIM_LEAD)
    end = min(duration, float(captions[-1]["end"]) + TRIM_TAIL)
    return (start, end) if end - start > 5 and (start > 0.3 or duration - end > 0.3) else (0.0, duration)


PUSH_PER_SECOND = 0.015     # how much of its size a still picture grows (or settles) each second it is on screen ...
PUSH_MOST = 0.08            # ... and the most it ever moves, however long it stays


def picture_push(slot: Dict[str, Any], layout: str, options: Options) -> float:
    """The slow move a still picture gets (editor `push`): 0 when the option is off. A picture held still for four seconds
    reads as a slide; one that drifts a few percent reads as a shot. Every other picture moves in, the ones between settle
    back (by the number in the slot's id), so two in a row never do the same thing; a small card moves half as much."""
    if not getattr(options, "image_motion", True):
        return 0.0
    amount = min(PUSH_MOST, PUSH_PER_SECOND * max(0.0, float(slot["end"]) - float(slot["start"]))) * (0.5 if layout == "card" else 1.0)
    digits = "".join(ch for ch in str(slot.get("id", "")) if ch.isdigit())
    return round(amount if int(digits or 0) % 2 else -amount, 4)


def overlay_for(slot: Dict[str, Any], result: Dict[str, Any], frame_w: int, frame_h: int, options: Options) -> Dict[str, Any]:
    """A picture layer. Cutaways cover the whole frame (scaled so the picture overflows rather than leaves a gap)."""
    path = Path(result["path"])
    iw, ih = _probe_size(path)
    fade = round(max(0.15, min(0.4, (float(slot["end"]) - float(slot["start"])) * 0.12)), 2)     # a short picture gets a quick fade, a long one a slow one
    layout = slot.get("layout") or ("cutaway" if options.image_style == "auto" else options.image_style)
    if layout == "card":
        x, y, scale = 50.0, 27.0, 88.0
    else:
        x, y = 50.0, 50.0
        scale = 100.0 * max(1.0, (frame_h * iw / ih) / frame_w)
    negated = slot.get("sense") == "negated" and bool(result.get("crossed"))
    if negated and not slot.get("stamp_at"):      # no separate moment for the "not": the picture is crossed from the start
        path = Path(result["crossed"])
    return {"id": slot["id"], "path": str(path), "url": media_url(path), "name": f"AI picture · {'not ' if negated else ''}{slot['concept']}", "x": x, "y": y, "scale": round(scale, 1),
            "opacity": 1.0, "start": slot["start"], "end": slot["end"], "kind": "image", "fadeIn": fade, "fadeOut": fade, "push": picture_push(slot, layout, options),
            "ai": {"concept": slot["concept"], "keyword": slot["keyword"], "prompt": result.get("prompt", slot["prompt"]), "score": result.get("score"),
                   "flagged": bool(result.get("flagged")), "sentence": slot.get("sentence_text", ""), "why": slot.get("why", ""), "layout": layout,
                   "hold": slot.get("hold", round(float(slot["end"]) - float(slot["start"]), 2)), "strength": slot.get("strength", ""),
                   # what the memory files this picture under (profile.py): "negation" for a crossed-out one, else object / action
                   "kind": "negation" if slot.get("sense") == "negated" else slot.get("kind", "object"), "timing": slot.get("timing", "on")}}


def overlays_for(slot: Dict[str, Any], result: Dict[str, Any], frame_w: int, frame_h: int, options: Options) -> List[Dict[str, Any]]:
    """The layer(s) of one picture. A "do not" picture whose negative word comes a moment after the thing is named (`stamp_at`) is two
    layers in the same place: the plain picture, and from that moment the same picture with the red mark (`<id>_x`, which follows
    its picture: `ai.stamp_of`), so the viewer sees the thing and then sees it refused, in step with the sentence."""
    base = overlay_for(slot, result, frame_w, frame_h, options)
    if not (slot.get("sense") == "negated" and result.get("crossed") and slot.get("stamp_at")):
        return [base]
    at = float(slot["stamp_at"])
    crossed = Path(result["crossed"])
    stamp = {**base, "pushStart": base["start"], "pushEnd": base["end"], "id": f"{slot['id']}_x", "path": str(crossed), "url": media_url(crossed), "name": f"AI picture · not {slot['concept']}", "start": round(at, 2),
             "fadeIn": 0.12, "ai": {"stamp_of": slot["id"], "concept": slot["concept"], "prompt": "", "layout": base["ai"]["layout"]}}
    return [base, stamp]


def assemble_project(*, video: Path, duration: float, captions: List[Dict[str, Any]], slots: List[Dict[str, Any]], images: Dict[str, Dict[str, Any]],
                     zooms: List[Dict[str, float]], tracks: List[Dict[str, Any]], options: Options, preset: Dict[str, Any], flags: Dict[str, Any],
                     cuts: Optional[List[List[float]]] = None, trim: Optional[tuple] = None) -> Dict[str, Any]:
    """The studio project. `video` is the clean video the job produced; times are seconds of that video.

    `trim` is the (start, end) to keep when something other than the first and last word decided it (auto/watch.py moves it
    past the presenter reaching for the camera); without it the trim comes from the subtitles alone."""
    width, height = _probe_size(video)
    trim_start, trim_end = trim or trim_range(captions, duration, options)
    overlays = [o for s in slots if images.get(s["id"], {}).get("path") for o in overlays_for(s, images[s["id"]], width, height, options)]
    edit: Dict[str, Any] = {
        "trimStart": round(trim_start, 2), "trimEnd": round(trim_end, 2), "zooms": zooms, "volume": 1, "cuts": cuts or [],
        "vfadeOut": END_FADE if options.fade_out else 0, "fadeOut": END_FADE if options.fade_out else 0,
        "output": {"format": "mp4", "resolution": "source", "fps": 0, "quality": "high"},
    }
    return {"video": str(video), "captions": captions, "overlays": overlays, "texts": [], "tracks": tracks, "edit": edit, "preset": preset,
            "vision": None, "ai": {"flags": flags, "options": options.to_dict()}}


# ─────────────────────────────────────────────────────────────
# Render
# ─────────────────────────────────────────────────────────────
def export_payload(project: Dict[str, Any]) -> tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Project -> (edit dict, overlays, tracks) in the exact shape `editor.export_edit` takes."""
    e = project["edit"]
    edit = {"trim_start": e.get("trimStart", 0.0), "trim_end": e.get("trimEnd", 0.0), "volume": e.get("volume", 1.0), "zooms": e.get("zooms", []), "cuts": e.get("cuts", []),
            "vfade_out": e.get("vfadeOut", 0), "fade_out": e.get("fadeOut", 0),
            "output": e.get("output"), "subtitles": {"captions": project["captions"], "preset": project["preset"]}}
    overlays = [{"path": o["path"], "kind": "image", "x": o["x"], "y": o["y"], "scale": o["scale"], "opacity": o.get("opacity", 1.0), "start": o["start"],
                 "end": o["end"], "fade_in": o.get("fadeIn", 0.3), "fade_out": o.get("fadeOut", 0.3), "push": o.get("push", 0),
                 "push_start": o.get("pushStart"), "push_end": o.get("pushEnd")} for o in project["overlays"]]
    tracks = [{"path": t["path"], "start": t.get("start", 0), "trim_in": t.get("trimIn", 0), "duration": t.get("duration", 0), "volume": t.get("volume", 0.1),
               "fade_in": t.get("fadeIn", 1.0), "fade_out": t.get("fadeOut", 2.0), "loop": t.get("loop", True), "duck": t.get("duck", True),
               "duck_amount": t.get("duckAmount", 0.6), "speed": 1.0} for t in project["tracks"] if not t.get("muted")]
    return edit, overlays, tracks


def render_video(project: Dict[str, Any], out_path: Path, duration: float, progress: Progress = None) -> Path:
    from editor import export_edit

    edit, overlays, tracks = export_payload(project)
    export_edit(project["video"], out_path, edit, overlays, duration, progress_callback=lambda d: progress and progress(d.get("percent", 0) / 100.0, "rendering"), tracks=tracks)
    return out_path


# ─────────────────────────────────────────────────────────────
# Final look at the result
# ─────────────────────────────────────────────────────────────
def is_cutaway(overlay: Dict[str, Any], project: Dict[str, Any]) -> bool:
    """Only full-screen pictures replace the frame; a "card" shares it, so the frame is not expected to match."""
    style = (project.get("ai", {}).get("options", {}) or {}).get("image_style", "auto")
    return (overlay.get("ai", {}).get("layout") or ("cutaway" if style == "auto" else style)) == "cutaway"


def subtitle_band(video: Path, at: float, from_bottom_pct: float = 13.0) -> Optional[bytes]:
    """The strip of the frame where subtitles sit, at full width (36% of the height, centred on the subtitle line).

    A 720 px thumbnail of a portrait frame shrinks 80 px subtitles to a few pixels and a 2B model then
    calls them unreadable; the strip keeps the letters at the size a viewer sees them.
    """
    centre = 1.0 - max(5.0, min(90.0, from_bottom_pct)) / 100.0
    top = max(0.0, min(0.64, centre - 0.18))
    proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1", "-vf", f"crop=iw:ih*0.36:0:ih*{top:.3f},scale=1080:-2",
                           "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "-"], capture_output=True, timeout=60)
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def subtitle_reaches_edge(caption: Dict[str, Any], preset: Dict[str, Any], width: int, height: int, margin: int = 2) -> bool:
    """True when the caption's drawn text, outline or box touches the edge of a `width` x `height` frame: a real cut-off.

    Measured, not asked: the caption alone is drawn by the same ASS engine as the export onto a black frame, at three moments of its
    time on screen (word pop-ins and highlight boxes change its width), and any lit pixel within `margin` px of the left or right
    edge, or of the bottom, counts. A 2B model asked "is any subtitle cut off?" answered 0.45-0.78 on frames where nothing was cut.
    """
    from ass_engine import AssEngine
    from editor import FONTS_DIR, _filter_path

    start, end = float(caption["start"]), float(caption["end"])
    length = max(0.1, end - start)
    shifted = {**caption, "start": 0.0, "end": length,
               "words": [{**w, "start": float(w.get("start", start)) - start, "end": float(w.get("end", end)) - start} for w in caption.get("words") or []]}
    with tempfile.TemporaryDirectory() as tmp:
        ass = Path(tmp) / "one.ass"
        AssEngine(video_w=int(width), video_h=int(height), fps=30.0).generate([shifted], preset or {}, ass)
        for frac in (0.3, 0.65, 0.95):
            proc = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={int(width)}x{int(height)}:d={length + 0.5:.2f}:r=30",
                                   "-vf", f"ass=filename={_filter_path(ass)}:fontsdir={_filter_path(FONTS_DIR)},trim=start={length * frac:.3f},format=gray",
                                   "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, timeout=60)
            raw = np.frombuffer(proc.stdout, dtype=np.uint8)
            if raw.size != int(width) * int(height):
                continue
            img = raw.reshape(int(height), int(width))
            if (img[:, :margin] > 40).any() or (img[:, -margin:] > 40).any() or (img[-margin:, :] > 40).any():
                return True
    return False


def output_time(project: Dict[str, Any], t: float, duration: float) -> float:
    """Second of the finished video where source second `t` plays: after the trim and the cuts the tighten step made.

    The project's picture and subtitle times are seconds of the source file; once pauses are cut out, a picture at 120 s
    plays at about 77 s. Looking at the finished video at the source time would look at the wrong frame.
    """
    from editor import Timing

    e = project["edit"]
    return Timing({"trim_start": e.get("trimStart", 0.0), "trim_end": e.get("trimEnd", 0.0), "cuts": e.get("cuts", [])}, duration).map_time(t)


def verify_render(video: Path, project: Dict[str, Any], ledger: Ledger, language: str, progress: Progress = None, duration: float = 0.0) -> Dict[str, Any]:
    """Look at frames of the rendered video and ask typed questions. Returns a summary; every answer is in the ledger.

    `duration` is the length of the source video the project's times refer to (needed to place times after the cuts)."""
    e = project["edit"]
    duration = duration or float(e.get("trimEnd") or 0.0)
    where = lambda t: output_time(project, t, duration)  # noqa: E731
    caps = project["captions"]
    picks: List[Dict[str, Any]] = []
    for o in [o for o in project["overlays"] if not (o.get("ai") or {}).get("stamp_of")][:4]:
        picks.append({"kind": "picture", "t": where((o["start"] + o["end"]) / 2), "subject": o["id"], "path": o["path"], "cutaway": is_cutaway(o, project)})
    for c in caps[:: max(1, len(caps) // 3)][:3]:
        picks.append({"kind": "subtitle", "t": where((float(c["start"]) + float(c["end"])) / 2), "subject": c["id"], "text": c["text"], "caption": c})
    busy = [(o["start"], o["end"]) for o in project["overlays"]]
    mid = next((c for c in caps if all(not (a - 0.3 < float(c["start"]) < b + 0.3) for a, b in busy)), None)
    if mid:
        picks.append({"kind": "presenter", "t": where(float(mid["start"])) + 0.2, "subject": mid["id"]})
    issues: List[str] = []
    size: Optional[tuple] = None
    for n, pick in enumerate(picks):
        jpg = ai_frames.grab(video, max(0.0, pick["t"]), max_side=720)
        if not jpg:
            continue
        if pick["kind"] == "picture":
            match = picture_on_screen(video, max(0.0, pick["t"]), Path(pick["path"]))
            ledger.add(decisions.Decision("render.picture", pick["subject"], "Does the rendered frame show the picture?", ["yes", "no"], [max(0.0, min(1.0, match)), 1 - max(0.0, min(1.0, match))], note=f"correlation {match:.2f}"))
            if match < 0.6 and pick.get("cutaway", True):
                issues.append(f"{pick['subject']}: the picture is not visible at {pick['t']:.1f}s")
        elif pick["kind"] == "subtitle":
            strip = subtitle_band(video, max(0.0, pick["t"]), float((project.get("preset") or {}).get("position_from_bottom_pct", 13.0))) or jpg
            readable = brain.yes_no("render.subtitle", pick["subject"], f"Look at this strip of a video frame. The subtitle should read: «{pick['text']}».",
                                    "Is there subtitle text in this image that is clearly visible and easy to read?", ledger=ledger, images=[strip], language=language)
            if readable and readable.verdict() == "no":
                issues.append(f"subtitle {pick['subject']} is hard to read at {pick['t']:.1f}s")
            if size is None:
                size = _probe_size(video)
            try:
                cut = subtitle_reaches_edge(pick["caption"], project.get("preset") or {}, *size)
            except (OSError, subprocess.SubprocessError, ValueError):
                cut = None
            if cut is not None:
                ledger.add(decisions.Decision("render.subtitle_cut", pick["subject"], "Does the drawn subtitle touch the edge of the frame? (measured)",
                                              ["yes", "no"], [1.0, 0.0] if cut else [0.0, 1.0], note="measured on the subtitle drawn alone"))
            if cut:
                issues.append(f"subtitle {pick['subject']} reaches the edge of the frame at {pick['t']:.1f}s")
        else:
            d = brain.yes_no("render.presenter", pick["subject"], "Look at this video frame.", "Is a person clearly visible and talking to the camera?",
                             ledger=ledger, images=[jpg], language=language)
            if d and d.verdict() == "no":
                issues.append(f"the presenter is not visible at {pick['t']:.1f}s")
        if progress:
            progress((n + 1) / len(picks), "checking the finished video")
    return {"frames_checked": len(picks), "issues": issues, "ok": not issues}
