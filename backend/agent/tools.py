"""Every tool the agent may call, what each one does, and the one entry point that runs them.

A tool is declared once in `CATALOG` (name, description, JSON-schema parameters). `schemas()` hands that to the
model as OpenAI function tools; `call(name, args_json, ctx)` runs it and never raises: a bad name, bad JSON, bad
arguments or an edit the project check rejects all come back as `{"ok": false, "error": "..."}` for the model to read
and try again.

`ctx` is the `Turn` the loop (agent.py) keeps for one request:
    project   the working project (a copy of the open one); mutating tools replace it on success only
    duration  the video's length in seconds
    roots     folders a tool may read media from (the same folders the studio allows)
    look_images / renders  pictures made this turn, budgets enforced here
    remember  a callable(text, kind) that writes a memory line the next turn reads back
    trace     a list of everything that happened, appended as {"tool", "args", "ok", "summary" | "error"}
    changed   every change key produced by successful edits (fed to verify.diff as the claims)
"""
from __future__ import annotations

import copy
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import digest as digest_mod
from . import looks, ops, phrasebook, verify

MAX_LOOKS = 2
MAX_RENDERS = 2
UPLOADS_DIR = Path(__file__).resolve().parents[2] / "uploads"
CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"       # where previews and other throwaways are written


@dataclass
class Turn:
    project: Dict[str, Any]
    duration: float = 0.0
    roots: Optional[List[str]] = None
    look_images: List[bytes] = field(default_factory=list)
    renders: List[Dict[str, Any]] = field(default_factory=list)
    remember: Optional[Callable[[str, str], None]] = None
    trace: List[Dict[str, Any]] = field(default_factory=list)
    changed: List[str] = field(default_factory=list)

    rendered_project: Optional[Dict[str, Any]] = None
    preview_duration: float = 0.0
    music_requested: bool = False
    captions_requested: bool = False
    vision: bool = True
    resolve_media: Optional[Callable[[str], Path]] = None
    progress: Optional[Callable[[Dict[str, Any]], None]] = None

    def win(self) -> tuple:
        return ops.window(self.project, self.duration)


# ─────────────────────────────────────────────────────────────
# The catalog
# ─────────────────────────────────────────────────────────────
def _params(props: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


_NUM = {"type": "number"}
_STR = {"type": "string"}
_BOOL = {"type": "boolean"}

CATALOG: List[Dict[str, Any]] = [
    {"name": "read_project", "summary": "The project's summary: length, kept part, zooms, counts, first captions/pictures/titles. Call it before answering questions about the project.",
     "params": _params({})},
    {"name": "read_captions", "summary": "Every caption with its id, times and text; optionally only those inside a time range.",
     "params": _params({"start": _NUM, "end": _NUM})},
    {"name": "add_zoom", "summary": "A punch-in from start to end (source seconds). amount 0.4 = 1.4x; fx,fy 0..1 is the part of the frame to keep centred (0.5,0.5 = centre, 0.5,0.45 = face). Zooms may not overlap.",
     "params": _params({"start": _NUM, "end": _NUM, "amount": _NUM, "scale": _NUM, "fx": _NUM, "fy": _NUM}, ["start", "end"])},
    {"name": "remove_zoom", "summary": "Remove the zoom that starts at `start`, or the one playing at `near`.",
     "params": _params({"start": _NUM, "end": _NUM, "near": _NUM})},
    {"name": "scale_zooms", "summary": "Make every zoom (or the one at start) `factor` times as strong, e.g. 0.5 for half as much.",
     "params": _params({"factor": _NUM, "start": _NUM, "end": _NUM}, ["factor"])},
    {"name": "set_trim", "summary": "Keep only start-end of the source; zooms and pictures wholly outside are dropped.",
     "params": _params({"start": _NUM, "end": _NUM})},
    {"name": "cut_range", "summary": "Remove a specified span, such as a pause, from the kept footage. Start and end are seconds before cuts and speed. Later footage closes the gap on export.",
     "params": _params({"start": _NUM, "end": _NUM}, ["start", "end"])},
    {"name": "trim_dead_air", "summary": "Cut the silent pauses between words and sentences so the talking keeps a tight pace, leaving a short breath in each. Finds them from the subtitle word times, or by listening to the sound when there are none. min_gap is the shortest pause cut (default 0.55 s), keep is the breath left (default 0.2 s).",
     "params": _params({"min_gap": {"type": "number", "minimum": 0.3, "maximum": 5},
                        "keep": {"type": "number", "minimum": 0, "maximum": 0.8}})},
    {"name": "set_output", "summary": "Render settings: resolution (source, 480p, 720p, 1080p, 1440p, 2160p, 4k, vertical_1080, vertical_720, square), format (mp4, webm, gif, mp3, wav), fps (0 = source), quality (high, medium, small).",
     "params": _params({"resolution": _STR, "format": _STR, "fps": _NUM, "quality": _STR})},
    {"name": "add_overlay", "summary": "Show a picture file on top of the video from start to end. x,y are the centre in % of the frame, scale its width in %.",
     "params": _params({"path": _STR, "start": _NUM, "end": _NUM, "x": _NUM, "y": _NUM, "scale": _NUM, "opacity": _NUM,
                        "fade_in": _NUM, "fade_out": _NUM, "name": _STR, "push": _NUM}, ["path"])},
    {"name": "move_overlay", "summary": "Move, resize, retime or fade a picture by its id; only the fields given change.",
     "params": _params({"overlay_id": _STR, "x": _NUM, "y": _NUM, "scale": _NUM, "opacity": _NUM, "start": _NUM, "end": _NUM}, ["overlay_id"])},
    {"name": "remove_overlay", "summary": "Remove a picture by its id.", "params": _params({"overlay_id": _STR}, ["overlay_id"])},
    {"name": "add_text", "summary": "A title on screen from start (to end, or the end of the kept part). Omit placement and styling unless requested. x,y use 0–100 percent (50 is centered); size uses 2–24 percent (8 is a headline); color uses hex like #FFFFFF.",
     "params": _params({"text": _STR, "start": _NUM, "end": _NUM, "x": _NUM, "y": _NUM, "size": _NUM, "color": _STR, "anim": {"type": "string", "enum": list(ops.TITLE_ANIMATIONS)}}, ["text"])},
    {"name": "update_title", "summary": "Revise an existing title by ID from read_project. Change the wording, hex color or animation while keeping its placement and timing.",
     "params": _params({"title_id": _STR, "text": _STR, "color": _STR,
                        "anim": {"type": "string", "enum": list(ops.TITLE_ANIMATIONS)}}, ["title_id"])},
    {"name": "update_caption", "summary": "Change a caption's text and/or times. A caption with word-by-word timings needs replace_words=1 (the words are re-timed evenly).",
     "params": _params({"caption_id": _STR, "text": _STR, "start": _NUM, "end": _NUM, "replace_words": _BOOL}, ["caption_id"])},
    {"name": "set_caption_style", "summary": "Change the subtitle look: another studio style by id (style_id), this style's font size (20-200) or position (bottom, middle, top).",
     "params": _params({"style_id": _STR, "font_size": _NUM, "position": _STR})},
    {"name": "add_captions", "summary": "Transcribe the video's speech with the studio's own speech model and put the subtitles in the project, replacing any captions already there. Use it whenever the user asks for captions or subtitles and the project has none: the studio does the transcription itself, so never say you cannot make captions. Omit language to detect it, or give an ISO code such as fa or en. pacing: rapid (1-3 words), balanced (3-6), longform (6-9).",
     "params": _params({"language": _STR, "pacing": {"type": "string", "enum": ["rapid", "balanced", "longform"]}})},
    {"name": "read_api", "summary": "List the editor functions run_code can call, with their signatures and first docstring line. Call it before writing a script when you need to know an operation; never introspect module internals.",
     "params": _params({})},
    {"name": "set_music", "summary": "Put an audio file on the music track (replace the current music), with volume (0.02-2) and start second.",
     "params": _params({"path": _STR, "volume": _NUM, "start": _NUM, "name": _STR}, ["path"])},
    {"name": "generate_music", "summary": "Generate one instrumental with the configured music engine and put it on the music track. Use only when the user asks for newly composed music. Describe mood, instruments and pace in the caption.",
     "params": _params({"caption": _STR, "bpm": {"type": "integer", "minimum": 40, "maximum": 240},
                        "volume": {"type": "number", "minimum": 0.02, "maximum": 2}}, ["caption"])},
    {"name": "mute_music", "summary": "Mute or unmute the music.", "params": _params({"muted": _BOOL})},
    {"name": "add_grade_range", "summary": "Change color during a specific time range without splitting the footage. Start and end are source seconds for a single source, or timeline seconds before output cuts and speed for a composed timeline.",
     "params": _params({"look": {"type": "string", "enum": [name for name in ops.LOOKS if name != "none"]},
                        "start": _NUM, "end": _NUM,
                        "strength": {"type": "number", "minimum": 0.05, "maximum": 1}}, ["look", "start", "end"])},
    {"name": "update_grade_range", "summary": "Change the grade or strength of an existing timed effect by its ID from read_project. Use none to clear its grade while preserving its timing and other effects.",
     "params": _params({"range_id": _STR, "look": {"type": "string", "enum": list(ops.LOOKS)},
                        "strength": {"type": "number", "minimum": 0.05, "maximum": 1}}, ["range_id"])},
    {"name": "set_clip_look", "summary": "Grade one shot by timeline clip ID. Use different grades on adjacent clips for a color switch. Choose none to clear that clip's grade.",
     "params": _params({"clip_id": _STR, "look": {"type": "string", "enum": list(ops.LOOKS)},
                        "strength": {"type": "number", "minimum": 0.05, "maximum": 1}}, ["clip_id", "look"])},
    {"name": "set_clip_motion", "summary": "Animate one property on a timeline clip. Use clip-local elapsed seconds, never a fraction. To finish three seconds into a four-second clip, use seconds=3. x and y are percent of frame, scale and opacity use 1 as normal, rotation and perspective tiltX/tiltY are in degrees. Ease applies toward the next point. An empty array clears this curve.",
     "params": _params({"clip_id": _STR, "property": {"type": "string", "enum": list(ops.MOTION_RANGES)},
                        "points": {"type": "array", "items": _params({"seconds": {"type": "number", "minimum": 0, "description": "Elapsed seconds from the clip start. 3 means three seconds."}, "v": _NUM,
                            "ease": {"type": "string", "enum": list(ops.MOTION_EASES)}}, ["seconds", "v"])}},
                       ["clip_id", "property", "points"])},
    {"name": "set_clip_transition", "summary": "Set or clear the transition into a touching main-track clip without moving the cut. For a smooth blend choose dissolve, or use zoom or blur for a quick accent. Duration applies to blending transitions only.",
     "params": _params({"clip_id": _STR, "kind": {"type": "string", "enum": [*ops.CUT_TRANSITIONS, *ops.BLEND_TRANSITIONS]},
                        "duration": {"type": "number", "minimum": 0.2, "maximum": 2.5}}, ["clip_id", "kind"])},
    {"name": "set_clip_speed_ramp", "summary": "Change speed smoothly within one timeline video clip. Points use increasing clip progress from 0 to 1 and speed multipliers from 0.25 to 4. An empty array removes the ramp. Later clips on that track shift with the new duration.",
     "params": _params({"clip_id": _STR, "points": {"type": "array", "items": _params({"at": _NUM, "speed": _NUM}, ["at", "speed"])}}, ["clip_id", "points"])},
    {"name": "set_speed", "summary": "Change the whole edit's playback speed, from 0.25x to 4x. Use 1 for normal speed.",
     "params": _params({"speed": {"type": "number", "minimum": 0.25, "maximum": 4}}, ["speed"])},
    {"name": "set_volume", "summary": "The video's own sound level: 0 silent, 1 as recorded, up to 2.", "params": _params({"volume": _NUM}, ["volume"])},
    {"name": "set_look", "summary": "The colour grade for the whole picture: cinematic, punch, warm, cool, vintage, bright, vivid, matte, and more; strength 0.05-1 blends it back towards the original. Use one grade on the whole video so the shots read as one piece.", "params": _params({"look": _STR, "strength": _NUM})},
    {"name": "plan_edit", "summary": "Read the concrete plan for a whole-video pass (a look: clean, punchy, cinematic or intro). Changes nothing; returns the steps with their seconds. Call it when the request is a whole-video goal such as \"edit this video with great visuals\".",
     "params": _params({"look": _STR, "intensity": _NUM})},
    {"name": "apply_principle", "summary": "Apply a named editing principle: punchy hook, more zooms, less zooms, less is more, rule of thirds, breathing room, slow down, emphasis.",
     "params": _params({"principle": _STR}, ["principle"])},
    {"name": "run_code", "summary": "Run short Python for an edit the fixed tools cannot express, such as custom keyframe maths or one change on every caption. The script gets `project` (the open project dict) and `ops` (agent.ops, whose functions like add_zoom return (project, summary, changed)); leave the finished dict in `project` (assigning an ops tuple works too). Only the project can change: no files, no network, 20 s. Use a normal tool whenever one already does the job, and write purpose as one short sentence.",
     "params": _params({"code": {"type": "string", "maxLength": 20000},
                        "purpose": {"type": "string", "maxLength": 160}}, ["code"])},
    {"name": "apply_look", "summary": "Apply a whole-video look in one step: clean, punchy, cinematic or intro. It cuts the dead air at both ends, puts one zoom per sentence (framed for the look) and sets the music level when the project has music; intro also adds a 3D tilt on the first clip, a pop-in hook title and a warm switch after the hook. Use it for \"edit this video\", \"make it look great\" and \"make a marketing intro\"; intensity 0.5-1.5, default 1.",
     "params": _params({"look": _STR, "intensity": _NUM})},
    {"name": "render_preview", "summary": "Render the current project to a preview file (max 2 per turn; refused while the graphics card is busy). Returns the file and its URL.",
     "params": _params({})},
    {"name": "look_at", "summary": "Inspect a frame (max 2 per turn). Use view=source for original footage at source second t, or view=preview after render_preview to check titles and effects at output second t.",
     "params": _params({"t": _NUM, "view": {"type": "string", "enum": ["source", "preview"]}}, ["t"])},
    {"name": "remember", "summary": "Save one sentence about this user's preferences for this video, kept for later turns.",
     "params": _params({"note": _STR}, ["note"])},
]

CATALOG_NAMES = [c["name"] for c in CATALOG]


def schemas() -> List[Dict[str, Any]]:
    """The catalog in OpenAI's function-tool shape."""
    return [{"type": "function", "function": {"name": c["name"], "description": c["summary"], "parameters": c["params"]}}
            for c in CATALOG]


# ─────────────────────────────────────────────────────────────
# Running one call
# ─────────────────────────────────────────────────────────────
def call(name: str, args_json: Any, ctx: Turn) -> Dict[str, Any]:
    """Run one tool call. Never raises; returns `{"ok": True, "summary": ..., <extra>}` or `{"ok": False, "error": ...}`."""
    started = time.time()
    entry: Dict[str, Any] = {"tool": name, "args": args_json}
    try:
        args = _parse(args_json)
        fn = _HANDLERS.get(name)
        if fn is None:
            raise ops.OpError(f"There is no tool called '{name}'")
        result = fn(ctx, **args)
        if not isinstance(result, dict):
            result = {"ok": True, "result": result}
    except ops.OpError as exc:
        result = {"ok": False, "error": str(exc)}
    except TypeError as exc:                # unknown or missing arguments, from the model's JSON
        result = {"ok": False, "error": f"Wrong arguments for {name}: {exc}"}
    except Exception as exc:                # a tool bug must come back as text, not take the turn down
        result = {"ok": False, "error": f"{name} failed: {type(exc).__name__}: {exc}"}
    result.setdefault("ok", True)
    entry.update({"ok": result["ok"], "ms": int((time.time() - started) * 1000)})
    entry["summary" if result["ok"] else "error"] = result.get("summary") or result.get("error", "")
    ctx.trace.append(entry)
    return result


def _parse(args_json: Any) -> Dict[str, Any]:
    if args_json is None or args_json == "":
        return {}
    if isinstance(args_json, dict):
        return dict(args_json)
    try:
        data = json.loads(args_json)
    except (TypeError, ValueError):
        try:
            data = clients_loose(args_json)
        except Exception:
            raise ops.OpError("The tool arguments were not valid JSON. Send a JSON object.")
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ops.OpError("The tool arguments must be a JSON object.")
    return data


def clients_loose(text: Any) -> Any:
    """Parse JSON wrapped in fences or chatter (small models often do)."""
    from ai import clients

    return clients.parse_json_loose(str(text))


def _mutate(ctx: Turn, fn: Callable[..., ops.Result], /, **args: Any) -> Dict[str, Any]:
    """Run an edit on a copy, check the result, and only then keep it. `ctx.project` changes on success only."""
    new_project, summary, changed = fn(ctx.project, **args)
    if ctx.resolve_media:
        for path in set(ops.media_paths(new_project)) - set(ops.media_paths(ctx.project)):
            try:
                ctx.resolve_media(path)
            except Exception as exc:
                raise ops.OpError("That media file is unavailable to the studio") from exc
    report = verify.check(new_project, duration=ctx.duration, roots=ctx.roots)
    if not report["ok"]:
        first = next(i for i in report["issues"] if i["level"] == "error")
        raise ops.OpError(f"That change was not kept: {first['message']}")
    ctx.project = new_project
    ctx.changed.extend(changed)
    warnings = [i["message"] for i in report["issues"] if i["level"] == "warning"]
    out: Dict[str, Any] = {"ok": True, "summary": summary, "changed": changed}
    if warnings:
        out["warnings"] = warnings[:5]
    return out


# ─────────────────────────────────────────────────────────────
# Handlers
# ─────────────────────────────────────────────────────────────
def _read_project(ctx: Turn) -> Dict[str, Any]:
    return {"ok": True, "summary": "Project read.", "digest": digest_mod.build(ctx.project, duration=ctx.duration, per_line=20)}


def _read_captions(ctx: Turn, start: Any = None, end: Any = None) -> Dict[str, Any]:
    caps = [c for c in ctx.project.get("captions") or [] if isinstance(c, dict)]
    if start not in (None, "") or end not in (None, ""):
        a = float(start) if start not in (None, "") else -1e9
        b = float(end) if end not in (None, "") else 1e9
        caps = [c for c in caps if float(c.get("end", 0)) > a and float(c.get("start", 0)) < b]
    rows = [{"id": c.get("id"), "start": c.get("start"), "end": c.get("end"),
             "text": digest_mod.short_text(c.get("text")), "worded": bool(c.get("words"))} for c in caps]
    return {"ok": True, "summary": f"{len(rows)} captions.", "captions": rows}


def _look_at(ctx: Turn, t: Any, view: str = "source") -> Dict[str, Any]:
    """Read original footage or a current rendered preview in its own time coordinates."""
    if not ctx.vision:
        raise ops.OpError("The selected model cannot inspect video frames")
    if len(ctx.look_images) >= MAX_LOOKS:
        raise ops.OpError(f"Already looked at {MAX_LOOKS} frames this turn; that is the limit")
    at = float(t)
    if view == "preview":
        if ctx.rendered_project is not ctx.project:
            raise ops.OpError("Render a preview of the current edit first")
        if not 0 <= at < ctx.preview_duration:
            raise ops.OpError(f"Preview time must be inside the {ctx.preview_duration:.2f} s export")
        image = frame_jpeg(Path(ctx.renders[-1]["path"]), at, max_side=512)
        if not image:
            raise ops.OpError(f"Could not read the preview at {at:.2f} s")
        ctx.look_images.append(image)
        return {"ok": True, "summary": f"Rendered preview at output second {at:.2f}.",
                "view": "preview", "image": len(ctx.look_images) - 1, "output_t": round(at, 3)}
    if view != "source":
        raise ops.OpError("Choose source or preview")
    d, lo, hi = ctx.win()
    if at < 0 or (d and at > d + 0.01):
        raise ops.OpError(f"The video is {d:.2f} s long; {at:.2f} s is outside it")
    image = frame_jpeg(Path(str(ctx.project.get("video") or "")), at)
    if not image:
        raise ops.OpError(f"Could not read a frame at {at:.2f} s")
    out_t = verify.to_output(ctx.project, at, ctx.duration)
    ctx.look_images.append(image)
    return {"ok": True, "summary": f"Looking at {at:.2f} s (plays at {out_t:.2f} s of the finished video).",
            "image": len(ctx.look_images) - 1, "source_t": round(at, 3), "output_t": round(out_t, 3)}


def frame_jpeg(video: Path, at: float, max_side: int = 640) -> Optional[bytes]:
    """One JPEG frame at `at` seconds (no bigger than `max_side` on its long side), or None.

    The picture is made as PNG first and converted after, because some phone footage has a colour range the mjpeg
    encoder refuses to write to a pipe directly.
    """
    import subprocess

    if not video.is_file():
        return None
    scale = f"scale='if(gt(iw,ih),{max_side},-2)':'if(gt(iw,ih),-2,{max_side})'"
    try:
        proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1",
                               "-vf", scale, "-f", "image2pipe", "-vcodec", "png", "-"],
                              capture_output=True, timeout=60)
        if proc.returncode != 0 or not proc.stdout:
            return None
        conv = subprocess.run(["ffmpeg", "-v", "error", "-f", "image2pipe", "-i", "-", "-frames:v", "1", "-q:v", "3",
                               "-f", "image2pipe", "-vcodec", "mjpeg", "-"], input=proc.stdout, capture_output=True, timeout=60)
    except Exception:                          # ffmpeg missing, a killed child, a timeout: "no picture", never a 500
        return None
    return conv.stdout if conv.returncode == 0 and conv.stdout else None


def _render_preview(ctx: Turn) -> Dict[str, Any]:
    """Render the current project to a short file the user can watch, under the studio's own cache folder.

    A preview is a throwaway: it is written into `cache/agent/previews/` (never next to the user's video, and never
    into the working directory when the project has no video at all) with a unique name, so two turns in the same
    second cannot write over each other.
    """
    if len(ctx.renders) >= MAX_RENDERS:
        raise ops.OpError(f"Already rendered {MAX_RENDERS} previews this turn; that is the limit")
    if not str(ctx.project.get("video") or ""):
        raise ops.OpError("There is no video to render")
    from auto import jobs

    if jobs.gpu_busy():
        raise ops.OpError("The graphics card is busy with another job; try again later")
    nest = CACHE_DIR / "agent" / "previews"
    nest.mkdir(parents=True, exist_ok=True)
    dest = (nest / f"agent_preview_{int(time.time())}_{uuid.uuid4().hex[:6]}.mp4").resolve()
    from agent import preview

    def report(data: Any) -> None:
        if not ctx.progress:
            return
        percent = data.get("percent") if isinstance(data, dict) else data
        try:
            pct = max(0.0, min(100.0, float(percent)))
        except (TypeError, ValueError):
            pct = 0.0
        ctx.progress({"stage": "preview_rendering", "percent": round(pct, 1)})

    report(0.0)
    preview.render(ctx.project, dest, ctx.duration, progress=report)
    ctx.renders.append({"path": str(dest), "url": media_url(str(dest))})
    ctx.rendered_project = ctx.project
    ctx.preview_duration = preview._probe(dest, 0.0)
    return {"ok": True, "summary": f"Rendered a preview: {dest.name}.", "path": str(dest),
            "url": media_url(str(dest)), "duration": round(ctx.preview_duration, 3)}


def media_url(path: str) -> str:
    from urllib.parse import quote

    return "/api/media/stream?path=" + quote(path, safe="")


def _generate_music(ctx: Turn, caption: str, bpm: Any = None, volume: Any = 0.18) -> Dict[str, Any]:
    """Compose one soundtrack for the current cut and attach it through the ordinary music edit."""
    from ai import clients, music, router, runtimes
    from auto import jobs

    text = " ".join(str(caption or "").split())
    if not text or len(text) > 500:
        raise ops.OpError("Describe the soundtrack in 1 to 500 characters")
    tempo = 0 if bpm is None else ops._num(bpm, "tempo")
    if bpm is not None and (tempo != int(tempo) or not 40 <= tempo <= 240):
        raise ops.OpError("Tempo must be a whole number from 40 to 240 BPM")
    level = ops._num(volume, "music volume")
    if not ops.MUSIC_MIN <= level <= ops.MUSIC_MAX:
        raise ops.OpError("Music volume must be between 0.02 and 2")
    if ctx.music_requested:
        raise ops.OpError("Already requested one soundtrack in this turn")
    if jobs.gpu_busy():
        raise ops.OpError("Another editing job is using the graphics card")
    _, start, end = ctx.win()
    if end <= start or not ctx.project.get("video"):
        raise ops.OpError("Open a video before composing its soundtrack")
    seconds = verify.to_output(ctx.project, end, ctx.duration)
    seconds = max(music.MIN_SECONDS, min(music.MAX_SECONDS, seconds))
    tracks: List[Dict[str, Any]] = []
    try:
        generator_args: Dict[str, Any] = {"bpm": int(tempo), "variations": 1}
        if ctx.progress:
            ctx.progress({"stage": "starting_music"})
            generator_args["progress"] = lambda data: ctx.progress({**data, "stage": "music_" + data["stage"]})
        jobs.run_light(lambda: tracks.extend(music.generate(text, seconds, UPLOADS_DIR, **generator_args)))
    except (router.NoRoute, clients.ProviderCallError, runtimes.EngineError) as exc:
        raise ops.OpError(str(exc)) from exc
    if not tracks or not tracks[0].get("seconds"):
        raise ops.OpError("The music engine returned no playable soundtrack")
    track = tracks[0]
    result = _mutate(ctx, ops.set_music, path=track["path"], name="AI soundtrack", volume=level, start=start)
    ctx.music_requested = True
    return {**result, "source_audio_seconds": track["seconds"], "engine": track.get("engine", ""),
            "mix_note": "The file length is the source audio length. The soundtrack loops or is trimmed to fit the video and does not extend the export."}


def _remember(ctx: Turn, note: Any) -> Dict[str, Any]:
    text = " ".join(str(note or "").split())[:400]
    if not text:
        raise ops.OpError("Nothing to remember")
    if ctx.remember:
        ctx.remember(text, "note")
    return {"ok": True, "summary": "Noted."}


def _number(value: Any, what: str, default: float) -> float:
    """A number from the model's JSON, with a readable refusal instead of a traceback."""
    if value in (None, ""):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ops.OpError(f"{what} must be a number") from None
    if not math.isfinite(number):           # JSON allows NaN and Infinity, and a clamp would turn them into an extreme
        raise ops.OpError(f"{what} must be a real number")
    return number


def _step(op: Dict[str, Any]) -> str:
    """One plan line a person can read: what it does and on which seconds."""
    name, args = op.get("op"), op.get("args") or {}
    if name == "set_trim":
        return f"keep {float(args.get('start', 0)):.1f}-{float(args.get('end', 0)):.1f} s, cutting the dead air"
    if name == "add_zoom":
        side = "off centre" if abs(float(args.get("fx", 0.5)) - 0.5) > 0.01 else "centred"
        return (f"zoom {float(args.get('start', 0)):.1f}-{float(args.get('end', 0)):.1f} s "
                f"at {1 + float(args.get('amount', 0)):.2f}x, {side}")
    if name == "set_music":
        return f"music at {int(float(args.get('volume', 0)) * 100)}%"
    if name == "set_clip_motion":
        points = args.get("points") or []
        if points:
            return (f"{args.get('property')} motion on {args.get('clip_id')} from {points[0].get('v')} to "
                    f"{points[-1].get('v')} over {points[-1].get('seconds')} s")
        return f"clear {args.get('property')} motion on {args.get('clip_id')}"
    if name == "add_text":
        return (f"title «{str(args.get('text'))[:30]}» at {float(args.get('start', 0)):.1f}-"
                f"{float(args.get('end', 0)):.1f} s ({args.get('anim', 'none')})")
    if name == "add_grade_range":
        return f"{args.get('look')} colour from {float(args.get('start', 0)):.1f}-{float(args.get('end', 0)):.1f} s"
    if name == "set_look":
        return f"{args.get('look')} grade"
    return f"{name} {args}"


def _read_api(ctx: Turn) -> Dict[str, Any]:
    return {"ok": True, "summary": "Listed the editor functions.", "api": ops.api_listing()}


def _add_captions(ctx: Turn, language: Any = None, pacing: Any = "rapid") -> Dict[str, Any]:
    """Transcribe the open video with the studio's speech model and put the captions into the project."""
    from dataclasses import asdict

    from ai import transcribe as ai_transcribe
    from auto import jobs
    from text_normalizer import auto_normalize_captions

    if ctx.captions_requested:
        raise ops.OpError("Already transcribed once this turn; edit the captions that are there instead.")
    video = str(ctx.project.get("video") or "")
    if not video or not Path(video).is_file():
        raise ops.OpError("Open a video before asking for captions")
    pace = str(pacing or "rapid").strip().lower()
    if pace not in ("rapid", "balanced", "longform"):
        pace = "rapid"
    lang = str(language or "").strip().lower()
    if lang in ("", "auto", "detect"):
        lang = None
    ctx.captions_requested = True

    def progress(data: Dict[str, Any]) -> None:
        if ctx.progress:
            ctx.progress({**data, "stage": "captions_" + str(data.get("stage") or "transcribing")})

    captured: Dict[str, Any] = {}

    def work() -> None:
        captured["result"], captured["engine"] = ai_transcribe.run(
            Path(video), CACHE_DIR, language=lang, pacing=pace, auto_emoji=True, hotwords=None,
            model_size="auto", progress=progress)

    try:
        jobs.run_light(work)
    except Exception as exc:                      # a missing model, no speech, a dead engine: all readable
        ctx.captions_requested = False
        raise ops.OpError(f"The speech model could not transcribe this video: {exc}") from exc
    result = captured.get("result")
    engine = captured.get("engine") or {}
    found = [asdict(c) for c in result.captions] if result is not None else []
    if not found:
        ctx.captions_requested = False
        raise ops.OpError("The speech model found no speech to caption in this video")
    detected = str(result.language or lang or "fa")
    try:
        cleaned, _report = auto_normalize_captions(found, language=detected, use_ai=False)
        if cleaned:
            found = cleaned
    except Exception:                             # the rules cleaner is an extra; raw captions are still valid
        pass
    from compose import is_plain
    from .preview import clips_of

    timeline = [c for c in clips_of(ctx.project) if c.get("kind", "video") == "video" and int(c.get("track") or 0) == 0]
    if timeline and not is_plain(timeline):
        from pathlib import Path as _Path
        source_file = _Path(video).resolve()
        if any(_Path(str(c.get("path") or "")).resolve() != source_file for c in timeline):
            ctx.captions_requested = False
            raise ops.OpError("Captioning a timeline that uses more than one file is not supported yet; "
                              "open the single video or add captions before cutting it into several files.")
        def to_timeline(at: float) -> Optional[float]:
            for c in timeline:
                a, b = float(c.get("src_in") or 0), float(c.get("src_out") or 0)
                if a - 1e-6 <= at <= b + 1e-6:
                    speed = max(0.05, float(c.get("speed") or 1))
                    into = (b - at) / speed if c.get("reverse") else (at - a) / speed
                    return float(c.get("start") or 0) + max(0.0, into)
            return None
        mapped: List[Dict[str, Any]] = []
        for item in found:
            a, b = to_timeline(float(item.get("start") or 0)), to_timeline(float(item.get("end") or 0))
            if a is None or b is None or b - a < 0.05:
                continue
            words = []
            for word in item.get("words") or []:
                wa, wb = to_timeline(float(word.get("start") or 0)), to_timeline(float(word.get("end") or 0))
                if wa is not None and wb is not None and wb > wa:
                    words.append({**word, "start": round(wa, 3), "end": round(wb, 3)})
            mapped.append({**item, "start": round(a, 3), "end": round(b, 3), "words": words})
        found = sorted(mapped, key=lambda c: float(c.get("start") or 0))
        if not found:
            ctx.captions_requested = False
            raise ops.OpError("The speech model found no speech inside the kept part of this timeline")
    try:
        out = _mutate(ctx, ops.set_captions, captions=found, duration=ctx.duration)
    except Exception:
        ctx.captions_requested = False
        raise
    name = str(engine.get("label") or engine.get("model") or "")
    out.update({"language": detected, "engine": name, "caption_count": len(found)})
    out["summary"] = f"{out.get('summary', '')} Language {detected}" + (f", {name}" if name else "") + "."
    return out


def _trim_dead_air(ctx: Turn, min_gap: Any = None, keep: Any = None) -> Dict[str, Any]:
    """Cut the pauses between words, from the subtitle times or, with none, from the sound itself."""
    from manual import tidy

    gap = min(5.0, max(0.3, _number(min_gap, "min_gap", 0.55)))
    breath = min(0.8, max(0.0, _number(keep, "keep", 0.2)))
    # The guards around a cut are permanent: a pause shorter than keep + guards can never leave MIN_CUT of sound
    # removed, so saying "nothing longer than 0.3 s" while cutting nothing at 0.45 s would be a lie. Raise the
    # threshold to the shortest pause that can really be cut, and report that number.
    gap = max(gap, breath + tidy.TAIL_GUARD + tidy.ONSET_GUARD + tidy.MIN_CUT)
    words: List[tuple] = []
    for caption in ctx.project.get("captions") or []:
        for word in (caption.get("words") or []) if isinstance(caption, dict) else []:
            try:
                a, b = float(word["start"]), float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if b > a:
                words.append((a, b))
    words.sort()
    ranges: List[List[float]] = []
    how = "the subtitle word times"
    if len(words) >= 2:
        for (_, a), (b, _) in zip(words, words[1:]):
            if b - a >= gap:
                start = a + breath / 2 + tidy.TAIL_GUARD
                end = b - breath / 2 - tidy.ONSET_GUARD
                if end - start >= tidy.MIN_CUT:
                    ranges.append([round(start, 3), round(end, 3)])
    else:
        if (ctx.project.get("edit") or {}).get("clips"):
            raise ops.OpError("With no word times I can only listen to a single video. Make the subtitles first, or cut the pause by its timeline seconds.")
        video = str(ctx.project.get("video") or "")
        if not video or not Path(video).is_file():
            raise ops.OpError("There are no word times and no video to listen to")
        ranges = [[c["start"], c["end"]] for c in tidy.dead_air(Path(video), min_gap=gap, keep=breath).get("cuts") or []]
        how = "the sound of the video"
        _, lo, hi = ctx.win()
        heard_speech = sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in ranges)
        if hi > lo and heard_speech > 0.8 * (hi - lo):
            raise ops.OpError("Almost the whole video reads as silence, so there is no speech to tighten. Make the subtitles first, or cut the silent parts by hand.")
    if not ranges:
        return {"ok": True, "summary": f"Found no pause longer than {gap:.2f} s in {how}; nothing was cut.", "cuts": [], "seconds": 0}
    result = _mutate(ctx, ops.trim_dead_air, ranges=ranges, duration=ctx.duration)
    played = verify._timing(ctx.project, ctx.duration).final
    result.update({"found": len(ranges), "how": how, "output_seconds": round(played, 2)})
    result["summary"] = f"{result['summary']} The finished video now runs {played:.2f} s."
    return result


def _plan_edit(ctx: Turn, look: Any = None, intensity: Any = None) -> Dict[str, Any]:
    """The plan a whole-video look means here, without changing anything."""
    planned, note = looks.plan(ctx.project, ctx.duration, str(look or "clean"),
                               _number(intensity, "intensity", 1.0))
    return {"ok": True, "summary": note["said"], "look": note["look"], "label": note["label"],
            "steps": [_step(op) for op in planned], "note": note}


def _apply_look(ctx: Turn, look: Any = None, intensity: Any = None) -> Dict[str, Any]:
    power = _number(intensity, "intensity", 1.0)
    return _mutate(ctx, looks.apply, duration=ctx.duration, look=str(look or "clean"), intensity=power)


def _apply_principle(ctx: Turn, principle: Any) -> Dict[str, Any]:
    planned = phrasebook.ops_for(str(principle), ctx.project, duration=ctx.duration)
    return _mutate(ctx, ops.apply_principle, ops=planned) | {"principle": phrasebook.name_of(str(principle))}


def _plain_code(code: Any) -> str:
    """The script without the markdown fence a chat model often wraps it in."""
    text = str(code or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _run_code(ctx: Turn, code: Any, purpose: Any = None) -> Dict[str, Any]:
    """Run the model's script in the sandbox, then put its project through the same checks as every other edit."""
    from . import sandbox

    script = _plain_code(code)
    ran = sandbox.run(script, ctx.project)
    if not ran.get("ok"):
        message = str(ran.get("error") or "The script failed.").strip()
        prints = str(ran.get("prints") or "").strip()
        detail = str(ran.get("detail") or "").strip()
        if prints:
            message += "\nOutput:\n" + prints[-1200:]
        if detail:
            message += "\nTraceback:\n" + detail[-1800:]
        raise ops.OpError(message[-3000:])
    out = _mutate(ctx, ops.replace_project, project=ran["project"])
    if ran.get("prints"):
        out["prints"] = ran["prints"]
    if purpose:
        said = str(purpose).strip().rstrip(".")
        if said:
            out["summary"] = f"{said[:120]}: {out['summary']}"
    return out


_HANDLERS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "read_project": _read_project,
    "read_captions": _read_captions,
    "read_api": _read_api,
    "add_captions": _add_captions,
    "look_at": _look_at,
    "render_preview": _render_preview,
    "remember": _remember,
    "generate_music": _generate_music,
    "apply_principle": _apply_principle,
    "run_code": _run_code,
    "trim_dead_air": _trim_dead_air,
    "plan_edit": _plan_edit,
    "apply_look": _apply_look,
}


def _edit(name: str) -> Callable[[Turn, Any], Dict[str, Any]]:
    """A mutating tool for an op with the same name: it takes the op's arguments and goes through `_mutate`."""
    fn = ops.OPS[name]

    def handler(ctx: Turn, **args: Any) -> Dict[str, Any]:
        if name in ("add_overlay", "set_music"):
            args["roots"] = ctx.roots
        if name in ("add_zoom", "add_overlay", "add_text", "set_trim", "add_grade_range", "cut_range"):
            args["duration"] = ctx.duration
        return _mutate(ctx, fn, **args)

    handler.__name__ = name
    return handler


for _name in ("add_zoom", "remove_zoom", "scale_zooms", "set_trim", "cut_range", "set_output", "add_overlay", "move_overlay",
              "remove_overlay", "add_text", "update_title", "update_caption", "set_caption_style", "set_music", "mute_music", "set_volume",
              "set_look", "set_speed", "set_clip_speed_ramp", "set_clip_transition", "set_clip_motion", "set_clip_look", "add_grade_range", "update_grade_range"):
    _HANDLERS[_name] = _edit(_name)
