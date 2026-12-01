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
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import digest as digest_mod
from . import looks, ops, phrasebook, verify

MAX_LOOKS = 2
MAX_RENDERS = 2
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
    {"name": "set_output", "summary": "Render settings: resolution (source, 1080p, 720p, vertical_1080, vertical_720, square), format (mp4, mov, webm), fps (0 = source), quality (high, medium, small).",
     "params": _params({"resolution": _STR, "format": _STR, "fps": _NUM, "quality": _STR})},
    {"name": "add_overlay", "summary": "Show a picture file on top of the video from start to end. x,y are the centre in % of the frame, scale its width in %.",
     "params": _params({"path": _STR, "start": _NUM, "end": _NUM, "x": _NUM, "y": _NUM, "scale": _NUM, "opacity": _NUM,
                        "fade_in": _NUM, "fade_out": _NUM, "name": _STR, "push": _NUM}, ["path"])},
    {"name": "move_overlay", "summary": "Move, resize, retime or fade a picture by its id; only the fields given change.",
     "params": _params({"overlay_id": _STR, "x": _NUM, "y": _NUM, "scale": _NUM, "opacity": _NUM, "start": _NUM, "end": _NUM}, ["overlay_id"])},
    {"name": "remove_overlay", "summary": "Remove a picture by its id.", "params": _params({"overlay_id": _STR}, ["overlay_id"])},
    {"name": "add_text", "summary": "A title on screen from start (to end, or the end of the kept part). x,y are where the title sits in % of the frame, size is its height in % of the frame (2-24, 8 is a headline), color like #FFFFFF.",
     "params": _params({"text": _STR, "start": _NUM, "end": _NUM, "x": _NUM, "y": _NUM, "size": _NUM, "color": _STR}, ["text"])},
    {"name": "update_caption", "summary": "Change a caption's text and/or times. A caption with word-by-word timings needs replace_words=1 (the words are re-timed evenly).",
     "params": _params({"caption_id": _STR, "text": _STR, "start": _NUM, "end": _NUM, "replace_words": _BOOL}, ["caption_id"])},
    {"name": "set_caption_style", "summary": "Change the subtitle look: another studio style by id (style_id), this style's font size (20-200) or position (bottom, middle, top).",
     "params": _params({"style_id": _STR, "font_size": _NUM, "position": _STR})},
    {"name": "set_music", "summary": "Put an audio file on the music track (replace the current music), with volume (0.02-2) and start second.",
     "params": _params({"path": _STR, "volume": _NUM, "start": _NUM, "name": _STR}, ["path"])},
    {"name": "mute_music", "summary": "Mute or unmute the music.", "params": _params({"muted": _BOOL})},
    {"name": "set_volume", "summary": "The video's own sound level: 0 silent, 1 as recorded, up to 2.", "params": _params({"volume": _NUM}, ["volume"])},
    {"name": "set_look", "summary": "The colour grade for the whole picture: cinematic, punch, warm, cool, vintage, bright, vivid, matte, and more; strength 0.05-1 blends it back towards the original. Use one grade on the whole video so the shots read as one piece.", "params": _params({"look": _STR, "strength": _NUM})},
    {"name": "plan_edit", "summary": "Read the concrete plan for a whole-video pass (a look: clean, punchy or cinematic). Changes nothing; returns the steps with their seconds. Call it when the request is a whole-video goal such as \"edit this video with great visuals\".",
     "params": _params({"look": _STR, "intensity": _NUM})},
    {"name": "apply_principle", "summary": "Apply a named editing principle: punchy hook, more zooms, less zooms, less is more, rule of thirds, breathing room, slow down, emphasis.",
     "params": _params({"principle": _STR}, ["principle"])},
    {"name": "apply_look", "summary": "Apply a whole-video look in one step: clean, punchy or cinematic. It cuts the dead air at both ends, puts one zoom per sentence (framed for the look) and sets the music level when the project has music. Use it for \"edit this video\" and \"make it look great\"; intensity 0.5-1.5, default 1.",
     "params": _params({"look": _STR, "intensity": _NUM})},
    {"name": "render_preview", "summary": "Render the current project to a preview file (max 2 per turn; refused while the graphics card is busy). Returns the file and its URL.",
     "params": _params({})},
    {"name": "look_at", "summary": "Look at the frame at a source second (max 2 pictures per turn). The picture is shown to you after the call; it is what the real preview shows there.",
     "params": _params({"t": _NUM}, ["t"])},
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
    rows = [{"id": c.get("id"), "start": c.get("start"), "end": c.get("end"), "text": c.get("text"),
             "worded": bool(c.get("words"))} for c in caps]
    return {"ok": True, "summary": f"{len(rows)} captions.", "captions": rows}


def _look_at(ctx: Turn, t: Any) -> Dict[str, Any]:
    """The frame at source second `t`, as a small JPEG, plus where it plays in the finished video."""
    if len(ctx.look_images) >= MAX_LOOKS:
        raise ops.OpError(f"Already looked at {MAX_LOOKS} frames this turn; that is the limit")
    at = float(t)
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
    proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1",
                           "-vf", scale, "-f", "image2pipe", "-vcodec", "png", "-"],
                          capture_output=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout:
        return None
    conv = subprocess.run(["ffmpeg", "-v", "error", "-f", "image2pipe", "-i", "-", "-frames:v", "1", "-q:v", "3",
                           "-f", "image2pipe", "-vcodec", "mjpeg", "-"], input=proc.stdout, capture_output=True, timeout=60)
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

    preview.render(ctx.project, dest, ctx.duration)
    ctx.renders.append({"path": str(dest), "url": media_url(str(dest))})
    return {"ok": True, "summary": f"Rendered a preview: {dest.name}.", "path": str(dest), "url": media_url(str(dest))}


def media_url(path: str) -> str:
    from urllib.parse import quote

    return "/api/media/stream?path=" + quote(path, safe="")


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
        return float(value)
    except (TypeError, ValueError):
        raise ops.OpError(f"{what} must be a number") from None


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
    return f"{name} {args}"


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


_HANDLERS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "read_project": _read_project,
    "read_captions": _read_captions,
    "look_at": _look_at,
    "render_preview": _render_preview,
    "remember": _remember,
    "apply_principle": _apply_principle,
    "plan_edit": _plan_edit,
    "apply_look": _apply_look,
}


def _edit(name: str) -> Callable[[Turn, Any], Dict[str, Any]]:
    """A mutating tool for an op with the same name: it takes the op's arguments and goes through `_mutate`."""
    fn = ops.OPS[name]

    def handler(ctx: Turn, **args: Any) -> Dict[str, Any]:
        if name in ("add_overlay", "set_music"):
            args["roots"] = ctx.roots
        if name in ("add_zoom", "add_overlay", "add_text", "set_trim"):
            args["duration"] = ctx.duration
        return _mutate(ctx, fn, **args)

    handler.__name__ = name
    return handler


for _name in ("add_zoom", "remove_zoom", "scale_zooms", "set_trim", "set_output", "add_overlay", "move_overlay",
              "remove_overlay", "add_text", "update_caption", "set_caption_style", "set_music", "mute_music", "set_volume",
              "set_look"):
    _HANDLERS[_name] = _edit(_name)
