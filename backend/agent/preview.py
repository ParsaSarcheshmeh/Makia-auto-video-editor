"""The Studio project as the editor's export call wants it, so the agent can render a preview of its own edit.

The Studio keeps a project in camelCase (`trimStart`, `zooms`, `overlays`, `texts`, ...) and posts it to
`/api/edit/export` after renaming every key to snake_case (`src/lib`-free, it lives in `App.tsx`'s
`exportBody`). The editor's `export_edit()` only speaks that snake_case timeline dialect. This module is the
same translation for the backend side, so a preview the agent renders is built by the same code path the
Export button uses: trims, zooms, cuts, pictures, titles, music and burnt-in captions all land the same way.

What goes in: a project dict whose `video` is an absolute path on disk (the agent sets it), plus the length of
that file. What comes out: `(video, edit, overlays, tracks)` ready for `editor.export_edit`. When the main
track has more than one real clip the picture has to be put together first; `build` returns the clip list and
`render` does that composition through `compose.compose_main`, exactly like the endpoint.

The rule to keep: a key this module does not know is dropped, never passed through half-renamed, because a
wrong dtype in ffmpeg's graph fails deep inside a filter string. A field the project does not carry falls back to
the editor's own default, not to a nicer-looking one here (`x`/`y` 50, `scale` 25, a title at size 6 in bold, `{}`
for the subtitle style), so a half-filled project renders the same picture as the Export button would.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Keys that are the same in both dialects; listed once so the mapping below stays readable.
_SAME = ("volume", "speed", "cuts", "crop", "rotate", "hflip", "vflip", "filters", "look", "adjust",
         "effects", "stabilize", "canvas", "transition", "playback", "freezes", "zooms", "output")
# camelCase in the Studio, snake_case in the editor.
_RENAMED = (("fadeIn", "fade_in"), ("fadeOut", "fade_out"), ("lookStrength", "look_strength"),
            ("customFx", "custom_fx"), ("vfadeIn", "vfade_in"), ("vfadeOut", "vfade_out"),
            ("fxRanges", "fx_ranges"), ("audioFx", "audio_fx"))


def _num(value: Any, default: float = 0.0) -> float:
    """A float or the default: the Studio sends numbers, but a half-typed field can arrive as "" or null."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fx_ranges(items: Any) -> List[Dict[str, Any]]:
    """One styled stretch -> the editor's shape. Each has its own seconds and look, and every field is optional."""
    out: List[Dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        out.append({"start": _num(item.get("start")), "end": _num(item.get("end")),
                    "filters": item.get("filters"), "look": item.get("look"),
                    "look_strength": item.get("lookStrength"), "adjust": item.get("adjust"),
                    "effects": item.get("effects")})
    return out


def _text(item: Dict[str, Any]) -> Dict[str, Any]:
    """A drawn title. `anim` is the entrance and is drawn by the same code the Studio's canvas shows."""
    return {"text": str(item.get("text") or ""), "x": _num(item.get("x")), "y": _num(item.get("y")),
            "size": _num(item.get("size"), 6.0), "color": item.get("color") or "#ffffff",
            "bold": bool(item.get("bold", True)), "font": item.get("font") or "Lalezar",
            "start": _num(item.get("start")), "end": _num(item.get("end")),
            "outline": _num(item.get("outline"), 3.0), "outline_color": item.get("outlineColor") or "#000000",
            "box": bool(item.get("box")), "box_color": item.get("boxColor") or "#000000",
            "box_opacity": _num(item.get("boxOpacity"), 0.85), "anim": item.get("anim") or "none"}


def _overlay(item: Dict[str, Any]) -> Dict[str, Any]:
    """A picture or a video layer above the main track, in the editor's key names."""
    return {"path": str(item.get("path") or ""), "kind": "video" if item.get("kind") == "video" else "image",
            "x": _num(item.get("x"), 50.0), "y": _num(item.get("y"), 50.0), "scale": _num(item.get("scale"), 25.0),
            "opacity": _num(item.get("opacity"), 1.0), "start": _num(item.get("start")), "end": _num(item.get("end")),
            "rotation": _num(item.get("rotation")), "hflip": bool(item.get("hflip")),
            "fade_in": _num(item.get("fadeIn")), "fade_out": _num(item.get("fadeOut")),
            "push": _num(item.get("push")), "push_start": item.get("pushStart"), "push_end": item.get("pushEnd"),
            "key_color": item.get("keyColor"), "key_similarity": _num(item.get("keySimilarity"), 0.3),
            "trim_in": _num(item.get("trimIn")), "volume": _num(item.get("volume"))}


def _track(item: Dict[str, Any]) -> Dict[str, Any]:
    """A music or voice track. A muted track is left out: `export_edit` skips muted ones anyway."""
    return {"path": str(item.get("path") or ""), "start": _num(item.get("start")), "trim_in": _num(item.get("trimIn")),
            "duration": _num(item.get("duration")), "volume": _num(item.get("volume"), 0.1),
            "fade_in": _num(item.get("fadeIn"), 1.0), "fade_out": _num(item.get("fadeOut"), 2.0),
            "loop": bool(item.get("loop", True)), "duck": bool(item.get("duck", True)),
            "duck_amount": _num(item.get("duckAmount"), 0.6), "speed": _num(item.get("speed"), 1.0),
            "fx": item.get("fx")}


def clips_of(project: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The main track's clips, snake_cased, ready for `compose.is_plain` and `compose.compose_main`."""
    edit = project.get("edit") or {}
    out: List[Dict[str, Any]] = []
    for c in edit.get("clips") or []:
        if not isinstance(c, dict):
            continue
        out.append({**copy.deepcopy(c), "src_in": _num(c.get("srcIn", c.get("src_in"))),
                    "src_out": _num(c.get("srcOut", c.get("src_out"))), "start": _num(c.get("start")),
                    "speed": _num(c.get("speed"), 1.0), "volume": _num(c.get("volume"), 1.0),
                    "fade_in": _num(c.get("fadeIn", c.get("fade_in"))),
                    "fade_out": _num(c.get("fadeOut", c.get("fade_out"))),
                    "look_strength": _num(c.get("lookStrength", c.get("look_strength")), 1.0)})
    return out


def build(project: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(edit, overlays, tracks) in the editor's own dialect, from a Studio project.

    The whole picture state travels: a preview that dropped the look, the titles or a picture would show the
    person something the Export button never would, and they would judge the edit on a wrong result.
    """
    edit = project.get("edit") or {}
    out: Dict[str, Any] = {k: copy.deepcopy(edit.get(k)) for k in _SAME if k in edit}
    for camel, snake in _RENAMED:
        if camel in edit:
            out[snake] = copy.deepcopy(edit[camel])
    start = _num(edit.get("trimStart"))
    end = _num(edit.get("trimEnd"))
    out["trim_start"] = start
    # The Studio sends 0 for "no trim" on either side; the editor reads a non-positive end as "to the file's end".
    out["trim_end"] = end if end > start else 0.0
    out["fx_ranges"] = _fx_ranges(edit.get("fxRanges"))
    out["texts"] = [_text(t) for t in project.get("texts") or [] if isinstance(t, dict)]
    out["clips"] = clips_of(project)
    out["subtitles"] = {"captions": copy.deepcopy(project.get("captions") or []),
                        "preset": copy.deepcopy(project.get("preset") or {})}
    overlays = [_overlay(o) for o in project.get("overlays") or [] if isinstance(o, dict)]
    tracks = [_track(t) for t in project.get("tracks") or [] if isinstance(t, dict) and not t.get("muted")]
    # A video layer above the main track is heard as well as seen: its own sound joins the mix. A screen recording
    # or a second camera would otherwise be silent here and audible in the export (`api.py` does the same).
    for layer in overlays:
        if layer["kind"] == "video" and layer["volume"] > 0.001:
            tracks.append({"path": layer["path"], "start": layer["start"], "trim_in": layer["trim_in"],
                           "duration": max(0.05, layer["end"] - layer["start"]), "volume": layer["volume"]})
    return out, overlays, tracks


def render(project: Dict[str, Any], out_path: Path, duration: float,
           progress=None) -> Path:
    """Write the project to `out_path` and return it, going through the same code the Export button runs.

    A main track of one untouched clip (or none at all) is the file itself. Anything else is put together
    first into a scratch file next to the output, and that composition is what gets exported: the trims and
    zooms then line up with the timeline the person is looking at, not with whichever clip came first.
    """
    from compose import compose_main, is_plain
    from editor import export_edit

    video = Path(str(project.get("video") or ""))
    if not video.is_file():
        raise ValueError("There is no video to render")
    edit, overlays, tracks = build(project)
    # `clips` describes the main track for the composition step; the editor itself reads the assembled file.
    clips = edit.pop("clips", None) or []
    main, length = video, float(duration)
    scratch: Optional[Path] = None
    if clips and not is_plain(clips):
        scratch = Path(out_path).with_name(f"{Path(out_path).stem}_main.mkv")
        main = scratch
        length = compose_main(clips, scratch,
                              progress=lambda d: progress and progress(_num(d.get("percent")) * 0.4))
    elif clips:
        # One untouched clip is the track. It may come from another file than the project's own video (the Studio
        # gives every clip its own path), and it may have been shortened at the end: both decide what is shown.
        main = Path(str(clips[0].get("path") or "")) if str(clips[0].get("path") or "") else video
        if not main.is_file():
            raise ValueError(f"The clip's file is missing: {clips[0].get('path')}")
        end = _num(edit.get("trim_end"))
        if main != video and edit["trim_end"] > 0:
            end = edit["trim_end"]
        else:
            end = end or length
        if main != video:
            length = _probe(main, length)
        cut = _num(clips[0].get("src_out"))
        if 0 < cut < length and (end <= 0 or end > cut):
            edit["trim_end"] = cut
    # A preview is watched in the browser, so it is always a video file: an audio-only output setting would write
    # sound into a file named .mp4 and show a black rectangle in the chat.
    out_cfg = dict(edit.get("output") or {})
    out_cfg.update({"format": "mp4", "resolution": out_cfg.get("resolution") or "source",
                    "fps": out_cfg.get("fps") or 0, "quality": out_cfg.get("quality") or "high"})
    edit["output"] = out_cfg
    composed = scratch is not None

    def report_export(d: Dict[str, Any]) -> None:
        if not progress:
            return
        pct = _num(d.get("percent", 0.0))
        progress(40.0 + pct * 0.6 if composed else pct)

    try:
        export_edit(main, out_path, edit, overlays, length, progress_callback=report_export, tracks=tracks)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)
    return Path(out_path)


def _probe(path: Path, fallback: float) -> float:
    """The file's length in seconds, or `fallback` when it cannot be read (a preview must not die for that)."""
    try:
        from quality_detector import probe_metadata

        return float(probe_metadata(path).duration) or fallback
    except Exception:
        return fallback
