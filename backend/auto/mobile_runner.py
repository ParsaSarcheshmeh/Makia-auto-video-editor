"""Private child entrypoint. Runs the real desktop Auto Edit pipeline inside the mobile sandbox."""
from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import unicodedata

MAX_SECONDS = 600
MAX_EDGE = 4096
MAX_PIXELS = 4096 * 2304
MAX_RESULT = 1024**3
FORMATS = {
    ".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".mkv": "matroska", ".webm": "matroska",
}
WORK = Path("/studio/work")
_SAFE_STUDIO = Path("/studio")
_FF_PREFIX = ["-v", "error", "-protocol_whitelist", "file,pipe", "-max_streams", "32"]


def _input_args(path: Path, kind: str) -> list[str]:
    return [*_FF_PREFIX, "-f", kind, *(["-enable_drefs", "0"] if kind == "mov" else []), str(path)]


def bounded_probe(path: Path, kind: str) -> dict:
    output = subprocess.run(
        ["ffprobe", "-show_entries", "format=duration:stream=codec_type,codec_name,width,height",
         "-of", "json", *_input_args(path, kind)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=12, check=True,
    ).stdout
    if len(output) > 65_536:
        raise ValueError("Too much media metadata")
    info = json.loads(output)
    duration = float(info["format"]["duration"])
    stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    width, height = stream["width"], stream["height"]
    if (not math.isfinite(duration) or not 0.05 <= duration <= MAX_SECONDS or
            not 1 <= width <= MAX_EDGE or not 1 <= height <= MAX_EDGE or width * height > MAX_PIXELS):
        raise ValueError("Unsupported mobile media")
    return {"duration": duration, "width": width, "height": height, "video_codec": stream["codec_name"]}


def normalize(source: Path, suffix: str, destination: Path) -> dict:
    """Remux one bounded upload, removing attachments, external references, metadata and chapters."""
    kind = FORMATS[suffix]
    expected = bounded_probe(source, kind)
    if expected["video_codec"] not in {"h264", "hevc", "av1", "vp8", "vp9", "mpeg4"}:
        raise ValueError("Unsupported mobile video codec")
    args = _input_args(source, kind)
    subprocess.run(
        ["ffmpeg", "-nostdin", *args[:-1], "-i", args[-1], "-map", "0:v:0", "-map", "0:a:0?",
         "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "copy",
         "-c:a", "aac", "-threads", "4", "-f", "mp4", "-fs", str(MAX_RESULT), "-n", str(destination)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=150, check=True,
    )
    result = bounded_probe(destination, "mov")
    if abs(result["duration"] - expected["duration"]) > 0.25:
        raise ValueError("Truncated mobile media")
    return result


def _seconds(value) -> float | None:
    if (type(value) not in (int, float) or not 0 <= value <= MAX_SECONDS):
        return None
    return round(value, 3)


def _text(value, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    # Preserve user-visible Persian/English text (including Persian half-space);
    # discard control/formatting characters that can spoof UI or logs.
    return "".join(ch for ch in value[:limit * 2] if ch == "\u200c" or unicodedata.category(ch)[0] != "C")[:limit]


_CUT_KINDS = frozenset({"cut", "mixed", "pause", "restart", "stutter", "filler", "stretch", "retake"})
_FLAG_KINDS = frozenset({"audio", "subtitle", "retake", "image", "music", "render", "backdrop"})


def _rows(value, limit: int):
    return value[:limit] if isinstance(value, list) else []


def _span(item: dict) -> dict:
    start, end = _seconds(item.get("start")), _seconds(item.get("end"))
    return {"start": start, "end": end} if start is not None and end is not None and start < end else {}


def _label(value) -> str:
    text = _text(value, 64)
    return text if not any(char in text for char in "/\\") else ""


def sanitize_review(job_id: str, raw: dict) -> dict:
    captions, cuts, overlays, flags = [], [], [], []
    for item in _rows(raw.get("captions"), 30):
        if isinstance(item, dict) and (span := _span(item)) and (text := _text(item.get("text"), 140)):
            captions.append({**span, "text": text})
    for item in _rows(raw.get("cuts"), 30):
        if isinstance(item, dict) and (span := _span(item)):
            kind = item.get("kind")
            cuts.append({**span, "kind": kind if isinstance(kind, str) and kind in _CUT_KINDS else "cut"})
    for item in _rows(raw.get("overlays"), 20):
        if isinstance(item, dict) and item.get("kind") == "image" and (span := _span(item)):
            if label := _label(item.get("label")):
                span["label"] = label
            overlays.append({**span, "kind": "image"})
    for item in _rows(raw.get("flags"), 16):
        if isinstance(item, dict) and isinstance(kind := item.get("kind"), str) and kind in _FLAG_KINDS:
            timestamp = _seconds(item.get("t"))
            flags.append({"kind": kind, **({"t": timestamp} if timestamp is not None else {})})

    def total(key, rows):
        value = raw.get(key)
        return value if type(value) is int and len(rows) <= value <= 100_000 else len(rows)

    return {
        "job_id": job_id, "duration": _seconds(raw.get("duration")), "title": _text(raw.get("title"), 100),
        "time_base": "source", "captions": captions, "captions_total": total("captions_total", captions),
        "cuts": cuts, "cuts_total": total("cuts_total", cuts),
        "overlays": overlays, "overlays_total": total("overlays_total", overlays),
        "flags": flags, "flags_total": total("flags_total", flags),
    }


def review_projection(job_id: str, project: dict, report: dict, duration: float) -> dict:
    edit = project.get("edit") if isinstance(project.get("edit"), dict) else {}
    tighten = report.get("tighten") if isinstance(report.get("tighten"), dict) else {}
    kinds = []
    for item in _rows(tighten.get("items"), 1000):
        if (isinstance(item, dict) and (span := _span(item)) and isinstance(kind := item.get("kind"), str)
                and kind in _CUT_KINDS):
            kinds.append((span["start"], span["end"], kind))
    cuts = []
    all_cuts = edit.get("cuts")
    for pair in _rows(all_cuts, 30):
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            start, end = map(_seconds, pair)
            if start is not None and end is not None and start < end:
                matching = {kind for a, b, kind in kinds if min(end, b) - max(start, a) > 0.02}
                cuts.append({"start": start, "end": end,
                             "kind": next(iter(matching)) if len(matching) == 1 else "mixed" if matching else "cut"})
    kit = report.get("kit") if isinstance(report.get("kit"), dict) else {}
    titles = kit.get("titles")
    overlays = project.get("overlays")
    captions = project.get("captions")
    flags = report.get("flags")
    count = lambda raw: len(raw) if isinstance(raw, list) else 0
    return sanitize_review(job_id, {
        "duration": duration, "title": titles[0] if isinstance(titles, list) and titles else "",
        "captions": captions, "captions_total": count(captions),
        "cuts": cuts, "cuts_total": count(all_cuts),
        "overlays": [{**row, "label": row.get("name")} for row in _rows(overlays, 20) if isinstance(row, dict)],
        "overlays_total": count(overlays), "flags": flags, "flags_total": count(flags),
    })


def main(suffix: str) -> None:
    # No shell execution. All child data is mounted by the supervisor; there
    # is no unsandboxed production entrypoint.
    if Path.cwd() != _SAFE_STUDIO or not WORK.is_dir() or suffix not in FORMATS:
        raise RuntimeError("Private mobile worker must run inside its namespace")
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_RESULT, MAX_RESULT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sys.path.insert(0, str(_SAFE_STUDIO / "backend"))
    from ai import catalog, router, runtimes, tools
    from auto import jobs, pipeline, profile, render
    from auto.options import Options

    tools.activate()
    request = json.loads((WORK / "request.json").read_bytes())
    job_id, options = request["job_id"], request["options"]
    options = Options.from_dict(options["desktop"])
    source = WORK / "normalized.mp4"
    if source.exists():
        input_meta = bounded_probe(source, "mov")
    else:
        tmp = WORK / ".normalized.part"
        tmp.unlink(missing_ok=True)
        input_meta = normalize(_SAFE_STUDIO / ("input" + suffix), suffix, tmp)
        tmp.replace(source)
    # The desktop "max" setting scales each edge by two. Do not let that
    # launch an 8K workflow that the capped mobile preview cannot publish.
    if (options.quality == "max" and not options.draft and (
            max(input_meta["width"], input_meta["height"]) > MAX_EDGE // 2 or
            input_meta["width"] * input_meta["height"] > MAX_PIXELS // 4)):
        raise ValueError("AI upscale requires an input no larger than the mobile 4K output limit")

    # Empty settings inside the namespace use local auto selection. Do not
    # start the workflow with only an unconfigured/fallback model.
    speech = catalog.get("whisper-large-v3-turbo")
    local = router.resolve("autoedit", options.language)
    if local.kind != "local" or not speech or not catalog.is_installed(speech):
        raise RuntimeError("Required local editing models are not installed")
    # Disable learning for mobile without changing owner process globals.
    profile.observe = lambda *_args, **_kwargs: {}
    if not request["options"]["captions"]:
        assemble = render.assemble_project

        def without_burned_captions(**fields):
            result = assemble(**fields)
            result["captions"] = []
            return result

        render.assemble_project = without_burned_captions
    try:
        with local.session(vision=True):
            pass
        job = jobs.Job(job_id, str(source), options.to_dict())
        # This is the exact desktop executor and stage pipeline, including
        # pre-rendered project, rendered preview, and final verification.
        jobs.run_exclusive(job, lambda active: pipeline.run(active, source))
        if job.state["status"] != "done":
            raise RuntimeError("Local Auto Edit failed")
        output = Path(job.state["outputs"]["video"])
        expected = (_SAFE_STUDIO / "output").resolve() / "normalized_auto.mp4"
        if output.resolve() != expected or output.is_symlink() or not 0 < output.stat().st_size < MAX_RESULT:
            raise RuntimeError("Invalid rendered result")
        result = bounded_probe(output, "mov")
        project = json.loads((job.dir / "project.json").read_bytes())
        report = json.loads((job.dir / "report.json").read_bytes())
        review = review_projection(job_id, project, report, result["duration"])
        (WORK / "review.json").write_text(json.dumps(review, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        output.replace(WORK / "result.mp4")
    finally:
        runtimes.stop_all()
        runtimes.release_whisper()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(2)
    main(sys.argv[1])
