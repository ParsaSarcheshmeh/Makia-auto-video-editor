"""Understand a video with a vision-language model.

Two passes, because small vision models describe a picture well but summarise
badly:

1. **Frames.** A few frames (spread over the clip and snapped to scene starts)
   go to the vision model in small batches. For each it returns what is shown,
   the shot type, on-screen text and picture problems (dark, blurry ...).
   Local LFM3-Omni also listens to a short, timestamped soundtrack excerpt
   around the middle frame of each batch.
2. **Overall read.** Frame and soundtrack observations, the transcript and the
   measured analysis (pace, silences, scene cuts) go back to the model as
   text, and it answers the editor's questions: what is this video, what mood,
   which music style, which look, where would a picture or a cut help.

The answer is validated against the studio's own vocabularies (music style
ids, look ids) so every suggestion is something the studio can actually apply.
"""
from __future__ import annotations

import io
import math
import subprocess
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import effects
from quality_detector import probe_metadata
from . import catalog, clients, frames, llm, music, router, runtimes
from .subtitles import lang_name

Progress = Optional[Callable[[Dict[str, Any]], None]]

_FRAME_SCHEMA = {
    "type": "object",
    "properties": {"frames": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "caption": {"type": "string"},
            "shot": {"type": "string", "enum": ["close-up", "medium", "wide", "screen", "text", "other"]},
            "text_on_screen": {"type": "string"},
            "issues": {"type": "array", "items": {"type": "string", "enum": ["dark", "overexposed", "blurry", "shaky", "cluttered", "none"]}},
        },
        "required": ["n", "caption", "shot", "issues"],
    }}},
    "required": ["frames"],
}

_AV_SCHEMA = {
    **_FRAME_SCHEMA,
    "properties": {**_FRAME_SCHEMA["properties"], "audio_description": {"type": "string"}},
    "required": [*_FRAME_SCHEMA["required"], "audio_description"],
}
_AUDIO_SECONDS = 8.0
_AUDIO_RATE = 16000

_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "topic": {"type": "string"},
        "genre": {"type": "string"},
        "mood": {"type": "string"},
        "energy": {"type": "integer"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "problems": {"type": "array", "items": {"type": "string"}},
        "music_style": {"type": "string"},
        "look": {"type": "string"},
        "titles": {"type": "array", "items": {"type": "string"}},
        "hashtags": {"type": "array", "items": {"type": "string"}},
        "image_ideas": {"type": "array", "items": {
            "type": "object",
            "properties": {"at": {"type": "number"}, "idea": {"type": "string"}, "prompt": {"type": "string"}},
            "required": ["at", "idea", "prompt"]}},
    },
    "required": ["summary", "topic", "mood", "energy", "music_style", "look", "titles"],
}


def _frame_system(language: str) -> str:
    return (
        "You look at still frames from a short video and describe each one for a video editor. "
        "Be concrete and brief (one sentence per frame, no guessing about what happens next). "
        "Report any text visible in the picture exactly, and list real picture problems only. "
        'Reply as JSON: {"frames":[{"n":<frame number>,"caption":"...","shot":"...","text_on_screen":"","issues":["none"]}]}'
    )


def _soundtrack(video: Path, at: float, duration: float) -> Optional[tuple[float, float, bytes]]:
    """Decode a bounded mono PCM excerpt and report its actual video time range."""
    start = max(0.0, min(at - _AUDIO_SECONDS / 2, duration - _AUDIO_SECONDS))
    length = min(_AUDIO_SECONDS, duration - start) if duration > 0 else _AUDIO_SECONDS
    try:
        clip = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-i", str(video), "-t", f"{length:.3f}",
             "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(_AUDIO_RATE), "-f", "s16le", "-"],
            capture_output=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return None
    if clip.returncode or not clip.stdout:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, _AUDIO_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(clip.stdout)
    return start, start + len(clip.stdout) / (2 * _AUDIO_RATE), out.getvalue()


def _observe(video: Path, times: List[float], duration: float, language: str, target: router.Target,
             listen: bool, progress: Progress) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Collect frame and audio observations in batches that fit the local model's context."""
    shots = [(t, frames.grab(video, t)) for t in times]
    shots = [(t, jpg) for t, jpg in shots if jpg]
    if not shots:
        raise clients.ProviderCallError("Could not read any frame from this video")
    out: List[Dict[str, Any]] = []
    samples: List[Dict[str, Any]] = []
    last_range = None
    batch = 3
    for start in range(0, len(shots), batch):
        group = shots[start:start + batch]
        prompt = "Frames, in order: " + ", ".join(f"frame {k + 1} at {t:.1f}s" for k, (t, _) in enumerate(group)) + "."
        images = [j for _, j in group]
        data = None
        if listen:
            clip = _soundtrack(video, group[len(group) // 2][0], duration)
            if clip and clip[:2] != last_range:
                audio_start, audio_end, audio = clip
                last_range = (audio_start, audio_end)
                if progress:
                    progress({"stage": "listening", "percent": round(10 + 55 * start / len(shots), 1)})
                system = (
                    "Answer questions about the video using what you see and hear. Return JSON with frames and audio_description. "
                    "For each numbered frame give a short caption, shot type, visible text, and only visible problems. "
                    "In audio_description, briefly describe audible speech and its topic, music, noise or silence. "
                    "Summarize the topic in your own words. Avoid purported verbatim quotes. "
                    "Base that description on the audio alone. If speech is unclear, say so. "
                    "The sampled frames may skip time. Do not infer sounds outside the given excerpt."
                )
                try:
                    data, _ = llm.complete_json(
                        "vision", system, f"{prompt} Soundtrack excerpt: {audio_start:.1f}–{audio_end:.1f}s.",
                        language=language, images=images, audios=[audio], target=target,
                        schema=_AV_SCHEMA, temperature=0.0, max_tokens=900,
                    )
                except (clients.ProviderCallError, runtimes.EngineError):
                    pass  # A rejected soundtrack must not prevent visual analysis.
                if isinstance(data, dict):
                    description = data.get("audio_description")
                    if isinstance(description, str) and description.strip():
                        samples.append({"start": round(audio_start, 2), "end": round(audio_end, 2),
                                        "description": description.strip()})
        if data is None:
            data, _ = llm.complete_json("vision", _frame_system(language), prompt, language=language,
                                        images=images, schema=_FRAME_SCHEMA, temperature=0.1, max_tokens=900)
        for item in (data.get("frames") if isinstance(data, dict) else data) or []:
            try:
                k = int(item["n"]) - 1
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= k < len(group):
                out.append({"t": group[k][0], "caption": str(item.get("caption", "")).strip(),
                            "shot": item.get("shot", "other"), "text": str(item.get("text_on_screen", "")).strip(),
                            "issues": [i for i in item.get("issues", []) if i != "none"]})
        if progress:
            progress({"stage": "looking", "percent": round(10 + 55 * min(1.0, (start + batch) / len(shots)), 1)})
    return sorted(out, key=lambda f: f["t"]), samples


def _summary_system(language: str) -> str:
    style_ids = ", ".join(m["id"] for m in music.MOODS)
    look_ids = ", ".join(effects.LOOKS.keys())
    return (
        "You are a senior short-video editor. Use the frame descriptions, any soundtrack observations, transcript and measurements to "
        "write an editing brief. Be specific to THIS video, not generic. "
        "Report sound only when there is evidence, and treat audio observations as excerpts. "
        "Keep inferred events out of the summary and do not quote speech unless it is in the supplied transcript. "
        f"Write summary, strengths, problems, titles and image ideas in {lang_name(language)}. "
        f"`music_style` must be exactly one of: {style_ids}. `look` must be exactly one of: {look_ids}. "
        "`energy` is 1 (very calm) to 5 (very intense). `titles` are 3 catchy title options. "
        "`hashtags` are up to 8 without the # sign. `image_ideas` are up to 3 moments where an inserted picture would "
        "help (`at` in seconds, `idea` short, `prompt` an English text-to-image prompt)."
    )


def read_video(
    video: Path,
    duration: float,
    *,
    language: str = "en",
    frame_count: int = 8,
    transcript: str = "",
    analysis: Optional[Dict[str, Any]] = None,
    progress: Progress = None,
) -> Dict[str, Any]:
    """Describe the video and return the editing brief (see module docstring)."""
    target = router.resolve("vision", language)
    supports_audio = target.kind == "local" and target.model == "lfm3-omni-2b" and catalog.hears(target.entry or {})
    duration_known = math.isfinite(duration) and duration > 0
    metadata = None
    if supports_audio or not duration_known:
        try:
            metadata = probe_metadata(video)
        except ValueError:
            pass  # Frame extraction can still work if the metadata probe failed.
    if not duration_known:
        duration = metadata.duration if metadata else 0.0
    scenes = ((analysis or {}).get("video") or {}).get("scenes") or []
    times = frames.sample_times(duration, frame_count, scenes)
    if progress:
        progress({"stage": "looking", "percent": 8.0})
    described, samples = _observe(video, times, duration, language, target, bool(metadata and metadata.has_audio and supports_audio), progress)
    if progress:
        progress({"stage": "thinking", "percent": 70.0})

    facts = [f"Duration {duration:.0f}s."]
    if analysis:
        facts.append(f"Pace score {analysis.get('pace_score')}/100, {analysis.get('cuts_per_minute')} cuts per minute, "
                     f"{round((analysis.get('audio') or {}).get('speech_ratio', 0) * 100)}% of it has speech.")
        silences = (analysis.get("audio") or {}).get("silences") or []
        if silences:
            facts.append("Silent stretches: " + ", ".join(f"{s['start']:.1f}-{s['end']:.1f}s" for s in silences[:6]) + ".")
    user = "\n".join([
        "FRAMES:", *[f"- {f['t']:.1f}s: {f['caption']}" + (f" [text: {f['text']}]" if f["text"] else "")
                     + (f" [problems: {', '.join(f['issues'])}]" if f["issues"] else "") for f in described],
        *(["", "SOUNDTRACK OBSERVATIONS:", *[f"- {s['start']:.1f}–{s['end']:.1f}s: {s['description']}"
                                            for s in samples]] if samples else []),
        "", "MEASUREMENTS: " + " ".join(facts),
        *(["", "TRANSCRIPT (start): " + transcript[:1500]] if transcript else []),
    ])
    data, meta = llm.complete_json("vision", _summary_system(language), user, language=language,
                                   target=target if samples else None, schema=_SUMMARY_SCHEMA,
                                   temperature=0.0 if supports_audio else 0.3, max_tokens=1500)
    if not isinstance(data, dict):
        raise clients.ProviderCallError("The vision model returned an unexpected answer")

    # Keep suggestions inside what the studio can apply.
    for key in ("strengths", "problems", "titles"):
        values = data.get(key)
        data[key] = [value for value in values if isinstance(value, str)] if isinstance(values, list) else []
    if data.get("music_style") not in {m["id"] for m in music.MOODS}:
        data["music_style"] = "chill_lofi"
    if data.get("look") not in effects.LOOKS:
        data["look"] = "none"
    data["energy"] = int(min(5, max(1, int(data.get("energy") or 3))))
    data["image_ideas"] = [i for i in data.get("image_ideas", []) if 0 <= float(i.get("at", -1)) <= duration][:3]
    data["hashtags"] = [h.lstrip("#").replace(" ", "") for h in data.get("hashtags", [])][:8]
    if progress:
        progress({"stage": "done", "percent": 100.0})
    status = "analyzed" if samples else "unavailable" if supports_audio else "unsupported"
    return {"brief": data, "frames": described, "audio": {"status": status, "samples": samples},
            "model": meta.get("label"), "warning": meta.get("warning", "")}
