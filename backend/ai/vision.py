"""Understand a video with a vision-language model.

Two passes, because small vision models describe a picture well but summarise
badly:

1. **Frames.** A few frames (spread over the clip and snapped to scene starts)
   go to the vision model in small batches. For each it returns what is shown,
   the shot type, on-screen text and picture problems (dark, blurry ...).
2. **Overall read.** The frame descriptions plus the transcript and the
   measured analysis (pace, silences, scene cuts) go back to the model as
   text, and it answers the editor's questions: what is this video, what mood,
   which music style, which look, where would a picture or a cut help.

The answer is validated against the studio's own vocabularies (music style
ids, look ids) so every suggestion is something the studio can actually apply.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import effects
from . import clients, frames, llm, music, router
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


def describe_frames(video: Path, times: List[float], language: str, progress: Progress = None) -> List[Dict[str, Any]]:
    """Frame-by-frame descriptions, 3 frames per model request."""
    shots = [(t, frames.grab(video, t)) for t in times]
    shots = [(t, jpg) for t, jpg in shots if jpg]
    if not shots:
        raise clients.ProviderCallError("Could not read any frame from this video")
    out: List[Dict[str, Any]] = []
    batch = 3
    for start in range(0, len(shots), batch):
        group = shots[start:start + batch]
        prompt = "Frames, in order: " + ", ".join(f"frame {k + 1} at {t:.1f}s" for k, (t, _) in enumerate(group)) + "."
        data, _ = llm.complete_json("vision", _frame_system(language), prompt, language=language,
                                    images=[j for _, j in group], schema=_FRAME_SCHEMA, temperature=0.1, max_tokens=900)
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
    return sorted(out, key=lambda f: f["t"])


def _summary_system(language: str) -> str:
    style_ids = ", ".join(m["id"] for m in music.MOODS)
    look_ids = ", ".join(effects.LOOKS.keys())
    return (
        "You are a senior short-video editor. From the frame descriptions, transcript and measurements of a video, "
        "write an editing brief. Be specific to THIS video, not generic. "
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
    router.resolve("vision", language)  # fail fast with a clear message if no model
    scenes = ((analysis or {}).get("video") or {}).get("scenes") or []
    times = frames.sample_times(duration, frame_count, scenes)
    if progress:
        progress({"stage": "looking", "percent": 8.0})
    described = describe_frames(video, times, language, progress)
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
        "", "MEASUREMENTS: " + " ".join(facts),
        *(["", "TRANSCRIPT (start): " + transcript[:1500]] if transcript else []),
    ])
    data, meta = llm.complete_json("vision", _summary_system(language), user, language=language,
                                   schema=_SUMMARY_SCHEMA, temperature=0.3, max_tokens=1500)
    if not isinstance(data, dict):
        raise clients.ProviderCallError("The vision model returned an unexpected answer")

    # Keep suggestions inside what the studio can apply.
    if data.get("music_style") not in {m["id"] for m in music.MOODS}:
        data["music_style"] = "chill_lofi"
    if data.get("look") not in effects.LOOKS:
        data["look"] = "none"
    data["energy"] = int(min(5, max(1, int(data.get("energy") or 3))))
    data["image_ideas"] = [i for i in data.get("image_ideas", []) if 0 <= float(i.get("at", -1)) <= duration][:3]
    data["hashtags"] = [h.lstrip("#").replace(" ", "") for h in data.get("hashtags", [])][:8]
    if progress:
        progress({"stage": "done", "percent": 100.0})
    return {"brief": data, "frames": described, "model": meta.get("label"), "warning": meta.get("warning", "")}
