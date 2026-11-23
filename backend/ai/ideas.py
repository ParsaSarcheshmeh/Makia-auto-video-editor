"""Video ideas, content packs and music suggestions.

    ideas()          fresh video concepts for a topic and platform
    expand_idea()    one concept turned into a script and shot list
    content_pack()   titles, hooks, post text and hashtags for the loaded video
    suggest_music()  which music style fits, with the reasoning, search words
                     for the free library and a ready prompt for AI generation

Music suggestions never name copyrighted songs. They return a *style* from the
studio's own list (`music.MOODS`), which can be generated with ACE-Step or
searched in the free music library. A measured baseline (pace, speech share)
ranks styles first, so the answer is sensible even without a model; the model
then refines it using what the video is actually about.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import effects
from . import llm, music, router
from .subtitles import lang_name

PLATFORMS = {
    "tiktok": "TikTok: vertical 9:16, 15-45 seconds, the hook must land in the first 2 seconds, fast cuts, a loopable ending",
    "reels": "Instagram Reels: vertical 9:16, 15-60 seconds, polished visuals, strong first frame, trending-sound friendly",
    "shorts": "YouTube Shorts: vertical 9:16, under 60 seconds, clear payoff, subscribe prompt at the end",
    "youtube": "YouTube: horizontal 16:9, 5-12 minutes, curiosity title and thumbnail, chapters, a retention hook every 30 seconds",
    "telegram": "Telegram channel: short, self-explanatory video with a clear caption and a link or call to action",
    "family": "A family or personal video: warm, emotional, simple storytelling, nothing salesy",
}

_IDEAS_SCHEMA = {
    "type": "object",
    "properties": {"ideas": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string"}, "hook": {"type": "string"}, "concept": {"type": "string"},
            "outline": {"type": "array", "items": {"type": "string"}},
            "on_screen_text": {"type": "array", "items": {"type": "string"}},
            "cta": {"type": "string"},
            "music_style": {"type": "string", "enum": [m["id"] for m in music.MOODS]},
            "look": {"type": "string", "enum": list(effects.LOOKS)},
            "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
        },
        "required": ["title", "hook", "concept", "outline", "music_style", "look", "difficulty"],
    }}},
    "required": ["ideas"],
}


def _clean_idea(item: Dict[str, Any]) -> Dict[str, Any]:
    style_ids = {m["id"] for m in music.MOODS}
    return {
        "title": str(item.get("title", ""))[:120], "hook": str(item.get("hook", ""))[:240],
        "concept": str(item.get("concept", ""))[:600],
        "outline": [str(x)[:200] for x in item.get("outline", [])][:8],
        "on_screen_text": [str(x)[:80] for x in item.get("on_screen_text", [])][:6],
        "cta": str(item.get("cta", ""))[:160],
        "music_style": item.get("music_style") if item.get("music_style") in style_ids else "chill_lofi",
        "look": item.get("look") if item.get("look") in effects.LOOKS else "none",
        "difficulty": item.get("difficulty") if item.get("difficulty") in ("easy", "medium", "hard") else "medium",
    }


def ideas(topic: str, platform: str = "tiktok", tone: str = "", language: str = "en", count: int = 4,
          audience: str = "", seed_context: str = "") -> List[Dict[str, Any]]:
    """`count` distinct video ideas, each with hook, outline, on-screen text, music style and look."""
    topic = topic.strip()
    if not topic:
        raise ValueError("Tell me what the video is about")
    platform_text = PLATFORMS.get(platform, PLATFORMS["tiktok"])
    system = (
        f"You are a creative director for short videos. Write ideas in {lang_name(language)}. "
        f"Platform: {platform_text}. Each idea must be different in angle (not three versions of the same video), "
        "doable with a phone camera and simple editing, and have a concrete hook sentence a viewer would stop for. "
        "`outline` is 3-6 beats in order with rough timing. `on_screen_text` are short title cards. "
        "Pick `music_style` and `look` from the allowed lists. Reply as JSON only."
    )
    user = f"Topic: {topic}\nTone: {tone or 'natural'}\nAudience: {audience or 'general'}\nGive {max(1, min(count, 8))} ideas."
    if seed_context:
        user += f"\nContext about the footage I already have: {seed_context[:800]}"
    data, _ = llm.complete_json("ideas", system, user, language=language, schema=_IDEAS_SCHEMA,
                                temperature=0.9, max_tokens=2600)
    items = data.get("ideas") if isinstance(data, dict) else data
    return [_clean_idea(i) for i in (items or []) if isinstance(i, dict) and i.get("title")][:8]


def expand_idea(idea: Dict[str, Any], language: str = "en", platform: str = "tiktok") -> Dict[str, Any]:
    """Turn one idea into a spoken script and a numbered shot list."""
    system = (
        f"You write production scripts for short videos in {lang_name(language)}. "
        f"Platform: {PLATFORMS.get(platform, PLATFORMS['tiktok'])}. Give a voice-over script (plain sentences, natural speech) "
        "and a shot list where each shot has a duration in seconds, what the camera shows and the on-screen text if any. "
        'Reply as JSON: {"script":"...","shots":[{"seconds":3,"shows":"...","text":""}]}'
    )
    user = f"Title: {idea.get('title')}\nHook: {idea.get('hook')}\nConcept: {idea.get('concept')}\nOutline: {'; '.join(idea.get('outline', []))}"
    data, _ = llm.complete_json("ideas", system, user, language=language, temperature=0.7, max_tokens=2000)
    shots = [{"seconds": float(s.get("seconds", 3) or 3), "shows": str(s.get("shows", ""))[:240], "text": str(s.get("text", ""))[:80]}
             for s in (data.get("shots") or []) if isinstance(s, dict)][:20]
    return {"script": str(data.get("script", ""))[:4000], "shots": shots}


# ─────────────────────────────────────────────────────────────
# Content pack for the loaded video
# ─────────────────────────────────────────────────────────────
_PACK_SCHEMA = {
    "type": "object",
    "properties": {
        "titles": {"type": "array", "items": {"type": "string"}},
        "hooks": {"type": "array", "items": {"type": "string"}},
        "post_text": {"type": "string"},
        "hashtags": {"type": "array", "items": {"type": "string"}},
        "thumbnail_prompt": {"type": "string"},
        "tips": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["titles", "hooks", "post_text", "hashtags", "thumbnail_prompt", "tips"],
}


def content_pack(brief: Dict[str, Any], transcript: str = "", platform: str = "tiktok", language: str = "en") -> Dict[str, Any]:
    """Posting material for a video, from its vision brief and/or transcript."""
    if not brief and not transcript:
        raise ValueError("Analyse the video or transcribe it first, so there is something to write about")
    system = (
        f"You are a social media editor writing in {lang_name(language)}. Platform: {PLATFORMS.get(platform, PLATFORMS['tiktok'])}. "
        "Write 5 title options, 3 alternative opening hook lines (the first words a viewer sees or hears), one post caption "
        "with a call to action, up to 10 hashtags without #, an English text-to-image prompt for a thumbnail, and 3 concrete "
        "editing tips for THIS video. Be specific to the content, never generic. Reply as JSON only."
    )
    parts = []
    if brief:
        parts.append("Video summary: " + str(brief.get("summary", "")) + f"\nTopic: {brief.get('topic', '')}\nMood: {brief.get('mood', '')}")
    if transcript:
        parts.append("Transcript: " + transcript[:2500])
    data, meta = llm.complete_json("ideas", system, "\n\n".join(parts), language=language, schema=_PACK_SCHEMA,
                                   temperature=0.7, max_tokens=1800)
    return {
        "titles": [str(t)[:140] for t in data.get("titles", [])][:6],
        "hooks": [str(t)[:200] for t in data.get("hooks", [])][:4],
        "post_text": str(data.get("post_text", ""))[:1500],
        "hashtags": [str(h).lstrip("#").replace(" ", "") for h in data.get("hashtags", [])][:12],
        "thumbnail_prompt": str(data.get("thumbnail_prompt", ""))[:500],
        "tips": [str(t)[:240] for t in data.get("tips", [])][:5],
        "model": meta.get("label"),
    }


# ─────────────────────────────────────────────────────────────
# Music suggestions
# ─────────────────────────────────────────────────────────────
def baseline_music(analysis: Optional[Dict[str, Any]], energy: Optional[int] = None) -> List[Dict[str, Any]]:
    """Rank styles from measurements alone: speech wants a quiet bed, fast cutting wants drive.

    Returns `[{id, label, why, score}]`, best first. `energy` (1-5) from the
    vision brief overrides the pace-based guess when known.
    """
    pace = (analysis or {}).get("pace_score", 50)
    speech = ((analysis or {}).get("audio") or {}).get("speech_ratio", 0.0)
    level = energy if energy else (1 if pace < 25 else 2 if pace < 45 else 3 if pace < 65 else 4 if pace < 85 else 5)
    buckets = {
        1: ["calm_ambient", "sad_piano", "nature_meditation", "romantic"],
        2: ["chill_lofi", "jazz_cafe", "happy_acoustic", "romantic"],
        3: ["corporate", "travel_vlog", "catchy_pop", "synthwave"],
        4: ["catchy_pop", "edm", "workout", "playful"],
        5: ["edm", "workout", "trap", "cinematic_epic"],
    }
    ranked = buckets[level]
    quiet = {"calm_ambient", "chill_lofi", "corporate", "jazz_cafe", "nature_meditation", "romantic"}
    talking = speech > 0.5
    if talking:
        # Under speech a driving beat fights the voice: calm beds go first, even
        # for a fast-cut video (its energy then comes from the cuts, not the track).
        first = [m for m in ranked if m in quiet] or ["chill_lofi", "corporate", "calm_ambient"]
        ranked = first + [m for m in ranked if m not in first]
    out = []
    for i, mid in enumerate(ranked[:4]):
        m = music.mood(mid)
        if not m:
            continue
        if talking and mid in quiet:
            why = "there is a lot of speech, so a gentle bed keeps the voice clear"
        else:
            why = f"the video moves at about level {level}/5" + (" (best where nobody is talking)" if talking else "")
        out.append({"id": mid, "label": m["label"], "why": why, "score": round(1 - i * 0.18, 2), "caption": m["caption"]})
    return out


_MUSIC_SCHEMA = {
    "type": "object",
    "properties": {
        "styles": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string", "enum": [m["id"] for m in music.MOODS]},
            "why": {"type": "string"}}, "required": ["id", "why"]}},
        "custom_prompt": {"type": "string"},
        "search_terms": {"type": "array", "items": {"type": "string"}},
        "bpm": {"type": "integer"},
    },
    "required": ["styles", "custom_prompt", "search_terms", "bpm"],
}


def suggest_music(brief: Optional[Dict[str, Any]], analysis: Optional[Dict[str, Any]], transcript: str = "",
                  language: str = "en") -> Dict[str, Any]:
    """Which music suits this video. Always returns the measured baseline; adds a model refinement when possible."""
    energy = int(brief["energy"]) if brief and brief.get("energy") else None
    result: Dict[str, Any] = {"styles": baseline_music(analysis, energy), "custom_prompt": "", "search_terms": [],
                              "bpm": 0, "engine": "rules", "model": None, "error": None}
    if not (brief or transcript):
        return result
    try:
        router.resolve("ideas", language)
        system = (
            "You pick background music for a video. Choose 2-3 styles from the allowed ids that fit this video, best first, "
            "each with a one-sentence reason. `custom_prompt` is a vivid English description (genre, instruments, mood, tempo) "
            "for an AI music generator, instrumental only. `search_terms` are 3-5 short English search words for a royalty-free "
            "music library. `bpm` is the ideal tempo. If the video has speech, prefer a calm bed that will not fight the voice."
        )
        parts = []
        if brief:
            parts.append(f"Summary: {brief.get('summary', '')}\nMood: {brief.get('mood', '')}\nEnergy: {brief.get('energy', '')}/5")
        if analysis:
            parts.append(f"Pace {analysis.get('pace_score')}/100; speech share {round(((analysis.get('audio') or {}).get('speech_ratio', 0)) * 100)}%")
        if transcript:
            parts.append("Transcript: " + transcript[:800])
        data, meta = llm.complete_json("ideas", system, "\n".join(parts), language="en", schema=_MUSIC_SCHEMA,
                                       temperature=0.5, max_tokens=700)
        styles = []
        for s in data.get("styles", []):
            m = music.mood(s.get("id", ""))
            if m:
                styles.append({"id": m["id"], "label": m["label"], "why": str(s.get("why", ""))[:200], "score": 1.0, "caption": m["caption"]})
        if styles:
            seen = {s["id"] for s in styles}
            result["styles"] = styles + [b for b in result["styles"] if b["id"] not in seen][:2]
        result.update(custom_prompt=str(data.get("custom_prompt", ""))[:400], search_terms=[str(t)[:40] for t in data.get("search_terms", [])][:5],
                      bpm=int(min(200, max(40, int(data.get("bpm") or 0)))) if data.get("bpm") else 0,
                      engine="ai", model=meta.get("label"))
    except Exception as exc:
        result["error"] = str(exc)
    return result
