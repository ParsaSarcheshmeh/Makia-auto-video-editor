# -*- coding: utf-8 -*-
"""
verbatim.py — a transcript that keeps what the speaker really said, hiccups and all.

Whisper is trained to write clean text: asked for subtitles it quietly drops a phrase said twice ("آیا می‌دونید آیا می‌دونید"),
leaves out "umm", and glues a thinking sound onto the next word. That is what subtitles should look like, but it is useless for
finding hiccups. This module runs a second pass over the file for the tidy tools only (the subtitles are not touched):

  * the same Whisper the studio uses for subtitles (the one the AI Models tab routes to; a build whose word times are unusable
    is swapped for large-v3-turbo), so the words are as accurate as the subtitles;
  * a prompt written the way a careful transcriber writes a messy recording, with repeated beginnings, "اوم" and "..." in it.
    Whisper copies the style of its prompt, so it then writes the repeats and the thinking sounds down. (Checked on a real
    recording: without the prompt large-v3-turbo wrote «آیا می‌دونید» once, with it twice, as spoken.)

The result is saved next to the other caches, named from the file's path, size, modification time and language, so asking again
for the same file is instant.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE = PROJECT_ROOT / "cache"

PROMPTS = {
    "fa": "اِ... خب... امم... من، من فکر می‌کنم... من فکر می‌کنم که... اوم... آه... یعنی... می‌خوام بگم، می‌خوام بگم که...",
    "en": "Umm, so, uh, I- I think that, you know, hmm... I think that this is, uh, really good. Let me, let me say it again.",
}


def _size(language: str) -> str:
    """The Whisper build to use: the routed one, or large-v3-turbo / small when that is a provider or has no usable word times."""
    try:
        from ai import router

        target = router.resolve("transcribe", language)
        if target.kind != "provider":
            entry = target.entry or {}
            if entry.get("runtime") != "whisper":       # the Persian CTC model cannot be prompted to write hesitations
                from ai import transcribe as ai_transcribe

                entry = ai_transcribe.whisper_entry()
            size = str(entry.get("whisper_size") or "small")
            return "large-v3-turbo" if size == "persian-large-v3" else size
    except Exception:
        pass
    return "small"


def _key(path: Path, language: str) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}|{language}|v1".encode()).hexdigest()[:16]


def words(path: Path, language: str = "fa", cache_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The words of a media file, written as spoken: [{id, text, start, end}] in seconds of that file."""
    language = language if language in PROMPTS else "fa"
    cache_dir = Path(cache_dir) if cache_dir else CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    saved = cache_dir / f"verbatim_{_key(path, language)}.json"
    if saved.is_file():
        try:
            return json.loads(saved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    from transcriber import VideoTranscriber, setup_cuda_env

    setup_cuda_env()
    result = VideoTranscriber(model_size=_size(language), device="cuda").transcribe(
        path, cache_dir, language=language, pacing="balanced", auto_emoji=False, initial_prompt=PROMPTS[language],
    )
    out = [{"id": f"v{i}", "text": w.text, "start": float(w.start), "end": float(w.end)} for i, w in enumerate(w for c in result.captions for w in c.words)]
    tmp = saved.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace(saved)
    return out
