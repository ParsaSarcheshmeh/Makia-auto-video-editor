"""Speech to text through the routing layer.

`run()` is what `/api/transcribe` calls. It asks the router who transcribes:

* **Shenava-Koochik** (ai/ctc.py) when the language is Persian and it is
  installed: the most accurate Persian recogniser measured here;
* a **local** Whisper build (small, large-v3-turbo, the Persian fine-tune)
  runs inside this process through `VideoTranscriber`, unchanged;
* a **provider** speaking the OpenAI `/audio/transcriptions` protocol (OpenAI,
  Groq, whisper.cpp server, faster-whisper-server, LocalAI) gets the 16 kHz
  wav and returns words with timestamps.

Both end in the same `TranscriptionResult`, so everything after (captions,
Auto-Correct, the editor) is identical.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from transcriber import (
    CaptionData, TranscriptionResult, VideoTranscriber, WordData, audio_cache_path, cached_audio_is_valid,
    extract_audio_wav, extract_waveform_peaks, segment_words_into_captions,
)

from . import catalog, clients, ctc, router

Progress = Optional[Callable[[Dict[str, Any]], None]]


def _estimate_words(segments: list, total: float) -> list:
    """Spread a segment's words evenly when a provider gives no word times."""
    words = []
    for seg in segments:
        tokens = str(seg["text"]).split()
        if not tokens:
            continue
        span = max(0.1, seg["end"] - seg["start"])
        for k, tok in enumerate(tokens):
            words.append({"text": tok, "start": seg["start"] + span * k / len(tokens),
                          "end": seg["start"] + span * (k + 1) / len(tokens)})
    return words


def _remote(target: router.Target, video: Path, cache: Path, language: Optional[str], pacing: str,
            auto_emoji: bool, progress: Progress) -> TranscriptionResult:
    wav = audio_cache_path(video, cache)
    if progress:
        progress({"stage": "extracting_audio", "percent": 10.0})
    if not cached_audio_is_valid(wav, video):
        extract_audio_wav(video, wav)
    waveform = extract_waveform_peaks(wav)
    if progress:
        progress({"stage": "transcribing", "percent": 35.0, "engine": target.label})
    started = time.time()
    with target.session() as conn:
        out = clients.transcribe(conn, target.model, wav, language)
    words = out["words"] or _estimate_words(out["segments"], out["duration"])
    if not words:
        raise clients.ProviderCallError(f"{target.label} returned no text for this audio")
    raw = [WordData(id=f"raw_w{i + 1}", text=w["text"], start=round(w["start"], 3), end=round(w["end"], 3), confidence=1.0)
           for i, w in enumerate(words)]
    if progress:
        progress({"stage": "segmenting", "percent": 85.0})
    return TranscriptionResult(
        language=out["language"] or language or "", duration=round(out["duration"] or raw[-1].end, 2),
        processing_time=round(time.time() - started, 2),
        captions=segment_words_into_captions(raw, mode=pacing, auto_emoji=auto_emoji), waveform=waveform,
    )


def run(
    video: Path, cache: Path, *, language: Optional[str], pacing: str, auto_emoji: bool,
    hotwords: Optional[str], model_size: str = "auto", progress: Progress = None, source: Optional[Path] = None,
) -> tuple[TranscriptionResult, Dict[str, Any]]:
    """Transcribe with whatever is routed for the task; returns (result, engine meta).

    `source` is the video the sound belongs to when `video` is only its extracted sound (Auto Edit): words the user added
    by hand to that video's subtitles are put back (said.py), and `meta["restored"]` says how many.
    """
    result, meta = _run(video, cache, language=language, pacing=pacing, auto_emoji=auto_emoji, hotwords=hotwords, model_size=model_size, progress=progress)
    try:
        import said

        meta["restored"] = said.restore(Path(source or video), result.captions)
    except Exception:
        meta["restored"] = 0
    return result, meta


def _run(
    video: Path, cache: Path, *, language: Optional[str], pacing: str, auto_emoji: bool,
    hotwords: Optional[str], model_size: str = "auto", progress: Progress = None,
) -> tuple[TranscriptionResult, Dict[str, Any]]:
    target = router.resolve("transcribe", language)
    if target.kind == "provider":
        return _remote(target, video, cache, language, pacing, auto_emoji, progress), target.meta()
    entry = target.entry or {}
    if entry.get("runtime") == "sherpa":
        if model_size in ("", "auto") and (language or "").split("-")[0] == "fa" and ctc.usable():
            result, info = ctc.transcribe(video, cache, pacing=pacing, auto_emoji=auto_emoji, progress=progress)
            meta = {**target.meta(), **info}
            meta["model"] = entry["id"]
            return result, meta
        entry = whisper_entry()         # another language, or the caller asked for a Whisper size by name
    size = entry.get("whisper_size", "small") if model_size in ("", "auto") else model_size
    try:
        result = VideoTranscriber(model_size=size, device="cuda").transcribe(
            video, cache, language=language, pacing=pacing, auto_emoji=auto_emoji, hotwords=hotwords,
            progress_callback=progress,
        )
    except Exception as exc:
        # A local language model can already be holding the card (the Assistant and a chat model, say). Whisper is
        # small but not free, and a CUDA "out of memory" here used to end the transcription; the CPU takes it instead.
        if "out of memory" not in str(exc).lower() and "cuda" not in str(exc).lower():
            raise
        result = VideoTranscriber(model_size=size, device="cpu").transcribe(
            video, cache, language=language, pacing=pacing, auto_emoji=auto_emoji, hotwords=hotwords,
            progress_callback=progress,
        )
    meta = target.meta()
    meta["model"] = size
    if entry is not target.entry:
        meta["label"], meta["warning"] = entry.get("name", size), ""
    return result, meta


def whisper_entry() -> Dict[str, Any]:
    """The best installed Whisper build (the built-in small one when nothing else is): for languages the Persian model cannot hear."""
    installed = {e["id"]: e for e in catalog.for_task("transcribe", installed_only=True) if e.get("runtime") == "whisper"}
    for model_id in router.PREFERENCE["transcribe"]:
        if model_id in installed:
            return installed[model_id]
    return next(iter(installed.values()), {"whisper_size": "small", "name": "Whisper small"})
