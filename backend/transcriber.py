#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transcriber.py — CUDA-accelerated speech-to-text pipeline using Faster-Whisper.
Features:
- Word-level timestamps with start/end millisecond precision
- Silero VAD (Voice Activity Detection) to strip silent hallucination
- Waveform peak generator for timeline visualization
- Adaptive caption segmenter (Rapid Shorts vs Balanced vs Longform)
- Automatic importance scoring and emoji enrichment
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from emoji_engine import annotate_words_with_emojis


import sys

def setup_cuda_env() -> None:
    """Ensure CUDA 12 compat libraries are loaded before ctranslate2."""
    cuda12 = Path.home() / ".local" / "bin" / "cuda_v12"
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if cuda12.exists() and str(cuda12) not in cur:
        new_ld = f"{cuda12}:/opt/cuda/lib64:{cur}".rstrip(":")
        os.environ["LD_LIBRARY_PATH"] = new_ld
        # Re-exec if running a script or module (not -c one-liner) so ld.so binds CUDA 12
        if os.environ.get("_CUDA12_REEXEC") != "1" and len(sys.argv) > 0 and sys.argv[0] != "-c":
            os.environ["_CUDA12_REEXEC"] = "1"
            try:
                os.execv(sys.executable, [sys.executable] + sys.argv)
            except Exception:
                pass


setup_cuda_env()

# Import faster-whisper after setting CUDA environment
try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None


@dataclass
class WordData:
    id: str = ""
    text: str = ""
    start: float = 0.0
    end: float = 0.0
    confidence: float = 1.0
    is_important: bool = False
    custom_color: Optional[str] = None
    emoji: Optional[str] = None


@dataclass
class CaptionData:
    id: str = ""
    start: float = 0.0
    end: float = 0.0
    text: str = ""
    words: List[WordData] = field(default_factory=list)


@dataclass
class TranscriptionResult:
    language: str = "fa"
    duration: float = 0.0
    processing_time: float = 0.0
    captions: List[CaptionData] = field(default_factory=list)
    waveform: List[float] = field(default_factory=list)


def align_words_to_sound(words: List["WordData"], wav_path: Path) -> List["WordData"]:
    """Pull every word's start and end in to where the voice really is. Whisper starts a word as soon as the pause before it ends, so
    subtitles and word highlights come up a fraction of a second early after every pause; see manual/tidy.refine_words.
    Any trouble leaves the words as they were: this is a polish, never a reason for a transcription to fail."""
    try:
        from manual import tidy

        audio, rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        if rate != tidy.RATE or not words:
            return words
        fitted = tidy.align_to_sound([{"id": w.id, "text": w.text, "start": w.start, "end": w.end} for w in words], np.asarray(audio, dtype=np.float32))
        by_id = {f["id"]: f for f in fitted}
        return [WordData(**{**asdict(w), "start": by_id[w.id]["start"], "end": by_id[w.id]["end"]}) if w.id in by_id else w for w in words]
    except Exception:
        return words


def audio_cache_path(video_path: str | Path, cache_dir: str | Path) -> Path:
    """The wav cache for one exact source file.

    The old name was just `<stem>_audio.wav`, so two different videos called `clip.mp4` in different folders shared
    one wav: transcribing the second silently used the first one's words. The key includes the resolved path, size
    and modification time, so a different file - or a changed one - gets a different wav. Size and mtime are also
    what `cached_audio_is_valid` checks, so the filename and the freshness test agree.
    """
    video = Path(video_path).resolve()
    try:
        stat = video.stat()
        key = f"{video}|{stat.st_size}|{stat.st_mtime_ns}"
    except OSError:
        key = str(video)
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:12]
    return Path(cache_dir).resolve() / f"{video.stem}_{digest}_audio.wav"


def extract_audio_wav(video_path: str | Path, output_wav: str | Path, sample_rate: int = 16000) -> Path:
    """Extract audio from video to 16kHz mono WAV using ffmpeg."""
    video_path = Path(video_path).resolve()
    output_wav = Path(output_wav).resolve()
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    # Probe first (when ffprobe is available) so a video without audio gets a
    # clear error instead of an opaque ffmpeg failure.
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0", str(video_path),
            ],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        probe = None
    if probe is not None and probe.returncode == 0 and "audio" not in (probe.stdout or ""):
        raise RuntimeError(f"video has no audio track: {video_path.name}")

    cmd = [
        "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
        "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        str(output_wav)
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True, timeout=1800)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        raise RuntimeError(
            f"ffmpeg audio extraction failed for {video_path.name}:\n{stderr[-500:]}"
        ) from exc
    return output_wav


def cached_audio_is_valid(wav_path: Path, video_path: Path) -> bool:
    """True when a previous extraction can be reused (same clip, still fresh)."""
    try:
        if not wav_path.is_file() or wav_path.stat().st_size <= 1024:
            return False
        return wav_path.stat().st_mtime >= video_path.stat().st_mtime
    except OSError:
        return False


def extract_waveform_peaks(wav_path: str | Path, points_per_sec: int = 40) -> List[float]:
    """Compute normalized RMS waveform data for smooth timeline visualizer.

    Fully vectorised: one reshape + mean per block instead of a Python loop,
    which keeps hour-long clips at a few milliseconds and half the memory
    (float32 instead of soundfile's default float64).
    """
    try:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = data[:, 0]
        hop = max(1, int(sr / max(1, points_per_sec)))
        usable = (len(data) // hop) * hop
        if usable <= 0:
            return []
        frames = data[:usable].reshape(-1, hop)
        peaks = np.sqrt(np.mean(frames * frames, axis=1))
        max_p = float(peaks.max()) if peaks.size else 0.0
        if max_p > 1e-6:
            return np.round(peaks / max_p, 3).tolist()
        return [0.0] * int(peaks.size)
    except Exception:
        return []


def segment_words_into_captions(
    raw_words: List[WordData],
    mode: str = "rapid",
    auto_emoji: bool = True
) -> List[CaptionData]:
    """
    Group raw word stream into readable caption blocks:
    - rapid: 1 to 3 words per caption (Shorts/Reels)
    - balanced: 3 to 6 words (modern standard)
    - longform: 6 to 9 words

    Readability rules layered on top of the raw grouping:
    - break on speech pauses, sentence enders (. ! ? ؟ …) and, once a block
      already holds a couple of words, Persian clause marks (، ؛ :);
    - merge sub-flash orphan blocks into their neighbour so a single word never
      strobes past unreadably;
    - guarantee a minimum on-screen duration by nudging a block's end forward,
      but never past the next block's start (no overlapping dialogues).
    """
    if not raw_words:
        return []

    max_words = {"rapid": 3, "balanced": 5, "longform": 8}.get(mode, 3)
    pause_threshold = 0.28   # seconds gap to force a new caption block
    min_duration = 0.55      # shortest comfortable on-screen time
    orphan_duration = 0.35   # blocks briefer than this get absorbed
    sentence_ends = (".", "!", "?", "؟", "…")
    clause_ends = ("،", "؛", ":", "؛")

    # 1) Group word indices using pause / punctuation / length triggers.
    groups: List[List[int]] = []
    cur: List[int] = []
    for i, w in enumerate(raw_words):
        if cur:
            prev = raw_words[cur[-1]]
            gap = w.start - prev.end
            prev_text = prev.text.strip()
            ends_sentence = prev_text.endswith(sentence_ends)
            ends_clause = prev_text.endswith(clause_ends)
            if (
                gap >= pause_threshold
                or ends_sentence
                or len(cur) >= max_words
                or (ends_clause and len(cur) >= 2)
            ):
                groups.append(cur)
                cur = []
        cur.append(i)
    if cur:
        groups.append(cur)

    # 2) Absorb orphan / sub-flash blocks into the previous one when it stays
    #    within a comfortable word budget, so words don't strobe by too fast.
    def gdur(g: List[int]) -> float:
        return raw_words[g[-1]].end - raw_words[g[0]].start

    merged: List[List[int]] = []
    for g in groups:
        too_brief = gdur(g) < orphan_duration or (len(g) == 1 and gdur(g) < min_duration)
        if merged and too_brief and len(merged[-1]) + len(g) <= max_words + 2:
            merged[-1] = merged[-1] + g
            continue
        merged.append(g)
    groups = merged

    # 3) Build caption objects (emoji + importance enrichment per block).
    captions: List[CaptionData] = []
    for seg_idx, g in enumerate(groups, start=1):
        block = [raw_words[i] for i in g]
        c_id = f"cap_{seg_idx:04d}"

        w_dicts = [asdict(w) for w in block]
        if auto_emoji:
            w_dicts = annotate_words_with_emojis(w_dicts)

        final_words = [
            WordData(
                id=f"{c_id}_w{i+1}",
                text=wd["text"],
                start=wd["start"],
                end=wd["end"],
                confidence=wd.get("confidence", 1.0),
                is_important=wd.get("is_important", False),
                custom_color=wd.get("custom_color"),
                emoji=wd.get("emoji"),
            )
            for i, wd in enumerate(w_dicts)
        ]

        captions.append(CaptionData(
            id=c_id,
            start=round(block[0].start, 3),
            end=round(block[-1].end, 3),
            text=" ".join(w.text for w in block),
            words=final_words,
        ))

    # 4) Enforce a minimum on-screen duration without overlapping the next block.
    for idx, cap in enumerate(captions):
        if cap.end - cap.start >= min_duration:
            continue
        ceiling = captions[idx + 1].start - 0.02 if idx + 1 < len(captions) else cap.start + min_duration
        new_end = min(cap.start + min_duration, ceiling)
        if new_end > cap.end:
            cap.end = round(new_end, 3)
            if cap.words:
                # keep the last word visible for the whole extended window
                cap.words[-1].end = max(cap.words[-1].end, cap.end)

    return captions


class VideoTranscriber:
    """Wrapper around Faster-Whisper with CUDA 12 and Silero VAD."""

    # Loading whisper-small/medium costs several seconds and a chunk of VRAM,
    # so models are shared process-wide instead of being rebuilt per request.
    _MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
    _MODEL_CACHE_LOCK = threading.Lock()
    # One GPU, one decode at a time: faster-whisper's model is not re-entrant.
    _DECODE_LOCK = threading.Lock()

    def __init__(self, model_size: str = "small", device: str = "cuda"):
        from ai.machine import cpu_inference

        self.model_size = model_size
        self.device = "cpu" if cpu_inference() else device
        self._model = None

    def _get_model(self) -> WhisperModel:
        if self._model is not None:
            return self._model
        if WhisperModel is None:
            raise RuntimeError("faster-whisper is not installed.")

        key = (self.model_size, self.device)
        with VideoTranscriber._MODEL_CACHE_LOCK:
            cached = VideoTranscriber._MODEL_CACHE.get(key)
            if cached is not None:
                self._model = cached
                return cached
            if self.device == "cuda":
                # The card is shared with the desktop: keeping an older Whisper resident while a second
                # one loads runs out of video memory, and the CPU fallback is ~100x slower.
                VideoTranscriber._MODEL_CACHE.clear()
                import gc
                gc.collect()
            self._model = self._load_model()
            VideoTranscriber._MODEL_CACHE[key] = self._model
            return self._model

    # Whisper builds downloaded through the AI Models panel, by the size name
    # the studio uses: each is a CTranslate2 folder under models/ai/whisper.
    LOCAL_BUILDS = {
        "large-v3-turbo": "ai/whisper/large-v3-turbo",
        "persian-large-v3": "ai/whisper/large-v3-persian",
    }

    # Builds whose weights are already 8-bit run with 8-bit weights on the GPU too (half the memory).
    COMPUTE_TYPES = {"persian-large-v3": "int8_float16"}

    def _load_model(self) -> WhisperModel:
        compute_type = self.COMPUTE_TYPES.get(self.model_size, "float16") if self.device == "cuda" else "int8"
        models_dir = Path(__file__).resolve().parent.parent / "models"
        model_target = self.model_size
        built = self.LOCAL_BUILDS.get(self.model_size)
        if built and (models_dir / built / "model.bin").exists():
            model_target = str(models_dir / built)
        else:
            # Cached Hugging Face snapshot of a stock size (small, medium ...).
            snapshot_dir = models_dir / f"models--Systran--faster-whisper-{self.model_size}" / "snapshots"
            if snapshot_dir.exists():
                snapshots = list(snapshot_dir.glob("*"))
                if snapshots:
                    model_target = str(snapshots[0])
        # Make room first: a chat or music engine may be holding the GPU.
        try:
            from ai import runtimes
            runtimes.free_gpu(keep="whisper")
        except Exception:
            pass

        try:
            return WhisperModel(
                model_target,
                device=self.device,
                compute_type=compute_type,
                download_root=str(models_dir),
                local_files_only=Path(model_target).exists()
            )
        except Exception:
            # A CPU model error has no second device to fall back to.
            if self.device != "cuda":
                raise
            self.device = "cpu"
            return WhisperModel(
                model_target,
                device="cpu",
                compute_type="int8",
                download_root=str(models_dir),
                local_files_only=Path(model_target).exists()
            )

    def transcribe(
        self,
        video_path: str | Path,
        cache_dir: str | Path,
        language: Optional[str] = "fa",
        pacing: str = "rapid",
        auto_emoji: bool = True,
        hotwords: Optional[str] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        """Run complete transcription pipeline: extraction -> transcribe -> segment -> waveform."""
        video_path = Path(video_path).resolve()
        cache_dir = Path(cache_dir).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)

        wav_path = audio_cache_path(video_path, cache_dir)
        reused_audio = cached_audio_is_valid(wav_path, video_path)

        if progress_callback:
            progress_callback({
                "stage": "analyzing_waveform" if reused_audio else "extracting_audio",
                "percent": 10.0,
            })

        # Re-extraction is pure waste when the same clip was already decoded.
        if not reused_audio:
            extract_audio_wav(video_path, wav_path)

        if progress_callback:
            progress_callback({"stage": "analyzing_waveform", "percent": 25.0})

        waveform = extract_waveform_peaks(wav_path)

        if progress_callback:
            progress_callback({"stage": "transcribing", "percent": 40.0})

        t0 = time.time()
        model = self._get_model()

        lang_arg = None if (not language or language == "auto") else language
        decode_options: Dict[str, Any] = dict(
            language=lang_arg,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=250),
            beam_size=5,
            # Whisper repeats its previous output; on long/quiet footage that
            # produces decoder loops ("که که که ...") and credit hallucinations.
            condition_on_previous_text=False,
            hallucination_silence_threshold=2.0,
            # Temperature-fallback ladder: retry a window at higher randomness
            # only when the greedy pass looks degenerate (too repetitive / low
            # prob), which rescues garbled spans instead of emitting loops.
            temperature=[0.0, 0.2, 0.4, 0.6],
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
        )
        hotwords = hotwords or os.environ.get("SUBTITLE_HOTWORDS") or None
        if initial_prompt:
            # A caller that knows the topic passes the words the speaker is likely to say;
            # Whisper then spells them the way the prompt does instead of guessing.
            decode_options["initial_prompt"] = initial_prompt.strip()
        elif hotwords:
            decode_options["hotwords"] = hotwords.strip()
        elif lang_arg == "fa":
            # Seed Persian decoding with a clean-script prompt so the model
            # prefers correct Persian orthography over Arabic look-alikes and
            # Finglish. faster-whisper ignores hotwords when a prompt is set, so
            # only apply this when the user hasn't supplied hotwords.
            decode_options["initial_prompt"] = (
                "این یک زیرنویس فارسی روان و بدون غلط املایی است."
            )

        total_duration = 0.0
        raw_words: List[WordData] = []
        w_idx = 1
        # One CUDA decode at a time so two requests cannot corrupt each other.
        with VideoTranscriber._DECODE_LOCK:
            segments, info = model.transcribe(str(wav_path), **decode_options)
            total_duration = float(info.duration or 0.0)
            for seg in segments:
                if seg.words:
                    for w in seg.words:
                        clean = w.word.strip()
                        if clean:
                            raw_words.append(WordData(
                                id=f"raw_w{w_idx}",
                                text=clean,
                                start=round(float(w.start), 3),
                                end=round(float(w.end), 3),
                                confidence=round(float(w.probability), 2)
                            ))
                            w_idx += 1
                if progress_callback and total_duration > 0:
                    # Live progress: 40% -> 85% while the decoder streams words.
                    pct = 40.0 + min(45.0, (float(seg.end or 0.0) / total_duration) * 45.0)
                    progress_callback({
                        "stage": "transcribing",
                        "percent": round(pct, 1),
                        "words": len(raw_words),
                    })

        elapsed = time.time() - t0

        if progress_callback:
            progress_callback({"stage": "segmenting", "percent": 85.0})

        raw_words = align_words_to_sound(raw_words, wav_path)

        captions = segment_words_into_captions(raw_words, mode=pacing, auto_emoji=auto_emoji)

        # Cleanup intermediate wav if preferred, or keep in cache
        res = TranscriptionResult(
            language=info.language or "fa",
            duration=round(info.duration, 2),
            processing_time=round(elapsed, 2),
            captions=captions,
            waveform=waveform
        )

        if progress_callback:
            progress_callback({"stage": "segmenting", "percent": 95.0})

        return res
