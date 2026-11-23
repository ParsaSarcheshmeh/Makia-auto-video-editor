"""Which language a video or recording is spoken in, guessed on the processor (no video memory at all).

Why it exists
-------------
Everything downstream depends on the spoken language: Persian goes to the Shenava-Koochik recogniser (about half the
mistakes of Whisper on Persian lessons), prompts keep or drop their Persian examples (`auto/lang.py`), proofreading and
highlights speak to the model in that language. The page used to take it from the browser's own language, so a Persian
lesson opened in an English browser was handled as English. Listening is the only reliable source, so this module listens.

How it works
------------
Whisper small (int8 CTranslate2, about 250 MB of ordinary memory) runs on the processor and answers "which language is this
30 s of sound?" in about 0.6 s. A video is heard at up to three places spread through it (start, a third in, two thirds in),
with silence and music cut away first (Silero VAD inside faster-whisper), so a music intro or a quiet opening does not decide
the answer. Results are kept per file (path, size, modified time), so opening the same video again costs nothing.

    guess_file(Path("lesson.mp4"))   -> Guess(language="fa", probability=0.98, ranked={"fa": 0.98, "ar": 0.01, ...})
    guess_file(Path("silent.mp4"))   -> None    (no sound, no model, or nothing that sounds like speech)

The model is the faster-whisper "small" build already cached under models/ (the studio's built-in Whisper). Nothing is
downloaded here: a guess must never start a 480 MB download behind the person's back. When it is missing, every guess is
None and callers keep the language they had.
"""
from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000                 # Whisper listens at 16 kHz mono
WINDOW = 30.0                # seconds Whisper judges at once
SPOTS = 3                    # places heard in a long video

_model: Any = None           # the loaded Whisper model; False once it failed to load (not retried every call)
_lock = threading.Lock()     # one guess at a time: the model is not re-entrant
_known: Dict[Tuple[str, int, int, int, bool], Optional["Guess"]] = {}


@dataclass
class Guess:
    language: str                                  # Whisper's code, e.g. "fa", "en"
    probability: float                             # 0..1 for that language
    ranked: Dict[str, float] = field(default_factory=dict)   # every language Whisper scored, best first

    def to_dict(self) -> Dict[str, Any]:
        top = dict(list(self.ranked.items())[:5])
        return {"language": self.language, "probability": round(self.probability, 3), "ranked": {k: round(v, 3) for k, v in top.items()}}


def _snapshot() -> Optional[Path]:
    """The cached Whisper small folder, or None when it was never downloaded."""
    snaps = ROOT / "models" / "models--Systran--faster-whisper-small" / "snapshots"
    found = [d for d in snaps.glob("*") if (d / "model.bin").is_file()] if snaps.is_dir() else []
    return found[0] if found else None


def available() -> bool:
    """True when a guess can be made at all (faster-whisper importable, model on disk, and it did not fail to load)."""
    if _model is False or _snapshot() is None:
        return False
    try:
        import faster_whisper  # noqa: F401
    except Exception:  # noqa: BLE001 - optional
        return False
    return True


def _load() -> Any:
    """The model, loaded once (call with `_lock` held). None when it cannot be loaded."""
    global _model
    if _model is None:
        snap = _snapshot()
        try:
            from faster_whisper import WhisperModel
            _model = WhisperModel(str(snap), device="cpu", compute_type="int8", cpu_threads=4) if snap else False
        except Exception:  # noqa: BLE001 - a missing helper must not break the caller
            _model = False
    return _model or None


def guess_audio(audio: np.ndarray, segments: int = 1, vad: bool = False) -> Optional[Guess]:
    """The language of 16 kHz mono float32 `audio`. `segments` 30 s pieces are judged (the most common answer wins); `vad`
    first removes everything that is not speech. None when there is too little to judge or no model."""
    if audio is None or len(audio) < RATE // 10:     # under a tenth of a second: nothing to judge
        return None
    audio = audio.astype(np.float32, copy=False)
    with _lock:
        model = _load()
        if model is None:
            return None
        try:
            if vad:
                # The speech is cut out here rather than by detect_language(vad_filter=True): when no speech is left that
                # one still answers (English 0.34 for silence, noise and music alike), and an answer about nothing is
                # worse than none.
                from faster_whisper.vad import get_speech_timestamps
                spans = get_speech_timestamps(audio)
                if sum(s["end"] - s["start"] for s in spans) < RATE // 2:     # under half a second of speech
                    return None
                audio = np.concatenate([audio[s["start"]:s["end"]] for s in spans])
            best, prob, ranked = model.detect_language(audio, language_detection_segments=max(1, segments))
        except Exception:  # noqa: BLE001 - e.g. VAD found no speech at all
            return None
    return Guess(str(best), float(prob), {str(k): float(v) for k, v in ranked})


def _duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True, timeout=30)
    try:
        return max(0.0, float(out.stdout.strip() or 0.0))
    except ValueError:
        return 0.0


def read_sound(path: Path, start: float, seconds: float) -> np.ndarray:
    """`seconds` of sound from `start`, as 16 kHz mono float32 (empty when the file has no sound there)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.2f}", "-t", f"{seconds:.2f}", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=120)
    if out.returncode != 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(out.stdout, dtype=np.float32)


def starts(duration: float, spots: int = SPOTS) -> List[float]:
    """Where to listen in a file of `duration` seconds: the start, then evenly further in, never past the end.
    starts(20) -> [0.0]; starts(300) -> [0.0, 100.0, 200.0]."""
    if duration <= WINDOW * 1.5 or spots <= 1:
        return [0.0]
    return [round(min(i * duration / spots, duration - WINDOW), 2) for i in range(spots)]


def guess_file(path: Path, spots: int = SPOTS, vad: bool = True) -> Optional[Guess]:
    """The language spoken in a video or sound file, heard at up to `spots` places. Kept per file version and settings."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path.resolve()), st.st_size, int(st.st_mtime), spots, vad)
    if key in _known:
        return _known[key]
    if not available():
        return None                                  # not remembered: the model may be installed later
    pieces = [read_sound(path, s, WINDOW) for s in starts(_duration(path), spots)]
    pieces = [p for p in pieces if len(p) >= RATE]
    guess = guess_audio(np.concatenate(pieces), segments=len(pieces), vad=vad) if pieces else None
    _known[key] = guess
    return guess


def transcribe(audio: np.ndarray, language: Optional[str] = None) -> str:
    """The words in 16 kHz mono float32 `audio`, written by the same Whisper small on the processor (no video memory).

    For short voice messages when the graphics card is busy with something else: quick (a few seconds for 30 s of speech)
    but with clearly more mistakes than the big recognisers. `language` is a code such as "fa"; None lets Whisper decide.
    Empty when there is no model or nothing was said."""
    if audio is None or len(audio) < RATE // 10:
        return ""
    with _lock:
        model = _load()
        if model is None:
            return ""
        try:
            segments, _ = model.transcribe(audio.astype(np.float32, copy=False), language=language or None, vad_filter=True,
                                           beam_size=5, condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments).strip()
        except Exception:  # noqa: BLE001 - a failed transcription is an empty one; callers decide what to show
            return ""
