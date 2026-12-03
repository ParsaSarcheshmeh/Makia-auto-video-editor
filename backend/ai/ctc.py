"""Persian speech to text with Shenava-Koochik, a FastConformer CTC model run by sherpa-onnx on the CPU.

    words, seconds = ctc.recognise(Path("lesson.wav"))      # 16 kHz mono
    # [{"text": "غذاهای", "start": 0.88, "end": 1.36}, ...]

Why it is the default for Persian: measured on 344 real-world clips with human transcripts (PSRB) it got 9.8 % of the
characters wrong where Whisper large-v3-turbo got 18.9 %, and on the user's own lessons 3.0 % against 7.4 %. Whisper's usual
Persian mistake is a same-sounding spelling («قضا» for «غذا», «حازمه» for «هاضمه»); this model was trained on Persian only
and mostly spells them right. It also keeps the spoken forms the speaker used and runs about 80x faster than real time
without touching the graphics card, so the chat model never has to be unloaded to make room for it.

How it works, and what a caller must know:

* The model reads pieces of at most `MAX_PIECE` seconds, so the recording is first cut where the voice pauses (Silero VAD,
  the same one Whisper uses here). Each piece is decoded on its own; times are moved back to the recording's clock.
* CTC gives one time per token: the frame (80 ms steps) where the token was emitted. A token that starts with a space
  starts a new word. Measured against where the voice starts after 132 pauses, the emission comes 0.56 s late in the
  middle and anywhere from 0.42 to 0.75 s for half of them: fine for cutting captions, too loose for lighting up one word
  at a time. So the times are not used when something better is there:
* **Whisper keeps the clock.** When Whisper large-v3-turbo is installed it hears the recording too (`second_opinion`),
  the two transcripts are aligned word by word, and every word both wrote takes Whisper's start and end (`retime`).
  Words only Koochik wrote are spread over the gap between their neighbours. On two lessons 9 of 10 words were matched.
  Without Whisper, Koochik's own times are used, moved `EMIT_DELAY` earlier.
  `transcriber.align_words_to_sound` then pulls both ends of every word in to the voice, as it does for Whisper.
* There are no probabilities, so every word gets the same `CONFIDENCE`. Which words to doubt is found by comparing with
  the other listeners (auto/transcript.py), not by the recogniser's own opinion.
* It writes almost no punctuation and no half-spaces («می شه»). `join_affixes` joins the common ones before captions are
  cut, the rules pass (text_normalizer) restores the rest, and punctuation is copied from Whisper where both heard the
  same word (`copy_punctuation`).
* It is Persian only. `run()` in ai/transcribe.py keeps Whisper for every other language.
"""
from __future__ import annotations

import difflib
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from . import catalog

MODEL_ID = "shenava-koochik"
RATE = 16000
MAX_PIECE = 20.0            # seconds per decode: the length the model was trained on
PAD = 0.1                   # seconds of sound kept around a piece so its first and last letters are not clipped
TAIL = 0.24                 # how long the last token of a word is taken to last when nothing follows it
EMIT_DELAY = 0.5            # seconds a token is emitted after its sound begins (measured median 0.56; early is worse than late)
SECOND = "whisper-large-v3-turbo"       # the Whisper that keeps the clock and gives the second opinion
MARKS = ".،,؛:!؟?…"
ZWNJ = "\u200c"
CONFIDENCE = 0.9
THREADS = 8

Progress = Optional[Callable[[float], None]]

_recognizer: Any = None
_lock = threading.Lock()


def entry() -> Optional[Dict[str, Any]]:
    """The catalog entry when the model's files are on disk, else None."""
    e = catalog.get(MODEL_ID)
    return e if e and catalog.is_installed(e) else None


def usable() -> bool:
    """Installed AND the sherpa-onnx package can be imported (a missing package must not take Persian transcription down)."""
    import importlib.util

    return entry() is not None and importlib.util.find_spec("sherpa_onnx") is not None


def _load() -> Any:
    """The recogniser, created once (about a second) and kept: it holds 460 MB of ordinary memory, no video memory."""
    global _recognizer
    with _lock:
        if _recognizer is None:
            import sherpa_onnx

            e = entry()
            if not e:
                raise RuntimeError("Shenava-Koochik is not installed. Download it in AI Models.")
            files = catalog.paths(e)
            _recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(model=str(files["model"]), tokens=str(files["tokens"]), num_threads=THREADS)
        return _recognizer


def pieces(audio: np.ndarray) -> List[Tuple[int, int]]:
    """Sample ranges of speech, each at most MAX_PIECE seconds, cut at pauses. Silence between them is never decoded."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=250, max_speech_duration_s=MAX_PIECE))
    pad = int(PAD * RATE)
    return [(max(0, s["start"] - pad), min(len(audio), s["end"] + pad)) for s in spans]


def words_from_tokens(tokens: List[str], times: List[float], offset: float, piece_end: float) -> List[Dict[str, Any]]:
    """Tokens with their emission times -> words with a start and an end, in the recording's clock.

    `offset` is where the piece starts in the recording and `piece_end` where it ends. A token beginning with a space
    opens a new word; the first token of a piece does too, whatever it looks like.
    """
    groups: List[Tuple[str, float, float]] = []            # text, time of first token, time of last token
    for tok, t in zip(tokens, times):
        opens = tok.startswith((" ", "▁")) or not groups
        text = tok.strip(" ▁")
        if not text:
            continue
        if opens:
            groups.append((text, float(t), float(t)))
        else:
            head, first, _ = groups[-1]
            groups[-1] = (head + text, first, float(t))
    out: List[Dict[str, Any]] = []
    for k, (text, first, last) in enumerate(groups):
        limit = groups[k + 1][1] if k + 1 < len(groups) else piece_end - offset
        end = max(first + 0.04, min(limit, last + TAIL))
        out.append({"text": text, "start": round(max(0.0, offset + first - EMIT_DELAY), 3), "end": round(max(0.04, offset + end - EMIT_DELAY), 3)})
    return out


_PREFIXES = {"می", "نمی"}
_SUFFIXES = {"ها", "های", "هایی", "تر", "ترین"}


def join_affixes(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """«می شه» -> «می‌شه», «اون ها» -> «اون‌ها»: the model writes these as two words, Persian writes them as one.

    Done here, on the words, and not left to the rules pass on the finished captions: a caption can end between the two
    halves («... ایجاد می» / «شه ...»), and once it has, nothing joins them again. The joined word spans both.
    """
    out: List[Dict[str, Any]] = []
    k = 0
    while k < len(words):
        w = dict(words[k])
        if w["text"] in _PREFIXES and k + 1 < len(words) and words[k + 1]["text"] not in _PREFIXES | _SUFFIXES:
            nxt = words[k + 1]
            w = {"text": w["text"] + ZWNJ + nxt["text"], "start": w["start"], "end": nxt["end"]}
            k += 1
        elif w["text"].rstrip(MARKS) in _SUFFIXES and out and not out[-1]["text"].endswith(tuple(MARKS)):
            out[-1] = {"text": out[-1]["text"] + ZWNJ + w["text"], "start": out[-1]["start"], "end": w["end"]}
            k += 1
            continue
        out.append(w)
        k += 1
    return out


def _key(token: str) -> str:
    """A word as two listeners would both write it: no marks, no half-space, look-alike letters folded, «ند» endings spoken."""
    t = re.sub(r"[.,،؛:!؟?«»\"'()\[\]…\-–—\s]", "", token.replace(ZWNJ, ""))
    t = t.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "ه").lower()
    return t[:-2] + "ن" if len(t) > 4 and t.endswith("ند") else t


def second_opinion(wav: Path, prompt: Optional[str] = None) -> List[Dict[str, Any]]:
    """What Whisper large-v3-turbo hears in the same recording: `[{"text", "start", "end"}]`, marks kept on the words.

    `prompt` is text Whisper should expect (said.py gives it the sentence the user wrote, so a word they added is
    written the way they wrote it). Empty when that build is not installed or cannot run: the second opinion is an
    improvement, never a requirement.
    """
    e = catalog.get(SECOND)
    if not e or not catalog.is_installed(e):
        return []
    try:
        from transcriber import VideoTranscriber

        model = VideoTranscriber(model_size=e["whisper_size"], device="cuda")._get_model()
        with VideoTranscriber._DECODE_LOCK:
            segments, _ = model.transcribe(str(wav), language="fa", word_timestamps=True, vad_filter=True,
                                           vad_parameters=dict(min_silence_duration_ms=250), beam_size=5, condition_on_previous_text=False,
                                           hallucination_silence_threshold=2.0, temperature=[0.0, 0.2, 0.4, 0.6], compression_ratio_threshold=2.4,
                                           no_speech_threshold=0.6, initial_prompt=prompt or "این یک زیرنویس فارسی روان و بدون غلط املایی است.")
            return [{"text": w.word.strip(), "start": float(w.start), "end": float(w.end)} for seg in segments for w in (seg.words or []) if w.word.strip()]
    except Exception:
        return []


def retime(words: List[Dict[str, Any]], other: List[Dict[str, Any]]) -> int:
    """Give `words` the clock of `other` (the same speech heard by Whisper); returns how many words were matched.

    The two word lists are aligned on `_key`. A word both wrote takes the other's start and end. A run of words only
    this list has is spread, by letter count, over the time the other listener gave to whatever it wrote there instead;
    when the other wrote nothing there, the run keeps its own times, squeezed between its matched neighbours. Order is
    then enforced: no word starts before the one in front of it or ends after the next one starts.
    """
    if not words or not other:
        return 0
    sm = difflib.SequenceMatcher(None, [_key(w["text"]) for w in words], [_key(w["text"]) for w in other], autojunk=False)
    matched = 0
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "equal":
            for k in range(a2 - a1):
                words[a1 + k]["start"], words[a1 + k]["end"] = other[b1 + k]["start"], other[b1 + k]["end"]
            matched += a2 - a1
        elif op == "replace":
            lo, hi = other[b1]["start"], other[b2 - 1]["end"]
            sizes = [max(1, len(_key(w["text"]))) for w in words[a1:a2]]
            at = lo
            for w, size in zip(words[a1:a2], sizes):
                w["start"], at = at, at + (hi - lo) * size / sum(sizes)
                w["end"] = at
        elif op == "delete":
            lo = other[b1 - 1]["end"] if b1 > 0 else 0.0
            hi = other[b1]["start"] if b1 < len(other) else float("inf")
            for w in words[a1:a2]:
                w["start"] = min(max(w["start"], lo), max(lo, hi - 0.04))
                w["end"] = min(max(w["end"], w["start"] + 0.04), max(w["start"] + 0.04, hi))
    for k, w in enumerate(words):
        if k and w["start"] < words[k - 1]["start"] + 0.02:
            w["start"] = words[k - 1]["start"] + 0.02
        w["end"] = max(w["end"], w["start"] + 0.04)
    for k in range(len(words) - 1):
        words[k]["end"] = max(words[k]["start"] + 0.02, min(words[k]["end"], words[k + 1]["start"]))
    for w in words:
        w["start"], w["end"] = round(w["start"], 3), round(w["end"], 3)
    return matched


def copy_punctuation(words: List[Dict[str, Any]], other: List[Dict[str, Any]]) -> int:
    """Give `words` the sentence punctuation the other listener wrote; returns how many marks were copied.

    A mark is copied only onto a word both listeners heard the same way, and only when that word has no mark of its
    own, so a disagreement never moves a comma to the wrong place. A full stop is not copied onto a word that runs
    straight into the next one (under 0.15 s apart): Whisper closes its 30-second windows with a full stop whether or
    not the speaker stopped.
    """
    marks = [m.group(0)[-1] if (m := re.search(rf"[{re.escape(MARKS)}]+$", w["text"])) else "" for w in other]
    sm = difflib.SequenceMatcher(None, [_key(w["text"]) for w in words], [_key(w["text"]) for w in other], autojunk=False)
    copied = 0
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            word, mark = words[a + k], marks[b + k]
            if not mark or not _key(word["text"]) or word["text"][-1:] in MARKS:
                continue
            flowing = a + k + 1 < len(words) and words[a + k + 1]["start"] - word["end"] < 0.15
            if mark in ".!…" and flowing:
                continue
            word["text"] += "،" if mark == "," else mark
            copied += 1
    return copied


def recognise(wav: Path, progress: Progress = None) -> Tuple[List[Dict[str, Any]], float]:
    """Every word of a 16 kHz mono recording with its times, and the recording's length in seconds."""
    audio, rate = sf.read(str(wav), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if rate != RATE:
        raise ValueError(f"speech recognition needs {RATE} Hz sound, got {rate}")
    rec = _load()
    spans = pieces(audio)
    words: List[Dict[str, Any]] = []
    for n, (a, b) in enumerate(spans):
        stream = rec.create_stream()
        stream.accept_waveform(RATE, audio[a:b])
        with _lock:                                   # one decode at a time: it already uses every core
            rec.decode_stream(stream)
        res = stream.result
        words += join_affixes(words_from_tokens(list(res.tokens), list(res.timestamps), a / RATE, b / RATE))
        if progress:
            progress((n + 1) / len(spans))
    return words, len(audio) / RATE


def transcribe(video: Path, cache: Path, *, pacing: str, auto_emoji: bool, progress: Optional[Callable[[Dict[str, Any]], None]] = None):
    """The same steps as `VideoTranscriber.transcribe` with this model doing the listening and Whisper keeping the clock.

    Returns `(TranscriptionResult, info)`. `info` is `{"second": model id or "", "second_text": what it heard,
    "retimed": share of words that took its times, "taught": words added because the user taught them (said.py)}`, so a caller that wants a second opinion does not listen twice.
    """
    from transcriber import (TranscriptionResult, WordData, align_words_to_sound, audio_cache_path, cached_audio_is_valid,
                             extract_audio_wav, extract_waveform_peaks, segment_words_into_captions)

    say = lambda **data: progress and progress(data)
    video, cache = Path(video).resolve(), Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    wav = audio_cache_path(video, cache)
    reused = cached_audio_is_valid(wav, video)
    say(stage="analyzing_waveform" if reused else "extracting_audio", percent=10.0)
    if not reused:
        extract_audio_wav(video, wav)
    say(stage="analyzing_waveform", percent=25.0)
    waveform = extract_waveform_peaks(wav)
    say(stage="transcribing", percent=40.0)
    started = time.time()
    found, duration = recognise(wav, progress=lambda f: say(stage="transcribing", percent=round(40.0 + 25.0 * f, 1)))
    say(stage="transcribing", percent=66.0, words=len(found))
    other = second_opinion(wav) if found else []
    matched = retime(found, other)
    try:
        import said

        found, taught = said.fill_from(found, other)        # words the user has taught that this model drops and Whisper hears
    except Exception:
        taught = 0
    copy_punctuation(found, other)
    info = {"second": SECOND if other else "", "second_text": " ".join(w["text"] for w in other), "retimed": round(matched / max(1, len(found)), 2), "taught": taught}
    raw = [WordData(id=f"raw_w{i + 1}", text=w["text"], start=w["start"], end=w["end"], confidence=CONFIDENCE) for i, w in enumerate(found)]
    elapsed = time.time() - started
    say(stage="segmenting", percent=85.0)
    raw = align_words_to_sound(raw, wav)
    result = TranscriptionResult(language="fa", duration=round(duration, 2), processing_time=round(elapsed, 2),
                                 captions=segment_words_into_captions(raw, mode=pacing, auto_emoji=auto_emoji), waveform=waveform)
    say(stage="segmenting", percent=95.0)
    return result, info
