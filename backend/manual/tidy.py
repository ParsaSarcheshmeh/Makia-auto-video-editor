# -*- coding: utf-8 -*-
"""
tidy.py — find the parts of a talking video that make it drag, so they can be cut out.

Two things are looked for:

DEAD AIR: stretches where nobody is talking and nothing is heard. The sound is cut into 20 ms pieces and each is judged two
ways: is it quiet (far below the level the speaker talks at), and does a speech detector (the Silero model that ships with
faster-whisper) say it is not speech? A piece that fails either test is dead; a run of dead pieces that lasts at least
`min_gap` seconds is dead air. A little breathing room is left on both sides so the cut does not sound abrupt: of every
dead stretch only the middle is proposed, so `keep` seconds of the pause remain.

HICCUPS: the speaker starts a phrase, stumbles, stops for a moment and says it again properly, then goes on. The first
attempt is the hiccup and is what gets cut. The transcript's words (with their times) are scanned: at each word, look a few
words ahead for a place where the same words start again after a pause. The first attempt must be a repeat of what follows
(or its start, when the speaker broke off in the middle of a word), allowing the one word that was said wrong the first time.
Rules that keep ordinary speech safe:
  * one word repeated is only a hiccup when the first copy is a broken-off beginning of the second, or after a clear pause;
  * two words must repeat exactly (or end with a broken-off word);
  * a longer phrase may differ in one word, and only if that word sounds alike or is the last one;
  * repeating without any pause counts only for phrases of three words or more.
Filler sounds (um, «اوم») can be added to the list as well.

Everything here is plain code on numbers and text, so it can be tested on its own (backend/test_tidy.py).
"""
from __future__ import annotations

import difflib
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import learn
from . import acoustics as ac

RATE = 16000
STEP = 0.02
MIN_CUT = 0.12          # a cut shorter than this is not worth making (a jump is audible, the saving is not)
TAIL_GUARD = 0.10       # extra room kept after the last sound of a word (it fades out slowly) ...
ONSET_GUARD = 0.08      # ... and before the first sound of the next (a word starts suddenly)
# Sounds a speaker makes while thinking. Whisper writes them in many ways, so they are recognised by their shape, not from a list:
# «ام» «امم» «اوم» «اممم» «ااا» «آ» «اه» «هوم» «ممم» (not «هم» or «اهم», which are real words), and um / uh / erm / hmm.
_FILLER_SHAPES = re.compile(
    r"^(?:[اآ]{1,5}|[اآ]م+|[اآ]و+م+|م{3,}|هو+م+|[اآ]ه+|ا{1,3}ی{2,}|ه{2,}م*|u+h+m*|u+m+|u+h+|h+m{2,}|h+u+m+|m{3,}|e+r+m*|e+h+|e+m+|a+h+|uh+u+)$"
)


def is_filler_word(text: str) -> bool:
    """Whether a transcribed word is only a thinking sound («امممم», «اوم», um, hmm), judged by the letters' shape."""
    k = learn.key(text)
    return bool(k) and bool(_FILLER_SHAPES.match(k))


# ───────────────────────── dead air ─────────────────────────
def _decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True, timeout=600).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _runs(mask: np.ndarray, min_len: float) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    start: Optional[int] = None
    for i, flag in enumerate(list(mask) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if (i - start) * STEP >= min_len:
                out.append((round(start * STEP, 3), round(i * STEP, 3)))
            start = None
    return out


def _levels(audio: np.ndarray) -> Tuple[np.ndarray, int]:
    """The loudness (dB) of every 20 ms piece, and how many pieces there are."""
    hop = int(RATE * STEP)
    n = len(audio) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32), 0
    frames = audio[: n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12) + 1e-9), n


def quiet_mask(audio: np.ndarray) -> np.ndarray:
    """True for every 20 ms piece that is quiet: far below the level the speaker talks at, and (in a noisy room) near the room's floor.
    This is the loudness test alone, so a held sound like "mmm" (loud, but not what a speech detector calls speech) is not quiet."""
    db, n = _levels(audio)
    if n == 0:
        return np.zeros(0, dtype=bool)
    level = float(np.percentile(db, 90))
    floor = float(np.percentile(db, 8))
    # Far below the speaker's level, but in a noisy room also above the room's own floor, so steady noise still counts as quiet.
    return db < max(max(-60.0, min(-32.0, level - 27.0)), min(floor + 9.0, level - 18.0))


def dead_mask(audio: np.ndarray) -> np.ndarray:
    """True for every 20 ms piece that is dead: quiet, or not speech."""
    hop = int(RATE * STEP)
    n = len(audio) // hop
    if n == 0:
        return np.zeros(0, dtype=bool)
    quiet = quiet_mask(audio)
    not_speech = np.zeros(n, dtype=bool)
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        spans = get_speech_timestamps(audio, VadOptions(threshold=0.45, min_speech_duration_ms=120, min_silence_duration_ms=250, speech_pad_ms=70))
        speech = np.zeros(n, dtype=bool)
        for s in spans:
            speech[int(s["start"] / RATE / STEP): int(np.ceil(s["end"] / RATE / STEP))] = True
        not_speech = ~speech
    except Exception:
        pass  # without the detector the loudness test alone decides
    dead = quiet | not_speech
    # A short loud blip (a click, a breath) inside dead air does not make it alive.
    blip = int(0.12 / STEP)
    i = 0
    while i < n:
        if not dead[i]:
            j = i
            while j < n and not dead[j]:
                j += 1
            if 0 < i and j < n and j - i <= blip and quiet[i:j].mean() > 0.35:
                dead[i:j] = True
            i = j
        else:
            i += 1
    return dead


def propose_cuts(dead: np.ndarray, duration: float, min_gap: float = 0.7, keep: float = 0.3, keep_for: Optional[Callable[[float, float], float]] = None) -> List[Dict[str, Any]]:
    """The cuts that remove dead air, leaving about `keep` seconds of each pause (the start and end of the file are trimmed to 0.15 s).

    `keep_for(start, end)` may choose the breath to leave for each pause from what is said around it (a sentence end gets a longer
    one than the middle of a phrase); without it `keep` is used everywhere. The dead stretch already includes the speech detector's
    own padding around words, so only a small guard is added on top: what remains is `keep` plus about 0.1 s.
    """
    cuts: List[Dict[str, Any]] = []
    for a, b in _runs(dead, min_gap):
        at_start, at_end = a <= STEP, b >= duration - 2 * STEP
        k = keep_for(a, b) if keep_for else keep
        # A word's last sound fades out slowly, a new word starts suddenly: guard the tail of the speech more than the start of the next.
        lo = a if at_start else a + k / 2 + TAIL_GUARD
        hi = b if at_end else b - k / 2 - ONSET_GUARD
        if at_start and not at_end:
            hi = max(lo, b - 0.15)
        if at_end and not at_start:
            lo = min(hi, a + 0.15 + TAIL_GUARD)
        if hi - lo >= MIN_CUT:
            cuts.append({"start": round(lo, 2), "end": round(hi, 2), "kind": "start" if at_start else "end" if at_end else "pause", "gap": [a, b]})
    return cuts


def dead_air(path: Path, min_gap: float = 0.7, keep: float = 0.3) -> Dict[str, Any]:
    """Dead-air cuts for a media file, in seconds of that file."""
    audio = _decode(path)
    if len(audio) < RATE // 2:
        return {"cuts": [], "seconds": 0.0, "duration": 0.0, "has_audio": False}
    dead = dead_mask(audio)
    duration = len(audio) / RATE
    cuts = propose_cuts(dead, duration, min_gap=max(0.3, min(5.0, min_gap)), keep=max(0.0, min(1.5, keep)))
    return {"cuts": cuts, "seconds": round(sum(c["end"] - c["start"] for c in cuts), 2), "duration": round(duration, 2), "has_audio": True}


# ───────────────────────── hiccups ─────────────────────────
def _sim(a: str, b: str) -> float:
    """How much two folded words look alike (1 = the same). A broken-off beginning of the other word counts 0.85."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < len(b) and b.startswith(a):
        return 0.85
    if len(b) < len(a) and a.startswith(b):
        return 0.85
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def _is_fragment(a: str, b: str) -> bool:
    return 0 < len(a) < len(b) and b.startswith(a)


def find_hiccups(words: List[Dict[str, Any]], max_words: int = 10, max_seconds: float = 6.0, max_pause: float = 2.5, fillers: bool = True) -> List[Dict[str, Any]]:
    """Hiccups in a list of words ({text, start, end, id?}, in time order). Each is {"start", "end"} (the stretch to cut), the words
    it removes and the words that repeat them, a confidence ("high" / "medium") and a kind ("restart" / "stutter" / "filler")."""
    n = len(words)
    toks = [learn.key(str(w.get("text") or "")) for w in words]
    start = [float(w.get("start") or 0.0) for w in words]
    end = [float(w.get("end") or 0.0) for w in words]
    out: List[Dict[str, Any]] = []
    i = 0
    while i < n:
        found: Optional[Dict[str, Any]] = None
        for m in range(min(max_words, n - i - 1), 0, -1):
            j = i + m
            if end[j - 1] - start[i] > max_seconds:
                continue
            pause = start[j] - end[j - 1]
            if pause > max_pause or pause < -0.05:
                continue
            ok, exact, fragment = _repeats(toks, i, j, m, n, pause)
            if ok:
                found = {"i": i, "j": j, "m": m, "pause": pause, "exact": exact, "fragment": fragment}
                break
        if found:
            i0, j0, m = found["i"], found["j"], found["m"]
            lo = max(start[i0] - 0.03, (end[i0 - 1] + 0.03) if i0 > 0 else 0.0)
            hi = max(lo + 0.05, start[j0] - 0.04)
            strong = found["fragment"] or (found["exact"] and m >= 2 and found["pause"] >= 0.25) or (found["exact"] and m >= 3)
            out.append({
                "start": round(lo, 3), "end": round(hi, 3), "kind": "stutter" if m == 1 else "restart", "confidence": "high" if strong else "medium",
                "removed": " ".join(str(w.get("text") or "") for w in words[i0:j0]), "kept": " ".join(str(w.get("text") or "") for w in words[j0:j0 + m]),
                "pause": round(found["pause"], 2), "ids": [w.get("id") for w in words[i0:j0]],
            })
            i = j0
            continue
        if fillers and is_filler_word(str(words[i].get("text") or "")) and end[i] - start[i] < 2.5:
            lo = max(start[i] - 0.03, (end[i - 1] + 0.02) if i > 0 else 0.0)
            hi = min(end[i] + 0.04, (start[i + 1] - 0.02) if i + 1 < n else end[i] + 0.04)
            if hi - lo >= 0.1:
                out.append({"start": round(lo, 3), "end": round(hi, 3), "kind": "filler", "confidence": "high", "removed": str(words[i].get("text") or ""), "kept": "", "pause": 0.0, "ids": [words[i].get("id")]})
        i += 1
    return out


def _repeats(toks: List[str], i: int, j: int, m: int, n: int, pause: float) -> Tuple[bool, bool, bool]:
    """Whether words[i:j] (m words) are a first, flawed attempt at what starts at j. Returns (yes, exact copy, broken off)."""
    if not toks[i] or any(not t for t in toks[i:j]):
        return False, False, False
    span = min(m, n - j)
    sims = [_sim(toks[i + k], toks[j + k]) for k in range(span)]
    if span < m:
        sims += [0.0] * (m - span)
    if sims[0] < 0.8 or (m >= 2 and sims[0] < 1.0):
        return False, False, False
    last_fragment = _is_fragment(toks[j - 1], toks[j + m - 1]) if j + m - 1 < n else False
    exact = all(s == 1.0 for s in sims)
    if m == 1:
        # one word said twice: only a hiccup when it broke off, or after a clear pause
        if _is_fragment(toks[i], toks[j]):
            return True, False, True
        # "ب ب بعدش": a short beginning said twice before the word it begins
        if sims[0] == 1.0 and len(toks[i]) <= 2 and j + 1 < n and _is_fragment(toks[j], toks[j + 1]):
            return True, False, True
        return (sims[0] == 1.0 and pause >= 0.3 and len(toks[i]) >= 2), True, False
    good = [s >= 0.8 for s in sims]
    if exact or (all(s == 1.0 for s in sims[:-1]) and last_fragment):
        if pause < 0.1 and m < 3 and not last_fragment:
            return False, False, False
        if exact and m == 2 and pause < 0.18 and not last_fragment:
            return False, False, False
        return True, exact, last_fragment
    if m == 2:
        return False, False, False
    # A longer phrase: line the first attempt up against what follows (the second try may add or swap a word).
    first = toks[i:j]
    later = []
    for t in toks[j:j + m + 2]:
        same = next((x for x in first if _sim(x, t) >= 0.8), None)
        later.append(same if same is not None else t)
    if not later or first[0] != later[0]:
        return False, False, False
    matched = sum(block.size for block in difflib.SequenceMatcher(a=first, b=later, autojunk=False).get_matching_blocks())
    if matched < m - (1 if m < 6 else 2) or pause < 0.1:
        return False, False, False
    unmatched = [first[k] for k in range(m) if first[k] not in later]
    # the word that was said wrong the first time: the last one, or one that sounds like what replaced it
    for w in unmatched:
        if first.index(w) != m - 1 and max((_sim(w, t) for t in later), default=0.0) < 0.45:
            return False, False, False
    return True, False, last_fragment


# ───────────────────────── second takes ─────────────────────────
SENTENCE_GAP = 0.5          # a silence this long ends a spoken sentence even without a full stop
SAID_AGAIN = ("restart", "stutter", "retake")      # kinds whose cut removes words that are said again right after
ASIDE_WORDS = 4             # "sorry", "again", "no wait": at most this many words may sit between two takes
_SENTENCE_END = ".!؟?…"


def sentences(words: List[Dict[str, Any]], gap: float = SENTENCE_GAP, longest: int = 40) -> List[Tuple[int, int]]:
    """The spoken sentences as (first word, one past the last word): a sentence ends at a full stop or question mark, at a
    silence of `gap` seconds, or after `longest` words."""
    out: List[Tuple[int, int]] = []
    first = 0
    for k, w in enumerate(words):
        last = k + 1 == len(words)
        pause = 0.0 if last else float(words[k + 1].get("start") or 0.0) - float(w.get("end") or 0.0)
        if last or str(w.get("text") or "").rstrip()[-1:] in _SENTENCE_END or pause >= gap or k + 1 - first >= longest:
            out.append((first, k + 1))
            first = k + 1
    return out


def _same_take(first: List[str], later: List[str]) -> Tuple[float, int, int]:
    """How much of a first attempt (`first`, folded words) comes back in what was said next (`later`).

    Returns (share of the first attempt's words found again in the same order, how many, where in `first` the part that comes
    back begins: 0 or 1 when both start the same way, -1 when they do not).
    A word counts as found again when it looks alike (`_sim` 0.8 or more), so «می‌تونه» and «میتونن» are one word here.
    """
    if not first or not later:
        return 0.0, 0, -1
    mapped = [next((x for x in first if _sim(x, t) >= 0.8), t) for t in later]
    blocks = [b for b in difflib.SequenceMatcher(a=first, b=mapped, autojunk=False).get_matching_blocks() if b.size]
    found = sum(b.size for b in blocks)
    same_start = bool(blocks) and blocks[0].a <= 1 and blocks[0].b <= 1
    return found / len(first), found, (blocks[0].a - blocks[0].b) if same_start else -1


def find_retakes(words: List[Dict[str, Any]], min_words: int = 3, max_seconds: float = 40.0, max_pause: float = 6.0) -> List[Dict[str, Any]]:
    """Whole sentences said twice: the speaker says a sentence (or most of one), is not happy with it, and says it again.

    `find_hiccups` catches a phrase restarted within a few words. This looks one level up, at sentences (`sentences`): a
    sentence is a first take when the sentence after it (or the one after a short aside like "sorry, again") begins the same
    way and brings back most of its words in the same order. The last take is the one that is kept, so the cut runs from the
    start of the first take to the start of the last.

    Each item has the shape of a hiccup (`start`, `end`, `removed`, `kept`, `pause`, `ids`) with kind "retake", plus `share`
    (how much of the first take came back), `lost` (words only the first take has: none of the second take's words sound like
    them) and `confidence`: "high" when at least four words and 80% of them came back and nothing is lost, otherwise "medium"
    (two sentences may also be alike on purpose, so a medium one should be confirmed, and one that loses words left alone).
    Rules that keep ordinary speech safe: a first take has at least `min_words` words and lasts at most `max_seconds`; the
    second take is not much shorter than the first (an echo of the last words is not a new take); the silence between them
    is at most `max_pause` seconds; three takes in a row become one cut that keeps only the last.
    """
    toks = [learn.key(str(w.get("text") or "")) for w in words]
    sents = [(a, b) for a, b in sentences(words) if any(toks[a:b])]
    out: List[Dict[str, Any]] = []
    s = 0
    while s < len(sents):
        a, b = sents[s]
        first = [t for t in toks[a:b] if t]
        found: Optional[Tuple[int, float, int]] = None
        if len(first) >= min_words and float(words[b - 1]["end"]) - float(words[a]["start"]) <= max_seconds:
            for step in (1, 2):
                if s + step >= len(sents):
                    break
                c, d = sents[s + step]
                if step == 2 and sents[s + 1][1] - sents[s + 1][0] > ASIDE_WORDS:
                    break
                if float(words[c]["start"]) - float(words[b - 1]["end"]) > max_pause:
                    break
                later = [t for t in toks[c:d] if t]
                share, n, lead = _same_take(first, later)
                if lead >= 0 and n >= min_words and share >= 0.6 and len(later) >= 0.75 * len(first):
                    found = (s + step, share, lead)
                    break
        if not found:
            s += 1
            continue
        nxt, share, lead = found
        c, d = sents[nxt]
        # The second take may have begun a word before the pause that split the sentences («می‌دونستی ما ... می‌دونستی | ما ...»):
        # that word belongs to the take that is kept.
        while lead > 0 and c - 1 > a + lead and _sim(toks[c - 1], first[lead - 1]) >= 0.8:
            c, lead = c - 1, lead - 1
        lo = max(float(words[a]["start"]) - 0.03, (float(words[a - 1]["end"]) + 0.03) if a > 0 else 0.0)
        hi = max(lo + 0.05, float(words[c]["start"]) - 0.04)
        # A word of the first take that does not come back, and sounds like nothing in the second, is something only the first take says.
        again = [t for t in toks[c:d] if t]
        lost = [str(words[k].get("text") or "") for k in range(a, c) if toks[k] and k - a < len(first) + 2 and max((_sim(toks[k], t) for t in again), default=0.0) < 0.5]
        item = {"start": round(lo, 3), "end": round(hi, 3), "kind": "retake", "confidence": "high" if share >= 0.8 and len(first) >= 4 and not lost else "medium", "lost": lost,
                "removed": " ".join(str(w.get("text") or "") for w in words[a:c]), "kept": " ".join(str(w.get("text") or "") for w in words[c:d]),
                "pause": round(float(words[c]["start"]) - float(words[c - 1]["end"]), 2), "ids": [w.get("id") for w in words[a:c]], "share": round(share, 2)}
        if out and abs(out[-1]["end"] - item["start"]) < 0.2:      # a third take: one cut from the first take to the last
            prev = out[-1]
            prev.update(end=item["end"], kept=item["kept"], removed=prev["removed"] + " " + item["removed"], ids=prev["ids"] + item["ids"],
                        confidence="high" if "high" in (prev["confidence"], item["confidence"]) and not prev["lost"] + item["lost"] else "medium",
                        share=min(prev["share"], item["share"]), lost=prev["lost"] + item["lost"])
        else:
            out.append(item)
        s = nxt
    return out


def merge_ranges(ranges: List[Tuple[float, float]], gap: float = 0.0) -> List[Tuple[float, float]]:
    """Overlapping or touching ranges joined into one."""
    out: List[Tuple[float, float]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ───────────────────────── words, made to fit the sound ─────────────────────────
def refine_words(words: List[Dict[str, Any]], fr: "ac.Frames") -> List[Dict[str, Any]]:
    """The words with their times pulled in to where there is sound.

    Whisper starts a word as soon as the pause before it ends in its own timing, so a word that follows a long pause "begins" a
    second early, and the end of a word can run on into the room tone. Here each word's start moves forward to the first step with
    sound (acoustics.active_mask: louder than the room by a margin, or clearly voiced) and its end back to the last one. A trim of
    less than 60 ms is left alone, 40 ms of lead-in and 40 ms of tail are kept (soft consonants start quieter than the margin), a
    word never gets shorter than 80 ms, and never crosses its neighbour. That puts every pause where it really is, so the hiccup
    finder measures real silences and a cut never needs to guess. The original times stay as `raw_start` / `raw_end`. A word with no
    sound under it at all is marked `ghost`: Whisper sometimes writes a word («و») over silence or room noise.
    """
    act = ac.active_mask(fr)
    out: List[Dict[str, Any]] = []
    prev_end = 0.0
    for w in sorted(words, key=lambda x: float(x.get("start") or 0.0)):
        s, e = float(w.get("start") or 0.0), float(w.get("end") or 0.0)
        a, b = fr.at(s), fr.at(e)
        seg = act[a:b + 1] if len(act) else np.zeros(0, dtype=bool)
        ns, ne = s, e
        ghost = bool(seg.size) and int(seg.sum()) < 2   # no sound under the word at all: Whisper wrote a word over silence or room noise
        if seg.size and seg.any():
            live = np.flatnonzero(seg)
            first = (a + int(live[0])) * ac.STEP + ac.CENTRE
            last = (a + int(live[-1])) * ac.STEP + ac.CENTRE
            if first - s >= 0.06:
                ns = first - 0.04
            if e - last >= 0.06:
                ne = last + 0.04
        ns = max(ns, prev_end)
        if ne - ns < 0.08:
            ns, ne = s, e
        out.append({**w, "start": round(ns, 3), "end": round(max(ne, ns + 0.02), 3), "raw_start": s, "raw_end": e, "ghost": ghost})
        prev_end = out[-1]["end"]
    return out


def align_to_sound(words: List[Dict[str, Any]], audio: np.ndarray) -> List[Dict[str, Any]]:
    """`refine_words` for a whole recording (mono 16 kHz): what the transcriber uses so subtitles appear when the voice does."""
    if not words or len(audio) < RATE // 2:
        return words
    return refine_words(words, ac.analyse(audio))


def _natural(text: str) -> float:
    """About how long a word takes to say at an ordinary pace (seconds): a base plus a little per letter."""
    return min(1.0, 0.14 + 0.06 * len(learn.key(text)))


def _regions(held: List[Tuple[float, float]], ear: List[Tuple[float, float, float]]) -> List[Tuple[float, float, bool, float]]:
    """Held sounds from the two sources joined into one list of (start, end, heard_by_the_ear_model, its_confidence). Overlapping ones
    become one; a region the model also found is "sure" and carries the model's highest confidence (0 when it did not hear it)."""
    items = [(a, b, False, 0.0) for a, b in held] + [(a, b, True, c) for a, b, c in ear]
    items.sort()
    out: List[Tuple[float, float, bool, float]] = []
    for a, b, e, c in items:
        if out and a <= out[-1][1] + 0.04:
            pa, pb, pe, pc = out[-1]
            out[-1] = (pa, max(pb, b), pe or e, max(pc, c))
        else:
            out.append((a, b, e, c))
    return out


def _in_voice_range(fr: "ac.Frames", words: List[Dict[str, Any]], runs: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """The held sounds whose pitch could be the speaker's. A steady tone at 100 Hz under the whole recording (a music bed, a hum from the
    mains) measures just like a thinking sound; but the speaker's own voice never goes there. The speaker's range is read from the
    clearly voiced, loud steps that lie inside words (their 10th and 90th percentile of pitch); a held sound whose median pitch is below
    0.7 x the low end or above 1.5 x the high end is not the speaker. With too little speech to know the range, nothing is dropped."""
    if not words or not runs:
        return runs
    level = ac.speech_level(fr)
    pitches: List[float] = []
    for w in words:
        i, j = fr.at(float(w["start"])), fr.at(float(w["end"]))
        seg = slice(i, j + 1)
        ok = (fr.voicing[seg] > 0.7) & (fr.db[seg] > level - 12) & (fr.f0[seg] > 0)
        pitches += list(fr.f0[seg][ok])
    if len(pitches) < 60:
        return runs
    lo, hi = float(np.percentile(pitches, 10)) * 0.7, float(np.percentile(pitches, 90)) * 1.5
    keep = []
    for a, b in runs:
        f = fr.f0[fr.at(a): fr.at(b) + 1]
        f = f[f > 0]
        if len(f) and lo <= float(np.median(f)) <= hi:
            keep.append((a, b))
    return keep


def fillers_in(fr: "ac.Frames", words: List[Dict[str, Any]], stretches: bool = True, ear: Optional[List[Tuple[float, float, float]]] = None) -> List[Dict[str, Any]]:
    """Thinking sounds and drawn-out sounds, found in the sound itself and checked against the words.

    The sound is searched in two ways: by measuring it (acoustics.steady_runs: held, loud, voiced stretches on one pitch and one shape)
    and, when given, by the filled-pause model's frames (`ear`: (start, end, confidence) from ear.filled_pauses). Regions both found
    are sure. Then, against the words:
    1. A word that is a thinking sound by its letters («امممم», «اوم», um): the whole word goes.
    2. A region that no word covers: a thinking sound Whisper left out. It goes.
    3. A region that is the tail (or the head) of a word much longer than the word needs («خیلیییی», «و...» with a hum):
       the stretch is shortened to 0.18 s, so the word stays and the drag goes. Sure when the model heard it or it is 0.7 s or more.
    A region in the middle of a word, or across two words, is an ordinary long vowel and is left alone, unless the model heard
    something there without being sure: that is listed with confidence "medium", for a second listener to decide.
    """
    out: List[Dict[str, Any]] = []
    n = len(words)
    starts = [float(w["start"]) for w in words]
    ends = [float(w["end"]) for w in words]
    claimed = set()
    for i, w in enumerate(words):
        if is_filler_word(str(w.get("text") or "")) and ends[i] - starts[i] < 2.5:
            lo = max(starts[i] - 0.02, ends[i - 1] + 0.01 if i > 0 else 0.0)
            hi = min(ends[i] + 0.03, starts[i + 1] - 0.01 if i + 1 < n else ends[i] + 0.03)
            if hi - lo >= 0.08:
                out.append({"start": round(lo, 3), "end": round(hi, 3), "kind": "filler", "confidence": "high", "removed": str(w.get("text") or ""), "kept": "", "pause": 0.0, "ids": [w.get("id")]})
            claimed.add(i)
    for a, b, heard, sure in _regions(_in_voice_range(fr, words, ac.steady_runs(fr)), ear or []):
        over = [i for i in range(n) if starts[i] < b - 0.03 and ends[i] > a + 0.03]
        if any(i in claimed for i in over):
            continue
        def over_words(confidence: str) -> None:
            # The model is specific to thinking sounds, so where it is sure the whole stretch goes, wherever the words say it lies. A word it
            # covers (80% or more) was only that sound and leaves the subtitles with it; any other word it touches stays, shortened.
            lo, hi = a + 0.01, b - 0.01
            cov = {i: (min(b, ends[i]) - max(a, starts[i])) / max(0.05, ends[i] - starts[i]) for i in over}
            whole = [i for i in over if cov[i] >= 0.8]
            if hi - lo >= 0.1:
                text = " ".join(str(words[i].get("text") or "") for i in whole) if whole and len(whole) == len(over) else f"{b - a:.1f} s of hesitation in “{' '.join(str(words[i].get('text') or '') for i in over)}”"
                out.append({"start": round(lo, 3), "end": round(hi, 3), "kind": "filler" if len(whole) == len(over) else "stretch", "confidence": confidence, "removed": text,
                            "kept": "" if len(whole) == len(over) else " ".join(str(words[i].get("text") or "") for i in over), "pause": 0.0,
                            "ids": [words[i].get("id") for i in whole], "owners": [words[i].get("id") for i in over], "heard": True, "sure": round(sure, 2)})

        if heard and sure >= 0.8 and over:
            over_words("high")
            continue
        listed = len(out)
        if not over:
            prev_end = max((ends[i] for i in range(n) if ends[i] <= a + 0.03), default=0.0)
            next_start = min((starts[i] for i in range(n) if starts[i] >= b - 0.03), default=b + 0.03)
            lo, hi = max(a - 0.03, prev_end + 0.01), min(b + 0.03, next_start - 0.01)
            if hi - lo >= (0.12 if heard else 0.22):
                out.append({"start": round(lo, 3), "end": round(hi, 3), "kind": "filler", "confidence": "high", "removed": "(a sound with no word)", "kept": "", "pause": 0.0, "ids": [], "heard": heard})
        elif stretches and len(over) == 1:
            i = over[0]
            dur = ends[i] - starts[i]
            if b - a < (0.2 if heard else 0.3) or dur < _natural(str(words[i].get("text") or "")) + (0.15 if heard else 0.25):
                continue
            tail = b >= ends[i] - 0.12 and a > starts[i] + 0.04
            head = a <= starts[i] + 0.12 and b < ends[i] - 0.04
            if tail:
                lo, hi = a + 0.18, b - 0.03
            elif head:
                lo, hi = a + 0.03, b - 0.18
            else:
                continue
            if hi - lo >= 0.12:
                out.append({"start": round(lo, 3), "end": round(hi, 3), "kind": "stretch", "confidence": "high" if heard or b - a >= 0.7 else "medium", "removed": f"{b - a:.1f} s held in “{words[i].get('text')}”", "kept": str(words[i].get("text") or ""), "pause": 0.0, "ids": [], "owner": words[i].get("id"), "heard": heard})
        if heard and over and len(out) == listed:
            over_words("medium")      # the model half-heard a thinking sound inside the words: worth a second listen, not a cut by itself
    return out


def _breath_for(words: List[Dict[str, Any]], keep: float) -> Callable[[float, float], float]:
    """How much of a pause to leave, from the word before it: a spoken sentence needs a longer beat at its end (1.7 x, at least 0.32 s),
    a comma or colon a medium one (1.2 x, at least 0.22 s), and the middle of a phrase a short one (0.75 x). This keeps the rhythm of
    speech while every pause still gets shorter."""
    ends = [float(w["end"]) for w in words]
    texts = [str(w.get("text") or "") for w in words]

    def pick(a: float, b: float) -> float:
        before = max((i for i, e in enumerate(ends) if e <= a + 0.15), default=None)
        mark = texts[before].rstrip()[-1:] if before is not None and texts[before] else ""
        if mark in ".!؟?…":
            return max(keep * 1.7, 0.32)
        if mark in "،,؛;:":
            return max(keep * 1.2, 0.22)
        return keep * 0.75

    return pick


def _protect(lo: float, hi: float, words: List[Dict[str, Any]], allowed: set) -> List[Tuple[float, float]]:
    """The parts of [lo, hi] that do not run over a word the cut is not meant to remove (a quiet word the sound test missed)."""
    pieces = [(lo, hi)]
    for w in words:
        if w.get("id") in allowed:
            continue
        ws, we = float(w["start"]), float(w["end"])
        if we <= lo + 0.03 or ws >= hi - 0.03:
            continue
        nxt: List[Tuple[float, float]] = []
        for a, b in pieces:
            if we <= a or ws >= b:
                nxt.append((a, b))
                continue
            if ws - 0.04 - a >= MIN_CUT:
                nxt.append((a, ws - 0.04))
            if b - (we + 0.04) >= MIN_CUT:
                nxt.append((we + 0.04, b))
        pieces = nxt
    return [(round(a, 3), round(b, 3)) for a, b in pieces]


def scan(audio: np.ndarray, words: List[Dict[str, Any]], *, dead_air: bool = True, hiccups: bool = True, fillers: bool = True,
         stretches: bool = True, retakes: bool = False, min_gap: float = 0.5, keep: float = 0.2, ear: Optional[List[Tuple[float, float, float]]] = None) -> Dict[str, Any]:
    """Everything that makes a talking video drag, found in one pass over its sound and words (all times in seconds of the audio).

    Returns {"items": [...], "duration", "notes"}. Each item is {"kind", "start", "end", "confidence", "removed", "kept", "pause",
    "ids"} where kind is "start" / "end" / "pause" (dead air), "restart" / "stutter" (hiccups), "retake" (a whole sentence said again, with `retakes`),
    "filler" (thinking sound) or "stretch" (a held sound shortened). `ear` is what the filled-pause model heard in the same audio, [(start, end, confidence)] (ear.py); with
    it a thinking sound the measuring alone would doubt is cut, and one both found is sure. Words are first fitted to the sound (refine_words); a cut never runs over a word it is not
    meant to remove; the edges of sound-based cuts are moved to the quietest spot nearby so they do not click.
    """
    duration = len(audio) / RATE
    notes: List[str] = []
    if len(audio) < RATE // 2:
        return {"items": [], "duration": round(duration, 2), "notes": ["There is no sound to listen to."]}
    fr = ac.analyse(audio)
    dead = dead_mask(audio)
    ws = [w for w in refine_words([w for w in words if str(w.get("text") or "").strip()], fr) if not w.get("ghost")]
    items: List[Dict[str, Any]] = []
    if hiccups and ws:
        for h in find_hiccups(ws, fillers=False, max_words=14, max_seconds=9.0):
            items.append(h)
    if retakes and ws:
        short = [(i["start"], i["end"]) for i in items]
        # A sentence said again that the hiccup finder already covers is one cut, not two.
        items += [r for r in find_retakes(ws) if not any(min(r["end"], b) - max(r["start"], a) > 0.5 * (r["end"] - r["start"]) for a, b in short)]
    if fillers and ws:
        items += fillers_in(fr, ws, stretches=stretches, ear=ear)
    elif fillers and not ws:
        notes.append("Make the subtitles first: thinking sounds are told apart from words by comparing them with the words.")
    # A hiccup that already contains a filler or a held sound makes that item redundant.
    spans = [(i["start"], i["end"]) for i in items if i["kind"] in SAID_AGAIN]
    items = [i for i in items if i["kind"] in SAID_AGAIN or not any(a - 0.02 <= i["start"] and i["end"] <= b + 0.02 for a, b in spans)]
    if dead_air:
        keep = max(0.0, min(1.5, keep))
        for c in propose_cuts(dead, duration, min_gap=max(0.25, min(5.0, min_gap)), keep=keep, keep_for=_breath_for(ws, keep) if ws else None):
            for a, b in (_protect(c["start"], c["end"], ws, set()) if ws else [(c["start"], c["end"])]):
                items.append({"start": a, "end": b, "kind": c["kind"], "confidence": "high", "removed": "", "kept": "", "pause": round(c["gap"][1] - c["gap"][0], 2), "ids": []})
    result: List[Dict[str, Any]] = []
    for it in items:
        if it["kind"] in ("start", "end", "pause"):
            result.append(it)
            continue
        ids = {x for x in it.get("ids") or [] if x} | ({it["owner"]} if it.get("owner") else set()) | {x for x in it.get("owners") or [] if x}
        # Cuts made from words and held sounds must not run over a word that stays (a hiccup's own words are in `ids`).
        parts = [(it["start"], it["end"])] if it["kind"] in SAID_AGAIN else _protect(it["start"], it["end"], ws, ids)
        for a, b in parts:
            lo, hi = a, b
            if it["kind"] != "stutter":
                kept = [w for w in ws if w.get("id") not in ids]
                before = max((float(w["end"]) for w in kept if float(w["end"]) <= a + 0.01), default=0.0)
                after = min((float(w["start"]) for w in kept if float(w["start"]) >= b - 0.01), default=duration)
                lo = ac.valley(fr, a, 0.03, max(before, a - 0.03), min(a + 0.03, b - 0.05))
                hi = ac.valley(fr, b, 0.03, max(a + 0.05, b - 0.03), min(after, b + 0.03))
            if hi - lo >= 0.08:
                result.append({**it, "start": round(lo, 3), "end": round(hi, 3)})
    # A thinking sound sitting in a pause: one cut for both (otherwise the same stretch is listed twice).
    fillers_ = [i for i in result if i["kind"] == "filler"]
    for p in [i for i in result if i["kind"] == "pause"]:
        near = [f for f in fillers_ if f["start"] <= p["end"] + 0.06 and f["end"] >= p["start"] - 0.06]
        if near:
            lo, hi = min([p["start"]] + [f["start"] for f in near]), max([p["end"]] + [f["end"] for f in near])
            keep_one = near[0]
            keep_one["start"], keep_one["end"] = round(lo, 3), round(hi, 3)
            for f in near[1:]:
                f["end"] = f["start"] = -1.0
            result.remove(p)
    result = [i for i in result if i["end"] > i["start"]]
    # A pause lying mostly inside a hiccup's cut is already gone with it.
    hic = [(i["start"], i["end"]) for i in result if i["kind"] in SAID_AGAIN]
    result = [i for i in result if i["kind"] not in ("pause", "start") or not any(min(i["end"], b) - max(i["start"], a) > 0.5 * (i["end"] - i["start"]) for a, b in hic)]
    result.sort(key=lambda x: (x["start"], x["end"]))
    return {"items": result, "duration": round(duration, 2), "notes": notes}


def ghost_ids(path: Path, words: List[Dict[str, Any]]) -> List[Any]:
    """The ids of words with no sound under them at all (Whisper wrote them over silence or room noise), for the words of a recording
    (times in seconds of that file). Such a word is not said, so it should not be in the subtitles."""
    audio = _decode(path)
    if len(audio) < RATE // 2 or not words:
        return []
    fitted = refine_words([w for w in words if str(w.get("text") or "").strip()], ac.analyse(audio))
    return [w.get("id") for w in fitted if w.get("ghost") and w.get("id") is not None]


def scan_file(path: Path, words: List[Dict[str, Any]], *, verbatim: bool = False, language: str = "fa", listen: bool = True, **options: Any) -> Dict[str, Any]:
    """`scan` for a media file; the words' times are seconds of that file.

    With `verbatim` the file is listened to again by Whisper in a way that keeps hiccups and thinking sounds (see verbatim.py) and
    those words are used instead of `words`: the subtitles' words are clean text, with the very things being looked for taken out.
    With `listen` the filled-pause model (ear.py) also hears the recording, when it is installed. If either fails (no graphics card,
    no model) the rest still runs and a note says what was left out."""
    from . import ear

    notes: List[str] = []
    if verbatim:
        try:
            from . import verbatim as spoken

            words = spoken.words(path, language)
        except Exception as exc:
            notes.append(f"Could not listen for hiccups word by word ({exc}); the subtitles' words were used instead.")
    audio = _decode(path)
    heard: Optional[List[Tuple[float, float, float]]] = None
    if listen and options.get("fillers", True):
        if ear.available():
            heard = ear.filled_pauses_of_file(path, audio)
            if heard is None:
                notes.append("The thinking-sound model failed on this file; thinking sounds were looked for by measuring only.")
        else:
            notes.append("The thinking-sound model is not installed (run scripts/export_filled_pause.py once); thinking sounds were looked for by measuring only.")
    result = scan(audio, words, ear=heard, **options)
    result["notes"] = notes + result["notes"]
    result["ear"] = heard is not None
    return result
