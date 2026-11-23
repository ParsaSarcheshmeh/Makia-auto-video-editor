"""Subtitles that match what was said: several listeners, then a vote.

Why not "one good recogniser plus an AI proof-reader"?  Tested on real
Persian lessons: a recogniser is confident when it is wrong (Whisper gives
0.9+ to «قضا» for «غذا»), and a small model asked to *rewrite* a transcript
cannot find the right word either. But the same small model is very good at
*judging* a word it is shown: «غذاهای» 0.97 vs «قضاهای» 0.05 as "correct
here". So:

1. **Listeners.** The routed recogniser writes the transcript and its word
   times: for Persian that is Shenava-Koochik (ai/ctc.py), otherwise Whisper.
   Whisper large-v3-turbo then hears the whole recording as a second opinion,
   and every few seconds of speech is also heard by the chat model (Gemma
   takes audio). They make different mistakes: Koochik doubles a letter now
   and then («رطووبات») or slips on a rare word, Whisper mis-spells
   same-sounding letters («قضا»).
2. **Alignment.** Each extra transcript is aligned to the first one's words.
   Where they disagree there is a *candidate* for that word. (Where they agree,
   ai/ctc.py has already taken Whisper's word times and punctuation.)
3. **Vote.** The small model is shown the sentence with the word blanked and
   the candidates as options and returns probabilities. A candidate replaces
   the first listener's word only if it wins clearly; otherwise the word stays
   and, if it was a close call, the word is flagged for the Review tab.
4. **Gates (code, not model).** A candidate is only offered if it sounds like
   the original (phonetic similarity), is not just a formal/colloquial or spacing
   variant (the speaker's casual register is kept: «ندارن» stays «ندارن»), and
   is not spill from the neighbouring sentence.

5. **A second read.** Words every listener wrote the same wrong way are never contested, so the model then reads the
   whole transcript knowing its subject and names the words that cannot be right there («قضاییت» in a lesson about food
   is «غذاییت»). Each is judged like a contested word before it is replaced (`second_read`).

The speaker's spoken Persian is kept as spoken throughout (persian_voice.py): a "fix" that only turns a spoken form into
the written one is thrown away by code.

The vote never moves a word in time, so karaoke highlighting and every later
edit keep their timing; only the text of a word changes.
"""
from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import soundfile as sf

from ai import catalog, ctc, transcribe as ai_transcribe
import persian_voice
import subtitle_notes
from text_normalizer import _phonetic_key, normalize_captions
from transcriber import VideoTranscriber, WordData, segment_words_into_captions

from . import brain, lang, tier as tiers
from .decisions import Ledger
from .options import Options

Progress = Optional[Callable[[float, str], None]]

_PUNCT = re.compile(r"[.,،؛:!؟?«»\"'()\[\]…\-–—]")
ZWNJ = "‌"
MIN_WIN = 0.55          # a candidate must win with at least this probability ...
MIN_MARGIN = 0.25       # ... and beat the original word by this much
WINDOW_SECONDS = 8.0    # speech heard by the audio listener in one piece
MERGE_KEEPS = 0.75      # a word offered in place of two must keep this share of their letters
TRUSTED_KEEP = 0.5      # a trusted first listener's word judged less likely right than this may be replaced by one listener
TRUSTED_WIN = 0.9       # ... and so may any word when the choice question gives the candidate at least this much
PAD = 0.12              # seconds of context around a window (small: more means words spill over)


# ─────────────────────────────────────────────────────────────
# Comparing words
# ─────────────────────────────────────────────────────────────
def _fold(token: str) -> str:
    """Comparable form: no punctuation, no half-space, Arabic look-alikes folded, no spaces."""
    t = _PUNCT.sub("", token).replace(ZWNJ, "").replace(" ", "")
    return t.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "ه").lower()


def _register_key(token: str) -> str:
    """Like `_fold` but blind to formal/spoken endings, so «ندارند» and «ندارن» are "the same"."""
    t = _fold(token)
    if len(t) > 4 and t.endswith("ند"):
        t = t[:-2] + "ن"
    return t


def _inflection_only(a: str, b: str) -> bool:
    """True when two single words share their whole stem and differ only in the last letter."""
    if " " in a.strip() or " " in b.strip():
        return False          # «خوش مزد» vs «خوشمزه» only looks like one changed letter once the space is folded away
    fa, fb = _fold(a), _fold(b)
    return len(fa) >= 3 and len(fa) == len(fb) and fa[:-1] == fb[:-1] and fa != fb


def _affix_only(a: str, b: str) -> bool:
    """True when one word is the other with letters added at the start or the end («شور»/«شوری», «بشه»/«شه»)."""
    fa, fb = _fold(a), _fold(b)
    short, long = sorted((fa, fb), key=len)
    return bool(short) and short != long and (long.startswith(short) or long.endswith(short))


def _plural_only(a: str, b: str) -> bool:
    """True when one word is the other's Arabic plural («رطوبت» / «رطوبات», «حیوان» / «حیوانات»): both are real words and
    only the sound says which was said."""
    short, long = sorted((_fold(a), _fold(b)), key=len)
    return long.endswith("ات") and short in (long[:-2], long[:-2] + "ت", long[:-2] + "ه")


def _plausible(a: str, b: str) -> bool:
    """Could `b` be the real word behind a mis-heard `a`? True when they sound alike."""
    fa, fb = _fold(a), _fold(b)
    if not fa or not fb:
        return False
    ka, kb = _phonetic_key(fa), _phonetic_key(fb)
    if ka == kb:
        return True
    ratio = difflib.SequenceMatcher(None, ka, kb, autojunk=False).ratio()
    return ratio >= (0.7 if min(len(ka), len(kb)) <= 3 else 0.6)


# ─────────────────────────────────────────────────────────────
# Listeners
# ─────────────────────────────────────────────────────────────
def _wav16(src: Path, dst: Path) -> Path:
    proc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("could not prepare the audio for recognition: " + proc.stderr[-200:])
    return dst


def whisper_text(wav: Path, *, size: str, language: str) -> List[str]:
    """What a Whisper build hears, as bare words without timestamps: a second opinion on the text.

    Skipping word timestamps makes this pass about twice as fast, and the Persian fine-tune has no usable ones anyway
    (its fine-tuning broke the attention pattern they are read from).
    """
    transcriber = VideoTranscriber(model_size=size, device="cuda")
    model = transcriber._get_model()
    prompt = "این یک زیرنویس فارسی روان و بدون غلط املایی است." if language == "fa" else None
    with VideoTranscriber._DECODE_LOCK:
        segments, _ = model.transcribe(str(wav), language=language, word_timestamps=False, vad_filter=True,
                                       vad_parameters=dict(min_silence_duration_ms=250), beam_size=5, condition_on_previous_text=False,
                                       temperature=[0.0, 0.2, 0.4, 0.6], compression_ratio_threshold=2.4, no_speech_threshold=0.6,
                                       initial_prompt=prompt)
        text = " ".join(seg.text for seg in segments)
    return [t for t in _PUNCT.sub(" ", text.replace(ZWNJ, " ")).split() if t]


def routed_pass(wav: Path, cache: Path, *, language: str, source: Optional[Path] = None) -> Tuple[List[WordData], str, Dict[str, Any]]:
    """The recogniser the AI Models tab routes "speech to text" to: its words, its name and what else it reported."""
    try:
        import learn

        from . import profile

        hints = learn.hotwords() or ""        # words the user has corrected to before ...
        own = " ".join(w for w in profile.hotwords() if w not in hints)      # ... and the words this presenter says in most videos
        hints = " ".join(x for x in (hints, own) if x) or None
    except Exception:
        hints = None
    result, meta = ai_transcribe.run(wav, cache, language=language, pacing="balanced", auto_emoji=False, hotwords=hints, source=source)
    return [w for c in result.captions for w in c.words], str(meta.get("model") or meta.get("label") or "whisper"), meta


def _windows(words: List[WordData]) -> List[Tuple[int, int]]:
    """Index ranges [i, j) of words that are heard together: split at pauses, cap the length."""
    out, i = [], 0
    for k in range(1, len(words) + 1):
        if k == len(words) or words[k].start - words[k - 1].end >= 0.35 or words[k].end - words[i].start > WINDOW_SECONDS:
            out.append((i, k))
            i = k
    return out


_LISTEN_SYSTEM = "You are a speech recognition system for Persian (Farsi). Write exactly what is said, in Persian script, keeping the speaker's casual spoken forms. Output only the transcript."
_LISTEN_ANY = "You are a speech recognition system. The speech is in {name}. Write exactly what is said, in {name}, keeping the speaker's casual spoken forms. Output only the transcript."


def listen_pass(wav16: Path, words: List[WordData], language: str) -> Dict[Tuple[int, int], List[str]]:
    """Gemma hears each window and writes it down. Returns {(i, j): tokens}."""
    data, sr = sf.read(str(wav16), dtype="int16")
    out: Dict[Tuple[int, int], List[str]] = {}
    import io

    def hear(window: Tuple[int, int]) -> Optional[str]:
        i, j = window
        a, b = max(0.0, words[i].start - PAD), words[j - 1].end + PAD
        clip = data[int(a * sr): int(b * sr)]
        if len(clip) < sr * 0.4:
            return None
        buf = io.BytesIO()
        sf.write(buf, clip, sr, format="WAV", subtype="PCM_16")
        system = _LISTEN_SYSTEM if lang.is_persian(language) else _LISTEN_ANY.format(name=lang.name(language))
        return brain.ask(system, "Transcribe this speech.", audios=[buf.getvalue()], temperature=0.0, max_tokens=240, language=language)

    windows = _windows(words)
    for window, text in zip(windows, brain.together(hear, windows)):       # each window is heard on its own: several at a time
        if text:
            out[window] = [t for t in _PUNCT.sub(" ", text.replace(ZWNJ, " ")).split() if t]
    return out


# ─────────────────────────────────────────────────────────────
# Candidates: align another transcript onto Whisper's words
# ─────────────────────────────────────────────────────────────
def candidates_for(base: List[str], other: List[str]) -> Dict[int, Tuple[str, int]]:
    """`{index in base: (replacement, span)}` for words where `other` plausibly heard something else.

    `span` is how many base words the replacement stands for: 1 normally, 2 when two Whisper words
    were heard as one («خوش مزد» -> «خوشمزه»), so applying it must also remove the second word.

    Only 1:1 substitutions and 1:2 splits / 2:1 merges are offered; insertions and
    deletions are ignored (they are almost always words spilling in from the
    neighbouring window). Pairs that sound nothing alike, or differ only in
    register or spacing, are dropped here, before any model is asked.
    """
    sm = difflib.SequenceMatcher(None, [_register_key(t) for t in base], [_register_key(t) for t in other], autojunk=False)
    out: Dict[int, Tuple[str, int]] = {}
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op != "replace":
            continue
        la, lb = a2 - a1, b2 - b1
        if la == lb:
            pairs = [(a1 + k, base[a1 + k], other[b1 + k], 1) for k in range(la)]
        elif la == 1 and lb == 2:
            pairs = [(a1, base[a1], " ".join(other[b1:b2]), 1)]
        elif la == 2 and lb == 1:
            pairs = [(a1, " ".join(base[a1:a2]), other[b1], 2)]
        else:
            continue
        for index, old, new, span in pairs:
            if span == 2 and len(_fold(new)) < MERGE_KEEPS * len(_fold(old)):
                continue            # «حالا ببینیم» -> «ببینم» is a listener missing a word, not two words heard as one
            if _register_key(old) != _register_key(new) and _plausible(old, new):
                out[index] = (new, span)
    return out


# ─────────────────────────────────────────────────────────────
# Topic (the vote needs to know what the lesson is about)
# ─────────────────────────────────────────────────────────────
_TOPIC_SCHEMA = {
    "type": "object",
    "properties": {"topic": {"type": "string"}, "terms": {"type": "array", "items": {"type": "string"}}},
    "required": ["topic", "terms"],
}


def topic_of(text: str, language: str) -> Dict[str, Any]:
    data, meta = brain.ask_json(
        "You read a speech-recognition transcript of a spoken lesson (it contains mistakes). Reply with `topic`: one short English sentence "
        "saying what the lesson is about, and `terms`: up to 10 key topic words copied from the text.",
        text[:3000], _TOPIC_SCHEMA, temperature=0.1, max_tokens=300, language=language)
    if not isinstance(data, dict):
        return {"topic": "", "terms": [], "model": ""}
    return {"topic": str(data.get("topic", ""))[:200], "terms": [str(t) for t in data.get("terms", [])][:10], "model": meta.get("label", "")}


# ─────────────────────────────────────────────────────────────
# The vote
# ─────────────────────────────────────────────────────────────
def vote(words: List[WordData], cands: Dict[int, List[Tuple[str, str, int]]], topic: str, ledger: Ledger, language: str,
         progress: Progress = None, trusted: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Decide every contested word. Returns (changes applied, unsure words).

    `cands[i]` is a list of `(candidate text, source name, span)` for word i (span 2: it replaces
    word i and word i+1, which is removed). Two readouts of the small
    model are used, because each is sharp where the other is blurry:

    * a multiple-choice question over the original and the candidates (sharp when the right word
      is among the options: «کازب» -> «کاذب» 0.96), and
    * a yes/no question about each spelling on its own (sharp when the choice spreads its
      probability: «غذاهای» 0.97 vs «قضاهای» 0.05 in the same sentence).

    A candidate replaces the word if EITHER readout wins clearly: the choice with p >= 0.55 and a
    0.25 lead over the original (0.4 / 0.1 when two listeners wrote it), or the yes/no with p >= 0.5
    and a 0.3 lead (0.4 / 0.15 when two listeners wrote it). An inflection-only change (one final
    letter, e.g. «بتونن»/«بتونم») needs two listeners whatever the model says. A candidate that is
    merely possible leaves the word as the first listener wrote it and puts it on the Review list.

    `trusted` says the first listener is the accurate one (Shenava-Koochik). Its word is then usually right, and the
    typical wrong fix is a second listener offering another real word that also fits («بشه» -> «شه», «شور» -> «شوری»).
    So a candidate only one listener wrote may replace the word only when the word itself is judged wrong (below
    TRUSTED_KEEP) or the choice question is decisive (TRUSTED_WIN for the candidate, the rest for everything else), and
    never when it only adds or drops letters at an end of the word. Two listeners agreeing are held to the usual bars.
    Measured on two lessons this turned the vote from making the transcript worse (3.0 % -> 3.7 % wrong characters)
    into improving it.
    """
    changes: List[Dict[str, Any]] = []
    unsure: List[Dict[str, Any]] = []
    order = sorted(cands)
    for n, i in enumerate(order):
        distinct: List[Tuple[str, List[str], int]] = []
        for text, source, span in cands[i]:
            for entry in distinct:
                if _fold(entry[0]) == _fold(text) and entry[2] == span:
                    entry[1].append(source)
                    break
            else:
                distinct.append((text, [source], span))
        span = max(s for _, _, s in distinct)
        if span > 1 and i + span > len(words):
            continue
        original = _PUNCT.sub("", " ".join(w.text for w in words[i: i + span]))
        distinct = [d for d in distinct if d[2] == span] or distinct
        if progress:
            progress((n + 1) / max(1, len(order)), "voting on contested words")
        cand_texts = [_PUNCT.sub("", t) for t, _, _ in distinct]
        backed_any = [len(set(src)) >= 2 for _, src, _ in distinct]
        # Signal 1: a multiple-choice question (strong when the right word is among the options).
        context = (f"A Persian speech-recognition result from an informal spoken lesson. Topic: {topic or 'unknown'}.\n"
                   "The speaker talks casually (e.g. هستن، میتونه، اونها), so spoken forms are correct.\n"
                   f"Sentence with one uncertain word: {' '.join(w.text for w in words[max(0, i - 7): i])} [ ??? ] {' '.join(w.text for w in words[i + span: i + span + 7])}")
        # Both signals are asked for at once (signal 2 is one question per spelling): none of the answers depends on another.
        choice, p_orig, *p_cands = brain.together(lambda ask: ask(), [
            lambda: brain.decide("subtitle.word", f"w{i}", context, "Which option is the word that was really said? (right spelling, makes sense in this lesson)",
                                 [original] + cand_texts + ["none of these"], ledger=ledger, language=language, note=f"{original} → {', '.join(cand_texts)}"),
            lambda: _word_ok(words, i, original, topic, ledger, language, "subtitle.word.original", span),
            *[lambda text=text: _word_ok(words, i, text, topic, ledger, language, "subtitle.word.candidate", span) for text in cand_texts]])
        chosen: Optional[int] = None
        if choice is not None and 1 <= choice.best <= len(distinct):
            k = choice.best - 1
            bar, gap = (0.4, 0.1) if backed_any[k] else (MIN_WIN, MIN_MARGIN)
            if choice.probs[choice.best] >= bar and choice.probs[choice.best] - choice.probs[0] >= gap:
                chosen = k
        # Signal 2: each spelling judged alone (sharp when the choice question spreads its probability).
        scored: List[Tuple[float, int]] = []
        for k, p in enumerate(p_cands):
            if p is not None:
                scored.append((p, k))
        scored.sort(reverse=True)
        p_best = 0.0
        if p_orig is not None and scored:
            p_best, k = scored[0]
            bar, gap = (0.4, 0.15) if backed_any[k] else (0.5, 0.3)
            if chosen is None and p_best >= bar and p_best - p_orig >= gap:
                chosen = k
        if chosen is not None:
            text, sources, _ = distinct[chosen]
            if trusted and len(set(sources)) < 2:
                clear = choice is not None and choice.best == chosen + 1 and choice.probs[choice.best] >= TRUSTED_WIN and choice.probs[0] <= 1 - TRUSTED_WIN
                wrong = p_orig is not None and p_orig < TRUSTED_KEEP
                if _affix_only(original, text) or not (clear or wrong):
                    continue        # one listener against a trusted word: not enough, the word stays, unflagged
            if _inflection_only(original, text) and len(set(sources)) < 2:
                continue            # «بتونن» vs «بتونم»: one listener's opinion cannot overrule another here
            score = max(choice.probs[chosen + 1] if choice is not None else 0.0, dict((k, p) for p, k in scored).get(chosen, 0.0))
            tail = re.search(r"[.,،؛:!؟?…]+$", words[i].text)
            before = words[i].text
            if span == 2:
                tail = re.search(r"[.,،؛:!؟?…]+$", words[i + 1].text)
                before = words[i].text + " " + words[i + 1].text
                words[i].end = words[i + 1].end
                words[i + 1].text = ""          # merged into word i; dropped once the vote is over
            words[i].text = _PUNCT.sub("", text) + (tail.group(0) if tail else "")
            words[i].confidence = round(max(words[i].confidence, score), 2)
            changes.append({"word": i, "t": round(words[i].start, 2), "before": before, "after": words[i].text, "p": round(score, 3), "heard_by": sources})
            continue
        po = p_orig if p_orig is not None else 1.0
        if p_orig is not None and (p_best >= 0.25 or po < 0.25):
            unsure.append({"word": i, "t": round(words[i].start, 2), "text": words[i].text, "p_orig": round(po, 3),
                           "options": [original] + cand_texts, "probs": [round(po, 3)] + [round(dict((k, p) for p, k in scored).get(k, 0.0), 3) for k in range(len(cand_texts))]})
    return changes, unsure


# ─────────────────────────────────────────────────────────────
# Repairing words the vote proved wrong but could not fix
# ─────────────────────────────────────────────────────────────
# Letters a recogniser swaps because they sound the same in Persian. The strong classes are tried in
# pairs; the weak ones (ا/ع, ی/ئ, آ/ا) only one at a time, last, because they would flood the list.
_STRONG = ["غق", "طت", "ضظذز", "صثس", "حه"]
_WEAK = ["عا", "ئی", "آا"]


def sound_variants(token: str, limit: int = 14) -> List[str]:
    """Spellings of `token` reached by swapping one or two letters for ones that sound the same.

    Candidates only. Whether one of them is a real word that fits is the model's call.
    """
    core = _fold(token)
    strong = {ch: cls for cls in _STRONG for ch in cls}
    weak = {ch: cls for cls in _WEAK for ch in cls}
    positions = [i for i, ch in enumerate(core) if ch in strong]
    singles: List[str] = []
    pairs: List[str] = []
    for i in positions:
        singles += [core[:i] + alt + core[i + 1:] for alt in strong[core[i]] if alt != core[i]]
    for x in range(len(positions)):
        for y in range(x + 1, len(positions)):
            i, j = positions[x], positions[y]
            for ai in strong[core[i]]:
                for aj in strong[core[j]]:
                    if ai != core[i] and aj != core[j]:
                        w = list(core)
                        w[i], w[j] = ai, aj
                        pairs.append("".join(w))
    soft = [core[:i] + alt + core[i + 1:] for i, ch in enumerate(core) if ch in weak for alt in weak[ch] if alt != ch]
    return list(dict.fromkeys(singles + pairs + soft))[:limit]


def _context(words: List[WordData], i: int, topic: str, shown: str, span: int = 1) -> str:
    left = " ".join(w.text for w in words[max(0, i - 7): i])
    right = " ".join(w.text for w in words[i + span: i + span + 7])
    return (f"A Persian speech-recognition result from an informal spoken lesson. Topic: {topic or 'unknown'}.\n"
            "The speaker talks casually (e.g. هستن، میتونه، اونها), so spoken forms are correct.\n"
            + (f"This speaker says «{shown}» in many of their videos.\n" if _own_word(shown) else "")
            + f"Sentence: {left} [ {shown} ] {right}")


_OWN: Dict[str, Any] = {"at": 0.0, "words": frozenset()}


def _own_word(shown: str) -> bool:
    """Whether `shown` is one of the words this presenter uses in most of their videos (profile.speech). The list is read at most
    once a minute: a vote asks about hundreds of words."""
    import time

    if time.time() - _OWN["at"] > 60:
        try:
            import learn

            from . import profile

            _OWN.update(at=time.time(), words=frozenset(learn.key(w) for w in profile.hotwords(60)))
        except Exception:
            _OWN.update(at=time.time(), words=frozenset())
    try:
        import learn

        return learn.key(shown) in _OWN["words"]
    except Exception:
        return False


def _word_ok(words: List[WordData], i: int, shown: str, topic: str, ledger: Optional[Ledger], language: str, kind: str, span: int = 1) -> Optional[float]:
    d = brain.yes_no(kind, f"w{i}", _context(words, i, topic, shown, span), f"Is the bracketed word «{shown}» a correctly spelled word that makes sense here?",
                     ledger=ledger, language=language, note=shown)
    return None if d is None else d.p_yes()


def repair_unresolved(words: List[WordData], unsure: List[Dict[str, Any]], topic: str, ledger: Ledger, language: str, bar: float = 0.5) -> List[Dict[str, Any]]:
    """For words the vote found clearly wrong (original < 0.25) with no good candidate, try sound-alike spellings.

    Each spelling is judged alone ("is this a real word that fits?"), so the model never has to
    pick one needle out of fourteen. A spelling is used only if it is judged right with p >= `bar`,
    at least twice as likely as the runner-up, and 0.3 more likely right than the original. The caller raises `bar`
    for a first listener that rarely mis-spells same-sounding letters (with Shenava-Koochik a guess at 0.81 turned
    «اشتا» into «اشطا»).
    """
    changes: List[Dict[str, Any]] = []
    for item in unsure:
        i = item["word"]
        if item.get("p_orig", 1.0) >= 0.25:
            continue
        original = _PUNCT.sub("", words[i].text)
        p_orig = item["p_orig"]
        scored: List[Tuple[float, str]] = []
        for variant in sound_variants(original):
            p = _word_ok(words, i, variant, topic, ledger, language, "subtitle.repair.candidate")
            if p is not None:
                scored.append((p, variant))
        scored.sort(reverse=True)
        best = scored[0] if scored else (0.0, "")
        second = scored[1][0] if len(scored) > 1 else 0.0
        # One spelling must stand out: likely, well above its rivals, and far above the original.
        if best[0] >= bar and best[0] >= 2 * second and best[0] - p_orig >= 0.3:
            tail = re.search(r"[.,،؛:!؟?…]+$", words[i].text)
            before = words[i].text
            words[i].text = best[1] + (tail.group(0) if tail else "")
            changes.append({"word": i, "t": round(words[i].start, 2), "before": before, "after": words[i].text, "p": round(best[0], 3), "heard_by": ["sound-alike"]})
    return changes


_SUFFIXES = ("ها", "های", "هایی", "ی", "یی", "ییت", "یت", "ات", "ام", "اش", "مان", "تان", "شان", "تر", "ترین", "ان", "ین")


def _split_suffix(word: str) -> Tuple[str, str]:
    """`(stem, suffix)`: the longest known Persian suffix is cut off (only when a real stem of 2+ letters remains)."""
    for suffix in sorted(_SUFFIXES, key=len, reverse=True):
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: -len(suffix)], suffix
    return word, ""


def propagate(words: List[WordData], changes: List[Dict[str, Any]], topic: str, ledger: Ledger, language: str) -> List[Dict[str, Any]]:
    """A speaker repeats words, and a recogniser repeats its mistakes: reuse every accepted fix elsewhere.

    A fix is learned as a *stem* rule («قضا» -> «غذا», found from «قضاهای» -> «غذاهای») and tried at
    every other word that begins with the wrong stem and ends in an ordinary Persian suffix, keeping
    that suffix, and at a word that is the wrong one with a different last letter. Each place is judged on its own: the new form must be judged right and clearly more
    right than the word that is there, so a word that happens to be correct elsewhere is left alone.
    """
    done = {c["word"] for c in changes}
    extra: List[Dict[str, Any]] = []
    rules: Dict[str, str] = {}
    for c in changes:
        wrong, right = _fold(c["before"]), _fold(c["after"])
        if wrong == right:
            continue
        (ws, wsuf), (rs, rsuf) = _split_suffix(wrong), _split_suffix(right)
        rules[ws if wsuf == rsuf else wrong] = rs if wsuf == rsuf else right
    for i, w in enumerate(words):
        if i in done:
            continue
        folded = _fold(w.text)
        stem, suffix = _split_suffix(folded)
        for wrong_stem, right_stem in rules.items():
            if folded == wrong_stem:
                new = right_stem
            elif stem == wrong_stem:
                new = right_stem + suffix
            elif len(wrong_stem) >= 4 and len(right_stem) == len(wrong_stem) and len(folded) >= len(wrong_stem) and folded[: len(wrong_stem) - 1] == wrong_stem[:-1]:
                new = right_stem[:-1] + folded[len(wrong_stem) - 1:]       # same word with another ending: «حاضمی» after «حاضمه» -> «هاضمه»
            else:
                continue
            if new == folded:
                continue
            p_new = _word_ok(words, i, new, topic, ledger, language, "subtitle.propagate")
            p_old = _word_ok(words, i, _PUNCT.sub("", w.text), topic, ledger, language, "subtitle.propagate.original")
            if p_new is not None and p_old is not None and p_new >= 0.6 and p_new - p_old >= 0.3:
                tail = re.search(r"[.,،؛:!؟?…]+$", w.text)
                before = w.text
                w.text = new + (tail.group(0) if tail else "")
                done.add(i)
                extra.append({"word": i, "t": round(w.start, 2), "before": before, "after": w.text, "p": round(p_new, 3), "heard_by": ["same fix elsewhere"]})
            break
    return extra


def memory_read(words: List[WordData], topic: str, ledger: Ledger, language: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply what the user fixed by hand before (learn.py), a place at a time, with the model's eyes on every place.

    The memory used to be applied blindly by the rules pass: a fix that was pinned or seen twice rewrote the word wherever it
    stood, right or wrong (every «یا» became «یاعسه»). The server's judge (judge.rs) already keeps out the fixes that are plainly
    wrong; this is the second look, with the sentence in front of the model. Every place a fix would change is asked about twice
    in the model's yes/no readout, as in `propagate`: is the word that is there right here, and is the fix's word right here?

    * a fix the judge limited to the words around it is used there unless the model objects (`tier.veto_old`, `tier.veto_gap`: the
      word that is there is judged right and the fix's word clearly worse; or `tier.veto_new`: the fix's word is judged wrong);
    * a fix that swaps one real word for another (scope `verify`) is used at any place where the model APPROVES it
      (`tier.approve_new`, `tier.approve_lead`): «طبق» -> «طب» in «از طریق طبق سنتی», not in «طبق گفته»;
    * when the model cannot be asked, a limited fix is used as the user made it, and a `verify` fix only next to its own words.

    Returns (the changes made, in the shape of the vote's; the fixes the model refused: `{word, t, text, fix, p_old, p_new}`).
    A fix with a different number of words (one word turned into two) replaces the words and shares their time by length.
    """
    import learn

    tokens = [w.text for w in words]
    _, found = learn.apply_tokens(tokens, verify=True)
    if not found:
        return [], []
    tier = tiers.of_brain(language)

    def ask(site: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
        i, n = site["at"], site["n"]
        old, new = " ".join(_PUNCT.sub("", t) for t in tokens[i: i + n]), _PUNCT.sub("", site["right"])
        return (_word_ok(words, i, old, topic, ledger, language, "subtitle.memory.original", n),
                _word_ok(words, i, new, topic, ledger, language, "subtitle.memory.fix", n))

    def refuses(p_old: float, p_new: float) -> bool:
        return (p_old >= tier.veto_old and p_old - p_new >= tier.veto_gap) or (tier.veto_new is not None and p_new < tier.veto_new and p_old > p_new + 0.1)

    changes: List[Dict[str, Any]] = []
    refused: List[Dict[str, Any]] = []
    for site, (p_old, p_new) in sorted(zip(found, brain.together(ask, found)), key=lambda x: -x[0]["at"]):     # from the end, so indices stay valid
        i, n = site["at"], site["n"]
        asked = p_old is not None and p_new is not None
        verify = site.get("scope") == "verify"
        if (asked and (refuses(p_old, p_new) or (verify and not (p_new >= tier.approve_new and p_new - p_old >= tier.approve_lead)))) or (verify and not asked and not site.get("beside")):
            refused.append({"word": i, "t": round(words[i].start, 2), "text": " ".join(tokens[i: i + n]), "fix": site["right"],
                            "p_old": round(p_old, 3) if asked else None, "p_new": round(p_new, 3) if asked else None})
            continue
        span, new = words[i: i + n], site["right"].split()
        before, start, end = " ".join(w.text for w in span), span[0].start, span[-1].end
        weights = [max(1, len(t)) for t in new]
        t0, pieces = start, []
        for k, (tok, wt) in enumerate(zip(new, weights)):
            piece = (end - start) * wt / sum(weights)
            src = span[min(k, len(span) - 1)]
            pieces.append(replace(src, id=src.id if k < len(span) else f"{src.id}_L{k}", text=tok, start=round(t0, 3), end=round(t0 + piece, 3)))
            t0 += piece
        words[i: i + n] = pieces
        changes.append({"word": i, "t": round(start, 2), "before": before, "after": site["right"], "p": round(p_new if p_new is not None else 1.0, 3), "heard_by": ["your earlier fix"]})
    return changes[::-1], refused[::-1]


# ─────────────────────────────────────────────────────────────
# Reading the whole lesson again, knowing what it is about
# ─────────────────────────────────────────────────────────────
READ_LINE = 12          # words shown on one numbered line
READ_LINES = 4          # lines in one question: shown more than this the model stops noticing single words
READ_OPTIONS = 6        # same-sounding spellings of a doubted word that are judged
READ_SURE = 0.9         # one readout must be this sure of the replacement ...
READ_OK = 0.6           # ... while the replacement, judged on its own, is at least this likely right
READ_LEAD = 0.5         # judged alone, a replacement wins only this far ahead of the word that is there
READ_TWIN = 0.8         # the reader's own word, when it is pronounced exactly like the doubted one, needs this much ...
READ_TWIN_LEAD = 0.3    # ... and this lead (three things then agree: the reader, the sound and the judge)
_READ_SCHEMA = {"type": "object", "properties": {"words": {"type": "array", "maxItems": 12, "items": {
    "type": "object", "properties": {"line": {"type": "integer"}, "word": {"type": "string", "maxLength": 30}, "said": {"type": "string", "maxLength": 30}},
    "required": ["line", "word", "said"]}}}, "required": ["words"]}
_READ_SYSTEM = (
    "You proof-read the subtitles of a Persian talk. A machine wrote them from the sound, so every word SOUNDS like what was said, but some are the wrong "
    "word: a word from another subject that sounds the same (in a talk about food «قضاییت» is really «غذاییت», because «قضا» is about courts and «غذا» is food), "
    "a word with a same-sounding letter swapped (ق/غ، ض/ذ/ز/ظ، ص/س/ث، ط/ت، ح/ه، ع/ا), a word cut short or with a letter doubled, or two words run "
    "together or split in the wrong place. You are told what the talk is about. Read it as a listener who knows the subject and list the words that "
    "cannot be what the speaker said: `line` (the number in front of the line), `word` (ONE word copied exactly from that line) and `said` (the ONE word "
    "that was really said: it must sound almost the same as `word`). " + persian_voice.SPOKEN + " List only real mistakes; when every word fits, `words` is empty."
)


def second_read(words: List[WordData], topic: str, terms: List[str], ledger: Ledger, language: str, skip: Optional[set] = None,
                progress: Progress = None) -> List[Dict[str, Any]]:
    """Words nobody contested, read again by someone who knows what the lesson is about.

    The vote only looks at words two listeners wrote differently. A word they all wrote the same wrong way («قضاییت» in a
    lesson about food) is never questioned, and it is exactly the kind a reader catches at once: it sounds right and belongs
    to another subject. So the model reads the whole transcript with the topic and names such words and what was said
    instead. That answer is only a list of places to look. A replacement is used when all of this holds:

    * the named word is in the text (wherever it stands: the line number is not trusted) and was not already settled by
      the vote (`skip`);
    * the replacement sounds like it (`_plausible`) and is not the same word in its written form (`persian_voice`): what was
      said is kept as it was said;
    * the replacements tried are the model's own word and the doubted word re-spelled with same-sounding letters, and one
      of two readouts is sure of the replacement: asked to choose among them and the word that is there, the model gives
      it READ_SURE (and judged alone it is not worse than the word); or judged alone it is READ_SURE likely right and
      READ_LEAD ahead of the word that is there; or it is the word the reader named, it is pronounced exactly like the
      doubted one («قضاییت» / «غذاییت») and the judge prefers it by READ_TWIN_LEAD;
    * it is not the word with letters added or dropped at an end, nor its plural: both are then real words and the
      model's taste decides nothing.

    The model is also told what the user fixed by hand before and why (subtitle_notes.describe), so it looks for the same
    kind of mistake. A fix accepted in one place is not copied to others here; `propagate` does that, with its own check at every place.
    """
    lines = [(a, min(len(words), a + READ_LINE)) for a in range(0, len(words), READ_LINE)]
    changes: List[Dict[str, Any]] = []
    done = set(skip or ())
    habits = subtitle_notes.describe()
    about = (f"The talk is about: {topic or 'unknown'}." + (f" Words of its subject: {'، '.join(terms)}." if terms else "")
             + (f"\nWhat this user corrected by hand in earlier videos. These are hints about where to look, drawn from a few edits, and some are wrong: "
                f"name a word only when it cannot be right in its own sentence, never because a hint says so. {habits}" if habits else ""))

    def read(first: int) -> Any:
        text = "\n".join(f"{first + n + 1}. {' '.join(w.text for w in words[a:b])}" for n, (a, b) in enumerate(lines[first: first + READ_LINES]))
        return brain.ask_json(_READ_SYSTEM, about + "\n\n" + text, _READ_SCHEMA, temperature=0.0, max_tokens=700, language=language)[0]

    # Every block is read on its own (a block's words are only its own), so the blocks are read together; what the model
    # doubted is then gone through block by block as before.
    firsts = list(range(0, len(lines), READ_LINES))
    if progress:
        progress(0.0, "reading the subtitles again, knowing the subject")
    for first, data in zip(firsts, brain.together(read, firsts)):
        block = lines[first: first + READ_LINES]
        if progress:
            progress(first / max(1, len(lines)), "reading the subtitles again, knowing the subject")
        lo, hi = block[0][0], block[-1][1]
        for row in (data or {}).get("words", []) if isinstance(data, dict) else []:
            wrong, said = _PUNCT.sub("", str(row.get("word", ""))).strip(), _PUNCT.sub("", str(row.get("said", ""))).strip()
            if not wrong or " " in wrong:
                continue
            # The model's line numbers are often one off, so the word is looked for in everything it was shown. The same
            # word with a few more letters on its end («قضاییتی» after «قضاییت») is the same mistake.
            fw = _fold(wrong)
            for i in range(lo, hi):
                here = _fold(words[i].text)
                if i in done or not (here == fw or (len(fw) >= 4 and here.startswith(fw) and len(here) - len(fw) <= 3)):
                    continue
                done.add(i)
                original = _PUNCT.sub("", words[i].text)
                # What it may really be: the model's own answer when it sounds like the word, then the word re-spelled with
                # same-sounding letters (the model often knows a word is wrong without knowing the right one).
                options = [said + here[len(fw):]] if said and " " not in said and _plausible(wrong, said) else []
                named = bool(options)
                options += [v for v in sound_variants(original, READ_OPTIONS) if _fold(v) not in {_fold(o) for o in options}]
                options = [o for o in options if _fold(o) != here and not persian_voice.is_spoken_pair(original, o)]
                named = named and bool(options) and _fold(options[0]) == _fold(said + here[len(fw):])
                if not options:
                    continue
                context = (f"A Persian speech-recognition result from an informal spoken lesson. Topic: {topic or 'unknown'}.\n"
                           "The speaker talks casually (e.g. هستن، میتونه، اونها), so spoken forms are correct.\n"
                           f"Sentence with one uncertain word: {' '.join(w.text for w in words[max(0, i - 7): i])} [ ??? ] {' '.join(w.text for w in words[i + 1: i + 8])}")
                choice = brain.decide("subtitle.reread", f"w{i}", context, "Which option is the word that was really said? (right spelling, makes sense in this lesson)",
                                      [original] + options, ledger=ledger, language=language, note=f"{original} → {', '.join(options)}")
                p_old = _word_ok(words, i, original, topic, ledger, language, "subtitle.reread.original")
                if choice is None or p_old is None:
                    continue
                # Two readouts, each sharp where the other is blurry (see `vote`): the choice among spellings, and each
                # spelling judged alone. Only the choice's winner and the model's own word are worth judging.
                tried = [k for k in dict.fromkeys([choice.best - 1] + ([0] if named else [])) if k >= 0]
                for k in tried:
                    new, p_pick = options[k], choice.probs[k + 1]
                    if _affix_only(original, new) or _plural_only(original, new):
                        continue            # «ببرن» / «برن», «سیری» / «سیر», «رطوبات» / «رطوبت»: both are words, and the judge likes the shorter
                    p_new = _word_ok(words, i, new, topic, ledger, language, "subtitle.reread.candidate")
                    if p_new is None:
                        continue
                    twin = named and k == 0 and _phonetic_key(_fold(new)) == _phonetic_key(here)
                    if ((p_pick >= READ_SURE and p_new >= READ_OK and p_new >= p_old - 0.05) or (p_new >= READ_SURE and p_new - p_old >= READ_LEAD)
                            or (twin and p_new >= READ_TWIN and p_new - p_old >= READ_TWIN_LEAD)):
                        tail = re.search(r"[.,،؛:!؟?…]+$", words[i].text)
                        before = words[i].text
                        words[i].text = new + (tail.group(0) if tail else "")
                        changes.append({"word": i, "t": round(words[i].start, 2), "before": before, "after": words[i].text, "p": round(max(p_pick, p_new), 3),
                                        "heard_by": ["read again with the subject in mind"]})
                        break
    return changes


PAIR_SURE, PAIR_LEAD, PAIR_OLD = 0.9, 0.5, 0.5       # see `pair_read`
_PAIR_SCHEMA = {"type": "object", "properties": {"pairs": {"type": "array", "maxItems": 6, "items": {
    "type": "object", "properties": {"line": {"type": "integer"}, "words": {"type": "string", "maxLength": 40}, "said": {"type": "string", "maxLength": 40}},
    "required": ["line", "words", "said"]}}}, "required": ["pairs"]}
_PAIR_SYSTEM = (
    "You proof-read the subtitles of a Persian talk. A machine wrote them from the sound. Sometimes it hears two words in a row wrong TOGETHER: the "
    "sounds are right but the letters are shared out between the two words the wrong way, so neither is a word that fits (in a talk about salty food "
    "«شرو عور» is really «شور رو»: «غذاهای شور رو می‌پسندید»). You are told what the talk is about. List only such places: `line` (the number in front "
    "of the line), `words` (the TWO neighbouring words copied exactly from that line) and `said` (the TWO words that were really said; together they must "
    "sound almost the same as `words`). " + persian_voice.SPOKEN + " Two words that already make sense are never listed; when there is no such place, `pairs` is empty."
)


PAIR_SOUNDS = 0.75          # share of the sounds two pairs must have in common (see `_same_sounds`)


def _same_sounds(a: str, b: str) -> bool:
    """Are `a` and `b` made of nearly the same sounds, whatever their order? («شروعور» and «شوررو»: five of six.)"""
    from collections import Counter

    ka, kb = Counter(_phonetic_key(_fold(a))), Counter(_phonetic_key(_fold(b)))
    most = max(sum(ka.values()), sum(kb.values()))
    return most > 0 and sum((ka & kb).values()) / most >= PAIR_SOUNDS


def pair_read(words: List[WordData], topic: str, terms: List[str], ledger: Ledger, language: str, skip: Optional[set] = None) -> List[Dict[str, Any]]:
    """Two neighbouring words heard wrong together («شرو عور» for «شور رو»), which `second_read` cannot see: it looks at one
    word at a time, and here no single word has a same-sounding twin. The model reads the transcript as `second_read` does
    and names such pairs with what was said. As there, that is only a place to look; the two words are replaced when

    * the answer is two words for two words that stand next to each other, neither touched by an earlier step;
    * joined together, the new pair is made of the old one's sounds, in whatever order (`_same_sounds`: here letters have
      moved from one word to the other, which `_plausible`, made for one word, counts as a different word), and it is not the old pair re-spelled as
      written Persian (persian_voice.is_spoken_pair);
    * judged in its sentence, the old pair is unlikely to be right (under PAIR_OLD) and the new pair is PAIR_SURE likely
      and PAIR_LEAD ahead of it.

    The words keep their times: two words go, two come."""
    lines = [(a, min(len(words), a + READ_LINE)) for a in range(0, len(words), READ_LINE)]
    done = set(skip or ())
    about = f"The talk is about: {topic or 'unknown'}." + (f" Words of its subject: {'، '.join(terms)}." if terms else "")

    def read(first: int) -> Any:
        text = "\n".join(f"{first + n + 1}. {' '.join(w.text for w in words[a:b])}" for n, (a, b) in enumerate(lines[first: first + READ_LINES]))
        return brain.ask_json(_PAIR_SYSTEM, about + "\n\n" + text, _PAIR_SCHEMA, temperature=0.0, max_tokens=400, language=language)[0]

    changes: List[Dict[str, Any]] = []
    firsts = list(range(0, len(lines), READ_LINES))
    for first, data in zip(firsts, brain.together(read, firsts)):
        block = lines[first: first + READ_LINES]
        lo, hi = block[0][0], block[-1][1]
        for row in (data or {}).get("pairs", []) if isinstance(data, dict) else []:
            old = [_fold(t) for t in _PUNCT.sub(" ", str(row.get("words", ""))).split()]
            new = [t for t in _PUNCT.sub(" ", str(row.get("said", ""))).split()]
            if len(old) != 2 or len(new) != 2 or [_fold(t) for t in new] == old:
                continue
            i = next((k for k in range(lo, hi - 1) if [_fold(words[k].text), _fold(words[k + 1].text)] == old), None)
            if i is None or i in done or i + 1 in done:
                continue
            done.update((i, i + 1))
            if not _same_sounds("".join(old), "".join(new)) or all(persian_voice.is_spoken_pair(a, b) for a, b in zip(old, new)):
                continue
            shown_old = " ".join(_PUNCT.sub("", w.text) for w in words[i: i + 2])
            p_old, p_new = brain.together(lambda ask: ask(), [
                lambda: _word_ok(words, i, shown_old, topic, ledger, language, "subtitle.pair.original", 2),
                lambda: _word_ok(words, i, " ".join(new), topic, ledger, language, "subtitle.pair.candidate", 2)])
            if p_old is None or p_new is None or not (p_old < PAIR_OLD and p_new >= PAIR_SURE and p_new - p_old >= PAIR_LEAD):
                continue
            for k, text in enumerate(new):
                tail = re.search(r"[.,،؛:!؟?…]+$", words[i + k].text)
                before = words[i + k].text
                words[i + k].text = text + (tail.group(0) if tail else "")
                changes.append({"word": i + k, "t": round(words[i + k].start, 2), "before": before, "after": words[i + k].text, "p": round(p_new, 3),
                                "heard_by": ["two words read again together"]})
    return changes


# ─────────────────────────────────────────────────────────────
# Public entry
# ─────────────────────────────────────────────────────────────
_NOISE_WORDS = {"موسیقی", "music", "[music]", "(موسیقی)"}


def drop_noise_words(words: List[WordData]) -> List[WordData]:
    """Whisper writes «موسیقی» for noise and room tone at the very start and end of a recording: drop those."""
    lo, hi = 0, len(words)
    while lo < hi and _fold(words[lo].text) in {_fold(w) for w in _NOISE_WORDS}:
        lo += 1
    while hi > lo and (_fold(words[hi - 1].text) in {_fold(w) for w in _NOISE_WORDS} or (hi - 1 > lo and _fold(words[hi - 1].text) in {"در", "و"} and _fold(words[hi - 2].text) in {_fold(w) for w in _NOISE_WORDS})):
        hi -= 1
    return words[lo:hi]


def to_captions(words: List[WordData], pacing: str, language: str = "fa", memory: bool = True) -> List[Dict[str, Any]]:
    """Words -> studio caption dicts, then the rules pass (half-spaces, folded letters, repeated words, and the user's learned
    corrections unless `memory` is False because `memory_read` has already applied them)."""
    caps = segment_words_into_captions(words, mode=pacing, auto_emoji=False)
    as_dicts = [{"id": c.id, "start": c.start, "end": c.end, "text": c.text,
                 "words": [{"id": w.id, "text": w.text, "start": w.start, "end": w.end, "confidence": w.confidence,
                            "is_important": False, "custom_color": None, "emoji": None} for w in c.words]} for c in caps]
    fixed, _report = normalize_captions(as_dicts, language=language, memory=memory)
    return fixed


def still_unsure(unsure: List[Dict[str, Any]], captions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The unsure words still worth a look once the final subtitles exist.

    The rules pass in `to_captions` (and the user's learned corrections) can still change a word after the vote, e.g. «قضاهای» -> «غذاهای».
    When the final word is one of the other spellings a listener heard, the flag is settled and dropped (it would send the user to check
    a word that is already right); when it became something else, the flag stays with the word as it now reads. A word is matched by its
    start time (to 0.05 s), which the vote and the rules never change.
    """
    final = [(float(w.get("start", 0)), str(w.get("text", ""))) for c in captions for w in c.get("words") or []]
    out = []
    for u in unsure:
        here = [text for start, text in final if abs(start - float(u.get("t", -1))) < 0.05]
        if not here or any(_fold(text) == _fold(u.get("text", "")) for text in here):
            out.append(u)
            continue
        options = {_fold(o) for o in u.get("options", [])[1:]}
        if any(_fold(text) in options for text in here):
            continue                # a later pass chose what another listener heard: settled
        out.append({**u, "text": here[0]})      # changed to something nobody heard: still worth a look, as it now reads
    return out


def transcribe(clean_audio: Path, work: Path, options: Options, ledger: Ledger, progress: Progress = None, pacing: str = "balanced",
               source: Optional[Path] = None) -> Dict[str, Any]:
    """Full subtitle stage for a clean sound file (or any media with sound). See the module docstring for the method.

    `pacing` is how many words a caption holds: rapid 1-3, balanced 3-6, longform 6-9. `source` is the video the sound
    was taken from, so words the user added to its subtitles by hand are put back (said.py).
    """
    say = lambda f, m: progress and progress(f, m)
    work.mkdir(parents=True, exist_ok=True)
    language = options.language
    wav16 = _wav16(clean_audio, work / "asr16.wav")

    say(0.02, "listening to the recording")
    words, base_name, heard = routed_pass(wav16, work, language=language, source=source)
    if not words:
        return {"captions": [], "language": language, "topic": "", "terms": [], "sources": [base_name], "changes": [], "unsure": []}
    words = drop_noise_words(words)
    koochik = base_name == ctc.MODEL_ID
    sources = [base_name if koochik else f"whisper-{base_name}"]
    extra: List[Tuple[str, List[str]]] = []

    persian = catalog.get("whisper-large-v3-persian")
    if koochik and heard.get("second_text"):
        # Whisper already listened inside the first pass (ai/ctc.py took the word times and punctuation from it);
        # its text is also the second opinion on Koochik's words.
        sources.append(heard["second"])
        if options.two_pass:
            extra.append((heard["second"], [t for t in _PUNCT.sub(" ", heard["second_text"].replace(ZWNJ, " ")).split() if t]))
    elif not koochik and language == "fa" and options.two_pass and persian and catalog.is_installed(persian):
        say(0.2, "listening with the Persian Whisper")
        alt_tokens = whisper_text(wav16, size="persian-large-v3", language="fa")
        sources.append("whisper-persian")
        extra.append(("whisper-persian", alt_tokens))

    topic: Dict[str, Any] = {"topic": "", "terms": [], "model": ""}
    result_changes: List[Dict[str, Any]] = []
    unsure: List[Dict[str, Any]] = []
    memory_done, memory_refused = False, []
    if options.ai_correct and brain.available(language).get("ok"):
        say(0.35, "the AI model reads the talk")
        topic = topic_of(" ".join(w.text for w in words), language)
        cands: Dict[int, List[Tuple[str, str, int]]] = {}
        base_tokens = [w.text for w in words]

        if options.listen_check:
            say(0.45, "the AI model listens to every sentence")
            listened = listen_pass(wav16, words, language)
            if listened:          # a model that cannot hear (the 12B Gemma) writes nothing: it is not a listener of this job
                sources.append("gemma-audio")
            for (i, j), tokens in listened.items():
                for idx, (text, span) in candidates_for(base_tokens[i:j], tokens).items():
                    cands.setdefault(i + idx, []).append((text, "gemma-audio", span))
        for name, tokens in extra:
            # Align the whole transcripts at once: the other Whisper has its own segmentation.
            for idx, (text, span) in candidates_for(base_tokens, tokens).items():
                cands.setdefault(idx, []).append((text, name, span))

        say(0.7, "voting on contested words")
        result_changes, unsure = vote(words, cands, topic["topic"], ledger, language,
                                      progress=lambda f, m: say(0.7 + 0.1 * f, m), trusted=koochik)
        say(0.82, "repairing words that are clearly wrong")
        repaired = repair_unresolved(words, unsure, topic["topic"], ledger, language, bar=0.9 if koochik else 0.5)
        result_changes += repaired
        say(0.86, "reading the subtitles again, knowing the subject")
        result_changes += second_read(words, topic["topic"], topic["terms"], ledger, language, skip={c["word"] for c in result_changes} | {i for i, w in enumerate(words) if not w.text})
        result_changes += pair_read(words, topic["topic"], topic["terms"], ledger, language, skip={c["word"] for c in result_changes} | {i for i, w in enumerate(words) if not w.text})
        say(0.92, "applying confident fixes everywhere")
        result_changes += propagate(words, result_changes, topic["topic"], ledger, language)
        fixed = {c["word"] for c in result_changes}
        unsure = [u for u in unsure if u["word"] not in fixed]
        words = [w for w in words if w.text]          # words merged into their neighbour by the vote
        say(0.95, "checking what you fixed before against these subtitles")
        used, memory_refused = memory_read(words, topic["topic"], ledger, language)
        result_changes += used
        memory_done = True
    words = [w for w in words if w.text]          # words merged into their neighbour by the vote
    captions = to_captions(words, pacing, language, memory=not memory_done)
    unsure = still_unsure(unsure, captions)
    say(1.0, "subtitles ready")
    return {
        "captions": captions, "language": language, "topic": topic["topic"], "terms": topic["terms"], "model": topic.get("model", ""),
        "sources": sources, "changes": result_changes, "unsure": unsure, "memory_refused": memory_refused,
        "stats": {"words": len(words), "contested": len(result_changes) + len(unsure), "changed": len(result_changes), "unsure": len(unsure)},
    }
