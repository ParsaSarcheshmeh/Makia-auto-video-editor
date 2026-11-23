#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
text_normalizer.py — Post-transcription word repair ("Auto-Correct").

Faster-Whisper is a strong recogniser but on Persian speech it emits a
predictable class of errors:

  * Arabic letter forms instead of Persian ones   (ي / ك / ة / ۀ)
  * split ZWNJ compounds                          (می رود, کتاب ها)
  * homophone swaps                               (سوخبت ← صحبت, متزکر ← متذکر)
  * glued/trimmed suffixes                        (استفاد ← استفاده)
  * digit-script mixes                            (٠١٢ vs ۰۱۲ vs 012)
  * punctuation glued to every word               (سلام. چطوری.)
  * repetition loops on low-quality audio         (که که که که)
  * silence hallucinations                        (زیرنویس فارسی, ادامه دارد)

Two layers repair this:

1. RULES (always available, microseconds per caption, deterministic)
   ``normalize_captions()`` folds characters, repairs ZWNJ, cleans
   punctuation/digits, collapses repetition loops, applies the curated
   mishearing dictionary, optionally does phonetic repair of very
   low-confidence words, and remaps word timings after merges/splits.

2. AI PASS (optional, only when a local LLM endpoint is reachable)
   ``ai_normalize_captions()`` sends captions to an OpenAI-compatible
   chat endpoint — llama.cpp ``llama-server``, Ollama or LM Studio — and
   asks for a proofread word list per caption. Output is validated hard
   (line count, edit ratio, empty lines) and the original word is kept
   whenever the model misbehaves, so a bad model can never wreck a
   transcript.

Both layers preserve word-level timings: merges/splits are realigned with
``difflib.SequenceMatcher`` over the original token stream.

Endpoint configuration (first hit wins):
  SUBTITLE_LLM_URL      full base url of a hosted provider (none is built in)
  SUBTITLE_LLM_API_KEY  bearer token for the provider (sent as Authorization)
  SUBTITLE_LLM_MODEL    model name (llama.cpp ignores it, Ollama needs it)
  SUBTITLE_LLM_FALLBACK_MODEL  model tried if the primary chat call fails
  SUBTITLE_LLM_GGUF     .gguf used when auto-starting llama-server
  SUBTITLE_LLM_AUTOSTART=1  spawn llama-server with the GGUF when idle
  SUBTITLE_LLM_PORT     port for that server (default 8080)
  SUBTITLE_LLM_CTX      llama-server context size (default 4096)
  SUBTITLE_LLM_NGL      layers to offload; set 99 to use the GPU (default 0)
  OLLAMA_HOST           defaults to http://127.0.0.1:11434
"""
from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:  # httpx is only needed for the optional AI pass, never for the rules pass
    import httpx
except ImportError:  # pragma: no cover - keeps the rules engine dependency-free
    httpx = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LLM_MODELS_DIR = PROJECT_ROOT / "models" / "llm"

ZWNJ = "\u200c"

# ─────────────────────────────────────────────────────────────
# Character folding
# ─────────────────────────────────────────────────────────────
_AR_TO_FA = {
    "ي": "ی", "ى": "ی", "ﻯ": "ی", "ﻰ": "ی", "ۍ": "ی", "ې": "ی",
    "ك": "ک", "ﻙ": "ک", "ﻚ": "ک",
    "ة": "ه", "ۀ": "ه", "ﻩ": "ه", "ٱ": "ا",
    "أ": "ا", "إ": "ا", "ؤ": "و", "ئ": "ی", "ﯼ": "ی",
}
_TATWEEL_RE = re.compile("[\u0640]")
# Keep the Persian tanvin in common words (لطفاً، مثلاً، حتماً) — it is part of
# the spelling — but strip ordinary harakat.
_DIACRITICS_RE = re.compile("[\u064C-\u065F\u0670\u06D6-\u06ED\u0610-\u061A]")
_TANVIN_RE = re.compile("(?<!\u0627)\u064B")
_INVISIBLE_RE = re.compile("[\u200b\u200d\u200e\u200f\u202a-\u202e\ufeff]")
_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_ASCII_DIGITS = "0123456789"
_DIGIT_FOLD: Dict[str, str] = {}
for _p, _a, _e in zip(_PERSIAN_DIGITS, _ARABIC_DIGITS, _ASCII_DIGITS):
    _DIGIT_FOLD[_a] = _p          # ٠..٩ -> ۰..۹ (Persian script stays Persian)
    _DIGIT_FOLD[_e] = _p          # 0..9   -> ۰..۹ (Whisper mixes both)
    _DIGIT_FOLD[_p] = _p

_PERSIAN_LETTER_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
# Noise Whisper injects: music notes, arrows, decorative brackets.
_NOISE_RE = re.compile(r"[\u2669-\u266c\u2190-\u21ff\u2b00-\u2bff\U0001F000-\U0001FAFF]")
_WS_RE = re.compile(r"[ \t\u00a0]+")

# ─────────────────────────────────────────────────────────────
# ZWNJ repair
# ─────────────────────────────────────────────────────────────
# "می" as a standalone token is the progressive prefix in spoken Persian
# (the noun "می" = wine never appears bare in speech), so gluing it is safe.
_PREFIX_GLUE = {"می", "نمی", "بی", "نا"}
# Suffixes Whisper detaches even though Persian writes them joined.
_SUFFIX_GLUE = ("هایی", "های", "ها", "ترین", "تری", "تر")
# Guards: "بی" glues only when what follows can take it ("بیا", "بیست" cannot).
_PREFIX_BLOCKLIST = {"بیا", "بیام", "بیاد", "بیان", "بیست", "بیش", "بیل",
                     "بین", "بینی", "بیمار", "بیماری", "بیرون"}

# ─────────────────────────────────────────────────────────────
# Curated Whisper mishearings (high precision, only unambiguous forms).
# Keys are matched as whole words, or as the head of a ZWNJ compound.
# ─────────────────────────────────────────────────────────────
_MISHEARINGS: Dict[str, str] = {
    # -- observed in whisper-small Persian output on this machine --
    "ویدوی": "ویدیو", "ویدویو": "ویدیو", "ویدورو": "ویدیو رو",
    "سوخبت": "صحبت",
    "متزکر": "متذکر", "متزکرش": "متذکرش",
    "استفاد": "استفاده",
    "نقاحت": "نقاهت", "پرطغار": "پرتقال", "پرطغال": "پرتقال",
    "کتاختر": "کوتاه‌تر", "کوتاهتر": "کوتاه‌تر",
    "مواری": "مواردی", "رایت": "راحت", "بیدیم": "ببینیم",
    "مید": "معده", "ازیت": "اذیت", "اصیبی": "اسیدی",
    "آبیلیون": "آبلیمو", "آبیل": "آبلیمو", "آبیلم": "آبلیمو",
    "پنشتا": "پنج تا", "بیشون": "بنوشن", "بیتون": "بتون",
    "هتم": "حتماً", "نزمیان": "نیاز می‌دونید",
    # -- classic Persian spelling / whisper confusions --
    "ایشالله": "انشاءالله", "انشالله": "انشاءالله", "انشاالله": "انشاءالله",
    "متاسفانه": "متأسفانه", "متاسف": "متأسف",
    "لطفن": "لطفاً", "مثلا": "مثلاً", "دقیقن": "دقیقاً", "کاملن": "کاملاً",
    "تقریبن": "تقریباً", "واقعن": "واقعاً", "حتما": "حتماً",
    "احتمالا": "احتمالاً", "طبعا": "طبعاً", "قطعا": "قطعاً",
    "دکتور": "دکتر", "بفرماید": "بفرمایید",
    "میخام": "میخوام", "میخاستم": "میخواستم", "میخاست": "میخواست",
    "نمیخاست": "نمیخواست", "میخای": "میخوای", "میخاد": "میخواد",
    "هیچوقت": "هیچ‌وقت", "هیچکدام": "هیچ‌کدام", "هیچکس": "هیچ‌کس",
    "همینطور": "همین‌طور", "همینجور": "همین‌جور", "اینجور": "این‌جور",
    "اونجور": "اون‌جور", "چندوقت": "چند وقت", "یهوقت": "یه وقت",
    "بیخیال": "بی‌خیال",
}

# Word-boundary multi-token fixes applied on the caption text.
_PHRASE_FIXES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bبه\s+نظر\s+می\s*رسد\b"), "به نظر می‌رسد"),
    (re.compile(r"\bدر\s+واقع\b"), "در واقع"),
    (re.compile(r"\bبه\s+هر\s+حال\b"), "به هر حال"),
    (re.compile(r"\bبا\s+توجه\s+به\b"), "با توجه به"),
]

# Whisper silence/credit hallucinations. Flagged for review, and optionally
# dropped (drop_hallucinations) — never silently removed by default.
_HALLUCINATION_RE = re.compile(
    "(زیرنویس|زیر نویس|ترجمه توسط|تنظیم زیرنویس|ادامه دارد|ادامه بدید|"
    "ممنون از تماشا|تشکر از تماشا|لایک و سابسکرایب|سابسکرایب کنید|"
    "thanks for watching|subscribe|subtitles? by|caption)",
    re.IGNORECASE,
)

_CONF_LOW = 0.55          # below this a word is treated as "unsure"
_REPEAT_RUN = 3           # 3+ identical words in a row = decoder loop
_MAX_FIX_RATIO = 0.65     # reject an AI line that rewrites more than this
_MIN_TOKEN_KEEP = 0.5     # ...and one that drops more words than this


# ─────────────────────────────────────────────────────────────
# Rule helpers
# ─────────────────────────────────────────────────────────────
def fold_chars(text: str) -> str:
    """Fold Arabic forms/diacritics/digits onto the Persian canonical set."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _TATWEEL_RE.sub("", text)
    text = _DIACRITICS_RE.sub("", text)
    text = _TANVIN_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    if ZWNJ in text:
        # ZWNJ must never carry surrounding spaces: "می  رود" -> "می\u200cرود"
        text = re.sub(r"[ \t]*" + ZWNJ + r"[ \t]*", ZWNJ, text)
    for src, dst in _AR_TO_FA.items():
        if src in text:
            text = text.replace(src, dst)
    if any(ch in text for ch in _DIGIT_FOLD):
        text = "".join(_DIGIT_FOLD.get(ch, ch) for ch in text)
    return text


def _strip_token_noise(token: str) -> str:
    """Drop music notes/decorative glyphs and stray wrapper punctuation."""
    token = _NOISE_RE.sub("", token)
    token = token.strip("\"'\u00ab\u00bb()[]{}<>\u2018\u2019\u201c\u201d")
    return token.strip()


def _glue_prefixes(text: str) -> str:
    """Join detached progressive prefixes: "می رود" -> "می\u200cرود"."""
    words = text.split(" ")
    out: List[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in _PREFIX_GLUE and i + 1 < len(words):
            nxt = words[i + 1]
            if _PERSIAN_LETTER_RE.match(nxt[:1]) and not _LATIN_LETTER_RE.search(nxt):
                if w == "بی" and nxt in _PREFIX_BLOCKLIST:
                    out.extend([w, nxt])
                    i += 2
                    continue
                # "بی" is written joined (بیخیال), the others take a ZWNJ.
                out.append(f"{w}{ZWNJ}{nxt}" if w != "بی" else f"{w}{nxt}")
                i += 2
                continue
        out.append(w)
        i += 1
    return " ".join(out)


def _glue_suffixes(text: str) -> str:
    """Join detached plural/comparative suffixes: "کتاب ها" -> "کتاب\u200cها"."""
    words = text.split(" ")
    out: List[str] = []
    for w in words:
        if w in _SUFFIX_GLUE and out and _PERSIAN_LETTER_RE.search(out[-1]) \
                and not has_suffix(out[-1], w):
            out[-1] = f"{out[-1]}{ZWNJ}{w}"
            continue
        out.append(w)
    return " ".join(out)


def has_suffix(word: str, suffix: str) -> bool:
    """True when the word already carries the suffix (ها / تر / ...)."""
    return word.endswith(suffix) or word.endswith(ZWNJ + suffix)


def _collapse_repeats(text: str) -> str:
    """Kill decoder loops: a run of 3+ identical words collapses to one."""
    words = text.split(" ")
    out: List[str] = []
    i = 0
    total = len(words)
    while i < total:
        j = i
        while j + 1 < total and words[j + 1] == words[i]:
            j += 1
        if (j - i + 1) >= _REPEAT_RUN:
            out.append(words[i])
        else:
            out.extend(words[i:j + 1])
        i = j + 1
    return " ".join(out)


def _fix_punctuation(text: str) -> str:
    """Whisper appends punctuation to every word; keep it only where it reads."""
    text = re.sub(r"[ \t]+([،؛:!؟?.])", r"\1", text)
    text = re.sub(r"([،؛:!؟?])(?=[^\s\d])", r"\1 ", text)
    text = re.sub(r"([.])(?=[^\s\d])", r"\1 ", text)
    # A "." between two Persian letters is almost always Whisper noise.
    text = re.sub(r"([\u0600-\u06FF])\.(?=[\u0600-\u06FF])", r"\1 ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _apply_mishearings(text: str) -> Tuple[str, int]:
    """Replace known Whisper mishearings, including ZWNJ-compound heads."""
    fixes = 0
    for wrong, right in _MISHEARINGS.items():
        pattern = re.compile(r"(?<![\u0600-\u06FF])" + re.escape(wrong) + r"(?![\u0600-\u06FF])")
        new_text, n = pattern.subn(right, text)
        if n:
            fixes += n
            text = new_text
    for pattern, right in _PHRASE_FIXES:
        text, n = pattern.subn(right, text)
        fixes += n
    return text, fixes


def normalize_text_rules(text: str, aggressive: bool = False, memory: bool = True) -> Tuple[str, int]:
    """Full deterministic repair for one caption's text. `memory=False` leaves out the user's learned corrections: Auto Edit applies
    those itself, a place at a time, after the model has looked at each (auto/transcript.py `memory_read`)."""
    fixes = 0
    text = fold_chars(text)
    text = _strip_token_noise(text)
    original_words = text.split(" ")
    text = _glue_prefixes(text)
    text = _glue_suffixes(text)
    text = _collapse_repeats(text)
    text, n = _apply_mishearings(text)
    fixes += n
    # What the user has corrected by hand before (learn.py): the same mistake is fixed here the next time.
    try:
        import learn

        if memory:
            text, n = learn.apply_text(text)
            fixes += n
    except Exception:  # the memory is a helper: a damaged file must never stop the subtitles
        pass
    text = _fix_punctuation(text)
    text = _WS_RE.sub(" ", text).strip()
    if aggressive:
        text = _repair_confusions(text)
    if text != " ".join(original_words):
        fixes += 1
    return text, fixes


# Phonetic equivalence classes for Persian: Whisper confuses letters that
# sound identical much more often than it invents new words.
_PHONETIC_FOLD = str.maketrans({
    "ذ": "ز", "ض": "ز", "ظ": "ز", "ژ": "ژ",
    "ص": "س", "ث": "س",
    "ط": "ت",
    "ح": "ه",
    "ق": "غ",
    "ع": "ا", "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ئ": "ی", "ي": "ی", "ى": "ی",
})


def _phonetic_key(word: str) -> str:
    """Sound-alike key used to spot homophone misspellings."""
    w = fold_chars(word).strip(".,،؛:!؟?»«\"'").lower()
    w = re.sub(r"[^\u0600-\u06FFa-z]", "", w)
    w = w.replace(ZWNJ, "")
    return w.translate(_PHONETIC_FOLD)


# Frequently used Persian words that Whisper tends to mangle phonetically.
# Kept deliberately small and common so "correcting" is a safe operation.
_CONFUSION_TARGETS: Dict[str, str] = {}
for _w in (
    "استفاده", "صحبت", "متذکر", "موارد", "مقدار", "مطمئن", "اطلاعات", "اصلی",
    "مخصوص", "منظور", "محتوا", "واضح", "خاصیت", "ضرورت", "حقیقت", "طبیعت",
    "معجزه", "تجربه", "محاسبه", "مقایسه", "معنی", "قدرت", "قانون", "ساعت",
    "قواعد", "تعطیل", "تشخیص", "تصمیم", "تحقیق", "توجه", "توضیح", "حدود",
    "مصرف", "مساله", "حالت", "جواب", "سوال", "غلط", "صحیح", "مثال", "شکل",
    "قطره", "مقداری", "نقاهت", "پرتقال", "دکتر", "صحبت", "شخص", "حساب",
    "احساس", "اطمینان", "اضافه", "اعتماد", "انرژی", "اقدام", "تحلیل", "ترکیب",
    "تصویر", "تلاش", "ثبت", "حاضر", "حس", "خارج", "دفتر", "دقیقه", "راحت",
    "سریع", "سخت", "سطح", "سلامت", "شاید", "شرکت", "طبیعی", "ظاهر", "عادت",
    "عقب", "عمل", "علت", "غلظت", "قوی", "قطع", "کار", "کامل", "متخصص", "مرض",
    "مشکل", "مطلب", "معده", "ملاحظه", "ممنوع", "مناسب", "نوع", "وضع", "هفته",
) + ("بیمار", "بیماری", "درد", "درمان", "دارو", "غذا", "خواب", "ورزش", "آب"):
    _CONFUSION_TARGETS.setdefault(_phonetic_key(_w), _w)


def _repair_confusions(text: str) -> str:
    """Phonetic repair for words that are not recognisable Persian.

    Only words whose sound-alike key matches exactly one common word are
    rewritten, and never when the word itself already is Persian-plausible
    (it is absent from the target table).
    """
    if not _PERSIAN_LETTER_RE.search(text):
        return text
    tokens = text.split(" ")
    out: List[str] = []
    for tok in tokens:
        core = tok.strip(".,،؛:!؟?»«\"'()[]")
        if len(core) >= 3 and _PERSIAN_LETTER_RE.search(core):
            key = _phonetic_key(core)
            target = _CONFUSION_TARGETS.get(key)
            if target and target != core:
                # Re-attach the punctuation Whisper glued on.
                tok = tok.replace(core, target, 1)
        out.append(tok)
    return " ".join(out)


# ─────────────────────────────────────────────────────────────
# Timing-preserving remap
# ─────────────────────────────────────────────────────────────
def _remap_timings(
    orig_tokens: List[str],
    orig_spans: List[Tuple[float, float]],
    new_tokens: List[str],
) -> Tuple[List[Tuple[float, float]], List[Optional[int]]]:
    """Give every corrected token a time span plus its source token index.

    Merges ("می" + "رود" -> "می\u200cرود") and splits ("آبیل" -> "آب لیمو")
    are aligned with difflib; a replaced group's time window is split
    proportionally to token length so karaoke word-pop stays in sync.
    """
    spans: List[Optional[Tuple[float, float]]] = [None] * len(new_tokens)
    origin: List[Optional[int]] = [None] * len(new_tokens)
    matcher = difflib.SequenceMatcher(a=orig_tokens, b=new_tokens, autojunk=False)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                spans[j1 + k] = orig_spans[i1 + k]
                origin[j1 + k] = i1 + k
            continue

        if i1 < i2:
            seg_start = orig_spans[i1][0]
            seg_end = orig_spans[i2 - 1][1]
        else:  # pure insert: borrow the gap between the neighbours
            prev_end = orig_spans[i1 - 1][1] if i1 > 0 else 0.0
            next_start = orig_spans[i1][0] if i1 < len(orig_spans) else prev_end + 0.3
            seg_start = prev_end
            seg_end = max(next_start, prev_end + 0.05 * max(1, j2 - j1))

        weights = [max(1, len(t)) for t in new_tokens[j1:j2]]
        total_w = sum(weights) or 1
        span_total = max(0.06, seg_end - seg_start)
        cursor = seg_start
        for idx, weight in enumerate(weights):
            piece = span_total * weight / total_w
            spans[j1 + idx] = (round(cursor, 3), round(cursor + piece, 3))
            if i1 < i2:
                origin[j1 + idx] = i1 + min(idx, max(0, i2 - i1 - 1))
            cursor += piece

    last_end = 0.0
    for i, span in enumerate(spans):
        if span is None:
            spans[i] = (round(last_end, 3), round(last_end + 0.2, 3))
        last_end = float(spans[i][1])
    return [s for s in spans if s is not None], origin


# ─────────────────────────────────────────────────────────────
# Public rules API
# ─────────────────────────────────────────────────────────────
def normalize_captions(
    captions: List[Dict[str, Any]],
    language: str = "fa",
    aggressive: bool = False,
    drop_hallucinations: bool = False,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    memory: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Rules-only repair over caption dicts: fast, offline, deterministic. `memory=False`: without the learned corrections (see
    `normalize_text_rules`)."""
    report: Dict[str, Any] = {
        "engine": "rules",
        "language": language,
        "captions_in": len(captions),
        "captions_out": 0,
        "words_before": 0,
        "words_after": 0,
        "captions_changed": 0,
        "suspect_hallucinations": [],
        "changes": [],
    }
    out_captions: List[Dict[str, Any]] = []
    total = max(1, len(captions))

    for cap_index, cap in enumerate(captions):
        cap_id = str(cap.get("id") or f"cap_{cap_index + 1:04d}")
        tokens: List[str] = []
        spans: List[Tuple[float, float]] = []
        probs: List[float] = []
        flags: List[Dict[str, Any]] = []
        for w in (cap.get("words") or []):
            token = _strip_token_noise(fold_chars(str(w.get("text") or "")))
            if not token:
                continue
            tokens.append(token)
            spans.append((float(w.get("start") or 0.0), float(w.get("end") or 0.0)))
            try:
                probs.append(float(w.get("confidence", 1.0)))
            except (TypeError, ValueError):
                probs.append(1.0)
            flags.append({
                "is_important": bool(w.get("is_important")),
                "emoji": w.get("emoji"),
                "custom_color": w.get("custom_color"),
            })

        if not tokens:
            fallback = _strip_token_noise(fold_chars(str(cap.get("text") or "")))
            if not fallback:
                continue
            tokens = fallback.split(" ")
            spans = [(float(cap.get("start") or 0.0), float(cap.get("end") or 0.0))] * len(tokens)
            probs = [1.0] * len(tokens)
            flags = [{} for _ in tokens]

        before_text = " ".join(tokens)
        fixed_text, _ = normalize_text_rules(before_text, aggressive=aggressive, memory=memory)
        new_tokens = [t for t in fixed_text.split(" ") if t] or tokens

        new_spans, origin = _remap_timings(tokens, spans, new_tokens)
        report["words_before"] += len(tokens)
        report["words_after"] += len(new_tokens)

        out_words: List[Dict[str, Any]] = []
        for i, (tok, span) in enumerate(zip(new_tokens, new_spans)):
            src = origin[i]
            conf = probs[src] if (src is not None and src < len(probs)) else 1.0
            flag = flags[src] if (src is not None and src < len(flags)) else {}
            out_words.append({
                "id": f"{cap_id}_w{i + 1}",
                "text": tok,
                "start": round(float(span[0]), 3),
                "end": round(float(span[1]), 3),
                "confidence": round(min(1.0, max(0.0, conf)), 2),
                "is_important": bool(flag.get("is_important")) or None,
                "custom_color": flag.get("custom_color"),
                "emoji": flag.get("emoji"),
            })

        after_text = " ".join(new_tokens)
        if after_text != before_text:
            report["captions_changed"] += 1
            if len(report["changes"]) < 200:
                report["changes"].append({
                    "caption_id": cap_id,
                    "before": before_text,
                    "after": after_text,
                })

        if _HALLUCINATION_RE.search(after_text):
            report["suspect_hallucinations"].append(cap_id)
            if drop_hallucinations:
                continue

        out_captions.append({
            "id": cap_id,
            "start": round(float(cap.get("start") or 0.0), 3),
            "end": round(float(cap.get("end") or 0.0), 3),
            "text": after_text,
            "words": out_words,
        })

        if progress_callback and cap_index % 25 == 0:
            progress_callback({
                "stage": "normalizing",
                "percent": round(min(99.0, 5.0 + (cap_index + 1) / total * 40.0), 1),
            })

    report["captions_out"] = len(out_captions)
    return out_captions, report


# ─────────────────────────────────────────────────────────────
# AI layer — OpenAI-compatible local LLM (llama.cpp / Ollama / LM Studio)
# ─────────────────────────────────────────────────────────────
_LLM_CACHE: Dict[str, Any] = {"ts": 0.0, "endpoint": None, "checked": False}
_LLM_LOCK = threading.Lock()
_LLM_START_ATTEMPTED = False
_LLM_PROBE_TTL = 20.0          # seconds a probe result stays valid
_LLM_TIMEOUT = float(os.environ.get("SUBTITLE_LLM_TIMEOUT", "120"))
_LLM_PROBE_TIMEOUT = float(os.environ.get("SUBTITLE_LLM_PROBE_TIMEOUT", "8"))

# A hosted OpenAI-compatible provider is never built in: its address and key are personal and would ship with every copy
# of the studio. It comes from the AI Models tab (ai_settings.json, readable by this user only) or, for the older probing
# below, from SUBTITLE_LLM_URL / SUBTITLE_LLM_API_KEY / SUBTITLE_LLM_MODEL in the environment.


def _configured_api_key() -> str:
    """Bearer token for SUBTITLE_LLM_URL (empty when none is set)."""
    return (os.environ.get("SUBTITLE_LLM_API_KEY") or "").strip()


def _auth_headers(api_key: Optional[str]) -> Dict[str, str]:
    """Authorization header for OpenAI-compatible providers that need a key."""
    key = (api_key or "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def _candidates() -> List[Tuple[str, str, str]]:
    """(base url, engine label, api key) candidates, best first."""
    out: List[Tuple[str, str, str]] = []
    key = _configured_api_key()
    # Configured provider first (SUBTITLE_LLM_URL), with its bearer key so remote auth works.
    primary = (os.environ.get("SUBTITLE_LLM_URL") or "").rstrip("/")
    if primary:
        out.append((primary, "custom", key))
    # Local engines remain as fallbacks if the provider is unreachable.
    out.append(("http://127.0.0.1:8080/v1", "llama.cpp", ""))
    # A server we autostarted on a custom port must stay discoverable after the
    # probe cache expires, otherwise the AI pass silently disappears.
    autostart_port = os.environ.get("SUBTITLE_LLM_PORT")
    if autostart_port and autostart_port != "8080":
        out.append((f"http://127.0.0.1:{autostart_port}/v1", "llama.cpp", ""))
    host = os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
    if not host.startswith("http"):
        host = "http://" + host
    out.append((host.rstrip("/") + "/v1", "ollama", ""))
    out.append(("http://127.0.0.1:1234/v1", "lmstudio", ""))
    return out


def _find_gguf() -> Optional[Path]:
    """Locate an instruct GGUF: SUBTITLE_LLM_GGUF, else models/llm/*.gguf."""
    env = os.environ.get("SUBTITLE_LLM_GGUF")
    if env:
        candidate = Path(env).expanduser()
        if candidate.is_file():
            return candidate
    if LLM_MODELS_DIR.is_dir():
        models = sorted(LLM_MODELS_DIR.glob("*.gguf"))
        if models:
            return models[0]
    return None


def _autostart_llama_server() -> Optional[Dict[str, Any]]:
    """Spawn llama-server for a local GGUF once, then wait for its /v1/models."""
    global _LLM_START_ATTEMPTED
    with _LLM_LOCK:
        if _LLM_START_ATTEMPTED:
            return None
        _LLM_START_ATTEMPTED = True

    gguf = _find_gguf()
    if gguf is None:
        return None
    binary = shutil.which("llama-server") or str(Path.home() / ".local" / "bin" / "llama-server")
    if not Path(binary).exists():
        return None

    port = int(os.environ.get("SUBTITLE_LLM_PORT", "8080"))
    cmd = [
        str(binary), "-m", str(gguf),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", os.environ.get("SUBTITLE_LLM_CTX", "4096"),
        "-ngl", os.environ.get("SUBTITLE_LLM_NGL", "0"),
        "--jinja",
    ]
    try:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        return None

    base = f"http://127.0.0.1:{port}/v1"
    deadline = time.time() + float(os.environ.get("SUBTITLE_LLM_BOOT_TIMEOUT", "90"))
    while time.time() < deadline:
        try:
            res = httpx.get(base + "/models", timeout=2.0)
            if res.status_code == 200:
                return {"base_url": base, "engine": "llama.cpp", "model": "local", "api_key": ""}
        except Exception:
            pass
        time.sleep(1.5)
    return None


def detect_llm_endpoint(force: bool = False) -> Optional[Dict[str, Any]]:
    """Return the first reachable chat endpoint, cached for _LLM_PROBE_TTL."""
    now = time.time()
    with _LLM_LOCK:
        fresh = _LLM_CACHE["checked"] and (now - float(_LLM_CACHE["ts"])) < _LLM_PROBE_TTL
        if fresh and not force:
            return _LLM_CACHE["endpoint"]

    endpoint: Optional[Dict[str, Any]] = None
    for base, engine, api_key in _candidates():
        try:
            res = httpx.get(
                base + "/models",
                headers=_auth_headers(api_key),
                timeout=_LLM_PROBE_TIMEOUT,
            )
            if res.status_code != 200:
                continue
            # Prefer an explicitly configured model, then our curated default,
            # and only fall back to the provider's first listed model. Hosted
            # aggregators expose 1000+ ids, so never blindly pick data[0].
            model = os.environ.get("SUBTITLE_LLM_MODEL") or ""
            if not model:
                try:
                    items = (res.json() or {}).get("data") or []
                    model = str(items[0].get("id")) if items else ""
                except Exception:
                    model = ""
            # Secondary model tried only if the primary chat call fails.
            fallback = os.environ.get("SUBTITLE_LLM_FALLBACK_MODEL") or ""
            endpoint = {
                "base_url": base,
                "engine": engine,
                "model": model or "local",
                "fallback_model": fallback,
                "api_key": api_key,
            }
            break
        except Exception:
            continue

    if endpoint is None and os.environ.get("SUBTITLE_LLM_AUTOSTART", "0") == "1":
        endpoint = _autostart_llama_server()

    with _LLM_LOCK:
        _LLM_CACHE.update({"ts": now, "endpoint": endpoint, "checked": True})
    return endpoint


def _hub_target(language: str):
    """The AI Models route for the `verify` task, or None to use the older probing below.

    None means "fall back to endpoint probing", so projects that only ever
    configured the hosted provider keep working unchanged. Precedence:
    a route chosen by hand in the AI Models tab, then an explicit
    SUBTITLE_LLM_URL environment override, then automatic routing.
    """
    try:
        from ai import router, store
        route = store.get_routes().get("verify", {})
        if os.environ.get("SUBTITLE_LLM_URL") and route.get("source", "auto") == "auto":
            return None
        return router.resolve("verify", language)
    except Exception:
        return None


def ai_status(force: bool = False, language: str = "fa") -> Dict[str, Any]:
    """Capability probe for the UI (never raises)."""
    hub = _hub_target(language)
    if hub is not None:
        return {
            "available": True, "engine": hub.kind, "model": hub.label, "endpoint": hub.kind,
            "local_gguf": None, "autostart_enabled": False, "via_hub": True, "warning": hub.warning,
        }
    endpoint = detect_llm_endpoint(force=force)
    gguf = _find_gguf()
    return {
        "available": bool(endpoint),
        "engine": (endpoint or {}).get("engine"),
        "model": (endpoint or {}).get("model"),
        "endpoint": (endpoint or {}).get("base_url"),
        "local_gguf": str(gguf) if gguf else None,
        "autostart_enabled": os.environ.get("SUBTITLE_LLM_AUTOSTART", "0") == "1",
    }


_SYSTEM_PROMPT = (
    "You are a meticulous Persian (Farsi) subtitle proofreader. The lines you "
    "receive come from an automatic speech-to-text engine, so they contain "
    "listening mistakes. Your only job is to type out each line the way it was "
    "actually spoken, correcting recognition errors.\n"
    "\n"
    "FIX these problems:\n"
    "- Misheard / homophone words (e.g. «صابون» heard as «سابون», «هستش» vs «هست»), "
    "and words wrongly split or joined.\n"
    "- Wrong or missing spacing and half-space (ZWNJ): «می روم»→«می‌روم», "
    "«کتابها»→«کتاب‌ها», «نمی دانم»→«نمی‌دانم».\n"
    "- Arabic look-alike letters that should be Persian: ك→ک, ي→ی, and stray "
    "diacritics/tatweel.\n"
    "- Obvious spelling mistakes and duplicated stutter words «من من رفتم»→«من رفتم».\n"
    "- Light sentence-final punctuation only when it is clearly missing.\n"
    "\n"
    "NEVER do these:\n"
    "- Never translate to another language or change the language.\n"
    "- Never paraphrase, summarise, shorten, expand or reorder words.\n"
    "- Never add or remove information, opinions or emojis.\n"
    "- Never turn casual/colloquial speech into formal Persian (keep «میخوام», "
    "«چیه», «آره» as they are — only fix genuine spelling).\n"
    "- Never rename people, places, brands or products.\n"
    "- Keep numbers, dates, English words and technical terms exactly as written.\n"
    "\n"
    "If a line is already correct, type it back unchanged. Preserve the exact "
    "number of lines and their order. Reply with ONLY the numbered corrected "
    "lines in the format `n. <corrected line>` — no notes, no explanations, no "
    "extra blank lines."
)



# How a model is told about the user's earlier hand corrections. They are hints drawn from a few edits by a model, some of them
# wrong, so the model must check each against the line in front of it (a memory that is obeyed blindly spreads its mistakes).
_HABITS_INTRO = (
    "Notes from this user's earlier hand corrections. They are HINTS, not orders, and some are wrong. Use a hint only where this very line shows the "
    "same problem. A word that is already a normal Persian word and fits its sentence stays as it is, whatever a hint says. Never write a word you are "
    "not sure is a real Persian word. Hints:"
)


def _system_prompt() -> str:
    """The proof-reader's instructions, with the reminder of what spoken Persian looks like (persian_voice.py) and what this
    user has fixed by hand before and why (subtitle_notes.py). Both are read fresh on every request."""
    try:
        import persian_voice
        import subtitle_notes

        habits = subtitle_notes.describe()
        return (_SYSTEM_PROMPT + "\n\n" + persian_voice.SPOKEN
                + (f"\n\n{_HABITS_INTRO} {habits}" if habits else ""))
    except Exception:
        return _SYSTEM_PROMPT


_LINE_RE = re.compile(r"^\s*(\d+)\s*[.)\-:]\s*(.+?)\s*$")


def _user_prompt(lines: List[str]) -> str:
    numbered = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(lines))
    return (
        "Correct the speech-to-text errors in the following Persian subtitle "
        "lines and type out the corrected text. Keep the same number of lines, "
        "the same order, and the same wording except where a word was clearly "
        "misheard or misspelled.\n"
        "Output every line as `n. <corrected line>` and nothing else.\n\n"
        f"{numbered}"
    )


def _chat_once(endpoint: Dict[str, Any], model: str, lines: List[str]) -> Optional[str]:
    """One OpenAI-compatible chat completion for a specific model; None on failure."""
    url = str(endpoint["base_url"]).rstrip("/") + "/chat/completions"
    payload = {
        "model": model or "local",
        "messages": [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": _user_prompt(lines)},
        ],
        "temperature": 0.0,
        "top_p": 0.9,
        "stream": False,
    }
    try:
        res = httpx.post(
            url,
            json=payload,
            headers=_auth_headers(endpoint.get("api_key")),
            timeout=_LLM_TIMEOUT,
        )
        if res.status_code != 200:
            return None
        data = res.json() or {}
        choices = data.get("choices") or [{}]
        content = (choices[0].get("message") or {}).get("content")
        return content if (content and content.strip()) else None
    except Exception:
        return None


def _chat(endpoint: Dict[str, Any], lines: List[str]) -> Optional[str]:
    """Try the primary model, then the configured fallback model."""
    primary = endpoint.get("model") or "local"
    reply = _chat_once(endpoint, primary, lines)
    if reply is not None:
        return reply
    fallback = endpoint.get("fallback_model") or ""
    if fallback and fallback != primary:
        return _chat_once(endpoint, fallback, lines)
    return None


def _hub_chat(lines: List[str], language: str, report: Dict[str, Any]) -> Optional[str]:
    """One proofreading request through the AI Models routing; None on failure."""
    try:
        from ai import llm
        return llm.complete("verify", _system_prompt(), _user_prompt(lines), language=language,
                            temperature=0.0, max_tokens=1500).text or None
    except Exception as exc:
        report["error"] = str(exc)
        return None


def _parse_numbered(reply: str, count: int) -> Optional[List[Optional[str]]]:
    """Extract `n. text` lines. Missing lines stay None (original is kept)."""
    if not reply:
        return None
    found: Dict[int, str] = {}
    for raw in reply.splitlines():
        match = _LINE_RE.match(raw.strip())
        if not match:
            continue
        idx = int(match.group(1)) - 1
        text = match.group(2).strip().strip("`").strip('"').strip()
        if 0 <= idx < count and text:
            found.setdefault(idx, text)
    if len(found) < max(1, count // 2):
        return None
    return [found.get(i) for i in range(count)]


def _rebuild_caption(cap: Dict[str, Any], cap_id: str, new_text: str) -> Dict[str, Any]:
    """Apply corrected text to a caption, realigning word timings/flags."""
    tokens: List[str] = []
    spans: List[Tuple[float, float]] = []
    flags: List[Dict[str, Any]] = []
    for w in (cap.get("words") or []):
        token = str(w.get("text") or "").strip()
        if not token:
            continue
        tokens.append(token)
        spans.append((float(w.get("start") or 0.0), float(w.get("end") or 0.0)))
        flags.append({
            "confidence": w.get("confidence", 1.0),
            "is_important": w.get("is_important"),
            "emoji": w.get("emoji"),
            "custom_color": w.get("custom_color"),
        })

    new_tokens = [t for t in new_text.split(" ") if t]
    if not new_tokens:
        new_tokens = tokens
    if not tokens:
        span = (float(cap.get("start") or 0.0), float(cap.get("end") or 0.0))
        tokens = new_tokens
        spans = [span] * len(tokens)
        flags = [{} for _ in tokens]

    new_spans, origin = _remap_timings(tokens, spans, new_tokens)
    words: List[Dict[str, Any]] = []
    for i, (tok, span) in enumerate(zip(new_tokens, new_spans)):
        src = origin[i]
        flag = flags[src] if (src is not None and src < len(flags)) else {}
        words.append({
            "id": f"{cap_id}_w{i + 1}",
            "text": tok,
            "start": round(float(span[0]), 3),
            "end": round(float(span[1]), 3),
            "confidence": flag.get("confidence", 1.0),
            "is_important": flag.get("is_important"),
            "custom_color": flag.get("custom_color"),
            "emoji": flag.get("emoji"),
        })
    return {
        "id": cap_id,
        "start": round(float(cap.get("start") or 0.0), 3),
        "end": round(float(cap.get("end") or 0.0), 3),
        "text": " ".join(new_tokens),
        "words": words,
    }


def _safe_ai_line(before: str, after: str) -> bool:
    """Reject an AI line that rewrites too much (translation/hallucination).

    Character similarity alone is not enough on long captions, so a proofread
    must also keep at least half of the original words: repairs swap a couple of
    tokens, rewrites drop most of them.
    """
    before_c = (before or "").strip()
    after_c = (after or "").strip()
    if not after_c:
        return False
    if len(after_c) > len(before_c) * 2 + 20 or len(after_c) < len(before_c) * 0.4:
        return False
    before_tokens = before_c.split()
    if before_tokens:
        # Compare content, not layout: spacing and half-space (ZWNJ) repairs are
        # exactly what we want the AI to make, so «می خوام»→«می‌خوام» must not
        # count as dropped words. Fold Arabic/Persian look-alikes and strip
        # spaces+ZWNJ from the corrected line, then treat an original word as
        # kept when it survives inside that normalised text.
        after_flat = fold_chars(after_c).replace(ZWNJ, "").replace(" ", "")
        kept = sum(
            1 for token in before_tokens
            if fold_chars(token).replace(ZWNJ, "") in after_flat
        )
        if kept / len(before_tokens) < _MIN_TOKEN_KEEP:
            return False
    ratio = difflib.SequenceMatcher(a=before_c, b=after_c, autojunk=False).ratio()
    return ratio >= (1.0 - _MAX_FIX_RATIO)


def ai_normalize_captions(
    captions: List[Dict[str, Any]],
    language: str = "fa",
    batch_size: int = 8,
    max_batch_chars: int = 1200,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Context-aware repair with a local LLM. Never raises; worst case is a no-op."""
    report: Dict[str, Any] = {
        "engine": "ai",
        "available": False,
        "used": False,
        "batches": 0,
        "captions_total": len(captions),
        "captions_fixed": 0,
        "lines_rejected": 0,
        "model": None,
        "endpoint": None,
        "error": None,
    }
    hub = _hub_target(language)
    endpoint = None if hub is not None else detect_llm_endpoint()
    if hub is None and not endpoint:
        report["error"] = "no LLM endpoint reachable (provider + local fallbacks all failed)"
        return captions, report

    if hub is not None:
        report.update({"available": True, "used": True, "model": hub.label, "endpoint": hub.kind})
    else:
        report.update({
            "available": True,
            "used": True,
            "model": endpoint.get("model"),
            "endpoint": endpoint.get("base_url"),
        })

    work: List[Dict[str, Any]] = [dict(c) for c in captions]
    total = max(1, len(work))
    index = 0
    processed = 0

    while index < len(work):
        batch: List[int] = []
        chars = 0
        while index < len(work) and len(batch) < max(1, batch_size):
            text = str(work[index].get("text") or "")
            if batch and chars + len(text) > max_batch_chars:
                break
            chars += len(text)
            batch.append(index)
            index += 1

        lines = [str(work[i].get("text") or "") for i in batch]
        if not any(lines):
            processed += len(batch)
            continue

        if hub is not None:
            reply = _hub_chat(lines, language, report)
        else:
            reply = _chat(endpoint, lines)
        report["batches"] += 1
        parsed = _parse_numbered(reply or "", len(lines)) if reply else None

        if parsed:
            for slot, cap_index in enumerate(batch):
                fixed_line = parsed[slot]
                if not fixed_line or not _safe_ai_line(lines[slot], fixed_line):
                    if fixed_line:
                        report["lines_rejected"] += 1
                    continue
                cap = work[cap_index]
                cap_id = str(cap.get("id") or f"cap_{cap_index + 1:04d}")
                if fixed_line.strip() != lines[slot].strip():
                    work[cap_index] = _rebuild_caption(cap, cap_id, fixed_line)
                    report["captions_fixed"] += 1
        else:
            report["lines_rejected"] += len(batch)

        processed += len(batch)
        if progress_callback:
            progress_callback({
                "stage": "ai_normalizing",
                "percent": round(min(99.0, 45.0 + processed / total * 50.0), 1),
                "batches": report["batches"],
                "captions_fixed": report["captions_fixed"],
            })

    return work, report


def auto_normalize_captions(
    captions: List[Dict[str, Any]],
    language: str = "fa",
    use_ai: bool = False,
    aggressive: bool = False,
    drop_hallucinations: bool = False,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Rules pass first (always), then the optional LLM pass on top of it."""
    fixed, rules_report = normalize_captions(
        captions,
        language=language,
        aggressive=aggressive,
        drop_hallucinations=drop_hallucinations,
        progress_callback=progress_callback,
    )
    if not use_ai:
        return fixed, {"rules": rules_report, "ai": {"engine": "ai", "used": False}}
    ai_fixed, ai_report = ai_normalize_captions(
        fixed, language=language, progress_callback=progress_callback
    )
    return ai_fixed, {"rules": rules_report, "ai": ai_report}

