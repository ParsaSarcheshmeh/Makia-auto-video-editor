"""AI for subtitles: verify the text, choose words to emphasize, translate.

All three work on the studio's caption dicts
`{"id", "start", "end", "text", "words": [{"text","start","end","confidence",
"is_important","custom_color","emoji"}]}` and return new captions without
touching the input.

The pattern in each feature is the same: **algorithms do what algorithms do
well, the model only decides what needs judgement.**

verify     Cheap checks (word confidence, repeated words, reading speed,
           known Whisper "credit" hallucinations, script mixing) mark the
           suspicious captions. Only those go to the model, with their
           neighbours as context, and every proposed fix must pass the same
           safety gate as Auto-Correct (it may repair, not rewrite).
emphasize  A scorer built from word rarity, numbers, brand-like tokens and the
           real loudness/length of each spoken word in the audio picks
           candidates offline. A model, if available, chooses by meaning; its
           picks are validated against the caption's real words.
translate  Subtitle fragments are 1-3 words, which translate badly alone. So
           captions are merged into sentences, each sentence is translated
           once, then the translation is spread back over the original
           caption windows by time.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import clients, llm, router

Progress = Optional[Callable[[Dict[str, Any]], None]]

LANG_NAMES = {
    "en": "English", "fa": "Persian", "ar": "Arabic", "tr": "Turkish", "ru": "Russian", "fr": "French",
    "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "hi": "Hindi", "ur": "Urdu", "id": "Indonesian", "vi": "Vietnamese", "th": "Thai",
    "nl": "Dutch", "pl": "Polish", "uk": "Ukrainian", "he": "Hebrew", "sv": "Swedish", "cs": "Czech",
    "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "ms": "Malay", "bn": "Bengali", "fil": "Filipino",
}
# Scripts written without spaces between words.
_NO_SPACE = {"zh", "ja", "th"}

_PUNCT = ".,!?؟،؛:;\"'«»()[]{}…-–—*"
_ZWNJ = "‌"


def lang_name(code: str) -> str:
    return LANG_NAMES.get((code or "").split("-")[0].lower(), code or "the original language")


def _norm(word: str) -> str:
    """Comparable form of a word: no punctuation, no half-space, lower case, Arabic look-alikes folded."""
    w = unicodedata.normalize("NFKC", word).strip(_PUNCT + " ").replace(_ZWNJ, "").lower()
    return w.replace("ي", "ی").replace("ك", "ک")


def _progress(cb: Progress, **data: Any) -> None:
    if cb:
        cb(data)


# ─────────────────────────────────────────────────────────────
# 1. VERIFY
# ─────────────────────────────────────────────────────────────
# Phrases Whisper invents on silence or music. Matching one means the caption
# is almost certainly not speech.
_HALLUCINATIONS = (
    "ترجمه و زیرنویس", "زیرنویس از", "زیرنویس توسط", "اشتراک بگذارید", "لایک و سابسکرایب",
    "thanks for watching", "thank you for watching", "please subscribe", "subtitles by", "amara.org",
    "like and subscribe", "see you in the next video",
)

LOW_CONFIDENCE = 0.45
MAX_CHARS_PER_SECOND = 22.0


def check_captions(captions: List[Dict[str, Any]], language: str = "fa") -> List[Dict[str, Any]]:
    """Cheap, model-free checks. Returns `[{id, issues: [...], weak: [word idx], score}]`.

    `score` is 0 (fine) .. 1 (very suspicious) and decides the order in which
    the model looks at captions. Only captions with at least one issue appear.
    """
    out: List[Dict[str, Any]] = []
    for i, cap in enumerate(captions):
        words = cap.get("words") or []
        text = str(cap.get("text") or "")
        issues: List[str] = []
        weak = [k for k, w in enumerate(words) if float(w.get("confidence", 1.0) or 1.0) < LOW_CONFIDENCE]
        score = 0.0
        if weak:
            issues.append("uncertain_words")
            score += min(0.6, 0.2 * len(weak))
        norms = [_norm(w.get("text", "")) for w in words]
        run = 1
        for a, b in zip(norms, norms[1:]):
            run = run + 1 if a and a == b else 1
            if run >= 3:
                issues.append("repeated_word")
                score += 0.5
                break
        if i and _norm(text) and _norm(text) == _norm(str(captions[i - 1].get("text") or "")):
            issues.append("repeats_previous")
            score += 0.4
        duration = max(0.01, float(cap.get("end", 0)) - float(cap.get("start", 0)))
        if len(text) / duration > MAX_CHARS_PER_SECOND and len(text) > 8:
            issues.append("too_fast")
            score += 0.2
        lowered = text.lower()
        if any(h in lowered for h in _HALLUCINATIONS):
            issues.append("likely_hallucination")
            score += 0.9
        if language == "fa":
            if re.search(r"[يك]", text):
                issues.append("arabic_letters")
                score += 0.2
            if re.search(r"[A-Za-z]{3,}", text) and not re.search(r"[A-Za-z]{3,}", " ".join(str(c.get("text", "")) for c in captions[max(0, i - 3):i])):
                issues.append("unexpected_latin")
                score += 0.15
        if issues:
            out.append({"id": cap.get("id"), "index": i, "issues": issues, "weak": weak, "score": round(min(1.0, score), 2)})
    return out


_VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"fixes": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "text": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["n", "text", "reason"],
    }}},
    "required": ["fixes"],
}

_PERSIAN_RULES = (
    "Persian rules: use ی and ک (never ي ك), put half-space (ZWNJ) in می‌روم، کتاب‌ها، نمی‌دانم, "
    "keep colloquial speech colloquial (میخوام, چیه, آره are correct), do not formalize.\n"
)


def _verify_system(language: str) -> str:
    return (
        f"You proofread {lang_name(language)} subtitles produced by speech recognition. "
        "Fix only recognition mistakes: misheard or misspelled words, wrongly split or joined words, "
        "and obvious stutter duplicates. Never translate, paraphrase, shorten, add words or change the meaning. "
        "Words inside [[double brackets]] were recognised with low confidence: look at those first. "
        "Lines marked (context) are for understanding only: never output them.\n"
        + (_PERSIAN_RULES if language == "fa" else "")
        + "If a numbered line is already right, leave it out. "
        'Reply as JSON: {"fixes":[{"n":<line number>,"text":"<corrected line>","reason":"<3-6 words>"}]}'
    )


def _mark_weak(cap: Dict[str, Any], weak: List[int]) -> str:
    words = cap.get("words") or []
    if not words or not weak:
        return str(cap.get("text") or "")
    return " ".join(f"[[{w.get('text', '')}]]" if k in weak else str(w.get("text", "")) for k, w in enumerate(words))


def verify(
    captions: List[Dict[str, Any]],
    language: str = "fa",
    *,
    scope: str = "flagged",
    progress: Progress = None,
) -> Dict[str, Any]:
    """Find mistakes and propose fixes.

    scope "flagged" sends only captions the checks marked; "all" sends every
    caption. Nothing is applied here: the result lists `suggestions`
    (`{id, before, after, reason}`) so the user can accept them one by one.
    Without any model route, only the algorithmic `flags` come back.
    """
    from text_normalizer import _safe_ai_line  # same gate as Auto-Correct: repair, never rewrite

    flags = check_captions(captions, language)
    result: Dict[str, Any] = {"flags": flags, "suggestions": [], "model": None, "ai": False, "error": None, "warning": ""}
    if scope == "all":
        flagged = {c.get("id"): {"id": c.get("id"), "index": i, "weak": [], "issues": []} for i, c in enumerate(captions)}
        for f in flags:
            flagged[f["id"]] = f
        targets = list(flagged.values())
    else:
        targets = sorted(flags, key=lambda f: -f["score"])
    targets.sort(key=lambda f: f["index"])
    if not targets:
        return result

    try:
        router.resolve("verify", language)
    except router.NoRoute as exc:
        result["error"] = str(exc)
        return result

    batch_size, done = 8, 0
    for start in range(0, len(targets), batch_size):
        batch = targets[start:start + batch_size]
        lines: List[str] = []
        order: List[Dict[str, Any]] = []
        for target in batch:
            i = target["index"]
            if i > 0 and captions[i - 1].get("id") not in {t["id"] for t in batch}:
                lines.append(f"(context) {captions[i - 1].get('text', '')}")
            cap = captions[i]
            order.append(target)
            lines.append(f"{len(order)}. {_mark_weak(cap, target.get('weak', []))}")
            if i + 1 < len(captions):
                lines.append(f"(context) {captions[i + 1].get('text', '')}")
        try:
            data, meta = llm.complete_json("verify", _verify_system(language), "\n".join(lines),
                                           language=language, schema=_VERIFY_SCHEMA, temperature=0.0, max_tokens=1500)
        except Exception as exc:  # provider, routing and engine-start errors all end the AI pass, not the request
            result["error"] = str(exc)
            break
        result.update(ai=True, model=meta.get("label"), warning=meta.get("warning", ""))
        for fix in (data.get("fixes") if isinstance(data, dict) else data) or []:
            try:
                slot = int(fix["n"]) - 1
                after = str(fix["text"]).strip().replace("[[", "").replace("]]", "")
            except (KeyError, TypeError, ValueError):
                continue
            if not 0 <= slot < len(order):
                continue
            cap = captions[order[slot]["index"]]
            before = str(cap.get("text") or "")
            # Ignore "fixes" that only move punctuation or spaces: they are noise, not corrections.
            if after and _norm(after) != _norm(before) and _safe_ai_line(before, after):
                result["suggestions"].append({"id": cap.get("id"), "before": before, "after": after,
                                              "reason": str(fix.get("reason", ""))[:60]})
        done += len(batch)
        _progress(progress, stage="verifying", percent=round(10 + 85 * done / len(targets), 1))
    return result


def apply_fixes(captions: List[Dict[str, Any]], fixes: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Apply accepted `{id, after}` fixes, keeping word timings aligned."""
    from text_normalizer import _rebuild_caption

    wanted = {f["id"]: f["after"] for f in fixes if f.get("id") and f.get("after")}
    out = []
    for cap in captions:
        if cap.get("id") in wanted:
            out.append(_rebuild_caption(cap, str(cap["id"]), wanted[cap["id"]]))
        else:
            out.append(dict(cap))
    return out


# ─────────────────────────────────────────────────────────────
# 2. EMPHASIS
# ─────────────────────────────────────────────────────────────
_STOP = {
    "fa": "و در به از که این را با است برای آن یک هم تا بر ها های ی می نمی شد شده شود بود باید هر اما یا اگر هیچ چه چی من تو او ما شما آنها ولی پس نیز "
          "خیلی فقط همه دیگر اون ایم یه رو توی چون اینه اونه هست نیست بود کنم کنی کنه دارم داره دارن میشه میکنم میکنه میخوام هم تو بعد قبل اینکه آره نه".split(),
    "en": "the a an and or but if of to in on at for with from by as is are was were be been being it this that these those i you he she we they me him her us them "
          "my your his its our their so not no do does did have has had will would can could just very really like then than there here what when who how".split(),
    "ar": "و في من على إلى عن مع هذا هذه ذلك التي الذي أن إن كان كانت هو هي نحن أنا أنت ما لا لم لن قد".split(),
}

# Kinds of emphasis and the colour each gets when "colourize" is on.
KIND_COLORS = {"number": "#FFD60A", "emotion": "#FF453A", "name": "#64D2FF", "keyword": None}


def _word_energy(wav: Optional[Path], captions: List[Dict[str, Any]]) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """Per-word (loudness z-score, length z-score), read from the audio.

    People stress a word by saying it louder and longer, so this is the one
    signal that is actually in the voice rather than the text. Loudness is RMS
    in dB over the word's span, compared with the speaker's median; length is
    compared with what the word's letters would normally take.
    """
    out: Dict[Tuple[int, int], Tuple[float, float]] = {}
    if not wav or not Path(wav).exists():
        return out
    import numpy as np
    import soundfile as sf

    info = sf.info(str(wav))
    sr = info.samplerate
    raw: List[Tuple[Tuple[int, int], float, float]] = []
    for ci, cap in enumerate(captions):
        words = cap.get("words") or []
        if not words:
            continue
        t0 = max(0.0, float(words[0]["start"]) - 0.05)
        t1 = float(words[-1]["end"]) + 0.05
        try:
            block, _ = sf.read(str(wav), start=int(t0 * sr), frames=max(1, int((t1 - t0) * sr)), dtype="float32", always_2d=False)
        except Exception:
            continue
        if block.ndim > 1:
            block = block.mean(axis=1)
        for wi, w in enumerate(words):
            a, b = int((float(w["start"]) - t0) * sr), int((float(w["end"]) - t0) * sr)
            seg = block[max(0, a):max(a + 1, b)]
            if seg.size < 16:
                continue
            rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
            per_letter = (float(w["end"]) - float(w["start"])) / max(1, len(_norm(w.get("text", ""))))
            raw.append(((ci, wi), 20 * math.log10(rms), per_letter))
    if len(raw) < 8:
        return out
    db = np.array([r[1] for r in raw])
    ln = np.array([r[2] for r in raw])
    db_z = (db - np.median(db)) / (db.std() + 1e-6)
    ln_z = (ln - np.median(ln)) / (ln.std() + 1e-6)
    for (key, _, _), a, b in zip(raw, db_z, ln_z):
        out[key] = (float(a), float(b))
    return out


def score_words(captions: List[Dict[str, Any]], language: str, wav: Optional[Path] = None) -> List[List[Tuple[float, str]]]:
    """Emphasis score (and kind) for every word, caption by caption. Higher = more worth stressing."""
    all_words = [_norm(w.get("text", "")) for c in captions for w in (c.get("words") or [])]
    counts = Counter(w for w in all_words if w)
    total = max(1, sum(counts.values()))
    stop = set(_STOP.get(language, [])) | {w for w, n in counts.items() if n / total > 0.03 and n > 4}
    energy = _word_energy(wav, captions)
    result: List[List[Tuple[float, str]]] = []
    for ci, cap in enumerate(captions):
        words = cap.get("words") or []
        row: List[Tuple[float, str]] = []
        for wi, w in enumerate(words):
            raw = str(w.get("text", ""))
            n = _norm(raw)
            if not n:
                row.append((-9.0, "keyword"))
                continue
            kind, score = "keyword", 0.0
            # Rarer in this transcript = more informative, scaled to 0..1.
            score += 1.2 * math.log(total / (1 + counts[n])) / math.log(total + 2)
            score += 0.45 * min(len(n), 9) / 9
            if re.search(r"\d", n):
                kind, score = "number", score + 1.4
            elif re.fullmatch(r"[a-z][a-z0-9.\-]{2,}", n) and language != "en":
                kind, score = "name", score + 0.9
            elif raw[:1].isupper() and wi > 0 and language == "en":
                kind, score = "name", score + 0.6
            if raw.endswith(("!", "؟!", "!!")):
                kind, score = "emotion", score + 0.8
            if wi == len(words) - 1:
                score += 0.25
            if w.get("emoji"):
                score += 0.4
            loud, length = energy.get((ci, wi), (0.0, 0.0))
            score += 0.9 * max(0.0, min(2.0, loud)) / 2 + 0.5 * max(0.0, min(2.0, length)) / 2
            if n in stop:
                score -= 2.5
            # A word the recognizer itself doubted is likely a mishearing, which also looks
            # "rare": never worth highlighting.
            score -= 2.0 * max(0.0, 0.7 - float(w.get("confidence", 1.0) or 1.0))
            row.append((score, kind))
        result.append(row)
    return result


def pick_by_rules(scores: List[List[Tuple[float, str]]], density: float, max_per_caption: int) -> Dict[int, List[int]]:
    """Take the best word of the top `density` share of captions (never a stop word)."""
    best: List[Tuple[float, int, int]] = []
    for ci, row in enumerate(scores):
        if row:
            wi = max(range(len(row)), key=lambda k: row[k][0])
            best.append((row[wi][0], ci, wi))
    best.sort(reverse=True)
    keep = max(0, int(round(len(scores) * density)))
    chosen: Dict[int, List[int]] = {}
    for score, ci, wi in best[:keep]:
        if score < 0.5:
            break
        chosen[ci] = [wi]
        if max_per_caption > 1 and len(scores[ci]) >= 6:
            extra = sorted(((s, k) for k, (s, _) in enumerate(scores[ci]) if k != wi), reverse=True)
            if extra and extra[0][0] > 1.2:
                chosen[ci].append(extra[0][1])
    return chosen


_EMPH_SCHEMA = {
    "type": "object",
    "properties": {"picks": {"type": "array", "items": {
        "type": "object",
        "properties": {"c": {"type": "integer"}, "w": {"type": "array", "items": {"type": "integer"}},
                       "kind": {"type": "string", "enum": ["keyword", "number", "emotion", "name"]}},
        "required": ["c", "w", "kind"],
    }}},
    "required": ["picks"],
}


def _emph_system(language: str, density: float) -> str:
    pct = int(density * 100)
    return (
        f"You choose which spoken words to highlight in {lang_name(language)} video subtitles, like a professional "
        "short-video editor. Highlight the words that carry the point: key nouns and verbs, numbers, names and "
        "brands, strong emotion, the punchline. Never highlight filler or function words (and, of, the, و، در، که، این). "
        f"Highlight at most 1 word per caption (2 only for long captions), and only in about {pct}% of the captions: "
        "skip captions with nothing worth stressing. Each caption is shown as `c: [0]word [1]word ...`. "
        'Reply as JSON: {"picks":[{"c":<caption number>,"w":[<word index>],"kind":"keyword|number|emotion|name"}]}'
    )


MIN_EMPHASIS_SCORE = 0.25


def _validate_picks(picks: Dict[int, List[Tuple[int, str]]], scores: List[List[Tuple[float, str]]], total: int,
                    density: float) -> Tuple[Dict[int, List[Tuple[int, str]]], int]:
    """Hold a model's picks to the offline scorer.

    Small models over-pick and choose filler words. So a pick survives only if
    the scorer rates the word as informative (stop words score far below the
    floor), and when more captions are marked than the density asked for, the
    best-scored ones are kept. Returns (picks, how many were dropped).
    """
    before = sum(len(v) for v in picks.values())
    kept = {ci: [(wi, k) for wi, k in chosen if scores[ci][wi][0] >= MIN_EMPHASIS_SCORE] for ci, chosen in picks.items()}
    kept = {ci: v for ci, v in kept.items() if v}
    allowed = max(1, int(round(total * density * 1.2)))
    if len(kept) > allowed:
        best = sorted(kept, key=lambda ci: -max(scores[ci][wi][0] for wi, _ in kept[ci]))[:allowed]
        kept = {ci: kept[ci] for ci in best}
    return kept, before - sum(len(v) for v in kept.values())


def emphasize(
    captions: List[Dict[str, Any]],
    language: str = "fa",
    *,
    mode: str = "auto",
    density: float = 0.35,
    colorize: bool = False,
    replace: bool = False,
    wav: Optional[Path] = None,
    progress: Progress = None,
) -> Dict[str, Any]:
    """Mark words as `is_important`.

    mode "ai" uses the model, "rules" the offline scorer, "auto" tries the
    model and falls back to the scorer. `replace` first clears earlier marks
    (otherwise manual and emoji marks are kept). Returns the new captions and
    a report saying which engine decided.
    """
    density = min(0.9, max(0.05, density))
    work = [dict(c, words=[dict(w) for w in (c.get("words") or [])]) for c in captions]
    if replace:
        for cap in work:
            for w in cap["words"]:
                w["is_important"] = False
                w["custom_color"] = None
    _progress(progress, stage="emphasis", percent=8)
    scores = score_words(work, language, wav)
    max_per = 2 if density > 0.5 else 1
    picks: Dict[int, List[Tuple[int, str]]] = {}
    report: Dict[str, Any] = {"engine": "rules", "model": None, "error": None, "warning": "", "marked": 0,
                              "prosody": bool(wav and Path(wav).exists())}

    if mode in ("auto", "ai"):
        try:
            router.resolve("emphasis", language)
            chunk, done = 40, 0
            for start in range(0, len(work), chunk):
                block = work[start:start + chunk]
                lines = [f"{start + k}: " + " ".join(f"[{wi}]{w.get('text', '')}" for wi, w in enumerate(cap["words"]))
                         for k, cap in enumerate(block)]
                data, meta = llm.complete_json("emphasis", _emph_system(language, density), "\n".join(lines),
                                               language=language, schema=_EMPH_SCHEMA, temperature=0.1, max_tokens=1800)
                report.update(engine="ai", model=meta.get("label"), warning=meta.get("warning", ""))
                for item in (data.get("picks") if isinstance(data, dict) else data) or []:
                    try:
                        ci, kind = int(item["c"]), str(item.get("kind", "keyword"))
                        widx = [int(x) for x in item["w"]]
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not 0 <= ci < len(work):
                        continue
                    row = work[ci]["words"]
                    valid = [x for x in widx if 0 <= x < len(row) and scores[ci][x][0] > -5]
                    if valid:
                        picks[ci] = [(x, kind if kind in KIND_COLORS else "keyword") for x in valid[:max_per]]
                done += len(block)
                _progress(progress, stage="emphasis", percent=round(10 + 80 * done / len(work), 1))
        except Exception as exc:
            report["error"] = str(exc)
            if mode == "ai":
                picks = {}
            report["engine"] = "rules"
            picks = {}
    if picks:
        picks, report["rejected"] = _validate_picks(picks, scores, len(work), density)
    if not picks and mode != "ai":
        for ci, idx in pick_by_rules(scores, density, max_per).items():
            picks[ci] = [(wi, scores[ci][wi][1]) for wi in idx]
        if report["engine"] == "ai":
            report["engine"] = "rules"

    for ci, chosen in picks.items():
        for wi, kind in chosen:
            word = work[ci]["words"][wi]
            word["is_important"] = True
            color = KIND_COLORS.get(kind) if colorize else None
            if color and not word.get("custom_color"):
                word["custom_color"] = color
            report["marked"] += 1
    return {"captions": work, "report": report}


def top_up_emphasis(captions: List[Dict[str, Any]], language: str = "fa", density: float = 0.35, wav: Optional[Path] = None, window: float = 10.0,
                    floor: float = 0.35) -> Tuple[List[Dict[str, Any]], int]:
    """Spread the highlighted words evenly over the whole video; returns (captions, how many words were added).

    The model's picks, the scorer's floor and the later "is it worth it?" check can leave all the highlights in the first part of a video.
    The video is cut into `window`-second windows; a window that has fewer highlighted captions than `density` asks for (at least one when it
    has a caption worth it) gets the best-scored content word of its un-highlighted captions, as long as the scorer rates it `floor` or more.
    """
    work = [dict(c, words=[dict(w) for w in (c.get("words") or [])]) for c in captions]
    if not work:
        return work, 0
    scores = score_words(work, language, wav)
    t0 = float(work[0]["start"])
    bins: Dict[int, List[int]] = {}
    for ci, cap in enumerate(work):
        bins.setdefault(int((float(cap["start"]) - t0) // window), []).append(ci)
    added = 0
    for ids in bins.values():
        have = sum(1 for ci in ids if any(w.get("is_important") for w in work[ci]["words"]))
        need = max(1, int(round(len(ids) * density)))
        if have >= need:
            continue
        options = []
        for ci in ids:
            if any(w.get("is_important") for w in work[ci]["words"]) or not scores[ci]:
                continue
            wi = max(range(len(scores[ci])), key=lambda k: scores[ci][k][0])
            if scores[ci][wi][0] >= floor:
                options.append((scores[ci][wi][0], ci, wi))
        for score, ci, wi in sorted(options, reverse=True)[:need - have]:
            work[ci]["words"][wi]["is_important"] = True
            added += 1
    return work, added


# ─────────────────────────────────────────────────────────────
# 3. TRANSLATE
# ─────────────────────────────────────────────────────────────
_SENTENCE_END = (".", "!", "?", "؟", "…", "。", "！", "？")
MAX_UNIT_CHARS = 220
MAX_UNIT_SECONDS = 12.0
PAUSE_BREAK = 0.8


def build_units(captions: List[Dict[str, Any]]) -> List[List[int]]:
    """Group caption indices into sentence-sized units to translate together."""
    units: List[List[int]] = []
    cur: List[int] = []
    for i, cap in enumerate(captions):
        if cur:
            prev = captions[cur[-1]]
            gap = float(cap["start"]) - float(prev["end"])
            chars = sum(len(str(captions[k].get("text", ""))) for k in cur)
            span = float(prev["end"]) - float(captions[cur[0]]["start"])
            if (str(prev.get("text", "")).rstrip().endswith(_SENTENCE_END) or gap > PAUSE_BREAK
                    or chars > MAX_UNIT_CHARS or span > MAX_UNIT_SECONDS):
                units.append(cur)
                cur = []
        cur.append(i)
    if cur:
        units.append(cur)
    return units


def spread(translated: str, captions: List[Dict[str, Any]], target: str) -> List[Tuple[List[int], List[str]]]:
    """Split a translated sentence over the source captions.

    Returns `[(caption indices, tokens), ...]` in order. Normally every caption
    gets its own group: a share of the words proportional to its time on
    screen, at least one word each. When the translation has fewer words than
    there are captions (1-word captions into a shorter language), neighbouring
    captions are merged so that no caption is left empty and none keeps the
    source language. Scripts written without spaces (Chinese, Japanese, Thai)
    are cut into 2-character pieces first.
    """
    if (target or "").split("-")[0] in _NO_SPACE:
        text = re.sub(r"\s+", "", translated)
        tokens = [text[i:i + 2] for i in range(0, len(text), 2)]
    else:
        tokens = translated.split()
    n, count = len(captions), len(tokens)
    if not tokens:
        return []
    durations = [max(0.05, float(c["end"]) - float(c["start"])) for c in captions]
    total = sum(durations)
    # Merge down to `count` caption groups when words are scarce.
    groups: List[List[int]] = [[k] for k in range(n)]
    while len(groups) > count:
        # Join the two shortest neighbours.
        spans = [sum(durations[k] for k in g) for g in groups]
        j = min(range(len(groups) - 1), key=lambda k: spans[k] + spans[k + 1])
        groups[j:j + 2] = [groups[j] + groups[j + 1]]
    weights = [sum(durations[k] for k in g) for g in groups]
    m, prev, acc, cuts = len(groups), 0, 0.0, []
    for k in range(m - 1):
        acc += weights[k]
        cut = round(count * acc / total)
        cut = max(prev + 1, min(cut, count - (m - 1 - k)))
        cuts.append(cut)
        prev = cut
    bounds = [0] + cuts + [count]
    return [(groups[k], tokens[bounds[k]:bounds[k + 1]]) for k in range(m)]


def _caption_from_tokens(cap: Dict[str, Any], tokens: List[str], target: str) -> Dict[str, Any]:
    """New caption with the same time window, words spaced by letter count."""
    start, end = float(cap["start"]), float(cap["end"])
    cid = str(cap.get("id"))
    joiner = "" if (target or "").split("-")[0] in _NO_SPACE else " "
    weights = [max(1, len(t)) for t in tokens] or [1]
    total, cursor, words = float(sum(weights)), start, []
    for k, tok in enumerate(tokens):
        piece = (end - start) * weights[k] / total
        words.append({"id": f"{cid}_w{k + 1}", "text": tok, "start": round(cursor, 3), "end": round(cursor + piece, 3),
                      "confidence": 1.0, "is_important": None, "custom_color": None, "emoji": None})
        cursor += piece
    return {"id": cid, "start": round(start, 3), "end": round(end, 3), "text": joiner.join(tokens), "words": words,
            "original": {"text": cap.get("text", ""), "words": cap.get("words", [])}}


_TRANSLATE_SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "properties": {"n": {"type": "integer"}, "text": {"type": "string"}}, "required": ["n", "text"]}}},
    "required": ["lines"],
}


def _hymt_prompt(text: str, target: str) -> str:
    return ("Translate the following text into " + lang_name(target)
            + ". Note that you should only output the translated result without any additional explanation:\n\n" + text)


def _translate_units(texts: List[str], source: str, target: str, progress: Progress) -> Tuple[List[str], Dict[str, Any]]:
    """Translate sentence units with whatever model is routed for `translate`."""
    resolved = router.resolve("translate", target)
    family = (resolved.entry or {}).get("family", "") if resolved.kind == "local" else ""
    meta: Dict[str, Any] = resolved.meta()
    out: List[str] = []
    if family == "hymt":
        for i, text in enumerate(texts):
            reply = llm.complete("translate", "", _hymt_prompt(text, target), language=target,
                                 temperature=0.7, max_tokens=max(120, len(text) * 3))
            out.append(reply.text.strip() or text)
            meta = reply.meta
            _progress(progress, stage="translating", percent=round(8 + 87 * (i + 1) / len(texts), 1))
        return out, meta
    system = (f"You translate video subtitles from {lang_name(source)} into {lang_name(target)}. "
              "Translate meaning naturally, keep the speaker's tone, keep numbers, names and brands, never add notes. "
              'Reply as JSON: {"lines":[{"n":<number>,"text":"<translation>"}]} with one entry per numbered line.')
    step = 12
    for start in range(0, len(texts), step):
        block = texts[start:start + step]
        user = "\n".join(f"{k + 1}. {t}" for k, t in enumerate(block))
        data, meta = llm.complete_json("translate", system, user, language=target, schema=_TRANSLATE_SCHEMA,
                                       temperature=0.2, max_tokens=2500)
        found = {int(x["n"]): str(x["text"]).strip() for x in (data.get("lines") if isinstance(data, dict) else data) or []
                 if isinstance(x, dict) and "n" in x and "text" in x}
        out.extend(found.get(k + 1) or block[k] for k in range(len(block)))
        _progress(progress, stage="translating", percent=round(8 + 87 * min(1.0, (start + step) / len(texts)), 1))
    return out, meta


def translate(
    captions: List[Dict[str, Any]],
    source: str,
    target: str,
    *,
    progress: Progress = None,
) -> Dict[str, Any]:
    """Translate captions to `target`, keeping every caption's timing.

    Each translated caption keeps the source in `original`, so the studio can
    offer "restore original". A unit the model fails to translate keeps its
    source text and is counted in `untranslated`.
    """
    if not captions:
        return {"captions": [], "report": {"units": 0, "untranslated": 0}}
    units = build_units(captions)
    texts = [" ".join(str(captions[i].get("text", "")) for i in unit) for unit in units]
    translated, meta = _translate_units(texts, source, target, progress)
    out: List[Dict[str, Any]] = []
    untranslated = 0
    for unit, src, dst in zip(units, texts, translated):
        parts = spread(dst, [captions[i] for i in unit], target) if dst.strip() and dst.strip() != src.strip() else []
        if not parts:
            untranslated += 1
            out.extend(dict(captions[i]) for i in unit)
            continue
        for local, tokens in parts:
            members = [captions[unit[k]] for k in local]
            merged = dict(members[0], end=members[-1]["end"], text=" ".join(str(m.get("text", "")) for m in members),
                          words=[w for m in members for w in (m.get("words") or [])])
            out.append(_caption_from_tokens(merged, tokens, target))
    return {"captions": out, "report": {"units": len(units), "untranslated": untranslated, "model": meta.get("label"),
                                         "warning": meta.get("warning", ""), "source": source, "target": target}}
