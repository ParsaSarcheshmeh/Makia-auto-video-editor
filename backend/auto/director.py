"""The director: pictures and zooms decided one small step at a time, planned by one model and checked by another.

First the Persian-reading model (Gemma) writes every line's English meaning once (`gloss`), because the planner reads Persian poorly.
Then the narration is walked like an editor scrubbing a timeline, in small windows (about 6 lines, 14 s) so the planner never gets lazy half
way through a video. At every step the planner (Qwen) sees the next numbered lines as `Persian = English` with their seconds, the lines
around them, what is already placed, how long the presenter has been alone, how many pictures the window should get, and the taste this
user showed in earlier reviews (taste.py). It answers in LINE NUMBERS and words, never seconds:

  * which line gets a picture and which Persian word triggers it (a picture is tied to ONE word),
  * `concept`: what is in the picture, exact and typical, never a category (picture_craft.py holds this craft), `kind`: `object` (a named thing, a part as a plain diagram
    illustration) or `action` (someone eating, swallowing, drinking: hands or a faceless figure),
  * `stay`: flash 1.4 s / short 2.0 s / long 3.0 s after the word, so pictures leave before they lose relevance,
  * full screen or a card over the presenter, an image prompt, zooms on stressed sentences.

Code turns that into seconds (start = trigger word - 0.15 s, end = start + the stay, moved to a nearby line end) and refuses what breaks a rule:
overlap, no breath of presenter between pictures, more than half the video covered, the same subject twice, a prompt with Persian letters. Lengths
count what stays on screen after the pauses the tighten step cuts.

Five phases, each by the model best at it (so the two are swapped twice, not per picture): Gemma translates; the planner plans; Gemma then
checks every window (joined into chunks of up to 12 lines) against the words really said (fix a wrong, too literal or too broad concept,
drop what does not help, add what was missed, shorten what stays too long: `verify_windows`); Gemma reviews the whole timeline once (`review`); and checks line by line that no picture outlasts its
subject (`refine_end`, a yes/no log-probability readout). With no planner installed Gemma plans too.

`direct()` returns `(slots, zooms, report)`. Slots are the dicts `assets.make_images` and `render.overlay_for` take, with extra keys (`layout`,
`kind`, `stay`, `why`, `line`, `until_line`). If no model answers it returns nothing and the pipeline falls back to planner.py. Everything the
models decided is kept in the report with its short reason, so the Review tab can show why.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from ai import subtitles as ai_subs

from . import brain, lang, picture_craft, taste, tier as tiers
from .decisions import Ledger
from .options import Options

LEAD = 0.15                 # the picture arrives this long before its trigger word (timing "on")
EARLY_LEAD = 0.8            # ... and this long before it for timing "early": the eye is on the thing while the sentence builds up to it
LATE_AFTER = 0.12           # timing "late": this long after the word has been said, so the picture lands as the payoff
SENSES = ("shown", "negated")
TIMINGS = ("early", "on", "late")
# Words that turn a sentence into "do not": the cross of a negated picture lands when one of these is said.
_NEGATORS = re.compile(r"^(?:نمی|نباید|نکن|نخور|ننوش|نزن|نذار|نگذار|نریز|نپوش|نمال|نکش|نبر|ندار|نداشت|نیست|نشه|نشو|نشی|نگیر|نرو|نرید|ندید|ندی|نده|بدون|هرگز|پرهیز|اجتناب|ممنوع|دوری|خودداری)")
MIN_HOLD = 1.2              # a picture needs this long on screen for the eye to read it
MIN_PRESENTER = 3.0         # seconds of presenter between two pictures: one right after another reads as a slideshow, not an edit
EDGE_START = 1.8            # the presenter alone for the hook
EDGE_END = 3.0              # ... and for the sign-off
CUTAWAY_MAX = 4.0           # a full-screen picture longer than this hides the presenter too long: it becomes a card
MAX_COVERAGE = 0.55         # pictures hide the presenter for at most this share of the video
WINDOW_LINES = 6            # lines the planner looks at per step ...
WINDOW_SECONDS = 14.0       # ... or this many seconds, whichever is less: small windows keep it from getting lazy half way
TARGET_EVERY = 6.5          # seconds: when the narration names or does something, about one picture this often
SIMILAR_WITHIN = 20.0       # a picture of the same thing is not repeated within this many seconds. A lesson keeps returning to its main
                            # subjects; at 40 s a 50 s lesson could never show them again and its second half stayed bare
STAY = {"flash": 1.4, "short": 2.0, "long": 3.0}       # seconds a picture stays after its trigger word: named in passing / usual / explained
SNAP_EARLIER, SNAP_LATER = 0.7, 0.3                     # a picture may end this much before / after its stay to leave on a line end
GLOSS_CHUNK = 24            # narration lines translated per call (with two lines of context before each chunk)
VERIFY_LINES = 12           # the second editor checks consecutive planner windows together, up to this many lines per call ...
VERIFY_SECONDS = 30.0       # ... or this many seconds
MATCH_MIN = 0.35            # a picture judged this unlikely to illustrate its line is dropped (right ones score 0.98+, wrong ones under 0.2)
MAX_LATE = 1.0              # seconds a picture may arrive after its word to keep that distance; later than this it is dropped
ZOOM_AMOUNT = {"subtle": 0.25, "medium": 0.5, "strong": 0.75}       # +15% / +25% / +35% into the picture (effects: scale = 1.05 + 0.4 x amount)
ZOOM_SECONDS = 2.5          # a punch-in on a stressed sentence lasts at most this long: short and often beats long and rare
# Tokens each model may think per call, by the "How long it thinks" option. Measured on a real 50 s lesson: with the English meaning beside
# every line the planner (Qwen3.5 4B) chooses as well answering straight away (5 s a window) as after 450 or 900 tokens of thought (15-25 s),
# most of which restate the instructions; so it only thinks at normal and deep. The Persian checker thinks briefly from light up: it
# reads the Persian and catches the planner's mistakes, and its short thought is what makes it give a verdict for every picture.
PLAN_THINK = {"off": 0, "light": 0, "normal": 900, "deep": 1800}
CHECK_THINK = {"off": 0, "light": 450, "normal": 450, "deep": 900}
_PERSIAN = lang.FOREIGN                         # a letter of a non-Latin script: what must never be in an English prompt or translation
# Words that name no picture: a concept like these is an idea, not a thing, and gives a vague, meaningless illustration.
ABSTRACT = {"prevention", "properties", "property", "consumption", "benefit", "benefits", "concept", "idea", "ideas", "problem", "problems", "life", "happiness", "quality",
            "importance", "effect", "effects", "result", "results", "reason", "reasons", "cause", "causes", "process", "situation", "condition", "level", "amount", "way", "thing",
            "things", "moderation", "balance", "control", "health risk", "emotion", "feeling", "success", "knowledge", "information", "solution", "attention", "habit", "diet control",
            "body", "human body", "torso", "human torso", "health", "correction", "correcting", "improvement", "improving", "fixing", "repair", "adjustment", "weakness", "damage", "harm",
            "underactivity", "malfunction", "allowing", "permission", "help", "property", "nature", "part", "type", "kind",
            # the video and the people in it are not illustrations (and faces are never drawn)
            "video", "videos", "person", "people", "presenter", "speaker", "viewer", "viewers", "audience", "man", "woman", "lesson", "episode"}

def _text(n: int) -> Dict[str, Any]:
    """A string of at most `n` characters. On the local engine this is a grammar limit, so an answer always fits its token budget."""
    return {"type": "string", "maxLength": n}


_PICTURE_PROPS = {
    "line": {"type": "integer"}, "keyword": _text(40), "kind": {"type": "string", "enum": ["object", "action"]},
    "sense": {"type": "string", "enum": list(SENSES)}, "timing": {"type": "string", "enum": list(TIMINGS)},
    "stay": {"type": "string", "enum": ["flash", "short", "long"]}, "layout": {"type": "string", "enum": ["cutaway", "card"]},
    "strength": {"type": "string", "enum": ["explicit", "idea"]}, "concept": _text(70), "prompt": _text(340), "why": _text(100),
}
_PICTURE_SCHEMA = {"type": "object", "properties": _PICTURE_PROPS, "required": list(_PICTURE_PROPS)}

_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "pictures": {"type": "array", "items": _PICTURE_SCHEMA, "maxItems": 5},
        "zooms": {"type": "array", "items": {
            "type": "object",
            "properties": {"line": {"type": "integer"}, "keyword": _text(40), "until_line": {"type": "integer"},
                           "amount": {"type": "string", "enum": ["subtle", "medium", "strong"]}, "why": _text(100)},
            "required": ["line", "keyword", "until_line", "amount", "why"],
        }, "maxItems": 2},
        "next_line": {"type": "integer"},
    },
    "required": ["pictures", "zooms", "next_line"],
}

_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": _text(240),
        "edits": {"type": "array", "maxItems": 6, "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "action": {"type": "string", "enum": ["drop", "stay", "layout"]},
                           "stay": {"type": "string", "enum": ["flash", "short", "long"]}, "layout": {"type": "string", "enum": ["cutaway", "card"]}, "why": _text(100)},
            "required": ["id", "action", "stay", "layout", "why"],
        }},
    },
    "required": ["verdict", "edits"],
}


# ─────────────────────────────────────────────────────────────
# Narration as numbered lines
# ─────────────────────────────────────────────────────────────
@dataclass
class Line:
    n: int
    start: float
    end: float
    text: str
    words: List[Tuple[str, float, float]]       # (normalised word, start, end)
    english: str = ""                           # the line in English, written once by the Persian-reading model (`gloss`); "" when it failed
    mention: Optional[Dict[str, str]] = None    # what this line gives to show, marked by the Persian-reading model (`understand`); None when nothing

    def shown(self) -> str:
        """The line as the models see it: number, second, Persian words, its English meaning and, when the reader marked one, the
        thing this line gives to show (`<- «word» subject (kind, sense, timing)`)."""
        m = self.mention
        note = f"   <- «{m['keyword']}» {m['subject']} ({m['kind']}, {m['sense']}, {m['timing']})" if m else ""
        return f"L{self.n} [{self.start:.1f}s] {self.text}" + (f"  =  {self.english}" if self.english else "") + note


def lines_of(captions: List[Dict[str, Any]]) -> List[Line]:
    """One `Line` per subtitle, numbered from 0, in time order."""
    out: List[Line] = []
    for c in sorted(captions, key=lambda c: float(c.get("start", 0))):
        words = [(ai_subs._norm(w.get("text", "")), float(w.get("start", 0)), float(w.get("end", 0))) for w in c.get("words") or []]
        out.append(Line(len(out), float(c["start"]), float(c["end"]), str(c.get("text", "")).strip(), words))
    return out


_GLOSS_SYSTEM = (
    "You translate Persian narration into plain English, line by line, for an editor who reads no Persian. The lines are fragments of continuous "
    "speech: a sentence often runs over several lines, so read the neighbouring lines for meaning, but write for each line only what THAT line says. "
    "Translate exactly, not loosely: keep every thing the line names (devices, parts, programs, cables, ports) and every action (plugging, typing, unscrewing). "
    "Tech words are easy to confuse: فن = fan, رم = RAM, برد = board, هارد = hard drive, کارت گرافیک = graphics card, درایور = driver. Spoken words may be "
    "misspelled by the speech recogniser: translate what was clearly meant. No notes, no Persian in the answer."
)


def _even_chunk(n: int) -> int:
    """Lines per call when `n` lines are read in calls of at most GLOSS_CHUNK lines: the same number of calls, but of equal
    size (30 lines are read as 15 + 15, not 24 + 6), because the calls are asked together and the longest one sets the time."""
    return max(1, -(-n // max(1, -(-n // GLOSS_CHUNK))))


def gloss(lines: List[Line], language: str, think: int) -> Dict[str, Any]:
    """Write every line's English meaning into `Line.english`, using the Persian-reading model, in chunks of GLOSS_CHUNK lines.

    The planner reads Persian poorly (it once took «فن», fan, for «فن», art); with the English beside each line it plans on meaning instead of
    guesses, and the second editor checks against the same words. The answer schema has one required key per line ("L12": "..."), so
    the grammar cannot skip or merge a line. A chunk that fails leaves its lines without English; nothing else depends on it.
    Returns {"lines": translated, "calls": n, "seconds": s, "error": "..."}.
    """
    out: Dict[str, Any] = {"lines": 0, "calls": 0, "seconds": 0.0, "error": ""}
    started = time.time()
    size = _even_chunk(len(lines))
    tier_think = tiers.of_brain(language).gloss_think
    think = think if tier_think is None else tier_think

    def ask(a: int) -> Tuple[Optional[Any], Dict[str, Any]]:
        chunk = lines[a:a + size]
        keys = [f"L{line.n}" for line in chunk]
        schema = {"type": "object", "properties": {k: _text(220) for k in keys}, "required": keys}
        context = "".join(f"L{line.n} {line.text}\n" for line in lines[max(0, a - 2):a])
        user = ((f"Before (context only, do not translate):\n{context}\n" if context else "") + "Translate each line:\n"
                + "\n".join(f"L{line.n} {line.text}" for line in chunk))
        return brain.ask_json(_GLOSS_SYSTEM, user, schema, temperature=0.1, max_tokens=60 + 40 * len(chunk), language=language, think=think)

    starts = list(range(0, len(lines), size))
    for a, (data, meta) in zip(starts, brain.together(ask, starts)):       # no chunk needs another's answer: they are asked together
        chunk = lines[a:a + size]
        out["calls"] += 1
        if not isinstance(data, dict):
            out["error"] = meta.get("error", "") or "no usable answer"
            continue
        for line in chunk:
            text = _clip(data.get(f"L{line.n}"), 200)
            if text and not _PERSIAN.search(text):
                line.english = text
                out["lines"] += 1
    out["seconds"] = round(time.time() - started, 1)
    return out


def keyword_time(lines: List[Line], n: int, keyword: str, last: int) -> float:
    """Second the trigger word is said, searched from line `n` to `last` (the start of line `n` when it is not found)."""
    key = ai_subs._norm(keyword.split()[0]) if keyword.strip() else ""
    if key:
        for k in range(n, min(len(lines) - 1, last) + 1):
            for norm, start, _ in lines[k].words:
                if norm == key or (len(key) >= 3 and len(norm) >= 3 and (norm.startswith(key) or key.startswith(norm))):
                    return start
    return lines[n].start


def keyword_span(lines: List[Line], n: int, keyword: str, last: int) -> Tuple[float, float]:
    """(start, end) of the trigger word, searched like `keyword_time`; a keyword of two words ends with its second word when that
    follows directly. The whole of line `n` when the word is not found."""
    keys = [ai_subs._norm(x) for x in keyword.split() if ai_subs._norm(x)]
    if keys:
        fits = lambda norm, key: norm == key or (len(key) >= 3 and len(norm) >= 3 and (norm.startswith(key) or key.startswith(norm)))  # noqa: E731
        for k in range(n, min(len(lines) - 1, last) + 1):
            words = lines[k].words
            for i, (norm, start, end) in enumerate(words):
                if fits(norm, keys[0]):
                    if len(keys) > 1 and i + 1 < len(words) and fits(words[i + 1][0], keys[1]):
                        end = words[i + 1][2]
                    return start, end
    return lines[n].start, lines[n].end


def negator_time(lines: List[Line], n: int, after: float, last: int) -> Optional[float]:
    """Second the "do not" of a sentence is said (a negative verb, «بدون», «هرگز» ...), looked for after second `after` in lines
    `n`..`last`; None when there is none. Persian puts the verb last, so the thing is named first and forbidden a moment later."""
    for k in range(n, min(len(lines) - 1, last) + 1):
        for norm, start, _ in lines[k].words:
            if start >= after and _NEGATORS.match(norm):
                return start
    return None


_CAUSES = ("باعث", "موجب", "منجر", "نتیجه", "سبب")           # "causes", "leads to", "as a result": what follows is the result
_FIRSTS = ("اول", "اولین", "نخست", "یکی")                    # "first", "the first", "one of": a list is being opened


def settle_timing(lines: List[Line], n: int, keyword: str, kind: str, proposed: str) -> str:
    """When a picture should arrive, decided from the sentence rather than from the model's word alone.

    Asked directly, the reading model called nearly every picture "early" and none "late" (8 and 0 of 8 on a test narration
    with two clear payoffs), so its answer is only kept where the sentence supports it:

    * `late` when the word is a result or an answer: a causal word («باعث», «منجر», «در نتیجه») stands before it in its line
      (or closes the line before, when the word opens this one), or the line before it ends in a question mark and the word
      is among the first three of its line;
    * `early` when a list is being opened («اول از همه لیمو») or, for an action, when the model asked for it (the verb comes
      last in Persian, so the action is shown as its object is named);
    * otherwise `on`. A proposed `late` without such a sign also becomes `on`.
    """
    words = [w for w, _, _ in lines[n].words]
    key = ai_subs._norm(keyword.split()[0]) if keyword.split() else ""
    at = next((i for i, w in enumerate(words) if key and (w == key or (len(key) >= 3 and len(w) >= 3 and (w.startswith(key) or key.startswith(w))))), None)
    before = words[:at] if at is not None else words
    earlier = [w for w, _, _ in lines[n - 1].words] if n > 0 else []
    # A cause named at the end of the line before only reaches a word that opens this line («… باعث سردرد و / خستگی می‌شه»).
    # The line before must be left unfinished for that: it ends on «و» / «یا», or on the causal word itself.
    open_end = bool(earlier) and (earlier[-1] in ("و", "یا") or any(earlier[-1].startswith(c) for c in _CAUSES))
    carried = earlier[-3:] if at is not None and at <= 1 and open_end else []
    if any(w.startswith(c) for w in before + carried for c in _CAUSES):
        return "late"
    if n > 0 and lines[n - 1].text.rstrip().endswith(("؟", "?")) and at is not None and at <= 2:
        return "late"
    if any(w in _FIRSTS for w in before):
        return "early"
    return "early" if proposed == "early" and kind == "action" else "on"


_UNDERSTAND_SYSTEM = (
    "You read the Persian narration of an educational talking-head video and mark, line by line, what a film editor could SHOW as a picture while "
    "the presenter talks. Each line is `L<number> Persian  =  English meaning`; a sentence often runs over several lines, so read the neighbours.\n"
    "For a line that names a thing one can draw (a device, a part, a program, a cable, a port, a window on a screen, a place), a state a person can be "
    "seen looking at (a red error line, a frozen window, a fan spinning up, a full progress bar), people (beginners, editors, gamers), or somebody "
    "physically doing something (typing, plugging a cable in, unscrewing a cover), give ONE mention, the most important of the line:\n"
    "- `line`, and `keyword`: that word copied EXACTLY from the Persian of that line (one or two words).\n"
    "- `subject`: the thing or the action in a few English words (\"a fan\", \"an SSD\", \"an error line\", \"beginners\", \"plugging a cable in\"). The keyword "
    "must be the word that names it («فن», «اس اس دی»), never a general word beside it («دستگاه», «سیستم»).\n"
    "- `kind`: `object` for a thing or a part, `action` for something being done.\n"
    "- `sense`: `negated` ONLY when the narrator tells the viewer NOT to do or use that thing, to avoid it, or to go without it («بکاپ نگیرید», "
    "«از این پورت استفاده نکنید», «هرگز … نکنید», «پرهیز کنید»): its picture is then shown with a red cross. Otherwise `shown`. A negative verb is not enough: "
    "when the thing is the one acting («فن‌ها نمی‌ذارن دما بالا بره …», the fans do not let the temperature rise; «درایور نمی‌ذاره سیستم هنگ کنه») or the 'not' is about "
    "something else, the sense is `shown`. For a condition («وقتی رم کافی نداشته باشید …», when you do not have enough RAM) it is `shown` too, and the "
    "`subject` is the lack itself when that can be drawn (\"an empty RAM slot\"). Read the verb at the end of the sentence, even on the next line.\n"
    "- `timing`: `on` when the thing is simply named. `early` when the listener should already be looking at it as the word comes: an action whose "
    "verb only comes at the end of the sentence, the first item of a list that is being introduced, a thing described before it is named. `late` when "
    "the picture is the payoff and seeing it first would spoil it: the answer to a question just asked, the result of a cause («… باعث هنگ شدن میشه»), "
    "a surprise.\n"
    "Lines about qualities and processes nobody can see (benefit, property, warming, drying, moisture, temperament, importance, balance), greetings "
    "and thanks get no mention. Most videos have a mention on one line in two or three; never invent one: a thing that is not said is not there."
)
_MENTION_PROPS = {"line": {"type": "integer"}, "keyword": _text(40), "subject": _text(40), "kind": {"type": "string", "enum": ["object", "action"]},
                  "sense": {"type": "string", "enum": list(SENSES)}, "timing": {"type": "string", "enum": list(TIMINGS)}}


def understand(lines: List[Line], language: str, think: int) -> Dict[str, Any]:
    """The first of the two careful passes: the Persian-reading model marks, for every line, the one thing it gives to show, whether it
    is a thing or an action, whether the narrator says to do it or NOT to, and when its picture should arrive (`Line.mention`).

    The planner then sees that beside each line and decides which ones become pictures; the second editor checks the result against
    the same marks. Asking "what is in this line?" before "what shall we show?" keeps a negative sentence from being pictured as its
    opposite and lets a payoff arrive after its word. A mention is kept only when its word is really in its line and its subject is
    something to draw. Returns {"marked", "negated", "early", "late", "calls", "seconds", "error"}.
    """
    out: Dict[str, Any] = {"marked": 0, "negated": 0, "early": 0, "late": 0, "calls": 0, "seconds": 0.0, "error": ""}
    started = time.time()
    size = _even_chunk(len(lines))
    schema_for = lambda n: {"type": "object", "properties": {"mentions": {"type": "array", "maxItems": n, "items": {  # noqa: E731
        "type": "object", "properties": _MENTION_PROPS, "required": list(_MENTION_PROPS)}}}, "required": ["mentions"]}
    row = lambda line: f"L{line.n} {line.text}" + (f"  =  {line.english}" if line.english else "")  # noqa: E731

    def ask(a: int) -> Tuple[Optional[Any], Dict[str, Any]]:
        chunk = lines[a:a + size]
        context = "".join(row(line) + "\n" for line in lines[max(0, a - 2):a])
        after = "".join(row(line) + "\n" for line in lines[a + len(chunk):a + len(chunk) + 2])
        user = ((f"Before (context only):\n{context}\n" if context else "") + "Mark these lines:\n" + "\n".join(row(line) for line in chunk)
                + (f"\n\nAfter (context only):\n{after}" if after else ""))
        return brain.ask_json(_UNDERSTAND_SYSTEM, user, schema_for(len(chunk)), temperature=0.2, max_tokens=120 + 60 * len(chunk), language=language, think=think)

    starts = list(range(0, len(lines), size))
    for a, (data, meta) in zip(starts, brain.together(ask, starts)):       # the chunks are marked together, then taken in order
        chunk = lines[a:a + size]
        out["calls"] += 1
        if not isinstance(data, dict):
            out["error"] = meta.get("error", "") or "no usable answer"
            continue
        for m in data.get("mentions") or []:
            try:
                n = int(m["line"])
            except (KeyError, TypeError, ValueError):
                continue
            if not a <= n < a + len(chunk) or lines[n].mention:
                continue
            keyword, subject = _clip(m.get("keyword"), 40), _clip(m.get("subject"), 40)
            said = {w for w, _, _ in lines[n].words}
            if not subject or _PERSIAN.search(subject) or is_idea(subject) or not (_content_words(keyword) & said or ai_subs._norm(keyword.split()[0] if keyword.split() else "") in said):
                continue
            sense = m.get("sense") if m.get("sense") in SENSES else "shown"
            kind = m.get("kind") if m.get("kind") in ("object", "action") else "object"
            timing = settle_timing(lines, n, keyword, kind, m.get("timing") if m.get("timing") in TIMINGS else "on")
            lines[n].mention = {"keyword": keyword, "subject": subject, "kind": kind, "sense": sense, "timing": "on" if sense == "negated" and timing == "early" else timing}
            out["marked"] += 1
            out["negated"] += sense == "negated"
            out[timing] = out.get(timing, 0) + (timing in ("early", "late"))
    out["seconds"] = round(time.time() - started, 1)
    return out


def leave_time(lines: List[Line], n: int) -> float:
    """Where a picture that stays through line `n` should go: just after the line, but never into the next line's first word."""
    gap = (lines[n + 1].start - lines[n].end) if n + 1 < len(lines) else 1.0
    return lines[n].end + (0.3 if gap >= 0.5 else max(0.05, gap * 0.6))


_FILLER = {"and", "the", "with", "for", "from", "into", "some", "piece", "plate", "bowl", "glass", "close", "up"}


def _stems(text: str) -> set:
    """Content words of an English concept with plurals and adjective endings folded ("foods" -> "food", "properties" -> "property",
    "graphics" -> "graphic", "fans" -> "fan", "drivers" -> "driver") and fillers dropped, so near-repeats compare equal."""
    out = set()
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        if w in _FILLER:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 4 and w.endswith(("ses", "xes", "ches", "shes")):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if len(w) > 6 and w.endswith("ness"):
            w = w[:-4]
        elif len(w) > 3 and w.endswith("y") and not w.endswith(("ey", "ay", "oy")):
            w = w[:-1]
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "sl":
                w = w[:-1]
        out.add(w)
    return out


def _similar(a: str, b: str) -> bool:
    ta, tb = _stems(a), _stems(b)
    return bool(ta and tb) and len(ta & tb) / min(len(ta), len(tb)) >= 0.6


def _content_words(persian: str) -> set:
    """The normalised Persian words of a keyword, without the short ones («و», «در», «که») that any two phrases share."""
    return {w for w in (ai_subs._norm(x) for x in persian.split()) if len(w) >= 3}


# Words that make a concept an act of the mind or a change of state, whatever noun follows ("prevent sourness", "prevention of sluggishness").
_IDEA_WORDS = {"prevent", "prevents", "preventing", "prevention", "avoid", "avoiding", "avoidance", "improve", "improving", "reduce", "reducing", "reduction",
               "increase", "increasing", "cause", "causing", "allow", "allowing", "help", "helping", "protect", "protecting", "protection", "strengthen", "strengthening"}
_DRAWABLE_NESS = {"illness", "sickness", "dizziness", "tiredness", "sleepiness", "fitness", "harness", "wilderness", "business", "witness"}


def is_idea(concept: str) -> bool:
    """True when a concept names an idea rather than something to draw: listed in ABSTRACT as a whole, or by its head noun (the last word:
    "small amount" -> "amount"), so "fatty food" passes while "health benefit" does not. Also an idea: any concept built on a word like
    "prevent" or "improve" (`_IDEA_WORDS`), and a quality named with "-ness" ("sourness", "sluggishness"), a few bodily states excepted."""
    c = concept.lower().strip(" .")
    words = re.findall(r"[a-z]+", c)
    if any(w in _IDEA_WORDS for w in words) or any(w.endswith("ness") and len(w) > 6 and w not in _DRAWABLE_NESS for w in words):
        return True
    return c in ABSTRACT or bool(words) and (words[-1] in ABSTRACT or " ".join(sorted(_stems(words[-1]))) in ABSTRACT)


# Words that name nothing a picture could show when they stand alone as a trigger: the thing is the word beside them.
_GENERAL = {"بدن", "بدنتون", "بدنمون", "بدنت", "غذا", "غذاها", "غذاهای", "غذاهایی", "غذایی", "مواد", "ماده", "چیز", "چیزی", "چیزها", "نوع", "طعم", "طعم‌ها", "طعم‌های",
            "خاصیت", "خواص", "کار", "کارهای", "دستگاه", "اون‌ها", "این", "اون"}


def general_keyword(keyword: str) -> bool:
    """True when every word of a trigger is a general one («بدن», «غذاهایی», «طعم»): a picture hung on such a word shows whatever
    the model imagined, at the second of a word that names nothing. «غذاهای شور» and «دستگاه گوارش» are fine: the second word names it."""
    words = [w.strip(" ،.؟!«»") for w in keyword.split()]
    return bool(words) and all(w in _GENERAL or w in _LINKS for w in words if w)


_LINKS = {"ایجاد", "انجام", "نیست", "هست", "بشه", "باشه", "می‌تونه", "می‌تونن", "استفاده", "مصرف", "داره", "دارند", "دارن", "نداره", "باید", "بسیار", "خیلی", "کم", "زیاد", "ما", "شما", "من", "تو", "او", "رو", "را", "در", "از", "که", "و", "به", "با", "هم", "یا", "تا", "این", "اون", "هر", "هستند", "هستن", "است", "می‌کنن", "می‌کنند"}


def widen_keyword(line_text: str, keyword: str) -> str:
    """A general trigger with the word that follows it in the line («طعم» -> «طعم شور», «دستگاه» -> «دستگاه گوارش»): in Persian
    the naming word comes second. "" when nothing that names a thing follows."""
    tokens = [t.strip(" ،.؟!«»") for t in line_text.split()]
    last = keyword.split()[-1].strip(" ،.؟!«»")
    for k, t in enumerate(tokens[:-1]):
        if t == last or (len(last) >= 3 and t.startswith(last)):
            nxt = tokens[k + 1]
            return f"{keyword.strip()} {nxt}" if nxt and nxt not in _GENERAL and nxt not in _LINKS and len(nxt) > 1 else ""
    return ""


def _clip(text: Any, n: int) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:n]


# ─────────────────────────────────────────────────────────────
# The plan so far, and the rules every decision must pass
# ─────────────────────────────────────────────────────────────
class Plan:
    """Pictures and zooms placed so far, plus the code that accepts or refuses a proposal. `place_*` return (item or None, reason)."""

    def __init__(self, lines: List[Line], duration: float, options: Options, prof: Dict[str, Any], cuts: Optional[List[List[float]]] = None,
                 prefs: Optional[Dict[str, Any]] = None):
        self.lines, self.duration, self.options, self.prof = lines, duration, options, prof
        # What this user's reviews taught about pictures (profile.picture_prefs): how far they move pictures of each timing, how many
        # they want, which kinds and concepts they throw away. Empty means no opinion.
        self.prefs = prefs or {}
        self.cuts = sorted((float(a), float(b)) for a, b in (cuts or []) if float(b) > float(a))
        # The video that is kept starts a breath before the first word and ends a beat after the last, so the hook and the sign-off are
        # measured from the speech, not from the raw file.
        self.t0 = lines[0].start if lines else 0.0
        self.t_end = min(duration, lines[-1].end + 0.7) if lines else duration
        self.length = max(1.0, self.eff(self.t0, self.t_end))         # seconds of the finished video: what coverage is measured against
        self.pictures: List[Dict[str, Any]] = []
        self.zooms: List[Dict[str, float]] = []
        self.refused: List[str] = []
        self.ideas: set = set()          # concepts refused as ideas so far: told back to the models so they stop proposing them
        self.max_hold = max(MIN_HOLD + 0.5, float(options.image_max_hold))

    # -- measurements -------------------------------------------------
    def eff(self, a: float, b: float) -> float:
        """Seconds a picture shown from `a` to `b` is really on screen: its span minus the pauses and hiccups cut out inside it."""
        return max(0.0, (b - a) - sum(max(0.0, min(b, y) - max(a, x)) for x, y in self.cuts))

    def covered(self) -> float:
        return sum(self.eff(p["start"], p["end"]) for p in self.pictures)

    def alone_since(self, t: float) -> float:
        """Seconds the presenter has had the screen to himself up to time `t`."""
        before = [p["end"] for p in self.pictures if p["end"] <= t + 0.01]
        return max(0.0, t - (max(before) if before else 0.0))

    def _free(self, a: float, b: float, gap: float) -> bool:
        return all(b <= p["start"] - gap or a >= p["end"] + gap for p in self.pictures)

    # -- pictures -----------------------------------------------------
    def place_picture(self, raw: Dict[str, Any], lo: int, hi: int) -> Tuple[Optional[Dict[str, Any]], str]:
        """Accept or refuse one proposed picture. A picture is tied to ONE spoken word: it arrives just before it and stays for the
        `stay` the planner chose (flash 1.4 s, short 2.2 s, long 3.4 s), ending at a line boundary when one is within 0.7 s."""
        L = self.lines
        try:
            n = int(raw["line"])
        except (KeyError, TypeError, ValueError):
            return None, "no line number"
        if not lo <= n <= hi:
            return None, f"line {n} is not among the lines shown"
        prompt = _clip(raw.get("prompt"), 400)
        concept = _clip(raw.get("concept"), 80)
        if len(prompt) < 20 or _PERSIAN.search(prompt):
            return None, f"'{concept or n}': no usable English image prompt"
        stay = raw.get("stay") if raw.get("stay") in STAY else "short"
        kind = raw.get("kind") if raw.get("kind") in ("object", "action") else "object"
        # The editor's own way of showing the things lessons keep naming, and of naming a taste by what is on the table.
        asked = concept
        concept, kind = picture_craft.shown_as(concept, kind)
        if kind == "action" and (" and " in concept.lower() or "bowl" in concept.lower()) and not re.search(r"hand|finger|arm|person|people|child|figure|eat|drink|hold|reach|push|pour", concept.lower()):
            kind = "object"         # a table of foods is a thing, whatever the model called it
        # A part is only shown where it is spoken of: "the heat pipes" on a line about the whole laptop is the model's own idea.
        if not raw.get("sure") and picture_craft.is_body(concept) and not picture_craft.spoken_of(asked + " " + concept, " ".join(L[k].english for k in range(max(0, n - 1), min(len(L), n + 2)))):
            return None, f"'{concept}' is not named in line {n}"
        if general_keyword(str(raw.get("keyword", ""))):
            wider = widen_keyword(L[n].text, str(raw.get("keyword", "")))
            if not wider and " and " in concept:
                wider = str(raw.get("keyword", ""))        # a table of named foods: the general word («طعم‌های») is where it is spoken of
            if not wider:
                return None, f"'{concept}': «{_clip(raw.get('keyword'), 30)}» names nothing by itself"
            raw = {**raw, "keyword": wider}
        # The reader's mark for this line knows the Persian best: when the planner pictures the marked word, the mark's sense and
        # timing stand (a planner that reads Persian poorly must not turn "do not eat salt" into a plain picture of salt).
        mark = L[n].mention
        marked = bool(mark) and bool(_content_words(str(raw.get("keyword", ""))) & _content_words(mark["keyword"]))
        sense = mark["sense"] if marked else raw.get("sense") if raw.get("sense") in SENSES else "shown"
        timing = settle_timing(L, n, str(raw.get("keyword", "")), kind, raw.get("timing") if raw.get("timing") in TIMINGS else (mark["timing"] if marked else "on"))
        if sense == "negated" and timing == "early":
            timing = "on"
        shown_as = "negation" if sense == "negated" else kind
        # (`sure`: the picture comes from the editor's word list, read off the Persian word itself, so the translation is not asked)
        problem = self.concept_problem(concept, L[n].start, line=None if raw.get("sure") else n, keyword=str(raw.get("keyword", "")), kind=shown_as)
        if problem:
            return None, problem
        seen = (self.prefs.get("by_kind") or {}).get(shown_as) or {}
        if seen.get("n", 0) >= 6 and seen.get("keep", 1.0) < 0.3 and raw.get("strength") != "explicit":
            return None, f"'{concept}': this user deletes most {shown_as} pictures"

        near = min(len(L) - 1, n + 1)
        said, said_end = keyword_span(L, n, str(raw.get("keyword", "")), near)
        learned = (self.prefs.get("by_timing") or {}).get(timing) or {}
        shift = float(learned["shift"]) if learned.get("n", 0) >= 3 else self.prof.get("start_shift", 0.0) * 0.5
        arrive = said_end + LATE_AFTER if timing == "late" else said - (EARLY_LEAD if timing == "early" else LEAD)
        start = max(self.t0 + EDGE_START, arrive + shift, L[n].start - (EARLY_LEAD if timing == "early" else 0.3))
        # Arrive after any picture still on screen, and give the presenter a breath. A picture may wait up to MAX_LATE seconds for
        # that; one that would have to wait longer is not shown at all: a picture that comes seconds after its word is about nothing.
        wanted = start
        for p in sorted(self.pictures, key=lambda p: p["start"]):
            if p["start"] - MIN_PRESENTER < start < p["end"] + MIN_PRESENTER:
                start = max(start, p["end"] + MIN_PRESENTER)
        if start - wanted > MAX_LATE:
            return None, f"'{concept}' comes too soon after another picture"
        if start > (said_end + MAX_LATE if timing == "late" else L[near].end - 0.4):
            return None, f"'{concept}' would arrive after its subject was said"
        end = self._end_for(n, start, stay)
        if end is None:
            return None, f"'{concept}' has no room (less than {MIN_HOLD:.1f}s)"
        if not self._free(start, end, MIN_PRESENTER - 0.01):
            return None, f"'{concept}' overlaps another picture"
        if (self.covered() + self.eff(start, end)) > MAX_COVERAGE * self.length:
            return None, f"'{concept}' skipped to keep the presenter on screen"
        layout = raw.get("layout") if raw.get("layout") in ("cutaway", "card") else "cutaway"
        if self.options.image_style in ("cutaway", "card"):         # the user fixed the layout: the model's choice only counts on "auto"
            layout = self.options.image_style
        elif layout == "cutaway" and self.eff(start, end) > CUTAWAY_MAX:
            layout = "card"
        stamp = negator_time(L, n, said, near) if sense == "negated" else None
        return {"start": round(start, 2), "end": round(end, 2), "sentence": n, "sentence_text": L[n].text, "sentence_english": L[n].english, "keyword": _clip(raw.get("keyword"), 40),
                "strength": raw.get("strength") if raw.get("strength") in ("explicit", "idea") else "idea", "kind": kind, "stay": stay, "sense": sense, "timing": timing,
                # The cross of a "do not" picture lands with the negative word when that comes a moment after the thing is named.
                **({"stamp_at": round(stamp, 2)} if stamp is not None and stamp - start >= 0.5 and end - stamp >= 0.7 else {}),
                "concept": concept, "prompt": prompt, "layout": layout, "why": _clip(raw.get("why"), 200), "line": n,
                "until_line": self._line_at(end - 0.2), "hold": round(self.eff(start, end), 2), "source": "director"}, ""

    def blocked_by(self, n: int) -> Optional[Dict[str, Any]]:
        """The placed picture that leaves no room for one on line `n` (None when the line is free). A picture on the line would start
        about where the line starts; it is blocked when that is inside another picture or closer to one than the gap allows, counting
        the second it may wait."""
        start = self.lines[n].start
        for p in self.pictures:
            if p["start"] - MIN_PRESENTER - MIN_HOLD < start < p["end"] + MIN_PRESENTER - MAX_LATE:
                return p
        return None

    def apart(self, lo: int, hi: int) -> int:
        """How many lines apart two pictures must be in lines `lo`..`hi`: a picture (about 2 s) plus the gap, in lines of this length."""
        mean = max(0.8, (self.lines[hi].end - self.lines[lo].start) / (hi - lo + 1))
        return max(2, int(-(-(STAY["short"] + MIN_PRESENTER) // mean)))

    def concept_problem(self, concept: str, t: float, ignore: Optional[Dict[str, Any]] = None, line: Optional[int] = None, keyword: str = "",
                        kind: str = "object") -> str:
        """Why `concept` may not be shown at second `t` ("" when it may): an idea instead of a thing, a repeat of a picture placed within
        SIMILAR_WITHIN seconds, or a second picture for the same spoken word (same line, a shared word in the keyword: two pictures for
        «مواد چربی» show the same thing twice in a row however differently they are named). An action and an object are different pictures
        ("eating sour food" after "sour food": hands and a mouth, not a jar), so similar names only count as a repeat within the same `kind`
        (a crossed-out "do not" picture counts as its own kind, "negation").
        Used for every new picture and for every concept the second editor changes."""
        if not concept:
            return "no concept"
        if is_idea(concept):
            self.ideas.add(concept.lower().strip(" ."))
            return f"'{concept}' is an idea, not something to show"
        if picture_craft.unseen(concept):
            self.ideas.add(concept.lower().strip(" .")[:40])
            return picture_craft.unseen(concept)
        if line is not None and picture_craft.is_body(concept) and not picture_craft.spoken_of(
                concept, " ".join(self.lines[k].english for k in range(max(0, line - 1), min(len(self.lines), line + 2)))):
            return f"'{concept}' is not named in line {line}"
        if any(_similar(concept, gone) for gone in self.prefs.get("avoid") or []):
            return f"'{concept}': this user deleted it in earlier videos"
        said = _content_words(keyword)
        for p in self.pictures:
            if p is ignore:
                continue
            if ("negation" if p.get("sense") == "negated" else p.get("kind", "object")) == kind and _similar(p["concept"], concept) and abs(p["start"] - t) < SIMILAR_WITHIN:
                return f"'{concept}' repeats '{p['concept']}'"
            if line is not None and p["line"] == line and said & _content_words(p.get("keyword", "")):
                return f"'{concept}' is a second picture for the word «{p['keyword']}»"
        return ""

    def _end_for(self, n: int, start: float, stay: str, ignore: Optional[Dict[str, Any]] = None) -> Optional[float]:
        """Where a picture that starts at `start` on line `n` ends for this `stay`, or None when there is no room for MIN_HOLD seconds.

        Target = the stay (corrected by what this editor usually keeps), moved to a nearby line end, then kept inside the room before the
        next picture, the end of the video and the hold limit. Lengths count what stays on screen after the cuts.
        """
        L = self.lines
        want = start + taste.scale_hold(STAY[stay], self.prof)
        # Leaving on a line end looks deliberate, but a picture is only allowed to grow a little for it: shorter beats tidier.
        ends = [leave_time(L, k) for k in range(n, min(len(L) - 1, n + 4) + 1)
                if want - SNAP_EARLIER <= leave_time(L, k) <= want + SNAP_LATER and leave_time(L, k) - start >= MIN_HOLD]
        end = min(ends, key=lambda t: abs(t - want)) if ends else want
        nxt = min((p["start"] for p in self.pictures if p["start"] > start and p is not ignore), default=self.t_end)
        room = min(nxt - MIN_PRESENTER, self.t_end - EDGE_END * 0.5)
        end = min(end, room)
        while self.eff(start, end) > self.max_hold + 1e-6 and end > start + MIN_HOLD:
            end = max(start + MIN_HOLD, end - max(0.2, self.eff(start, end) - self.max_hold))
        for _ in range(6):
            if self.eff(start, end) >= MIN_HOLD - 1e-6 or end >= room:
                break
            end = min(room, end + (MIN_HOLD - self.eff(start, end)))
        return end if self.eff(start, end) >= MIN_HOLD - 1e-6 else None

    def restay(self, p: Dict[str, Any], stay: str) -> bool:
        """Change how long picture `p` stays; False when there is no room."""
        end = self._end_for(p["line"], p["start"], stay, ignore=p)
        if end is None:
            return False
        p["stay"], p["end"] = stay, round(end, 2)
        p["hold"], p["until_line"] = round(self.eff(p["start"], p["end"]), 2), self._line_at(end - 0.2)
        if self.options.image_style == "auto" and p["layout"] == "cutaway" and p["hold"] > CUTAWAY_MAX:
            p["layout"] = "card"
        return True

    def retime(self, p: Dict[str, Any], sense: Any, timing: Any) -> bool:
        """Give picture `p` another sense and/or timing by placing it again through the same rules; False (and nothing changed) when
        they are what it has, are not valid, or the picture does not fit at its new time."""
        sense = sense if sense in SENSES else p.get("sense", "shown")
        timing = timing if timing in TIMINGS else p.get("timing", "on")
        if (sense, timing) == (p.get("sense", "shown"), p.get("timing", "on")):
            return False
        mark, self.lines[p["line"]].mention = self.lines[p["line"]].mention, None      # the checker's word outranks the first reader's mark
        self.pictures.remove(p)
        slot, _ = self.place_picture({**p, "sense": sense, "timing": timing}, p["line"], p["line"])
        self.lines[p["line"]].mention = mark
        if slot is None:
            self.add_picture(p)
            return False
        slot["id"], slot["why"] = p["id"], (p.get("why", "") + f" · {sense}, {timing}").strip(" ·")
        p.clear()
        p.update(slot)                    # callers hold `p`: it stays the same picture
        self.add_picture(p)
        return True

    def set_sense(self, p: Dict[str, Any], sense: str) -> None:
        """Make picture `p` a plain picture or a crossed-out one where it stands: its time does not change, only whether the red
        mark is drawn and when it lands (with the negative word, if that comes a moment after the picture appears)."""
        p["sense"] = sense
        p.pop("stamp_at", None)
        if sense == "negated":
            near = min(len(self.lines) - 1, p["line"] + 1)
            stamp = negator_time(self.lines, p["line"], keyword_time(self.lines, p["line"], p["keyword"], near), near)
            if stamp is not None and stamp - p["start"] >= 0.5 and p["end"] - stamp >= 0.7:
                p["stamp_at"] = round(stamp, 2)

    def _line_at(self, t: float) -> int:
        k = 0
        for line in self.lines:
            if line.start <= t:
                k = line.n
        return k

    def add_picture(self, slot: Dict[str, Any]) -> None:
        self.pictures.append(slot)
        self.pictures.sort(key=lambda p: p["start"])

    # -- zooms ---------------------------------------------------------
    def place_zoom(self, raw: Dict[str, Any], lo: int, hi: int) -> Tuple[Optional[Dict[str, float]], str]:
        L = self.lines
        try:
            n, until = int(raw["line"]), int(raw.get("until_line", raw["line"]))
        except (KeyError, TypeError, ValueError):
            return None, "no line number"
        if not lo <= n <= hi:
            return None, f"zoom line {n} is not among the lines shown"
        until = max(n, min(until, n + 4, len(L) - 1))
        start = max(0.0, keyword_time(L, n, str(raw.get("keyword", "")), until) - 0.35)
        end = min(leave_time(L, until), start + ZOOM_SECONDS, self.duration - 0.5)
        if end - start < 1.2:
            end = min(start + 1.2, self.duration - 0.5)
        if end - start < 1.0 or any(start < p["end"] + 0.3 and end > p["start"] - 0.3 for p in self.pictures):
            return None, "zoom would sit under a picture"
        if any(start < z["end"] + 2.5 and end > z["start"] - 2.5 for z in self.zooms):
            return None, "zoom too close to another zoom"
        if len(self.zooms) + 1 > max(1, int(self.duration / 6)):
            return None, "enough zooms already"
        return {"start": round(start, 2), "end": round(end, 2), "amount": ZOOM_AMOUNT.get(str(raw.get("amount")), 0.28), "why": _clip(raw.get("why"), 160)}, ""

    def add_zoom(self, z: Dict[str, float]) -> None:
        self.zooms.append(z)
        self.zooms.sort(key=lambda z: z["start"])


# ─────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────
# The planner's rules, written for a 4B model: numbered, one idea per rule, the commonest mistakes named outright, and one worked example,
# which small models follow far better than any amount of description. Kept short: every token here is read again at every step.
_PICTURE_RULES = """PICTURES (AI illustrations shown over the presenter)
1. Read the lines as a picture editor: find the moments listed under WHAT EARNS A PICTURE below. About one picture every 7 to 9 seconds, and never a
   stretch of 12 seconds bare when it names a device, a part, a window on screen or people.
2. `line` = the line the word is in. `keyword` = that word copied EXACTLY from the Persian text of that line (one or two Persian words): the word that
   NAMES what the picture shows (see NAMING THE SUBJECT).
3. `concept` = what is in the picture, in two to eight English words, exact and typical (see NAMING THE SUBJECT). Read the English meaning, not your
   guess of the Persian.
4. `kind` = `object` for things and parts, `action` for a person or hands doing something (typing, plugging a cable in, unscrewing a cover).
5. `sense` = `negated` ONLY when the narrator tells the viewer NOT to do or use the thing, to avoid it or go without it («بکاپ نگیرید»,
   «از این پورت استفاده نکنید», «هرگز … نکنید»): picture the thing or the action exactly as usual; the editor draws a red cross over it. Otherwise `shown`,
   also when the thing itself does or prevents something ("the fans do not let the temperature rise") and for a condition ("when you do not have
   enough RAM": picture the lack itself, an empty RAM slot, as an ordinary picture).
   `timing` = when the picture arrives: `on` (as the word is said: a thing simply named), `early` (about a second before the word, so the eye is
   already on it: an action whose verb comes at the end of the sentence, the first item of a list being introduced), `late` (just after the word:
   the picture is the payoff, such as the answer to a question just asked or the result of a cause). A line marked `<- «word» subject (kind, sense,
   timing)` was read by a Persian speaker: when you picture that word, copy its sense and timing.
   `stay` = how long it stays after its word: `flash` 1.4 s (named in passing, in a list), `short` 2.0 s (the default), `long` 3.0 s (the subject of
   the video when it arrives, or when the NEXT line still explains that same thing).
6. `layout` = `cutaway` (full screen, the default) or `card` (upper half, presenter stays visible; for a `long` one).
   `strength` = `explicit` when the word is said, `idea` when the picture stands for it.
7. `prompt` = the image prompt, written as THE IMAGE PROMPT below says.
8. Never repeat a concept already placed. `why` = a few words.
9. Never two pictures back to back: after a picture the presenter is seen for at least 3 seconds. Lines marked `[no picture]`
   cannot take one, and two pictures in your answer must be as many lines apart as the question says. When two picture moments
   come close together, keep the one higher in the order of WHAT EARNS A PICTURE. A refused picture is wasted.

""" + picture_craft.WHAT + "\n\n" + picture_craft.NAMING + "\n\n" + picture_craft.LOOK

_ZOOM_RULES = """ZOOMS (a slow push-in on the presenter)
On a sentence the speaker stresses (a claim, a surprise, a warning). `amount` subtle/medium/strong; `until_line` = the last line it lasts (usually
the same line). Never on a line that has a picture. Zooms are short punches of about two seconds: one per answer when a line is stressed."""

_EXAMPLE = picture_craft.EXAMPLES + """

SENSE AND TIMING, one more example
L3 [9.0s] اگه خنک‌کننده درست کار نکنه  =  when the cooler does not work properly
L4 [11.2s] دما تا نود و پنج درجه  =  the temperature goes up to ninety-five
L5 [13.0s] میره و سیستم  =  degrees and the system
L6 [15.4s] خودش رو ری‌استارت می‌کنه  =  restarts by itself
Good answer: L3 «خنک‌کننده» the fan and heat pipes under the back cover (object, shown: a condition, so the part itself is pictured; on, short),
L4 «دما» a temperature readout on a monitoring panel (object, shown, on, short), L6 «ری‌استارت» a black screen with a spinning cursor (action, shown,
LATE: it is the result; flash). L5 gets nothing.
Had the narrator said «از این پورت استفاده نکنید» (do not use this port): a loose USB-C cable beside an empty port (object, NEGATED: shown with a red
cross; on, short).
Bad: "throttling" (nobody can see it), "performance" as a word, "thermal health" (a quality), "the fan" again later (rule 8)."""

_THINKING = ("Think briefly, in a few short lines: go through a to f of WHAT EARNS A PICTURE for these lines, drop qualities, processes and repeats, pick; "
             "for each pick ask: is it said to be done or NOT done, and should it be seen before, with or after its word? Then answer. "
             "Do not restate these instructions.")


def _system(options: Options) -> str:
    pictures = options.images
    parts = [
        "You edit a short Persian educational talking-head video, a few lines at a time. The presenter is always on screen. You add "
        + ("PICTURES and " if pictures else "") + "ZOOMS. Each line is shown as `L<number> [second] Persian text  =  English meaning`. "
        "Answer in LINE NUMBERS; never write seconds. `next_line` = the first line after the ones you dealt with.",
    ]
    if pictures:
        parts += [_PICTURE_RULES, _EXAMPLE]
    parts += [_ZOOM_RULES, _THINKING if pictures else "Think briefly, in a few short lines, which sentence is stressed. Then answer. Do not restate these instructions."]
    return "\n\n".join(parts)


def _timeline_text(plan: Plan) -> str:
    if not plan.pictures and not plan.zooms:
        return "Nothing placed yet."
    rows = [f"- line {p['line']}: {p['concept']} ({p.get('stay', '')}, {p['hold']:.1f}s)" for p in plan.pictures[-5:]]
    rows += [f"- zoom at {z['start']:.0f}s" for z in plan.zooms[-2:]]
    earlier = [p["concept"] for p in plan.pictures[:-5]]
    if earlier:
        rows.insert(0, "- earlier: " + ", ".join(earlier))
    return "\n".join(rows)


def _quota(plan: Plan, lo: int, hi: int) -> int:
    """How many pictures the lines `lo`..`hi` should get: one per TARGET_EVERY seconds of speech, at least one."""
    every = TARGET_EVERY / max(0.6, min(1.2, float(plan.prefs.get("density", 1.0))))        # a user who deletes pictures gets fewer, one who adds gets more
    return max(1, int(round(plan.eff(plan.lines[lo].start, plan.lines[hi].end) / every)))


def _line_rows(plan: Plan, lo: int, hi: int) -> str:
    """Lines `lo`..`hi` as the models see them, each one that cannot take a picture marked with why."""
    rows = []
    for k in range(lo, hi + 1):
        p = plan.blocked_by(k)
        rows.append(plan.lines[k].shown() + (f"   [no picture: too close to «{p['concept']}»]" if p else ""))
    return "\n".join(rows)


def _limits(plan: Plan, lo: int, hi: int, mine: Optional[List[Dict[str, Any]]] = None) -> str:
    """The hard limits for lines `lo`..`hi` as one short list: how many lines apart, what is already shown, what was refused as an idea.
    It is put LAST in a question, next to the answer, where a small model weighs it most."""
    rows = [f"- Two pictures must be at least {plan.apart(lo, hi)} lines apart, and never on a line marked [no picture]."]
    # Only what was shown near these lines is forbidden (the code's own rule, SIMILAR_WITHIN); a subject the lesson returns to later may
    # be pictured again. The pictures under review (`mine`) are not listed: the checker once read its own list as "forbidden" and
    # tried to drop every one of them.
    t0, t1 = plan.lines[lo].start, plan.lines[hi].end
    used = sorted({p["concept"].lower() for p in plan.pictures
                   if (not mine or all(p is not m for m in mine)) and p["start"] > t0 - SIMILAR_WITHIN and p["start"] < t1 + SIMILAR_WITHIN})
    if used:
        rows.append(f"- Shown in the last {SIMILAR_WITHIN:.0f} seconds, so not again here (not as a plural, not with another adjective): " + ", ".join(used) + ".")
    if plan.ideas:
        rows.append("- Refused before as ideas, never propose: " + ", ".join(sorted(plan.ideas)[:12]) + ".")
    return "Limits:\n" + "\n".join(rows)


def _step_user(plan: Plan, cursor: int, lo: int, hi: int, topic: str, taste_text: str, extra: str = "") -> str:
    """The planner's question for lines `lo`..`hi`: what is placed, the two lines before and after for meaning (sentences run over lines),
    how many pictures these seconds should get, the lines themselves (each marked when it cannot take a picture) and, last, the limits.
    What must be obeyed comes last, closest to the answer, where a small model attends best."""
    L = plan.lines
    t = L[lo].start
    head = []
    if topic:
        head.append(f"Topic: {topic}")
    if taste_text:
        head.append(f"This client's taste, learned from their reviews: {taste_text}")
    head.append(f"Video {plan.length:.0f}s, {len(L)} lines (last is L{len(L) - 1}). The presenter has been alone for {plan.alone_since(t):.0f}s.")
    head.append("Already placed:\n" + _timeline_text(plan))
    before = [L[k].shown() for k in range(max(0, lo - 2), lo)]
    after = [L[k].shown() for k in range(hi + 1, min(len(L), hi + 3))]
    if before:
        head.append("Before (already decided, for meaning only):\n" + "\n".join(before))
    if after:
        head.append("After (decided next time, for meaning only):\n" + "\n".join(after))
    free = sum(1 for k in range(lo, hi + 1) if plan.blocked_by(k) is None)
    want = min(_quota(plan, lo, hi), max(0, -(-free // plan.apart(lo, hi))))
    head.append(f"Decide the edit for these lines (L{lo}-L{hi}). About {want} pictures belong in these "
                f"{plan.eff(L[lo].start, L[hi].end):.0f} seconds when they name or do something drawable:\n" + _line_rows(plan, lo, hi))
    head.append(_limits(plan, lo, hi))
    if extra:
        head.append(extra)
    return "\n\n".join(head)


# ─────────────────────────────────────────────────────────────
# Continuity: how long is the subject really discussed?
# ─────────────────────────────────────────────────────────────
def refine_end(plan: Plan, slot: Dict[str, Any], ledger: Optional[Ledger], language: str) -> Optional[str]:
    """Shorten a picture that covers lines clearly not about its subject (pictures never grow here: they should leave early).

    Each line the picture covers after its first gets a yes/no question, "is this line still about X?", read from the model's
    log-probabilities; when the last two covered lines both score below 0.25 the picture leaves after the one before them.
    Returns a short note when something moved.
    """
    L = plan.lines
    first, last = slot["line"], slot["until_line"]
    state = f"Concept shown on screen: {slot['concept']} (the Persian trigger word is «{slot['keyword']}»)."

    def about(k: int) -> Optional[float]:
        d = brain.yes_no("director.continues", slot["id"], state + f"\nNarration line (Persian): {L[k].text}",
                         f"Is this narration line still talking about, or directly explaining, «{slot['concept']}»?", ledger=ledger, language=language, note=f"line {k}")
        return None if d is None else d.p_yes()

    note = None
    while last > first:
        a, b = about(last), about(last - 1)
        if a is None or b is None or not (a < 0.25 and b < 0.25):
            break
        last -= 1
        slot["end"] = round(max(slot["start"] + MIN_HOLD, min(slot["end"], leave_time(L, last))), 2)
        note = f"leaves after line {last}: the next lines are about something else"
    slot["until_line"], slot["hold"] = last, round(plan.eff(slot["start"], slot["end"]), 2)
    return note


# ─────────────────────────────────────────────────────────────
# The loop
# ─────────────────────────────────────────────────────────────
Progress = Optional[Callable[[float, str], None]]


def direct(captions: List[Dict[str, Any]], duration: float, options: Options, ledger: Optional[Ledger] = None, topic: str = "",
           progress: Progress = None, cancel: Optional[Callable[[], None]] = None, cuts: Optional[List[List[float]]] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, float]], Dict[str, Any]]:
    """Run the whole director. Returns (picture slots, zooms, report); slots and zooms are empty when the model never answered.

    Five phases, each by the model that is best at it:
      0. the Persian-reading model (Gemma) writes each line's English meaning (`gloss`) and then marks what each line gives to show: a thing
         or an action, said to be done or NOT done, and whether its picture should come before, with or after its word (`understand`);
      1. the planner (Qwen) walks the narration in small windows and decides pictures and zooms, thinking before each; a window it left
         bare although the presenter has been alone for a while is asked again with that fact;
      2. the Persian brain (Gemma) checks every window's decisions against the words really said: fixes a concept that is too literal or
         too broad, drops what does not help, and adds the pictures that were missed (`verify_windows`);
      3. Gemma reviews the whole timeline once (`review`);
      4. Gemma checks line by line that no picture outlasts its subject (`refine_end`).
    `cuts` are the (start, end) seconds the tighten step removes: a picture's `hold` is the time it is really on screen.
    """
    from . import profile

    L = lines_of(captions)
    prof = taste.profile()
    prefs = profile.picture_prefs()
    taste_text = " ".join(x for x in (taste.describe(prof), profile.describe("director")) if x)
    budget = PLAN_THINK.get(options.director_think, 0)
    check_budget = CHECK_THINK.get(options.director_think, CHECK_THINK["light"])
    report: Dict[str, Any] = {"steps": [], "refused": [], "taste": prof, "taste_text": taste_text, "think_tokens": budget, "check_think_tokens": check_budget, "answered": 0, "model": "", "review": None,
                              "verify": [], "seconds": 0.0}
    if not L:
        return [], [], report
    plan = Plan(L, duration, options, prof, cuts, prefs)
    report["prefs"] = {k: prefs.get(k) for k in ("n", "keep", "density", "avoid", "by_kind", "by_timing")}
    started = time.time()
    # Phase 0: the Persian-reading model writes each line's English meaning once (it is usually still loaded from the subtitle steps).
    if progress:
        progress(0.01, "reading the narration")
    # An English narration needs no translation: the planner reads it as it is.
    report["gloss"] = gloss(L, options.language, check_budget) if lang.code(options.language) != "en" else {"lines": 0, "calls": 0, "seconds": 0.0, "error": "", "skipped": "English"}
    if options.images:
        # The first careful pass: what each line gives to show, said to be done or not done, and when its picture should arrive.
        if progress:
            progress(0.04, "marking what each line gives to show")
        if cancel:
            cancel()
        report["understand"] = understand(L, options.language, check_budget)
    cursor, steps, fails = 0, 0, 0
    windows: List[Tuple[int, int]] = []
    # The first seconds are the hook: nothing is added there, so start at the first line that ends after EDGE_START.
    while cursor < len(L) - 1 and L[cursor].end < plan.t0 + EDGE_START:
        cursor += 1
    while cursor < len(L) and steps < 120:
        if cancel:
            cancel()
        steps += 1
        hi = cursor
        while hi + 1 < len(L) and hi + 1 - cursor < WINDOW_LINES and L[hi + 1].end - L[cursor].start <= WINDOW_SECONDS:
            hi += 1
        if progress:
            progress(min(0.7, 0.7 * L[cursor].start / max(1.0, duration)), f"planning {L[cursor].start:.0f}s of {duration:.0f}s")
        t0 = time.time()
        data, meta = brain.plan_json(_system(options), _step_user(plan, cursor, cursor, hi, topic, taste_text), _STEP_SCHEMA,
                                     temperature=0.4, max_tokens=900, language=options.language, think=budget)
        step = {"from_line": cursor, "to_line": hi, "from": round(L[cursor].start, 1), "seconds": round(time.time() - t0, 1), "pictures": 0, "zooms": 0,
                "reasoning": _clip(meta.get("reasoning"), 700), "error": meta.get("error", "")}
        report["model"] = report["model"] or meta.get("planner", "") or meta.get("label", "")
        if not isinstance(data, dict):
            fails += 1
            step["note"] = "no usable answer" + ("; asking again" if fails == 1 else "; moved on")
            report["steps"].append(step)
            if step["error"] and not report["answered"] and fails >= 2:
                break                                 # the model is not there at all: do not retry every window
            if fails >= 2:
                cursor, fails = hi + 1, 0
            continue
        fails = 0
        report["answered"] += 1
        _apply_step(plan, data, cursor, hi, options, step)
        # Laziness guard: a window with nothing in it while the presenter has had the screen alone for a long time is asked once more.
        if options.images and step["pictures"] == 0 and plan.alone_since(L[hi].end) > 9.0 and L[hi].start > plan.t0 + EDGE_START:
            again, meta2 = brain.plan_json(_system(options), _step_user(plan, cursor, cursor, hi, topic, taste_text,
                                           extra=f"IMPORTANT: you placed nothing here, yet the presenter has been alone for {plan.alone_since(L[hi].end):.0f} seconds. "
                                                 "Pick the one or two best words or actions in these lines and show them."), _STEP_SCHEMA,
                                           temperature=0.5, max_tokens=900, language=options.language, think=budget)
            step["asked_again"] = True
            if isinstance(again, dict):
                _apply_step(plan, again, cursor, hi, options, step)
        # Windows are small and every one gets a look: after a picture the next window starts where that picture's lines end (so what follows it
        # is still decided), otherwise after this window.
        placed_to = max([p["until_line"] for p in plan.pictures if p["line"] >= cursor] or [cursor])
        step["next_line"] = max(cursor + 1, min(hi + 1, placed_to + 1)) if step["pictures"] else hi + 1
        windows.append((cursor, hi))
        report["steps"].append(step)
        cursor = step["next_line"]

    if report["answered"] and options.images:
        _finish(plan)
        if progress:
            progress(0.72, "the Persian model checks each step of the plan")
        report["verify"] = verify_windows(plan, windows, options, ledger, topic, progress, cancel)
        _finish(plan)
        if plan.pictures:
            if progress:
                progress(0.9, "the whole edit is reviewed once more")
            report["review"] = review(plan, options, ledger, topic)
        _finish(plan)
        # Every model that is not the planner comes last, so the planner is swapped out once, not once per picture.
        if progress:
            progress(0.93, "checking that every picture matches its word")
        report["matches"] = check_matches(plan, ledger, options.language)
        report["senses"] = check_senses(plan, ledger, options.language)
        if progress:
            progress(0.95, "checking how long each subject is talked about")
        for slot in plan.pictures:
            note = refine_end(plan, slot, ledger, options.language)
            if note:
                slot["why"] = (slot["why"] + " · " + note).strip(" ·")
    if options.images:
        # Last of all, the editor's own word list: what the models left bare although the lesson names it (picture_craft.LEXICON).
        report["filled"] = fill_bare(plan)
    _finish(plan)
    report["refused"] = plan.refused[:40]
    report["seconds"] = round(time.time() - started, 1)
    report["summary"] = {"pictures": len(plan.pictures), "zooms": len(plan.zooms), "mean_hold": round(sum(p["hold"] for p in plan.pictures) / len(plan.pictures), 2) if plan.pictures else 0.0,
                         "coverage": round(plan.covered() / plan.length, 3), "negated": sum(1 for p in plan.pictures if p.get("sense") == "negated"),
                         "early": sum(1 for p in plan.pictures if p.get("timing") == "early"), "late": sum(1 for p in plan.pictures if p.get("timing") == "late"),
                         "added_by_verifier": sum(v.get("added", 0) for v in report["verify"]),
                         "changed_by_verifier": sum(v.get("changed", 0) for v in report["verify"]), "dropped_by_verifier": sum(v.get("dropped", 0) for v in report["verify"])}
    return plan.pictures, plan.zooms, report


def _apply_step(plan: Plan, data: Dict[str, Any], lo: int, hi: int, options: Options, step: Dict[str, Any]) -> None:
    """Put the pictures and zooms of one planner answer through the plan's rules; counts go into `step`."""
    if options.images:
        for raw in (data.get("pictures") or [])[:5]:
            slot, why_not = plan.place_picture(raw, lo, hi) if isinstance(raw, dict) else (None, "not an object")
            if slot is None:
                plan.refused.append(why_not)
                continue
            slot["id"] = f"img_{len(plan.pictures) + 1:02d}"
            plan.add_picture(slot)
            step["pictures"] += 1
    if options.zooms:
        for raw in (data.get("zooms") or [])[:3]:
            z, why_not = plan.place_zoom(raw, lo, hi) if isinstance(raw, dict) else (None, "not an object")
            if z is None:
                plan.refused.append(why_not)
                continue
            plan.add_zoom(z)
            step["zooms"] += 1


BARE = 11.0                 # seconds of the finished video without a picture after which the editor's word list is consulted


def fill_bare(plan: Plan) -> List[str]:
    """Pictures the models left out although the lesson names something that always earns one (picture_craft.LEXICON).

    Looked at last, after both models have had their say: for every stretch of more than BARE seconds with no picture, the lines
    in it are read against the word list, and the first hit that passes the plan's own rules (distance to other pictures, no
    repeat, coverage) is placed, on its word. Repeated until no stretch is that long or nothing more fits. Returns what was
    added, for the report."""
    added: List[str] = []
    L = plan.lines
    # First, pictures the models hung on a word the list knows better. A recogniser writes «فن» for «فنر» (spring) and the model
    # then reads "an art piece"; the word list reads the sound. Only for parts and what a person can be seen doing, where
    # a wrong picture is plainly wrong, and only when the model's picture is not already about it.
    for p in plan.pictures:
        for keyword, concept, kind in picture_craft.lexicon_hits(L[p["line"]].text.split()):
            strong = picture_craft.is_body(concept) or kind == "action" or "cuff" in concept
            same_word = bool(_content_words(keyword) & _content_words(p.get("keyword", "")))
            if strong and same_word and not (_stems(concept) & _stems(p["concept"])):
                added.append(f"{concept} instead of {p['concept']} (line {p['line']})")
                p.update(concept=concept, kind=kind, prompt=picture_craft.built_prompt(concept, kind), why=(p.get("why", "") + " · shown the editor's way").strip(" ·"))
                break
    tried: set = set()
    while len(added) < 12:
        marks = sorted([(plan.t0, plan.t0)] + [(p["start"], p["end"]) for p in plan.pictures] + [(plan.t_end, plan.t_end)])
        gaps = [(a_end, b_start) for (_, a_end), (b_start, _) in zip(marks, marks[1:]) if plan.eff(a_end, b_start) > BARE]
        placed = False
        for a, b in gaps:
            for n in range(len(L)):
                if not (L[n].end >= a + 1.0 and L[n].start <= b - MIN_HOLD - 1.0) or L[n].start > plan.t_end - EDGE_END:
                    continue
                # with the first word of the next line: a two-word name («مقدار کم») is often broken over two subtitles
                spoken = L[n].text.split()
                follows = L[n + 1].text.split()[:1] if n + 1 < len(L) else []
                for keyword, concept, kind in picture_craft.lexicon_hits(spoken + follows):
                    if keyword not in spoken:
                        continue
                    if (n, concept) in tried:
                        continue
                    tried.add((n, concept))
                    if any(_stems(concept) <= _stems(q["concept"]) or _stems(q["concept"]) <= _stems(concept) for q in plan.pictures):
                        continue            # already shown somewhere in the video: the same picture twice fills nothing
                    slot, _ = plan.place_picture({"line": n, "keyword": keyword.strip(" ،.؟!«»"), "concept": concept, "kind": kind, "sense": "shown", "timing": "on", "stay": "short",
                                                  "layout": "cutaway", "strength": "explicit", "sure": True, "prompt": picture_craft.built_prompt(concept, kind),
                                                  "why": "named in a stretch the models left bare (the editor's word list)"}, n, n)
                    if slot is not None:
                        slot["id"] = f"img_{len(plan.pictures) + 1:02d}"
                        plan.add_picture(slot)
                        added.append(f"{concept} (line {n})")
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
        if not placed:
            break
    return added


def _finish(plan: Plan) -> None:
    """Final ids in time order, internal bookkeeping removed, and a last guarantee: no overlap, every hold in range."""
    plan.pictures.sort(key=lambda p: p["start"])
    kept: List[Dict[str, Any]] = []
    for p in plan.pictures:
        if kept and p["start"] < kept[-1]["end"] + MIN_PRESENTER - 0.05:
            continue                # too close behind the picture before it: the earlier one stays, this one goes
        if any(_stems(p["concept"]) <= _stems(q["concept"]) or _stems(q["concept"]) <= _stems(p["concept"]) for q in kept):
            continue                # the very same picture a second time, however far apart: the viewer has seen it
        # The craft's last word (picture_craft.py): the prompt is about the concept, and a red cross only goes over a thing or
        # over somebody using one, never over a picture that already shows a lack or a state ("a hand pushing a full plate away").
        p["prompt"] = picture_craft.prompt_for(p["concept"], p.get("kind", "object"), p["prompt"])
        if p.get("sense") == "negated" and not picture_craft.can_be_crossed(p["concept"], p.get("kind", "object")):
            p["sense"] = "shown"
            p.pop("stamp_at", None)
        p["hold"] = round(plan.eff(p["start"], p["end"]), 2)
        if p["hold"] >= 1.0:
            kept.append(p)
    plan.pictures[:] = kept
    for k, p in enumerate(plan.pictures, start=1):
        p["id"] = f"img_{k:02d}"


# ─────────────────────────────────────────────────────────────
# The second editor: checks every step of the plan
# ─────────────────────────────────────────────────────────────
_VERIFY_SYSTEM = """You are a careful second editor who READS PERSIAN well. A first pass, made quickly and often wrong about Persian, planned the
pictures (AI illustrations over the presenter) of a Persian educational talking-head video. You see some numbered narration lines, each as
`L<number> [second] Persian  =  English meaning`, and the junior's pictures for them. Read the Persian yourself and fix the plan:

1. CHECK every picture listed; `checks` has one entry per picture id:
   - `keep` when its word is really said in its line, the keyword NAMES what is shown, and the concept and prompt follow NAMING THE SUBJECT and
     THE IMAGE PROMPT below.
   - `change` when the moment is right but the concept or prompt is wrong: a wrong meaning (رم is RAM, not "mercy"), a category instead of named
     examples ("the hardware" must become "a graphics card, three fans on a metal heatsink"), one small object alone on an empty page, a sentence turned
     into a scene, or the wrong `kind`/`sense`/`timing`/`stay`. Give the new `concept`, a new `prompt` and the right `kind` and `stay`.
   - `drop` when the word is not really in that line, when the thing was never said (a server rack in a sentence about SSD speed), or when it pictures
     a quality or a process nobody can see (see WHAT EARNS A PICTURE).
   For `keep` and `drop`, leave `concept` and `prompt` as "".
   Always fill `sense` and `timing` with what is right for the picture, reading the verb at the end of the Persian sentence:
   `sense` = `negated` ONLY when the narrator tells the viewer NOT to do or use the thing, to avoid it or go without it (it is then shown
   with a red cross), else `shown`: a negative verb whose subject is the thing itself ("the fans do not let the temperature rise") is `shown`. `timing` = `on` (as the word is said), `early` (a second before: an action whose verb comes last, the first of a list),
   `late` (just after the word: a result, the answer to a question, a surprise). A picture whose sense is wrong says the opposite of the narrator:
   that is the worst mistake, fix it with `change`.
2. ADD in `adds` the pictures the junior MISSED, in the order of WHAT EARNS A PICTURE: the video's subject in its first sentence, a named part,
   a state on screen a viewer can be seen looking at, another device or the next video's subject, named people, an amount hands can show; one
   that has no picture yet, up to the number asked for, and ONLY on a line that is not marked
   `[no picture]` and is far enough from every picture (the Limits say how many lines). Never an idea, never a concept already in
   the junior's list or shown elsewhere: such an add is thrown away, so an empty `adds` is better than a doubtful one. An action
   ("typing a command") is a good add next to an object ("a keyboard").
   Fields as the junior's: `line`, `keyword` (copied exactly from the Persian of that line), `kind` object/action, `sense`, `timing`, `stay`, `layout` cutaway/card,
   `strength` explicit/idea, `concept`, `prompt`, `why`.
`stay`: flash 1.4 s (named in passing), short 2.0 s (default), long 3.0 s (the video's subject arriving, or the next line still explains it). `note`: one short sentence.

""" + picture_craft.WHAT + "\n\n" + picture_craft.NAMING + "\n\n" + picture_craft.LOOK

_CHECK_PROPS = {"verdict": {"type": "string", "enum": ["keep", "change", "drop"]}, "concept": _text(70), "prompt": _text(340),
                "kind": {"type": "string", "enum": ["object", "action"]}, "sense": {"type": "string", "enum": list(SENSES)},
                "timing": {"type": "string", "enum": list(TIMINGS)}, "stay": {"type": "string", "enum": ["flash", "short", "long"]}, "why": _text(100)}


def _verify_schema(ids: List[str]) -> Dict[str, Any]:
    """The second editor's answer shape for these picture ids: `checks` is an object with one REQUIRED entry per id, so the grammar makes it
    give a verdict for every picture (a list could be, and was, answered empty)."""
    check = {"type": "object", "properties": _CHECK_PROPS, "required": list(_CHECK_PROPS)}
    return {"type": "object",
            "properties": {"checks": {"type": "object", "properties": {i: check for i in ids}, "required": ids},
                           "adds": {"type": "array", "items": _PICTURE_SCHEMA, "maxItems": 4}, "note": _text(200)},
            "required": ["checks", "adds", "note"]}


def verify_chunks(windows: List[Tuple[int, int]], lines: List[Line]) -> List[Tuple[int, int]]:
    """Consecutive planner windows joined into the chunks the second editor checks in one call: at most VERIFY_LINES lines and
    VERIFY_SECONDS seconds each (a window larger than that stays on its own). Fewer, larger calls for a model that reads well."""
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted(windows):
        if out and hi - out[-1][0] + 1 <= VERIFY_LINES and lines[hi].end - lines[out[-1][0]].start <= VERIFY_SECONDS and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def verify_windows(plan: Plan, windows: List[Tuple[int, int]], options: Options, ledger: Optional[Ledger], topic: str,
                   progress: Progress = None, cancel: Optional[Callable[[], None]] = None) -> List[Dict[str, Any]]:
    """The Persian-reading model checks the planner's work chunk by chunk (`verify_chunks`) and applies what it finds through the same rules.

    For every chunk it sees the lines and the pictures placed in them, and returns a verdict per picture (keep / change / drop) and
    the pictures that are missing. Changes re-time through `Plan.restay`; additions go through `Plan.place_picture`, so nothing it says
    can break a rule. A chunk whose answer is unusable is left as the planner made it.
    """
    L = plan.lines
    out: List[Dict[str, Any]] = []
    budget = CHECK_THINK.get(options.director_think, CHECK_THINK["light"])
    chunks = verify_chunks(windows, L)
    todo = list(chunks)
    done = 0
    while todo:
        lo, hi = todo.pop(0)
        if cancel:
            cancel()
        if progress:
            progress(0.72 + 0.17 * min(1.0, done / max(1, len(chunks))), f"checking the plan for {L[lo].start:.0f}s")
        done += 1
        mine = [p for p in plan.pictures if lo <= p["line"] <= hi]
        lines = _line_rows(plan, lo, hi)
        have = "\n".join(f"- {p['id']}: line {p['line']}, word «{p['keyword']}», concept «{p['concept']}», {p['kind']}, {p.get('sense', 'shown')}, {p.get('timing', 'on')}, {p['stay']}" for p in mine) or "(no pictures)"
        quota = _quota(plan, lo, hi)
        user = ((f"Topic: {topic}\n" if topic else "") + f"Window: lines L{lo}-L{hi}. These {plan.eff(L[lo].start, L[hi].end):.0f} seconds should END with about {quota} pictures "
                f"in total when they name or do something drawable; the junior placed {len(mine)}. For each one you drop you may add one elsewhere, "
                f"and {max(0, quota - len(mine))} more.\n"
                + "\nNarration:\n" + lines + "\n\nThe junior's pictures:\n" + have + "\n\n" + _limits(plan, lo, hi, mine))
        ids = [p["id"] for p in mine]
        data, meta = brain.ask_json(_VERIFY_SYSTEM, user, _verify_schema(ids), temperature=0.3, max_tokens=300 + 140 * len(ids) + 400,
                                    language=options.language, think=budget)
        row: Dict[str, Any] = {"from_line": lo, "to_line": hi, "kept": 0, "changed": 0, "dropped": 0, "added": 0, "note": "", "error": meta.get("error", "")}
        out.append(row)
        if not isinstance(data, dict):
            # A chunk the model could not answer is asked again as the planner's smaller windows (once: those are never split further).
            parts = [(a, b) for a, b in windows if lo <= a and b <= hi]
            if len(parts) > 1 and (lo, hi) in chunks:
                todo[:0] = parts
                row["note"] = "no usable answer; asked again window by window"
            continue
        row["note"] = _clip(data.get("note"), 200)
        by_id = {p["id"]: p for p in mine}
        checks = data.get("checks") or {}
        if isinstance(checks, dict):           # {"img_01": {...}}: the shape the schema asks for
            checks = [{**c, "id": i} for i, c in checks.items() if isinstance(c, dict)]
        for c in checks:
            p = by_id.get(c.get("id")) if isinstance(c, dict) else None
            if p is None or p not in plan.pictures:
                continue
            verdict = c.get("verdict")
            if verdict == "drop":
                # An opinion is not enough to delete a picture: the measured readout must not contradict it. A second editor that
                # dropped three of four correct pictures in one window was the main reason edits came out thin.
                score = match_probability(plan, p, ledger, options.language)
                if score is not None and score >= 0.5:
                    row["kept"] += 1
                    plan.refused.append(f"drop of '{p['concept']}' overruled: it matches its line ({score:.2f})")
                    continue
                plan.pictures.remove(p)
                row["dropped"] += 1
            elif verdict == "change":
                prompt, concept = _clip(c.get("prompt"), 400), _clip(c.get("concept"), 80)
                if concept:
                    concept, c["kind"] = picture_craft.shown_as(concept, c["kind"] if c.get("kind") in ("object", "action") else p["kind"])
                changed = False
                if concept and len(concept.split()) <= 12 and concept.lower() != p["concept"].lower():
                    problem = plan.concept_problem(concept, p["start"], ignore=p, line=p["line"], kind=c["kind"] if c.get("kind") in ("object", "action") else p["kind"])
                    if problem:
                        plan.refused.append("changed: " + problem)
                        prompt = ""                 # the new prompt belongs to the refused concept: keep the old one too
                    else:
                        p["concept"], changed = concept, True
                if len(prompt) >= 20 and not _PERSIAN.search(prompt) and prompt != p["prompt"]:
                    p["prompt"], changed = prompt, True
                if c.get("kind") in ("object", "action") and c["kind"] != p["kind"]:
                    p["kind"], changed = c["kind"], True
                if c.get("stay") in STAY and c["stay"] != p["stay"] and plan.restay(p, c["stay"]):
                    changed = True
                if changed:
                    p["why"] = (_clip(c.get("why"), 120) + " · checked").strip(" ·")
                    row["changed"] += 1
            else:
                row["kept"] += 1
            # Sense and timing are checked for every picture that stays, whatever the verdict: a wrong sense shows the opposite of what is said.
            if p in plan.pictures and plan.retime(p, c.get("sense"), c.get("timing")) and verdict != "change":
                row["kept"] -= 1
                row["changed"] += 1
        # Additions fill the window up to its quota, counted AFTER the drops above: a dropped picture leaves room for a better one.
        room = max(0, quota - sum(1 for p in plan.pictures if lo <= p["line"] <= hi))
        for raw in (data.get("adds") or [])[:4]:
            if row["added"] >= room:
                break
            slot, why_not = plan.place_picture(raw, lo, hi) if isinstance(raw, dict) else (None, "not an object")
            if slot is None:
                plan.refused.append("added: " + why_not)
                continue
            slot["id"] = f"img_x{len(plan.pictures) + 1:02d}"
            slot["why"] = (slot["why"] + " · added by the second editor").strip(" ·")
            plan.add_picture(slot)
            row["added"] += 1
    return out


def match_probability(plan: Plan, p: Dict[str, Any], ledger: Optional[Ledger], language: str) -> Optional[float]:
    """How likely picture `p` is a correct illustration of its line (0..1), read from the model's yes/no log-probabilities; None when
    the model is unavailable.

    Worded as what a viewer sees, then one plain question. Measured on 11 known cases: every right picture 0.98 or more, every wrong
    one 0.16 or less ("Does the picture match what the word means, or show the thing or action it describes?" gave a wrench for
    «اصلاح» 0.90).
    """
    line = plan.lines[p["line"]]
    meaning = f"\nIn English: {line.english}" if line.english else ""
    d = brain.yes_no("director.matches", p["id"], f"A narrator says (Persian): {line.text}{meaning}\nWhile the word «{p['keyword']}» is said, the video shows a picture of: {p['concept']}.",
                     "Is that picture a correct illustration of what the narrator is talking about here?", ledger=ledger, language=language, note=p["concept"])
    return None if d is None else d.p_yes()


_SENSE_OPTIONS = ["the sentence says people do NOT eat, drink, use or do it, or should avoid it",
                  "the sentence says it is eaten, used, done, recommended or simply talked about",
                  "it is the one acting in the sentence: it does (or does not do) something to another thing"]
REFUSED_MIN = 0.6           # a cross stays only when the readout is at least this sure the thing is refused ...
REFUSED_ADD = 0.85          # ... and a plain picture on a line with a negative word gets one only above this


def refused_probability(plan: Plan, p: Dict[str, Any], ledger: Optional[Ledger], language: str) -> Optional[float]:
    """How likely the narrator is telling the viewer NOT to do, eat or use what picture `p` shows (0..1); None without a model.

    A three-way readout of the model's log-probabilities over the picture's line and the next one, with their English meaning:
    refused / used or talked about / the thing itself is acting. Measured on 17 sentences: every plain prohibition («نمک نخورید»,
    «بدون شکر», «پرهیز کنید», «هرگز … ندید») scored 0.98 or more, and every sentence where the thing is the one acting («غذاهای
    شور اجازه نمی‌دن …») or merely discussed 0.02 or less. A yes/no question could not tell those apart (0.5 to 0.99 for both).
    Conditions («وقتی آب نمی‌نوشید») score low too, on purpose: a cross over water there would read as "do not drink water".
    """
    L = plan.lines
    rows = L[p["line"]: min(len(L), p["line"] + 2)]
    said = " ".join(r.text for r in rows)
    meaning = " ".join(r.english for r in rows if r.english)
    try:
        d = brain.decide("director.refused", p["id"], f"A narrator says (Persian): {said}" + (f"\nIn English: {meaning}" if meaning else ""),
                         f"What does the sentence say about «{p['keyword']}» ({p['concept']})?", _SENSE_OPTIONS, ledger=ledger, language=language, note=p["concept"])
    except Exception:
        return None
    return None if d is None else d.probs[0]


def check_senses(plan: Plan, ledger: Optional[Ledger], language: str) -> Dict[str, Any]:
    """The last word on every red cross. A picture marked `negated` keeps its cross only when `refused_probability` agrees
    (REFUSED_MIN); a plain picture whose line has a negative word after its keyword gets one when the readout is very sure
    (REFUSED_ADD). A wrong cross says the opposite of the narrator, so the models' opinions alone never decide it.
    Returns the concepts whose cross was removed and added."""
    out: Dict[str, Any] = {"removed": [], "added": []}
    L = plan.lines
    for p in list(plan.pictures):
        negated = p.get("sense") == "negated"
        if not negated and negator_time(L, p["line"], keyword_time(L, p["line"], p["keyword"], p["line"] + 1), min(len(L) - 1, p["line"] + 1)) is None:
            continue
        score = refused_probability(plan, p, ledger, language)
        if score is None:
            continue
        if negated and score < REFUSED_MIN:
            plan.set_sense(p, "shown")
            out["removed"].append(f"{p['concept']} ({score:.2f})")
        elif not negated and score >= REFUSED_ADD:
            plan.set_sense(p, "negated")
            out["added"].append(f"{p['concept']} ({score:.2f})")
    return out


def check_matches(plan: Plan, ledger: Optional[Ledger], language: str) -> Dict[str, Any]:
    """Ask, for every picture, whether it is a correct illustration of its line (`match_probability`); drop the ones that clearly are not.

    Only a picture scored under MATCH_MIN is removed, and at least one picture always stays.
    """
    dropped: List[str] = []
    for p in list(plan.pictures):
        score = match_probability(plan, p, ledger, language)
        if score is not None and score < MATCH_MIN and len(plan.pictures) > 1:
            plan.pictures.remove(p)
            dropped.append(f"{p['concept']} ({p['keyword']})")
    return {"dropped": dropped}


# ─────────────────────────────────────────────────────────────
# The whole timeline, once
# ─────────────────────────────────────────────────────────────
def review(plan: Plan, options: Options, ledger: Optional[Ledger], topic: str) -> Dict[str, Any]:
    """One pass over the finished timeline by the Persian-reading model; applies the edits that pass the same rules as a first decision."""
    _finish(plan)
    L = plan.lines
    brief = "\n".join(f"L{line.n} [{line.start:.0f}s] " + (line.english or " ".join(line.text.split()[:9])) for line in L)
    placed = "\n".join(f"- {p['id']} [{p['start']:.1f}-{p['end']:.1f}s = {p['hold']:.1f}s, {p['layout']}, {p['stay']}] line {p['line']}, {p['kind']}: {p['concept']} (word «{p['keyword']}»)" for p in plan.pictures)
    system = (
        "You are a senior video editor giving a finished picture edit one last look. The video is a Persian educational talking-head lesson; the pictures "
        "are AI illustrations shown over the presenter. Every picture was already timed to its word and checked against it, so do NOT judge timing "
        "(early, late, how fast the topic moves on) and do NOT remove a picture because the lesson goes on to something else: that is what short "
        "pictures are for. Most edits need NO change; an empty `edits` list is the usual, correct answer.\n"
        "Only these three edits exist:\n"
        "1. `drop`: ONLY when two pictures show nearly the same thing (drop the weaker one), or a picture sits on the sign-off (the last line: goodbye, "
        "thanks, see you next time).\n"
        "2. `stay`: make a picture shorter (`flash` or `short`) when the line after it is clearly about something else and it is `long`.\n"
        "3. `layout`: `card` for a picture that explains over several lines, `cutaway` for one named thing.\n"
        "Use the picture's id. Leave unused fields at short / cutaway. `verdict`: one short sentence."
    )
    user = (f"Topic: {topic}\n" if topic else "") + f"Video {plan.length:.0f}s. Pictures cover {plan.covered() / plan.length:.0%}.\n\nNarration (each line in English, or its first Persian words):\n{brief}\n\nPictures:\n{placed}"
    data, meta = brain.ask_json(system, user, _REVIEW_SCHEMA, temperature=0.3, max_tokens=700, language=options.language, think=CHECK_THINK.get(options.director_think, CHECK_THINK["light"]))
    out: Dict[str, Any] = {"verdict": "", "applied": [], "refused": [], "error": meta.get("error", ""), "reasoning": _clip(meta.get("reasoning"), 700)}
    if not isinstance(data, dict):
        return out
    out["verdict"] = _clip(data.get("verdict"), 300)
    by_id = {p["id"]: p for p in plan.pictures}
    for e in (data.get("edits") or [])[:6]:
        if not isinstance(e, dict) or e.get("id") not in by_id:
            continue
        p = by_id[e["id"]]
        action = e.get("action")
        if action == "drop":
            # A review may only delete what code can confirm: a near-duplicate of another picture, or one on the sign-off line. A small
            # model's own reasons for deleting ("too late", "the topic moves on") were wrong on correct pictures and emptied good edits.
            twin = any(q is not p and _similar(q["concept"], p["concept"]) for q in plan.pictures)
            if len(plan.pictures) > 1 and (twin or p["line"] >= len(plan.lines) - 1):
                plan.pictures.remove(p)
                out["applied"].append({"id": p["id"], "action": "drop", "why": _clip(e.get("why"), 160)})
            else:
                out["refused"].append(f"{p['id']}: a review may only drop a duplicate or a picture on the sign-off")
        elif action == "layout" and e.get("layout") in ("cutaway", "card") and e["layout"] != p["layout"] and plan.options.image_style == "auto":
            p["layout"] = e["layout"]
            out["applied"].append({"id": p["id"], "action": f"layout → {p['layout']}", "why": _clip(e.get("why"), 160)})
        elif action == "stay" and e.get("stay") in STAY and e["stay"] != p["stay"]:
            before = p["hold"]
            if plan.restay(p, e["stay"]):
                out["applied"].append({"id": p["id"], "action": f"stay {before:.1f}s → {p['hold']:.1f}s", "why": _clip(e.get("why"), 160)})
                continue
            out["refused"].append(f"{p['id']}: cannot change how long it stays")
    return out


def check(slots: List[Dict[str, Any]], duration: float, options: Options) -> List[Dict[str, str]]:
    """Rule check of a finished director plan: `[{level, text}]`, empty when everything holds (the Review tab shows these)."""
    issues: List[Dict[str, str]] = []
    marks = sorted(slots, key=lambda s: s["start"])
    for s in marks:
        hold = s.get("hold", s["end"] - s["start"])
        if s["start"] < 0 or s["end"] > duration + 0.05 or s["end"] - s["start"] < 1.0:
            issues.append({"level": "error", "text": f"{s['id']} has an impossible time range"})
        elif hold > options.image_max_hold + 0.05:
            issues.append({"level": "warn", "text": f"{s['id']} stays {hold:.1f}s, longer than the {options.image_max_hold:.0f}s limit"})
    for a, b in zip(marks, marks[1:]):
        if b["start"] < a["end"] - 0.01:
            issues.append({"level": "error", "text": f"{a['id']} and {b['id']} overlap"})
        elif b["start"] - a["end"] < MIN_PRESENTER - 0.06:
            issues.append({"level": "warn", "text": f"{a['id']} and {b['id']} leave the presenter only {b['start'] - a['end']:.1f}s"})
    shown = sum(s["end"] - s["start"] for s in marks)
    if duration and shown / duration > MAX_COVERAGE + 0.02:
        issues.append({"level": "warn", "text": f"pictures cover {shown / duration:.0%} of the video"})
    return issues
