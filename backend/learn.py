# -*- coding: utf-8 -*-
"""
learn.py — what the studio has learned from your edits, kept between sessions.

Every time you fix the wording of a subtitle (a mishearing like «قضا» that should be «غذا»), the studio notes the pair
"wrong -> right". The notes are saved in `memory/learned.json`, so they are still there next week, and they are used the
next time the same wrong word shows up: when subtitles are made (the rules pass in `text_normalizer.normalize_text_rules`, so
Subtitles, Studio and Auto Edit all get them), when you press "Fix the subtitles now", and as extra hints for the speech
recogniser (the right words are handed to Whisper as hot words).

How a correction is learned
  * The caption's text before and after is compared word by word (letters are folded first, so «ي» and «ی», or a missing
    half-space, do not count as a change). A stretch of at most three words replaced by at most three words is a correction.
    Words only added or only removed are not corrections (that is editing, not fixing a mishearing).
  * The same pair again adds one to its count. Fixing it back the other way switches the old pair off.

Inflected forms
  A correction for one word also covers that word with a common ending (ها، های، هایی، ی، ای، تر، اش، ...): «قضا» → «غذا» fixes
  «قضاها», «قضاهای», «قضاهایی», «قضایی» and «قضای» too, keeping the ending («قضاهایی» → «غذاهایی»). Whisper writes these forms as
  often as the bare word, so without this the fix seems to "do nothing" on most of the subtitles. Fixing «قضاهای» → «غذاهای» by hand
  is remembered as «قضا» → «غذا» for the same reason.

When a correction is applied by itself
  The Rust server (judge.rs) judges every correction and writes the verdict into each entry: `scope` ("anywhere", "context" or
  "held"), `why`, a `note` for the panel and `hot` (may the right words be given to the recogniser). This module only obeys it:
  * anywhere: whenever the wrong words appear;
  * context: only where the words around it are the same as when you fixed it (all of them for a very common word), so one
    fix for one sentence does not rewrite every sentence;
  * verify: a swap between two real words. Auto Edit asks the model about each place (`apply_tokens(verify=True)` hands those
    places over, flagged, and auto/transcript.memory_read decides); every other caller reads it as context;
  * held (switched off, changed back later, putting in a word that is not a word ...): never.
  A file without a verdict (written by an older version, or in tests without the server) is read the older way: pinned, typed
  in by hand or seen twice means everywhere, seen once means next to the same words.

The file is written to a temporary name first and moved into place, so a crash never leaves half a file.
"""
from __future__ import annotations

import difflib
import json
import re
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMORY_FILE = PROJECT_ROOT / "memory" / "learned.json"
MAX_WORDS = 3          # longest wrong / right stretch that counts as a correction
MAX_ENTRIES = 2000

# Fixes the user asked for by name; created the first time the memory file is made.
SEED = [("قضا", "غذا")]

_DIACRITICS = re.compile("[ً-ٰٟـۖ-ۭ]")
_EDGE = re.compile(r"^[\s\"'«»()\[\]{}<>.,،؛:!؟?…\-–—]+|[\s\"'«»()\[\]{}<>.,،؛:!؟?…\-–—]+$")
_FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا", "‌": "", "‍": "", "‏": "", "‎": ""})

# Endings a word takes in Persian (plural, "-ish", ezafe, possessives, comparative). The longest is tried first.
SUFFIXES = ("هایی", "های", "ها", "ترین", "تر", "یی", "ی", "مان", "تان", "شان", "ام", "ات", "اش", "م", "ت", "ش")
# The endings a fix is generalised over when it is learned (a plural or "-ish" ending says the mistake is in the stem; "my"/"your" endings do not).
_GENERAL = {"هایی", "های", "ها", "ترین", "تر", "یی", "ی"}
_NON_JOINERS = set("ادذرزژو")   # letters that do not join to the next one, so no half-space is needed after them
_ZWNJ = "‌"

_lock = threading.RLock()
_path: Path = MEMORY_FILE


def configure(path: Optional[Path]) -> None:
    """Point the memory at another file (tests); None puts it back."""
    global _path
    _path = Path(path) if path else MEMORY_FILE


def key(word: str) -> str:
    """The form of a word used to compare words: letters folded, marks, half-spaces and edge punctuation dropped."""
    w = unicodedata.normalize("NFKC", str(word or ""))
    w = _DIACRITICS.sub("", w).translate(_FOLD)
    w = _EDGE.sub("", w)
    return w.lower()


def _edges(token: str) -> Tuple[str, str]:
    """The punctuation a token starts and ends with, so a replacement can keep it ("قضا،" -> "غذا،")."""
    m = re.match(r"^([\s\"'«»()\[\]{}<>]*)", token)
    lead = m.group(1) if m else ""
    n = re.search(r"([\s\"'«»()\[\]{}<>.,،؛:!؟?…\-–—]*)$", token)
    return lead, (n.group(1) if n else "")


# ───────────────────────── the file ─────────────────────────
def _empty() -> Dict[str, Any]:
    now = time.time()
    return {"version": 1, "corrections": [_entry(w, r, source="manual", pinned=True, now=now) for w, r in SEED], "prefs": {}}


def _entry(wrong: str, right: str, *, source: str, pinned: bool = False, prev: str = "", nxt: str = "", now: Optional[float] = None) -> Dict[str, Any]:
    now = now or time.time()
    return {"id": f"m_{uuid.uuid4().hex[:8]}", "wrong": wrong.strip(), "right": right.strip(), "count": 1, "prev": prev, "next": nxt, "source": source,
            "pinned": pinned, "enabled": True, "first": now, "last": now}


def load() -> Dict[str, Any]:
    with _lock:
        if not _path.is_file():
            data = _empty()
            save(data)
            return data
        try:
            data = json.loads(_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = _empty()
        data.setdefault("corrections", [])
        data.setdefault("prefs", {})
        return data


def save(data: Dict[str, Any]) -> None:
    with _lock:
        _path.parent.mkdir(parents=True, exist_ok=True)
        data["corrections"] = sorted(data["corrections"], key=lambda e: (e.get("last") or 0), reverse=True)[:MAX_ENTRIES]
        tmp = _path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(_path)


def splits(word: str) -> List[Tuple[str, str]]:
    """Every way to read a word as stem + common ending, longest stem first ("قضایی" -> [("قضای", "ی"), ("قضا", "یی"), ("قض", "ایی")]).
    Both parts are folded (see `key`); a stem keeps at least two letters. Empty when the word has no common ending."""
    k = key(word)
    found = [(k[: -len(suf)], suf) for suf in SUFFIXES if k.endswith(suf) and len(k) - len(suf) >= 2]
    return sorted(found, key=lambda x: -len(x[0]))


def _join_ending(right: str, ending: str) -> str:
    """The corrected word with the ending put back: a half-space before ها / تر after a letter that joins forward ("نان" + "ها" -> "نان‌ها")."""
    if ending.startswith(("ه", "ت")) and ending in ("ها", "های", "هایی", "تر", "ترین") and right and right[-1] not in _NON_JOINERS and right[-1] != _ZWNJ:
        return right + _ZWNJ + ending
    return right + ending


def _tokens(text: str) -> List[str]:
    return [t for t in str(text or "").split() if t]


def _same(a: Dict[str, Any], wrong: str, right: str) -> bool:
    return [key(w) for w in _tokens(a["wrong"])] == [key(w) for w in _tokens(wrong)] and [key(w) for w in _tokens(a["right"])] == [key(w) for w in _tokens(right)]


# ───────────────────────── learning ─────────────────────────
def corrections_in(before: str, after: str) -> List[Dict[str, str]]:
    """The wrong -> right pairs that turn `before` into `after`, each with the word on either side of it."""
    a, b = _tokens(before), _tokens(after)
    ka, kb = [key(t) for t in a], [key(t) for t in b]
    out: List[Dict[str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ka, b=kb, autojunk=False).get_opcodes():
        if tag != "replace" or not (1 <= i2 - i1 <= MAX_WORDS and 1 <= j2 - j1 <= MAX_WORDS):
            continue
        wrong = " ".join(_EDGE.sub("", t) or t for t in a[i1:i2])
        right = " ".join(_EDGE.sub("", t) or t for t in b[j1:j2])
        if not key(wrong) or not key(right) or key(wrong) == key(right):
            continue
        if len(key(wrong)) < 2 and len(key(right)) < 2:
            continue
        if re.fullmatch(r"[\d\W_]+", key(wrong) + key(right)):
            continue
        prev_word, next_word = key(a[i1 - 1]) if i1 > 0 else "", key(a[i2]) if i2 < len(a) else ""
        # «قضاهای» -> «غذاهای»: the same ending on both sides means the mistake is in the stem; remember the stem, which covers every form.
        if len(_tokens(wrong)) == 1 and len(_tokens(right)) == 1:
            # Both words must end in the same (longest) ending: «قضاهای» / «غذاهای» ("های"), but not «قضاهای» / «غذایی», where only the last
            # letter happens to agree. Then the mistake is in the stem, and the stem is what is remembered.
            sw, sr = splits(wrong), splits(right)
            lw = max(sw, key=lambda x: len(x[1])) if sw else None
            lr = max(sr, key=lambda x: len(x[1])) if sr else None
            if lw and lr and lw[1] == lr[1] and lw[1] in _GENERAL and lw[0] != lr[0]:
                wrong, right = _stem_surface(_EDGE.sub("", wrong), lw[1]), _stem_surface(_EDGE.sub("", right), lr[1])
        out.append({"wrong": wrong, "right": right, "prev": prev_word, "next": next_word})
    return out


def _stem_surface(word: str, ending: str) -> str:
    """The written form of `word` without its (folded) `ending`, keeping the letters as the user typed them."""
    stem = key(word)[: -len(ending)]
    cut = word
    while cut and key(cut) != stem:
        cut = cut[:-1]
    return cut.rstrip(_ZWNJ) or word


def learn(before: str, after: str) -> List[Dict[str, Any]]:
    """Note the corrections that turn `before` into `after`. Returns the entries that were added or counted again."""
    found = corrections_in(before, after)
    if not found:
        return []
    with _lock:
        data = load()
        touched: List[Dict[str, Any]] = []
        now = time.time()
        for c in found:
            # Fixing a correction back the other way means it was wrong: switch it off.
            for e in data["corrections"]:
                if _same(e, c["right"], c["wrong"]) and e.get("enabled") and not e.get("pinned"):
                    e["enabled"] = False
            hit = next((e for e in data["corrections"] if _same(e, c["wrong"], c["right"])), None)
            if hit:
                hit["count"] = int(hit.get("count", 1)) + 1
                hit["last"] = now
                hit["enabled"] = True if hit.get("source") != "manual" else hit.get("enabled", True)
                touched.append(hit)
            else:
                e = _entry(c["wrong"], c["right"], source="edit", prev=c["prev"], nxt=c["next"], now=now)
                data["corrections"].append(e)
                touched.append(e)
        save(data)
        return touched


# ───────────────────────── using it ─────────────────────────
def _active(e: Dict[str, Any]) -> bool:
    return bool(e.get("enabled", True)) and e.get("scope") != "held"


def _applies(e: Dict[str, Any], prev: str, nxt: str, verify: bool = False) -> bool:
    """Whether a correction may be used at a place whose neighbours are `prev` and `nxt` (already folded). The server's verdict
    (`scope`) decides; an entry without one is read the older way (see the module notes). With `verify`, a `verify` entry applies
    anywhere (the caller must then ask a model)."""
    if not _active(e):
        return False
    scope = e.get("scope")
    if scope == "anywhere" or (scope == "verify" and verify) or (scope is None and (e.get("pinned") or e.get("source") == "manual" or int(e.get("count", 1)) >= 2)):
        return True
    hits = [e[k] == here for k, here in (("prev", prev), ("next", nxt)) if e.get(k)]
    # a very common wrong word needs every neighbour the fix remembers, anything else one of them
    return bool(hits) and (all(hits) if e.get("why") == "common" else any(hits))


def _extends(e: Dict[str, Any]) -> bool:
    """Is one side of the fix the other with letters added («غذا» -> «غذاها»)? An ending put on such a fix would double it
    («غذاهای» -> «غذاهاهای»), so it is used on the exact word only."""
    w, r = " ".join(key(t) for t in _tokens(e["wrong"])), " ".join(key(t) for t in _tokens(e["right"]))
    return w != r and (r.startswith(w) or w.startswith(r))


def _table(data: Optional[Dict[str, Any]] = None) -> Dict[Tuple[str, ...], List[Dict[str, Any]]]:
    table: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
    for e in (data or load())["corrections"]:
        if _active(e):
            ks = tuple(key(t) for t in _tokens(e["wrong"]))
            if ks and all(ks):
                table.setdefault(ks, []).append(e)
    for items in table.values():
        items.sort(key=lambda e: (e.get("pinned") or e.get("source") == "manual", e.get("count", 1), e.get("last", 0)), reverse=True)
    return table


def apply_tokens(tokens: List[str], data: Optional[Dict[str, Any]] = None, verify: bool = False) -> Tuple[List[str], List[Dict[str, Any]]]:
    """The tokens with learned corrections applied (longest wrong stretch first), and what was changed.

    A change is {"at": index in the input, "n": tokens replaced, "wrong", "right", "id", "scope", "beside"}. Punctuation around the replaced
    stretch is kept. `verify=True` also returns the places of `verify` corrections (see the module notes); the caller must check
    each one before using it.
    """
    table = _table(data)
    if not table:
        return list(tokens), []
    keys = [key(t) for t in tokens]
    out: List[str] = []
    changes: List[Dict[str, Any]] = []
    i = 0
    while i < len(tokens):
        done = False
        for n in range(min(MAX_WORDS, len(tokens) - i), 0, -1):
            ending = ""
            entries = table.get(tuple(keys[i:i + n]))
            if not entries and n == 1:
                # the word with an ending: «قضاهایی» is «قضا» + «هایی»
                for stem, suf in splits(tokens[i]):
                    entries = table.get((stem,))
                    if entries:
                        ending = suf
                        break
            if not entries:
                continue
            prev = keys[i - 1] if i > 0 else ""
            nxt = keys[i + n] if i + n < len(tokens) else ""
            e = next((x for x in entries if _applies(x, prev, nxt, verify) and (not ending or (x.get("inflect", True) and not _extends(x)))), None)
            if not e:
                continue
            lead, _ = _edges(tokens[i])
            _, tail = _edges(tokens[i + n - 1])
            new = _tokens(e["right"])
            if not new:
                continue
            if ending:
                new[-1] = _join_ending(new[-1], ending)
            new[0] = lead + new[0]
            new[-1] = new[-1] + tail
            if [key(t) for t in new] == keys[i:i + n]:
                continue
            out += new
            changes.append({"at": i, "n": n, "wrong": " ".join(tokens[i:i + n]), "right": " ".join(new), "id": e["id"], "scope": e.get("scope"),
                            "beside": _applies(e, prev, nxt)})        # would it apply without a model: next to the words it was made beside?
            i += n
            done = True
            break
        if not done:
            out.append(tokens[i])
            i += 1
    return out, changes


def apply_text(text: str) -> Tuple[str, int]:
    """A caption's text with learned corrections applied, and how many were made. Used by the subtitle rules pass."""
    tokens = text.split(" ")
    if not any(tokens):
        return text, 0
    out, changes = apply_tokens([t for t in tokens if t])
    return (" ".join(out), len(changes)) if changes else (text, 0)


def _consistent_words(cap: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The caption's words, made to agree with its text. The text is what is on screen: if it was changed without its words
    (so the two disagree), the words are rebuilt from the text, sharing the caption's time by word length, so a fix is never
    missed because the words were stale. A caption whose words already match its text is returned as it is."""
    words = list(cap.get("words") or [])
    tokens = _tokens(cap.get("text"))
    if not words or not tokens or [key(str(w.get("text") or "")) for w in words] == [key(t) for t in tokens]:
        return words
    start = float(words[0].get("start", cap.get("start", 0.0)))
    end = float(words[-1].get("end", cap.get("end", start)))
    weights = [max(1, len(t)) for t in tokens]
    out: List[Dict[str, Any]] = []
    t0 = start
    for idx, (tok, wt) in enumerate(zip(tokens, weights)):
        piece = (end - start) * wt / sum(weights)
        src = words[min(idx, len(words) - 1)]
        out.append({**src, "id": src["id"] if idx < len(words) else f"{src['id']}_T{idx}", "text": tok, "start": round(t0, 3), "end": round(t0 + piece, 3)})
        t0 += piece
    return out


def apply_to_captions(captions: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Caption dicts (the studio's shape) with learned corrections applied to their words. Timings and word flags are kept;
    where a correction has a different number of words the replaced stretch's time is shared out by word length."""
    data = load()
    changed: List[Dict[str, Any]] = []
    result: List[Dict[str, Any]] = []
    for cap in captions:
        words = _consistent_words(cap)
        if not words:
            tokens = [t for t in str(cap.get("text") or "").split() if t]
            new, ch = apply_tokens(tokens, data)
            if ch:
                changed.append({"caption_id": cap.get("id"), "before": " ".join(tokens), "after": " ".join(new)})
                result.append({**cap, "text": " ".join(new)})
            else:
                result.append(cap)
            continue
        new_tokens, ch = apply_tokens([str(w.get("text") or "") for w in words], data)
        if not ch:
            result.append(cap)
            continue
        out_words: List[Dict[str, Any]] = []
        cursor = 0
        by_at = {c["at"]: c for c in ch}
        k = 0
        i = 0
        while i < len(words):
            c = by_at.get(i)
            if not c:
                out_words.append(words[i])
                i += 1
                continue
            span = words[i:i + c["n"]]
            right = _tokens(c["right"])
            start, end = float(span[0]["start"]), float(span[-1]["end"])
            weights = [max(1, len(t)) for t in right]
            t0 = start
            for idx, (tok, wt) in enumerate(zip(right, weights)):
                piece = (end - start) * wt / sum(weights)
                src = span[min(idx, len(span) - 1)]
                out_words.append({**src, "id": src["id"] if idx < len(span) else f"{src['id']}_L{idx}", "text": tok, "start": round(t0, 3), "end": round(t0 + piece, 3)})
                t0 += piece
            i += c["n"]
            k += 1
        text = " ".join(w["text"] for w in out_words)
        changed.append({"caption_id": cap.get("id"), "before": cap.get("text") or " ".join(str(w.get("text")) for w in words), "after": text})
        result.append({**cap, "text": text, "words": out_words})
        cursor += 1
    return result, changed


def known_wrong() -> set:
    """The folded wrong words of the fixes that hold everywhere (the server's verdict `anywhere`): the user has said again and
    again that these are mistakes. A vocabulary count or a hint must never present one of them as a word the speaker uses."""
    return {" ".join(key(t) for t in _tokens(e["wrong"])) for e in load()["corrections"] if _active(e) and e.get("scope") == "anywhere"}


def hotwords(limit: int = 40) -> str:
    """The right-hand words of the active corrections, most used first, to hand to the speech recogniser as hot words."""
    rights: List[str] = []
    for e in sorted(load()["corrections"], key=lambda e: (e.get("pinned", False), e.get("count", 1), e.get("last", 0)), reverse=True):
        if _active(e) and e.get("hot", True):
            for w in _tokens(e["right"]):
                if w not in rights:
                    rights.append(w)
    return " ".join(rights[:limit])


# ───────────────────────── managing the list ─────────────────────────
def public(e: Dict[str, Any]) -> Dict[str, Any]:
    learning = e.get("scope") == "context" if e.get("scope") else not (e.get("pinned") or e.get("source") == "manual" or int(e.get("count", 1)) >= 2)
    return {**e, "learning": learning, "inflect": bool(e.get("inflect", True))}


def listing() -> Dict[str, Any]:
    data = load()
    return {"corrections": [public(e) for e in data["corrections"]], "prefs": data.get("prefs", {})}


def add_manual(wrong: str, right: str) -> Dict[str, Any]:
    if not key(wrong) or not key(right):
        raise ValueError("Write both the wrong word and the right one")
    if key(wrong) == key(right):
        raise ValueError("They are the same word")
    if len(_tokens(wrong)) > MAX_WORDS or len(_tokens(right)) > MAX_WORDS:
        raise ValueError(f"Use at most {MAX_WORDS} words on each side")
    with _lock:
        data = load()
        hit = next((e for e in data["corrections"] if _same(e, wrong, right)), None)
        if hit:
            hit.update(pinned=True, enabled=True, last=time.time())
            entry = hit
        else:
            entry = _entry(wrong, right, source="manual", pinned=True)
            data["corrections"].append(entry)
        save(data)
        return public(entry)


def update(entry_id: str, changes: Dict[str, Any]) -> Dict[str, Any]:
    with _lock:
        data = load()
        e = next((x for x in data["corrections"] if x["id"] == entry_id), None)
        if not e:
            raise KeyError("No such correction")
        for field in ("enabled", "pinned", "inflect"):
            if field in changes:
                e[field] = bool(changes[field])
        for field in ("wrong", "right"):
            if field in changes and key(str(changes[field])):
                e[field] = str(changes[field]).strip()
        save(data)
        return public(e)


def remove(entry_id: str) -> bool:
    with _lock:
        data = load()
        kept = [x for x in data["corrections"] if x["id"] != entry_id]
        if len(kept) == len(data["corrections"]):
            return False
        data["corrections"] = kept
        save(data)
        return True


def set_prefs(changes: Dict[str, Any]) -> Dict[str, Any]:
    """Small remembered settings (for example the Tighten sliders). Values must be plain numbers, text or true/false."""
    with _lock:
        data = load()
        for k, v in changes.items():
            if re.fullmatch(r"[a-z_.]{1,40}", str(k)) and isinstance(v, (int, float, str, bool)) and len(str(v)) < 200:
                data["prefs"][str(k)] = v
        save(data)
        return data["prefs"]
