# -*- coding: utf-8 -*-
"""The notebook of subtitle edits: what the user changed by hand, and why.

learn.py remembers *that* «قضا» was changed to «غذا». This module remembers the reason: every subtitle the user adds,
deletes, rewrites, splits or joins is written down with the subtitles around it, and later the Auto Edit model reads each
one and says why the user did it ("the recogniser wrote a court word in a talk about food") and what that asks of the next
video ("in talks about food, read «قضا...» as «غذا...»"). The reasons are what later stages are told, so the same kind of
mistake is looked for before the user has to fix it again.

The file, `memory/subtitle_notes.json`, holds two lists:

    notes   one per edit: kind, the text before and after, the subtitle before and after it, the video, and (once
            reviewed) `why`, `category` and `lesson`
    rules   the notebook boiled down: short instructions with the number of edits behind each (`support`), which the user
            can switch off

Three things happen, the last two only while the graphics card is idle (`idle_tick`, called from the Auto Edit idle loop):

1. `record()` when an edit is made. Typing produces several edits of one subtitle in a row; they are folded into one note
   (first text -> last text), and an edit that is undone (typed back, or a deleted subtitle brought back) removes its
   note.
2. `review()` has the model explain a few notes at a time. A note it cannot explain is tried again later, three times at
   most.
3. `compact()` once enough explained notes have gathered: the model rewrites the rules so they cover the new notes too,
   merging what says the same thing. It must name the old rules and the notes each new rule comes from; code counts the
   support from that, keeps every old rule the model forgot to mention, turns the lesson of a note it left out into a
   rule of its own, and only then marks the notes as folded in. So the memory gets shorter without anything being lost
   because a model left it out. Folded notes are kept for a while to be
   shown, then the oldest are dropped.

Edits are evidence, not orders. The user can mistype, test the studio with a made-up word, or change their mind, and a notebook
that believes every edit teaches the next video the same mistake («یا» -> «یاعسه»). So a note is judged twice: the model that
explains it also says whether the change is sound Persian (`verdict`), and the word list of the Rust server (wordlist.py) must
not find the new words to be no words while the old ones were words. A doubtful note is kept, shown, and teaches nothing. A note
whose new words a later edit takes out again is `superseded` and stops teaching too.

`describe()` is what the other stages read: the rules, strongest first, and the lessons of notes not folded in yet.
Nothing but `review` and `compact` needs a model, and both take the model as an argument, so backend/test_subtitle_notes.py
runs without one.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import wordlist

ROOT = Path(__file__).resolve().parent.parent
MEMORY_FILE = ROOT / "memory" / "subtitle_notes.json"
KINDS = ("add", "delete", "change", "split", "merge")
CATEGORIES = ("misheard", "spelling", "spoken_form", "punctuation", "filler", "repeat", "not_speech", "missed", "wording", "segmentation", "other")
CHAIN_SECONDS = 180         # edits of one subtitle this close together are one edit
BATCH = 4                   # notes explained in one question (more, and the reasons turn vague)
MAX_TRIES = 3
COMPACT_AT = 12             # explained notes not folded into the rules yet, at which the rules are rewritten
MAX_RULES = 14
KEEP_FOLDED = 60            # folded notes kept to be shown
MAX_NOTES = 400

Ask = Callable[[str, str, Dict[str, Any]], Optional[Dict[str, Any]]]

_lock = threading.RLock()
_path: Path = MEMORY_FILE


def configure(path: Optional[Path]) -> None:
    """Point the notebook at another file (tests); None puts it back."""
    global _path
    _path = Path(path) if path else MEMORY_FILE


def _load() -> Dict[str, Any]:
    try:
        data = json.loads(_path.read_text(encoding="utf-8"))
        return {"version": 1, "notes": list(data.get("notes") or []), "rules": list(data.get("rules") or [])}
    except (OSError, ValueError):
        return {"version": 1, "notes": [], "rules": []}


def _save(data: Dict[str, Any]) -> None:
    """Write the file whole (temporary name, then moved into place, so a crash never leaves half a file)."""
    folded = [n for n in data["notes"] if n.get("folded")]
    drop = {n["id"] for n in folded[: max(0, len(folded) - KEEP_FOLDED)]}
    data["notes"] = [n for n in data["notes"] if n["id"] not in drop][-MAX_NOTES:]
    _path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(_path)


def _clean(text: Any, limit: int) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


# ─────────────────────────────────────────────────────────────
# 1. Writing an edit down
# ─────────────────────────────────────────────────────────────
def record(kind: str, before: str = "", after: str = "", prev: str = "", nxt: str = "", video: str = "", now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Note one edit. `before` / `after` are the subtitle's text ("" for a subtitle that did not exist / no longer exists;
    for a split or a merge, the pieces joined by " | "). `prev` and `nxt` are the subtitles on either side.

    Returns the note, or None when there is nothing to note (no change, or an edit that undid the one before it).
    Raises ValueError for an unknown kind."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind of edit: {kind}")
    before, after = _clean(before, 300), _clean(after, 300)
    if before == after or (not before and not after):
        return None
    at = time.time() if now is None else now
    video = Path(str(video)).name[:120]
    with _lock:
        data = _load()
        # The same subtitle edited again a moment later (every pause in typing reports an edit): one note, first to last.
        last = next_note = None
        for n in reversed(data["notes"]):
            if n["kind"] == "change" and not n.get("reviewed") and n.get("video") == video and n["after"] == before and at - n["at"] <= CHAIN_SECONDS:
                last = n
                break
        # A subtitle deleted and brought straight back (undo), or added and removed again, is no edit at all.
        opposite = {"add": ("delete", "before", after), "delete": ("add", "after", before)}.get(kind)
        undone = opposite and next((n for n in reversed(data["notes"]) if n["kind"] == opposite[0] and not n.get("reviewed") and n.get("video") == video
                                    and n[opposite[1]] == opposite[2] and at - n["at"] <= CHAIN_SECONDS), None)
        if undone:
            data["notes"].remove(undone)
            _save(data)
            return None
        if kind == "change" and last is not None:
            if last["before"] == after:
                data["notes"].remove(last)
                _save(data)
                return None
            last.update(after=after, at=round(at, 1))
            next_note = last
        else:
            next_note = {"id": uuid.uuid4().hex[:10], "at": round(at, 1), "kind": kind, "before": before, "after": after, "prev": _clean(prev, 200),
                         "next": _clean(nxt, 200), "video": video, "why": "", "category": "", "lesson": "", "reviewed": False, "tries": 0, "folded": False}
            data["notes"].append(next_note)
        if kind == "change":
            _supersede(data["notes"], next_note)
        _save(data)
        return dict(next_note)


_JOIN = re.compile(r"[\W_]+|\u200c")


def _form(text: str) -> str:
    """A word as it is compared here: no punctuation, no half-space, Arabic letter forms folded."""
    return _JOIN.sub("", text).replace("ي", "ی").replace("ك", "ک")


def _supersede(notes: List[Dict[str, Any]], newest: Dict[str, Any]) -> None:
    """The user took out words an earlier edit had put in («یاعسه» -> «یا» after «یا» -> «یاعسه»): the earlier edit was a mistake or a
    test, so it stops teaching. Marks those notes `superseded` (by the newest note's id)."""
    gone = {_form(c["out"]) for c in changed_words(newest["before"], newest["after"]) if c["out"]}
    if not gone:
        return
    for n in notes:
        if n is newest or n["kind"] != "change" or n.get("superseded"):
            continue
        if any(c["in"] and _form(c["in"]) in gone for c in changed_words(n["before"], n["after"])):
            n["superseded"] = newest["id"]


def made_up(note: Dict[str, Any]) -> Optional[bool]:
    """Did the user put in a word the Persian word list does not know? Then nobody can say the edit fixed a mishearing («هستند»
    -> «یاعسه»): it may be a typo, a test, or a rare term, and a lesson drawn from it is a guess either way. A model can invent
    a reason for any word, so this check does not ask one. None when the word list cannot be asked (not the same as "no")."""
    pairs = changed_words(note["before"], note["after"]) if note.get("kind") == "change" else []
    new_words = [w for c in pairs for w in c["in"].split()]
    if not new_words:
        return False
    seen = wordlist.look(new_words)
    return None if seen is None else any(w in seen["unknown"] for w in new_words)


# ─────────────────────────────────────────────────────────────
# 2. Why each edit was made
# ─────────────────────────────────────────────────────────────
_REVIEW_SCHEMA = {"type": "object", "properties": {"edits": {"type": "array", "maxItems": BATCH, "items": {
    "type": "object", "properties": {"n": {"type": "integer"}, "verdict": {"type": "string", "enum": ["sound", "doubtful"]},
                                     "category": {"type": "string", "enum": list(CATEGORIES)},
                                     "why": {"type": "string", "maxLength": 200}, "lesson": {"type": "string", "maxLength": 170}},
    "required": ["n", "verdict", "category", "why", "lesson"]}}}, "required": ["edits"]}
_REVIEW_SYSTEM = (
    "You keep the notebook of a subtitle editor. Subtitles of Persian videos are written by a machine from the sound, and the user then fixes them by "
    "hand. You are shown edits the user made: the subtitle before and after, the exact words that were taken out and put in, and the subtitles around "
    "it. The text BEFORE is what the machine wrote; the text AFTER is what the user typed. People mistype, test the editor with made-up words and "
    "change their minds, so first JUDGE the edit, then explain it. For each edit say WHY the user made it and what it teaches.\n"
    "`n`: the edit's number.\n"
    "`verdict`: sound when AFTER is correct, natural Persian that fits the sentence and its neighbours; doubtful when a word the user put in is not a "
    "real Persian word, does not fit the sentence, makes it worse, or you cannot see why anyone would write it. A doubtful edit teaches nothing: say "
    "in `why` what looks wrong, and leave `lesson` empty. Never explain a made-up word as if it were a term; if you do not know the word, it is doubtful.\n"
    "`category`: misheard (the machine wrote a wrong word that sounds like the right one), spelling (right word, wrong letters or spacing), "
    "spoken_form (the machine wrote the formal written form and the user put back how it is said, or the other way round), punctuation, filler (a "
    "thinking sound or an empty word was removed), repeat (a repeated word or a false start was removed), not_speech (a subtitle that was music, "
    "noise or nothing was removed), missed (words that were said but missing were added), wording (the user chose other words), segmentation "
    "(subtitles split or joined so they read better), other.\n"
    "`why`: one plain English sentence in this shape: \"The machine wrote «X» where «Y» was said, because ...\" or \"The user removed «X» because "
    "...\". Copy the Persian words from the edit; X is always from BEFORE and Y from AFTER. Give the real reason when the surrounding subtitles show "
    "it (for example: «قضا» is a word about courts and the talk is about food, so it must be «غذا»).\n"
    "`lesson`: one short English instruction for the subtitles of FUTURE videos that would have prevented this edit. It must be something a subtitle "
    "writer can do: which word to prefer, which form to keep, what to leave out. It may name Persian words. Never tell the writer to add words "
    "nobody said. Leave it empty only when the edit is about this one sentence and teaches nothing general.\n"
    "Say only what the edit shows: never guess a reason the text does not support."
)
_LABEL = {"add": "The user ADDED a subtitle the machine did not write", "delete": "The user DELETED a subtitle", "change": "The user CHANGED a subtitle",
          "split": "The user SPLIT one subtitle into several", "merge": "The user JOINED subtitles into one"}


def changed_words(before: str, after: str) -> List[Dict[str, str]]:
    """The stretches of words that differ: `[{"out": "قضاییت", "in": "غذاییت"}]` ("" on one side for words only removed or
    only added). The model is handed these so it never has to work out, and never gets backwards, which word was replaced."""
    import difflib

    a, b = before.split(), after.split()
    return [{"out": " ".join(a[i1:i2]), "in": " ".join(b[j1:j2])}
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if tag != "equal"]


def _shown(n: int, note: Dict[str, Any]) -> str:
    rows = [f"Edit {n}. {_LABEL[note['kind']]}."]
    if note["before"]:
        rows.append(f"  BEFORE (the machine): {note['before']}")
    if note["after"]:
        rows.append(f"  AFTER (the user): {note['after']}")
    if note["kind"] == "change":
        for c in changed_words(note["before"], note["after"])[:6]:
            rows.append(f"  changed: «{c['out']}» -> «{c['in']}»" if c["out"] and c["in"] else f"  removed: «{c['out']}»" if c["out"] else f"  added: «{c['in']}»")
    rows.append(f"  the subtitle before it: {note['prev'] or '(none)'}")
    rows.append(f"  the subtitle after it: {note['next'] or '(none)'}")
    return "\n".join(rows)


def _brain(max_tokens: int) -> Ask:
    def ask(system: str, user: str, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        from auto import brain

        return brain.ask_json(system, user, schema, temperature=0.1, max_tokens=max_tokens, language="fa")[0]

    return ask


def pending() -> List[str]:
    """Notes still to be explained."""
    with _lock:
        return [n["id"] for n in _load()["notes"] if not n.get("reviewed") and n.get("tries", 0) < MAX_TRIES]


def review(ask: Optional[Ask] = None, limit: int = BATCH) -> int:
    """Have the model explain up to `limit` notes (one question). `ask(system, user, schema)` returns the parsed JSON (the
    Auto Edit model by default). Returns how many notes got a reason; the others count one failed try."""
    with _lock:
        todo = [n for n in _load()["notes"] if not n.get("reviewed") and n.get("tries", 0) < MAX_TRIES][: max(1, min(BATCH, limit))]
    if not todo:
        return 0
    answer = (ask or _brain(260 * len(todo) + 100))(_REVIEW_SYSTEM, "\n\n".join(_shown(k + 1, n) for k, n in enumerate(todo)), _REVIEW_SCHEMA)
    found: Dict[str, Dict[str, str]] = {}
    for row in (answer or {}).get("edits", []) if isinstance(answer, dict) else []:
        try:
            note = todo[int(row["n"]) - 1]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        why = _clean(row.get("why"), 220)
        if int(row["n"]) >= 1 and why and row.get("category") in CATEGORIES:
            doubt = row.get("verdict") == "doubtful" or made_up(note) is True
            found[note["id"]] = {"why": why, "category": row["category"], "lesson": "" if doubt else _clean(row.get("lesson"), 180), "doubt": doubt}
    with _lock:
        data = _load()
        for n in data["notes"]:
            if n["id"] in found:
                n.update(found[n["id"]], reviewed=True)
            elif n["id"] in {t["id"] for t in todo}:
                n["tries"] = int(n.get("tries", 0)) + 1
        _save(data)
    return len(found)


# ─────────────────────────────────────────────────────────────
# 3. Boiling the notebook down
# ─────────────────────────────────────────────────────────────
_COMPACT_SCHEMA = {"type": "object", "properties": {"rules": {"type": "array", "maxItems": MAX_RULES, "items": {
    "type": "object", "properties": {"text": {"type": "string", "maxLength": 200}, "from": {"type": "array", "maxItems": 30, "items": {"type": "string", "maxLength": 6}}},
    "required": ["text", "from"]}}}, "required": ["rules"]}
_COMPACT_SYSTEM = (
    "You keep the notebook of a subtitle editor short. You are given the RULES it holds now (R1, R2 ...) and NEW NOTES (N1, N2 ...): edits the user "
    "made to machine-written Persian subtitles, each with the reason and the lesson drawn from it. Write the rules again so they also cover the new "
    f"notes, at most {MAX_RULES}. Merge rules and lessons that ask for the same thing into one rule; keep a rule that nothing new touches as it is; "
    "write a new rule for a lesson no rule covers. A rule is one short English instruction for writing the subtitles of future videos, concrete "
    "enough to act on (it may name Persian words); never a description of one sentence. For every rule give `from`: the R and N numbers it comes "
    "from, such as [\"R2\", \"N1\", \"N5\"]. Every rule must come from at least one of them; do not invent a rule. A note with no lesson needs no "
    "rule."
)


def _fresh(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Explained notes not folded into the rules yet, without the doubtful and the superseded ones: they teach nothing."""
    return [n for n in data["notes"] if n.get("reviewed") and not n.get("folded") and not n.get("doubt") and not n.get("superseded")]


def needs_compaction() -> bool:
    with _lock:
        return len(_fresh(_load())) >= COMPACT_AT


def compact(ask: Optional[Ask] = None, force: bool = False) -> Dict[str, Any]:
    """Rewrite the rules so they cover the explained notes not folded in yet, and mark those notes folded.
    Returns `{ok, rules, folded}`; nothing changes when the model does not answer with usable rules."""
    with _lock:
        data = _load()
    notes, old = _fresh(data), data["rules"]
    if not notes or (len(notes) < COMPACT_AT and not force):
        return {"ok": False, "rules": len(old), "folded": 0}
    user = ("RULES:\n" + ("\n".join(f"R{k + 1} (from {r.get('support', 1)} edits). {r['text']}" for k, r in enumerate(old)) or "(none yet)") + "\n\nNEW NOTES:\n"
            + "\n".join(f"N{k + 1}. [{n['category']}] {n['why']}" + (f" Lesson: {n['lesson']}" if n["lesson"] else "") for k, n in enumerate(notes)))
    answer = (ask or _brain(1400))(_COMPACT_SYSTEM, user, _COMPACT_SCHEMA)
    made: List[Dict[str, Any]] = []
    used_old: set = set()
    now = round(time.time(), 1)
    for row in (answer or {}).get("rules", []) if isinstance(answer, dict) else []:
        text = _clean(row.get("text"), 220)
        refs = {str(x).strip().upper() for x in row.get("from") or []}
        rs = sorted(k for k in range(len(old)) if f"R{k + 1}" in refs)
        ns = [k for k in range(len(notes)) if f"N{k + 1}" in refs]
        if not text or not (rs or ns):
            continue            # a rule that names no source is the model's own idea, not the user's
        used_old.update(rs)
        made.append({"id": old[rs[0]]["id"] if rs else uuid.uuid4().hex[:10], "text": text, "support": sum(int(old[k].get("support", 1)) for k in rs) + len(ns),
                     # A rule the user switched off stays off unless new edits ask for it again.
                     "on": bool(ns) or any(old[k].get("on", True) for k in rs), "at": now})
    if not made:
        return {"ok": False, "rules": len(old), "folded": 0}
    kept = [r for k, r in enumerate(old) if k not in used_old]        # forgotten by the model, not by the notebook
    cited = {k for row in (answer or {}).get("rules", []) for k in range(len(notes)) if f"N{k + 1}" in {str(x).strip().upper() for x in row.get("from") or []}}
    kept += [{"id": uuid.uuid4().hex[:10], "text": n["lesson"], "support": 1, "on": True, "at": now} for k, n in enumerate(notes) if k not in cited and n["lesson"]]
    rules = sorted(made + kept, key=lambda r: -int(r.get("support", 1)))[:MAX_RULES]
    ids = {n["id"] for n in notes}
    with _lock:
        data = _load()
        data["rules"] = rules
        for n in data["notes"]:
            if n["id"] in ids:
                n["folded"] = True
        _save(data)
    return {"ok": True, "rules": len(rules), "folded": len(ids)}


def work_pending() -> bool:
    """Whether the idle pass has anything to do here."""
    return bool(pending()) or needs_compaction()


def idle_tick(busy: Callable[[], bool], run: Callable[[Callable[[], None]], None], limit: int = 3) -> int:
    """Explain up to `limit` batches of notes, then rewrite the rules if enough have gathered, unless something else holds
    the graphics card (`busy()`). `run(fn)` runs `fn` while holding it. Returns how many notes were explained."""
    audit()
    if not work_pending() or busy():
        return 0
    done = [0]

    def work() -> None:
        for _ in range(limit):
            got = review()
            done[0] += got
            if not got or not pending():
                break
        if needs_compaction():
            compact()

    run(work)
    return done[0]


# ─────────────────────────────────────────────────────────────
# What the other stages and the panel read
# ─────────────────────────────────────────────────────────────
_AUDIT = {"at": 0.0}
AUDIT_EVERY = 300.0         # seconds between two looks at the notebook with the word list


def audit(force: bool = False) -> int:
    """Judge the explained notes that were never judged against the word list (written before it was asked, or while the server
    could not be): a note whose new words are no words becomes `doubt` and loses its lesson. Cheap (the answers are remembered)
    and rate-limited, so `describe` can call it. Returns how many notes changed."""
    now = time.time()
    if not force and now - _AUDIT["at"] < AUDIT_EVERY:
        return 0
    _AUDIT["at"] = now
    with _lock:
        data = _load()
        todo = [n for n in data["notes"] if n.get("reviewed") and not n.get("doubt") and not n.get("audited")]
        changed = 0
        for n in todo:
            verdict = made_up(n)
            if verdict is None:
                continue
            n["audited"] = True
            if verdict:
                n.update(doubt=True, lesson="")
                changed += 1
        if todo:
            _save(data)
        return changed


def describe(limit: int = 8) -> str:
    """The user's subtitle habits as numbered hints for a model's prompt: the rules that are switched on, strongest
    first, then the lessons of notes not folded in yet (not the doubtful or superseded ones). "" when the notebook has nothing to say."""
    audit()
    with _lock:
        data = _load()
    lines = [r["text"] for r in sorted(data["rules"], key=lambda r: -int(r.get("support", 1))) if r.get("on", True)]
    for n in reversed(_fresh(data)):
        if n["lesson"] and n["lesson"] not in lines:
            lines.append(n["lesson"])
    return " ".join(f"({k + 1}) {t}" for k, t in enumerate(lines[:limit]))


def listing() -> Dict[str, Any]:
    """Everything the panel shows: the rules, the notes newest first, and how many still wait for a reason."""
    audit()
    with _lock:
        data = _load()
    return {"rules": sorted(data["rules"], key=lambda r: -int(r.get("support", 1))), "notes": data["notes"][::-1][:120],
            "waiting": sum(1 for n in data["notes"] if not n.get("reviewed") and n.get("tries", 0) < MAX_TRIES), "unfolded": len(_fresh(data)), "compact_at": COMPACT_AT}


def set_rule(rule_id: str, on: bool) -> bool:
    with _lock:
        data = _load()
        hit = [r for r in data["rules"] if r.get("id") == rule_id]
        for r in hit:
            r["on"] = bool(on)
        if hit:
            _save(data)
        return bool(hit)


def remove(item_id: str) -> bool:
    """Delete one rule or one note by id."""
    with _lock:
        data = _load()
        before = len(data["rules"]) + len(data["notes"])
        data["rules"] = [r for r in data["rules"] if r.get("id") != item_id]
        data["notes"] = [n for n in data["notes"] if n.get("id") != item_id]
        if len(data["rules"]) + len(data["notes"]) == before:
            return False
        _save(data)
        return True


def forget() -> None:
    with _lock:
        _save({"version": 1, "notes": [], "rules": []})
