#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for the notebook of subtitle edits (subtitle_notes.py), for the written / spoken Persian rule (persian_voice.py)
and for the second read of the subtitles (auto/transcript.second_read). No model is needed: the model is a function here."""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import memory_api  # noqa: E402
import persian_voice  # noqa: E402
import subtitle_notes as notes  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="notes_test_"))
FILE = TMP / "memory" / "subtitle_notes.json"


def fresh() -> None:
    shutil.rmtree(TMP / "memory", ignore_errors=True)
    notes.configure(FILE)


def test_typing_is_one_note_and_an_undone_edit_is_none() -> None:
    fresh()
    notes.record("change", "یا اصلا قضاییت داره؟", "یا اصلا غذا داره؟", video="/x/v.mp4", now=100)
    notes.record("change", "یا اصلا غذا داره؟", "یا اصلا غذاییت داره؟", video="v.mp4", now=103)
    rows = notes.listing()["notes"]
    assert len(rows) == 1 and rows[0]["before"] == "یا اصلا قضاییت داره؟" and rows[0]["after"] == "یا اصلا غذاییت داره؟", rows
    notes.record("change", "یا اصلا غذاییت داره؟", "یا اصلا قضاییت داره؟", video="v.mp4", now=110)       # typed back to what it was
    assert notes.listing()["notes"] == []
    assert notes.record("change", "same", "same") is None
    notes.record("change", "a b", "a c", video="v.mp4", now=100)
    notes.record("change", "a c", "a d", video="v.mp4", now=100 + notes.CHAIN_SECONDS + 1)                # much later: another edit
    assert len(notes.listing()["notes"]) == 2
    notes.forget()
    notes.record("delete", "خب اِ", "", video="v.mp4", now=100)
    assert notes.record("add", "", "خب اِ", video="v.mp4", now=104) is None and notes.listing()["notes"] == [], "a deletion that was undone is no edit"
    notes.record("add", "", "سلام", video="v.mp4", now=200)
    assert notes.record("delete", "سلام", "", video="v.mp4", now=205) is None and notes.listing()["notes"] == []
    try:
        notes.record("rename", "a", "b")
        raise AssertionError("an unknown kind was accepted")
    except ValueError:
        pass


def test_the_model_is_shown_exactly_which_words_changed() -> None:
    assert notes.changed_words("یا اصلا قضاییت داره؟", "یا اصلا غذاییت داره؟") == [{"out": "قضاییت", "in": "غذاییت"}]
    assert notes.changed_words("خب سلام دوستان", "سلام دوستان") == [{"out": "خب", "in": ""}]
    shown = notes._shown(1, {"kind": "change", "before": "سیری کازب رو", "after": "سیری کاذب رو", "prev": "", "next": "کسایی که"})
    assert "changed: «کازب» -> «کاذب»" in shown and "(none)" in shown


_SERIAL = [0]


def explain(system: str, user: str, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A stand-in model: explains every edit it is shown, except one that mentions «نامفهوم», and adds a row for an edit that does not exist."""
    count = user.count("Edit ")
    edits = []
    for k in range(count):
        if "نامفهوم" not in user.split("Edit ")[k + 1]:
            _SERIAL[0] += 1
            edits.append({"n": k + 1, "category": "misheard", "why": f"reason {k + 1}", "lesson": f"lesson number {_SERIAL[0]}."})
    return {"edits": edits + [{"n": 99, "category": "misheard", "why": "nothing", "lesson": ""}, {"n": 1, "category": "nonsense", "why": "x", "lesson": ""}]}


def test_review_explains_notes_and_counts_failed_tries() -> None:
    fresh()
    for k in range(5):
        notes.record("change", f"غلط {k}", f"درست {k}", video="v.mp4", now=1000 * k)
    notes.record("delete", "نامفهوم", "", video="v.mp4", now=9000)
    assert len(notes.pending()) == 6
    assert notes.review(explain) == notes.BATCH
    assert notes.review(explain) == 1                                   # the fifth; the sixth is not explained
    rows = {n["before"]: n for n in notes.listing()["notes"]}
    assert rows["غلط 0"]["reviewed"] and rows["غلط 0"]["why"] == "reason 1" and rows["غلط 0"]["category"] == "misheard"
    assert not rows["نامفهوم"]["reviewed"] and rows["نامفهوم"]["tries"] == 1
    for _ in range(notes.MAX_TRIES):
        notes.review(explain)
    assert notes.pending() == [], "a note the model cannot explain must stop being asked about"
    assert notes.review(lambda *_: None) == 0


def test_compaction_counts_support_and_loses_nothing() -> None:
    fresh()
    for k in range(notes.COMPACT_AT):
        notes.record("change", f"غلط {k}", f"درست {k}", video="v.mp4", now=1000 * k)
    assert not notes.needs_compaction()                                  # nothing is explained yet
    while notes.pending():
        notes.review(explain)
    assert notes.needs_compaction()
    assert "lesson" in notes.describe(), "lessons count before they are folded into rules"

    def first(system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        assert "(none yet)" in user and f"N{notes.COMPACT_AT}." in user
        return {"rules": [{"text": "Prefer food words in food talks.", "from": ["N1", "N2", "n3"]}, {"text": "Invented.", "from": []},
                          {"text": "Points nowhere.", "from": ["N99", "R7"]}]}

    done = notes.compact(first)
    assert done["ok"] and done["folded"] == notes.COMPACT_AT, done
    rules = notes.listing()["rules"]
    assert rules[0]["text"] == "Prefer food words in food talks." and rules[0]["support"] == 3
    assert not any(r["text"] in ("Invented.", "Points nowhere.") for r in rules), "a rule with no source is the model's own idea"
    # The nine notes the model left out keep their lessons as rules of their own.
    assert len(rules) == 1 + (notes.COMPACT_AT - 3) and all(r["support"] == 1 for r in rules[1:])
    assert notes.listing()["unfolded"] == 0 and not notes.needs_compaction()
    assert notes.describe().startswith("(1) Prefer food words in food talks.")

    # A second round: one rule is merged with new notes, one is switched off, the rest are not mentioned at all.
    food, other = rules[0]["id"], rules[1]["id"]
    assert notes.set_rule(other, False) and not notes.set_rule("nope", True)
    for k in range(2):
        notes.record("change", f"تازه {k}", f"نو {k}", video="w.mp4", now=90000 + 1000 * k)
    notes.review(explain)

    def second(system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        assert "R1 (from 3 edits)." in user
        return {"rules": [{"text": "Prefer the word that fits the subject.", "from": ["R1", "N1", "N2"]}]}

    assert not notes.compact(second)["ok"], "too few notes to rewrite the rules unless asked to"
    assert notes.compact(second, force=True)["ok"]
    after = notes.listing()["rules"]
    top = after[0]
    assert top["id"] == food and top["support"] == 5 and top["text"] == "Prefer the word that fits the subject."
    assert len(after) == len(rules), "rules the model did not mention must stay"
    assert next(r for r in after if r["id"] == other)["on"] is False
    assert all(r["text"] not in notes.describe() for r in after if not r["on"])
    assert notes.compact(lambda *_: None, force=True)["ok"] is False


def test_the_notebook_stays_small() -> None:
    fresh()
    for k in range(notes.KEEP_FOLDED + 30):
        notes.record("change", f"a {k}", f"b {k}", video="v.mp4", now=1000 * k)
    while notes.pending():
        notes.review(explain)
    assert notes.compact(lambda s, u, sc: {"rules": [{"text": "One rule.", "from": [f"N{k + 1}" for k in range(30)]}]}, force=True)["ok"]
    data = notes.listing()
    assert len(data["rules"]) <= notes.MAX_RULES
    notes.record("change", "x", "y", video="v.mp4", now=10 ** 7)        # any later save drops the oldest folded notes
    assert sum(1 for n in notes._load()["notes"] if n["folded"]) == notes.KEEP_FOLDED
    some = notes.listing()["notes"][0]["id"]
    assert notes.remove(some) and not notes.remove(some)
    notes.forget()
    assert notes.listing()["notes"] == [] and notes.describe() == ""


def test_the_http_layer() -> None:
    fresh()
    app = FastAPI()
    app.include_router(memory_api.build_router(owner_only=lambda: None))
    client = TestClient(app)
    r = client.post("/api/memory/subtitle-edit", json={"kind": "delete", "before": "خب اِ", "prev": "سلام", "next": "امروز", "video": "v.mp4"})
    assert r.status_code == 200 and r.json()["note"]["kind"] == "delete", r.text
    assert client.post("/api/memory/subtitle-edit", json={"kind": "paint", "before": "a"}).status_code == 422
    assert client.post("/api/memory/subtitle-edit", json={"kind": "change", "before": "a", "after": "a"}).json()["note"] is None
    listing = client.get("/api/memory/notes").json()
    assert listing["waiting"] == 1 and listing["notes"][0]["before"] == "خب اِ" and listing["rules"] == []
    assert client.put("/api/memory/notes/rules/none", json={"on": False}).status_code == 404
    assert client.delete(f"/api/memory/notes/{listing['notes'][0]['id']}").status_code == 200
    assert client.delete("/api/memory/notes/none").status_code == 404


def test_written_and_spoken_forms_are_one_word() -> None:
    same = [("می‌شود", "میشه"), ("می‌توانند", "می‌تونن"), ("آنها", "اونا"), ("هستند", "هستن"), ("می‌گویم", "می‌گم"), ("را", "رو"), ("کتاب‌ها", "کتابا"),
            ("می‌خواهم", "می‌خوام"), ("می‌روم", "میرم"), ("می‌دانید", "می‌دونین"), ("خانه", "خونه"), ("می‌کند", "می‌کنه"), ("غذا،", "غذا")]
    other = [("قضاییت", "غذاییت"), ("اشتی", "اشتها"), ("کازب", "کاذب"), ("شور", "شوری"), ("بتونن", "بتونم"), ("بند", "بن"), ("غذا", "قضا"), ("", "غذا")]
    assert [p for p in same if not persian_voice.is_spoken_pair(*p)] == []
    assert [p for p in other if persian_voice.is_spoken_pair(*p)] == []


def test_the_second_read_only_changes_what_the_judge_confirms() -> None:
    """`second_read` with a stand-in reader and judge: the reader names a real mistake, a spoken form, a word the judge does
    not back and a shortened word; only the first is changed."""
    from auto import brain, transcript
    from auto.decisions import Decision, Ledger
    from transcriber import WordData

    text = "یا اصلا قضاییت داره؟ غذاهای شور می‌تونه رطوبت رو از بین ببرن و مانع عفونت هستند"
    words = [WordData(text=t, start=float(k), end=k + 0.5, confidence=0.9) for k, t in enumerate(text.split())]
    named = [{"line": 5, "word": "قضاییت", "said": "غذاییت"}, {"line": 1, "word": "می‌تونه", "said": "می‌تواند"}, {"line": 1, "word": "عفونت", "said": "عفونط"},
             {"line": 1, "word": "ببرن", "said": "برن"}, {"line": 1, "word": "نیست", "said": "هست"}]
    good = {"غذاییت": 0.95, "قضاییت": 0.3, "برن": 0.99, "ببرن": 0.99, "عفونت": 0.97}
    asked: List[str] = []
    keep = (brain.ask_json, brain.decide, transcript.subtitle_notes.describe)
    brain.ask_json = lambda system, user, schema, **kw: (asked.append(user) or {"words": named}, {})

    def decide(kind: str, subject: str, state: str, question: str, options: List[str], **kw: Any) -> Decision:
        if len(options) == 2 and options == ["yes", "no"]:
            word = kw.get("note", "")
            p = good.get(word, 0.1)
            return Decision(kind=kind, subject=subject, question=question, options=options, probs=[p, 1 - p])
        probs = [0.9 if o in ("غذاییت", "برن") else 0.0 for o in options]
        probs[0] = max(0.0, 1 - sum(probs))
        return Decision(kind=kind, subject=subject, question=question, options=options, probs=probs)

    brain.decide = decide
    transcript.subtitle_notes.describe = lambda: "(1) Prefer food words."
    try:
        changes = transcript.second_read(words, "salty food", [], Ledger(), "fa")
    finally:
        brain.ask_json, brain.decide, transcript.subtitle_notes.describe = keep
    assert [(c["before"], c["after"]) for c in changes] == [("قضاییت", "غذاییت")], changes
    assert words[2].text == "غذاییت" and words[6].text == "می‌تونه" and words[11].text == "ببرن"
    assert "Prefer food words." in asked[0] and "salty food" in asked[0], "the reader is told the subject and the user's habits"


def _with_word_list(unknown: set, body) -> None:
    """Run `body` while the Rust server's word list is a stand-in that finds `unknown` to be no words."""
    import wordlist

    real = wordlist.look
    wordlist.look = lambda words: {"unknown": {w for w in words if w in unknown}, "common": set()}
    try:
        body()
    finally:
        wordlist.look = real


def test_an_edit_is_judged_before_it_teaches_anything() -> None:
    """A made-up word typed into a subtitle («یاعسه» for «یا») must not become a lesson, whatever the model says about it."""
    def run() -> None:
        fresh()
        notes.record("change", "یایث هستند و یا", "یاعسه هستند و یا", video="v.mp4", now=100)
        notes.record("change", "سیری کازب رو", "سیری کاذب رو", video="v.mp4", now=1000)

        def gullible(system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            assert "JUDGE the edit" in system and "verdict" in schema["properties"]["edits"]["items"]["required"]
            return {"edits": [{"n": 1, "verdict": "sound", "category": "misheard", "why": "a specific term", "lesson": "Use «یاعسه» in this talk."},
                              {"n": 2, "verdict": "sound", "category": "misheard", "why": "right spelling", "lesson": "Check «کاذب»."}]}

        assert notes.review(gullible) == 2
        rows = {n["before"]: n for n in notes.listing()["notes"]}
        assert rows["یایث هستند و یا"]["doubt"] and rows["یایث هستند و یا"]["lesson"] == "", "the word list overrules a model that believes a made-up word"
        assert not rows["سیری کازب رو"]["doubt"] and rows["سیری کازب رو"]["lesson"] == "Check «کاذب»."
        text = notes.describe()
        assert "Check «کاذب»" in text and "یاعسه" not in text

        def doubtful(system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            return {"edits": [{"n": 1, "verdict": "doubtful", "category": "wording", "why": "the new word looks invented", "lesson": "Always write it so."}]}

        notes.record("change", "هر روز میرم", "هر روز میروم", video="v.mp4", now=2000)
        assert notes.review(doubtful) == 1
        last = [n for n in notes.listing()["notes"] if n["before"] == "هر روز میرم"][0]
        assert last["doubt"] and last["lesson"] == "" and "Always write it so" not in notes.describe()
    _with_word_list({"یاعسه", "یایث"}, run)


def test_an_edit_the_user_took_back_stops_teaching() -> None:
    fresh()
    first = notes.record("change", "او هستند و یا", "او هستند و یاعسه", video="a.mp4", now=100)
    second = notes.record("change", "بالا و یاعسه", "بالا و یا", video="b.mp4", now=5000)
    rows = {n["id"]: n for n in notes.listing()["notes"]}
    assert rows[first["id"]]["superseded"] == second["id"] and not rows[second["id"]].get("superseded")
    for n in (first, second):
        notes.review(lambda *_: {"edits": [{"n": 1, "category": "misheard", "why": "reason", "lesson": f"lesson of {n['after']}"}]}, limit=1)
    assert "lesson of بالا و یا" in notes.describe() and "یاعسه" not in notes.describe(), "only the edit that stands is taught"


def test_old_notes_are_judged_when_the_word_list_is_first_asked() -> None:
    def run() -> None:
        fresh()
        notes.record("change", "یایث هستند", "یاعسه هستند", video="v.mp4", now=100)
        data = notes._load()
        data["notes"][0].update(reviewed=True, why="a term", category="wording", lesson="Prefer «یاعسه».")
        notes._save(data)
        assert "یاعسه" in notes.describe(), "before the audit the lesson still stands"
        assert notes.audit(force=True) == 1 and "یاعسه" not in notes.describe()
        assert notes.audit(force=True) == 0, "each note is judged once"
    _with_word_list({"یاعسه", "یایث"}, run)


def test_the_model_can_refuse_a_learned_fix_where_it_does_not_fit() -> None:
    """`memory_read`: the memory's fixes are applied place by place; the model's yes/no readout objects to a fix that turns a right
    word into a wrong one (the fix «یا» -> «یاعسه» pinned and judged `anywhere` still must not spread), and a fix with another
    number of words shares the time of the words it replaces."""
    import learn
    from auto import brain, tier as tiers, transcript
    from auto.decisions import Decision, Ledger
    from transcriber import WordData

    path = TMP / "memory" / "learned.json"
    learn.configure(path)
    base = {"count": 3, "source": "edit", "pinned": True, "enabled": True, "first": 1.0, "last": 1.0, "prev": "", "next": "", "scope": "anywhere", "why": "", "hot": True}
    data = learn.load()
    data["corrections"] = [{**base, "id": "a", "wrong": "یا", "right": "یاعسه"}, {**base, "id": "b", "wrong": "قضا", "right": "غذا"},
                           {**base, "id": "c", "wrong": "ضعفتر", "right": "ضعف تر"}]
    learn.save(data)
    words = [WordData(id=f"w{k}", text=t, start=float(k), end=k + 0.9) for k, t in enumerate("این یا آن قضا خوب ضعفتر".split())]
    right = {"یا": 0.99, "این": 0.99, "قضا": 0.1, "غذا": 0.97, "ضعفتر": 0.2, "ضعف تر": 0.9, "یاعسه": 0.001}

    def yes_no(kind: str, subject: str, state: str, question: str, **kw: Any) -> Decision:
        p = right.get(kw.get("note", ""), 0.5)
        return Decision(kind=kind, subject=subject, question=question, options=["yes", "no"], probs=[p, 1 - p])

    keep = (brain.yes_no, tiers.of_brain)
    brain.yes_no, tiers.of_brain = yes_no, lambda language="fa": tiers.LARGE
    try:
        changes, refused = transcript.memory_read(words, "food", Ledger(), "fa")
        tiers.of_brain = lambda language="fa": tiers.SMALL
        words2 = [WordData(id=f"w{k}", text=t, start=float(k), end=k + 0.9) for k, t in enumerate("یا غذا".split())]
        right["یا"], right["یاعسه"] = 0.6, 0.3                               # the small model must be surer before it overrules the user
        _, refused_small = transcript.memory_read(words2, "food", Ledger(), "fa")
    finally:
        brain.yes_no, tiers.of_brain = keep
        learn.configure(None)
    assert [w.text for w in words] == ["این", "یا", "آن", "غذا", "خوب", "ضعف", "تر"], [w.text for w in words]
    assert [(c["before"], c["after"]) for c in changes] == [("قضا", "غذا"), ("ضعفتر", "ضعف تر")] and all(c["heard_by"] == ["your earlier fix"] for c in changes)
    assert [(r["text"], r["fix"]) for r in refused] == [("یا", "یاعسه")] and refused[0]["p_old"] > 0.9
    assert refused_small == [], "a 0.6 against 0.3 is not enough for the small model to refuse"
    assert abs(words[5].end - words[6].start) < 1e-6 and words[5].start == 5.0 and abs(words[6].end - 5.9) < 1e-6, "the two new words share the old word's time"


def test_a_swap_of_real_words_is_used_only_where_the_model_approves() -> None:
    """Scope `verify` (learn.py / judge.rs): «طبق» -> «طب» is right in «از طریق طبق سنتی» and wrong in «طبق گفته او»; the model reads each place.
    A fix the model finds clearly wrong is refused even where it is unsure of the old word; without a model a `verify` fix waits for its own words."""
    import learn
    from auto import brain, tier as tiers, transcript
    from auto.decisions import Decision, Ledger
    from transcriber import WordData

    learn.configure(TMP / "memory" / "verify.json")
    base = {"count": 1, "source": "edit", "pinned": True, "enabled": True, "first": 1.0, "last": 1.0, "scope": "verify", "why": "realwords", "hot": True}
    data = learn.load()
    data["corrections"] = [{**base, "id": "a", "wrong": "طبق", "right": "طب", "prev": "طریق", "next": "سنتی"},
                           {**base, "id": "b", "wrong": "نمی‌دن", "right": "نمیدم", "prev": "اجازه", "next": "", "scope": "context", "why": "once"}]
    learn.save(data)
    answers = {"طبق": 0.9, "طب": 0.05}

    def yes_no(kind: str, subject: str, state: str, question: str, **kw: Any) -> Decision:
        p = answers.get(kw.get("note", ""), 0.5)
        return Decision(kind=kind, subject=subject, question=question, options=["yes", "no"], probs=[p, 1 - p])

    keep = (brain.yes_no, tiers.of_brain)
    brain.yes_no, tiers.of_brain = yes_no, lambda language="fa": tiers.LARGE

    def read(text: str, **now: float) -> Any:
        answers.update(now)
        words = [WordData(id=f"w{k}", text=t, start=float(k), end=k + 0.9) for k, t in enumerate(text.split())]
        changes, refused = transcript.memory_read(words, "medicine", Ledger(), "fa")
        return [w.text for w in words], changes, refused

    try:
        right_place, _, _ = read("از طریق طبق سنتی", **{"طبق": 0.01, "طب": 0.95})
        wrong_place, _, refused = read("طبق گفته او", **{"طبق": 0.95, "طب": 0.2})
        unsure, _, refused_unsure = read("از طریق طبق سنتی", **{"طبق": 0.4, "طب": 0.55})
        worse, _, refused_worse = read("غذاهای شور اجازه نمی‌دن که", **{"نمی‌دن": 0.3, "نمیدم": 0.0})
        tiers.of_brain = lambda language="fa": tiers.SMALL
        small, _, _ = read("از طریق طبق سنتی", **{"طبق": 0.1, "طب": 0.75})
        brain.yes_no = lambda *a, **k: None
        no_model_beside, _, _ = read("از طریق طبق سنتی")
        no_model_elsewhere, _, _ = read("طبق گفته او")
    finally:
        brain.yes_no, tiers.of_brain = keep
        learn.configure(None)
    assert right_place == ["از", "طریق", "طب", "سنتی"], right_place
    assert wrong_place == ["طبق", "گفته", "او"] and refused and refused[0]["fix"] == "طب"
    assert unsure == ["از", "طریق", "طبق", "سنتی"] and refused_unsure, "approval needs the fix's word judged right AND clearly ahead of the old one"
    assert worse == ["غذاهای", "شور", "اجازه", "نمی‌دن", "که"] and refused_worse, "a fix the model finds wrong is refused though it doubts the old word too"
    assert small == ["از", "طریق", "طبق", "سنتی"], "the small model needs a near-certain yes before a real word is swapped"
    assert no_model_beside == ["از", "طریق", "طب", "سنتی"] and no_model_elsewhere == ["طبق", "گفته", "او"]


def main() -> None:
    try:
        test_typing_is_one_note_and_an_undone_edit_is_none()
        test_the_model_is_shown_exactly_which_words_changed()
        test_review_explains_notes_and_counts_failed_tries()
        test_compaction_counts_support_and_loses_nothing()
        test_the_notebook_stays_small()
        test_the_http_layer()
        test_written_and_spoken_forms_are_one_word()
        test_the_second_read_only_changes_what_the_judge_confirms()
        test_an_edit_is_judged_before_it_teaches_anything()
        test_an_edit_the_user_took_back_stops_teaching()
        test_old_notes_are_judged_when_the_word_list_is_first_asked()
        test_the_model_can_refuse_a_learned_fix_where_it_does_not_fit()
        test_a_swap_of_real_words_is_used_only_where_the_model_approves()
        print("subtitle notebook checks passed")
    finally:
        notes.configure(None)
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
