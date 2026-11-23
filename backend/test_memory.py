#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for the learning memory (learn.py, memory_api.py) and for its use by the subtitle rules pass."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import learn  # noqa: E402
import memory_api  # noqa: E402
import text_normalizer  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="memory_test_"))
FILE = TMP / "memory" / "learned.json"


def fresh() -> None:
    shutil.rmtree(TMP / "memory", ignore_errors=True)
    learn.configure(FILE)


def test_the_first_memory_knows_what_the_user_asked_for() -> None:
    fresh()
    assert learn.apply_text("امروز قضا می‌خوریم") == ("امروز غذا می‌خوریم", 1)
    assert learn.apply_text("غذا") == ("غذا", 0)
    assert learn.apply_text("قضا،") == ("غذا،", 1), "punctuation around the word stays"
    assert learn.apply_text("«قضا») ") [0].strip().startswith("«غذا")
    assert FILE.is_file() and json.loads(FILE.read_text("utf-8"))["corrections"][0]["wrong"] == "قضا"
    assert learn.apply_text("قَضَا و ي") [0].startswith("غذا"), "marks and Arabic letter forms do not hide a word"


def test_wording_fixes_are_found_and_counted() -> None:
    fresh()
    pairs = learn.corrections_in("من یه سلام میکنم", "من یه درود میکنم")
    assert [(p["wrong"], p["right"], p["prev"], p["next"]) for p in pairs] == [("سلام", "درود", "یه", "میکنم")]
    assert learn.corrections_in("من می‌رم", "من میرم") == [], "a half-space is not a wording fix"
    assert learn.corrections_in("من می‌رم", "من می‌رم و بعد") == [] and learn.corrections_in("من و تو", "من تو") == [], "adding or removing words is editing"
    assert learn.corrections_in("a b c d e f", "a x y z w v") == [], "a rewrite is not a correction"
    assert [p["wrong"] for p in learn.corrections_in("کتاب را خواندم", "جزوه را خواندم")] == ["کتاب"]
    assert learn.corrections_in("۱۲ تا", "۱۳ تا") == [], "numbers are not learned"
    got = learn.learn("من یه سلام میکنم", "من یه درود میکنم")
    assert got[0]["count"] == 1
    assert learn.learn("من یه سلام میکنم", "من یه درود میکنم")[0]["count"] == 2
    assert len([e for e in learn.load()["corrections"] if e["wrong"] == "سلام"]) == 1


def test_a_single_fix_is_used_only_in_its_own_surroundings() -> None:
    fresh()
    learn.learn("من یه سلام میکنم", "من یه درود میکنم")
    assert learn.apply_text("من یه سلام میکنم")[1] == 1
    assert learn.apply_text("سلام به همه")[1] == 0, "other sentences are left alone after one fix"
    learn.learn("او سلام کرد", "او درود کرد")
    assert learn.apply_text("سلام به همه") == ("درود به همه", 1), "after a second fix it applies everywhere"
    entry = next(e for e in learn.listing()["corrections"] if e["wrong"] == "سلام")
    assert not entry["learning"]


def test_fixing_it_back_switches_the_old_one_off() -> None:
    fresh()
    learn.learn("آن را قبلا دیدم", "آن را قبل دیدم")
    learn.learn("آن را قبلا دیدم", "آن را قبل دیدم")
    assert learn.apply_text("قبلا")[1] == 1
    learn.learn("آن را قبل دیدم", "آن را قبلا دیدم")
    assert learn.apply_text("قبلا")[1] == 0 and learn.apply_text("قبل")[1] == 0
    off = next(e for e in learn.load()["corrections"] if e["wrong"] == "قبلا" and e["right"] == "قبل")
    assert off["enabled"] is False


def test_longer_stretches_and_priority() -> None:
    fresh()
    learn.add_manual("می خوام برم", "می‌خواهم بروم")
    learn.add_manual("برم", "بروم")
    assert learn.apply_text("من می خوام برم خونه") == ("من می‌خواهم بروم خونه", 1), "the longest wrong stretch wins"
    assert learn.apply_text("برم") == ("بروم", 1)
    try:
        learn.add_manual("a b c d", "x")
    except ValueError as exc:
        assert "at most" in str(exc)
    else:
        raise AssertionError("too long")
    for bad in (("", "x"), ("x", ""), ("سلام", "سلام"), ("می‌کنم", "میکنم")):
        try:
            learn.add_manual(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_captions_keep_their_timing_and_flags() -> None:
    fresh()
    caps = [{"id": "c1", "start": 0, "end": 2, "text": "امروز قضا خوبه", "words": [
        {"id": "a", "text": "امروز", "start": 0, "end": 0.5}, {"id": "b", "text": "قضا", "start": 0.5, "end": 1.2, "is_important": True, "emoji": "🍽"}, {"id": "c", "text": "خوبه", "start": 1.2, "end": 2}]},
        {"id": "c2", "start": 2, "end": 3, "text": "سلام", "words": [{"id": "d", "text": "سلام", "start": 2, "end": 3}]}]
    out, changes = learn.apply_to_captions(caps)
    assert out[0]["text"] == "امروز غذا خوبه" and out[1] is caps[1] and len(changes) == 1
    w = out[0]["words"][1]
    assert (w["text"], w["start"], w["end"], w["is_important"], w["emoji"], w["id"]) == ("غذا", 0.5, 1.2, True, "🍽", "b")
    learn.add_manual("خوبه", "خیلی خوب است")
    out, _ = learn.apply_to_captions(caps)
    ws = out[0]["words"]
    assert [x["text"] for x in ws] == ["امروز", "غذا", "خیلی", "خوب", "است"]
    assert abs(ws[2]["start"] - 1.2) < 1e-6 and abs(ws[-1]["end"] - 2.0) < 1e-6 and all(ws[k]["end"] <= ws[k + 1]["start"] + 1e-6 for k in range(len(ws) - 1))


def test_the_subtitle_rules_use_it_and_survive_a_broken_file() -> None:
    fresh()
    text, n = text_normalizer.normalize_text_rules("امروز قضا می رود")
    assert "غذا" in text and n >= 1
    caps, report = text_normalizer.normalize_captions([{"id": "x", "start": 0, "end": 1, "text": "قضا", "words": [{"id": "w", "text": "قضا", "start": 0, "end": 1}]}])
    assert caps[0]["text"] == "غذا" and report["captions_changed"] == 1
    FILE.write_text("{ not json", encoding="utf-8")
    text, _ = text_normalizer.normalize_text_rules("سلام دنیا")
    assert text == "سلام دنیا", "a damaged memory file never stops the subtitles"
    assert learn.apply_text("قضا")[0] == "غذا", "and it is rebuilt with the starting memory"


def test_hot_words_and_prefs() -> None:
    fresh()
    learn.add_manual("سلام", "درود")
    assert learn.hotwords().split()[:2] == ["درود", "غذا"] or set(learn.hotwords().split()) == {"غذا", "درود"}
    learn.set_prefs({"tidy.min_gap": 0.9, "bad key!": 1, "tidy.on": True, "x": [1]})
    assert learn.load()["prefs"] == {"tidy.min_gap": 0.9, "tidy.on": True}


def test_the_http_layer() -> None:
    fresh()
    app = FastAPI()
    guest: list = []

    def owner_only() -> None:
        if guest:
            raise HTTPException(status_code=403, detail="Only the owner can do this")

    app.include_router(memory_api.build_router(owner_only=owner_only))
    c = TestClient(app)
    assert c.get("/api/memory").json()["corrections"][0]["wrong"] == "قضا"
    got = c.post("/api/memory/learn", json={"before": "کتاب را دیدم", "after": "جزوه را دیدم"}).json()["learned"]
    assert got[0]["wrong"] == "کتاب" and got[0]["learning"] is True
    pin = c.put(f"/api/memory/corrections/{got[0]['id']}", json={"pinned": True}).json()
    assert pin["pinned"] and not pin["learning"]
    off = c.put(f"/api/memory/corrections/{got[0]['id']}", json={"enabled": False}).json()
    assert off["enabled"] is False
    added = c.post("/api/memory/corrections", json={"wrong": "اینجا", "right": "همینجا"})
    assert added.status_code == 200 and c.post("/api/memory/corrections", json={"wrong": "a", "right": "a"}).status_code == 422
    caps = [{"id": "1", "start": 0, "end": 1, "text": "قضا", "words": [{"id": "w", "text": "قضا", "start": 0, "end": 1}]}]
    res = c.post("/api/memory/apply", json={"captions": caps}).json()
    assert res["captions"][0]["text"] == "غذا" and res["changes"][0]["after"] == "غذا"
    assert c.delete(f"/api/memory/corrections/{added.json()['id']}").json() == {"ok": True}
    assert c.delete("/api/memory/corrections/nope").status_code == 404 and c.put("/api/memory/corrections/nope", json={"enabled": True}).status_code == 404
    guest.append(1)
    assert c.get("/api/memory").status_code == 200
    assert c.post("/api/memory/learn", json={"before": "a b", "after": "a c"}).status_code == 403
    assert c.post("/api/memory/corrections", json={"wrong": "x", "right": "y"}).status_code == 403
    assert c.post("/api/memory/apply", json={"captions": caps}).status_code == 200, "using the memory is open to guests"


def test_a_fix_is_not_missed_when_the_words_are_stale_or_spelled_differently() -> None:
    fresh()
    # the text on screen says «قضا» but the words (left behind by an edit) say something else
    stale = {"id": "c", "start": 0.0, "end": 2.0, "text": "این قضا خوب است", "words": [
        {"id": "a", "text": "این", "start": 0.0, "end": 0.5}, {"id": "b", "text": "جا", "start": 0.5, "end": 1.0},
        {"id": "c", "text": "خوب", "start": 1.0, "end": 1.5}, {"id": "d", "text": "است", "start": 1.5, "end": 2.0}]}
    out, ch = learn.apply_to_captions([stale])
    assert len(ch) == 1 and out[0]["text"] == "این غذا خوب است", out
    assert [w["text"] for w in out[0]["words"]] == ["این", "غذا", "خوب", "است"]
    # Arabic letters, a half-space and punctuation do not hide the word
    for spelled in ("«قضا،»", "قضا.", "قـضا"):
        text, n = learn.apply_text(f"این {spelled} خوب")
        assert n == 1 and "غذا" in text, (spelled, text)


def test_a_fix_covers_the_word_with_its_endings() -> None:
    """«قضا» → «غذا» must also fix «قضاها», «قضاهای», «قضاهایی», «قضایی»: Whisper writes these as often as the bare word."""
    fresh()
    for before, after in [("قضا", "غذا"), ("قضاها", "غذاها"), ("قضاهای", "غذاهای"), ("قضاهایی", "غذاهایی"), ("قضایی", "غذایی"), ("قضای", "غذای"), ("«قضا،»", "«غذا،»"), ("قضاش", "غذاش")]:
        text, n = learn.apply_text(f"این {before} خوب است")
        assert n == 1 and text == f"این {after} خوب است", (before, text)
    # a word that only looks like it (no ending, or a different word) is left alone
    for other in ("قضاوت", "قاضی", "قضیه", "غذا"):
        assert learn.apply_text(f"این {other} خوب")[1] == 0, other
    # after a stem that joins forward the plural gets its half-space
    learn.add_manual("نون", "نان")
    assert learn.apply_text("نون‌ها خوبن")[0] == "نان‌ها خوبن"
    learn.add_manual("کتب", "کتاب")
    assert learn.apply_text("کتبها")[0] == "کتاب‌ها"
    # fixing a plural by hand teaches the stem, so every form is covered afterwards
    fresh()
    got = learn.learn("ما قضاهای شور خوردیم", "ما غذاهای شور خوردیم")
    assert [(e["wrong"], e["right"]) for e in got] == [("قضا", "غذا")], got
    learn.update(got[0]["id"], {"pinned": True})
    assert learn.apply_text("بدون قضایی")[0] == "بدون غذایی"
    # a different ending on each side is not "the same mistake in the stem": the pair is kept whole
    assert [(e["wrong"], e["right"]) for e in learn.learn("یک قضاهای خوب", "یک غذایی خوب")] == [("قضاهای", "غذایی")]
    # turning endings off for one entry keeps it to the exact word
    fresh()
    entry = learn.listing()["corrections"][0]
    assert entry["inflect"] is True
    learn.update(entry["id"], {"inflect": False})
    assert learn.apply_text("این قضا خوب")[0] == "این غذا خوب" and learn.apply_text("این قضاها خوب")[1] == 0


def test_the_servers_verdict_decides_where_a_fix_is_used() -> None:
    """The Rust server's judge writes `scope` / `why` / `hot` into every entry; this module only obeys them."""
    fresh()
    data = learn.load()
    base = {"count": 1, "source": "edit", "pinned": True, "enabled": True, "first": 1.0, "last": 1.0}
    data["corrections"] += [
        {**base, "id": "a", "wrong": "یا", "right": "یاعسه", "prev": "", "next": "هستند", "scope": "held", "why": "undone", "hot": False},
        {**base, "id": "b", "wrong": "اینکه", "right": "این که", "prev": "بله", "next": "من", "scope": "context", "why": "common", "hot": True},
        {**base, "id": "c", "wrong": "هومون", "right": "هورمون", "prev": "", "next": "", "scope": "anywhere", "why": "", "hot": True},
        {**base, "id": "d", "wrong": "نفوز", "right": "نفوذ", "prev": "", "next": "قوی", "scope": "context", "why": "once", "hot": True},
    ]
    learn.save(data)
    assert learn.apply_text("او یا من") == ("او یا من", 0), "a held fix is never used, however it is pinned"
    assert learn.apply_text("بله اینکه من") == ("بله این که من", 1)
    assert learn.apply_text("بله اینکه تو") == ("بله اینکه تو", 0), "a very common word needs every neighbour the fix remembers"
    assert learn.apply_text("این هومون") == ("این هورمون", 1)
    assert learn.apply_text("یک نفوز قوی") == ("یک نفوذ قوی", 1) and learn.apply_text("یک نفوز ضعیف") == ("یک نفوز ضعیف", 0)
    assert "یاعسه" not in learn.hotwords().split(), "a word the judge refused is never handed to the recogniser"
    assert "هورمون" in learn.hotwords().split()


def main() -> None:
    try:
        test_the_first_memory_knows_what_the_user_asked_for()
        test_wording_fixes_are_found_and_counted()
        test_a_single_fix_is_used_only_in_its_own_surroundings()
        test_fixing_it_back_switches_the_old_one_off()
        test_longer_stretches_and_priority()
        test_captions_keep_their_timing_and_flags()
        test_the_subtitle_rules_use_it_and_survive_a_broken_file()
        test_hot_words_and_prefs()
        test_a_fix_is_not_missed_when_the_words_are_stale_or_spelled_differently()
        test_a_fix_covers_the_word_with_its_endings()
        test_the_http_layer()
        print("memory checks passed")
    finally:
        learn.configure(None)
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
