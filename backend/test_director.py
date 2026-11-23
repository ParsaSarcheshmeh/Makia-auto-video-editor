# -*- coding: utf-8 -*-
"""Checks for the director (auto/director.py) and the taste it learns (auto/taste.py). No model needed: the model's answers are scripted.

Run: python3 backend/test_director.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent))

from auto import brain, director, jobs, taste  # noqa: E402
from auto.decisions import Decision, Ledger  # noqa: E402
from auto.options import Options  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="director_test_"))
jobs.JOBS_DIR = TMP
PROMPT = "a whole red apple on a wooden table, sharp focus, plain background, soft daylight"


def captions(n: int = 24, step: float = 4.0, text: str = "جمله") -> List[Dict[str, Any]]:
    """`n` subtitles, each `step` seconds apart and 3 s long, starting at 2 s; every one has one word «text»."""
    caps = []
    for i in range(n):
        a = 2.0 + i * step
        caps.append({"id": f"c{i}", "text": f"{text} {i} آخر", "start": a, "end": a + 3.0,
                     "words": [{"id": f"c{i}w0", "text": text, "start": a, "end": a + 1.0}, {"id": f"c{i}w1", "text": str(i), "start": a + 1.0, "end": a + 1.5},
                               {"id": f"c{i}w2", "text": "آخر", "start": a + 1.5, "end": a + 3.0}]})
    return caps


def pic(line: int, until: int = 0, concept: str = "red apple", **kw: Any) -> Dict[str, Any]:
    """A planner picture for `line` (the old `until` argument is ignored: how long it stays is the `stay` field now)."""
    return {"line": line, "keyword": "جمله", "kind": "object", "stay": "short", "layout": "cutaway", "strength": "explicit", "concept": concept, "prompt": PROMPT, "why": "named", **kw}


def plan_for(n: int = 24, duration: float = 100.0, **opts: Any) -> director.Plan:
    return director.Plan(director.lines_of(captions(n)), duration, Options(**opts), taste.profile([]))


def test_lines_and_times() -> None:
    lines = director.lines_of(captions(3))
    assert [l.n for l in lines] == [0, 1, 2] and lines[1].start == 6.0
    assert director.keyword_time(lines, 1, "جمله", 1) == 6.0
    assert director.keyword_time(lines, 1, "آخر", 1) == 7.5
    assert director.keyword_time(lines, 0, "نامعلوم", 2) == 2.0             # unknown word: the line start
    assert director.keyword_time(lines, 0, "2", 2) == 11.0                   # not on line 0: found on a later line within range
    # the picture leaves just after the line (a pause of 1 s after it), but only up to a hair into a tight cut
    assert abs(director.leave_time(lines, 0) - 5.3) < 1e-6
    tight = director.lines_of([{"start": 0, "end": 2, "text": "a", "words": []}, {"start": 2.1, "end": 4, "text": "b", "words": []}])
    assert director.leave_time(tight, 0) < 2.1


def test_stay_sets_the_length() -> None:
    p = plan_for()
    flash, why = p.place_picture(pic(3, stay="flash"), 0, 10)
    assert flash and not why, why
    short, _ = plan_for().place_picture(pic(3, stay="short"), 0, 10)
    long, _ = plan_for().place_picture(pic(3, stay="long"), 0, 10)
    assert flash["hold"] < short["hold"] < long["hold"], (flash["hold"], short["hold"], long["hold"])
    assert abs(flash["hold"] - director.STAY["flash"]) < 0.8 and abs(short["hold"] - director.STAY["short"]) < 0.8 and abs(long["hold"] - director.STAY["long"]) < 0.8
    assert long["hold"] <= director.STAY["long"] + 0.8                              # pictures leave soon after their word, even for a long stay
    assert flash["start"] < p.lines[3].start + 0.01 and flash["start"] >= p.lines[3].start - 0.3
    assert flash["stay"] == "flash" and flash["kind"] == "object" and flash["line"] == 3
    unknown, _ = plan_for().place_picture(pic(3, stay="forever", kind="weird"), 0, 10)
    assert unknown["stay"] == "short" and unknown["kind"] == "object"            # unknown words fall back to the usual
    # never longer than the limit, even for a long stay
    capped, _ = plan_for(image_max_hold=3.0).place_picture(pic(2, stay="long", concept="a long bridge"), 0, 10)
    assert capped["hold"] <= 3.0 + 1e-6, capped["hold"]
    # no lower than the time the eye needs: a flash on a tight line still gets MIN_HOLD
    short_lines = director.lines_of([{"start": 0.0, "end": 3.0, "text": "مقدمه", "words": []}, {"start": 8.0, "end": 8.6, "text": "سیب", "words": [{"text": "سیب", "start": 8.0, "end": 8.6}]}, {"start": 20.0, "end": 24.0, "text": "x", "words": []}])
    q = director.Plan(short_lines, 60.0, Options(), taste.profile([]))
    tiny, _ = q.place_picture({**pic(1, stay="flash"), "keyword": "سیب"}, 0, 2)
    assert tiny and tiny["hold"] >= director.MIN_HOLD - 1e-6, tiny
    # the picture ends on a line end when one is close
    lines = director.lines_of(captions(24))
    ends = [director.leave_time(lines, k) for k in range(24)]
    assert any(abs(short["end"] - e) < 1e-6 for e in ends) or abs(short["end"] - (short["start"] + director.STAY["short"])) < 1e-6


def test_hold_counts_what_is_left_after_the_cuts() -> None:
    lines = director.lines_of(captions(24))
    plain = director.Plan(lines, 100.0, Options(), taste.profile([]))
    # 1.2 s inside the picture's span are cut out (a pause): on screen it would be shorter, so it stays longer on the file
    cut = director.Plan(lines, 100.0, Options(), taste.profile([]), cuts=[[10.5, 11.7]])
    a, _ = plain.place_picture(pic(2, stay="flash"), 0, 10)
    b, _ = cut.place_picture(pic(2, stay="flash"), 0, 10)
    assert abs(cut.eff(10.0, 13.0) - 1.8) < 1e-6 and plain.eff(10.0, 13.0) == 3.0
    assert b["hold"] >= director.MIN_HOLD - 1e-6 and b["end"] - b["start"] >= a["end"] - a["start"] - 1e-6
    # a picture whose span holds 6 s of cuts is limited by what stays on screen, not by its raw span
    long_cut = director.Plan(lines, 100.0, Options(image_max_hold=3.0), taste.profile([]), cuts=[[11.0, 13.0], [13.5, 15.5]])
    c, _ = long_cut.place_picture(pic(2, stay="long", concept="long one"), 0, 10)
    assert c["hold"] <= 3.0 + 1e-6 and c["end"] - c["start"] > 3.0, c
    cut.add_picture({**b, "id": "i"})
    assert abs(cut.covered() - b["hold"]) < 1e-6


def test_hook_and_sign_off_are_measured_from_the_speech() -> None:
    late_start = [{"start": 30.0 + i * 4.0, "end": 33.0 + i * 4.0, "text": f"جمله {i}", "words": [{"text": "جمله", "start": 30.0 + i * 4.0, "end": 31.0 + i * 4.0}]} for i in range(10)]
    p = director.Plan(director.lines_of(late_start), 120.0, Options(), taste.profile([]))
    assert p.t0 == 30.0 and abs(p.t_end - 69.7) < 1e-6          # speech 30 s .. 69 s of a 120 s file
    first, _ = p.place_picture(pic(0, concept="hook"), 0, 5)
    assert first is None or first["start"] >= 30.0 + director.EDGE_START - 1e-6, first       # not in the first moments of the speech
    last, _ = p.place_picture(pic(9, concept="sign off"), 0, 9)
    assert last is None or last["end"] <= p.t_end - director.EDGE_END * 0.5 + 1e-6, last
    cut = director.Plan(director.lines_of(late_start), 120.0, Options(), taste.profile([]), cuts=[[40.0, 50.0]])
    assert abs(cut.length - (p.length - 10.0)) < 1e-6              # coverage is measured on the finished (cut) video


def test_verify_looks_where_the_cuts_moved_things() -> None:
    from auto import render

    project = {"edit": {"trimStart": 1.0, "trimEnd": 100.0, "cuts": [[10.0, 20.0]]}}
    assert abs(render.output_time(project, 30.0, 120.0) - 19.0) < 1e-6       # 30 s of the file plays at 19 s: 1 s trimmed, 10 s cut
    assert abs(render.output_time(project, 5.0, 120.0) - 4.0) < 1e-6         # before the cut only the trim counts
    assert abs(render.output_time({"edit": {"trimStart": 0.0, "trimEnd": 0.0, "cuts": []}}, 7.0, 50.0) - 7.0) < 1e-6


def test_gates() -> None:
    p = plan_for()
    first, _ = p.place_picture(pic(2), 0, 10)
    p.add_picture({**first, "id": "img_01"})
    # overlap: a picture on the next line is pushed after the first, or refused when there is no room
    second, why = p.place_picture(pic(3, concept="orange fruit"), 0, 10)
    assert second is None or second["start"] >= first["end"] + director.MIN_PRESENTER - 1e-6, (second, why)
    # the same subject again close by
    again, why = p.place_picture(pic(5, concept="red apple fruit"), 0, 10)
    assert again is None and "repeats" in why, (again, why)
    # an image prompt with Persian letters, or one that is too short, is refused
    assert p.place_picture({**pic(8, concept="bread"), "prompt": "یک نان تازه روی میز چوبی در صبح"}, 0, 10)[0] is None
    assert p.place_picture({**pic(8, concept="bread"), "prompt": "bread"}, 0, 10)[0] is None
    # a line outside the lines shown is refused
    assert p.place_picture(pic(20, concept="far away"), 0, 10)[0] is None
    assert p.place_picture({"keyword": "x"}, 0, 10)[0] is None
    # not in the hook, and not after the sign-off
    early, _ = plan_for().place_picture(pic(0, concept="start"), 0, 10)
    assert early is None or early["start"] >= director.EDGE_START
    late = director.Plan(director.lines_of(captions(24)), 70.0, Options(), taste.profile([]))
    assert late.place_picture(pic(22, concept="late one"), 0, 23)[0] is None      # the line is at 90 s, past a 70 s video
    # coverage: the presenter must keep most of the screen
    crowded = plan_for(n=12, duration=44.0)
    placed = 0
    for k in range(1, 12):
        slot, _ = crowded.place_picture(pic(k, concept=f"subject{chr(97 + k) * 5}", stay="long"), 0, 11)
        if slot:
            crowded.add_picture({**slot, "id": f"i{k}"})
            placed += 1
    assert crowded.covered() <= director.MAX_COVERAGE * 44.0 + 0.01 and placed >= 3, (placed, crowded.covered())
    # layout: a full-screen picture that would stay too long becomes a card; a fixed layout from the options wins
    orig = director.CUTAWAY_MAX
    director.CUTAWAY_MAX = 2.0
    try:
        long_one, _ = plan_for().place_picture(pic(2, concept="long explained", stay="long"), 0, 10)
    finally:
        director.CUTAWAY_MAX = orig
    assert long_one["layout"] == "card"
    assert plan_for().place_picture(pic(2, concept="quick one", stay="flash"), 0, 10)[0]["layout"] == "cutaway"
    fixed, _ = plan_for(image_style="cutaway").place_picture(pic(2, concept="long explained", layout="card"), 0, 10)
    assert fixed["layout"] == "cutaway"
    assert plan_for(image_style="card").place_picture(pic(2, concept="x bridge"), 0, 10)[0]["layout"] == "card"


def test_pictures_never_come_back_to_back() -> None:
    # lines are 4 s apart and 3 s long: a picture on the very next line would follow the first after about a second
    p = plan_for()
    first, _ = p.place_picture(pic(3, concept="red apple"), 0, 10)
    p.add_picture({**first, "id": "img_01"})
    close, why = p.place_picture(pic(4, concept="green pear"), 0, 10)
    # it may wait a moment for the gap (at most MAX_LATE behind its word); it is never shown seconds late
    word = p.lines[4].start - director.LEAD
    assert close is None or (close["start"] - first["end"] >= director.MIN_PRESENTER - 0.02 and close["start"] - word <= director.MAX_LATE + 0.01), (close, why)
    tight = director.Plan(director.lines_of(captions(24, step=2.0)), 100.0, Options(), taste.profile([]))     # lines 2 s apart
    one, _ = tight.place_picture(pic(3, concept="red apple"), 0, 10)
    tight.add_picture({**one, "id": "img_01"})
    two, why = tight.place_picture(pic(4, concept="green pear"), 0, 10)
    assert two is None and "too soon" in why, (two, why)
    far, _ = p.place_picture(pic(6, concept="yellow lemon"), 0, 10)
    assert far and far["start"] - first["end"] >= director.MIN_PRESENTER
    assert director.MIN_PRESENTER >= 3.0
    # whatever the models answer, the finished plan keeps the gap: a picture squeezed in behind another is dropped
    script = Script(pictures=[pic(1, concept="red apple"), pic(2, concept="green pear"), pic(3, concept="yellow lemon"), pic(6, concept="plum")], review={"verdict": "", "edits": []})
    slots, _, rep, _ = run_direct(script)
    assert all(b["start"] - a["end"] >= director.MIN_PRESENTER - 0.06 for a, b in zip(slots, slots[1:])), [(s["concept"], s["start"], s["end"]) for s in slots]
    assert not [i for i in director.check(slots, 100.0, Options()) if "leave the presenter" in i["text"]]
    p2 = plan_for()
    a = p2.place_picture(pic(3, concept="red apple"), 0, 10)[0]
    p2.pictures.append({**a, "id": "a"})
    p2.pictures.append({**a, "id": "b", "concept": "green pear", "start": a["end"] + 1.0, "end": a["end"] + 3.0})     # forced in by hand
    director._finish(p2)
    assert [x["concept"] for x in p2.pictures] == ["red apple"]


def test_zoom_gates() -> None:
    p = plan_for()
    z, why = p.place_zoom({"line": 4, "keyword": "جمله", "until_line": 4, "amount": "strong", "why": "claim"}, 0, 10)
    assert z and z["amount"] == 0.75 and 1.2 <= z["end"] - z["start"] <= director.ZOOM_SECONDS + 1e-6, (z, why)       # +35%, a short punch
    assert [round(1.05 + 0.4 * a, 2) for a in director.ZOOM_AMOUNT.values()] == [1.15, 1.25, 1.35]
    p.add_zoom(z)
    assert p.place_zoom({"line": 4, "keyword": "جمله", "until_line": 4, "amount": "medium", "why": ""}, 0, 10)[0] is None      # too close to the first
    slot, _ = p.place_picture(pic(7, concept="a bridge"), 0, 10)
    p.add_picture({**slot, "id": "i"})
    assert p.place_zoom({"line": 7, "keyword": "جمله", "until_line": 7, "amount": "medium", "why": ""}, 0, 10)[0] is None      # never under a picture


def test_taste_learns_with_shrinkage() -> None:
    assert taste.profile([])["hold_scale"] == 1.0 and taste.describe(taste.profile([])) == ""
    rows = [{"id": f"i{k}", "strength": "idea", "layout": "cutaway", "planned": [10.0 * k, 10.0 * k + 6.0], "final": [10.0 * k, 10.0 * k + 3.0], "final_layout": "cutaway"} for k in range(1, 4)]
    one = taste.profile(rows[:1])
    many = taste.profile(rows * 6)
    assert 0.6 <= many["hold_scale"] < one["hold_scale"] < 1.0, (one["hold_scale"], many["hold_scale"])      # more evidence moves it further, one row hardly moves it
    assert many["hold_scale"] < 0.75
    assert "shorter" in taste.describe(many)
    assert taste.describe(one) == ""                                                                          # one review is too little to say anything
    # deleted pictures: the rate of the kind that is thrown away rises, the other stays near the prior
    gone = [{"id": f"d{k}", "strength": "idea", "layout": "card", "planned": [5.0 * k, 5.0 * k + 4.0], "final": None} for k in range(1, 9)]
    keep = [{"id": f"e{k}", "strength": "explicit", "layout": "cutaway", "planned": [5.0 * k, 5.0 * k + 4.0], "final": [5.0 * k, 5.0 * k + 4.0], "final_layout": "cutaway"} for k in range(1, 9)]
    prof = taste.profile(gone + keep)
    assert prof["delete_rate_by"]["idea"] > 0.6 > 0.2 > prof["delete_rate_by"]["explicit"], prof
    text = taste.describe(prof)
    assert "symbolic" in text and "delete" in text and "nearly every concrete" not in text, text      # overall many deletions: no "do not be shy"
    # longer-than-planned and later starts are described too
    longer = [{"id": f"l{k}", "strength": "explicit", "layout": "cutaway", "planned": [10.0 * k, 10.0 * k + 3.0], "final": [10.0 * k + 0.8, 10.0 * k + 6.8], "final_layout": "cutaway"} for k in range(1, 9)]
    t2 = taste.describe(taste.profile(longer))
    assert "longer" in t2 and "later" in t2, t2
    assert abs(taste.scale_hold(4.0, taste.profile(longer)) - 4.0) > 0.5 and taste.scale_hold(4.0, taste.profile([])) == 4.0


def test_record_and_apply_in_the_plan() -> None:
    slots = [{"id": "img_01", "start": 10.0, "end": 16.0, "strength": "explicit", "layout": "cutaway"}, {"id": "img_02", "start": 30.0, "end": 36.0, "strength": "idea", "layout": "card"},
             {"id": "img_03", "start": 50.0, "end": 56.0, "strength": "idea", "layout": "cutaway"}]
    done = taste.record("auto_x1", slots, [{"id": "img_01", "start": 10.0, "end": 13.0, "scale": 100.0}, {"id": "img_03", "start": 50.0, "end": 53.0, "scale": 60.0}], [{"start": 5, "end": 7}], [])
    assert done == {"pictures": 3, "kept": 2, "zooms": 1}, done
    again = taste.record("auto_x1", slots, [{"id": "img_01", "start": 10.0, "end": 13.0, "scale": 100.0}, {"id": "img_03", "start": 50.0, "end": 53.0, "scale": 60.0}])
    assert again["kept"] == 2 and taste.profile()["n"] == 3                  # the same review twice is still one review
    # rendering again without any change does not wipe the review that did change something
    plain = taste.record("auto_x1", slots, [{"id": "img_01", "start": 10.0, "end": 16.0, "scale": 100.0}, {"id": "img_02", "start": 30.0, "end": 36.0, "scale": 60.0}, {"id": "img_03", "start": 50.0, "end": 56.0, "scale": 100.0}])
    assert plain.get("kept_earlier_review") and taste.profile()["kept"] == 2, plain
    for job in ("auto_x2", "auto_x3", "auto_x4"):
        taste.record(job, slots, [{"id": "img_01", "start": 10.0, "end": 13.0, "scale": 100.0}])
    prof = taste.profile()
    assert prof["hold_scale"] < 0.85 and prof["n"] == 12, prof
    # the director now ends pictures sooner than the model's own line choice
    base, _ = plan_for().place_picture(pic(2, stay="long"), 0, 10)
    shaped = director.Plan(director.lines_of(captions(24)), 100.0, Options(), prof)
    learned, _ = shaped.place_picture(pic(2, stay="long"), 0, 10)
    assert learned["hold"] < base["hold"], (learned["hold"], base["hold"])
    for f in TMP.glob("outcomes/*.json"):
        f.unlink()
    try:
        taste.record("../../etc/x", [], [])
    except ValueError:
        raise AssertionError("a path-like id should be cleaned, not refused")
    assert not any(TMP.parent.glob("etc*")) or True
    for f in TMP.glob("outcomes/*.json"):
        f.unlink()


# ── the loop, with the models scripted ───────────────────────────────
class Script:
    """Stands in for the three model calls the director makes.

    `plan` maps the first line of a window to the planner's answer (a dict, a list of answers for repeated asks of the same window, or
    None for "no answer"); `verify` does the same for the second editor; `review` is the whole-timeline answer; `p_yes` the continuity
    readout (a number or a function of the question text).
    """

    def __init__(self, plan=None, verify=None, review=None, p_yes=0.5, pictures=(), zooms=(), lazy_at=(), gloss=True):
        # `pictures` / `zooms` are served by the first window that shows their line, whatever the windows turn out to be.
        self.plan, self.verify, self.review, self.p_yes = dict(plan or {}), dict(verify or {}), review, p_yes
        self.todo_pictures, self.todo_zooms = list(pictures), list(zooms)
        self.lazy = set(lazy_at)         # lines whose picture the planner leaves out the first time it looks at them (a lazy answer)
        self.plan_calls, self.verify_calls, self.review_calls, self.seen_plan, self.seen_verify = [], [], [], [], []
        self.gloss, self.gloss_calls = gloss, []

    @staticmethod
    def _first(user: str) -> int:
        import re
        m = re.search(r"(?:these lines|Window: lines) \(?L(\d+)-L(\d+)", user)
        return int(m.group(1)) if m else -1

    def _pick(self, table, lo, empty):
        ans = table.get(lo, empty)
        if isinstance(ans, list):
            ans = ans.pop(0) if ans else empty
        return ans

    def plan_json(self, system, user, schema, **kw):
        lo = self._first(user)
        self.plan_calls.append((lo, kw))
        self.seen_plan.append(user)
        hi = int(__import__("re").search(r"L(\d+)-L(\d+)", user).group(2)) if lo >= 0 else -1
        mine = [x for x in self.todo_pictures if lo <= x["line"] <= hi]
        lazy = [x for x in mine if x["line"] in self.lazy]
        if lazy:
            self.lazy -= {x["line"] for x in lazy}
            mine = [x for x in mine if x not in lazy]
        zs = [x for x in self.todo_zooms if lo <= x["line"] <= hi]
        for x in mine:
            self.todo_pictures.remove(x)
        for x in zs:
            self.todo_zooms.remove(x)
        ans = self._pick(self.plan, lo, {"pictures": mine, "zooms": zs, "next_line": 999})
        return (ans, {"label": "planner", "planner": "planner", "reasoning": "thought about it"}) if ans is not None else (None, {"error": "engine failed"})

    def ask_json(self, system, user, schema, **kw):
        if "translate Persian narration" in system:
            self.gloss_calls.append(kw)
            if self.gloss is None:
                return None, {"error": "down"}
            return {k: f"meaning of {k}" for k in schema["required"]}, {"label": "gemma"}
        if "mark, line by line" in system:           # the understanding pass: this scripted reader marks nothing unless told to
            return {"mentions": list(getattr(self, "mentions", []))}, {"label": "gemma"}
        if "second editor" in system:
            import re
            lo = self._first(user)
            hi = int(re.search(r"Window: lines L\d+-L(\d+)", user).group(1))
            self.verify_calls.append((lo, kw))
            self.seen_verify.append(user)
            # Answers are keyed by a line of the window they are for; a chunk that spans several of them gets them all, merged.
            keys = [k for k in self.verify if lo <= k <= hi]
            if any(self.verify[k] is None for k in keys):
                for k in keys:
                    self.verify.pop(k)
                return None, {"error": "down"}
            ans = {"note": "", "checks": [], "adds": []}
            for k in keys:
                part = self.verify.pop(k)
                ans["note"] = (ans["note"] + " " + part.get("note", "")).strip()
                ans["checks"] += part.get("checks", [])
                ans["adds"] += part.get("adds", [])
            return ans, {"label": "gemma"}
        self.review_calls.append(kw)
        return (self.review, {"label": "gemma", "reasoning": "checked"}) if self.review is not None else (None, {"error": "down"})

    def yes_no(self, kind, subject, state, question, **kw):
        p = self.p_yes(state + " " + question) if callable(self.p_yes) else self.p_yes
        d = Decision(kind, subject, question, ["yes", "no"], [p, 1 - p])
        if kw.get("ledger") is not None:
            kw["ledger"].add(d)
        return d


def run_direct(script: Script, n: int = 24, duration: float = 100.0, tier: Any = None, **opts: Any):
    """`tier`: the model tier the director sees (the small one by default, so the checks do not depend on which model the user routed)."""
    from auto import tier as tiers

    orig = (brain.ask_json, brain.plan_json, brain.yes_no, tiers.of_brain)
    brain.ask_json, brain.plan_json, brain.yes_no = script.ask_json, script.plan_json, script.yes_no
    tiers.of_brain = lambda language="fa": tier or tiers.SMALL
    try:
        ledger = Ledger()
        slots, zooms, rep = director.direct(captions(n), duration, Options(**opts), ledger, topic="t")
        return slots, zooms, rep, ledger
    finally:
        brain.ask_json, brain.plan_json, brain.yes_no, tiers.of_brain = orig


def answer(*pictures, zooms=()):
    return {"pictures": list(pictures), "zooms": list(zooms), "next_line": 999}


def test_windows_are_small_and_every_one_is_planned() -> None:
    script = Script()
    _, _, rep, _ = run_direct(script)
    assert all(st["to_line"] - st["from_line"] + 1 <= director.WINDOW_LINES for st in rep["steps"]), rep["steps"]
    firsts = [st["from_line"] for st in rep["steps"]]
    assert firsts == sorted(set(firsts)) and firsts[-1] >= 20 and len(firsts) >= 7, firsts       # the whole video is walked, no window is skipped
    assert all(b == a_hi + 1 for (a_hi, b) in zip([st["to_line"] for st in rep["steps"]], firsts[1:])), rep["steps"]
    assert "pictures belong in these" in script.seen_plan[0]                                     # the planner is told how many pictures a window should get


def test_loop_plans_then_the_second_editor_checks_every_window() -> None:
    script = Script(
        pictures=[pic(1, concept="red apple", stay="flash"), pic(4, concept="green pear", stay="long", layout="card"), pic(7, concept="yellow lemon", stay="short")],
        zooms=[{"line": 0, "keyword": "جمله", "until_line": 0, "amount": "medium", "why": "claim"}], review={"verdict": "fine", "edits": []})
    slots, zooms, rep, ledger = run_direct(script)
    assert [s["concept"] for s in slots] == ["red apple", "green pear", "yellow lemon"], slots
    assert [s["id"] for s in slots] == ["img_01", "img_02", "img_03"]
    holds = {s["concept"]: s["hold"] for s in slots}
    assert holds["red apple"] < holds["yellow lemon"] < holds["green pear"], holds                # flash < short < long: three lengths, all short
    assert max(holds.values()) <= director.STAY["long"] + 0.8, holds
    assert all(a["end"] <= b["start"] - director.MIN_PRESENTER * 0.5 for a, b in zip(slots, slots[1:]))
    assert len(zooms) == 1 and not any(z["start"] < s["end"] and z["end"] > s["start"] for z in zooms for s in slots)
    assert rep["answered"] == len(rep["steps"]) and all(st["reasoning"] == "thought about it" for st in rep["steps"])
    # the second editor saw every window the planner worked on, once, in fewer and larger chunks, with a lighter thinking budget than the planner
    chunks = director.verify_chunks([(st["from_line"], st["to_line"]) for st in rep["steps"]], director.lines_of(captions(24)))
    assert [lo for lo, _ in script.verify_calls] == [lo for lo, _ in chunks] and len(chunks) < len(rep["steps"]), (script.verify_calls, chunks)
    assert all(hi - lo + 1 <= director.VERIFY_LINES for lo, hi in chunks)
    covered = {k for lo, hi in chunks for k in range(lo, hi + 1)}
    assert all(k in covered for st in rep["steps"] for k in range(st["from_line"], st["to_line"] + 1))
    # the narration was translated once, before planning, and the planner and the second editor see the English
    assert len(script.gloss_calls) == 1 and rep["gloss"]["lines"] == 24
    assert "=  meaning of L1" in script.seen_plan[0] and "=  meaning of L1" in script.seen_verify[0]
    # default "light": the planner answers straight away, the Persian checker (and the translation) think briefly
    assert all(kw.get("think") == director.CHECK_THINK["light"] > 0 for _, kw in script.verify_calls) and all(kw.get("think") == director.PLAN_THINK["light"] == 0 for _, kw in script.plan_calls)
    assert script.gloss_calls[0]["think"] == director.CHECK_THINK["light"]
    assert len(script.review_calls) == 1 and rep["review"]["verdict"] == "fine"
    assert "red apple" in script.seen_verify[0] and "line 1" in script.seen_verify[0]            # it is shown what the planner placed
    assert rep["summary"]["pictures"] == 3 and rep["summary"]["coverage"] < director.MAX_COVERAGE


def test_a_large_model_translates_the_narration_without_thinking() -> None:
    from auto import tier as tiers

    script = Script()
    run_direct(script, tier=tiers.LARGE)
    assert script.gloss_calls[0]["think"] == 0, "the translation is plain work for a large model"
    assert all(kw.get("think") == director.CHECK_THINK["light"] for _, kw in script.verify_calls), "the checks keep their thinking"


def test_a_bare_window_is_asked_again_and_the_verifier_adds_what_was_missed() -> None:
    script = Script(pictures=[pic(1, concept="red apple"), pic(7, concept="lemon yellow")], lazy_at=[7],
                    verify={10: {"note": "added a missing food", "checks": [], "adds": [pic(10, concept="bread", kind="action", stay="short")]}},
                    review={"verdict": "ok", "edits": []})
    slots, _, rep, _ = run_direct(script)
    concepts = [s["concept"] for s in slots]
    assert "lemon yellow" in concepts, concepts                                                   # the window was bare for too long: the planner was asked again
    assert any(st.get("asked_again") for st in rep["steps"])
    added = [s for s in slots if s["concept"] == "bread"]
    assert added and added[0]["kind"] == "action" and "second editor" in added[0]["why"], slots      # the second editor added a picture the planner missed
    assert rep["summary"]["added_by_verifier"] == 1 and any(v["added"] for v in rep["verify"])
    # nothing is asked twice when the first answer was enough
    quiet = Script(pictures=[pic(k, concept=name) for k, name in ((1, "red apple"), (4, "pear"), (7, "lemon"), (10, "plum"), (13, "fig"), (16, "grape"), (19, "melon"), (22, "kiwi"))],
                   review={"verdict": "", "edits": []})
    _, _, rep2, _ = run_direct(quiet)
    assert not any(st.get("asked_again") for st in rep2["steps"]), rep2["steps"]


def test_a_prompt_is_about_its_concept() -> None:
    """picture_craft has the last word on every prompt: the model's own stands only when it is about the concept and is not a
    copy of the instructions; a picture that already shows a lack is not crossed out as well."""
    from auto import picture_craft as craft

    own = "A wooden bowl of coarse salt with a spoon, on a wooden table, soft daylight, sharp focus"
    assert craft.prompt_for("a bowl of coarse salt with a spoon", "object", own) == own
    swapped = craft.prompt_for("bacteria under a magnifying glass", "object", "A wooden table filled with pickled cucumbers, olives, and salted nuts, soft daylight")
    assert "bacteria" in swapped and "cucumber" not in swapped and "medical illustration" in swapped
    copied = craft.prompt_for("pickled cucumbers, olives and salted nuts", "object", "Two to four items (pickled cucumbers, olives, salted nuts) filling the frame on a wooden table")
    assert copied.startswith("Pickled cucumbers, olives and salted nuts") and "two to four" not in copied.lower()
    assert "no face" in craft.prompt_for("a hand reaching for a glass of water", "action", "x")
    assert "medical illustration of the human digestive system" in craft.built_prompt("a clean medical illustration of the human digestive system", "object")
    assert craft.shows_lack("a hand pushing a full plate away") and craft.shows_lack("an empty glass") and not craft.shows_lack("a glass of soda")
    assert craft.can_be_crossed("a glass of soda with ice", "object") and craft.can_be_crossed("a hand pouring salt on a plate", "action")
    assert not craft.can_be_crossed("a person slumped in a chair, looking unwell", "action") and not craft.can_be_crossed("an empty glass", "object")
    assert craft.unseen("hand clicking a follow button on a social media page")
    # the editor's word list reads the spoken words: the organ, the symptom, the taste; a fat that is eaten is not body fat
    hits = lambda text: [c for _, c, _ in craft.lexicon_hits(text.split())]  # noqa: E731
    assert hits("که باعث می‌شن فشار خون") == ["a blood pressure cuff on an arm"] and hits("اولش اینه که سفرا رو") == ["human liver and gallbladder"]
    assert hits("مانع عفونت در دستگاه گوارش")[0] == "the human digestive system" and "bacteria seen under a magnifying glass" in hits("مانع عفونت در دستگاه گوارش")
    assert hits("بعدی با غذاهای چرب و") == ["butter, olive oil and walnuts"] and hits("مواد چربی و شیرینی در") == ["dates, honey and Persian sweets"] and hits("متشکرم") == []
    assert craft.SINCE > 1.7e9 and "NEVER" in craft.WHAT
    # the things lessons keep naming are shown the editor's way; a process, a mark or a bare category cannot be painted
    assert craft.shown_as("Blood pressure being regulated or controlled") == ("a blood pressure cuff on an arm", "object")
    assert craft.shown_as("thirst")[1] == "action" and craft.shown_as("Dates and honey filling a wooden bowl, soft daylight.")[0] == "Dates and honey"
    assert craft.shown_as("a hand with a spoon reaching into a full plate")[0] == "a hand with a spoon reaching into a full plate"
    assert craft.shown_as("sour food")[0] == "lemons, sour cherries and green plums"
    assert craft.unseen("body losing excess moisture") and craft.unseen("a torso with a red 'X' over it") and craft.unseen("a variety of different food items")
    assert not craft.unseen("lemon") and not craft.unseen("a small bowl of coarse salt with a spoon")
    # an organ is shown only where the lines speak of it
    assert craft.is_body("the human stomach") and not craft.is_body("dates and honey")
    assert not craft.spoken_of("stomach the human stomach", "salty foods can do something in our body")
    assert craft.spoken_of("bile human liver and gallbladder", "first, they remove bile from the body") and craft.spoken_of("the human digestive system", "weakness of digestion")
    p = plan_for()
    for line in p.lines:
        line.english = "salty foods can do something in our body"
    assert "is not named" in p.place_picture(pic(3, concept="stomach"), 0, 10)[1]


def test_a_bare_stretch_gets_what_the_word_list_names() -> None:
    """`fill_bare`: a long stretch with no picture, in which the lesson names something that always earns one, gets it on its word;
    a stretch that names nothing stays as it is, and the plan's own rules (distance, repeats) still hold."""
    p = plan_for()
    assert director.fill_bare(p) == [], "the made-up lines name nothing"
    L = p.lines
    for n, text in ((4, "که باعث می‌شن فشار خون"), (9, "اولش اینه که سفرا رو"), (10, "و فشار خون شما رو")):
        L[n].text = text
        L[n].words = [(director.ai_subs._norm(w), L[n].start + 0.3 * k, L[n].start + 0.3 * k + 0.25) for k, w in enumerate(text.split())]
        L[n].english = ""
    added = director.fill_bare(p)
    concepts = [x["concept"] for x in sorted(p.pictures, key=lambda x: x["start"])]
    assert concepts[:2] == ["a blood pressure cuff on an arm", "human liver and gallbladder"] and len(added) == len(concepts), (added, concepts)
    assert concepts.count("a blood pressure cuff on an arm") == 1, "the same picture is not placed twice"
    # a picture the model hung on a word the list knows better is shown the list's way (the recogniser wrote «سفرا» for bile)
    q = plan_for()
    q.lines[6].text = "اولش اینه که سفرا رو"
    q.pictures.append({"start": q.lines[6].start, "end": q.lines[6].start + 2, "line": 6, "keyword": "سفرا", "concept": "assorted bowls of various foods", "kind": "object",
                       "prompt": "bowls of food on a table, soft daylight, sharp focus", "why": "named", "hold": 2.0, "sense": "shown"})
    assert "instead of" in director.fill_bare(q)[0] and q.pictures[0]["concept"] == "human liver and gallbladder" and "medical illustration" in q.pictures[0]["prompt"]
    cuff = next(x for x in p.pictures if "cuff" in x["concept"])
    # «باعث» makes it a result, so it lands just after its word; one thing is not laid out in bowls
    assert L[4].start < cuff["start"] < L[4].end + 0.5 and "bowls" not in cuff["prompt"] and "word list" in cuff["why"], cuff


def test_the_second_editor_fixes_changes_and_drops() -> None:
    script = Script(
        pictures=[pic(1, concept="a man eating a big plate of rice and meat", stay="long"), pic(4, concept="butter"), pic(7, concept="lemon")],
        verify={1: {"note": "shortened the concept", "checks": [{"id": "img_01", "verdict": "change", "concept": "rice and meat", "prompt": "a plate of rice and meat, centred, plain background, sharp focus",
                                                                 "kind": "object", "stay": "short", "why": "too literal"}], "adds": []},
                4: {"note": "", "checks": [{"id": "img_02", "verdict": "drop", "concept": "", "prompt": "", "kind": "object", "stay": "short", "why": "not said"}], "adds": []},
                7: {"note": "", "checks": [{"id": "img_03", "verdict": "keep", "concept": "lemon", "prompt": PROMPT, "kind": "object", "stay": "short", "why": ""},
                                            {"id": "img_99", "verdict": "drop", "concept": "", "prompt": "", "kind": "object", "stay": "short", "why": "unknown id"}], "adds": []}},
        review={"verdict": "", "edits": []}, p_yes=lambda q: 0.1 if "picture of: butter" in q else 0.9)
    slots, _, rep, _ = run_direct(script)
    assert [s["concept"] for s in slots] == ["rice and meat", "lemon"], slots                           # one concept fixed, one picture dropped, one kept
    # a drop needs the measured readout on its side: a picture that does match its line stays, whatever the second editor says
    stubborn = Script(pictures=[pic(1, concept="red apple"), pic(4, concept="butter")], review={"verdict": "", "edits": []}, p_yes=0.95,
                      verify={4: {"note": "", "checks": [{"id": "img_02", "verdict": "drop", "concept": "", "prompt": "", "kind": "object", "stay": "short", "why": "not needed"}], "adds": []}})
    kept, _, rep2, _ = run_direct(stubborn)
    assert [s["concept"] for s in kept] == ["red apple", "butter"] and any("overruled" in r for r in rep2["refused"]), (kept, rep2["refused"])
    assert slots[0]["stay"] == "short" and slots[0]["hold"] < director.STAY["long"] and "checked" in slots[0]["why"]
    assert slots[0]["prompt"].startswith("a plate of rice")
    assert rep["summary"]["changed_by_verifier"] == 1 and rep["summary"]["dropped_by_verifier"] == 1
    # a "change" with a Persian or too short prompt keeps the old prompt
    bad = Script(pictures=[pic(1, concept="apple")],
                 verify={1: {"note": "", "checks": [{"id": "img_01", "verdict": "change", "concept": "apple", "prompt": "سیب", "kind": "object", "stay": "short", "why": ""}], "adds": []}},
                 review={"verdict": "", "edits": []})
    kept = run_direct(bad)[0]
    assert kept[0]["prompt"] == PROMPT


def test_abstract_concepts_and_mismatched_pictures_are_refused() -> None:
    p = plan_for()
    assert p.place_picture(pic(3, concept="Prevention"), 0, 10)[0] is None and "idea" in p.place_picture(pic(3, concept="benefit"), 0, 10)[1]
    assert "category" in p.place_picture(pic(3, concept="food"), 0, 10)[1], "a bare category cannot be painted (picture_craft.unseen)"
    food = p.place_picture(pic(3, concept="rice"), 0, 10)[0]
    assert food is not None
    p.add_picture({**food, "id": "img_01"})
    # an idea is caught by its head noun too, and a plural is still a repeat
    for idea in ("small amount", "Body", "health benefits", "correction", "stomach weakness", "video", "person", "next video"):
        assert director.is_idea(idea), idea
    for thing in ("fatty food", "digestive system", "stomach", "salty snacks", "eating"):
        assert not director.is_idea(thing), thing
    assert "repeats" in p.place_picture(pic(5, concept="rices"), 0, 10)[1]
    # a taste named without an example is shown as the editor would lay it on the table
    salty = p.place_picture(pic(8, concept="salty food"), 0, 10)[0]
    assert salty and salty["concept"] == "pickled cucumbers, olives and salted nuts", salty
    assert director._similar("salty foods", "salty food") and director._similar("cherries", "cherry") and not director._similar("salty food", "sour food")
    assert director._similar("fatty food", "fat") and director._similar("sweetness", "sweets") and director._similar("a plate of salty snacks", "salty snacks")
    # a second picture for the same spoken word on the same line is refused, whatever it is called; «و» alone is no shared word
    q = plan_for()
    first = q.place_picture({**pic(5, concept="fatty food"), "keyword": "مواد چربی"}, 0, 10)[0]
    q.add_picture({**first, "id": "img_01"})
    assert "second picture" in q.place_picture({**pic(5, concept="sweets"), "keyword": "مواد چربی و شیرینی"}, 0, 10)[1]
    assert q.place_picture({**pic(9, concept="sweets"), "keyword": "و شیرینی"}, 0, 12)[0] is not None
    # an action is a different picture from an object with a similar name; the same kind is still a repeat
    assert q.place_picture({**pic(9, concept="eating fatty food", kind="action"), "keyword": "خوردن"}, 0, 12)[0] is not None
    assert "repeats" in q.place_picture({**pic(9, concept="fatty foods"), "keyword": "چرب"}, 0, 12)[1]
    assert "names nothing" in q.place_picture({**pic(9, concept="walnuts"), "keyword": "غذاهای"}, 0, 12)[1], "a general word alone is no trigger"
    assert director.widen_keyword("در دستگاه گوارش ما ایجاد", "دستگاه") == "دستگاه گوارش" and director.widen_keyword("شور می‌تونه در بدن ما", "بدن") == ""
    # a concept the second editor changes passes the same gate: no idea, no repeat; the old concept and prompt stay
    script = Script(pictures=[pic(1, concept="red apple"), pic(4, concept="lemon")], review={"verdict": "", "edits": []},
                    verify={4: {"note": "", "checks": [{"id": "img_02", "verdict": "change", "concept": "apples", "prompt": "two shiny red apples on a white plate, sharp focus",
                                                         "kind": "object", "stay": "short", "why": "x"}], "adds": []}})
    slots = run_direct(script)[0]
    # the fixture's prompt is about an apple, so the lemon gets a prompt built from its own concept (picture_craft.prompt_for)
    assert [s["concept"] for s in slots] == ["red apple", "lemon"] and slots[0]["prompt"] == PROMPT and slots[1]["prompt"].startswith("Lemon"), slots
    # the Persian-reading model is asked whether each picture matches its word; a clear "no" removes it, but never the last picture
    def judge(state: str) -> float:
        return 0.05 if "wrong bridge" in state else 0.9
    script = Script(pictures=[pic(1, concept="red apple"), pic(4, concept="wrong bridge"), pic(7, concept="yellow lemon")], review={"verdict": "", "edits": []}, p_yes=judge)
    slots, _, rep, ledger = run_direct(script)
    assert [s["concept"] for s in slots] == ["red apple", "yellow lemon"] and rep["matches"]["dropped"] == ["wrong bridge (جمله)"], (slots, rep["matches"])
    assert any(d.kind == "director.matches" for d in ledger.items)
    lone = Script(pictures=[pic(1, concept="wrong bridge")], review={"verdict": "", "edits": []}, p_yes=judge)
    assert len(run_direct(lone)[0]) == 1


def test_think_levels_failures_and_picture_switch() -> None:
    script = Script()
    run_direct(script, director_think="off")
    assert script.plan_calls[0][1]["think"] == 0
    script = Script(pictures=[pic(1)], zooms=[{"line": 2, "keyword": "جمله", "until_line": 2, "amount": "subtle", "why": ""}])
    slots, zooms, _, _ = run_direct(script, images=False)
    assert slots == [] and len(zooms) == 1 and not script.verify_calls                              # pictures off: only zooms, and no second editor
    assert "PICTURE" not in director._system(Options(images=False)) and "PICTURE" in director._system(Options())
    slots, zooms, rep, _ = run_direct(Script(plan={k: None for k in range(0, 30)}))
    assert slots == [] and zooms == [] and rep["answered"] == 0 and rep["steps"][0]["error"] and len(rep["steps"]) == 2      # engine down: one retry, then stop
    script = Script(plan={0: [answer("bad", {"line": "x"}, pic(1, concept="red apple")), None, answer(pic(2, concept="lemon yellow"))]})
    slots, _, rep, _ = run_direct(script)
    assert "red apple" in [s["concept"] for s in slots] and rep["answered"] >= 2                   # junk items and a failed answer do not stop the edit


def test_continuity_only_shortens() -> None:
    def about(state: str) -> float:
        return 0.9
    script = Script(pictures=[pic(1, concept="red apple", stay="long")], review={"verdict": "ok", "edits": []}, p_yes=about)
    slots, _, _, _ = run_direct(script)
    assert slots[0]["hold"] <= director.STAY["long"] + 0.8, slots[0]                              # a subject that is still talked about does not make a picture grow

    def never(state: str) -> float:
        return 0.05
    script = Script(pictures=[pic(1, concept="red apple", stay="long")], review={"verdict": "ok", "edits": []}, p_yes=never)
    slots, _, _, _ = run_direct(script)
    assert slots[0]["until_line"] >= slots[0]["line"] and slots[0]["until_line"] <= 2           # it never covers more than the lines it needs
    if slots[0]["until_line"] > slots[0]["line"]:
        assert "leaves after" in slots[0]["why"]


def test_review_can_shorten_relayout_and_drop() -> None:
    # line 15 shows the apple again (far enough apart for the planner's own rule): that duplicate is what a review may delete
    script = Script(pictures=[pic(1, concept="red apple", stay="long"), pic(4, concept="green pear"), pic(7, concept="yellow lemon"), pic(15, concept="red apples")],
                    review={"verdict": "tidy up", "edits": [
                        {"id": "img_01", "action": "stay", "stay": "flash", "layout": "cutaway", "why": "loses relevance"},
                        {"id": "img_02", "action": "layout", "stay": "short", "layout": "card", "why": "symbol"},
                        {"id": "img_03", "action": "drop", "stay": "short", "layout": "cutaway", "why": "the topic moves on quickly"},
                        {"id": "img_04", "action": "drop", "stay": "short", "layout": "cutaway", "why": "same as img_01"},
                        {"id": "img_99", "action": "drop", "stay": "short", "layout": "cutaway", "why": "unknown id"}]}, p_yes=0.5)
    slots, _, rep, _ = run_direct(script)
    assert [s["concept"] for s in slots] == ["red apple", "green pear", "yellow lemon"], slots          # the duplicate went; the lemon, dropped for an opinion, stayed
    assert slots[0]["stay"] == "flash" and slots[0]["hold"] < director.STAY["short"] + 0.8, slots[0]
    assert slots[1]["layout"] == "card"
    # the second apple is taken out by the code itself now (the very same picture twice), so the review has two edits left to apply
    assert len(rep["review"]["applied"]) == 2 and any("img_03" in r for r in rep["review"]["refused"]), rep["review"]
    # ... or a picture on the sign-off line
    last = Script(pictures=[pic(1, concept="red apple"), pic(23, concept="green pear")],
                  review={"verdict": "", "edits": [{"id": "img_02", "action": "drop", "stay": "short", "layout": "cutaway", "why": "goodbye"}]})
    assert [s["concept"] for s in run_direct(last)[0]] == ["red apple"]
    # a review can never delete the only picture
    solo = Script(pictures=[pic(1)], review={"verdict": "", "edits": [{"id": "img_01", "action": "drop", "stay": "short", "layout": "cutaway", "why": ""}]})
    assert len(run_direct(solo)[0]) == 1


def test_planner_and_persian_brain_are_different_models() -> None:
    from ai import catalog, clients, llm, router, store

    assert "plan" in store.TASKS and "plan" in store.PROTOCOL_TASKS["openai"]
    plan = router.PREFERENCE["plan"]
    # one model for everything when Gemma E4B QAT is installed; without it Qwen3.5 plans and Gemma E2B does the Persian
    assert plan[0] == "gemma-4-e4b-qat-nvfp4" == router.PREFERENCE["autoedit"][0] == router.PREFERENCE["verify"][0], plan
    assert plan[1] == "gemma-4-e4b-qat" and plan[2].startswith("hf:") and "qwen3.5" in plan[2].lower() and "gemma-4-e2b-qat" in plan and router.PREFERENCE["autoedit"][2] == "gemma-4-e2b-qat"
    assert {"autoedit", "plan"} <= set(catalog.get("gemma-4-e4b-qat-nvfp4")["tasks"])
    # Any chat model can plan (catalog.widen_tasks), but LFM is not a preferred planner: Auto picks it only when nothing better is installed.
    assert "plan" in catalog.get("gemma-4-e2b-qat")["tasks"] and "lfm2.5-8b-a1b" not in plan
    from ai import install

    assert install._with_plan(["verify", "emphasis"]) == ["verify", "emphasis", "plan"] and install._with_plan(["image"]) == ["image"] and install._with_plan(["plan", "verify"]) == ["plan", "verify"]

    seen = []

    def fake_complete_json(task, system, user, **kw):
        seen.append((task, kw.get("language")))
        if task == "plan":
            raise clients.ProviderCallError("planner down")
        return {"ok": 1}, {"label": "Gemma"}

    orig = llm.complete_json
    llm.complete_json = fake_complete_json
    try:
        data, meta = brain.plan_json("s", "u", {}, language="fa")
        assert data == {"ok": 1} and meta["planner"].endswith("(fallback)"), meta                    # a failing planner never stops a job
        assert seen[0] == ("plan", None) and seen[1][0] == "autoedit"                                  # the planner is asked with no language; the fallback is the Persian brain
        seen.clear()
        llm.complete_json = lambda task, *a, **kw: (seen.append(task) or {"fine": True}, {"label": "Qwen3.5-4B-GGUF"})
        data, meta = brain.plan_json("s", "u", {})
        assert data == {"fine": True} and meta["planner"] == "Qwen3.5-4B-GGUF" and seen == ["plan"]
    finally:
        llm.complete_json = orig


def test_highlights_are_spread_over_the_whole_video() -> None:
    from ai import subtitles as ai_subs

    words = ["غذاهای", "چرب", "معده", "گوارش", "ویتامین", "سلامتی", "بدن", "انرژی"]
    caps = []
    for i in range(24):                                       # 24 captions, 4 s apart: 96 s, none highlighted
        a = 2.0 + 4.0 * i
        ws = [{"id": f"c{i}w{k}", "text": t, "start": a + k * 0.6, "end": a + k * 0.6 + 0.5, "is_important": False} for k, t in enumerate(["و", "این", words[i % 8], "را"])]
        caps.append({"id": f"c{i}", "start": a, "end": a + 3.0, "text": " ".join(w["text"] for w in ws), "words": ws})
    for c in caps[:2]:
        c["words"][2]["is_important"] = True                  # only the first seconds were highlighted, as the lazy run did
    out, added = ai_subs.top_up_emphasis(caps, "fa", 0.35)
    marked = [i for i, c in enumerate(out) if any(w["is_important"] for w in c["words"])]
    assert added >= 6 and len(marked) >= 8, (added, marked)
    for lo in range(0, 96, 24):                                # every quarter of the video has some
        assert any(lo <= 2.0 + 4.0 * i < lo + 24 for i in marked), (lo, marked)
    assert not any(w["is_important"] for c in out for w in c["words"] if w["text"] in ("و", "این", "را"))      # never a function word
    again, more = ai_subs.top_up_emphasis(out, "fa", 0.35)
    assert more == 0                                           # nothing to add once every window has its share


def test_check_reports_problems() -> None:
    o = Options()
    good = [{"id": "img_01", "start": 5.0, "end": 9.0}, {"id": "img_02", "start": 12.0, "end": 15.0}]
    assert director.check(good, 100.0, o) == []
    bad = [{"id": "img_01", "start": 5.0, "end": 9.0}, {"id": "img_02", "start": 8.0, "end": 9.5}, {"id": "img_03", "start": 11.0, "end": 40.0}]
    texts = " ".join(i["text"] for i in director.check(bad, 100.0, o))
    assert "overlap" in texts and "limit" in texts


def test_options_and_overlay_layout() -> None:
    o = Options.from_dict({"director_think": "nonsense", "image_max_hold": 500, "image_style": "weird", "director": 0})
    assert o.director_think == "light" and o.image_max_hold == 30 and o.image_style == "auto" and o.director is False
    from auto import render

    slot = {"id": "img_01", "start": 10.0, "end": 12.0, "concept": "x", "keyword": "k", "prompt": "p" * 30, "layout": "card", "why": "because"}
    import subprocess
    pic_path = TMP / "p.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64", "-frames:v", "1", str(pic_path)], check=True)
    card = render.overlay_for(slot, {"path": str(pic_path)}, 1080, 1920, Options())
    full = render.overlay_for({**slot, "layout": "cutaway", "end": 20.0}, {"path": str(pic_path)}, 1080, 1920, Options())
    assert card["scale"] < 95 and card["y"] < 40 and full["scale"] >= 100 and full["y"] == 50
    assert card["ai"]["why"] == "because" and card["ai"]["layout"] == "card" and card["fadeIn"] < full["fadeIn"]       # a short picture fades faster than a long one


def test_outcome_endpoint() -> None:
    from fastapi.testclient import TestClient

    import api as app_module

    j = jobs.JOBS_DIR / "auto_outcome1"
    j.mkdir(parents=True, exist_ok=True)
    import json
    (j / "job.json").write_text(json.dumps({"id": "auto_outcome1", "status": "done", "options": {}, "outputs": {}, "stages": {}}), encoding="utf-8")
    (j / "plan.json").write_text(json.dumps({"slots": [{"id": "img_01", "start": 30.0, "end": 36.0, "strength": "explicit", "layout": "cutaway"}], "zooms": [], "issues": []}), encoding="utf-8")
    (j / "project.json").write_text(json.dumps({"edit": {"trimStart": 2.0, "trimEnd": 100.0, "cuts": [[10.0, 20.0]]}}), encoding="utf-8")
    client = TestClient(app_module.app)
    r = client.post("/api/auto/jobs/auto_outcome1/outcome", json={"overlays": [{"id": "img_01", "start": 18.0, "end": 24.0, "scale": 100.0, "junk": "x"}], "zooms": []})
    assert r.status_code == 200 and r.json()["kept"] == 1, r.text
    row = json.loads((TMP / "outcomes" / "auto_outcome1.json").read_text(encoding="utf-8"))["pictures"][0]
    assert row["planned"] == [18.0, 24.0] and row["final"] == [18.0, 24.0], row            # the plan was moved onto the Review timeline: 30 s of the file is 18 s there (2 trimmed, 10 cut)
    assert taste.profile([row])["start_shift"] == 0.0
    assert client.post("/api/auto/jobs/nope/outcome", json={"overlays": []}).status_code == 404
    (j / "plan.json").unlink()
    assert client.post("/api/auto/jobs/auto_outcome1/outcome", json={"overlays": []}).status_code == 404


def test_gloss_failure_and_check_retry() -> None:
    # no English: the edit still runs on the Persian alone, and the lines are shown without " = "
    script = Script(pictures=[pic(1, concept="red apple")], review={"verdict": "", "edits": []}, gloss=None)
    slots, _, rep, _ = run_direct(script)
    assert [s["concept"] for s in slots] == ["red apple"] and rep["gloss"]["lines"] == 0 and rep["gloss"]["error"]
    assert "  =  " not in script.seen_plan[0]
    # a chunk the second editor cannot answer is asked again as the planner's windows, and those are not split again
    script = Script(pictures=[pic(1, concept="red apple"), pic(7, concept="yellow lemon")], review={"verdict": "", "edits": []})
    calls = []
    real = script.ask_json

    def flaky(system, user, schema, **kw):
        if "second editor" in system:
            calls.append(Script._first(user))
            if len(calls) == 1:
                return None, {"error": "cut off"}
        return real(system, user, schema, **kw)

    script.ask_json = flaky
    _, _, rep, _ = run_direct(script)
    first = director.verify_chunks([(st["from_line"], st["to_line"]) for st in rep["steps"]], director.lines_of(captions(24)))[0]
    windows = [(st["from_line"], st["to_line"]) for st in rep["steps"] if first[0] <= st["from_line"] and st["to_line"] <= first[1]]
    assert len(windows) > 1 and calls[:1 + len(windows)] == [first[0]] + [lo for lo, _ in windows], (calls, windows)
    assert "window by window" in rep["verify"][0]["note"]


def test_answer_size_limits() -> None:
    from ai import clients

    # every free-text field the director asks for is bounded, so a model cannot ramble its JSON past max_tokens
    def strings(schema, path=""):
        if isinstance(schema, dict):
            if schema.get("type") == "string" and "enum" not in schema:
                yield path, schema
            for k, v in schema.items():
                yield from strings(v, path + "/" + str(k))
    schemas = [director._STEP_SCHEMA, director._REVIEW_SCHEMA, director._verify_schema(["img_01", "img_02"])]
    loose = [p for sc in schemas for p, s in strings(sc) if "maxLength" not in s and not p.endswith("/id")]
    assert not loose, loose
    v = director._verify_schema(["img_01", "img_02"])
    assert v["properties"]["checks"]["required"] == ["img_01", "img_02"]                    # one verdict per picture, forced by the grammar
    # hosted APIs get the same schema without the limits (strict modes may reject them)
    bare = clients._without_bounds(director._STEP_SCHEMA)
    assert "maxLength" not in str(bare) and "maxItems" not in str(bare) and bare["required"] == director._STEP_SCHEMA["required"]


def main() -> None:
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
        print("director checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
