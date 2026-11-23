"""Checks for what Auto Edit learned to do after the first version: second takes, the second opinion on doubtful cuts, the
memory of the user (profile.py), sound effects, the stage cache, the job queue, the publishing kit's rules, and pictures that
arrive early, late or crossed out.

No model, no GPU and no real video: words, projects and model answers are made up.

Run: python3 backend/test_learning.py
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auto import api as auto_api, assets, cutcheck, director, jobs, kit, profile, sfx, stagecache  # noqa: E402
from auto.options import Options  # noqa: E402
from manual import tidy  # noqa: E402


def words(text: str, gap_after: dict | None = None, t0: float = 0.0) -> list:
    """Words 0.4 s long, 0.1 s apart; `gap_after[k]` adds a silence after word k."""
    out, t = [], t0
    for k, w in enumerate(text.split()):
        out.append({"id": f"w{k}", "text": w, "start": round(t, 2), "end": round(t + 0.4, 2)})
        t += 0.5 + (gap_after or {}).get(k, 0.0)
    return out


# ───────────────────────── second takes ─────────────────────────
def test_a_sentence_said_twice_is_one_cut_that_keeps_the_last_take() -> None:
    ws = words("سلام دوستان. لباس مشکی بسته به محیط میتونه ارتعاش رو تغییر بده. لباس مشکی بسته به محیط و آدم‌ها میتونه ارتعاش تو رو تغییر بده. خب بریم.")
    found = tidy.find_retakes(ws)
    assert len(found) == 1 and found[0]["kind"] == "retake" and found[0]["confidence"] == "high" and not found[0]["lost"]
    assert found[0]["removed"].startswith("لباس مشکی") and found[0]["kept"].startswith("لباس مشکی")
    assert found[0]["start"] < ws[2]["start"] + 0.01 and abs(found[0]["end"] - (ws[12]["start"] - 0.04)) < 0.02      # up to where the second take starts
    assert found[0]["ids"] == [w["id"] for w in ws[2:12]]


def test_sentences_that_only_look_alike_are_never_sure() -> None:
    for text in ("اول باید دکمه رو بزنید و صبر کنید. اول باید دکمه رو بزنید و بعد فایل رو باز کنید.",
                 "غذاهای شور در بدن ما گرم کننده هستن. غذاهای شیرین در بدن ما سرد کننده هستن."):
        found = tidy.find_retakes(words(text))
        assert all(f["confidence"] == "medium" and f["lost"] for f in found), found       # the first one says something the second does not
    assert tidy.find_retakes(words("امروز درباره نمک حرف می‌زنیم. فردا درباره شکر صحبت خواهیم کرد.")) == []
    assert tidy.find_retakes(words("بله. بله درسته.")) == []                              # too short to be a take


def test_a_take_broken_off_keeps_the_word_the_second_take_started_with() -> None:
    ws = words("می‌دونستی ما هممون توسط... می‌دونستی ما هممون توسط ماتریکس اداره می‌شیم؟", gap_after={4: 0.8})
    found = tidy.find_retakes(ws)
    assert len(found) == 1 and found[0]["kept"].startswith("می‌دونستی ما هممون"), found


def test_three_takes_become_one_cut() -> None:
    ws = words("زندگی هر چقدر سخت باشی من سخترم. زندگی هر چقدر سخت باشی من از تو سخترم. زندگی هر چقدر سخت باشی من از تو سرسخترم.")
    found = tidy.find_retakes(ws)
    assert len(found) == 1 and found[0]["kept"].endswith("سرسخترم.") and found[0]["removed"].count("زندگی") == 2


def test_the_second_opinion_settles_doubtful_cuts(monkey=None) -> None:
    import numpy as np

    asked = []

    class Yes:
        def __init__(self, p): self.p = p
        def p_yes(self): return self.p

    def fake(kind, subject, state, question, **kw):
        asked.append(kind)
        if kind == "cut.filler":
            return Yes(0.8 if kw.get("note", "").startswith("1.00") else 0.05)
        return Yes(0.95 if "الف" in state else 0.02)

    real = cutcheck.brain.yes_no
    cutcheck.brain.yes_no = fake
    try:
        items = [
            {"kind": "filler", "confidence": "medium", "start": 1.0, "end": 1.4},
            {"kind": "stretch", "confidence": "medium", "start": 5.0, "end": 5.4},
            {"kind": "pause", "confidence": "high", "start": 7.0, "end": 8.0},
            {"kind": "retake", "confidence": "medium", "start": 9.0, "end": 12.0, "removed": "الف ب ج", "kept": "الف ب ج د", "lost": []},
            {"kind": "retake", "confidence": "high", "start": 13.0, "end": 15.0, "removed": "چیز دیگر", "kept": "حرف دیگر", "lost": []},
            {"kind": "retake", "confidence": "medium", "start": 16.0, "end": 18.0, "removed": "الف صبر", "kept": "الف", "lost": ["صبر"]},
        ]
        out, counts = cutcheck.settle(items, np.zeros(16000 * 20, dtype=np.float32))
    finally:
        cutcheck.brain.yes_no = real
    assert [i["confidence"] for i in out] == ["high", "medium", "high", "high", "medium", "medium"]
    assert counts == {"asked": 4, "fillers_confirmed": 1, "retakes_confirmed": 1, "retakes_vetoed": 1}
    assert "judged" not in out[5]                       # a take that loses words is never even asked about


# ───────────────────────── the memory ─────────────────────────
def project(pictures=(), cuts=(), marks=(), tracks=(), trim=(1.0, 60.0), preset=None, caption_words="یک دو سه چهار پنج شش") -> dict:
    ws = [{"id": f"w{k}", "text": t, "start": 2.0 + k, "end": 2.6 + k, "is_important": f"w{k}" in marks} for k, t in enumerate(caption_words.split())]
    return {"video": "/x/lesson_clean.mp4", "captions": [{"id": "c0", "start": 2.0, "end": 8.0, "text": caption_words, "words": ws}],
            "overlays": [{"id": i, "start": s, "end": e, "scale": 100, "kind": "image", "ai": {"concept": c, "kind": k, "timing": t, "prompt": "p"}} for i, s, e, c, k, t in pictures],
            "tracks": list(tracks), "edit": {"trimStart": trim[0], "trimEnd": trim[1], "cuts": [list(c) for c in cuts], "zooms": [{"start": 10.0, "end": 12.0}, {"start": 30.0, "end": 32.0}]},
            "preset": preset or {"id": "p1", "font_size": 78}}


def test_the_diff_says_exactly_what_the_user_changed() -> None:
    auto = project(pictures=[("img_01", 10.0, 12.0, "salt", "object", "on"), ("img_02", 20.0, 22.0, "balance", "object", "on"), ("img_03", 30.0, 32.0, "eating", "action", "early")],
                   cuts=[(4.0, 5.0), (40.0, 41.0)], marks=("w1", "w3"), tracks=[{"id": "music_auto", "volume": 0.1, "style": "calm_ambient"}, {"id": "sfx_auto", "volume": 0.5}])
    final = project(pictures=[("img_01", 9.5, 12.5, "salt", "object", "on"), ("img_03", 30.0, 32.0, "eating", "action", "early"), ("mine", 50.0, 52.0, "", "", "")],
                    cuts=[(40.0, 41.0), (45.0, 45.6)], marks=("w1", "w4"), tracks=[{"id": "music_auto", "volume": 0.05}, {"id": "sfx_auto", "volume": 0.5, "muted": True}],
                    trim=(1.4, 60.0), preset={"id": "p1", "font_size": 92})
    final["overlays"][2].pop("ai")
    final["captions"][0]["words"][0]["text"] = "یکم"
    d = profile.diff(auto, final, [{"kind": "pause", "start": 4.0, "end": 5.0}, {"kind": "filler", "start": 40.0, "end": 41.0}])
    assert d["pictures"]["deleted"] == ["balance"] and d["pictures"]["kept"] == 2 and d["pictures"]["added_by_hand"] == 1
    assert d["pictures"]["moved"] == [{"concept": "salt", "shift": -0.5, "hold_ratio": 1.5}]
    assert d["cuts"]["restored"] == {"pause": 1} and d["cuts"]["made"] == {"pause": 1, "filler": 1} and d["cuts"]["added"] == 1 and d["cuts"]["added_in_silence"] == 1
    assert d["emphasis"]["removed"] == ["چهار"] and d["emphasis"]["added"] == ["پنج"] and d["words"]["rewritten"] == 1
    assert d["music"] == {"kept": True, "volume_before": 0.1, "volume_after": 0.05, "style": "calm_ambient"} and d["sfx"]["kept"] is False
    assert d["trim"] == {"start": 0.4, "end": 0.0} and d["style"] == {"font_size": [78, 92]} and d["zooms"] == {"made": 2, "kept": 2, "added": 0}


def test_preferences_move_slowly_and_only_with_evidence() -> None:
    assert profile.tighten_prefs([]) == {"min_gap": 0.6, "keep": 0.22, "avoid": [], "evidence": {"pauses": 0, "restored": {}, "added_in_silence": 0}}
    loose = profile.tighten_prefs([{"cuts": {"made": {"pause": 20, "filler": 8}, "restored": {"pause": 9, "filler": 5}}}])
    assert loose["min_gap"] > 0.7 and loose["keep"] > 0.27 and loose["avoid"] == ["filler"]          # they keep putting pauses and thinking sounds back
    tight = profile.tighten_prefs([{"cuts": {"made": {"pause": 20}, "restored": {}, "added_in_silence": 9}}])
    assert tight["min_gap"] < 0.55 and tight["keep"] < 0.2
    one = profile.tighten_prefs([{"cuts": {"made": {"pause": 20}, "restored": {"pause": 1}}}])
    assert abs(one["min_gap"] - 0.6) < 0.03                                                          # one restored pause is not a taste

    rows = lambda kind, timing, kept, n, shift=0.0: [{"concept": f"{kind}{k}", "kind": kind, "timing": timing, "kept": kept, "shift": shift} for k in range(n)]  # noqa: E731
    pp = profile.picture_prefs([{"pictures": {"rows": rows("object", "on", True, 8, -0.4) + rows("negation", "on", False, 9), "deleted": ["balance", "x"], "added_by_hand": 0}},
                                {"pictures": {"rows": rows("object", "late", True, 4, 0.5), "deleted": ["Balance"], "added_by_hand": 0}}])
    assert pp["by_kind"]["negation"]["keep"] < 0.3 and pp["by_kind"]["object"]["keep"] > 0.9
    assert pp["by_timing"]["on"]["shift"] < -0.2 and pp["by_timing"]["late"]["shift"] > 0.2 and pp["avoid"] == ["balance"]
    assert profile.picture_prefs([])["density"] == 1.0 and pp["density"] < 1.0

    assert profile.emphasis_density(0.35, []) == 0.35
    assert profile.emphasis_density(0.35, [{"emphasis": {"made": 30, "removed": ["a"] * 20, "added": []}}]) < 0.25
    assert profile.emphasis_density(0.35, [{"emphasis": {"made": 10, "removed": [], "added": ["a"] * 12}}]) > 0.45
    quiet = profile.music_prefs(0.1, [{"music": {"kept": True, "volume_before": 0.1, "volume_after": 0.04, "style": "lofi"}}] * 6)
    assert 0.04 < quiet["volume"] < 0.08 and quiet["liked"] == ["lofi"]
    assert profile.sfx_prefs(0.5, [{"sfx": {"kept": False, "volume_before": 0.5, "volume_after": 0.5}}] * 4)["off"] is True
    assert profile.sfx_prefs(0.5, [{"sfx": {"kept": False, "volume_before": 0.5, "volume_after": 0.5}}])["off"] is False
    assert profile.style_prefs("p1", [{"preset_id": "p1", "style": {"font_size": [78, 92]}}]) == {}                        # once is not a habit
    assert profile.style_prefs("p1", [{"preset_id": "p1", "style": {"font_size": [78, 92]}}, {"preset_id": "p1", "style": {"font_size": [78, 96]}},
                                      {"preset_id": "other", "style": {"font_size": [78, 40]}}]) == {"font_size": 94.0}
    assert profile.trim_prefs([{"trim": {"start": 0.4, "end": 0.0}}] * 8)["start"] > 0.2 and profile.trim_prefs([{"trim": {"start": 9.0, "end": 0}}] * 8)["start"] == 0.0


def test_the_memory_file_keeps_videos_reviews_accounts_and_lessons() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        profile.configure(Path(tmp) / "profile.json")
        try:
            caps = [{"id": "c0", "start": 0.0, "end": 30.0, "text": "", "words": words("سلام دوستان عزیز. امروز درباره نمک و فشار خون صحبت می‌کنیم. نمک زیاد فشار خون رو بالا می‌بره. نمک کم بخورید. " * 3)}]
            report = {"options": {"sfx": True}, "transcript": {"topic": "salt and blood pressure"}, "tighten": {"fillers": 3, "hiccups": 1, "retakes": 1, "dead_air": 9, "seconds": 12.0,
                      "items": [{"kind": "pause", "start": 4.0, "end": 5.0}]}, "slots": [{"id": "img_01", "concept": "salt", "kind": "object", "timing": "on", "hold": 2.0}]}
            auto = project(pictures=[("img_01", 10.0, 12.0, "salt", "object", "on")], cuts=[(4.0, 5.0)], marks=("w1",))
            e = profile.observe("auto_1", "/x/lesson.mp4", caps, report, auto)
            assert e["speech"]["wpm"] > 60 and "نمک" in e["speech"]["top_words"] and e["speech"]["opening"].startswith("سلام") and e["auto"]["cuts"]["retakes"] == 1
            assert profile.pending() == ["auto_1"]

            answers = []

            def model(system, user, schema):
                answers.append(user)
                return {"summary": "A lesson about salt. One picture was deleted.", "lessons": ["Do not picture salt."]}

            assert profile.summarise("auto_1", model)["lessons"] == [] and profile.pending() == []         # not reviewed yet: an account, no lessons
            assert "has not reviewed" in answers[-1]
            profile.review("auto_1", auto, project(cuts=[(4.0, 5.0)], marks=("w1",)), report["tighten"]["items"])
            assert profile.pending() == ["auto_1"]                                                         # a review asks for a new account
            got = profile.summarise("auto_1", model)
            assert got["lessons"] == ["Do not picture salt."] and "deleted: salt" in answers[-1] and profile.lessons() == ["Do not picture salt."]
            assert "Lessons from their earlier reviews" in profile.describe("director")
            assert profile.set_lesson("Do not picture salt.", False) and profile.lessons() == []
            profile.observe("auto_1", "/x/lesson.mp4", caps, report, auto)                                 # rendered again: the review is kept
            assert profile.entries()[0]["review"]["pictures"]["deleted"] == ["salt"]
            ran = []
            assert profile.idle_tick(lambda: True, lambda fn: ran.append(1)) == 0 and not ran               # busy: nothing is started
            over = profile.overview()
            assert over["videos"] == 1 and over["reviewed"] == 1 and over["journal"][0]["deleted"] == ["salt"]
            profile.forget()
            assert profile.entries() == []
        finally:
            profile.configure(None)


def test_the_presenters_own_words_are_found_across_videos() -> None:
    mk = lambda top: {"speech": {"words": 200, "wpm": 150, "sentence_words": 9, "sentence_pause": 0.6, "phrase_pause": 0.2, "top_words": top, "opening": "سلام", "closing": "خدانگهدار"}, "topic": "t"}  # noqa: E731
    sp = profile.speech([mk({"ارتعاش": 6, "لباس": 3, "امروز": 2}), mk({"ارتعاش": 4, "انرژی": 5}), mk({"ارتعاش": 2, "لباس": 2})])
    assert sp["videos"] == 3 and sp["wpm"] == 150 and sp["words"][:2] == ["ارتعاش", "لباس"] and "انرژی" in sp["words"] and "امروز" not in sp["words"]
    assert profile.speech([])["videos"] == 0


def test_the_studio_timeline_goes_back_to_source_seconds() -> None:
    final = {"edit": {"clips": [{"kind": "video", "start": 0.0, "srcIn": 1.0, "srcOut": 4.0, "speed": 1}, {"kind": "video", "start": 3.0, "srcIn": 5.0, "srcOut": 20.0, "speed": 1},
                                {"kind": "video", "track": 1, "start": 0, "srcIn": 0, "srcOut": 99}], "zooms": [{"start": 4.0, "end": 6.0}]},
             "overlays": [{"id": "img_01", "start": 5.0, "end": 7.0}], "captions": [{"id": "c0", "start": 0.5, "end": 3.5, "words": [{"id": "w0", "start": 0.5, "end": 0.9}]}]}
    out = auto_api._same_clock({"video": "v"}, final)
    assert out["edit"]["trimStart"] == 1.0 and out["edit"]["trimEnd"] == 20.0 and out["edit"]["cuts"] == [[4.0, 5.0]]
    assert out["overlays"][0]["start"] == 7.0 and out["overlays"][0]["end"] == 9.0 and out["edit"]["zooms"][0]["start"] == 6.0
    assert out["captions"][0]["words"][0]["start"] == 1.5 and out["captions"][0]["end"] == 5.5


# ───────────────────────── sound effects ─────────────────────────
def test_effects_underline_the_edit_without_ticking_along() -> None:
    events = sfx.plan([{"start": 5.0}, {"start": 12.0}, {"start": 0.4}], [2.0, 3.0, 5.2, 8.0, 9.0, 14.9, 19.6], [6.1], 20.0)
    kinds = [(e["kind"], e["t"]) for e in events]
    assert ("whoosh", 4.84) in kinds and ("whoosh", 11.84) in kinds and ("thud", 6.1) in kinds
    assert [t for k, t in kinds if k == "pop"] == [2.0, 8.0, 14.9]            # 3.0 and 9.0 are too soon after a pop, 5.2 is on a whoosh, 19.6 is in the last second
    assert not any(t < 1.0 for _, t in kinds)                                   # the picture at 0.4 s gets none: the hook is the presenter's
    with tempfile.TemporaryDirectory() as tmp:
        import soundfile as sf

        rep = sfx.build(events, 20.0, Path(tmp) / "sfx.wav")
        audio, rate = sf.read(str(Path(tmp) / "sfx.wav"))
        assert rep["count"] == len(events) and rate == 48000 and abs(len(audio) / rate - 20.5) < 0.01 and 0.1 < abs(audio).max() <= 0.96
        assert abs(audio[int(0.2 * rate): int(0.9 * rate)]).max() == 0.0 and abs(audio[int(4.9 * rate): int(5.2 * rate)]).max() > 0.1
        project_ = {"edit": {"trimStart": 1.0, "trimEnd": 21.0}, "captions": [{"words": [{"start": 9.0, "is_important": True}]}]}
        track, rep = sfx.make_track(project_, [{"start": 6.0, "stamp_at": 7.0}], 30.0, Path(tmp) / "t.wav", 0.4, lambda t: t - 1.0, lambda p: "url")
        assert track["id"] == "sfx_auto" and track["start"] == 1.0 and track["volume"] == 0.4 and rep["kinds"] == {"whoosh": 1, "thud": 1, "pop": 1}
        assert sfx.make_track({"edit": {"trimStart": 0, "trimEnd": 10}, "captions": []}, [], 10.0, Path(tmp) / "n.wav", 0.4, lambda t: t, lambda p: "")[0] is None


# ───────────────────────── the stage cache ─────────────────────────
def test_a_stage_is_reused_only_when_everything_it_depends_on_is_the_same() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        stagecache.configure(Path(tmp) / "stages")
        try:
            src = Path(tmp) / "clean.wav"
            src.write_bytes(b"sound")
            k = stagecache.key("audio", "file|1|2", "ai", -16.0)
            assert k != stagecache.key("audio", "file|1|2", "ai", -14.0) and k == stagecache.key("audio", "file|1|2", "ai", -16.0)
            assert stagecache.load(k) is None
            assert stagecache.save(k, {"engine": "x"}, {"clean.wav": src}) and stagecache.load(k) == {"engine": "x"}
            back = Path(tmp) / "job" / "clean.wav"
            assert stagecache.fetch(k, "clean.wav", back) and back.read_bytes() == b"sound" and not stagecache.fetch(k, "other", back)
            assert not stagecache.save("bad", {"x": object()}) and not stagecache.save("bad2", {}, {"gone": Path(tmp) / "nope"})
            assert stagecache.prune(max_gb=0.0)["entries"] == 0 and stagecache.load(k) is None

            from auto import pipeline

            report: dict = {}
            made = []
            stages = pipeline.Stages(report, fresh=False)
            run = lambda: made.append(1) or {"v": len(made)}  # noqa: E731
            assert stages.do("x", [1], run)[0] == {"v": 1} and stages.do("x", [1], run)[0] == {"v": 1} and report["cache"]["x"] == "reused"
            assert stages.do("x", [2], run)[0] == {"v": 2} and report["cache"]["x"] == "made"
            assert pipeline.Stages({}, fresh=True).do("x", [1], run)[0] == {"v": 3}                 # "start from scratch" never reads
        finally:
            stagecache.configure(None)


# ───────────────────────── the queue ─────────────────────────
def test_jobs_wait_in_line_and_run_in_order() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        old = jobs.JOBS_DIR
        jobs.JOBS_DIR = Path(tmp)
        try:
            ran, gate = [], threading.Event()

            def work(j):
                ran.append(j.id)
                gate.wait(5)

            a, b, c = (jobs.create(f"/x/{n}.mp4", {}) for n in "abc")
            places = [jobs.enqueue(j, work) for j in (a, b, c)]
            assert places == [0, 1, 2] and jobs.line() == [a.id, b.id, c.id]
            time.sleep(0.2)
            assert ran == [a.id] and jobs.running() == a.id and jobs.position(c.id) == 2
            jobs.delete(c.id)                                         # a waiting job can be taken out of the line
            gate.set()
            for _ in range(50):
                if not jobs.line():
                    break
                time.sleep(0.1)
            assert ran == [a.id, b.id] and jobs.load(a.id)["status"] == "done" and jobs.load(b.id)["status"] == "done" and jobs.line() == []
        finally:
            jobs.JOBS_DIR = old


# ───────────────────────── pictures: early, late, crossed out ─────────────────────────
def lines(*rows) -> list:
    """`rows` are (start, "word word ...") with words 0.5 s apart."""
    caps = []
    for k, (t, text) in enumerate(rows):
        ws = [{"text": w, "start": t + 0.5 * i, "end": t + 0.5 * i + 0.4} for i, w in enumerate(text.split())]
        caps.append({"id": f"c{k}", "start": t, "end": ws[-1]["end"], "text": text, "words": ws})
    return director.lines_of(caps)


def raw(line, keyword, concept, **kw):
    return {"line": line, "keyword": keyword, "concept": concept, "prompt": f"{concept}, centred, sharp focus, plain light background", "kind": "object",
            "stay": "short", "layout": "cutaway", "strength": "explicit", "why": "", **kw}


def test_a_picture_arrives_before_with_or_after_its_word() -> None:
    L = lines((0.0, "سلام دوستان عزیز من"), (4.0, "امروز درباره لیمو صحبت می‌کنیم"), (12.0, "و این باعث سردرد میشه"), (20.0, "وقتی آب گرم می‌نوشید بدن"), (28.0, "خداحافظ شما"))
    plan = director.Plan(L, 34.0, Options(), {"n": 0})
    on, _ = plan.place_picture(raw(1, "لیمو", "lemon", timing="on"), 0, 4)
    assert abs(on["start"] - (5.0 - director.LEAD)) < 0.01 and on["timing"] == "on" and on["sense"] == "shown"
    plan.add_picture(on)
    late, _ = plan.place_picture(raw(2, "سردرد", "headache", timing="late"), 0, 4)
    assert abs(late["start"] - (13.5 + 0.4 + director.LATE_AFTER)) < 0.01                 # after the word has been said
    plan.add_picture(late)
    early, _ = plan.place_picture(raw(3, "گرم", "warm water", kind="action", timing="early"), 0, 4)
    assert abs(early["start"] - (21.0 - director.EARLY_LEAD)) < 0.01                      # the eye is on it before the word comes

    learned = director.Plan(L, 34.0, Options(), {"n": 0}, prefs={"by_timing": {"on": {"n": 5, "shift": -0.3}}})
    moved, _ = learned.place_picture(raw(1, "لیمو", "lemon", timing="on"), 0, 4)
    assert abs(moved["start"] - (5.0 - director.LEAD - 0.3)) < 0.01                       # this user moves such pictures earlier


def test_what_must_not_be_done_is_shown_crossed_out_when_the_not_is_said() -> None:
    L = lines((0.0, "سلام دوستان عزیز من"), (4.0, "لطفا نمک زیاد توی غذا نخورید"), (12.0, "بدون شکر هم خوبه"), (20.0, "خداحافظ"))
    plan = director.Plan(L, 26.0, Options(), {"n": 0})
    slot, _ = plan.place_picture(raw(1, "نمک", "salt", sense="negated", timing="early", stay="long"), 0, 3)
    assert slot["sense"] == "negated" and slot["timing"] == "on"                           # a refusal is never shown early
    assert slot["stamp_at"] == 6.5 and slot["start"] < slot["stamp_at"] < slot["end"]      # the cross lands on «نخورید»
    assert director.negator_time(L, 2, 12.0, 2) == 12.0 and director.negator_time(L, 0, 0.0, 0) is None
    # The reader's mark outranks a planner that missed the "not".
    L[1].mention = {"keyword": "نمک", "subject": "salt", "kind": "object", "sense": "negated", "timing": "on"}
    assert "<- «نمک» salt (object, negated, on)" in L[1].shown()
    again, _ = director.Plan(L, 26.0, Options(), {"n": 0}).place_picture(raw(1, "نمک", "salt", sense="shown"), 0, 3)
    assert again["sense"] == "negated"
    # ... and a crossed-out salt after a plain salt is a different picture, not a repeat.
    both = director.Plan(lines((0.0, "سلام دوستان عزیز من"), (4.0, "نمک خوبه"), (12.0, "ولی نمک زیاد نخورید"), (20.0, "خداحافظ")), 26.0, Options(), {"n": 0})
    first, _ = both.place_picture(raw(1, "نمک", "salt"), 0, 3)
    both.add_picture(first)
    second, why = both.place_picture(raw(2, "نمک", "salt", sense="negated"), 0, 3)
    assert second is not None, why
    assert both.place_picture(raw(2, "نمک", "salt"), 0, 3)[0] is None


def test_timing_follows_the_sentence_not_the_models_habit() -> None:
    L = lines((0.0, "اول از همه لیمو ترش"), (4.0, "می‌دونید چی معده رو خراب می‌کنه؟"), (9.0, "نوشابه گازدار"), (12.0, "کم خوابی باعث سردرد میشه"), (16.0, "وقتی سیب رو می‌خورید"))
    assert director.settle_timing(L, 0, "لیمو", "object", "on") == "early"            # a list is being opened
    assert director.settle_timing(L, 2, "نوشابه", "object", "early") == "late"        # the answer to the question before it
    assert director.settle_timing(L, 3, "سردرد", "object", "on") == "late"            # a result
    assert director.settle_timing(L, 4, "سیب", "object", "early") == "on"             # the model's habit alone is not a reason
    assert director.settle_timing(L, 4, "سیب", "action", "early") == "early"          # ... but an action may be shown as its object is named
    assert director.settle_timing(L, 1, "معده", "object", "late") == "on"
    carried = lines((0.0, "کم خوابی باعث سردرد و"), (4.0, "خستگی می‌شه"))
    assert director.settle_timing(carried, 1, "خستگی", "object", "on") == "late"      # the cause was named at the open end of the line before


def test_a_cross_needs_the_measured_readout_to_agree() -> None:
    L = lines((0.0, "سلام دوستان عزیز من"), (4.0, "غذاهای شور اجازه نمی‌دن معده اذیت بشه"), (12.0, "لطفا نمک زیاد نخورید"), (20.0, "لیمو خیلی خوبه"), (28.0, "خداحافظ"))
    plan = director.Plan(L, 34.0, Options(), {"n": 0})
    for n, kw, concept, sense in ((1, "غذاهای", "salty food", "negated"), (2, "نمک", "salt", "shown"), (3, "لیمو", "lemon", "shown")):
        slot, why = plan.place_picture(raw(n, kw, concept, sense=sense), 0, 4)
        assert slot is not None, why
        slot["id"] = f"img_{n}"
        plan.add_picture(slot)
    asked = []

    class Answer:
        def __init__(self, p): self.probs = [p, 1 - p, 0.0]

    def fake(kind, subject, state, question, options, **kw):
        asked.append(subject)
        return Answer(0.01 if "pickled cucumbers" in question else 0.98)       # "salty food" is shown as what is on the table (picture_craft)

    real = director.brain.decide
    director.brain.decide = fake
    try:
        out = director.check_senses(plan, None, "fa")
    finally:
        director.brain.decide = real
    senses = {p["concept"]: p["sense"] for p in plan.pictures}
    assert senses == {"pickled cucumbers, olives and salted nuts": "shown", "salt": "negated", "lemon": "shown"}, senses      # the wrong cross goes, the missed one comes
    assert sorted(asked) == ["img_1", "img_2"]                                                   # a line with no "not" in it is not asked about
    assert len(out["removed"]) == 1 and len(out["added"]) == 1


def test_the_memory_keeps_unwanted_pictures_out() -> None:
    L = lines((0.0, "سلام دوستان عزیز من"), (4.0, "امروز درباره لیمو صحبت می‌کنیم"), (12.0, "و ترازو هم مهمه"), (20.0, "خداحافظ"))
    plan = director.Plan(L, 26.0, Options(), {"n": 0}, prefs={"avoid": ["scale"], "by_kind": {"action": {"n": 8, "keep": 0.1}}, "density": 0.6})
    assert "deleted it in earlier videos" in plan.place_picture(raw(2, "ترازو", "scales"), 0, 3)[1]
    assert "deletes most action" in plan.place_picture(raw(1, "لیمو", "squeezing lemon", kind="action", strength="idea"), 0, 3)[1]
    assert plan.place_picture(raw(1, "لیمو", "lemon"), 0, 3)[0] is not None
    assert director._quota(plan, 0, 3) < director._quota(director.Plan(L, 26.0, Options(), {"n": 0}), 0, 3)


def test_the_reader_marks_only_what_is_really_in_the_line() -> None:
    L = lines((0.0, "نمک زیاد نخورید"), (4.0, "این خیلی مهمه"), (8.0, "لیمو بخورید"))
    real = director.brain.ask_json
    director.brain.ask_json = lambda *a, **k: ({"mentions": [
        {"line": 0, "keyword": "نمک", "subject": "salt", "kind": "object", "sense": "negated", "timing": "early"},
        {"line": 1, "keyword": "مهمه", "subject": "importance", "kind": "object", "sense": "shown", "timing": "on"},      # an idea
        {"line": 2, "keyword": "پرتقال", "subject": "orange", "kind": "object", "sense": "shown", "timing": "on"},       # a word that is not there
        {"line": 9, "keyword": "x", "subject": "x", "kind": "object", "sense": "shown", "timing": "on"}]}, {})
    try:
        rep = director.understand(L, "fa", 0)
    finally:
        director.brain.ask_json = real
    assert rep["marked"] == 1 and rep["negated"] == 1 and L[0].mention["timing"] == "on" and L[1].mention is None and L[2].mention is None


def test_the_do_not_mark_is_drawn_on_the_picture() -> None:
    import cv2
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "img_01.png"
        cv2.imwrite(str(src), np.full((400, 300, 3), 240, np.uint8))
        out = assets.stamp_no(src)
        img = cv2.imread(str(out))
        assert out.name == "img_01_no.png" and img.shape == (400, 300, 3)
        b, g, r = (int(x) for x in img[200, 150])
        assert r > 180 and g < 90 and b < 100                                   # the bar crosses the centre, in red
        assert tuple(img[5, 5]) == (240, 240, 240) and tuple(img[90, 240]) == (240, 240, 240)       # the corners and the other diagonal are untouched


def test_a_negated_picture_becomes_two_layers_that_stay_together() -> None:
    from auto import render

    real = render._probe_size
    render._probe_size = lambda p: (768, 1024)
    try:
        slot = {"id": "img_01", "start": 5.0, "end": 8.0, "concept": "salt", "keyword": "نمک", "prompt": "p", "sense": "negated", "kind": "object", "timing": "on", "stamp_at": 6.5}
        both = render.overlays_for(slot, {"path": "/x/img_01.png", "crossed": "/x/img_01_no.png"}, 1080, 1920, Options())
        assert [o["id"] for o in both] == ["img_01", "img_01_x"] and both[1]["start"] == 6.5 and both[1]["end"] == 8.0 and both[1]["ai"]["stamp_of"] == "img_01"
        assert both[0]["path"].endswith("img_01.png") and both[1]["path"].endswith("_no.png") and both[0]["ai"]["kind"] == "negation"
        one = render.overlays_for({**slot, "stamp_at": None}, {"path": "/x/img_01.png", "crossed": "/x/img_01_no.png"}, 1080, 1920, Options())
        assert len(one) == 1 and one[0]["path"].endswith("_no.png")
        plain = render.overlays_for({**slot, "sense": "shown"}, {"path": "/x/img_01.png"}, 1080, 1920, Options())
        assert len(plain) == 1 and plain[0]["ai"]["kind"] == "object" and plain[0]["ai"]["timing"] == "on"
    finally:
        render._probe_size = real


# ───────────────────────── the publishing kit ─────────────────────────
def test_the_kit_keeps_only_usable_words_and_good_moments() -> None:
    real = kit.brain.ask_json
    kit.brain.ask_json = lambda *a, **k: ({"titles": ["نمک و فشار خون", "نمک و فشار خون", "کم", "چرا نمک فشار خون را بالا می‌برد؟"], "description": "  در این ویدیو  یاد می‌گیرید. ",
                                           "tags": ["#نمک", "فشار خون", "یک عبارت خیلی خیلی طولانی", "نمک"], "thumbnail_text": "نمک کمتر زندگی بهتر همیشه و همه جا"}, {})
    try:
        caps = [{"text": "سلام دوستان امروز درباره نمک و فشار خون صحبت می‌کنیم و اینکه چرا باید کمتر بخوریم"}]
        got = kit.write(caps, "salt", "fa", chapters_text="0:00 شروع")
    finally:
        kit.brain.ask_json = real
    assert got["titles"] == ["نمک و فشار خون", "چرا نمک فشار خون را بالا می‌برد؟"] and got["tags"] == ["نمک", "فشار خون"]
    assert got["description"] == "در این ویدیو یاد می‌گیرید.\n\n0:00 شروع" and len(got["thumbnail_text"].split()) == 4
    assert "TITLES" in kit.as_text(got) and kit.write([{"text": "کوتاه"}], "", "fa")["titles"] == []

    caps = [{"start": float(k * 4), "end": k * 4 + 3.0, "words": [{"start": k * 4 + 0.2, "end": k * 4 + 0.5}, {"start": k * 4 + 1.0, "end": k * 4 + 2.0}]} for k in range(20)]
    times = kit.candidate_times(caps, [[40.0, 44.0]], [(20.0, 23.0)], count=10)
    assert times and all(8.0 <= t <= 71.0 for t in times) and not any(40.0 <= t <= 44.0 or 20.0 <= t <= 23.0 for t in times)
    import numpy as np

    sharp = np.zeros((40, 40, 3), np.uint8)
    sharp[::2] = 255
    frames = {1.0: np.full((40, 40, 3), 128, np.uint8), 2.0: sharp, 3.0: sharp}
    best = kit.best_frame(Path("v"), [1.0, 2.0, 3.0], look=lambda rgb: {"fx": 0.5, "fy": 0.3} if rgb is frames[1.0] else None, grab=lambda v, t: frames[t])
    assert best["t"] == 1.0                                                                # the presenter in the frame beats a sharper empty one
    assert kit.best_frame(Path("v"), [2.0, 1.0], look=lambda rgb: None, grab=lambda v, t: frames[t])["t"] == 2.0


def test_kept_pictures_come_back_and_deleted_ones_never_do() -> None:
    """gallery.py: a picture the user kept is found again for the same subject (plurals and fillers aside), of the same kind,
    for the same frame and style, and for nothing else; a picture the user deleted is recognised by its content."""
    import numpy as np
    import cv2

    from auto import gallery

    with tempfile.TemporaryDirectory() as tmp:
        gallery.configure(Path(tmp) / "library")
        try:
            job = Path(tmp) / "job"
            (job / "images").mkdir(parents=True)
            for n, sid in enumerate(("img_01", "img_02", "img_03")):
                cv2.imwrite(str(job / "images" / f"{sid}.png"), np.full((8, 8, 3), 40 * (n + 1), np.uint8))
            slots = [{"id": "img_01", "concept": "a pinch of salt between fingers", "kind": "object", "prompt": "salt"},
                     {"id": "img_02", "concept": "a calendar page", "kind": "object", "prompt": "calendar"},
                     {"id": "img_03", "concept": "a bowl of soup", "kind": "object", "prompt": "soup"}]
            opts = Options()
            done = gallery.remember(job, slots, ["img_01", "img_03"], ["img_02"], opts, 1080, 1920, lettered=["img_03"])
            assert done == {"filed": 1, "refused": 1}                      # the soup carries writing: not filed
            again = gallery.find({"concept": "A pinch of salt between the fingers", "kind": "object"}, opts, 1080, 1920)
            assert again and Path(again["path"]).is_file() and again["prompt"] == "salt"
            assert gallery.find({"concept": "a pinch of sugar between fingers", "kind": "object"}, opts, 1080, 1920) is None
            assert gallery.find({"concept": "a pinch of salt between fingers", "kind": "action"}, opts, 1080, 1920) is None
            assert gallery.find({"concept": "a pinch of salt between fingers", "kind": "object"}, opts, 1920, 1080) is None
            assert gallery.refused(job / "images" / "img_02.png") and not gallery.refused(job / "images" / "img_01.png")
            # a path from outside the job's folder is never filed: the job's own picture is taken instead
            gallery.remember(job, slots, ["img_01"], [], opts, 1080, 1920, paths={"img_01": "/etc/hostname"})
            assert gallery.overview()["kept"] == 1
            # deleting it in a later review takes it out of the library
            gallery.remember(job, slots, [], ["img_01"], opts, 1080, 1920)
            assert gallery.find({"concept": "a pinch of salt between fingers", "kind": "object"}, opts, 1080, 1920) is None and gallery.overview()["kept"] == 0
        finally:
            gallery.configure(None)


def main() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("learning checks passed")


if __name__ == "__main__":
    main()
