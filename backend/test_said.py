"""Checks for words the user adds to subtitles by hand (said.py). No model: what the listener heard is scripted.

Run: python3 backend/test_said.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import said  # noqa: E402
from transcriber import CaptionData, WordData  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="said_test_"))


def words(*items):
    return [{"id": i, "text": t, "start": s, "end": e} for i, t, s, e in items]


def test_a_heard_word_takes_its_real_time_and_neighbours_give_way() -> None:
    mine = words(("a", "غذاهای", 1.0, 1.5), ("n", "خیلی", 1.5, 1.6), ("b", "شور", 1.5, 2.0))        # «خیلی» typed in, squeezed between the others
    heard = [{"text": "غذاهای", "start": 1.0, "end": 1.4}, {"text": "خیلی", "start": 1.45, "end": 1.8}, {"text": "شور.", "start": 1.8, "end": 2.1}]
    out = {p["id"]: p for p in said.line_up(mine, ["n"], heard)}
    assert (out["n"]["start"], out["n"]["end"], out["n"]["heard"]) == (1.45, 1.8, True)
    assert out["a"]["end"] == 1.45 and out["b"]["start"] == 1.8          # the old words stop where the new one is
    assert "start" in out["a"] and out["a"]["start"] == 1.0              # ... and keep their other edge


def test_a_word_nobody_heard_is_left_alone() -> None:
    mine = words(("a", "سلام", 1.0, 1.5), ("n", "دوستان", 1.5, 1.6), ("b", "عزیز", 1.6, 2.0))
    heard = [{"text": "سلام", "start": 1.0, "end": 1.5}, {"text": "عزیز", "start": 1.6, "end": 2.0}]
    assert said.line_up(mine, ["n"], heard) == []


def test_a_misheard_word_shares_the_time_of_what_was_written_there() -> None:
    mine = words(("a", "دستگاه", 1.0, 1.5), ("n", "هاضمه", 1.5, 1.6), ("b", "رو", 1.6, 2.0))
    heard = [{"text": "دستگاه", "start": 1.0, "end": 1.5}, {"text": "حازمه", "start": 1.55, "end": 2.0}, {"text": "رو", "start": 2.0, "end": 2.2}]
    out = {p["id"]: p for p in said.line_up(mine, ["n"], heard)}
    assert out["n"]["start"] == 1.55 and out["n"]["end"] <= 1.96        # kept inside the old word that follows it


def test_remembered_words_come_back_for_the_same_video_only() -> None:
    said.configure(TMP / "said.json")
    video = TMP / "lesson.mp4"
    video.write_bytes(b"x" * 100)
    mine = words(("a", "غذاهای", 1.0, 1.4), ("n", "خیلی", 1.45, 1.8), ("b", "شور", 1.8, 2.1))
    assert said.remember(video, mine, ["n"]) == 1
    assert said.remember(video, mine, ["n"]) == 1 and len(said.remembered(video)) == 1          # told twice, kept once
    fresh = lambda: [CaptionData(id="c1", start=1.0, end=2.1, text="غذاهای شور", words=[WordData(id="w1", text="غذاهای", start=1.0, end=1.5), WordData(id="w2", text="شور", start=1.6, end=2.1)])]
    caps = fresh()
    assert said.restore(video, caps) == 1
    assert caps[0].text == "غذاهای خیلی شور" and [w.text for w in caps[0].words] == ["غذاهای", "خیلی", "شور"]
    assert caps[0].words[0].end <= caps[0].words[1].start and caps[0].words[1].end <= caps[0].words[2].start
    assert said.restore(video, caps) == 0                                # already there: not added twice
    other = TMP / "other.mp4"
    other.write_bytes(b"y" * 50)
    assert said.restore(other, fresh()) == 0


def test_a_taught_word_is_added_only_when_somebody_heard_it() -> None:
    said.configure(TMP / "said.json")                                    # the pattern «غذاهای [خیلی] شور» is known from the test above
    assert said.wanted("غذاهای،", "خیلی", "شور.") and not said.wanted("غذاهای", "خیلی", "ترش")
    first = [{"text": "این", "start": 0.0, "end": 0.3}, {"text": "غذاهای", "start": 0.3, "end": 0.8}, {"text": "شور", "start": 1.2, "end": 1.5}]
    second = [{"text": "این", "start": 0.0, "end": 0.3}, {"text": "غذاهای", "start": 0.3, "end": 0.8}, {"text": "خیلی،", "start": 0.8, "end": 1.2}, {"text": "شور", "start": 1.2, "end": 1.5}]
    out, added = said.fill_from(first, second)
    assert added == 1 and [w["text"] for w in out] == ["این", "غذاهای", "خیلی", "شور"] and out[2]["start"] == 0.8
    assert said.fill_from(first, first) == (first, 0)                    # nobody heard it: nothing is invented
    stranger = [dict(w) for w in second]
    stranger[2]["text"] = "واقعا"
    assert said.fill_from(first, stranger)[1] == 0                       # another word in the same gap was never taught


def main() -> None:
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
        print("said checks passed")
    finally:
        said.configure(None)
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
