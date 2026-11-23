"""Checks for the Persian recogniser (ai/ctc.py) and how the subtitle vote treats it (auto/transcript.py).

No model or GPU: tokens, times and the second listener's words are scripted.

Run: python3 backend/test_ctc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import catalog, ctc, router, transcribe as ai_transcribe  # noqa: E402
from auto import transcript  # noqa: E402


def test_tokens_become_words() -> None:
    """A token starting with a space opens a word; times move to the recording's clock, EMIT_DELAY earlier."""
    words = ctc.words_from_tokens([" غذ", "اه", "ای", " ش", "ور"], [1.0, 1.16, 1.32, 1.6, 1.68], offset=10.0, piece_end=13.0)
    assert [w["text"] for w in words] == ["غذاهای", "شور"]
    assert words[0]["start"] == round(11.0 - ctc.EMIT_DELAY, 3)
    assert words[0]["end"] <= words[1]["start"] and words[1]["end"] > words[1]["start"]
    assert ctc.words_from_tokens([], [], 0.0, 1.0) == []
    first = ctc.words_from_tokens(["سلام", " دوست"], [0.1, 0.5], 0.0, 2.0)       # no leading space on the very first token
    assert [w["text"] for w in first] == ["سلام", "دوست"] and first[0]["start"] == 0.0


def test_split_words_are_joined() -> None:
    w = lambda *texts: [{"text": t, "start": float(k), "end": k + 0.5} for k, t in enumerate(texts)]
    joined = ctc.join_affixes(w("ایجاد", "می", "شه", "اون", "ها", "گرم", "تر", "نمی", "دن"))
    assert [x["text"] for x in joined] == ["ایجاد", "می\u200cشه", "اون\u200cها", "گرم\u200cتر", "نمی\u200cدن"]
    assert (joined[1]["start"], joined[1]["end"]) == (1.0, 2.5)          # the joined word lasts as long as both halves
    assert [x["text"] for x in ctc.join_affixes(w("می"))] == ["می"]        # nothing to join it to
    assert [x["text"] for x in ctc.join_affixes(w("باشه،", "ها"))] == ["باشه،", "ها"]      # never across a comma


def test_whisper_keeps_the_clock() -> None:
    """Matched words take the other listener's times; a word only this list has is fitted between its neighbours."""
    mine = [{"text": t, "start": 5.0 + k, "end": 5.4 + k} for k, t in enumerate(["غذاهای", "شور", "اجازه", "نمی", "دن", "که"])]
    other = [{"text": "قضاهای", "start": 1.0, "end": 1.5}, {"text": "شور", "start": 1.5, "end": 1.9}, {"text": "اجازه", "start": 2.0, "end": 2.5},
             {"text": "نمیدن", "start": 2.5, "end": 3.1}, {"text": "که.", "start": 3.2, "end": 3.4}]
    matched = ctc.retime(mine, other)
    assert matched == 3                                           # شور, اجازه, که
    assert (mine[1]["start"], mine[1]["end"]) == (1.5, 1.9) and mine[5]["start"] == 3.2
    assert mine[0]["start"] == 1.0 and mine[0]["end"] == 1.5      # «غذاهای» sits where the other heard «قضاهای»
    assert mine[3]["start"] == 2.5 and mine[4]["end"] == 3.1 and mine[3]["end"] == mine[4]["start"]      # two words share the time of one
    assert all(a["start"] < b["start"] and a["end"] <= b["start"] and a["end"] > a["start"] for a, b in zip(mine, mine[1:]))
    assert ctc.retime(mine, []) == 0


def test_punctuation_is_copied_only_where_both_agree() -> None:
    mine = [{"text": t, "start": s, "end": s + 0.3} for t, s in [("آسیب", 0.0), ("بزنه", 0.3), ("کار", 1.2), ("جالب", 1.5), ("دیگه", 1.8)]]
    other = [{"text": "آسیب"}, {"text": "بزنه."}, {"text": "کار."}, {"text": "جالب،"}, {"text": "دیگر؟"}]
    assert ctc.copy_punctuation(mine, other) == 2
    assert mine[1]["text"] == "بزنه." and mine[3]["text"] == "جالب،"
    assert mine[2]["text"] == "کار"                # the next word follows at once: Whisper's full stop there is not believed
    assert mine[4]["text"] == "دیگه"               # the listeners disagree on this word, so its mark stays behind


def test_it_is_the_default_for_persian_only() -> None:
    entry = catalog.get(ctc.MODEL_ID)
    assert entry and entry["runtime"] == "sherpa" and entry["languages"] == ["fa"]
    assert {f["role"] for f in entry["files"]} == {"model", "tokens"}
    assert router.PREFERENCE["transcribe"][0] == ctc.MODEL_ID
    assert catalog.TASK_OF_RUNTIME["sherpa"] == "speech"
    assert ai_transcribe.whisper_entry().get("whisper_size")       # another language always has a Whisper to fall back on
    assert all(e.get("runtime") == "whisper" for e in [ai_transcribe.whisper_entry()] if "id" in e)


def test_the_vote_respects_a_trusted_listener() -> None:
    assert transcript._affix_only("شور", "شوری") and transcript._affix_only("بشه", "شه") and not transcript._affix_only("ببن", "ببرن")
    assert not transcript._affix_only("غذا", "غذا")
    # A listener that missed a word must not be read as "two words heard as one".
    assert transcript.candidates_for(["حالا", "ببینیم", "آیا"], ["ببینم", "آیا"]) == {}
    assert transcript.candidates_for(["خوش", "مزد", "است"], ["خوشمزه", "است"]) == {0: ("خوشمزه", 2)}


def main() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ctc checks passed")


if __name__ == "__main__":
    main()
