#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression checks for the post-transcription word normalizer."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import text_normalizer  # noqa: E402
from text_normalizer import (  # noqa: E402
    _parse_numbered,
    _safe_ai_line,
    ai_normalize_captions,
    ai_status,
    auto_normalize_captions,
    fold_chars,
    normalize_captions,
    normalize_text_rules,
)

ZWNJ = "\u200c"


def _caption(text: str, start: float = 0.0, per_word: float = 0.4, cap_id: str = "cap_0001") -> dict:
    words = []
    for i, token in enumerate(text.split(" ")):
        words.append({
            "id": f"{cap_id}_w{i + 1}",
            "text": token,
            "start": round(start + i * per_word, 3),
            "end": round(start + (i + 1) * per_word, 3),
            "confidence": 0.8,
        })
    return {"id": cap_id, "start": start, "end": start + per_word * len(words),
            "text": text, "words": words}


def test_character_folding() -> None:
    assert fold_chars("سلام ي ك ة") == "سلام ی ک ه"
    assert fold_chars("٠١٢٣ ۴۵۶ 789") == "۰۱۲۳ ۴۵۶ ۷۸۹"
    # tanvin in common words survives, stray harakat does not
    assert fold_chars("لطفاً مثلاً حالا") == "لطفاً مثلاً حالا"
    assert "ـ" not in fold_chars("ســلام")


def test_zwnj_repair() -> None:
    fixed, _ = normalize_text_rules("می رود و نمی خواست")
    assert f"می{ZWNJ}رود" in fixed, fixed
    assert f"نمی{ZWNJ}خواست" in fixed, fixed
    # prefix guard: "بی" must not be glued onto words starting with بیا/بیست
    guarded, _ = normalize_text_rules("بیا اینجا بیست")
    assert guarded.startswith("بیا") and "بیست" in guarded


def test_repeats_and_punctuation() -> None:
    assert normalize_text_rules("که که که که")[0] == "که"
    assert normalize_text_rules("خیلی خیلی خوب")[0] == "خیلی خیلی خوب"
    # spaces before punctuation are removed, sentence punctuation is kept
    assert normalize_text_rules("سلام . چطوری ؟")[0] == "سلام. چطوری؟"


def test_mishearing_dictionary() -> None:
    fixed, _ = normalize_text_rules("ویدوی سوخبت استفاد نقاحت")
    assert fixed == "ویدیو صحبت استفاده نقاهت", fixed
    fixed, _ = normalize_text_rules("آنها لطفن منتظر موندن")
    assert "لطفاً" in fixed, fixed


def test_timings_survive_merge_and_split() -> None:
    cap = _caption("ویدورو ببین")
    fixed, _ = normalize_captions([cap])
    words = fixed[0]["words"]
    assert [w["text"] for w in words] == ["ویدیو", "رو", "ببین"], words
    # one source word became two: spans stay ordered and inside the caption
    assert words[0]["start"] <= words[1]["start"] <= words[2]["start"]
    assert words[0]["start"] >= cap["start"] - 1e-6
    assert words[-1]["end"] <= cap["end"] + 1e-6
    # merged timings never leave a zero-length word
    assert all(w["end"] > w["start"] for w in words)


def test_flags_and_ids_are_preserved() -> None:
    cap = _caption("ویدوی خوب")
    cap["words"][1]["is_important"] = True
    cap["words"][1]["emoji"] = "🔥"
    fixed, _ = normalize_captions([cap])
    last = fixed[0]["words"][-1]
    assert last["text"] == "خوب" and last["is_important"] is True and last["emoji"] == "🔥"
    assert [w["id"] for w in fixed[0]["words"]] == ["cap_0001_w1", "cap_0001_w2"]


def test_hallucination_is_flagged_not_deleted() -> None:
    cap = _caption("زیرنویس توسط تیم ما")
    fixed, report = normalize_captions([cap])
    assert report["suspect_hallucinations"] == ["cap_0001"]
    assert len(fixed) == 1
    dropped, _ = normalize_captions([cap], drop_hallucinations=True)
    assert dropped == []


def test_ai_line_validation() -> None:
    assert _safe_ai_line("در ویدوی قبلی", "در ویدیو قبلی")
    assert not _safe_ai_line("در ویدوی قبلی", "")
    assert not _safe_ai_line("در ویدوی قبلی", "In the previous video about lemon water and health")
    parsed = _parse_numbered("1. سلام\n2. خوبی", 2)
    assert parsed == ["سلام", "خوبی"], parsed
    assert _parse_numbered("nothing useful", 4) is None

    # A long caption is where character similarity alone gets weak: a model that
    # paraphrases instead of proofreading must still be caught by the word guard.
    long_line = "در ویدیو قبلی برا تون از بایتها و نبایتها یه دوران بیماری و دوران نقاهت صحبت کردم"
    paraphrase = "توی این کلیپ قبلتر راجع به بایتها و نبایتها صحبت کرده بودم و توضیح دادم"
    assert not _safe_ai_line(long_line, paraphrase), "paraphrase on a long caption must be rejected"
    assert _safe_ai_line(long_line, long_line.replace("برا تون", "برای تون")), "real fix must pass"
    assert not _safe_ai_line("برا تون", "خوبی"), "dropping every word must be rejected"


def test_auto_normalize_without_llm_never_fails() -> None:
    caps = [_caption("ویدوی سوخبت"), _caption("می رود خانه", start=2.0)]
    fixed, report = auto_normalize_captions(caps, use_ai=True)
    assert len(fixed) == 2
    assert report["rules"]["captions_in"] == 2
    assert "used" in report["ai"]
    status = ai_status()
    assert isinstance(status, dict) and "available" in status


# ── AI layer against a fake OpenAI-compatible endpoint ──────────────────────
# The mock fixes Persian contractions but rewrites its first line entirely, so
# the test covers both acceptance (with timing remap) and rejection (guard).
_REWRITE = "این یک بازنویسی کامل است که مدل به جای اصلاح ارائه کرده و نباید پذیرفته شود"


class _MockLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # keep test output clean
        pass

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        if self.path.endswith("/models"):
            self._send(200, {"data": [{"id": "mock-proofreader"}]})
        else:
            self._send(404, {})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        prompt = body["messages"][-1]["content"]
        replies = []
        for num, text in re.findall(r"(?m)^\s*(\d+)\.\s(.*)$", prompt):
            fixed = _REWRITE if num == "1" else text.replace("برا ", "برای ")
            replies.append(f"{num}. {fixed}")
        self._send(200, {"choices": [{"message": {"content": "\n".join(replies)}}]})


def test_ai_layer_with_mock_endpoint() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    previous_url = os.environ.get("SUBTITLE_LLM_URL")
    os.environ["SUBTITLE_LLM_URL"] = f"http://127.0.0.1:{server.server_address[1]}/v1"
    text_normalizer._LLM_CACHE.update({"ts": 0.0, "endpoint": None, "checked": False})
    hub = text_normalizer._hub_target
    text_normalizer._hub_target = lambda language="fa": None       # the AI Models routes are the user's own; this checks the endpoint path
    try:
        assert ai_status(force=True)["available"] is True, "mock endpoint should be detected"

        caps = [
            _caption("برا تون خانه میرم"),                 # line 1 → rewritten → rejected
            _caption("برا تون خانه میرم", start=3.0, cap_id="cap_0002"),  # line 2 → fixed
        ]
        caps[0]["words"][0]["is_important"] = True
        before_words = {c["id"]: c["words"] for c in caps}

        fixed, report = ai_normalize_captions(caps, batch_size=2)

        assert report["used"] is True and report["model"] == "mock-proofreader"
        assert report["captions_fixed"] == 1, report
        assert report["lines_rejected"] == 1, report
        assert "برای" in fixed[1]["text"], fixed[1]["text"]
        assert fixed[0]["text"] == caps[0]["text"], "rejected line must keep the original text"

        for cap in fixed:
            assert cap["text"] == " ".join(w["text"] for w in cap["words"])
            assert all(w["end"] > w["start"] for w in cap["words"])
            original = before_words[cap["id"]]
            assert abs(cap["words"][-1]["end"] - original[-1]["end"]) < 0.05, "caption window must hold"
        assert fixed[0]["words"][0]["is_important"] is True, "flags survive an untouched line"
    finally:
        text_normalizer._hub_target = hub
        if previous_url is None:
            os.environ.pop("SUBTITLE_LLM_URL", None)
        else:
            os.environ["SUBTITLE_LLM_URL"] = previous_url
        text_normalizer._LLM_CACHE.update({"ts": 0.0, "endpoint": None, "checked": False})
        server.shutdown()
        server.server_close()


def main() -> None:
    test_character_folding()
    test_zwnj_repair()
    test_repeats_and_punctuation()
    test_mishearing_dictionary()
    test_timings_survive_merge_and_split()
    test_flags_and_ids_are_preserved()
    test_hallucination_is_flagged_not_deleted()
    test_ai_line_validation()
    test_auto_normalize_without_llm_never_fails()
    test_ai_layer_with_mock_endpoint()
    print("text normalizer checks passed")


if __name__ == "__main__":
    main()
