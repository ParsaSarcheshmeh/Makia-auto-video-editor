#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for the manual editing tools that need no GPU and no downloaded model.

The small model and the image model are replaced by scripted stand-ins, so what is tested is the
code around them: look cleaning and repair, reading the description, recipes to numbers, the ASS
engine's per-caption looks, turned phone videos, drawing a look over a real frame, the picture loop
(paint, judge, rewrite, repaint), accurate-subtitle lookups, saved looks and the HTTP layer.
Run:  python3 backend/test_manual.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List

os.environ["VS_NO_SEED"] = "1"
BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402

from ai import image as ai_image  # noqa: E402
from ass_engine import SUBTITLE_SIZE_BOOST, AssEngine  # noqa: E402
from auto import brain, decisions  # noqa: E402
from manual import looks, pictures, subtitles  # noqa: E402
from media_geometry import display_rotation, display_size  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="manual_test_"))
FONTS = BACKEND.parent / "fonts"
BASE = {"font_family": "Vazirmatn", "font_weight": "Bold", "font_size": 78, "important_font_family": "Lalezar", "important_font_size": 90, "primary_color": "#FFFFFF",
        "active_color": "#FFE600", "important_color": "#FF3355", "outline_width": 3.5, "outline_color": "#000000", "shadow_size": 3, "shadow_color": "#000000", "glow_color": None,
        "box_enabled": True, "box_color": "#FFE600", "box_active_text_color": "#000000", "box_important_color": "#FF3355", "box_opacity": 1.0, "box_corner_radius": 8,
        "box_padding_x": 18, "box_padding_y": 12, "animation_type": "shifting_box", "pop_scale": 1.12, "pop_duration": 0.14, "emoji_enabled": True, "position_from_bottom_pct": 28,
        "horizontal_align": "center", "line_spacing": 1.3, "word_spacing": 18, "max_words_per_line": 4, "text_transform": "none", "name": "Test"}


def caption(cid: str = "c1", start: float = 0.4, words: List[str] | None = None, per: float = 0.5) -> Dict[str, Any]:
    words = words or ["سلام", "به", "همه"]
    ws = [{"id": f"{cid}_w{i}", "text": w, "start": round(start + i * per, 3), "end": round(start + (i + 1) * per, 3)} for i, w in enumerate(words)]
    return {"id": cid, "start": start, "end": ws[-1]["end"], "text": " ".join(words), "words": ws}


def make_video(path: Path, size: str = "360x640", seconds: float = 3.0, color: str = "0x808080") -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s={size}:d={seconds}:r=30", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)], check=True)
    return path


# ─────────────────────────────────────────────────────────────
def test_clean_keeps_only_valid_fields() -> None:
    out = looks.clean({"primary_color": "fff", "active_color": "yellow", "outline_width": 99, "font_size": "70.6", "bogus": 1, "box_enabled": 1,
                       "animation_type": "nonsense", "plate_opacity": -2, "glow_strength": 0, "glow_color": "#00ffff", "font_family": "Anton"}, rtl=True)
    assert out["primary_color"] == "#FFFFFF" and out["active_color"] == "#FFE600"
    assert out["outline_width"] == 10 and out["font_size"] == 71 and out["box_enabled"] is True
    assert "bogus" not in out and "animation_type" not in out and out["plate_opacity"] == 0
    assert out["glow_color"] is None, "a glow colour without strength means no glow"
    assert "font_family" not in out, "a Latin-only face cannot draw Persian"
    assert looks.clean({"font_family": "Anton"}, rtl=False)["font_family"] == "Anton"
    assert looks.clean("nope") == {} and looks.clean({"primary_color": "zzz"}) == {}


def test_readability_and_repair() -> None:
    white_on_white = looks.readability({**BASE, "box_enabled": False, "outline_width": 0}, backdrop=0.9)
    assert white_on_white["waiting"] < 1.5
    fixed, notes = looks.repair({"box_enabled": False, "outline_width": 0}, BASE, backdrop=0.9)
    full = looks.merged(BASE, fixed)
    assert looks.readability(full, 0.9)["waiting"] >= looks.MIN_CONTRAST and notes, (fixed, notes)
    assert fixed["outline_color"] == "#000000" and fixed["outline_width"] >= 4
    # an already readable look is left alone
    same, none = looks.repair({"primary_color": "#FFFFFF"}, BASE, backdrop=0.05)
    assert none == [] and same == {"primary_color": "#FFFFFF"}
    # pale text on a pale pill: the text on the pill flips
    pill, pill_notes = looks.repair({"box_color": "#FFFFFF", "box_active_text_color": "#EEEEEE"}, BASE, backdrop=0.2)
    assert pill["box_active_text_color"] == "#000000" and pill_notes
    # a glow the same colour as the spoken word swallows it
    glow, glow_notes = looks.repair({"box_enabled": False, "glow_color": "#FF69B4", "glow_strength": 8, "active_color": "#FF69B4"}, BASE, backdrop=0.2)
    assert glow["active_color"] == "#FFFFFF" and glow_notes
    # mid-grey text on a mid-grey picture ends readable by whatever the cheapest fix is
    mid, _ = looks.repair({"box_enabled": False, "primary_color": "#808080", "outline_width": 0}, BASE, backdrop=0.22)
    assert looks.readability(looks.merged(BASE, mid), 0.22)["waiting"] >= looks.MIN_CONTRAST


def test_reading_the_description() -> None:
    i = looks.parse_intent("neon pink glowing text on a dark panel with a gold border")
    assert i["glow"] and i["panel"] == "dark" and i["colors"].get("glow") == "#FF4FA3", i
    fa = looks.parse_intent("کادر قرمز با نوشته سفید و سایه")
    assert fa["pill"] and fa["colors"].get("pill") == "#FF2D4B" and fa["colors"].get("text") == "#FFFFFF", fa
    nothing = looks.parse_intent("the laptop on the stopwatch")
    assert nothing["position"] is None, "a word inside another word is not the word"
    assert looks.parse_intent("big yellow text at the top")["size"] == "large"
    assert looks.parse_intent("big yellow text at the top")["position"] == "high"
    assert looks.parse_intent("light panel")["panel"] == "light" and looks.parse_intent("uppercase")["caps"]
    assert looks.parse_intent("pink panel")["panel"] == "tinted"


def test_description_wins_over_model_drift() -> None:
    intent = looks.parse_intent("neon pink glow on a dark panel")
    drifted = {"name": "x", "text_color": "#FFFFFF", "spoken_color": "#FFFFFF", "accent_color": "#00FF00", "outline": "thin", "glow": "none", "pill": "solid", "panel": "none", "font": "bold",
               "size": "medium", "motion": "pop"}
    r = looks.enforce(drifted, intent)
    assert r["glow"] == "strong" and r["glow_color"] == "#FF4FA3" and r["panel"] == "dark"
    look = looks.to_look(r, rtl=True)
    assert look["glow_strength"] == 12 and look["glow_color"] == "#FF4FA3" and look["plate_enabled"] is True
    assert look["animation_type"] == "shifting_box", "a pill must not be paired with the blurring neon motion"
    assert "position_from_bottom_pct" not in look, "position is only the person's call"
    bare = looks.to_look({"text_color": "#fff"}, rtl=False)
    assert bare["box_enabled"] is False and bare["plate_enabled"] is False and bare["glow_color"] is None and bare["accent_enabled"] is False
    assert looks.to_look({"panel": "light", "text_color": "#FFFFFF"}, rtl=False)["primary_color"] == "#111827"


def test_recipes_without_a_model_are_three_different_looks() -> None:
    intent = looks.parse_intent("yellow text")
    made = [looks.to_look(looks.enforce(r, intent), True) for r in looks.recipes_from_intent(intent)]
    assert len(made) == 3 and len({json.dumps(m, sort_keys=True) for m in made}) == 3
    assert all(m["primary_color"] == "#FFE600" for m in made)


# ─────────────────────────────────────────────────────────────
def _events(ass: Path) -> List[str]:
    return [line for line in ass.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue:")]


def test_ass_caption_looks() -> None:
    plain = AssEngine(1080, 1920).generate([caption()], BASE, TMP / "plain.ass")
    styled_cap = dict(caption(), look={"plate_enabled": True, "plate_border_width": 4, "accent_enabled": True, "glow_color": "#00E5FF", "glow_strength": 9, "box_enabled": False,
                                      "font_family": "Lalezar", "font_size": 100})
    styled = AssEngine(1080, 1920).generate([styled_cap], BASE, TMP / "styled.ass")
    plain_events, styled_events = _events(plain), _events(styled)
    assert not any("\\bord4.0\\3c" in e and "\\p1" in e for e in plain_events)
    drawings = [e for e in styled_events if "\\p1" in e]
    assert len(drawings) == 2, "one plate and one bar, lasting the whole caption"
    assert drawings[0].count("\\bord4.0") == 1 and drawings[0].startswith("Dialogue: 0,0:00:00.40,0:00:01.90")
    assert sum("\\blur" in e and "\\bord12.5" in e for e in styled_events) >= 3, "a halo behind every word"
    texts = [e for e in styled_events if e.startswith("Dialogue: 1")]
    big = f"\\fnLalezar\\fs{100 * SUBTITLE_SIZE_BOOST:.1f}"
    assert SUBTITLE_SIZE_BOOST == 1.4 and texts and all(big in e for e in texts), "a look with its own font spells it out, drawn 40% larger than its size says"
    # the next caption without a look is untouched by the first one's look
    two = AssEngine(1080, 1920).generate([styled_cap, caption("c2", 3.0)], BASE, TMP / "two.ass")
    after = [e for e in _events(two) if "0:00:03" in e.split(",")[1]]
    assert after and not any("\\fnLalezar" in e for e in after)
    # box opacity is honoured now (it used to be drawn solid)
    soft = AssEngine(1080, 1920).generate([caption()], {**BASE, "box_opacity": 0.5}, TMP / "soft.ass")
    assert any("\\1a&H80&" in e for e in _events(soft))
    assert not any("\\1a&H" in e and "\\p1" in e for e in plain_events)


def test_turned_phone_video_is_measured_as_shown() -> None:
    flat = make_video(TMP / "flat.mp4", "320x180", 1.0)
    turned = TMP / "turned.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(flat), "-c", "copy", str(turned)], check=True)
    stream = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "json", str(turned)],
                                       capture_output=True, text=True).stdout)["streams"][0]
    assert display_rotation(stream) in (90, 270) and display_size(stream) == (180, 320), stream
    assert display_size({"width": 320, "height": 180}) == (320, 180) and display_rotation({"tags": {"rotate": "90"}}) == 90
    from editor import probe_media
    from quality_detector import probe_metadata

    info = probe_media(turned)
    assert (info["width"], info["height"]) == (180, 320)
    meta = probe_metadata(turned)
    assert (meta.width, meta.height, meta.is_portrait) == (180, 320, True)
    assert looks.frame_size(turned) == (180, 320)


def test_a_look_is_drawn_over_the_real_frame() -> None:
    video = make_video(TMP / "grey.mp4", "360x640", 3.0, "0x808080")
    cap = caption()
    a, b = TMP / "a.jpg", TMP / "b.jpg"
    looks.draw(video, cap, BASE, {}, 0.7, FONTS, a)
    looks.draw(video, cap, BASE, {"plate_enabled": True, "plate_color": "#FF0000", "plate_opacity": 1.0, "accent_enabled": True}, 0.7, FONTS, b)

    def pixels(p: Path) -> np.ndarray:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-vf", "scale=72:-2,format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(float)

    pa, pb = pixels(a), pixels(b)
    assert pa.shape == pb.shape and pa.shape[0] > 100
    assert np.abs(pa - pb).mean() > 5, "the plate changes the picture"
    red = lambda px: ((px[:, 0] > 200) & (px[:, 1] < 60) & (px[:, 2] < 60)).sum()
    assert red(pa) == 0 and red(pb) > 30, "and it is red"
    assert 0.2 < looks.backdrop_luminance(video, 0.7, 360, 640, BASE) < 0.3, "mid grey is about a fifth of white in linear light"


# ─────────────────────────────────────────────────────────────
class Scripted:
    """Stand-in for the brain: `available` switch, scripted JSON answers, scripted yes/no probabilities."""

    def __init__(self, ready: bool, recipes: List[Dict[str, Any]] | None = None, yes: float = 0.8):
        self.ready, self.recipes, self.yes, self.json_calls, self.asked = ready, recipes, yes, 0, []

    def install(self) -> None:
        self.saved = (brain.available, brain.ask_json, brain.yes_no)
        brain.available = lambda language="fa": {"ok": self.ready, "label": "stand-in"}
        brain.ask_json = self.ask_json
        brain.yes_no = self.yes_no

    def restore(self) -> None:
        brain.available, brain.ask_json, brain.yes_no = self.saved

    def ask_json(self, system, user, schema, **kw):
        self.json_calls += 1
        if self.recipes is None:
            return None, {"error": "no model"}
        if "looks" in schema.get("properties", {}):
            return {"looks": self.recipes}, {}
        if "problems" in schema.get("properties", {}):
            return {"problems": ["blurry"], "prompt": "A clear red apple on a wooden table, sharp focus, soft daylight, simple background"}, {}
        return {"prompt": "A glass of tea on a wooden table in warm morning light, close up, soft focus background, realistic"}, {}

    def yes_no(self, kind, subject, state, question, *, ledger=None, **kw):
        self.asked.append((kind, question))
        p = self.yes(kind) if callable(self.yes) else self.yes
        d = decisions.Decision(kind, subject, question, ["yes", "no"], [p, 1 - p])
        if ledger is not None:
            ledger.add(d)
        return d


def test_design_without_a_model_uses_the_words() -> None:
    video = make_video(TMP / "d1.mp4", "360x640", 3.0)
    fake = Scripted(ready=False)
    fake.install()
    try:
        res = looks.design(video, caption(), BASE, "bold yellow text with a thick outline on a dark panel", at=None, language="fa", fonts_dir=FONTS, out_dir=TMP / "d1")
    finally:
        fake.restore()
    assert res["engine"] == "rules" and len(res["variants"]) == 3 and fake.json_calls == 0
    for v in res["variants"]:
        assert Path(v["preview"]).is_file() and Path(v["preview"]).stat().st_size > 1000
        assert v["look"]["plate_enabled"] is True and v["match"] is None
        assert min(v["readability"].values()) >= looks.MIN_CONTRAST
    assert [v["score"] for v in res["variants"]] == sorted((v["score"] for v in res["variants"]), reverse=True)
    try:
        looks.design(video, caption(), BASE, "   ", at=None, language="fa", fonts_dir=FONTS, out_dir=TMP / "d1")
        raise AssertionError("an empty description must be refused")
    except ValueError:
        pass


def test_design_with_a_model_checks_what_was_asked() -> None:
    video = make_video(TMP / "d2.mp4", "360x640", 3.0)
    recipe = {"name": "Night", "text_color": "#FFFFFF", "spoken_color": "#FFFFFF", "accent_color": "#00FF00", "outline": "thin", "outline_color": "#000000", "glow": "none", "glow_color": "#00FF00",
              "pill": "none", "panel": "none", "panel_color": "#000000", "panel_border": "none", "bar": False, "font": "bold", "size": "medium", "motion": "pop"}
    fake = Scripted(ready=True, recipes=[dict(recipe, name=f"Look {n}") for n in range(3)], yes=0.9)
    fake.install()
    try:
        res = looks.design(video, caption(), BASE, "neon pink glow on a dark panel", at=0.7, language="fa", fonts_dir=FONTS, out_dir=TMP / "d2")
    finally:
        fake.restore()
    assert res["engine"] == "ai" and fake.json_calls == 1, "good matches mean no second try"
    asked_kinds = {k for k, _ in fake.asked}
    assert {"look.glow", "look.panel"} <= asked_kinds, asked_kinds
    for v in res["variants"]:
        assert v["look"]["glow_strength"] == 12 and v["look"]["plate_enabled"] is True, "the described glow and panel were forced in"
        assert set(v["checks"]) == {"glow", "panel"} and v["match"] == 0.9
    # when nothing matches the model is asked once more, told what went wrong
    fake = Scripted(ready=True, recipes=[dict(recipe)] * 3, yes=0.1)
    fake.install()
    try:
        res = looks.design(video, caption(), BASE, "neon pink glow", at=0.7, language="fa", fonts_dir=FONTS, out_dir=TMP / "d3")
    finally:
        fake.restore()
    assert fake.json_calls == 2 and len(res["variants"]) == 3


def test_saved_looks() -> None:
    store = looks.Store(TMP / "looks.json")
    assert store.all() == []
    one = store.add("  Neon   night ", {"primary_color": "#fff", "bogus": 1})
    two = store.add("Calm", {"font_size": 70})
    assert one["name"] == "Neon night" and one["look"] == {"primary_color": "#FFFFFF"}
    assert [x["name"] for x in store.all()] == ["Calm", "Neon night"]
    assert store.remove(one["id"]) and not store.remove(one["id"]) and [x["id"] for x in store.all()] == [two["id"]]


def test_accurate_subtitles_find_their_words() -> None:
    caps = [caption("c1", 1.0, ["این", "غذاهای", "شور"]), caption("c2", 3.0, ["شور", "است"])]
    assert subtitles._locate(caps, 1.5, "غذاهای") == {"caption_id": "c1", "word_id": "c1_w1"}
    assert subtitles._locate(caps, 3.02, "شور")["caption_id"] == "c2"
    # starts 1.5 and 2.0 are both within reach of 1.8; the word with the right text wins over the nearer one
    assert subtitles._locate(caps, 1.7, "شور،") == {"caption_id": "c1", "word_id": "c1_w2"}
    assert subtitles._locate(caps, 20.0, "x") is None


# ─────────────────────────────────────────────────────────────
def _fake_generate(calls: List[Dict[str, Any]]):
    def generate(prompt, out_dir, *, aspect="square", quality="standard", seed=-1, negative="", improve_prompt=False, language="en", progress=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"fake_{len(calls)}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=288x512:d=1", "-frames:v", "1", str(path)], check=True)
        calls.append({"prompt": prompt, "seed": seed, "aspect": aspect})
        return {"path": str(path), "name": path.name, "width": 288, "height": 512, "prompt": prompt, "seed": seed, "model": "fake"}
    return generate


def test_picture_loop_repaints_what_failed() -> None:
    calls: List[Dict[str, Any]] = []
    saved = ai_image.generate
    ai_image.generate = _fake_generate(calls)
    first_pass = {"done": False}

    def yes(kind: str) -> float:
        # the first batch of pictures looks broken; anything painted afterwards is fine
        if kind == "picture.broken":
            return 0.1 if first_pass["done"] else 0.95
        if kind == "picture.matches":
            return 0.9
        return 0.8 if kind == "picture.attractive" else 0.05

    fake = Scripted(ready=True, recipes=[], yes=yes)
    orig_revise = pictures.revise
    pictures.revise = lambda *a, **k: (first_pass.__setitem__("done", True) or orig_revise(*a, **k))
    fake.install()
    try:
        res = pictures.make("یک لیوان چای", TMP / "pics", count=2, style="photo", language="fa", retries=1)
    finally:
        fake.restore()
        ai_image.generate = saved
        pictures.revise = orig_revise
    assert res["judged"] and len(res["variants"]) == 2 and len(calls) == 4, "two painted, two repainted"
    assert all(v["passed"] and v["attempt"] == 1 for v in res["variants"]), [(v["attempt"], v["failed"], v["score"]) for v in res["variants"]]
    assert "natural photograph" in calls[0]["prompt"] and calls[0]["aspect"] == "portrait"
    assert all(v["width"] == 288 and v["height"] == 512 for v in res["variants"])
    assert "A glass of tea" in res["prompt"], "the prompt is written in English from the description"
    assert len({c["seed"] for c in calls}) == 4, "every picture gets its own seed"


def test_pictures_without_a_model_are_plain_and_unjudged() -> None:
    calls: List[Dict[str, Any]] = []
    saved = ai_image.generate
    ai_image.generate = _fake_generate(calls)
    fake = Scripted(ready=False)
    fake.install()
    try:
        res = pictures.make("a red apple", TMP / "pics2", count=1, language="en")
    finally:
        fake.restore()
        ai_image.generate = saved
    assert not res["judged"] and res["prompt"] == "a red apple" and not res["variants"][0]["judged"] and fake.json_calls == 0
    assert pictures.wants_text("a sign that says OPEN") and pictures.wants_text("یک تابلو") and not pictures.wants_text("a red apple")
    assert len(pictures.write_prompt("x " * 30, "", "en").split()) >= 22, "a full prompt is kept as it is"
    try:
        pictures.make("   ", TMP / "pics2")
        raise AssertionError("an empty description must be refused")
    except ValueError:
        pass


# ─────────────────────────────────────────────────────────────
def test_http_layer() -> None:
    from fastapi.testclient import TestClient

    import api as app_module

    client = TestClient(app_module.app)
    status = client.get("/api/manual/status").json()
    assert {"brain", "image", "fonts", "animations", "styles", "fields"} <= set(status) and "Lalezar" in status["fonts"]

    saved = client.post("/api/manual/looks", json={"name": "Test look", "look": {"primary_color": "#abcdef", "oops": 1}}).json()
    assert saved["look"] == {"primary_color": "#ABCDEF"}
    assert any(x["id"] == saved["id"] for x in client.get("/api/manual/looks").json())
    assert client.delete(f"/api/manual/looks/{saved['id']}").status_code == 200 and client.delete(f"/api/manual/looks/{saved['id']}").status_code == 404

    video = app_module.CACHE_DIR / f"test_manual_{uuid.uuid4().hex[:6]}.mp4"
    make_video(video, "360x640", 3.0)
    try:
        body = {"video_path": str(video), "caption": caption(), "preset": BASE, "look": {"plate_enabled": True, "font_family": "Anton"}}
        res = client.post("/api/manual/look/preview", json=body)
        assert res.status_code == 200, res.text
        data = res.json()
        assert Path(data["path"]).is_file() and data["url"].startswith("/api/media/stream") and "font_family" not in data["look"], "Latin-only face dropped for Persian text"
        assert client.post("/api/manual/look/preview", json={**body, "caption": {"id": "x"}}).status_code == 422
        assert client.post("/api/manual/look/preview", json={**body, "video_path": "/etc/passwd"}).status_code in (403, 404)
        assert client.post("/api/manual/look/design", json={**body, "description": "  "}).status_code == 422
        assert client.post("/api/manual/picture", json={"description": " "}).status_code == 422

        # a full design task through the server, with the rules engine (no model)
        fake = Scripted(ready=False)
        fake.install()
        try:
            started = client.post("/api/manual/look/design", json={**body, "description": "white text on a dark panel", "task_id": "task_mtest1"})
        finally:
            fake.restore()
        assert started.status_code == 200, started.text
        done = app_module.task_progress["task_mtest1"]
        assert done.get("done") and not done.get("error") and len(done["result"]["variants"]) == 3, done
        assert done["result"]["variants"][0]["preview_url"].startswith("/api/media/stream")
        # a path outside the media folders cannot be sharpened
        assert client.post("/api/manual/picture/sharpen", json={"path": "/etc/passwd"}).status_code in (403, 404)

        # the tidy scan is a task: it answers at once and ends with the cuts (the words sent along are used, no model needed)
        words = [{"id": "w0", "text": "سلام", "start": 0.4, "end": 0.9}]
        started = client.post("/api/manual/tidy/scan", json={"video_path": str(video), "words": words, "verbatim": False, "task_id": "task_tidytest1"})
        assert started.status_code == 200 and started.json()["task_id"] == "task_tidytest1", started.text
        done = app_module.task_progress["task_tidytest1"]
        assert done.get("done") and not done.get("error") and isinstance(done["result"]["items"], list), done
        assert client.post("/api/manual/tidy/scan", json={"video_path": "/etc/passwd"}).status_code in (403, 404)
        assert "ready" in client.get("/api/manual/speakers/status").json() and client.get("/api/manual/tidy/status").json()["ear_file"].endswith(".onnx")
        assert client.post("/api/manual/speakers", json={"video_path": "/etc/passwd"}).status_code in (403, 404, 409)
        from manual import speakers as spk

        if spk.available():
            started = client.post("/api/manual/speakers", json={"video_path": str(video), "task_id": "task_spktest1"})
            assert started.status_code == 200, started.text
            done = app_module.task_progress["task_spktest1"]
            assert done.get("done") and "no sound" in done.get("error", ""), "a video without sound is told so plainly"
    finally:
        video.unlink(missing_ok=True)


def test_filters_for_part_of_the_video() -> None:
    from editor import build_edit_command, export_edit, _fx_range_segments

    segs, label = _fx_range_segments([{"start": 1.0, "end": 2.0, "filters": {"saturation": 0}}, {"start": 3, "end": 3.01, "filters": {"blur": 9}}, {"start": 0, "end": 1, "filters": {}}], "vb0", 360, 640, 0.5, 4.0)
    assert len(segs) == 1 and label == "fr0" and "between(t,0.500,1.500)" in segs[0], segs
    assert _fx_range_segments(None, "x", 10, 10, 0, 1) == ([], "x")
    video = TMP / "colour.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=180x320:d=3:r=15", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(video)], check=True)
    out = TMP / "ranged.mp4"
    export_edit(video, out, {"trim_start": 0, "trim_end": 3, "fx_ranges": [{"start": 1.0, "end": 2.0, "filters": {"saturation": 0}}], "output": {"format": "mp4", "quality": "small"}}, [], 3.0)

    def colourfulness(t: float) -> float:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(out), "-frames:v", "1", "-vf", "scale=45:80,format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
        px = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(float)
        return float(np.abs(px[:, 0] - px[:, 1]).mean() + np.abs(px[:, 1] - px[:, 2]).mean())

    assert colourfulness(0.5) > 100 and colourfulness(2.5) > 100, "outside the range the picture keeps its colour"
    assert colourfulness(1.5) < 30, "inside the range it is grey"
    assert "split" in " ".join(build_edit_command(video, TMP / "x.mp4", {"fx_ranges": [{"start": 1, "end": 2, "filters": {"blur": 4}}]}, [], 3.0))


def test_filmstrip_endpoint() -> None:
    from fastapi.testclient import TestClient

    import api as app_module

    client = TestClient(app_module.app)
    video = app_module.CACHE_DIR / f"test_strip_{uuid.uuid4().hex[:6]}.mp4"
    make_video(video, "180x320", 4.0, "0x336699")
    try:
        res = client.get("/api/media/filmstrip", params={"path": str(video), "count": 8, "height": 40})
        assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg", res.text[:100]
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", "-"], input=res.content, capture_output=True).stdout.decode().strip()
        w, h = (int(x) for x in probe.split(","))
        assert h == 40 and w > 8 * 20, probe
        assert client.get("/api/media/filmstrip", params={"path": "/etc/passwd"}).status_code in (403, 404)
    finally:
        video.unlink(missing_ok=True)
        for f in (app_module.CACHE_DIR / "filmstrips").glob(f"{video.stem}*"):
            f.unlink(missing_ok=True)


def main() -> None:
    try:
        test_clean_keeps_only_valid_fields()
        test_readability_and_repair()
        test_reading_the_description()
        test_description_wins_over_model_drift()
        test_recipes_without_a_model_are_three_different_looks()
        test_ass_caption_looks()
        test_turned_phone_video_is_measured_as_shown()
        test_a_look_is_drawn_over_the_real_frame()
        test_design_without_a_model_uses_the_words()
        test_design_with_a_model_checks_what_was_asked()
        test_saved_looks()
        test_accurate_subtitles_find_their_words()
        test_picture_loop_repaints_what_failed()
        test_pictures_without_a_model_are_plain_and_unjudged()
        test_http_layer()
        test_filters_for_part_of_the_video()
        test_filmstrip_endpoint()
        print("manual editing checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
