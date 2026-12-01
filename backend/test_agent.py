#!/usr/bin/env python3
"""Regression checks for the chat editing agent (backend/agent).

Run:  python3 backend/test_agent.py      (also runs under pytest)
Needs ffmpeg. No graphics card and no internet: a scripted model plays the assistant (a fake OpenAI server and a
python function), and every test that writes settings or drafts points them at a temporary folder first.

What is covered: the provider registration for the agent model, tool calling over HTTP, every pure edit and the
project check, the diff that proves what changed, the time mapping, the tool catalog, the agent loop (a real edit,
a refused edit, a reply that lies about an edit), memory, the drawn covers, publishing one through the site's
code flow against a fake site, and the HTTP endpoints of a real app in a thread.
A live check against the local agent server runs only when it is up on 127.0.0.1:18000.
"""
from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import httpx  # noqa: E402

import os  # noqa: E402

os.environ["VS_NO_SEED"] = "1"   # the real studio settings must never be imported by a test

from ai import clients, llm, router, store  # noqa: E402
from agent import agent as agent_mod, api as agent_api, looks, memory, ops, phrasebook, preview as agent_preview, route, tools, verify  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="vs_agent_"))
PROJECT_ROOT = BACKEND.parent
LIVE = "http://127.0.0.1:18000"


def _video() -> Path:
    """A short real clip: the tests need ffmpeg frame grabs and a real file path, not playback."""
    path = TMP / "clip.mp4"
    if not path.is_file():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x568:rate=24:duration=8",
                        "-f", "lavfi", "-i", "sine=f=300:d=8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-shortest", str(path)], check=True)
    return path


def _image() -> Path:
    path = TMP / "picture.png"
    if not path.is_file():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:size=64x64:duration=0.1",
                        "-frames:v", "1", str(path)], check=True)
    return path


def _audio() -> Path:
    path = TMP / "music.wav"
    if not path.is_file():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=2", str(path)], check=True)
    return path


def project(**edit) -> dict:
    """A small project in the studio's own shape (auto.render.assemble_project)."""
    v = _video()
    e = {"trimStart": 0.0, "trimEnd": 8.0, "zooms": [], "volume": 1, "cuts": [], "vfadeOut": 0, "fadeOut": 0,
         "output": {"format": "mp4", "resolution": "source", "fps": 0, "quality": "high"}}
    e.update(edit)
    return {"video": str(v), "captions": [
        {"id": "cap_0001", "start": 0.2, "end": 2.0, "text": "hello there", "words": [{"id": "w1", "text": "hello", "start": 0.2, "end": 1.0},
                                                                                   {"id": "w2", "text": "there", "start": 1.0, "end": 2.0}]},
        {"id": "cap_0002", "start": 3.0, "end": 5.0, "text": "look at this"},
        {"id": "cap_0003", "start": 5.5, "end": 7.5, "text": "it is great"}],
            "overlays": [], "texts": [], "tracks": [], "edit": e, "preset": {"id": "shifting_box_solar_yellow", "font_size": 56},
            "vision": None, "ai": {"flags": {"count": 0}, "options": {"x": 1}}}


def setup_module() -> None:
    """Keep these tests from using another module's provider and effect files."""
    global _saved_settings_paths
    _saved_settings_paths = (store.SETTINGS_PATH,)
    store.SETTINGS_PATH = TMP / "ai_settings.json"


def teardown_module() -> None:
    store.SETTINGS_PATH, = _saved_settings_paths

# ─────────────────────────────────────────────────────────────
# A fake OpenAI-style server that plays the agent model
# ─────────────────────────────────────────────────────────────
class Script:
    """The replies the fake server gives, in order. Each is either text or a list of (tool name, args dict)."""
    replies: list = []
    calls: list = []


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.endswith("/models"):
            return self._send(200, {"data": [{"id": "inkling-2-mini"}]})
        self._send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        Script.calls.append(body)
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {})
        step = Script.replies.pop(0) if Script.replies else "ok"
        if isinstance(step, list):
            calls = [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                     for i, (name, args) in enumerate(step)]
            return self._send(200, {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": calls},
                                                 "finish_reason": "tool_calls"}]})
        return self._send(200, {"choices": [{"message": {"role": "assistant", "content": step}, "finish_reason": "stop"}]})


def start_fake() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/v1"


# ─────────────────────────────────────────────────────────────
# Phase 1: the agent route
# ─────────────────────────────────────────────────────────────
def test_route() -> None:
    assert "agent" in store.TASKS and "thumbtext" in store.TASKS
    assert "agent" in store.PROTOCOL_TASKS["openai"] and "thumbtext" in store.PROTOCOL_TASKS["openai"]
    assert "gemma-4-e2b-qat" in router.PREFERENCE["agent"]
    first = route.ensure_route()
    second = route.ensure_route()
    assert first["created"] and not second["created"], (first, second)
    mine = [p for p in store.list_providers() if p["base_url"] == route.BASE_URL]
    assert len(mine) == 1, mine
    t = router.resolve("agent")
    assert t.kind == "provider" and t.model == route.MODEL, t.meta()
    assert router.resolve("thumbtext").kind == "provider"
    st = route.status()
    assert st["provider"] and st["route"]["source"] == "provider" and "probe" in st


# ─────────────────────────────────────────────────────────────
# Phase 2: tool calling over HTTP
# ─────────────────────────────────────────────────────────────
def test_chat_tools_fake() -> None:
    base = start_fake()
    prov = store.add_provider({"name": "Scripted", "protocol": "openai", "base_url": base})
    store.set_route("agent", {"source": "provider", "provider_id": prov["id"], "model": "inkling-2-mini"})
    conn = clients.Conn(base_url=base, protocol="openai")
    schemas = [{"type": "function", "function": {"name": "read_project", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
    Script.replies = [[("read_project", {})]]
    turn = clients.chat_tools(conn, "inkling-2-mini", [{"role": "user", "content": "hi"}], schemas)
    assert turn.finish_reason == "tool_calls" and turn.tool_calls[0]["name"] == "read_project", turn
    assert json.loads(turn.tool_calls[0]["arguments"]) == {}
    assert Script.calls[-1]["tools"] == schemas and Script.calls[-1]["tool_choice"] == "auto"
    msg = turn.message()
    assert msg["tool_calls"][0]["function"]["name"] == "read_project"
    # Through the hub: complete_tools routes the "agent" task to the provider.
    Script.replies = ["plain answer"]
    t2 = llm.complete_tools("agent", [{"role": "user", "content": "hi"}], schemas, tool_choice="none")
    assert t2.text == "plain answer" and t2.tool_calls == [] and Script.calls[-1]["tool_choice"] == "none", t2
    assert clients.tool_result("call_0", {"ok": True}, "read_project")["tool_call_id"] == "call_0"
    store.delete_provider(prov["id"])


def test_chat_tools_live() -> None:
    """A real tool call against the local agent server, when it is up."""
    try:
        ready = httpx.get(LIVE + "/v1/models", timeout=2, trust_env=False).status_code == 200
    except Exception:
        ready = False
    if not ready:
        print("   (skipping: no agent server on 127.0.0.1:18000)")
        return
    conn = clients.Conn(base_url=LIVE + "/v1", protocol="openai", timeout=60)
    schemas = [{"type": "function", "function": {"name": "read_project", "description": "Read the project", "parameters": {"type": "object", "properties": {}}}}]
    turn = clients.chat_tools(conn, "inkling-2-mini", [{"role": "user", "content": "How many zooms are there? Use read_project."}], schemas, tool_choice="required")
    assert turn.tool_calls and turn.tool_calls[0]["name"] == "read_project", turn


# ─────────────────────────────────────────────────────────────
# Phase 3: pure edits, the check, the diff, times
# ─────────────────────────────────────────────────────────────
def test_ops() -> None:
    p = project()
    snap = copy.deepcopy(p)
    p2, summary, changed = ops.add_zoom(p, 1, 3)
    assert p == snap, "the input must not be mutated"
    assert len(p2["edit"]["zooms"]) == 1 and changed == ["zoom:1.0-3.0-0.4"], (changed, summary)
    try:
        ops.add_zoom(p2, start=2, end=4)                                   # overlaps 1-3
        raise AssertionError("overlap accepted")
    except ops.OpError:
        pass
    same, _, _ = ops.add_zoom(p2, 1, 3)                                    # the same span again replaces it
    assert len(same["edit"]["zooms"]) == 1
    try:
        ops.add_zoom(p, 1, 1.1)                                            # too short
        raise AssertionError("a 0.1 s zoom accepted")
    except ops.OpError:
        pass
    try:
        ops.add_zoom(p, 20, 22)                                            # outside the video
        raise AssertionError("a zoom past the end accepted")
    except ops.OpError:
        pass
    p3, _, ch = ops.remove_zoom(p2, start=1)
    assert p3["edit"]["zooms"] == [] and ch == ["zoom_removed:zoom:1.0-3.0-0.4"]
    p4, _, ch = ops.scale_zooms(p2, 0.5)
    assert abs(p4["edit"]["zooms"][0]["amount"] - 0.2) < 1e-9 and ch == ["zoom:1.0-3.0-0.2"]
    p5, _, ch = ops.set_trim(p2, start=4, end=6)
    assert "zooms_dropped:0" in ch and p5["overlays"] == []
    with_overlay = project(); with_overlay["overlays"] = [{"id": "o1", "path": str(_image()), "start": 6.5, "end": 7.5, "x": 50, "y": 50, "scale": 30}]
    p6, _, ch = ops.set_trim(with_overlay, start=0, end=6)
    assert p6["overlays"] == [] and ch == ["trim", "overlays_dropped:0"]
    try:
        ops.set_trim(p, start=0, end=60, duration=8)
        raise AssertionError("a trim past the end accepted")
    except ops.OpError:
        pass
    p7, _, _ = ops.add_overlay(p, str(_image()), start=1, end=3, x=20, y=80)
    assert p7["overlays"][0]["path"] == str(_image().resolve()) and p7["overlays"][0]["x"] == 20
    try:
        ops.add_overlay(p, str(TMP / "nope.png"))
        raise AssertionError("a missing picture accepted")
    except ops.OpError:
        pass
    p8, _, _ = ops.add_text(p, "Hello", start=1, end=2.5)
    assert p8["texts"][0]["text"] == "Hello"
    try:
        ops.update_caption(p, "cap_0001", text="new words")
        raise AssertionError("a worded caption was changed without replace_words")
    except ops.OpError:
        pass
    p9, _, ch = ops.update_caption(p, "cap_0001", text="new words", replace_words=1)
    assert [w["text"] for w in p9["captions"][0]["words"]] == ["new", "words"] and ch == ["caption:cap_0001:text"]
    p10, _, _ = ops.set_music(p, str(_audio()), volume=0.5)
    assert p10["tracks"][0]["kind"] == "music" and p10["tracks"][0]["volume"] == 0.5
    p11, _, ch = ops.mute_music(p10)
    assert p11["tracks"][0]["muted"] is True and ch == ["music_muted"]
    p12, _, ch = ops.set_volume(p, 0.5)
    assert p12["edit"]["volume"] == 0.5 and ch == ["volume=0.5"]
    try:
        ops.set_volume(p, 5)
        raise AssertionError("volume 5 accepted")
    except ops.OpError:
        pass
    p13, _, ch = ops.set_output(p, resolution="720p")
    assert p13["edit"]["output"]["resolution"] == "720p" and p13["edit"]["output"]["format"] == "mp4" and ch == ["output.resolution=720p"]
    p14, _, ch = ops.set_caption_style(p, font_size=90)
    assert p14["preset"]["font_size"] == 90 and "font_size=90" in ch
    # A title made here has to be a title the studio's own controls can show: size in % of the frame, a "#" colour, bold.
    titled, _, _ = ops.add_text(p, "Watch", start=1, end=3, size=300, color="ff0000")
    assert 2 <= titled["texts"][0]["size"] <= 24 and titled["texts"][0]["color"] == "#FF0000" and titled["texts"][0]["bold"] is True
    assert ops.add_text(p, "Watch", start=1, end=3)[1] and p["texts"] == []
    assert p["ai"] == snap["ai"] and p2["ai"] == snap["ai"], "unknown keys must survive"


def test_verify() -> None:
    bad = project(volume=3, zooms=[{"start": 1, "end": 5}, {"start": 4, "end": 6}, {"start": 9, "end": 10}])
    bad["overlays"] = [{"id": "gone", "path": str(TMP / "missing.png"), "start": 1, "end": 2, "x": 50, "y": 50, "scale": 30}]
    r = verify.check(bad, duration=8)
    codes = {i["code"] for i in r["issues"]}
    assert not r["ok"] and {"zoom_overlap", "zoom_outside_trim", "volume_range", "overlay_missing_file"} <= codes, codes
    assert verify.check(project(), duration=8)["ok"]
    before = project()
    after, _, keys = ops.add_zoom(before, 3, 5)
    d = verify.diff(before, after, keys)
    assert d["changed"] == ["zoom_added:zoom:3.0-5.0-0.4"] and d["not_applied"] == [] and d["unexpected"] == [], d
    assert len(d["changed"]) == 1
    lie = verify.diff(before, before, ["add_zoom"])
    assert lie["changed"] == [] and lie["not_applied"] == ["add_zoom"], lie
    extra = verify.diff(before, after, ["set_volume"])
    assert extra["unexpected"], extra
    # A zoom added in the middle of two others does not make them "changed".
    two = project(zooms=[{"start": 1, "end": 2, "amount": 0.4}, {"start": 5, "end": 6, "amount": 0.4}])
    three, _, keys = ops.add_zoom(two, 3, 4)
    assert verify.diff(two, three, keys)["unexpected"] == []
    removed, _, keys = ops.remove_zoom(two, start=1)
    assert verify.diff(two, removed, keys)["unexpected"] == []
    # Time mapping: editor.Timing's clock, and the way back.
    cut = project(cuts=[[2, 4]], zooms=[])
    for t in (0.0, 1.5, 2.5, 4.0, 6.25, 8.0):
        out = verify.to_output(cut, t, 8)
        back = verify.to_source(cut, out, 8)
        # A second at or inside the removed [2,4] lands on the cut's start (2.0); every kept second round-trips exactly.
        if 2.0 <= t <= 4.0:
            assert abs(back - 2.0) < 0.01, (t, out, back)
        else:
            assert abs(back - t) < 0.01, (t, out, back)
    from auto.render import output_time

    assert abs(verify.to_output(cut, 6, 8) - output_time(cut, 6, 8)) < 1e-6
    assert abs(verify.to_output(cut, 6, 8) - 4) < 1e-6


def test_phrasebook() -> None:
    p = project()
    plan = phrasebook.ops_for("punchy hook", p, duration=8)
    assert plan and plan[0]["op"] == "add_zoom" and plan[0]["args"]["start"] <= 0.3
    made, summary, changed = ops.apply_principle(p, plan, duration=8)
    assert made["edit"]["zooms"]
    plan = phrasebook.ops_for("more zooms", p, duration=8)
    made2, _, _ = ops.apply_principle(p, plan, duration=8)
    assert len(made2["edit"]["zooms"]) == 3, made2["edit"]["zooms"]       # one per stretch of speech
    try:
        phrasebook.ops_for("more zooms", made2, duration=8)
        raise AssertionError("more zooms again found nothing to add but did not say so")
    except ops.OpError:
        pass
    for name in ("less zooms", "less is more", "rule of thirds", "slow down"):
        plan = phrasebook.ops_for(name, made2, duration=8)
        ops.apply_principle(made2, plan, duration=8)
    # One zoom is the whole edit for "less zooms": scaling nothing left used to abort the principle.
    only = project(zooms=[{"start": 1.0, "end": 3.0, "amount": 0.4, "scale": 1.4}])
    trimmed, _, _ = ops.apply_principle(only, phrasebook.ops_for("less zooms", only, duration=8), duration=8)
    assert trimmed["edit"]["zooms"] == []
    # A zoom that starts outside the kept part never shows, so moving it onto a third must not fail the whole plan.
    outside = project(trimEnd=8.0, zooms=[{"start": 6.0, "end": 9.0, "amount": 0.4, "scale": 1.4},
                                          {"start": 2.0, "end": 4.0, "amount": 0.4, "scale": 1.4}])
    moved, _, _ = ops.apply_principle(outside, phrasebook.ops_for("rule of thirds", outside, duration=12), duration=12)
    assert len(moved["edit"]["zooms"]) == 2 and any(z.get("fx") for z in moved["edit"]["zooms"]), moved["edit"]["zooms"]
    assert phrasebook.name_of("hook") == "punchy hook"
    try:
        phrasebook.ops_for("interpretive dance", p, duration=8)
        raise AssertionError("an unknown principle accepted")
    except ops.OpError:
        pass


# ─────────────────────────────────────────────────────────────
# The preview: the Studio project through the Export button's own path
# ─────────────────────────────────────────────────────────────
def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-400:]
    return json.loads(out.stdout)


def test_preview() -> None:
    """`render_preview` used to hand the Studio project to the Auto-Edit renderer, which wants `preset` and the
    snake_case timeline: every real project died on a KeyError. It now goes the way the Export button goes."""
    p = project(look="cinema", lookStrength=0.8, customFx={"glow": 1})
    p["edit"]["trimEnd"] = 6.0
    p["edit"]["zooms"] = [{"start": 1.5, "end": 3.0, "amount": 1.4, "fx": 0.5, "fy": 0.5}]
    p["edit"]["fxRanges"] = [{"start": 3.5, "end": 4.5, "look": "warm", "lookStrength": 0.6}]
    p["texts"] = [{"id": "t1", "text": "hello", "x": 50, "y": 80, "size": 48, "color": "#ffffff", "bold": True,
                   "font": "Lalezar", "start": 0.5, "end": 2.0, "outline": 3, "outlineColor": "#000000",
                   "box": False, "boxColor": "#000000", "boxOpacity": 0.85, "anim": "pop"}]
    p["overlays"] = [{"id": "o1", "path": str(_image()), "kind": "image", "x": 70, "y": 30, "scale": 0.4, "opacity": 1,
                      "start": 2.0, "end": 3.5, "fadeIn": 0.2, "fadeOut": 0.2}]
    p["tracks"] = [{"id": "m1", "path": str(_audio()), "kind": "music", "start": 0, "trimIn": 0, "duration": 6,
                    "volume": 0.3, "fadeIn": 1, "fadeOut": 1, "loop": True, "duck": True, "duckAmount": 0.6, "speed": 1},
                   {"id": "m2", "path": str(_audio()), "kind": "music", "start": 0, "trimIn": 0, "duration": 6,
                    "volume": 0.3, "muted": True}]

    edit, overlays, tracks = agent_preview.build(p)
    assert edit["look"] == "cinema" and edit["look_strength"] == 0.8 and edit["custom_fx"] == {"glow": 1}, edit
    assert edit["trim_start"] == 0.0 and edit["trim_end"] == 6.0
    assert edit["fx_ranges"][0]["look_strength"] == 0.6 and edit["fx_ranges"][0]["start"] == 3.5
    assert edit["texts"][0]["anim"] == "pop" and edit["texts"][0]["size"] == 48
    assert edit["subtitles"]["preset"] == p["preset"] and len(edit["subtitles"]["captions"]) == 3
    assert overlays[0]["fade_in"] == 0.2 and overlays[0]["path"] == str(_image())
    assert len(tracks) == 1 and tracks[0]["volume"] == 0.3, "a muted track is not part of the mix"
    assert tracks[0]["duck_amount"] == 0.6

    # The grade reaches ffmpeg as the look's own filters, blended at the strength that was asked for.
    graded = {**p, "edit": {**p["edit"], "look": "cinematic", "lookStrength": 0.7}}
    g_edit = agent_preview.build(graded)[0]
    from editor import build_edit_command
    chain = " ".join(build_edit_command(_video(), TMP / "grade.mp4", g_edit, [], 8.0, TMP / "grade.ass", []))
    assert "colorbalance=rs=-0.12" in chain and "all_opacity=0.700" in chain, chain[-300:]

    # A project with no trim end means "to the end of the file", as the Studio sends it.
    assert agent_preview.build({**p, "edit": {**p["edit"], "trimEnd": 0}})[0]["trim_end"] == 0.0

    dest = TMP / "preview.mp4"
    agent_preview.render(p, dest, 8.0)
    meta = _probe(dest)
    seconds = float(meta["format"]["duration"])
    assert 5.2 <= seconds <= 6.6, seconds
    kinds = {s["codec_type"] for s in meta["streams"]}
    assert kinds == {"video", "audio"}, kinds

    # Two real clips on the main track are put together first, exactly like the Export button does.
    two = project()
    clips = [{"id": "c1", "kind": "video", "path": str(_video()), "start": 0, "srcIn": 0.0, "srcOut": 2.5, "speed": 1,
              "volume": 1, "muted": False},
             {"id": "c2", "kind": "video", "path": str(_video()), "start": 2.5, "srcIn": 5.0, "srcOut": 7.5, "speed": 1,
              "volume": 1, "muted": False}]
    two["edit"]["clips"] = clips
    two["edit"]["trimEnd"] = 0
    joined = TMP / "preview_two.mp4"
    agent_preview.render(two, joined, 5.0)
    joined_seconds = float(_probe(joined)["format"]["duration"])
    assert 4.0 <= joined_seconds <= 5.6, joined_seconds

    # One plain clip that was shortened at the end: the picture stops where the clip does, not at the file's end.
    one = project()
    one["edit"]["clips"] = [{"id": "c1", "kind": "video", "path": str(_video()), "start": 0, "srcIn": 0.0,
                             "srcOut": 3.0, "speed": 1, "volume": 1, "muted": False}]
    one["edit"]["trimEnd"] = 0
    cut_dest = TMP / "preview_cut.mp4"
    agent_preview.render(one, cut_dest, 8.0)
    cut_seconds = float(_probe(cut_dest)["format"]["duration"])
    assert 2.6 <= cut_seconds <= 3.3, cut_seconds

    # A single clip from another file is the picture: the Studio gives every main-track clip its own path, and a
    # preview of the project's own file would show the person footage they are not editing.
    other = TMP / "blue.mp4"
    if not other.is_file():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:size=320x568:rate=24:duration=4",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(other)], check=True)
    swapped = project()
    swapped["edit"]["clips"] = [{"id": "c1", "kind": "video", "path": str(other), "start": 0, "srcIn": 0.0,
                                 "srcOut": 4.0, "speed": 1, "volume": 1, "muted": False}]
    swapped["edit"]["trimEnd"] = 0
    swap_dest = TMP / "preview_swap.mp4"
    agent_preview.render(swapped, swap_dest, 8.0)
    swap_meta = _probe(swap_dest)
    assert abs(float(swap_meta["format"]["duration"]) - 4.0) < 0.4, swap_meta["format"]
    px = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(swap_dest), "-frames:v", "1", "-vf", "scale=1:1",
                         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    assert len(px) == 3 and px[0] < 40 and px[2] > 150, list(px)          # blue, not the test pattern

    # A video layer is heard as well as seen, exactly like the Export button's path.
    with_sound = {**p, "overlays": [{"id": "o2", "path": str(other), "kind": "video", "start": 1.0, "end": 4.0,
                                     "x": 50, "y": 50, "scale": 25, "volume": 0.8}]}
    layer_tracks = agent_preview.build(with_sound)[2]
    assert any(t["path"] == str(other) and t["volume"] == 0.8 and t["duration"] == 3.0 for t in layer_tracks), layer_tracks

    # A half-filled project falls back to the editor's own defaults, so both paths paint the same picture.
    plain_layer = agent_preview.build({**p, "overlays": [{"path": str(_image()), "start": 0.5, "end": 1.5}]})[1][0]
    assert (plain_layer["x"], plain_layer["y"], plain_layer["scale"]) == (50.0, 50.0, 25.0), plain_layer
    assert (plain_layer["fade_in"], plain_layer["fade_out"]) == (0.0, 0.0), plain_layer
    plain_title = agent_preview.build({**p, "texts": [{"text": "hi"}]})[0]["texts"][0]
    assert (plain_title["size"], plain_title["bold"]) == (6.0, True), plain_title

    # An audio-only output setting still yields something the chat can play.
    quiet = {**p, "edit": {**p["edit"], "trimEnd": 0, "output": {"format": "mp3", "resolution": "source", "fps": 0, "quality": "high"}}}
    quiet_dest = TMP / "preview_quiet.mp4"
    agent_preview.render(quiet, quiet_dest, 8.0)
    assert "video" in {st["codec_type"] for st in _probe(quiet_dest)["streams"]}, _probe(quiet_dest)["streams"]

    # The composition scratch file is cleaned up, so repeated previews do not fill the cache.
    assert not (TMP / "preview_two_main.mkv").exists()

    # No video, no preview: a plain reason, not a traceback.
    try:
        agent_preview.render({"edit": {}, "captions": []}, TMP / "nope.mp4", 8.0)
        raise AssertionError("a preview rendered without a video")
    except ValueError as exc:
        assert "no video" in str(exc)


# ─────────────────────────────────────────────────────────────
# Phase 4: the tools
# ─────────────────────────────────────────────────────────────
def test_tools() -> None:
    names = {c["name"] for c in tools.CATALOG}
    assert {"read_project", "read_captions", "add_zoom", "remove_zoom", "scale_zooms", "set_trim", "set_output", "add_overlay",
            "move_overlay", "remove_overlay", "add_text", "update_caption", "set_caption_style", "set_music", "mute_music",
            "set_volume", "apply_principle", "render_preview", "look_at", "remember"} <= names, names - {"read_project"}
    assert {s["function"]["name"] for s in tools.schemas()} == names
    p = project()
    ctx = tools.Turn(project=copy.deepcopy(p), duration=8, roots=[str(TMP)])
    r = tools.call("add_zoom", '{"start": 2, "end": 4}', ctx)
    assert r["ok"] and len(ctx.project["edit"]["zooms"]) == 1, r
    assert p != ctx.project and ctx.changed == ["zoom:2.0-4.0-0.4"]
    before = copy.deepcopy(ctx.project)
    r = tools.call("add_zoom", '{"start": 3, "end": 5}', ctx)
    assert not r["ok"] and "covers" in r["error"] and ctx.project == before, r        # overlap refused, nothing kept
    assert not tools.call("add_zoom", "this is not json", ctx)["ok"]
    assert not tools.call("no_such_tool", "{}", ctx)["ok"]
    assert not tools.call("set_volume", '{"volume": 9}', ctx)["ok"]
    assert tools.call("set_volume", '{"volume": 0.4}', ctx)["ok"]
    assert tools.call("read_captions", '{"start": 3, "end": 5}', ctx)["captions"][0]["id"] == "cap_0002"
    assert "Zooms (1)" in tools.call("read_project", "{}", ctx)["digest"]
    assert tools.call("add_overlay", json.dumps({"path": str(_image()), "start": 1, "end": 2}), ctx)["ok"]
    assert tools.call("move_overlay", '{"overlay_id": "img_agent_1", "x": 10}', ctx)["ok"]
    assert not tools.call("add_overlay", json.dumps({"path": str(TMP / 'missing.png')}), ctx)["ok"]
    assert tools.call("remove_overlay", '{"overlay_id": "img_agent_1"}', ctx)["ok"]
    assert tools.call("add_text", '{"text": "Watch", "start": 1, "end": 3}', ctx)["ok"]
    assert tools.call("update_caption", '{"caption_id": "cap_0001", "text": "hey"}', ctx)["ok"] is False
    assert tools.call("update_caption", '{"caption_id": "cap_0001", "text": "hey", "replace_words": true}', ctx)["ok"]
    assert tools.call("set_caption_style", '{"font_size": 70}', ctx)["ok"]
    assert tools.call("set_music", json.dumps({"path": str(_audio())}), ctx)["ok"]
    assert tools.call("mute_music", "{}", ctx)["ok"]
    assert tools.call("set_trim", '{"start": 0, "end": 7}', ctx)["ok"]
    assert tools.call("set_output", '{"resolution": "720p"}', ctx)["ok"]
    assert tools.call("apply_principle", '{"principle": "breathing room"}', ctx)["ok"]
    assert tools.call("look_at", '{"t": 1}', ctx)["ok"] and len(ctx.look_images) == 1
    assert tools.call("look_at", '{"t": 2}', ctx)["ok"]
    r = tools.call("look_at", '{"t": 3}', ctx)
    assert not r["ok"] and "limit" in r["error"], r
    notes = []
    ctx.remember = lambda text, kind: notes.append(text)
    assert tools.call("remember", '{"note": "likes quick cuts"}', ctx)["ok"] and notes == ["likes quick cuts"]
    assert not tools.call("render_preview", "{}", tools.Turn(project={"edit": {}}, duration=1.0))["ok"]   # no video, no file
    assert all(t["tool"] and "ok" in t for t in ctx.trace)
    proof = verify.diff(p, ctx.project, ctx.changed)
    assert proof["changed"] and not proof["unexpected"], proof


# ─────────────────────────────────────────────────────────────
# Phase 5: covers (drawn locally) and publishing them (a fake site)
# ─────────────────────────────────────────────────────────────
def _png_size(path: Path) -> tuple:
    """Width and height straight from the PNG header, so no image library is needed to check a drawing."""
    head = path.read_bytes()[:26]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", head[:8]
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def test_cover() -> None:
    from agent import thumb

    ass = thumb.build_ass({"headline": "چرا صبح‌ها خسته بیدار می‌شویم", "kicker": "درس تازه · خواب", "accent": "ink"})
    assert "PlayResX: 1600" in ass and "PlayResY: 1000" in ass and "Markazi Text" in ass
    assert "چرا صبح‌ها خسته" in ass and "\\N" in ass, ass       # a long headline is wrapped, not run off the frame
    assert "درس تازه · خواب" in ass and "مهرکارکال" in ass and thumb._ass_colour((181, 30, 35)) == "&H00231EB5"
    # Braces and backslashes would be read as ASS markup, so they are dropped from the words.
    assert "{" not in thumb._clean("a{b}c\\d") and thumb.build_ass({"headline": "{x}", "kicker": "y"}).count("Dialogue") == 4
    out = TMP / "cover.png"
    thumb.render({"headline": "خواب بهتر", "kicker": "درس تازه"}, out)
    assert out.is_file() and out.stat().st_size > 1000 and _png_size(out) == (1600, 1000), (out.stat().st_size, _png_size(out))
    try:
        thumb.render({"headline": "x"}, TMP / "nope" / "deep" / "cover.png")     # a missing folder is made, not fatal
    except thumb.CoverError:
        raise AssertionError("rendering into a new folder failed")
    assert (TMP / "nope" / "deep" / "cover.png").is_file()
    # The brief -> candidates step, with the model replaced: an oversized headline is dropped, not shown.
    asked = {}

    def fake_complete(system, user, **kw):
        asked.update({"system": system, "user": user, "schema": kw.get("schema")})
        return {"plans": [{"headline": "خواب بهتر", "kicker": "درس تازه", "accent": "ink"},
                          {"headline": "x" * 60, "kicker": "too long", "accent": "nope"}]}, {}

    got = thumb.plan("a lesson about sleep", complete=fake_complete)
    assert got == [{"headline": "خواب بهتر", "kicker": "درس تازه", "accent": "ink"}], got
    assert "sleep" in asked["user"] and '"plans"' in asked["system"], asked

    def dead(*a, **kw):
        raise RuntimeError("no model")

    assert thumb.plan("anything", complete=dead) == []        # no model is an empty list, not an error


class FakeSite(BaseHTTPRequestHandler):
    """The website's three endpoints, small enough to read: a code by mail, a session cookie, one upload."""
    sessions: set = set()
    uploads: list = []

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: dict, cookie: str = "") -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(raw)

    def _cookies(self) -> str:
        return self.headers.get("Cookie", "")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(n) if n else b""
        path = self.path.split("?", 1)[0]
        if path == "/api/v1/auth/otp/request":
            body = json.loads(raw or b"{}")
            if "@" not in str(body.get("email", "")):
                return self._send(400, {"error": {"code": "bad_request", "message": "not an email address"}})
            return self._send(200, {"ok": True, "resend_after": 60})
        if path == "/api/v1/auth/otp/verify":
            body = json.loads(raw or b"{}")
            if self.headers.get("Origin") is None:
                return self._send(403, {"error": {"message": "an origin is required"}})
            if body.get("code") != "123456":
                return self._send(400, {"error": {"code": "bad_code", "message": "the code is wrong"}})
            FakeSite.sessions.add("good")
            return self._send(200, {"ok": True}, cookie="mk_session=good; Path=/; HttpOnly")
        if path == "/api/v1/admin/media/upload":
            if "mk_session=good" not in self._cookies():
                return self._send(401, {"error": {"message": "sign in first"}})
            FakeSite.uploads.append({"name": self.path, "size": len(raw), "kind": self.headers.get("Content-Type")})
            return self._send(200, {"id": "m_" + str(len(FakeSite.uploads)), "url": "/media/m.png"})
        self._send(404, {"error": {"message": "no such endpoint"}})


def test_covers() -> None:
    """The upload client against a real socket: the code, the cookie, the upload, and the ways it says no."""
    from http.server import ThreadingHTTPServer
    from agent import covers, thumb

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSite)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    site = covers.Site(f"http://127.0.0.1:{server.server_address[1]}")
    cover = TMP / "pub-cover.png"          # this test draws its own, so it does not depend on the one above
    thumb.render({"headline": "خواب بهتر", "kicker": "درس تازه"}, cover)
    try:
        assert not site.signed_in()
        assert site.request_code("someone@example.com")["ok"]
        try:
            site.request_code("not-an-address")
            raise AssertionError("an address without @ was accepted")
        except covers.SiteError as exc:
            assert "email" in str(exc).lower(), exc
        try:
            site.verify_code("someone@example.com", "000000")
            raise AssertionError("a wrong code signed in")
        except covers.SiteError as exc:
            assert "wrong" in str(exc), exc
        assert not site.signed_in()
        try:
            site.upload_image(_image())
            raise AssertionError("an upload without a session was attempted")
        except covers.SiteError as exc:
            assert "Sign in" in str(exc), exc
        assert site.verify_code("someone@example.com", "123456")["ok"] and site.signed_in()
        sent = site.upload_image(cover)
        assert sent["id"].startswith("m_") and sent["url"], sent
        assert FakeSite.uploads[-1]["size"] == cover.stat().st_size, FakeSite.uploads[-1]
        try:
            site.upload_image(TMP / "missing.png")
            raise AssertionError("a missing file was uploaded")
        except covers.SiteError as exc:
            assert "no cover" in str(exc), exc
        # A refused session is remembered as signed out, so the page asks for a fresh code instead of retrying.
        FakeSite.sessions.clear()
        site.client().cookies.clear()
        site.client().cookies.set("mk_session", "stale")
        try:
            site.upload_image(cover)
            raise AssertionError("a stale session uploaded")
        except covers.SiteError as exc:
            assert "sign in" in str(exc).lower(), exc
        assert not site.signed_in()               # a refused session is forgotten, so the page asks for a code
    finally:
        server.should_exit = True
        server.server_close()


def test_claims_are_directional() -> None:
    """A reply may not be "proved" by the opposite edit, and a true report may not be thrown away."""
    p = project()

    def tool_turn(*calls):
        return clients.ChatTurn(tool_calls=[{"id": f"c{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(calls)],
                                finish_reason="tool_calls", meta={"label": "script"})

    say = lambda text: clients.ChatTurn(text=text, meta={"label": "script"})     # noqa: E731

    def run(prj, message, *steps):
        it = iter(steps)
        return agent_mod.run(prj, 8, str(_video()), message, chat=lambda *a, **k: next(it, say("")))

    # "I removed the zoom" after a tool that ADDED one: the change key proves the opposite, so the reply is replaced.
    lie = run(p, "remove the zoom at 2-4", tool_turn(("add_zoom", {"start": 2, "end": 4})), say(""),
              say("I removed the zoom from 2 to 4 seconds."))
    assert lie["verification"]["diff"]["not_applied"] and "removed the zoom" not in lie["reply"], lie["verification"]["diff"]
    # An invented zoom laid over one that already existed is still a claim to check (it used to be skipped).
    masked = run(project(zooms=[{"start": 1.0, "end": 3.0, "amount": 0.4, "scale": 1.4}]), "add a zoom 2-4", say(""),
                 say("Done, I added a zoom from 2 to 4 seconds."))
    assert masked["verification"]["diff"]["not_applied"] == ["add_zoom:zoom:2-4"] or masked["verification"]["diff"]["not_applied"], masked
    # Bringing muted music back is a real change, and must not be reported as claimed-but-not-found.
    with_music = project()
    with_music["tracks"] = [{"id": "m1", "kind": "music", "path": str(_audio()), "volume": 0.2, "muted": True, "start": 0}]
    back = run(with_music, "bring the music back", tool_turn(("mute_music", {"muted": False})), say(""), say("I brought the music back."))
    assert back["verification"]["diff"]["not_applied"] == [], back["verification"]["diff"]
    assert back["reply"] == "I brought the music back.", back["reply"]
    # A trim that drops a zoom out of the kept part changes that zoom: it is not an unasked change.
    cut = run(project(zooms=[{"start": 6.0, "end": 7.0, "amount": 0.4, "scale": 1.4}]), "keep 0-5",
              tool_turn(("set_trim", {"start": 0, "end": 5})), say(""), say("I trimmed the clip to keep 0 to 5 seconds."))
    assert cut["verification"]["diff"]["unexpected"] == [], cut["verification"]["diff"]
    assert cut["reply"] == "I trimmed the clip to keep 0 to 5 seconds.", cut["reply"]
    # A report about a trim is not a claim about a zoom, even though it names two times.
    keep = run(p, "keep 0.5-7.5", tool_turn(("set_trim", {"start": 0.5, "end": 7.5})), say(""),
               say("Trimmed it to run from 0.5 to 7.5 seconds."))
    assert keep["reply"] == "Trimmed it to run from 0.5 to 7.5 seconds.", keep["reply"]


def test_time_claims() -> None:
    """Times read out of a reply: a report of a change is a claim, a description of what is there is not."""
    p = project(zooms=[{"start": 0.4, "end": 3.2, "amount": 0.5}, {"start": 4.2, "end": 7.6, "amount": 0.5}])
    # Listing the zooms that are already there (in Persian, with Persian digits) claims nothing new.
    assert agent_mod._time_claims("زوم‌های ۰٫۴–۳٫۲ و ۴٫۲–۷٫۶ رو ملایم‌تر کردم", p) == []
    # A span with no zoom on it, said to have been added, is a claim to check.
    assert agent_mod._time_claims("زوم ۱۰ تا ۱۳ ثانیه اضافه شد", p) == ["add_zoom:zoom:10-13"]
    assert agent_mod._time_claims("I added a zoom from 10 to 13 seconds", p) == ["add_zoom:zoom:10-13"]
    # A count, a description and a sentence saying nothing changed make no claim.
    for quiet in ("دو تا زوم داریم: ۱ تا ۲", "the zooms run from 1 to 2 seconds", "Nothing was changed.", ""):
        assert agent_mod._time_claims(quiet, p) == [], quiet
    # One sentence can report two different edits: the trim's span is not a zoom, and only the zoom that names its own
    # times is a claim. (This is the whole-video pass's own summary sentence.)
    bare = project()
    assert agent_mod._time_claims("I trimmed it to 0.1 to 18.2 seconds.", bare) == []
    assert agent_mod._time_claims(
        "Applied the cinematic look: trimmed to 0.1–18.2 s and added four gentle off-centre zooms (1.22x) on each "
        "sentence — 0.4–3.2 s, 4.2–7.6 s, 8.4–12.0 s and 13.0–17.5 s.", bare) == ["add_zoom:zoom:0.4-3.2"]


# ─────────────────────────────────────────────────────────────
# Phase 6: the loop (a scripted model, no server)
# ─────────────────────────────────────────────────────────────
def _scripted(steps):
    """A chat function for agent.run that plays `steps` (ChatTurns) and records what it was asked."""
    seen = []

    def chat(task, messages, tool_schemas, **kw):
        seen.append({"messages": list(messages), "tool_choice": kw.get("tool_choice"), "tools": tool_schemas})
        return steps.pop(0) if steps else clients.ChatTurn(text="", meta={"label": "script"})

    return chat, seen


def test_looks() -> None:
    """A whole-video look: the intent, the plan, and the three promises it must keep."""
    # 1. What counts as a whole-video request, and which look it points at.
    assert looks.of("edit this video with great visuals") == "cinematic"
    assert looks.of("i want a very good edited video") == "cinematic"       # "good" asks for the strong pass
    assert looks.of("i want a very good edited video, make it look great") == "cinematic"
    assert looks.of("make it look professional") == "clean"
    assert looks.of("keep it simple") == "clean"
    assert looks.of("make it energetic") == "punchy"
    assert looks.of("این ویدیو رو قشنگ ادیت کن") == "cinematic"
    assert looks.of("give this video the punchy look") == "punchy"          # the panel's one-click pass
    assert looks.of("this clip is boring, fix it") == "clean"
    assert looks.of("add a zoom from 2 to 4 seconds") is None, "a concrete request is not a whole pass"
    assert looks.of("fix the caption at 3 seconds") is None
    assert looks.of("drop the music") is None

    p = project()
    # 2. Every look cuts the dead air and puts one zoom on each sentence; punchy hits the opening harder and moves
    #    each zoom off centre, clean stays centred and gentler.
    clean_ops, clean_note = looks.plan(p, 8, "clean")
    punch_ops, punch_note = looks.plan(p, 8, "punchy")
    assert clean_ops[0]["op"] == punch_ops[0]["op"] == "set_trim"
    # 0.2 s of air before the first word is already tight, so the head is left alone and only the tail is cut;
    # the calm look keeps more of it than the punchy one.
    assert clean_ops[0]["args"] == {"start": 0.0, "end": 7.85} and punch_ops[0]["args"] == {"start": 0.0, "end": 7.7}, (clean_ops[0], punch_ops[0])
    late = project()
    late["captions"][0]["start"] = 1.2
    late["captions"][0]["words"] = [{"id": "w1", "text": "hello", "start": 1.2, "end": 1.6},
                                    {"id": "w2", "text": "there", "start": 1.6, "end": 2.0}]
    late_ops, _ = looks.plan(late, 8, "cinematic")
    assert late_ops[0]["args"]["start"] == 0.9, late_ops[0]   # 1.2 s of air, minus the cinematic head of 0.3 s
    clean_zooms = [o["args"] for o in clean_ops if o["op"] == "add_zoom"]
    punch_zooms = [o["args"] for o in punch_ops if o["op"] == "add_zoom"]
    assert len(clean_zooms) == len(punch_zooms) == 3, (clean_zooms, punch_zooms)
    assert punch_zooms[0]["amount"] > punch_zooms[1]["amount"], "the opening sentence gets the hook's punch"
    assert {z["fx"] for z in punch_zooms} == {0.34, 0.66} and {z["fx"] for z in clean_zooms} == {0.5}
    assert all(z["amount"] < q["amount"] for z, q in zip(clean_zooms, punch_zooms)), "clean is the gentler one"
    assert clean_note["said"].startswith("Clean look:") and clean_note["zooms"] == 3

    # 3. Applying it really changes the project, and a second pass refuses instead of stacking zooms.
    once, summary, changed = looks.apply(p, duration=8, look="clean")
    assert "trim" in changed and len([c for c in changed if c.startswith("zoom:")]) == 3, changed
    assert once["edit"]["trimEnd"] == 7.85 and len(once["edit"]["zooms"]) == 3, once["edit"]
    try:
        looks.apply(once, duration=8, look="clean")
        raise AssertionError("a second pass stacked zooms on the first")
    except ops.OpError as exc:
        assert "Nothing to do" in str(exc), exc

    # 3b. An already-zoomed project still takes the look: the zooms keep their place and lose the old framing and
    #     strength, so "give this video the cinematic look" is not answered with "nothing to do".
    shaped = project(zooms=[{"start": 0.4, "end": 3.2, "amount": 0.35, "scale": 1.35},
                            {"start": 3.4, "end": 5.0, "amount": 0.35, "scale": 1.35}])
    reshaped, summary, changed = looks.apply(shaped, duration=8, look="cinematic")
    got = [(z["start"], z["end"], z["amount"], z.get("fx")) for z in reshaped["edit"]["zooms"]]
    assert (0.4, 3.2, 0.22, 0.34) in got and (3.4, 5.0, 0.22, 0.66) in got, got
    assert "reframed" in summary, summary
    # ... and once it has the look, a second pass has nothing left to reframe.
    try:
        looks.apply(reshaped, duration=8, look="cinematic")
        raise AssertionError("the look reframed the same zooms twice")
    except ops.OpError as exc:
        assert "Nothing to do" in str(exc), exc

    # 4. Music is turned down only when the project has some, and never invented.
    quiet = project()
    assert not [o for o in looks.plan(quiet, 8, "punchy")[0] if o["op"] == "set_music"]
    loud = project()
    loud["tracks"] = [{"id": "m1", "path": str(_audio()), "kind": "music", "start": 0, "trimIn": 0, "duration": 8,
                       "mediaDuration": 2, "volume": 1.0, "muted": False}]
    planned, note = looks.plan(loud, 8, "punchy")
    assert note["music"] == 0.16 and [o["args"]["volume"] for o in planned if o["op"] == "set_music"] == [0.16]

    # 5. Without captions there is no rhythm to find: a clear message, not a silent nothing.
    blind = project()
    blind["captions"] = []
    planned, note = looks.plan(blind, 8, "punchy")
    assert [o for o in planned if o["op"] == "add_zoom"] == []
    assert "Transcribe the video" in note["said"] and note["zooms"] == 0
    # The grade does not need captions, and a vague request should still leave the picture better: only the cut and
    # the zooms wait for the transcript.
    graded, said, changed = looks.apply(blind, duration=8, look="punchy")
    assert graded["edit"]["look"] == "punch" and graded["edit"]["lookStrength"] == 0.75, graded["edit"]
    assert graded["edit"]["zooms"] == [] and "Transcribe the video" in said, said
    assert "look=punch" in changed, changed


def test_holistic() -> None:
    """The request the user really makes: "edit this video with great visuals", with no concrete change in it."""
    p = project()

    def tool_turn(*calls):
        return clients.ChatTurn(tool_calls=[{"id": f"c{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(calls)],
                                finish_reason="tool_calls", meta={"label": "script"})

    chat, seen = _scripted([tool_turn(("plan_edit", {"look": "punchy"})), tool_turn(("apply_look", {"look": "punchy", "intensity": 1.2})),
                            clients.ChatTurn(text="", meta={"label": "script"}),
                            clients.ChatTurn(text="Did the punchy pass: trimmed the ends and put a zoom on each sentence.",
                                             meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "edit this video with great visuals", chat=chat)
    told = seen[0]["messages"][0]["content"]
    assert "whole-video pass" in told and "cinematic" in told, told[:400]      # the words point at the cinematic look
    steps = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    assert steps and "zoom" in steps[0]["content"] and "keep" in steps[0]["content"], steps
    applied = [o for o in out["ops"] if o["ok"]]
    assert [o["tool"] for o in applied] == ["apply_look"], out["ops"]   # plan_edit changes nothing, so it is not an op
    assert out["after"]["edit"]["trimEnd"] < 8 and len(out["after"]["edit"]["zooms"]) == 3, out["after"]["edit"]
    assert out["verification"]["diff"]["not_applied"] == [] and out["verification"]["model"]["accepted"] is True
    assert out["reply"].startswith("Did the punchy pass")
    assert p["edit"]["zooms"] == [] and p["edit"]["trimEnd"] == 8.0, "the open project must not be touched"

    # A model that answers a whole-video request with words and no tool call: the pass still happens, through the
    # same tool path, and the reply says what was done.
    prose_only = clients.ChatTurn(text="I would cut the ends and add gentle zooms.", meta={"label": "script"})
    chat, seen = _scripted([prose_only, clients.ChatTurn(text="I would cut the ends and add gentle zooms.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "edit this video with great visuals", chat=chat)
    assert [o["tool"] for o in out["ops"]] == ["apply_look"] and out["ops"][0]["ok"], out["ops"]
    assert len(out["after"]["edit"]["zooms"]) == 3 and out["after"]["edit"]["trimEnd"] <= 8
    assert out["reply"].startswith("Cinematic look:") and "zoom" in out["reply"], out["reply"]
    assert out["verification"]["diff"]["not_applied"] == [], out["verification"]["diff"]

    # ... but a question about the edit is answered, not applied.
    asked = clients.ChatTurn(text="I would trim the ends and zoom each sentence.", meta={"label": "script"})
    chat, seen = _scripted([asked, clients.ChatTurn(text="I would trim the ends and zoom each sentence.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "how would you edit this video?", chat=chat)
    assert out["after"] == p and out["ops"] == [] and out["verification"]["diff"]["changed"] == []

    # The plan alone changes nothing, and it is what the model sees before deciding.
    dry = copy.deepcopy(p)
    turn = tools.Turn(project=dry, duration=8)
    planned = tools.call("plan_edit", json.dumps({"look": "cinematic"}), turn)
    assert planned["ok"] and len(planned["steps"]) >= 2, planned
    assert dry == p and turn.project == p, "plan_edit must be read only"

    # A model that stops at the plan and describes it in words would leave the person with the same video, so the
    # pass is applied anyway, through the same tool path.
    chat, seen = _scripted([tool_turn(("plan_edit", {"look": "cinematic"})), clients.ChatTurn(text="", meta={"label": "script"}),
                            clients.ChatTurn(text="The cinematic pass would cut the ends and zoom each sentence.",
                                             meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "make it cinematic", chat=chat)
    assert [o["tool"] for o in out["ops"]] == ["apply_look"] and out["ops"][0]["ok"], out["ops"]
    assert len(out["after"]["edit"]["zooms"]) == 3 and out["verification"]["diff"]["not_applied"] == []
    assert out["verification"]["model"]["accepted"] is True, out["verification"]["model"]
    assert out["reply"].startswith("Cinematic look:"), out["reply"]
    planned_msg = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    assert planned_msg and "Cinematic look" in planned_msg[0]["content"], planned_msg


def test_preview_reply() -> None:
    """A reply that reports a preview is only allowed to when the turn really wrote one: a preview is a file the
    person goes looking for, and the project diff cannot catch a claim about it."""
    p = project()
    keeps = [
        "The preview settings are saved in the project.",         # the settings case the guard must never touch
        "Saved the export settings of the video.",
        "I made the video 1.25x faster.",                         # a speed report, not a file
        "The preview is not ready yet.",
        "تنظیمات پیش‌نمایش ذخیره شد.",
        "The export settings are 1080p at 30 fps.",
        "The preview shows the zoom at 2-4 s.",
        "I could not render the preview.",
        "پیش‌نمایش آماده نشد.",
        "نمی‌توانم پیش‌نمایش بسازم.",
        "The preview player is on the right of the frame.",
    ]
    for text in keeps:
        assert agent_mod._preview_truth(text, False) == text, text
    drops = [
        "Added a zoom at 2-4 s and rendered a preview.",          # the zoom half is true and stays
        "Created a preview for you.",
        "Here is the preview.",
        "The preview is in the chat below.",
        "Rendered a preview.",
        "The preview is here.",
        "I exported the video for you.",
        "پیش‌نمایش را تولید کردم.",
        "پیش‌نمایش بدون صدا آماده است.",
        "پیش‌نمایش را گرفتم.",
        "پیش‌نمایش آماده است.",
        "پیش‌نمایش را ساختم.",
        "پیش‌نمایش آماده است، ببین.",
    ]
    for text in drops:
        assert agent_mod._preview_truth(text, False) != text, text
    assert agent_mod._preview_truth("Added a zoom at 2-4 s and rendered a preview.", False) == "Added a zoom at 2-4 s."
    assert agent_mod._preview_truth("The zoom is 2-4 s and the preview is saved.", False) == "The zoom is 2-4 s."
    # A true clause next to a false one survives on its own.
    assert agent_mod._preview_truth("I did not change the zoom, but the preview is ready.", False) == "I did not change the zoom."
    assert agent_mod._preview_truth("Added a zoom at 2-4 s and rendered a preview.", True).endswith("rendered a preview.")

    def tool_turn(*calls):
        return clients.ChatTurn(tool_calls=[{"id": f"c{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(calls)],
                                finish_reason="tool_calls", meta={"label": "script"})

    # The words alone: no file, so the sentence is dropped and the turn is not accepted as written.
    chat, _seen = _scripted([clients.ChatTurn(text="Rendered a preview for you.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "render a preview", chat=chat)
    assert out["reply"] == "I did not render a preview this time." and out["ops"] == [], out["reply"]
    assert out["verification"]["model"]["accepted"] is False and out["verification"]["model"]["preview"] is False

    # The tool really runs: the file is there, and the sentence stays.
    chat, _seen = _scripted([tool_turn(("render_preview", {})), clients.ChatTurn(text="", meta={"label": "script"}),
                             clients.ChatTurn(text="Rendered a preview for you.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "render a preview", chat=chat)
    assert [t["tool"] for t in out["trace"] if t["ok"]] == ["render_preview"], out["trace"]
    assert out["verification"]["model"]["preview"] is True and out["verification"]["model"]["accepted"] is True
    made = re.search(r"agent_preview_[A-Za-z0-9_]+\.mp4", out["trace"][0]["summary"])
    assert made and (Path(tools.CACHE_DIR) / "agent" / "previews" / made.group(0)).is_file(), out["trace"][0]


def test_loop() -> None:
    p = project()

    def tool_turn(*calls):
        return clients.ChatTurn(tool_calls=[{"id": f"c{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(calls)],
                                finish_reason="tool_calls", meta={"label": "script"})

    chat, seen = _scripted([tool_turn(("add_zoom", {"start": 2, "end": 4})), clients.ChatTurn(text="", meta={"label": "script"}),
                            clients.ChatTurn(text="Added a zoom from 2 to 4 seconds.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "add a zoom from 2 to 4 seconds", chat=chat)
    assert [c["tool"] for c in out["ops"] if c["ok"]] == ["add_zoom"], out["ops"]
    assert len(out["after"]["edit"]["zooms"]) == 1 and len(out["verification"]["diff"]["changed"]) == 1
    assert out["verification"]["diff"]["not_applied"] == [] and out["verification"]["shape"]["ok"]
    assert out["reply"] == "Added a zoom from 2 to 4 seconds."
    assert seen[-1]["tool_choice"] == "none", "the final pass must forbid tools"
    assert p["edit"]["zooms"] == [], "the open project must not be touched"

    # A refused edit: the model is told, says so honestly.
    chat, seen = _scripted([tool_turn(("add_zoom", {"start": 30, "end": 33})), clients.ChatTurn(text="", meta={"label": "script"}),
                            clients.ChatTurn(text="I could not add that zoom: 30-33 s is outside the video.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "zoom 30 to 33", chat=chat)
    assert out["ops"] and not out["ops"][0]["ok"] and out["after"] == p
    assert "could not" in out["reply"] and out["verification"]["diff"]["changed"] == []

    # A reply that claims an edit without making it: replaced, nothing applied.
    chat, seen = _scripted([clients.ChatTurn(text="", meta={"label": "script"}),
                            clients.ChatTurn(text="Done, I added a zoom from 2 to 4 seconds.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "add a zoom from 2 to 4 seconds", chat=chat)
    assert out["ops"] == [] and out["after"] == p
    assert out["verification"]["diff"]["changed"] == [] and out["verification"]["model"]["accepted"] is False
    assert out["reply"].lower().startswith("nothing was changed"), out["reply"]

    # A question: read_project, then an answer that reports the count.
    two = project(zooms=[{"start": 1, "end": 2, "amount": 0.4}, {"start": 4, "end": 5, "amount": 0.4}])
    chat, seen = _scripted([tool_turn(("read_project", {})), clients.ChatTurn(text="", meta={"label": "script"}),
                            clients.ChatTurn(text="There are 2 zooms.", meta={"label": "script"})])
    out = agent_mod.run(two, 8, str(_video()), "how many zooms?", chat=chat)
    tool_msgs = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1 and "Zooms (2)" in tool_msgs[0]["content"], tool_msgs
    assert out["after"] == two and not out["verification"]["diff"]["changed"] and "2 zooms" in out["reply"]

    # look_at attaches the picture to the next message.
    chat, seen = _scripted([tool_turn(("look_at", {"t": 2})), clients.ChatTurn(text="", meta={"label": "script"}),
                            clients.ChatTurn(text="The face is centred.", meta={"label": "script"})])
    out = agent_mod.run(p, 8, str(_video()), "is the face centred at 2 s?", chat=chat, with_frame=False)
    assert any(isinstance(m.get("content"), list) for m in seen[1]["messages"]), "the look_at picture must ride along"
    assert out["reply"] == "The face is centred."

    # Bounded: a model that calls tools forever stops at MAX_ROUNDS.
    forever = [tool_turn(("read_project", {})) for _ in range(12)]
    chat, seen = _scripted(forever)
    out = agent_mod.run(p, 8, str(_video()), "loop", chat=chat)
    assert len([s for s in seen if s["tool_choice"] != "none"]) == agent_mod.MAX_ROUNDS
    assert out["ops"] == []

    # No route: a clear error, not a crash.
    saved = {t: store.get_routes()[t] for t in ("agent", "thumbtext")}
    try:
        for t in ("agent", "thumbtext"):
            store.set_route(t, {"source": "auto"})
        real_pick = router.pick_local
        router.pick_local = lambda task, language=None: None
        try:
            agent_mod.run(p, 8, str(_video()), "hi")
            raise AssertionError("no route but the turn ran")
        except agent_mod.AgentError:
            pass
        finally:
            router.pick_local = real_pick
    finally:
        for t, r in saved.items():
            store.set_route(t, r)


def test_memory() -> None:
    root = TMP / "mem"
    v = str(_video())
    memory.remember(v, "prefers short zooms", root=root)
    memory.acceptance(v, "add a zoom", "Added a zoom 2-4", root=root)
    memory.remember(str(TMP / "other.mp4"), "another video", root=root)
    items = memory.recall(v, root=root)
    assert [i["kind"] for i in items] == ["note", "acceptance"] and len({i["id"] for i in items}) == 2
    assert "prefers short zooms" in memory.as_prompt(v, root=root) and "other video" not in memory.as_prompt(v, root=root)
    assert memory.forget(v, items[0]["id"], root=root) == 1 and len(memory.recall(v, root=root)) == 1
    for n in range(340):
        memory.remember(v, f"note {n}", root=root)
    assert len(memory.path_for(root).read_text(encoding="utf-8").splitlines()) <= memory.MAX_LINES


# ─────────────────────────────────────────────────────────────
# Phase 6: the HTTP endpoints, on the real app in a thread
# ─────────────────────────────────────────────────────────────
def test_api() -> None:
    """The endpoints on a real FastAPI app in a thread: the real app for the parts that need no model."""
    import uvicorn
    from fastapi import FastAPI

    drafts = TMP / "drafts"
    turns = TMP / "turns_cache"
    mem_root = TMP / "mem_api"

    def fake_run(prj, duration, video_path, message, **kw):
        if "refuse" in message:
            raise agent_mod.AgentError("No model is set up for 'agent'.")
        after, _, keys = ops.add_zoom(prj, 2, 4)
        return {"reply": "Added a zoom from 2 to 4 seconds.", "ops": [{"tool": "add_zoom", "ok": True, "summary": "Added"}],
                "after": after, "verification": {"shape": verify.check(after, duration=duration), "diff": verify.diff(prj, after, keys)},
                "model": "script", "seconds": 0.01, "trace": []}

    from fastapi import HTTPException

    def resolve(raw: str) -> Path:
        """The real guard's rule, narrowed to this test's folder: outside it is refused, missing means missing."""
        q = Path(raw).expanduser().resolve()
        if TMP.resolve() not in q.parents:
            raise HTTPException(status_code=403, detail="Media file outside the studio's folders")
        if not q.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        return q

    site_server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSite)
    threading.Thread(target=site_server.serve_forever, daemon=True).start()
    from agent import covers as covers_mod

    router_ = agent_api.build_router(sync_broadcast=lambda *a: None, safe_task_id=lambda i, p="t": i or p,
                                     resolve_media_path=resolve, owner_only=lambda: None, cache_dir=turns,
                                     drafts_dir=drafts, memory_root=mem_root, run=fake_run,
                                     site=covers_mod.Site(f"http://127.0.0.1:{site_server.server_address[1]}"))

    import drafts as drafts_api

    app = FastAPI()
    app.include_router(router_)
    app.include_router(drafts_api.build_router(owner_only=lambda: None, drafts_dir=drafts))
    port = 18781
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base + "/openapi.json", timeout=1, trust_env=False).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    c = httpx.Client(base_url=base, timeout=30, trust_env=False)
    saved = store.SETTINGS_PATH
    store.SETTINGS_PATH = TMP / "api_settings.json"
    fake_base = start_fake()
    real_base, real_model = route.BASE_URL, route.MODEL
    try:
        route.BASE_URL, route.MODEL = fake_base, "inkling-2-mini"
        made = c.post("/api/agent/route/init").json()
        assert made["probe"]["ok"] and made["probe"]["has_model"], made
        assert c.post("/api/agent/route/init").json()["created"] is False
        health = c.get("/api/agent/health").json()
        assert health["probe"]["ok"] and health["route"]["ok"], health

        other_base = start_fake()
        other = store.add_provider({"name": "Other local server", "protocol": "openai", "base_url": other_base})
        store.set_route("agent", {"source": "provider", "provider_id": other["id"], "model": "inkling-2-mini"})
        route.BASE_URL = "http://127.0.0.1:1/v1"
        health = c.get("/api/agent/health").json()
        assert health["probe"]["ok"] and health["route"]["label"].startswith("Other local server"), health
        route.BASE_URL = fake_base

        p = project()
        r = c.post("/api/agent/chat", json={"project": p, "duration": 8, "message": "add a zoom from 2 to 4 seconds"})
        assert r.status_code == 200, r.text
        turn = r.json()
        assert turn["id"].startswith("t_") and len(turn["after"]["edit"]["zooms"]) == 1 and turn["reply"].startswith("Added"), turn
        got = c.get(f"/api/agent/turns/{turn['id']}").json()
        assert got["message"] == "add a zoom from 2 to 4 seconds" and len(got["after"]["edit"]["zooms"]) == 1
        assert c.get("/api/agent/turns/t_zzzz").status_code == 404
        applied = c.post(f"/api/agent/turn/{turn['id']}/apply").json()
        assert applied["draft_id"].startswith("d_"), applied
        data = json.loads((drafts / f"{applied['draft_id']}.json").read_text(encoding="utf-8"))
        assert set(data) == {"id", "name", "video_path", "created", "updated", "duration", "summary", "project"}, set(data)
        assert data["summary"]["subtitles"] == 3 and len(data["project"]["edit"]["zooms"]) == 1
        listed = c.get("/api/drafts").json()
        assert any(d["id"] == applied["draft_id"] for d in listed), listed
        served = c.get(f"/api/drafts/{applied['draft_id']}").json()
        assert len(served["project"]["edit"]["zooms"]) == 1 and served["missing"] == []
        assert c.get(f"/api/agent/turns/{turn['id']}").json()["applied_draft"] == applied["draft_id"]
        assert c.post(f"/api/agent/turn/{turn['id']}/discard").json()["ok"]
        assert c.get(f"/api/agent/turns/{turn['id']}").status_code == 404
        bad = c.post("/api/agent/chat", json={"project": p, "duration": 8, "message": "refuse"})
        assert bad.status_code == 503 and "No model" in bad.json()["detail"], bad.text
        assert c.post("/api/agent/chat", json={"duration": 8, "message": "x"}).status_code == 422
        # A path outside the studio's folders is refused before any turn is taken (the real guard sends 403).
        assert c.post("/api/agent/chat", json={"project": p, "message": "x", "video_path": "/etc/passwd"}).status_code in (403, 404)
        memory.remember(str(_video()), "prefers short zooms", root=mem_root)
        items = c.get("/api/agent/memory", params={"video": str(_video())}).json()["items"]
        assert items and items[0]["text"] == "prefers short zooms", items
        assert c.delete("/api/agent/memory").status_code == 422
        assert c.delete("/api/agent/memory", params={"video": str(_video())}).json()["removed"] == 1
        assert c.get("/api/agent/memory", params={"video": str(_video())}).json()["items"] == []

        # Covers: drawn into the cache folder, served by path, and published through the site's code flow.
        r = c.post("/api/agent/cover", json={"headline": "خواب بهتر", "kicker": "درس تازه", "accent": "ink"})
        assert r.status_code == 200, r.text
        cover = r.json()
        assert cover["id"].startswith("c_") and _png_size(Path(cover["path"])) == (1600, 1000), cover
        assert cover["url"].startswith("/api/media/stream?path=") and Path(cover["path"]).is_file()
        assert c.post("/api/agent/cover", json={"headline": "  "}).status_code == 422
        assert c.post("/api/agent/cover/plan", json={"brief": "a lesson about sleep"}).json()["plans"] == []   # no thumbtext route
        assert c.post("/api/agent/cover/plan", json={"brief": " "}).status_code == 422
        state = c.get("/api/agent/site").json()
        assert state["signed_in"] is False and state["site"].startswith("http://127.0.0.1:"), state
        assert c.post(f"/api/agent/cover/{cover['id']}/upload", json={}).status_code == 400      # not signed in yet
        assert c.post("/api/agent/cover/c_zzzzzzzzzz/upload", json={}).status_code == 404
        assert c.post("/api/agent/site/code", json={"email": "someone@example.com"}).json()["ok"]
        assert c.post("/api/agent/site/code", json={"email": "nope"}).status_code == 400
        assert c.post("/api/agent/site/verify", json={"email": "someone@example.com", "code": "000000"}).status_code == 400
        assert c.post("/api/agent/site/verify", json={"email": "someone@example.com", "code": "123456"}).json()["signed_in"]
        sent = c.post(f"/api/agent/cover/{cover['id']}/upload", json={"name": "cover-sleep.png"}).json()
        assert sent["media"]["id"].startswith("m_") and sent["cover_id"] == cover["id"], sent
        assert "cover-sleep.png" in FakeSite.uploads[-1]["name"], FakeSite.uploads[-1]
        assert c.post("/api/agent/site/signout").json()["signed_in"] is False
        # A turn file that is valid JSON but not a turn is damaged, not a 500.
        (turns / "agent" / "turns" / "t_aaaaaaaaaa.json").write_text("[1,2,3]", encoding="utf-8")
        assert c.get("/api/agent/turns/t_aaaaaaaaaa").status_code == 422
        assert uvicorn is not None

        # Everything that writes is behind the owner gate, including discarding a turn and drawing a cover.
        from fastapi import HTTPException as _HTTPException

        def owner_only_strict() -> None:
            raise _HTTPException(status_code=403, detail="Only the owner can do that")

        strict = FastAPI()
        strict.include_router(agent_api.build_router(sync_broadcast=lambda *a: None, safe_task_id=lambda i, p="t": i or p,
                                                      resolve_media_path=resolve, owner_only=owner_only_strict, cache_dir=turns,
                                                      drafts_dir=drafts, memory_root=mem_root, run=fake_run))
        port_strict = 18782
        server_strict = uvicorn.Server(uvicorn.Config(strict, host="127.0.0.1", port=port_strict, log_level="error"))
        threading.Thread(target=server_strict.run, daemon=True).start()
        try:
            s2 = httpx.Client(base_url=f"http://127.0.0.1:{port_strict}", timeout=30, trust_env=False)
            for _ in range(100):
                try:
                    if s2.get("/openapi.json", timeout=1).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.1)
            assert s2.post(f"/api/agent/turn/{turn['id']}/discard").status_code == 403
            assert s2.post("/api/agent/cover", json={"headline": "x"}).status_code == 403
            assert s2.post("/api/agent/route/init").status_code == 403
            assert s2.get("/api/agent/health").status_code == 200       # reading is still open
        finally:
            server_strict.should_exit = True
    finally:
        site_server.should_exit = True
        site_server.server_close()
        route.BASE_URL, route.MODEL = real_base, real_model
        store.SETTINGS_PATH = saved
        server.should_exit = True


def main() -> None:
    for name, fn in [
        ("route", test_route), ("chat_tools (fake)", test_chat_tools_fake), ("chat_tools (live)", test_chat_tools_live),
        ("ops", test_ops), ("verify", test_verify), ("phrasebook", test_phrasebook), ("tools", test_tools),
        ("preview", test_preview), ("preview reply", test_preview_reply), ("cover", test_cover), ("covers", test_covers), ("claims", test_claims_are_directional),
        ("time claims", test_time_claims),
        ("looks", test_looks), ("holistic", test_holistic),
        ("loop", test_loop), ("memory", test_memory),
    ]:
        fn()
        print("ok", name)
    test_api()
    print("ok api")
    shutil.rmtree(TMP, ignore_errors=True)
    print("agent checks passed")


if __name__ == "__main__":
    setup_module()
    try:
        main()
    finally:
        teardown_module()
