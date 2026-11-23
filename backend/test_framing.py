# -*- coding: utf-8 -*-
"""Checks for the framing plan (auto/framing.py) and the zoom drawing it relies on (effects.zoom_moment_filters).

Run: python3 backend/test_framing.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import effects  # noqa: E402
from auto import framing  # noqa: E402


def speech(n: int = 30, step: float = 4.0, gap_every: int = 3):
    """`n` subtitles of 3 s; every `gap_every`-th follows a 0.6 s pause, the others 0.1 s."""
    lines, t = [], 2.0
    for i in range(n):
        lines.append((t, t + 3.0))
        t += 3.0 + (0.6 if i % gap_every == gap_every - 1 else 0.1)
    return lines


def on_screen(a, b, cuts):
    return framing._on_screen(a, b, cuts)


def test_candidates_are_weighted() -> None:
    lines = [(2.0, 5.0), (5.1, 8.0), (8.7, 11.0)]
    cands = framing.candidates(lines, [(6.0, 6.5), (7.0, 7.1)], [(9.0, 12.0)], 0.0, 40.0)
    kinds = {(round(t, 2), w, k) for t, w, k in cands}
    assert (6.5, 3, "seam") in kinds and not any(k == "seam" and abs(t - 7.1) < 1e-6 for t, _, k in cands), kinds     # a 0.1 s cut does not jump visibly
    assert (9.4, 4, "hidden") in kinds                                              # inside the full-screen picture
    assert (8.7, 2, "sentence") in kinds and (5.1, 1, "sentence") in kinds          # a sentence after a pause weighs more than one that follows at once
    assert [c[0] for c in cands] == sorted(c[0] for c in cands)


def test_shots_last_between_min_and_max_on_screen() -> None:
    lines = speech(40)
    t_end = lines[-1][1] + 0.7
    cuts = [(20.0, 22.5), (47.0, 49.0), (88.0, 90.0)]
    for style, cfg in framing.STYLES.items():
        zooms, rep = framing.plan(lines, cuts, [], [], 2.0, t_end, style=style)
        sw = framing.schedule(framing.candidates(lines, cuts, [], 2.0, t_end), cuts, 2.0, t_end, cfg["min_shot"], cfg["max_shot"])
        for (a, _), (b, _) in zip(sw, sw[1:]):
            shown = on_screen(a, b, cuts)
            assert shown >= cfg["min_shot"] - 1e-6, (style, a, b, shown)
            assert shown <= cfg["max_shot"] + 3.5, (style, a, b, shown)            # a forced late pick can run a sentence past the limit, no more
        assert rep["longest_shot"] <= cfg["max_shot"] + 3.5, (style, rep)
        # push-ins are short: each lasts between the style's own zoom limits, well under a wide shot
        lo, hi = cfg["zoom_shot"]
        shots = [z for z in zooms if z["kind"] == "shot"]
        assert shots and all(lo - 1e-6 <= on_screen(z["start"], z["end"], cuts) <= hi + 3.5 for z in shots), (style, shots[:3])
        assert hi <= cfg["max_shot"] * 0.56 and lo <= cfg["min_shot"] * 0.56                          # 45% shorter than a wide shot
        mean_zoom = sum(on_screen(z["start"], z["end"], cuts) for z in shots) / len(shots)
        assert mean_zoom < (cfg["min_shot"] + cfg["max_shot"]) / 2 * 0.75, (style, mean_zoom)
    # ... and there are more of them: against equal shots (the old rhythm) at least 30% more push-ins in the same video
    cfg = framing.STYLES["balanced"]
    old = framing.schedule(framing.candidates(lines, cuts, [], 2.0, t_end), cuts, 2.0, t_end, cfg["min_shot"], cfg["max_shot"])
    now = framing.plan(lines, cuts, [], [], 2.0, t_end)[1]["zoomed_shots"]
    assert now >= 1.3 * ((len(old) + 1) // 2), (now, len(old))
    calm = framing.plan(lines, cuts, [], [], 2.0, t_end, style="calm")[1]
    dyn = framing.plan(lines, cuts, [], [], 2.0, t_end, style="dynamic")[1]
    assert dyn["shots"] > calm["shots"] * 1.8, (calm["shots"], dyn["shots"])       # the styles really differ


def test_heaviest_candidate_wins_and_hides_the_switch() -> None:
    lines = speech(30)
    t_end = lines[-1][1] + 0.7
    cuts = [(30.0, 31.0)]
    zooms, rep = framing.plan(lines, cuts, [(29.0, 33.0)], [], 2.0, t_end, style="balanced")
    sw = framing.schedule(framing.candidates(lines, cuts, [(29.0, 33.0)], 2.0, t_end), cuts, 2.0, t_end, 4.5, 11.0)
    assert any(abs(t - 29.4) < 1e-6 and k == "hidden" for t, k in sw), sw           # a picture on screen hides a switch: it is used
    assert rep["hidden_switches"] >= 1
    quick = [z for z in zooms if z["ramp_in"] == framing.QUICK or z["ramp_out"] == framing.QUICK]
    assert quick, "switches behind a picture or at a cut are eased quickly"
    assert all(z["ramp_in"] in (framing.HARD, framing.QUICK, framing.SOFT) for z in zooms)
    # No zoom a viewer can be watching snaps: only the first and last frame of the video may switch at once.
    assert all(z["ramp_in"] > framing.HARD or abs(z["start"] - 2.0) < 0.05 for z in zooms), zooms
    assert all(z["ramp_out"] > framing.HARD or abs(z["end"] - t_end) < 0.05 for z in zooms), zooms


def test_pattern_and_overlaps() -> None:
    lines = speech(40)
    t_end = lines[-1][1] + 0.7
    zooms, rep = framing.plan(lines, [(20.0, 22.0)], [], [], 2.0, t_end)
    shots = [z for z in zooms if z["kind"] == "shot"]
    assert shots and abs(shots[0]["start"] - 2.0) < 0.01, shots[:1]                   # opens on a push-in
    assert abs(shots[0]["amount"] - framing.amount_for(1.15)) < 1e-6
    for a, b in zip(zooms, zooms[1:]):
        assert b["start"] >= a["end"] - 1e-6, (a, b)                                  # never two zooms at once (their growth would add up)
    assert 0.2 <= rep["zoom_share"] <= 0.55, rep                                      # short push-ins: a good part of the time, well under half of it
    assert len(zooms) <= framing.MAX_ZOOMS
    scales = {round(1.05 + z["amount"] * 0.4, 2) for z in shots}
    assert scales <= {1.15, 1.2, 1.25, 1.35} and len(scales) >= 3, scales              # every push-in is 15% to 35% into the picture
    assert all(framing.ZOOM_MIN <= v <= framing.ZOOM_MAX for st in framing.STYLES.values() for v in st["levels"] if v > 1.0)


def test_emphasis_zooms_stay_and_shots_make_room() -> None:
    lines = speech(40)
    t_end = lines[-1][1] + 0.7
    emphasis = [{"start": 30.0, "end": 33.0, "amount": 0.4, "why": "claim"}, {"start": 70.0, "end": 72.5, "amount": 0.28}]
    zooms, rep = framing.plan(lines, [], [], emphasis, 2.0, t_end)
    kept = [z for z in zooms if z["kind"] == "emphasis"]
    assert [(z["start"], z["end"]) for z in kept] == [(30.0, 33.0), (70.0, 72.5)] and kept[0]["why"] == "claim"
    for z in zooms:
        if z["kind"] == "shot":
            assert not any(z["start"] < e["end"] + 0.29 and z["end"] > e["start"] - 0.29 for e in emphasis), z
    for a, b in zip(zooms, zooms[1:]):
        assert b["start"] >= a["end"] - 1e-6


def test_face_anchor_and_close_up_cap() -> None:
    lines = speech(30)
    t_end = lines[-1][1] + 0.7
    zooms, rep = framing.plan(lines, [], [], [], 2.0, t_end, face={"fx": 0.65, "fy": 0.39, "bh": 0.5})
    assert all(z["fx"] == 0.65 and z["fy"] == 0.39 for z in zooms) and rep["anchor"] == [0.65, 0.39]
    none, rep0 = framing.plan(lines, [], [], [], 2.0, t_end)
    assert rep0["anchor"][0] == 0.5 and rep0["anchor"][1] < 0.5                        # unknown: toward the middle, a little above
    close, _ = framing.plan(lines, [], [], [], 2.0, t_end, face={"fx": 0.5, "fy": 0.4, "bh": 0.95})
    assert all(abs(1.05 + z["amount"] * 0.4 - framing.ZOOM_MIN) < 0.006 for z in close), close[:2]   # a presenter filling the frame gets the smallest push-in, 15%


def test_taste_scales_the_density_and_a_long_video_stays_within_the_limit() -> None:
    lines = speech(40)
    t_end = lines[-1][1] + 0.7
    base = framing.plan(lines, [], [], [], 2.0, t_end)[1]["shots"]
    more = framing.plan(lines, [], [], [], 2.0, t_end, zoom_scale=1.3)[1]["shots"]
    fewer = framing.plan(lines, [], [], [], 2.0, t_end, zoom_scale=0.6)[1]["shots"]
    assert more >= base > fewer, (more, base, fewer)          # short push-ins already use nearly every sentence start: more taste cannot add many
    long_lines = speech(400, gap_every=2)
    zooms, rep = framing.plan(long_lines, [], [], [], 2.0, long_lines[-1][1] + 0.7, style="dynamic")
    assert len(zooms) <= framing.MAX_ZOOMS and rep["min_shot"] > framing.STYLES["dynamic"]["min_shot"], rep   # too many for one export: shots are stretched


def test_zoom_is_drawn_toward_the_anchor() -> None:
    W, H = 320, 568
    src = f"color=c=black:s={W}x{H}:r=10:d=2,drawbox=x={int(.3 * W) - 4}:y={int(.4 * H) - 4}:w=8:h=8:c=white:t=fill"

    def dot(zooms, at):
        chain = effects.zoom_moment_filters(zooms, 0, W, H)[0]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", src, "-vf", chain, "-ss", str(at), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
        a = np.frombuffer(raw, dtype=np.uint8).reshape(H, W)
        ys, xs = np.where(a > 128)
        return xs.mean() / W, ys.mean() / H, xs.max() - xs.min() + 1

    x, y, size = dot([{"start": 0, "end": 2, "amount": 1, "ramp": 0.05, "fx": 0.3, "fy": 0.4}], 1.0)
    assert abs(x - 0.3) < 0.01 and abs(y - 0.4) < 0.01 and size >= 11, (x, y, size)           # the face stays put while it grows (+50%)
    x, y, _ = dot([{"start": 0, "end": 2, "amount": 1, "ramp": 0.05}], 1.0)
    assert abs(x - (0.5 + (0.3 - 0.5) * 1.5)) < 0.015, x                                      # no anchor: toward the middle of the frame
    x, y, size = dot([{"start": 1.5, "end": 2, "amount": 1}], 0.5)
    assert abs(x - 0.3) < 0.01 and size == 8                                                  # before the zoom nothing moves
    # a hard switch is at full size one frame after it starts; a slow ramp is not
    _, _, hard = dot([{"start": 0.5, "end": 2, "amount": 1, "ramp_in": 0.04, "fx": 0.5, "fy": 0.5}], 0.7)
    _, _, slow = dot([{"start": 0.5, "end": 2, "amount": 1, "ramp_in": 1.2, "fx": 0.5, "fy": 0.5}], 0.7)
    assert hard > slow, (hard, slow)


def test_presenter_search_without_a_person() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "blank.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=360x640:r=10:d=4", "-pix_fmt", "yuv420p", str(clip)], check=True)
        assert framing.find_presenter(clip, 0.0, 4.0, samples=4) is None                      # a test pattern has no person: zooms go toward the middle
    real = Path(__file__).resolve().parents[1] / "uploads" / "video_281b2d74.mp4"
    if real.is_file():
        face = framing.find_presenter(real, 1.0, 160.0, samples=5)
        assert face and 0.3 < face["fx"] < 0.9 and 0.2 < face["fy"] < 0.6 and face["hits"] >= 4, face


def test_chapters_are_gated_and_timed_after_the_cuts() -> None:
    from auto import brain, chapters

    lines = [{"start": 2.0 + 6.0 * i, "text": f"جمله {i}"} for i in range(30)]
    to_output = lambda t: t - 10.0 if t > 60 else t         # a 10 s cut at 50..60 s of the file  # noqa: E731
    answer = {"chapters": [{"line": 0, "title": "مقدمه"}, {"line": 2, "title": "too soon"}, {"line": 12, "title": " Basics. "}, {"line": 12, "title": "dup"}, {"line": 99, "title": "bad"},
                           {"line": 20, "title": "x"}, {"line": 25, "title": "Last part"}, {"line": 29, "title": "too close to the end"}]}
    orig = brain.ask_json
    brain.ask_json = lambda *a, **k: (answer, {"label": "fake"})
    try:
        out = chapters.make(lines, to_output, 170.0, "fa")
        assert [c["line"] for c in out["items"]] == [0, 12, 25], out                       # in order, 20 s apart, real lines, titles of 2+ letters
        assert out["items"][0]["t"] == 0.0 and out["items"][1]["title"] == "Basics"        # the list always opens at 0:00
        assert abs(out["items"][2]["t"] - (2.0 + 6.0 * 25 - 10.0)) < 0.11, out            # seconds of the finished video
        assert out["text"].splitlines()[0] == "0:00 مقدمه" and out["text"].splitlines()[1].startswith("1:") or out["text"].splitlines()[1].startswith("0:")
        assert chapters.make(lines, to_output, 40.0, "fa")["items"] == []                   # too short for chapters
        brain.ask_json = lambda *a, **k: (None, {"error": "down"})
        assert chapters.make(lines, to_output, 170.0, "fa")["error"] == "down"
        brain.ask_json = lambda *a, **k: ({"chapters": [{"line": 0, "title": "Only one"}]}, {})
        assert chapters.make(lines, to_output, 170.0, "fa")["items"] == []                  # one chapter is no list
    finally:
        brain.ask_json = orig
    assert chapters.as_text([{"t": 0, "title": "A"}, {"t": 3725, "title": "B"}]) == "0:00 A\n1:02:05 B"


def test_taste_zoom_scale_and_end_fade_and_subtitle_place() -> None:
    from auto import render, taste
    from auto.options import Options

    assert taste.zoom_scale([]) == 1.0 and taste.zoom_scale([{"kept": False}] * 2) == 1.0                         # too little evidence
    assert taste.zoom_scale([{"kept": False}] * 12) < 0.7 < 1.0 <= taste.zoom_scale([{"kept": True}] * 12) <= 1.2
    project = {"edit": {"vfadeOut": 0.6, "fadeOut": 0.6, "zooms": []}, "captions": [], "overlays": [], "tracks": []}
    payload = render.export_payload({**project, "preset": {}})[0]
    assert payload["vfade_out"] == 0.6 and payload["fade_out"] == 0.6
    assert Options.from_dict({"framing_style": "wild"}).framing_style == "balanced" and Options().chapters and Options().fade_out
    # subtitles sit 15 points lower than before (13% from the bottom instead of 28%)
    import json

    presets = json.loads((Path(__file__).resolve().parents[1] / "presets" / "default_presets.json").read_text(encoding="utf-8"))
    assert {p["position_from_bottom_pct"] for p in presets} == {13.0}, {p["position_from_bottom_pct"] for p in presets}
    from preset_manager import SubtitlePreset

    assert SubtitlePreset.__dataclass_fields__["position_from_bottom_pct"].default == 13.0
    from manual import looks

    assert looks.PLACES["normal"] == 13 and looks.PLACES["low"] < looks.PLACES["normal"] < looks.PLACES["middle"]


def test_subtitle_check_looks_where_the_subtitles_now_are() -> None:
    from auto import render

    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "bar.mp4"
        # black frame with a white bar near the bottom edge (below where subtitles used to sit)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=360x640:r=5:d=1,drawbox=x=0:y=590:w=360:h=36:c=white:t=fill", "-pix_fmt", "yuv420p", str(clip)], check=True)
        import cv2

        def whiteness(jpg):
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
            return float((img > 128).mean())

        near = render.subtitle_band(clip, 0.2, 13.0)
        old = render.subtitle_band(clip, 0.2, 28.0)
        assert whiteness(near) > 0.1 and whiteness(old) < 0.02, (whiteness(near), whiteness(old))        # the strip follows the subtitle position


def test_preview_proxy_makes_cuts_seek_fast() -> None:
    import time

    from fastapi.testclient import TestClient

    import api as app_module

    uploads = app_module.UPLOADS_DIR
    uploads.mkdir(parents=True, exist_ok=True)
    sparse = uploads / "proxy_test_sparse.mp4"
    dense = uploads / "proxy_test_dense.mp4"
    try:
        # 6 s of video with a keyframe every 150 frames (5 s), like a phone clip; and one with a keyframe every 0.5 s
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=6", "-f", "lavfi", "-i", "sine=f=440:d=6", "-c:v", "libx264", "-g", "150", "-keyint_min", "150",
                        "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(sparse)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=6", "-c:v", "libx264", "-g", "15", "-keyint_min", "15", "-pix_fmt", "yuv420p", str(dense)], check=True)
        client = TestClient(app_module.app)
        assert client.post("/api/media/proxy", json={"path": str(dense)}).json()["state"] in ("building", "native")
        for _ in range(60):
            state = client.post("/api/media/proxy", json={"path": str(dense)}).json()
            if state["state"] == "native":
                break
            time.sleep(0.2)
        assert state["state"] == "native", state                                              # a file that already seeks fast is left alone
        first = client.post("/api/media/proxy", json={"path": str(sparse)}).json()
        assert first["state"] in ("building", "ready"), first
        for _ in range(150):
            state = client.post("/api/media/proxy", json={"path": str(sparse)}).json()
            if state["state"] == "ready":
                break
            time.sleep(0.2)
        assert state["state"] == "ready" and state["url"].startswith("/api/media/stream"), state
        gap = app_module._keyframe_gap(Path(state["path"]))
        assert gap <= 0.4 and app_module._keyframe_gap(sparse) >= 3.0, (gap, app_module._keyframe_gap(sparse))   # a full picture at least every 0.4 s instead of every 5 s
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", state["path"]], capture_output=True, text=True).stdout)
        assert abs(dur - 6.0) < 0.1, dur                                                          # same length, so the timeline and the copy stay in step
        assert client.post("/api/media/proxy", json={"path": "/etc/passwd"}).status_code in (400, 403, 404)
    finally:
        for f in (sparse, dense):
            f.unlink(missing_ok=True)
        for f in app_module.PROXY_DIR.glob("*.mp4") if app_module.PROXY_DIR.is_dir() else []:
            f.unlink(missing_ok=True)


def test_cut_off_subtitles_are_measured() -> None:
    from auto import render

    preset = render.subtitle_preset("")
    word = "غذاهایشورغذاهایترشغذاهایچرب"
    cap = {"id": "x", "start": 1.0, "end": 3.0, "text": word, "words": [{"id": "w", "text": word, "start": 1.0, "end": 3.0}]}
    normal = {"id": "y", "start": 1.0, "end": 3.0, "text": "غذاهای شور", "words": [{"id": "a", "text": "غذاهای", "start": 1.0, "end": 2.0}, {"id": "b", "text": "شور", "start": 2.0, "end": 3.0}]}
    assert not render.subtitle_reaches_edge(normal, preset, 1080, 1920)
    assert render.subtitle_reaches_edge(cap, {**preset, "font_size": 300, "important_font_size": 300}, 1080, 1920)


def main() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("framing checks passed")


if __name__ == "__main__":
    main()
