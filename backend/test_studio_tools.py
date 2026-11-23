#!/usr/bin/env python3
"""Regression checks for the editing tools: timing maths, every effect/look/
voice preset as a real ffmpeg graph, full exports with music + layers, the
analyzer, the music-download allowlist and the home-network gate.

Run:  python3 backend/test_studio_tools.py
Needs ffmpeg; no network, GPU or running server.
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import analyzer  # noqa: E402
import effects  # noqa: E402
import music_library  # noqa: E402
import sharing  # noqa: E402
from editor import Timing, export_edit, probe_media  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="vs_tools_"))


def _make_clip() -> Path:
    """6s 320x568 test clip: moving picture, a tone for 2s, 1.5s silence, tone again."""
    clip = TMP / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=320x568:rate=30:duration=6",
         "-f", "lavfi", "-i",
         "sine=f=300:d=6,volume='if(between(t,2,3.5),0,1)':eval=frame",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(clip)],
        check=True,
    )
    return clip


def _make_tone(path: Path, seconds: float = 10) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=f=660:d={seconds}",
                    "-c:a", "libmp3lame", str(path)], check=True)
    return path


def _run_graph(vf: str | None = None, af: str | None = None, clip: Path | None = None) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y", "-t", "1", "-i", str(clip)]
    if vf:
        cmd += ["-filter_complex", f"[0:v]{vf}[v]", "-map", "[v]"]
    else:
        cmd += ["-map", "0:v"]
    if af:
        cmd += ["-af", af]
    cmd += ["-map", "0:a", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"{vf or af}\n{proc.stderr[-600:]}"


def test_timing() -> None:
    edit = {"trim_start": 1, "trim_end": 11, "cuts": [[3, 4], [3.5, 5], [8, 9]], "speed": 2,
            "freezes": [{"at": 6, "duration": 1.5}]}
    t = Timing(edit, 20)
    # 10s kept, 2s + 1s cut (overlapping cuts merged) → 7s / 2x = 3.5s, +1.5 freeze.
    assert abs(t.base - 3.5) < 1e-6, t.base
    assert abs(t.final - 5.0) < 1e-6, t.final
    # Source 6s: 5s into trim, minus 2s cut, at 2x → 1.5s (freeze sits exactly there).
    assert abs(t.map_time(6) - 1.5) < 1e-6
    # Source 10s: 9s in, minus 3s of cuts, at 2x → 3.0s, plus the 1.5s hold before it.
    assert abs(t.map_time(10) - 4.5) < 1e-6, t.map_time(10)
    # A moment inside a cut maps to the cut's start.
    assert abs(t.map_time(3.7) - t.map_time(3)) < 1e-6
    assert len(t.junctions()) == 2
    boom = Timing({"trim_start": 0, "trim_end": 4, "playback": "boomerang"}, 10)
    assert abs(boom.final - 8) < 1e-6


def test_all_filters_build(clip: Path) -> None:
    for look in effects.LOOKS:
        for strength in (1.0, 0.5):
            chain = effects.look_filters(look, strength)
            if chain:
                _run_graph(",".join(chain), clip=clip)
    for fx in effects.VIDEO_EFFECTS:
        _run_graph(",".join(effects.video_effect_filters({fx: 0.7}, 320, 568, 1)), clip=clip)
    _run_graph(",".join(effects.adjust_filters({k: 0.5 for k in effects.DEFAULT_ADJUST})), clip=clip)
    for kind in effects.CUT_TRANSITIONS:
        chain = effects.cut_transition_filters(kind, [0.3, 0.7], 320, 568)
        if chain:
            _run_graph(",".join(chain), clip=clip)
    _run_graph(",".join(effects.zoom_moment_filters([{"start": 0.2, "end": 0.8, "amount": 1}], 0, 320, 568)), clip=clip)
    for preset in effects.AUDIO_PRESETS:
        chain = effects.audio_preset_filters(preset)
        if chain:
            _run_graph(af="aresample=48000," + ",".join(chain), clip=clip)
    # Garbage values are clamped, never passed through.
    assert effects.adjust_filters({"temperature": "evil;rm", "hue": float("nan")}) == []


def test_exports(clip: Path) -> None:
    music = _make_tone(TMP / "music.mp3")
    image = TMP / "dot.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x64",
                    "-frames:v", "1", str(image)], check=True)
    tracks = [{"path": str(music), "start": 1, "trim_in": 0.5, "volume": 0.5, "fade_in": 0.5,
               "duck": True, "fx": {"preset": "hall", "bass": 3}},
              {"path": str(music), "start": 3, "loop": True, "fx": {"preset": "nightcore"}}]
    layers = [{"path": str(image), "x": 30, "y": 30, "scale": 20, "start": 1, "end": 4,
               "rotation": 20, "fade_in": 0.3},
              {"kind": "video", "path": str(clip), "x": 70, "y": 70, "scale": 30, "start": 2,
               "end": 5, "trim_in": 1, "key_color": "#00ff00"}]
    cases = {
        "full": {"trim_start": 0.5, "trim_end": 5.5, "cuts": [[2.2, 3.2]], "speed": 1.25,
                 "look": "cinematic", "effects": {"grain": 0.5, "zoomin": 0.4},
                 "canvas": {"ratio": "1:1", "bg": "blur"}, "transition": "flash",
                 "freezes": [{"at": 4, "duration": 0.6}], "vfade_in": 0.3, "vfade_out": 0.3,
                 "zooms": [{"start": 1, "end": 2, "amount": 0.5}],
                 "audio_fx": {"preset": "deep", "normalize": True},
                 "texts": [{"text": "سلام دنیا", "x": 50, "y": 20, "size": 8, "start": 1, "end": 4,
                            "anim": "typewriter", "box": True, "font": "Vazirmatn"}]},
        "reverse": {"playback": "reverse"},
        "gif": {"trim_end": 2, "output": {"format": "gif", "resolution": "240"}},
        "mp3": {"output": {"format": "mp3"}},
    }
    for name, edit in cases.items():
        fmt = (edit.get("output") or {}).get("format", "mp4")
        out = TMP / f"out_{name}.{fmt}"
        export_edit(clip, out, edit, layers if name == "full" else [], 6.0,
                    tracks=tracks if name in ("full", "mp3") else [])
        info = probe_media(out)
        expected = Timing(edit, 6.0).final
        assert abs(info["duration"] - expected) < 0.25, (name, info["duration"], expected)
        if name == "full":
            assert info["width"] == info["height"], "1:1 canvas"
            assert info["has_audio"]
        if name == "gif":
            assert not info["has_audio"] and max(info["width"], info["height"]) <= 432


def test_analyzer(clip: Path) -> None:
    result = analyzer.analyze(clip, 6.0)
    silences = result["audio"]["silences"]
    assert any(1.9 <= s["start"] <= 2.3 and 3.2 <= s["end"] <= 3.7 for s in silences), silences
    cuts = analyzer.silence_cuts(result, pad=0.1, min_len=0.3)
    assert cuts and cuts[0][0] > 2.0
    assert 0 <= result["pace_score"] <= 100
    kinds = {s["kind"] for s in result["suggestions"]}
    assert "hook" in kinds


def test_music_allowlist() -> None:
    ok = ["https://prod-1.storage.jamendo.com/?trackid=1", "https://cdn.freesound.org/x.mp3",
          "https://upload.wikimedia.org/a.ogg", "https://ccmixter.org/content/a.mp3"]
    bad = ["http://jamendo.com/a.mp3", "https://evil.com/a.mp3", "https://jamendo.com.evil.com/a",
           "file:///etc/passwd", "https://127.0.0.1/a", "ftp://freesound.org/a"]
    assert all(music_library._host_allowed(u) for u in ok)
    assert not any(music_library._host_allowed(u) for u in bad)


def test_lan_gate() -> None:
    """Owner passes; a guest is blocked while sharing is off, then needs the PIN."""
    original = sharing.SETTINGS_PATH
    sharing.SETTINGS_PATH = TMP / "settings.json"
    seen = {}

    async def app(scope, receive, send):
        seen["guest"] = sharing.is_guest()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    gate = sharing.LanGate(app)

    def call(client: str, path: str = "/api/presets", cookie: str = "") -> int:
        status = {}

        async def send(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]

        async def receive():
            return {"type": "http.request", "body": b""}

        headers = [(b"cookie", cookie.encode())] if cookie else []
        scope = {"type": "http", "path": path, "client": (client, 5000), "headers": headers}
        asyncio.run(gate(scope, receive, send))
        return status["code"]

    try:
        assert call("127.0.0.1") == 200 and seen["guest"] is False
        assert call("192.168.1.20") == 403
        sharing.set_lan(True)
        assert call("192.168.1.20") == 200 and seen["guest"] is True
        sharing.set_pin("2468")
        assert call("192.168.1.20") == 401
        assert call("192.168.1.20", "/watch/abc") == 200  # share links need no PIN
        assert sharing.check_login("0000", "192.168.1.20") is None
        cookie = sharing.check_login("2468", "192.168.1.20")
        assert cookie and call("192.168.1.20", cookie=f"{sharing.COOKIE}={cookie}") == 200
        sharing.set_pin("1357")  # changing the PIN logs everyone out
        assert call("192.168.1.20", cookie=f"{sharing.COOKIE}={cookie}") == 401
    finally:
        sharing.SETTINGS_PATH = original


def main() -> None:
    clip = _make_clip()
    test_timing()
    test_all_filters_build(clip)
    test_exports(clip)
    test_analyzer(clip)
    test_music_allowlist()
    test_lan_gate()
    print("studio tools checks passed")


if __name__ == "__main__":
    main()
