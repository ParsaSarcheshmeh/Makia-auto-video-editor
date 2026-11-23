#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for the clip-based main track (compose.py and the export endpoint). No model or graphics card needed.

Run:  python3 backend/test_timeline.py
"""
from __future__ import annotations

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

import compose  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="timeline_test_"))


def source(name: str, seconds: float = 6.0, size: str = "180x320") -> Path:
    path = TMP / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:d={seconds}:r=30", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}", "-shortest",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(path)], check=True)
    return path


def clip(path: Path, start: float, src_in: float, src_out: float, **extra: Any) -> Dict[str, Any]:
    return {"kind": "video", "path": str(path), "start": start, "src_in": src_in, "src_out": src_out, "speed": 1, "reverse": False, "volume": 1, "muted": False, "fade_in": 0,
            "fade_out": 0, "transform": {}, "filters": {}, "look": "none", **extra}


def seconds(path: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout)


def test_lengths_overlaps_and_plain() -> None:
    v = source("a.mp4")
    assert compose.clip_length(clip(v, 0, 1, 5, speed=2)) == 2
    assert compose.clip_length({"kind": "image", "src_in": 0, "src_out": 3, "speed": 4}) == 3
    live = compose.normalize([clip(v, 2, 0, 4), clip(v, 0, 0, 3)])
    assert [c["start"] for c in live] == [0, 3], "a clip that would overlap the one before starts when it ends"
    assert compose.total_seconds([clip(v, 0, 0, 3), clip(v, 5, 0, 1)]) == 6
    assert compose.is_plain([clip(v, 0, 0, 6)]) and compose.is_plain([clip(v, 0, 0, 3)])
    for change in ({"speed": 2}, {"reverse": True}, {"volume": 0.5}, {"muted": True}, {"filters": {"blur": 2}}, {"look": "noir"}, {"transform": {"scale": 1.2}}, {"fade_in": 1}):
        assert not compose.is_plain([clip(v, 0, 0, 6, **change)]), change
    assert not compose.is_plain([clip(v, 1, 0, 6)]) and not compose.is_plain([clip(v, 0, 1, 6)]) and not compose.is_plain([clip(v, 0, 0, 3), clip(v, 3, 3, 6)])


def test_main_track_is_rendered_in_timeline_time() -> None:
    v = source("b.mp4")
    red = TMP / "red.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=100x100", "-frames:v", "1", str(red)], check=True)
    clips: List[Dict[str, Any]] = [
        clip(v, 0, 0, 2),
        clip(v, 2, 2, 6, speed=2, transition={"type": "flash", "duration": 0.4}),
        clip(v, 4, 0, 1.5, reverse=True),
        {"kind": "image", "path": str(red), "start": 5.5, "src_in": 0, "src_out": 1, "transform": {"scale": 0.5, "x": 30, "y": 30}},
        clip(v, 6.5, 1, 2.5, kind="freeze"),
        clip(v, 10, 3, 4, filters={"saturation": 0}, transform={"hflip": True}),
    ]
    out = TMP / "main.mkv"
    total = compose.compose_main(clips, out)
    assert abs(total - 11.0) < 1e-6 and abs(seconds(out) - 11.0) < 0.15, (total, seconds(out))
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.split()
    assert "video,180,320" in streams and "audio" in streams

    def frame(t: float) -> np.ndarray:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(out), "-frames:v", "1", "-vf", "scale=18:32,format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(float)

    black, colour = frame(9.2), frame(0.5)
    assert black.mean() < 3, "the gap between clips is black"
    assert colour.mean() > 40
    red_px = frame(6.0)
    assert ((red_px[:, 0] > 200) & (red_px[:, 1] < 60)).sum() > 10, "the picture clip shows its red square"
    grey = frame(10.5)
    assert np.abs(grey[:, 0] - grey[:, 1]).mean() < 12, "a clip with saturation 0 is grey"

    def level(t0: float, t1: float) -> float:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(out), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True).stdout
        return float(np.abs(np.frombuffer(raw, dtype=np.int16)).mean())

    assert level(0.2, 1.8) > 500 and level(5.6, 6.4) < 5 and level(9, 9.8) < 5, "sound follows the clips; pictures and gaps are silent"


def test_export_endpoint_with_clips() -> None:
    from fastapi.testclient import TestClient

    import api as app_module

    client = TestClient(app_module.app)
    v = app_module.CACHE_DIR / f"test_tl_{uuid.uuid4().hex[:6]}.mp4"
    shutil.copy(source("c.mp4", 6.0), v)
    produced: List[Path] = []
    try:
        base = {"video_path": str(v), "output": {"format": "mp4", "resolution": "source", "quality": "small"}}
        two = [clip(v, 0, 0, 2), clip(v, 2, 4, 6, speed=2)]
        res = client.post("/api/edit/export", json={**base, "clips": two, "task_id": "task_tltest1"})
        assert res.status_code == 200, res.text
        done = app_module.task_progress["task_tltest1"]
        assert done.get("done") and not done.get("error"), done
        produced.append(Path(done["output_path"]))
        assert abs(seconds(produced[-1]) - 3.0) < 0.25, seconds(produced[-1])
        # one untouched clip, trimmed at the end: no intermediate render, same length as the trim
        res = client.post("/api/edit/export", json={**base, "clips": [clip(v, 0, 0, 3)], "task_id": "task_tltest2"})
        done = app_module.task_progress["task_tltest2"]
        assert res.status_code == 200 and done.get("done") and not done.get("error"), done
        produced.append(Path(done["output_path"]))
        assert abs(seconds(produced[-1]) - 3.0) < 0.25
        assert not list((app_module.CACHE_DIR / "compose").glob("task_tltest*")), "the intermediate file is removed"
        # a clip pointing outside the media folders is refused
        bad = client.post("/api/edit/export", json={**base, "clips": [clip(Path("/etc/passwd"), 0, 0, 1)]})
        assert bad.status_code in (403, 404, 422)
        # thumbnails and sound extraction
        thumb = client.get("/api/media/thumb", params={"path": str(v), "t": 1.0, "height": 48})
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
        sound = client.post("/api/media/extract-audio", json={"path": str(v), "start": 1, "end": 3})
        assert sound.status_code == 200, sound.text
        produced.append(Path(sound.json()["path"]))
        assert abs(seconds(produced[-1]) - 2.0) < 0.2
    finally:
        v.unlink(missing_ok=True)
        for p in produced:
            p.unlink(missing_ok=True)
        for f in (app_module.CACHE_DIR / "thumbs").glob(f"{v.stem}*"):
            f.unlink(missing_ok=True)


def test_export_endpoint_with_layers_and_motion() -> None:
    """The whole export path with a second video track, a blend mode, a mask, keyframes, a speed ramp and a dissolve."""
    from fastapi.testclient import TestClient

    import api as app_module

    client = TestClient(app_module.app)
    v = app_module.CACHE_DIR / f"test_tl_{uuid.uuid4().hex[:6]}.mp4"
    shutil.copy(source("d.mp4", 6.0), v)
    produced: List[Path] = []
    try:
        base = {"video_path": str(v), "output": {"format": "mp4", "resolution": "source", "quality": "small"}}
        layer = {**clip(v, 1.0, 0, 3, curve=[{"at": 0, "speed": 2}, {"at": 1, "speed": 1}]), "track": 1, "blend": "screen",
                 "mask": {"shape": "circle", "x": 50, "y": 50, "w": 80, "h": 80, "feather": 10}, "transform": {"scale": 0.6},
                 "keyframes": {"x": [{"t": 0, "v": 30, "ease": "inout"}, {"t": 1.5, "v": 70, "ease": "linear"}]}}
        clips = [clip(v, 0, 0, 3), clip(v, 3, 3, 6, transition={"type": "dissolve", "duration": 0.8}), layer]
        res = client.post("/api/edit/export", json={**base, "clips": clips, "task_id": "task_tllayers1"})
        assert res.status_code == 200, res.text
        done = app_module.task_progress["task_tllayers1"]
        assert done.get("done") and not done.get("error"), done
        produced.append(Path(done["output_path"]))
        assert abs(seconds(produced[-1]) - 6.0) < 0.3, seconds(produced[-1])
        assert not list((app_module.CACHE_DIR / "compose").glob("task_tllayers*")), "the intermediate files are removed"
        assert not list((app_module.CACHE_DIR / "compose").glob("*mask*")), "the mask pictures are removed"
        mask = client.get("/api/media/mask", params={"shape": "heart", "width": 90, "height": 160, "invert": "true"})
        assert mask.status_code == 200 and mask.headers["content-type"] == "image/png" and mask.content[:4] == b"\x89PNG"
    finally:
        v.unlink(missing_ok=True)
        for p in produced:
            p.unlink(missing_ok=True)


def main() -> None:
    try:
        test_lengths_overlaps_and_plain()
        test_main_track_is_rendered_in_timeline_time()
        test_export_endpoint_with_clips()
        test_export_endpoint_with_layers_and_motion()
        print("timeline checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
