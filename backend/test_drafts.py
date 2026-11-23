#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for drafts (drafts.py) and for clean-up runs that touch only the sound or only the picture (enhancer.py)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import drafts  # noqa: E402
import enhancer  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="drafts_test_"))


def test_drafts_crud() -> None:
    app = FastAPI()
    guests: list = []

    def owner_only() -> None:
        if guests:
            from fastapi import HTTPException
            raise HTTPException(status_code=403, detail="Only the owner can do this")

    app.include_router(drafts.build_router(owner_only=owner_only, drafts_dir=TMP / "drafts"))
    c = TestClient(app)
    here = TMP / "real.mp4"
    here.write_bytes(b"x")
    project = {"captions": [{"id": "c1"}], "overlays": [], "texts": [{"id": "t"}], "tracks": [{"path": str(TMP / "gone.wav")}],
               "edit": {"clips": [{"path": str(here)}, {"path": str(here)}]}, "media": []}
    assert c.get("/api/drafts").json() == []
    made = c.post("/api/drafts", json={"name": "  first   try ", "video_path": str(here), "project": project, "duration": 12.5})
    assert made.status_code == 200, made.text
    d = made.json()
    assert d["name"] == "first try" and d["summary"] == {"clips": 2, "subtitles": 1, "pictures": 0, "titles": 1, "sounds": 1}
    got = c.get(f"/api/drafts/{d['id']}").json()
    assert got["project"] == project and got["missing"] == [str(TMP / "gone.wav")], "a file that has moved is reported"
    assert "project" not in c.get("/api/drafts").json()[0]
    upd = c.put(f"/api/drafts/{d['id']}", json={"name": "second", "project": {**project, "captions": []}})
    assert upd.json()["name"] == "second" and upd.json()["summary"]["subtitles"] == 0 and upd.json()["updated"] >= d["updated"]
    assert c.get(f"/api/drafts/{d['id']}").json()["project"]["captions"] == []
    other = c.post("/api/drafts", json={"project": project}).json()
    assert other["name"].startswith("Draft ") and [x["id"] for x in c.get("/api/drafts").json()][0] == other["id"], "newest first"
    assert c.post("/api/drafts", json={"name": "x"}).status_code == 422
    for bad in ("../x", "d_zzzz", "d_0123456789ab"):
        assert c.get(f"/api/drafts/{bad}").status_code == 404
        assert c.delete(f"/api/drafts/{bad}").status_code == 404
    assert not list((TMP / "drafts").glob("*.tmp")), "no half-written files are left"
    assert c.delete(f"/api/drafts/{d['id']}").json() == {"ok": True} and c.get(f"/api/drafts/{d['id']}").status_code == 404
    guests.append(1)
    assert c.post("/api/drafts", json={"project": project}).status_code == 403
    assert c.put(f"/api/drafts/{other['id']}", json={"name": "z"}).status_code == 403
    assert c.delete(f"/api/drafts/{other['id']}").status_code == 403


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height", "-show_entries", "format=duration", "-of", "json", str(path)], capture_output=True, text=True).stdout
    import json
    data = json.loads(out)
    return {"duration": float(data["format"]["duration"]), "streams": {s["codec_type"]: s for s in data["streams"]}}


def test_one_sided_cleanup_copies_the_other_stream() -> None:
    src = TMP / "src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x288:d=3:r=25", "-f", "lavfi", "-i", "sine=f=300:d=3", "-shortest", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    sound = TMP / "sound.mp4"
    enhancer.enhance_video(src, sound, {"audio": {"enabled": True, "denoise": True, "denoise_engine": "classic", "denoise_strength": 0.6, "loudnorm": True, "target_lufs": -16.0}}, total_duration=3.0)
    a, b = probe(src), probe(sound)
    assert b["streams"]["video"]["codec_name"] == a["streams"]["video"]["codec_name"] and abs(b["duration"] - a["duration"]) < 0.3
    assert (b["streams"]["video"]["width"], b["streams"]["video"]["height"]) == (160, 288)
    picture = TMP / "picture.mp4"
    enhancer.enhance_video(src, picture, {"sharpen": {"enabled": True, "type": "cas", "strength": 0.5}, "audio": {"enabled": False}}, total_duration=3.0)
    c = probe(picture)
    assert c["streams"]["audio"]["codec_name"] == a["streams"]["audio"]["codec_name"] == "aac" and abs(c["duration"] - a["duration"]) < 0.3
    sums = [subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a", "-c", "copy", "-f", "md5", "-"], capture_output=True, text=True).stdout.strip() for p in (src, picture)]
    assert sums[0] == sums[1], "the sound of a picture-only run is byte for byte the original"


def main() -> None:
    try:
        test_drafts_crud()
        test_one_sided_cleanup_copies_the_other_stream()
        print("drafts and clean-up checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
