#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks that an export never loses the first seconds of a video whose picture comes in after its sound.

A screen or camera recording often has its sound from second 0 and its first picture frame a moment later. `-ss` before
`-i` finds its place through the picture track, so a plain input seek to a start before that first frame drops all the
sound before it; `editor.Opening` opens such an input another way. These tests build such a file (every second has its
own pitch), export it through editor.py and compose.py, and listen to where the sound starts. No model or graphics card
needed.

Run:  python3 backend/test_opening.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["VS_NO_SEED"] = "1"
BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402

import compose  # noqa: E402
import editor  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="opening_test_"))
SECONDS = 6
LATE = 1.0


def late_picture_file() -> Path:
    """Sound from 0 s (second k plays 300 + 100 k Hz), picture from 1 s: both re-encoded so the offsets are real."""
    plain = TMP / "plain.mp4"
    tones = "".join(f"[{i + 1}:a]" for i in range(SECONDS))  # input 0 is the picture
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=160x120:d={SECONDS}:r=25"]
    for k in range(SECONDS):
        cmd += ["-f", "lavfi", "-i", f"sine=f={300 + 100 * k}:sample_rate=48000:d=1"]
    cmd += ["-filter_complex", f"{tones}concat=n={SECONDS}:v=0:a=1[a]", "-map", "0:v", "-map", "[a]", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(plain)]
    subprocess.run(cmd, check=True)
    late = TMP / "late.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(plain), "-i", str(plain), "-filter:v", f"setpts=PTS+{LATE}/TB",
                    "-fps_mode", "passthrough", "-map", "0:v", "-map", "1:a", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(late)], check=True)
    return late


def stream_start(path: Path, kind: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"{kind[0]}:0", "-show_entries", "stream=start_time", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out.split()[0])


def tone_at(path: Path, at: float) -> int:
    """Which second of the source (0, 1, 2 ...) is heard `at` seconds into `path`, or -1 for silence."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at), "-t", "0.25", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(float)
    if len(x) < 400 or np.abs(x).max() < 50:
        return -1
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return int(round((np.fft.rfftfreq(len(x), 1 / 16000)[int(np.argmax(spectrum))] - 300) / 100))


def export(src: Path, edit: dict) -> Path:
    out = TMP / f"out_{abs(hash(str(edit)))}.mp4"
    editor.export_edit(src, out, {**edit, "output": {"format": "mp4", "quality": "small"}}, [], editor.probe_media(src)["duration"])
    return out


def test_opening_rules() -> None:
    o = editor.opening(0.0, 1.0)
    assert (o.seek, o.skip, o.pad) == (None, 0.0, 1.0), "a start before the first picture frame is never a seek"
    o = editor.opening(0.4, 1.0)
    assert o.seek is None and abs(o.skip - 0.4) < 1e-9 and abs(o.pad - 0.6) < 1e-9
    assert editor.opening(2.3, 1.0) == editor.Opening(2.3, 0.0, 0.0), "a seek that lands inside the picture is safe"
    assert editor.opening(1.0, 1.0).seek == 1.0
    assert editor.opening(0.0, 0.03) == editor.Opening(None, 0.0, 0.0), "a one-frame lead is not worth a held frame, and there is no -ss 0"
    assert editor.opening(5.0, 3600.0) == editor.Opening(5.0, 0.0, 0.0), "a lead of an hour is a timestamp glitch, not held"
    assert editor.opening(0.0, 0.0).input_args(5.0) == ["-t", "5.000"]
    assert editor.opening(2.0, 0.0).input_args(5.0) == ["-ss", "2.000", "-t", "5.000"]
    assert editor.opening(0.4, 1.0).input_args(5.0) == ["-t", "5.400"], "reading from the top: the skipped part counts toward -t"
    assert editor.opening(0.4, 1.0).audio_head() == "atrim=start=0.4000,asetpts=PTS-STARTPTS"
    assert editor.opening(0.0, 1.0).audio_head() is None
    assert "tpad=start_mode=clone:start_duration=1.0000" in editor.opening(0.0, 1.0).video_head()
    assert editor.picture_lead(late_picture_file()) > 0.9, "the picture lead of the test file is read from the file"


def test_export_keeps_the_sound_before_the_first_picture() -> None:
    late = late_picture_file()
    assert stream_start(late, "video") > 0.9 and stream_start(late, "audio") < 0.1
    whole = export(late, {"trim_start": 0})
    assert tone_at(whole, 0.05) == 0 and tone_at(whole, 1.05) == 1, "the first second of sound is still there"
    assert stream_start(whole, "video") < 0.1, "the picture is held from the start instead of leaving a gap"

    # a trim that starts inside the sound-only stretch keeps the rest of it
    trimmed = export(late, {"trim_start": 0.5})
    assert tone_at(trimmed, 0.05) == 0 and tone_at(trimmed, 0.55) == 1, (tone_at(trimmed, 0.05), tone_at(trimmed, 0.55))
    # a trim inside the picture is an ordinary seek and still lands on the right second
    inside = export(late, {"trim_start": 2.0})
    assert tone_at(inside, 0.05) == 2 and tone_at(inside, 1.05) == 3
    # cuts after such a start keep sound and picture in step
    cut = export(late, {"trim_start": 0.5, "cuts": [[3.0, 4.0]]})
    assert tone_at(cut, 0.05) == 0 and tone_at(cut, 2.55) == 4, "the cut removes second 3 and nothing else"


def test_clips_starting_before_the_picture_keep_their_sound() -> None:
    late = late_picture_file()
    clip = {"kind": "video", "path": str(late), "start": 0, "src_in": 0.5, "src_out": 4.0, "speed": 1, "reverse": False, "volume": 0.9, "muted": False, "fade_in": 0,
            "fade_out": 0, "transform": {}, "filters": {}, "look": "none"}
    out = TMP / "composed.mkv"
    total = compose.compose_main([clip], out)
    assert abs(total - 3.5) < 1e-6
    assert tone_at(out, 0.05) == 0 and tone_at(out, 0.55) == 1, "the clip's first half second is the end of second 0, then second 1"
    assert abs(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout) - 3.5) < 0.15


def main() -> None:
    try:
        test_opening_rules()
        test_export_keeps_the_sound_before_the_first_picture()
        test_clips_starting_before_the_picture_keep_their_sound()
        print("opening checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
