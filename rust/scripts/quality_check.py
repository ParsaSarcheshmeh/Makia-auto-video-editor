#!/usr/bin/env python3
"""Checks the Rust quality report (rust/crates/server/src/quality.rs, audio_restorer.rs) against
backend/quality_detector.py: metadata, the 16-keyframe picture measurements, EBU R128 loudness, the noise profile,
the suggested fixes and the score must all be identical.

Media: a random set of videos and sounds from uploads/ and output/, the sample videos, and generated clips (noisy,
dark, bright, blocky, odd-sized, silent, clipping). The noise profile goes through an FFT, where numpy (pocketfft)
and rustfft may differ in the last bit; its values are rounded to 4 places, so they still have to match.

    /home/parsa/video-subtitle-ai/venv/bin/python3 rust/scripts/quality_check.py [how many real files]
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
from quality_detector import VideoQualityDetector  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="vs-quality-check-"))
rnd = random.Random(8)
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def make(name: str, args: list[str]) -> Path:
    out = TMP / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(out)], check=True)
    return out


def generated() -> list[Path]:
    return [
        make("noisy.mp4", ["-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=6,noise=alls=25:allf=t", "-f", "lavfi", "-i", "anoisesrc=d=6:a=0.2",
                           "-c:v", "libx264", "-c:a", "aac", "-shortest"]),
        make("dark.mp4", ["-f", "lavfi", "-i", "testsrc=s=1280x720:r=30:d=5,eq=brightness=-0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p"]),
        make("bright.mov", ["-f", "lavfi", "-i", "smptebars=s=720x1280:r=24:d=5,eq=brightness=0.5", "-f", "lavfi", "-i", "sine=f=1000:d=5,volume=8",
                            "-c:v", "libx264", "-c:a", "aac", "-shortest"]),
        make("blocky.mp4", ["-f", "lavfi", "-i", "mandelbrot=s=800x448:r=25", "-t", "5", "-c:v", "mpeg2video", "-q:v", "28", "-f", "mp4"]),
        make("odd.mkv", ["-f", "lavfi", "-i", "testsrc=s=321x241:r=25:d=4", "-c:v", "libx264", "-pix_fmt", "yuv444p"]),
        make("tiny.mp4", ["-f", "lavfi", "-i", "color=blue:s=48x48:r=10:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p"]),
        make("voice.wav", ["-f", "lavfi", "-i", "sine=f=220:d=12,volume=0.3"]),
    ]


def media() -> list[Path]:
    found = []
    for folder in ("uploads", "output", "uploads/samplevideos"):
        for p in sorted((ROOT / folder).glob("*")):
            if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".m4a", ".mp3", ".wav"):
                found.append(p)
    rnd.shuffle(found)
    return sorted(found[:LIMIT]) + generated()


def main() -> int:
    files = media()
    out = subprocess.run([str(BIN), "check", "quality_report"], input=("\n".join(json.dumps({"path": str(p)}) for p in files) + "\n").encode(),
                         capture_output=True, check=True)
    answers = out.stdout.decode().splitlines()
    same = 0
    for p, line in zip(files, answers):
        try:
            want = asdict(VideoQualityDetector(p).analyze())
        except Exception as exc:
            want = {"error": str(exc)}
        got = json.loads(line)
        if json.dumps(want, ensure_ascii=False) == json.dumps(got, ensure_ascii=False):
            same += 1
            continue
        print(f"differs: {p.name}")
        for k in sorted(set(want) | set(got)):
            if json.dumps(want.get(k), ensure_ascii=False) != json.dumps(got.get(k), ensure_ascii=False):
                print(f"  {k}\n    py {json.dumps(want.get(k), ensure_ascii=False)[:700]}\n    rs {json.dumps(got.get(k), ensure_ascii=False)[:700]}")
    print(f"quality reports: {same}/{len(files)} identical")
    return 0 if same == len(files) == len(answers) else 1


if __name__ == "__main__":
    sys.exit(main())
