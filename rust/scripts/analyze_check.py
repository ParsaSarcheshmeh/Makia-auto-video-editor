#!/usr/bin/env python3
"""Checks rust/crates/server/src/analyzer.rs against backend/analyzer.py: the whole report (silences, loudness, motion,
scenes, static and black stretches, suggestions, pace score) must be identical, value for value and type for type.

Media: every short video and sound file in uploads/ and output/, the sample videos, plus generated clips made to hit
each rule (speech with gaps, black frames, still shots, scene cuts, silent and quiet clips). Each file is checked with
the default settings and with a few other pad / min_silence / silence_db values.

Run it with the studio's Python (it needs numpy):

    /home/parsa/video-subtitle-ai/venv/bin/python3 rust/scripts/analyze_check.py
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
import analyzer  # noqa: E402
from editor import probe_media  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="vs-analyze-check-"))
rnd = random.Random(5)
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 14


def make(name: str, args: list[str]) -> Path:
    out = TMP / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(out)], check=True)
    return out


def generated() -> list[Path]:
    talk = "aevalsrc='if(lt(mod(t\\,4)\\,2.6)\\,0.4*sin(2*PI*220*t)*(0.6+0.4*sin(2*PI*3*t))\\,0.0005*random(0))':s=48000:d=26"
    return [
        make("gaps.mp4", ["-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=26", "-f", "lavfi", "-i", talk, "-shortest", "-c:v", "libx264", "-c:a", "aac"]),
        make("black.mp4", ["-f", "lavfi", "-i", "color=black:s=320x240:r=25:d=3", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=5",
                           "-filter_complex", "[0][1]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264"]),
        make("still.mp4", ["-f", "lavfi", "-i", "color=gray:s=320x240:r=25:d=14", "-f", "lavfi", "-i", "sine=f=300:d=14", "-c:v", "libx264", "-c:a", "aac", "-shortest"]),
        make("cuts.mp4", ["-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=4", "-f", "lavfi", "-i", "color=red:s=320x240:r=25:d=4",
                          "-f", "lavfi", "-i", "mandelbrot=s=320x240:r=25", "-filter_complex", "[2]trim=duration=16[m];[0][1][m]concat=n=3:v=1[v]",
                          "-map", "[v]", "-c:v", "libx264"]),
        make("quiet.wav", ["-f", "lavfi", "-i", "sine=f=440:d=7,volume=0.02"]),
        make("tiny.wav", ["-f", "lavfi", "-i", "sine=f=440:d=0.3"]),
        make("noise.m4a", ["-f", "lavfi", "-i", "anoisesrc=d=95:a=0.3", "-c:a", "aac"]),
    ]


def media() -> list[Path]:
    found = []
    for folder in ("uploads", "output", "uploads/samplevideos"):
        for p in sorted((ROOT / folder).glob("*")):
            if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".m4a", ".mp3", ".wav") and p.stat().st_size < 400 * 1024 * 1024:
                found.append(p)
    # Many uploads are the same kind of phone clip; a random dozen of them covers it.
    rnd.shuffle(found)
    return sorted(found[:LIMIT]) + generated()


def main() -> int:
    cases = []
    for p in media():
        try:
            duration = probe_media(p)["duration"]
        except Exception:
            continue
        settings = [{}] + [{"pad": rnd.choice([0.0, 0.05, 0.3, 0.5]), "min_silence": rnd.choice([0.2, 0.4, 1.5, 5.0]),
                            "silence_db": rnd.choice([None, -50.0, -35.5, -20.0])} for _ in range(2)]
        for s in settings:
            cases.append({"path": str(p), "duration": duration, **s})
    out = subprocess.run([str(BIN), "check", "analyze"], input=("\n".join(json.dumps(c) for c in cases) + "\n").encode(), capture_output=True, check=True)
    answers = out.stdout.decode().splitlines()
    same = 0
    for case, line in zip(cases, answers):
        want = analyzer.analyze(Path(case["path"]), case["duration"], pad=case.get("pad", 0.12), min_silence=case.get("min_silence", 0.6),
                                silence_db=case.get("silence_db"))
        got = json.loads(line)
        if json.dumps(want, ensure_ascii=False) == json.dumps(got, ensure_ascii=False):
            same += 1
            continue
        print(f"differs: {Path(case['path']).name} {case}")
        for part in ("audio", "video", "suggestions", "pace_score", "cuts_per_minute", "duration"):
            if json.dumps(want.get(part)) != json.dumps(got.get(part)):
                print(f"  {part}\n    py {json.dumps(want.get(part))[:600]}\n    rs {json.dumps(got.get(part))[:600]}")
    print(f"analysis: {same}/{len(cases)} identical")
    return 0 if same == len(cases) == len(answers) else 1


if __name__ == "__main__":
    sys.exit(main())
