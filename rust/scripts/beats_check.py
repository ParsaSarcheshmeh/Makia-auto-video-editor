#!/usr/bin/env python3
"""Compares the Rust beat tracker (rust/crates/server/src/beats.rs) with backend/analyzer.detect_beats (librosa 1.0).

librosa's mel spectrogram goes through BLAS and pocketfft, whose summation order cannot be copied, so this does not
demand bit-identical numbers on the way. It measures what the user sees: the tempo, and the beat list. For each file
it prints whether tempo and beats are identical, and otherwise how many beats differ and by how much. It also
reports how close the onset envelope is (the largest relative difference), which is where any difference starts.

Music: every track in uploads/ (AI music, downloads), phone videos with sound, and generated click tracks at fixed
tempos, with and without swing and noise.

    /home/parsa/video-subtitle-ai/venv/bin/python3 rust/scripts/beats_check.py [how many files]
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
import analyzer  # noqa: E402
import librosa  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="vs-beats-check-"))
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 40
rnd = random.Random(3)


def clicks(bpm: float, seconds: float, swing: float = 0.0, noise: float = 0.0) -> Path:
    sr = 22050
    y = np.zeros(int(seconds * sr), dtype=np.float32)
    period = 60.0 / bpm
    t, k = 0.0, 0
    while t < seconds - 0.1:
        at = int((t + (swing * period if k % 2 else 0.0)) * sr)
        burst = np.exp(-np.arange(400) / 60.0) * np.sin(np.arange(400) * 0.9)
        y[at:at + 400] += (0.8 if k % 4 == 0 else 0.5) * burst[: len(y[at:at + 400])].astype(np.float32)
        t += period
        k += 1
    y += noise * np.random.default_rng(int(bpm * 10)).standard_normal(len(y)).astype(np.float32)
    out = TMP / f"click_{bpm}_{swing}_{noise}.wav"
    import soundfile as sf
    sf.write(out, y, sr)
    return out


def files() -> list[Path]:
    found = sorted((ROOT / "uploads").glob("*.mp3")) + sorted((ROOT / "uploads").glob("*.m4a")) + sorted((ROOT / "uploads").glob("*.wav"))
    rnd.shuffle(found)
    videos = sorted((ROOT / "uploads").glob("video_*.mp4"))[:3]
    gen = [clicks(b, 20, s, n) for b, s, n in [(60, 0, 0), (90, 0, 0.01), (120, 0, 0), (128, 0.1, 0.02), (140, 0, 0), (174, 0, 0.05), (95.5, 0.2, 0)]]
    return found[:LIMIT] + videos + gen


def main() -> int:
    paths = files()
    out = subprocess.run([str(BIN), "check", "beats"], input=("\n".join(json.dumps({"path": str(p)}) for p in paths) + "\n").encode(), capture_output=True, check=True)
    got = [json.loads(line) for line in out.stdout.decode().splitlines()]
    env_out = subprocess.run([str(BIN), "check", "onset_env"], input=("\n".join(json.dumps({"path": str(p)}) for p in paths) + "\n").encode(), capture_output=True, check=True)
    envs = [json.loads(line) for line in env_out.stdout.decode().splitlines()]
    identical = tempo_same = 0
    for p, g, e in zip(paths, got, envs):
        want = analyzer.detect_beats(p)
        pcm = analyzer._decode_pcm(p, rate=22050, max_seconds=600)
        ref = librosa.onset.onset_strength(y=pcm.astype(np.float32), sr=22050, aggregate=np.median) if pcm.size >= 22050 else np.zeros(0)
        e = np.asarray(e, dtype=np.float64)
        env_note = f"env len {len(ref)}/{len(e)}" if len(ref) != len(e) else f"env max rel diff {np.max(np.abs(ref - e)) / max(1e-12, np.max(np.abs(ref))):.1e}" if len(ref) else ""
        same = want == g
        identical += same
        tempo_same += want["tempo"] == g.get("tempo")
        if same:
            print(f"same     {p.name[:38]:38} tempo {want['tempo']:6} beats {len(want['beats']):4}  {env_note}")
        else:
            a, b = want["beats"], g.get("beats", [])
            common = len(set(a) & set(b))
            print(f"DIFFERS  {p.name[:38]:38} tempo {want['tempo']} / {g.get('tempo')}  beats {len(a)} / {len(b)} ({common} shared)  {env_note}")
    print(f"\nidentical results: {identical}/{len(paths)}   same tempo: {tempo_same}/{len(paths)}")
    return 0 if identical == len(paths) else 1


if __name__ == "__main__":
    sys.exit(main())
