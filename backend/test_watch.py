"""Checks for watching the footage (ai/video.py, auto/watch.py). No model or GPU: the video model's answers are scripted.

Run: python3 backend/test_watch.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import catalog, router, store, video as ai_video  # noqa: E402
from auto import watch  # noqa: E402
from auto.options import Options  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="watch_test_"))


def test_reading_the_models_answer() -> None:
    assert ai_video.parse_spans("[[0.0, 2.0], [10, 12.5]]", 60) == [[0.0, 2.0], [10.0, 12.5]]
    assert ai_video.parse_spans('Sure: [[3, 5]] is where it happens', 60) == [[3.0, 5.0]]
    assert ai_video.parse_spans("[[50, 70]]", 60) == [[50.0, 60.0]]                    # clamped to the window
    assert ai_video.parse_spans("[[5, 5], [9, 3], ['a', 2]]", 60) == [] and ai_video.parse_spans("no idea", 60) == []
    assert ai_video.merge([[0, 2], [2.5, 4], [10, 11]]) == [[0, 4], [10, 11]]
    msg = ai_video._message([(0.0, b"a"), (1.0, b"b")], "The person waves.")
    kinds = [p["type"] for p in msg["content"]]
    assert kinds == ["text", "image_url", "text", "image_url", "text"]                # every frame after its time, the question last
    assert msg["content"][2]["text"] == "<1.0 seconds>" and "The person waves." in msg["content"][-1]["text"]


def test_the_model_is_registered() -> None:
    entry = catalog.get("timelens2-2b")
    assert entry and entry["tasks"] == ["watch"] and {f["role"] for f in entry["files"]} == {"model", "mmproj"}
    assert "watch" in store.TASKS and router.PREFERENCE["watch"] == ["timelens2-2b"]
    assert Options().watch is True and Options.from_dict({"watch": 0}).watch is False


def test_movement_confirms_or_refuses() -> None:
    motion = [6.1, 4.3, 5.0, 2.2, 1.1, 1.0, 0.9, 1.1, 1.4, 0.8, 1.0, 4.8, 9.3]
    assert watch.confirm([0.0, 2.0], motion) == [0.0, 4.0]                              # widened to the whole raised stretch
    assert watch.confirm([12.0, 12.5], motion) == [11.0, 13.0]
    assert watch.confirm([6.0, 8.0], motion) is None                                    # ordinary talking: the model's suggestion is dropped
    assert watch.confirm([0.0, 2.0], []) is None


def test_real_movement_is_measured() -> None:
    # 6 s of a still picture, then 2 s of a moving test pattern: the last seconds must stand far above the rest
    clip = TMP / "m.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=180x320:d=6:r=25", "-f", "lavfi", "-i", "testsrc2=s=180x320:d=2:r=25",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-pix_fmt", "yuv420p", str(clip)], check=True)
    motion = watch.motion_profile(clip, 8.0)
    assert len(motion) >= 7 and max(motion[:5]) < 1.5 * max(0.01, max(motion[6:])) / 3, motion
    assert watch.motion_profile(TMP / "missing.mp4", 5.0) == []


def scripted(spans, motion, error=None):
    """Replace the video model and the movement measurement; returns a restore function."""
    orig = (ai_video.available, ai_video.ground, watch.motion_profile)
    ai_video.available = lambda: {"ok": error != "none", "label": "TimeLens2"}

    def ground(video, queries, **kw):
        if error == "down":
            raise router.NoRoute("engine down")
        return {q: spans.get(q, []) for q in queries}

    ai_video.ground, watch.motion_profile = ground, lambda v, d: motion
    return lambda: (setattr(ai_video, "available", orig[0]), setattr(ai_video, "ground", orig[1]), setattr(watch, "motion_profile", orig[2]))


def test_find_keeps_only_what_both_witnesses_saw() -> None:
    q = dict((label, query) for label, query in watch.QUERIES)
    motion = [6.0, 4.0, 5.0, 2.2] + [1.0] * 46 + [3.5, 1.0, 1.0, 4.8]
    restore = scripted({q["reaches for the camera"]: [[0, 2]], q["adjusts clothes or hair"]: [[0, 2]], q["looks away"]: [[20, 24]], q["leaves the frame"]: [[53, 53.5]]}, motion)
    try:
        seen = watch.find(Path("x.mp4"), 53.5)
    finally:
        restore()
    assert seen["proposed"] == 4 and [(e["start"], e["end"]) for e in seen["events"]] == [(0.0, 4.0), (53.0, 53.5)], seen
    assert seen["events"][0]["labels"] == ["reaches for the camera", "adjusts clothes or hair"]      # the same moment, found by two questions
    # no model, or a model that fails: the step says so and gives nothing
    restore = scripted({}, motion, error="none")
    try:
        assert watch.find(Path("x.mp4"), 53.5)["error"] and watch.find(Path("x.mp4"), 53.5)["events"] == []
    finally:
        restore()
    restore = scripted({}, motion, error="down")
    try:
        assert "engine down" in watch.find(Path("x.mp4"), 53.5)["error"]
    finally:
        restore()


def caps(*words):
    return [{"start": a, "end": b, "words": [{"start": a, "end": b}]} for a, b in words]


def test_decisions_never_cut_speech() -> None:
    captions = caps((5.2, 7.0), (8.0, 12.0), (20.0, 24.0), (50.4, 52.8))
    ev = lambda a, b, label="looks away": {"start": a, "end": b, "labels": [label]}  # noqa: E731
    # before the first word and after the last: the trim moves, but never into a word
    d = watch.apply([ev(0.0, 6.0, "reaches for the camera"), ev(53.0, 53.5, "leaves the frame")], captions, (1.0, 53.5), [])
    assert d["trim"] == (5.05, 53.0) and len(d["notes"]) == 2 and not d["cuts"] and not d["flags"], d
    d = watch.apply([ev(52.0, 53.5)], captions, (5.0, 53.5), [])
    assert d["trim"] == (5.0, 52.95), d                                                 # the last word is kept whole
    # in the middle with nothing said: cut (joined with a cut that touches it); with tightening off it is only flagged
    d = watch.apply([ev(14.0, 17.0)], captions, (5.0, 53.5), [[16.5, 18.0], [30.0, 31.0]])
    assert d["cuts"] == [[14.0, 18.0], [30.0, 31.0]] and not d["flags"], d
    d = watch.apply([ev(14.0, 17.0)], captions, (5.0, 53.5), [], cut_inside=False)
    assert not d["cuts"] and d["flags"][0]["kind"] == "video" and d["flags"][0]["t"] == 14.0
    # in the middle while speaking: never cut, listed for Review
    d = watch.apply([ev(9.0, 11.0)], captions, (5.0, 53.5), [])
    assert not d["cuts"] and len(d["flags"]) == 1 and d["trim"] == (5.0, 53.5)
    assert watch.apply([ev(0, 3)], [], (0.0, 10.0), [])["trim"] == (0.0, 10.0)             # no subtitles: nothing to anchor on


# ── YuE2 music: never trusted unheard ────────────────────────────────
def test_yue2_command_and_loop() -> None:
    from ai import music

    entry = catalog.get("yue2-3b")
    assert entry["runtime"] == "audiocpp" and router.PREFERENCE["music"][0] == "yue2-3b" and "acestep-turbo" in router.PREFERENCE["music"]
    cmd = music.yue2_command("/x/linux-cuda-release/bin/audiocpp_cli", entry, "calm piano", 30, 7, Path("/tmp/o.wav"), adapter=False)
    joined = " ".join(cmd)
    assert "--family yue2" in joined and "--lyrics [instrumental]" in joined and "cot=off" in joined and "semantic_max_tokens=750" in joined
    assert "--backend cuda" in joined and "yue2.model_gguf=yue2-3b-q4_0.gguf" in joined and "ar_lora" not in joined
    long = " ".join(music.yue2_command("/x/linux-cpu-release/bin/audiocpp_cli", entry, "calm piano", 300, 7, Path("/tmp/o.wav"), adapter=True))
    assert "semantic_max_tokens=1000" in long and "cot=full" in long and "--backend cpu" in long      # never more than the decoder fits
    # a 4 s tone looped to 10 s: the right length, no silence at the joins
    tone, out = TMP / "tone.wav", TMP / "loop.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=330:duration=4", str(tone)], check=True)
    music.loop_to(tone, 10.0, out, fade=1.0)
    assert abs(music._probe_seconds(out) - 10.0) < 0.2
    quiet = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(out), "-af", "silencedetect=n=-40dB:d=0.2", "-f", "null", "-"], capture_output=True, text=True).stderr
    assert "silence_start" not in quiet, quiet[-300:]
    music.loop_to(tone, 2.0, out)
    assert abs(music._probe_seconds(out) - 2.0) < 0.2                                             # long enough already: only trimmed


def test_yue2_retries_a_voice_and_hands_over() -> None:
    from ai import music, runtimes

    entry = catalog.get("yue2-3b")
    runs, verdicts = [], []
    orig = (runtimes.audiocpp_cli_bin, music.subprocess.run, music.has_voice, runtimes.free_gpu, runtimes.release_whisper, music.loop_to, music._ace_entry)
    real_run = music.subprocess.run

    def fake_run(cmd, **kw):
        if "audiocpp_cli" not in str(cmd[0]):
            return real_run(cmd, **kw)
        runs.append(cmd)
        Path(cmd[cmd.index("--out") + 1]).write_bytes(b"RIFF")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def fake_loop(src, seconds, out, fade=2.0):
        out.write_bytes(b"mp3")
        return out

    runtimes.audiocpp_cli_bin = lambda: "/x/linux-cuda-release/bin/audiocpp_cli"
    music.subprocess.run, music.loop_to = fake_run, fake_loop
    runtimes.free_gpu = runtimes.release_whisper = lambda *a, **k: None
    try:
        # a voice on the first try, clean on the second: two tracks made, the second one (with the adapter) kept
        verdicts[:] = [True, False]
        music.has_voice = lambda p: verdicts.pop(0)
        made = music._yue2_tracks(entry, "calm piano", 30, 0, 5, 1, None)
        assert len(runs) == 2 and "cot=off" in " ".join(runs[0]) and "cot=full" in " ".join(runs[1]) and made[0][0] == "audio/mpeg"
        # Whisper cannot listen: the track is used unchecked rather than thrown away
        runs.clear()
        music.has_voice = lambda p: None
        assert len(music._yue2_tracks(entry, "calm piano", 30, 0, 5, 1, None)) == 1 and len(runs) == 1
        # a voice every time: an error, which generate() turns into the ACE-Step fallback
        runs.clear()
        music.has_voice = lambda p: True
        try:
            music._yue2_tracks(entry, "calm piano", 30, 0, 5, 1, None)
            raise AssertionError("a singing track was accepted")
        except runtimes.EngineError as exc:
            assert "voice" in str(exc) and len(runs) == music.YUE2_TRIES
    finally:
        runtimes.audiocpp_cli_bin, music.subprocess.run, music.has_voice, runtimes.free_gpu, runtimes.release_whisper, music.loop_to, music._ace_entry = orig


def main() -> None:
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
        print("watch checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
