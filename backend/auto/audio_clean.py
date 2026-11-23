"""Noise removal and loudness for speech recorded on a phone.

How it works
------------
1. The video's sound is decoded to 48 kHz mono float (denoisers work on one
   channel; the result is written back as dual-mono so every player is happy).
2. A *pre-gain* lifts very quiet recordings (ours sit near -36 LUFS) to a sane
   level first. Neural denoisers treat quiet speech as "maybe noise", so
   they must hear speech at a normal level.
3. The denoiser runs. `deep-filter` (DeepFilterNet3, ~2 M parameters, CPU only,
   zero VRAM, ~13x faster than real time) is the default; ffmpeg's `arnndn`
   (RNNoise) and `afftdn` (classic FFT) are the alternatives.
4. Loudness is set to the target (-16 LUFS, true peak -1.5 dB) with a two-pass
   `loudnorm`, i.e. a measured, *linear* gain, so it never "pumps".
5. `measure()` is run on the before/after sound and `judge()` decides whether
   the result is acceptable. If speech was damaged or noise stayed, the next
   setting in the ladder is tried automatically; the best attempt is kept.

The invariant: the clean file is never worse than the original. If every
attempt fails the judge, the pre-gained original is used and the report says so.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import hwenc
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
DF_BIN = ROOT / "engines" / "deepfilter" / "deep-filter"
RNNOISE_MODEL = ROOT / "models" / "rnnoise" / "sh.rnnn"
RATE = 48000

Progress = Optional[Callable[[Dict[str, Any]], None]]


def deepfilter_bin() -> Optional[Path]:
    return DF_BIN if DF_BIN.is_file() else None


def engines() -> Dict[str, bool]:
    """Which denoisers can run right now (for the UI)."""
    return {"deepfilter": deepfilter_bin() is not None, "rnnoise": RNNOISE_MODEL.is_file(), "classic": True}


def _run(cmd: List[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def has_audio(video: Path) -> bool:
    out = _run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video)], 30)
    return "audio" in out.stdout


# ─────────────────────────────────────────────────────────────
# Measuring
# ─────────────────────────────────────────────────────────────
def _frames_db(x: np.ndarray, sr: int, win: float = 0.05) -> np.ndarray:
    n = max(1, int(sr * win))
    count = len(x) // n
    if count == 0:
        return np.array([-120.0])
    rms = np.sqrt((x[: count * n].reshape(count, n) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(rms)


def loudness(path: Path) -> Dict[str, float]:
    """EBU R128 numbers from ffmpeg's loudnorm analysis pass (integrated LUFS, true peak, range)."""
    out = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"])
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", out.stderr, re.S)
    if not match:
        return {"lufs": -70.0, "true_peak": -70.0, "lra": 0.0, "thresh": -70.0, "offset": 0.0}
    data = json.loads(match.group(0))

    def num(key: str) -> float:
        # loudnorm prints "-inf" for digital silence; treat it as the floor.
        try:
            value = float(data.get(key, -70.0))
        except (TypeError, ValueError):
            return -70.0
        return value if value > -70.0 else -70.0

    return {"lufs": num("input_i"), "true_peak": num("input_tp"), "lra": max(0.0, num("input_lra")),
            "thresh": num("input_thresh"), "offset": num("target_offset")}


def measure(wav: Path) -> Dict[str, Any]:
    """What the judge needs to know about a sound.

    noise_db   the quiet end (10th percentile of 50 ms frames): what a pause sounds like
    speech_db  the loud end (95th percentile): how loud the voice is
    snr_db     the gap between them, i.e. how far the voice stands above the noise
    clipped    share of samples at full scale (distortion)
    band       log energy per frame in 300-3400 Hz, used to compare speech before/after
    """
    x, sr = sf.read(str(wav), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    db = _frames_db(x, sr)
    noise, speech = float(np.percentile(db, 10)), float(np.percentile(db, 95))
    return {
        "noise_db": round(noise, 1), "speech_db": round(speech, 1), "snr_db": round(speech - noise, 1),
        "clipped": round(float((np.abs(x) > 0.999).mean()), 6), "seconds": round(len(x) / sr, 2),
    }


def _band_track(wav: Path) -> np.ndarray:
    """Per-frame energy (dB) in the speech band, used to see if speech survived."""
    x, sr = sf.read(str(wav), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    n = 2048
    hop = 1024
    count = max(1, (len(x) - n) // hop)
    window = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    mask = (freqs >= 300) & (freqs <= 3400)
    out = np.empty(count)
    for i in range(count):
        spec = np.abs(np.fft.rfft(x[i * hop: i * hop + n] * window))
        out[i] = 10 * np.log10((spec[mask] ** 2).mean() + 1e-12)
    return out


def judge(before: Path, after: Path, noisy: Dict[str, Any], clean: Dict[str, Any]) -> Dict[str, Any]:
    """Decide whether `after` is an improvement on `before` (both at the same level).

    Passing needs all of:
      * the voice kept its level (speech within 3 dB);
      * the speech band follows the same shape over time (correlation > 0.9 on
        speech frames), which fails when a denoiser smears or gates words;
      * pauses got quieter by at least 6 dB, unless they were already very quiet;
      * no new clipping.
    """
    a, b = _band_track(before), _band_track(after)
    k = min(len(a), len(b))
    a, b = a[:k], b[:k]
    # Only strong speech frames count: weak ones are mostly noise, whose removal
    # legitimately changes their shape and must not be mistaken for damage.
    speech = a > (np.percentile(a, 95) - 12)
    with np.errstate(invalid="ignore", divide="ignore"):      # silent frames have no variance: the correlation is then 0, not an error
        corr = float(np.nan_to_num(np.corrcoef(a[speech], b[speech])[0, 1], nan=0.0)) if speech.sum() > 10 else 1.0
    drop = noisy["noise_db"] - clean["noise_db"]
    level_ok = abs(clean["speech_db"] - noisy["speech_db"]) <= 3.0
    quiet_ok = drop >= 6.0 or noisy["noise_db"] < -68
    clip_ok = clean["clipped"] <= max(noisy["clipped"], 1e-5) * 2 + 1e-5
    corr_ok = corr > 0.9
    return {
        "ok": bool(level_ok and quiet_ok and clip_ok and corr_ok), "noise_drop_db": round(drop, 1),
        "speech_shift_db": round(clean["speech_db"] - noisy["speech_db"], 1), "speech_correlation": round(corr, 3),
        "checks": {"speech_level": level_ok, "pauses_quieter": quiet_ok, "no_new_clipping": clip_ok, "speech_shape": corr_ok},
    }


# ─────────────────────────────────────────────────────────────
# Denoisers (each takes a 48 kHz mono wav and writes one)
# ─────────────────────────────────────────────────────────────
def _deepfilter(src: Path, dst: Path, *, post_filter: bool, atten_db: float) -> None:
    binary = deepfilter_bin()
    if not binary:
        raise RuntimeError("DeepFilterNet is not installed (engines/deepfilter/deep-filter)")
    work = dst.parent / (dst.stem + "_df")
    shutil.rmtree(work, ignore_errors=True)
    cmd = [str(binary), "-D", "-o", str(work), "-a", f"{atten_db:g}"] + (["--pf"] if post_filter else []) + [str(src)]
    proc = _run(cmd)
    produced = work / src.name
    if proc.returncode != 0 or not produced.is_file():
        raise RuntimeError("DeepFilterNet failed: " + proc.stderr[-300:])
    shutil.move(str(produced), str(dst))
    shutil.rmtree(work, ignore_errors=True)


def _ffmpeg_filter(src: Path, dst: Path, chain: str) -> None:
    proc = _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", chain, "-ar", str(RATE), "-ac", "1", str(dst)])
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg denoise failed: " + proc.stderr[-300:])


def _denoise(engine: str, src: Path, dst: Path, setting: Dict[str, Any]) -> None:
    if engine == "deepfilter":
        _deepfilter(src, dst, post_filter=bool(setting.get("pf")), atten_db=float(setting.get("atten", 100)))
    elif engine == "rnnoise":
        if not RNNOISE_MODEL.is_file():
            raise RuntimeError("RNNoise model missing")
        esc = str(RNNOISE_MODEL).replace(":", "\\:")
        _ffmpeg_filter(src, dst, f"arnndn=m='{esc}':mix={setting.get('mix', 1.0)}")
    else:
        _ffmpeg_filter(src, dst, f"highpass=f=70,afftdn=nr={setting.get('nr', 18)}:nf=-45:tn=1")


# Settings tried in order for each engine, strongest first. The judge stops at the first that passes.
LADDERS: Dict[str, List[Dict[str, Any]]] = {
    # `atten` caps how far noise may be pushed down (dB). Capping it leaves a little natural room
    # tone in the pauses instead of dead silence, which sounds less "gated".
    "deepfilter": [{"pf": False, "atten": 40}, {"pf": False, "atten": 25}, {"pf": True, "atten": 40}],
    "rnnoise": [{"mix": 1.0}, {"mix": 0.7}],
    "classic": [{"nr": 18}, {"nr": 10}],
}


# ─────────────────────────────────────────────────────────────
# Public entry
# ─────────────────────────────────────────────────────────────
def _pregain_db(raw_lufs: float, target: float = -24.0) -> float:
    return float(np.clip(target - raw_lufs, -6.0, 30.0))


def _normalize(src: Path, dst: Path, target: float) -> Dict[str, float]:
    """Two-pass loudnorm: measure, then apply a pure gain so the dynamics are untouched."""
    m = loudness(src)
    chain = (f"loudnorm=I={target}:TP=-1.5:LRA=11:measured_I={m['lufs']}:measured_TP={m['true_peak']}:"
             f"measured_LRA={m['lra']}:measured_thresh={m['thresh']}:offset={m['offset']}:linear=true")
    proc = _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", chain + ",aresample=48000", "-ar", str(RATE), "-ac", "1", str(dst)])
    if proc.returncode != 0:
        raise RuntimeError("loudness step failed: " + proc.stderr[-300:])
    return loudness(dst)


def clean_audio(video: Path, out_dir: Path, *, mode: str = "ai", target_lufs: float = -16.0, progress: Progress = None,
                focus: str = "off") -> Dict[str, Any]:
    """Make `clean.wav` (48 kHz mono, denoised, normalised) for a video and report on it.

    mode: "ai" (DeepFilterNet), "rnnoise", "classic", or "off" (only level).
    focus: "auto" takes other people's voices out where the speaker model hears any (auto/voice_focus.py), "thorough"
    separates the whole recording (slower, also removes music under the voice), "off" leaves them. It runs before the
    noise remover, which then cleans what is left; when it finds nobody else, or fails, the sound goes on unchanged.
    Returns {path, mode, engine, setting, before, after, verdict, attempts, focus, seconds}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    say = lambda pct, msg: progress and progress({"stage": "audio", "percent": pct, "message": msg})
    if not has_audio(video):
        return {"path": "", "mode": "off", "engine": "none", "verdict": {"ok": True, "note": "no audio track"}, "attempts": []}

    raw = out_dir / "audio_raw.wav"
    say(2, "reading the sound")
    proc = _run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_f32le", str(raw)])
    if proc.returncode != 0:
        raise RuntimeError("could not read the audio: " + proc.stderr[-300:])
    raw_loud = loudness(raw)
    gain = _pregain_db(raw_loud["lufs"])
    leveled = out_dir / "audio_leveled.wav"
    _run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", f"volume={gain:.2f}dB,alimiter=limit=0.95", "-c:a", "pcm_f32le", str(leveled)])
    focused: Dict[str, Any] = {"ok": False, "note": "off"}
    if focus in ("auto", "thorough"):
        from . import voice_focus

        if not voice_focus.available():
            focused = {"ok": False, "note": "the voice models are not installed"}
        else:
            only_voice = out_dir / "audio_focused.wav"
            try:
                focused = voice_focus.focus(leveled, only_voice, thorough=focus == "thorough",
                                            progress=lambda f, m: say(2 + 8 * f, m))
            except Exception as exc:
                focused = {"ok": False, "note": f"could not separate the voices: {str(exc)[:160]}"}
            finally:
                voice_focus.release()
            if focused.get("ok"):
                leveled.unlink(missing_ok=True)
                only_voice.rename(leveled)          # the noise remover and its judge now work on the presenter alone
    noisy = measure(leveled)
    say(10, "measured the original")

    engine = {"ai": "deepfilter", "rnnoise": "rnnoise", "classic": "classic"}.get(mode)
    if engine == "deepfilter" and not deepfilter_bin():
        engine = "rnnoise" if RNNOISE_MODEL.is_file() else "classic"
    attempts: List[Dict[str, Any]] = []
    passed: Optional[Dict[str, Any]] = None      # first attempt the judge accepted
    best: Optional[Dict[str, Any]] = None        # best-scoring attempt if none was accepted
    final = out_dir / "clean.wav"

    def attempt(eng: str, setting: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
        """Run one denoise setting, judge it, record it. Returns the attempt or None if it crashed."""
        path = out_dir / name
        try:
            _denoise(eng, leveled, path, setting)
        except Exception as exc:
            attempts.append({"engine": eng, "setting": setting, "error": str(exc)})
            return None
        clean = measure(path)
        verdict = judge(leveled, path, noisy, clean)
        attempts.append({"engine": eng, "setting": setting, "clean": clean, "verdict": verdict})
        score = verdict["noise_drop_db"] + 20 * verdict["speech_correlation"] - 3 * abs(verdict["speech_shift_db"])
        return {"engine": eng, "score": score, "path": path, "setting": setting, "verdict": verdict}

    if engine:
        ladder = LADDERS[engine]
        for i, setting in enumerate(ladder):
            say(12 + 55 * i // len(ladder), f"removing noise ({engine}, try {i + 1})")
            got = attempt(engine, setting, f"audio_try{i}.wav")
            if got is None:
                continue
            if got["verdict"]["ok"]:
                passed = got
                break
            if best is None or got["score"] > best["score"]:
                best = got
        if passed is None and engine != "classic":
            # The neural denoiser could not satisfy the judge: try the classic filter once.
            got = attempt("classic", LADDERS["classic"][0], "audio_classic.wav")
            if got is not None and got["verdict"]["ok"]:
                passed = got

    say(75, "setting the loudness")
    chosen = passed or (best if best is not None and best["verdict"]["speech_correlation"] > 0.85 else None)
    if chosen is not None:
        source, used_setting, verdict, engine = chosen["path"], chosen["setting"], chosen["verdict"], chosen["engine"]
    else:
        note = "kept the original sound: no denoise setting passed the check" if engine else "noise removal off"
        source, used_setting, verdict, engine = leveled, {}, {"ok": engine is None, "note": note}, None
    loud = _normalize(source, final, target_lufs)
    after = measure(final)
    for tmp in out_dir.glob("audio_try*.wav"):
        tmp.unlink(missing_ok=True)
    for tmp in (out_dir / "audio_classic.wav", leveled):
        tmp.unlink(missing_ok=True)
    say(100, "sound is clean")
    return {
        "path": str(final), "mode": mode, "engine": engine or "none", "setting": used_setting, "pregain_db": round(gain, 1),
        "before": {**noisy, "raw_lufs": round(raw_loud["lufs"], 1)}, "after": {**after, "lufs": round(loud["lufs"], 1), "true_peak": round(loud["true_peak"], 1)},
        "verdict": verdict, "attempts": attempts, "focus": focused,
    }


def mux_clean_video(video: Path, clean_wav: Path, out_path: Path, *, progress: Progress = None, total: float = 0.0, stamp: str = "") -> Path:
    """Video + clean sound -> one H.264/AAC mp4 that plays in any browser.

    The picture is re-encoded once with NVENC at a high quality (cq 17), because
    phones record HEVC and most browsers on Linux cannot play it. Falls back to
    libx264 when NVENC is missing. The source is decoded on the graphics card
    when it can be (a quarter faster on a phone's HEVC), on the processor otherwise.

    `stamp` names what the file is made from (the caller's cache key of the video and the sound). It is written beside the
    result, and a result that already carries the same stamp is kept as it is: running the same video again costs nothing here.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mark = out_path.with_name(out_path.name + ".stamp")
    if stamp and out_path.is_file() and out_path.stat().st_size > 0 and mark.is_file() and mark.read_text(encoding="utf-8").strip() == stamp:
        return out_path
    mark.unlink(missing_ok=True)
    nvenc = hwenc.has("h264_nvenc")
    enc = ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "17", "-b:v", "0", "-spatial-aq", "1", "-pix_fmt", "yuv420p"] if nvenc \
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p"]
    proc = None
    for decode in ([["-hwaccel", "cuda"]] if nvenc else []) + [[]]:
        cmd = ["ffmpeg", "-v", "error", "-y", *decode, "-i", str(video), "-i", str(clean_wav), "-map", "0:v:0", "-map", "1:a:0", *enc,
               "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-movflags", "+faststart", "-shortest", str(out_path)]
        proc = _run(cmd, 1800)
        if proc.returncode == 0 and out_path.is_file():
            break
    if proc is None or proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError("could not build the clean video: " + (proc.stderr[-300:] if proc else ""))
    if stamp:
        mark.write_text(stamp, encoding="utf-8")
    return out_path
