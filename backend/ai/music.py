"""Instrumental music generation: YuE2 (audio.cpp) first, ACE-Step (acestep.cpp `ace-server`) as the other engine.

**YuE2-3B** is the stronger model by benchmark (SongBench 6.73 against 6.01 for ACE-Step 1.5), but it is a SONG model: it
was trained to sing a lyric. Asked for an instrumental (`[instrumental]` in place of the lyric) it still put a voice in about
half of the test tracks on this machine, with and without the community instrumental adapter. So a YuE2 track is never
trusted unheard: `has_voice` lets Whisper listen to it (music with no voice gives it 3-4 stray words, a sung lyric 11-30), a
track with a voice is made again with a new seed (about 12 s each), and when every try sings the job moves to ACE-Step if it
is installed. YuE2 runs as one `audiocpp_cli` process per track; on an 8 GB card its decoder fits about 40 s of sound, so a
longer request is that track looped with crossfades (`loop_to`).

**ACE-Step** has a trained "no vocals" condition and makes up to five minutes in one go. Two server calls make one track:

    POST /lm      caption + "[Instrumental]" -> the planner model fills in
                  tempo, key and the audio codes, returned as an enriched
                  request;
    POST /synth   that request -> the diffusion model renders it, returned as
                  multipart/mixed (one audio part per track, plus a latent
                  part we ignore).

Both are queued jobs: the POST returns `{"id": N}`, `GET /job?id=N` reports
`running | done | failed`, `GET /job?id=N&result=1` fetches the result.

The same code talks to the engine we start ourselves and to a remote ACE-Step
server a user added as a provider, because the protocol is identical.
Vocals are never requested: `lyrics` is always `[Instrumental]`, which is the
exact "no vocals" condition the model was trained with.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import tempfile
import time
from email import message_from_bytes
from email.policy import default as email_policy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

from . import catalog, clients, router, runtimes

Progress = Optional[Callable[[Dict[str, Any]], None]]

MIN_SECONDS, MAX_SECONDS = 10, 300

# Style presets. `caption` is what the model reads; `bpm` is a (low, high)
# range the tempo is picked from so repeated generations differ.
MOODS: List[Dict[str, Any]] = [
    {"id": "chill_lofi", "label": "Chill lo-fi", "bpm": (72, 86), "caption": "lo-fi hip hop, chill, mellow Rhodes piano, dusty soft drums, warm round bass, vinyl crackle, relaxed late night study"},
    {"id": "calm_ambient", "label": "Calm ambient", "bpm": (58, 70), "caption": "calm ambient, slow evolving synth pads, soft piano, spacious reverb, peaceful, gentle and airy"},
    {"id": "catchy_pop", "label": "Catchy pop", "bpm": (108, 124), "caption": "upbeat catchy pop instrumental, bright synth lead with a memorable hook, punchy drums, bouncy bass, danceable, feel good"},
    {"id": "happy_acoustic", "label": "Happy acoustic", "bpm": (98, 114), "caption": "happy acoustic folk pop, strummed acoustic guitar, hand claps, light percussion, ukulele, sunny and uplifting"},
    {"id": "cinematic_epic", "label": "Cinematic epic", "bpm": (84, 104), "caption": "epic cinematic orchestral, big taiko drums, soaring strings, brass swells, dramatic build, trailer music"},
    {"id": "sad_piano", "label": "Sad piano", "bpm": (58, 72), "caption": "emotional solo piano, melancholic, soft strings, slow and intimate, heartfelt"},
    {"id": "corporate", "label": "Upbeat corporate", "bpm": (100, 118), "caption": "upbeat corporate background music, motivational, light electronic, bright piano, clean drums, positive and inspiring"},
    {"id": "edm", "label": "Energetic EDM", "bpm": (124, 130), "caption": "energetic EDM, driving four-on-the-floor kick, bright supersaw lead, building tension and a big drop"},
    {"id": "trap", "label": "Dark trap beat", "bpm": (136, 150), "caption": "modern trap beat, deep 808 bass, rolling hi-hats, dark atmospheric pads, minimal melody"},
    {"id": "jazz_cafe", "label": "Jazz cafe", "bpm": (88, 108), "caption": "smooth jazz cafe, upright bass, brushed drums, warm electric piano, relaxed swing, cozy"},
    {"id": "synthwave", "label": "Synthwave", "bpm": (100, 118), "caption": "retro synthwave, analog arpeggios, gated reverb drums, neon nostalgic 80s night drive"},
    {"id": "suspense", "label": "Tense suspense", "bpm": (70, 90), "caption": "tense suspenseful underscore, low drones, pulsing strings, sparse percussion, unsettling and cinematic"},
    {"id": "travel_vlog", "label": "Travel vlog", "bpm": (100, 116), "caption": "bright travel vlog music, acoustic guitar and ukulele, light percussion, adventurous and positive, whistling"},
    {"id": "workout", "label": "Workout energy", "bpm": (126, 140), "caption": "high energy workout, driving rock drums, punchy bass, distorted guitar riffs, motivational and aggressive"},
    {"id": "romantic", "label": "Romantic", "bpm": (66, 80), "caption": "romantic instrumental, warm piano and soft strings, gentle acoustic guitar, tender and dreamy"},
    {"id": "playful", "label": "Playful & cute", "bpm": (104, 120), "caption": "playful whimsical, glockenspiel, pizzicato strings, bouncy bass, cheerful and cute, cartoon feel"},
    {"id": "boom_bap", "label": "Boom-bap hip hop", "bpm": (84, 94), "caption": "classic boom bap hip hop beat, dusty sampled drums, jazzy keys loop, deep upright bass, head nodding"},
    {"id": "nature_meditation", "label": "Meditation", "bpm": (50, 62), "caption": "meditation music, singing bowls, soft flute, gentle drone, nature atmosphere, deeply relaxing"},
    {"id": "persian_folk", "label": "Persian folk (experimental)", "bpm": (80, 100), "caption": "Persian traditional instrumental, santur and tar, ney flute, daf frame drum, dastgah Shur, warm and nostalgic"},
]


def moods_public() -> List[Dict[str, Any]]:
    return [{"id": m["id"], "label": m["label"], "bpm": list(m["bpm"]), "caption": m["caption"]} for m in MOODS]


def mood(mood_id: str) -> Optional[Dict[str, Any]]:
    return next((m for m in MOODS if m["id"] == mood_id), None)


# ─────────────────────────────────────────────────────────────
# Talking to the server
# ─────────────────────────────────────────────────────────────
def _wait(c: httpx.Client, base: str, headers: Dict[str, str], job: str, *, timeout: float,
          on_tick: Optional[Callable[[float], None]] = None) -> None:
    deadline, started = time.time() + timeout, time.time()
    while time.time() < deadline:
        status = c.get(f"{base}/job", params={"id": job}, headers=headers).json().get("status")
        if status == "done":
            return
        if status in ("failed", "cancelled"):
            raise clients.ProviderCallError("The music engine could not render this request")
        if on_tick:
            on_tick(time.time() - started)
        time.sleep(0.7)
    raise clients.ProviderCallError("Music generation timed out")


def _submit(c: httpx.Client, base: str, headers: Dict[str, str], path: str, body: Any) -> str:
    resp = c.post(f"{base}{path}", json=body, headers=headers)
    if resp.status_code >= 400:
        try:
            msg = resp.json().get("error", resp.text)
        except Exception:
            msg = resp.text
        raise clients.ProviderCallError(f"Music engine error: {str(msg)[:200]}")
    return str(resp.json()["id"])


def _audio_parts(content_type: str, body: bytes) -> List[tuple[str, bytes]]:
    """(mime type, bytes) of every audio part in a multipart/mixed reply."""
    msg = message_from_bytes(f"Content-Type: {content_type}\r\n\r\n".encode() + body, policy=email_policy)
    out = []
    for part in msg.iter_parts():
        ctype = part.get_content_type()
        if ctype.startswith("audio/"):
            out.append((ctype, part.get_payload(decode=True)))
    return out


def _probe_seconds(path: Path) -> float:
    # One retry: a probe that fails once (the file is still being written by the loop encode, or ffprobe is
    # starved under load) must not read as a zero-length track — zero makes callers treat real audio as empty.
    for attempt in range(2):
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                 capture_output=True, text=True, timeout=20)
            seconds = round(float(out.stdout.strip()), 2)
            if seconds > 0:
                return seconds
        except Exception:
            pass
        if attempt == 0:
            time.sleep(0.3)
    return 0.0


def _render(conn: clients.Conn, request: Dict[str, Any], variations: int, progress: Progress) -> List[tuple[str, bytes, Dict[str, Any]]]:
    base, headers = conn.base_url.rstrip("/"), clients._headers(conn)
    est = request.get("duration") or 60

    def tick(stage: str, lo: float, hi: float, expected: float):
        def inner(elapsed: float) -> None:
            if progress:
                # Asymptotic: approaches `hi` without ever claiming to be done.
                frac = 1 - 2.718 ** (-elapsed / max(1.0, expected))
                progress({"stage": stage, "percent": round(lo + (hi - lo) * frac, 1)})
        return inner

    with clients.client(conn, max(conn.timeout, 900)) as c:
        if progress:
            progress({"stage": "planning", "percent": 5.0})
        plan_job = _submit(c, base, headers, "/lm", dict(request, lm_batch_size=variations))
        _wait(c, base, headers, plan_job, timeout=600, on_tick=tick("planning", 5, 35, 8))
        plans = c.get(f"{base}/job", params={"id": plan_job, "result": 1}, headers=headers).json()
        if not isinstance(plans, list) or not plans:
            raise clients.ProviderCallError("The music planner returned nothing")
        synth_job = _submit(c, base, headers, "/synth", plans)
        _wait(c, base, headers, synth_job, timeout=1800, on_tick=tick("rendering", 36, 96, max(10.0, est * 0.25)))
        resp = c.get(f"{base}/job", params={"id": synth_job, "result": 1}, headers=headers)
        resp.raise_for_status()
        parts = _audio_parts(resp.headers.get("content-type", ""), resp.content)
    if not parts:
        raise clients.ProviderCallError("The music engine returned no audio")
    return [(ctype, data, plans[min(i, len(plans) - 1)]) for i, (ctype, data) in enumerate(parts)]


# ─────────────────────────────────────────────────────────────
# YuE2 (audio.cpp)
# ─────────────────────────────────────────────────────────────
YUE2_TOKENS_PER_SECOND = 25         # one semantic token is 40 ms of music
YUE2_MAX_SECONDS = 40               # what the decoder fits in the video memory an 8 GB card has left (60 s ran out)
YUE2_TRIES = 3                      # tracks made before giving up on an instrumental
VOICE_WORDS = 6                     # Whisper words in a track above which it has a voice (instrumentals gave 3-4, sung ones 11-30)


def yue2_command(binary: str, entry: Dict[str, Any], style: str, seconds: int, seed: int, out: Path, adapter: bool) -> List[str]:
    """The `audiocpp_cli` call for one instrumental track.

    `adapter` adds the instrumental LoRA, which needs the model to plan a score first (`cot=full`, about twice as slow);
    without it the plain model is asked directly. Both are used, on different tries, because neither is reliably voiceless.
    """
    files = catalog.paths(entry)
    root = files["model"].parent
    cmd = [binary, "--task", "gen", "--family", "yue2", "--model", str(root), "--backend", "cuda" if "cuda" in binary else "cpu", "--threads", "8",
           "--session-option", f"yue2.model_gguf={files['model'].name}", "--session-option", f"yue2.vae_gguf={files['vae'].name}",
           "--lyrics", "[instrumental]", "--request-option", f"style={style}", "--request-option", f"cot={'full' if adapter else 'off'}",
           "--request-option", f"semantic_max_tokens={max(250, min(YUE2_MAX_SECONDS, seconds) * YUE2_TOKENS_PER_SECOND)}",
           "--seed", str(seed), "--out", str(out)]
    if adapter and "lora" in files and files["lora"].is_file():
        cmd += ["--session-option", f"yue2.ar_lora={files['lora'].name}"]
    return cmd


def has_voice(path: Path) -> Optional[bool]:
    """Does Whisper hear words in this track? None when it cannot listen (the track is then used unchecked)."""
    try:
        from transcriber import VideoTranscriber

        model = VideoTranscriber(model_size="large-v3-turbo", device="cuda")._get_model()
        with VideoTranscriber._DECODE_LOCK:
            segments, _ = model.transcribe(str(path), vad_filter=False, beam_size=1, condition_on_previous_text=False)
            words = len(" ".join(seg.text for seg in segments).split())
        return words > VOICE_WORDS
    except Exception:
        return None


def loop_to(src: Path, seconds: float, out: Path, fade: float = 2.0) -> Path:
    """`src` repeated with `fade`-second crossfades until it lasts `seconds`, written as a 192 kbit mp3.

    A track already long enough is only trimmed and re-encoded. The join blends the end of one pass into the start of the
    next, so a loop point is a soft swell instead of a click.
    """
    have = _probe_seconds(src)
    copies = 1 if have <= 0 or have >= seconds else int((seconds - fade) // max(1.0, have - fade)) + 1
    cmd = ["ffmpeg", "-v", "error", "-y"] + ["-i", str(src)] * copies
    if copies > 1:
        chain, last = [], "0:a"
        for k in range(1, copies):
            chain.append(f"[{last}][{k}:a]acrossfade=d={fade}:c1=tri:c2=tri[x{k}]")
            last = f"x{k}"
        cmd += ["-filter_complex", ";".join(chain), "-map", f"[{last}]"]
    cmd += ["-t", f"{seconds:.2f}", "-codec:a", "libmp3lame", "-b:a", "192k", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not out.is_file():
        raise runtimes.EngineError("The music track could not be finished: " + proc.stderr[-200:])
    return out


def _yue2_tracks(entry: Dict[str, Any], style: str, seconds: int, bpm: int, seed: int, variations: int, progress: Progress) -> List[tuple[str, bytes, Dict[str, Any]]]:
    """`variations` YuE2 tracks as (mime, mp3 bytes, info), each one checked for a voice. Raises EngineError when none is usable."""
    binary = runtimes.audiocpp_cli_bin()
    if not binary:
        raise runtimes.EngineError("Install the YuE2 music engine in AI Models before generating a soundtrack.")
    text = style + (f", {bpm} BPM" if bpm else "")
    rendered: List[tuple[str, bytes, Dict[str, Any]]] = []
    rng = random.Random(seed if seed >= 0 else None)
    with tempfile.TemporaryDirectory() as tmp:
        for v in range(variations):
            good: Optional[Path] = None
            used = 0
            for attempt in range(YUE2_TRIES):
                used = rng.randrange(1, 2 ** 31)
                wav = Path(tmp) / f"v{v}_{attempt}.wav"
                if progress:
                    progress({"stage": "rendering" if attempt == 0 else "rendering again (a voice was heard)",
                              "percent": round(5 + 90 * (v + attempt / YUE2_TRIES) / variations, 1)})
                runtimes.free_gpu()
                cmd = yue2_command(binary, entry, text, seconds, used, wav, adapter=attempt == 1)
                proc = subprocess.run(cmd, capture_output=True, text=True, env=runtimes._child_env(), timeout=900)
                if proc.returncode != 0 or not wav.is_file():
                    tail = (proc.stdout + proc.stderr)[-300:]
                    if "out of memory" in tail.lower():
                        raise runtimes.EngineError("YuE2 ran out of video memory. Close other GPU programs or press 'Free GPU memory' and try again.")
                    raise runtimes.EngineError("YuE2 could not make this track: " + tail.strip().splitlines()[-1] if tail.strip() else "YuE2 failed")
                if has_voice(wav) is not True:
                    good = wav
                    break
            runtimes.release_whisper()
            if good is None:
                raise runtimes.EngineError(f"YuE2 put a voice in all {YUE2_TRIES} tries of this track")
            mp3 = loop_to(good, float(seconds), Path(tmp) / f"v{v}.mp3")
            rendered.append(("audio/mpeg", mp3.read_bytes(), {"seed": used, "bpm": bpm}))
    return rendered


def _ace_entry() -> Optional[Dict[str, Any]]:
    """An installed ACE-Step build, for when YuE2 cannot deliver an instrumental."""
    return next((e for i in router.PREFERENCE.get("music", []) if (e := catalog.get(i)) and e.get("runtime") == "acestep" and catalog.is_installed(e)), None)


# ─────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────
def generate(
    caption: str,
    duration: float,
    out_dir: Path,
    *,
    bpm: int = 0,
    key: str = "",
    seed: int = -1,
    variations: int = 1,
    mood_id: str = "",
    progress: Progress = None,
) -> List[Dict[str, Any]]:
    """Make `variations` instrumental tracks and save them into `out_dir`.

    Returns `[{path, name, seconds, bpm, key, caption, seed, engine}]`. Raises
    router.NoRoute / ProviderCallError / EngineError with a readable message.
    `engine` is the model that made the track (YuE2 hands over to ACE-Step when it cannot stop singing).
    """
    preset = mood(mood_id)
    text = (caption or (preset or {}).get("caption", "")).strip()
    if not text:
        raise clients.ProviderCallError("Describe the music you want, or pick a style")
    seconds = int(min(MAX_SECONDS, max(MIN_SECONDS, round(duration))))
    if not bpm and preset:
        lo, hi = preset["bpm"]
        bpm = (lo + hi) // 2
    request: Dict[str, Any] = {
        "caption": text + ", instrumental, no vocals", "lyrics": "[Instrumental]", "duration": seconds,
        "bpm": int(bpm or 0), "keyscale": key, "vocal_language": "unknown", "seed": seed,
        "inference_steps": 8, "shift": 3.0, "output_format": "mp3", "mp3_bitrate": 192,
    }
    variations = max(1, min(4, variations))
    target = router.resolve("music")
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = target.label
    if target.kind == "provider":
        if target.model:
            request["synth_model"] = target.model
        rendered = _render(target.conn_for_provider(), request, variations, progress)
    else:
        entry = target.entry or {}
        rendered = []
        if entry.get("runtime") == "audiocpp":
            try:
                rendered = _yue2_tracks(entry, text + ", instrumental, no vocals", seconds, int(bpm or 0), seed, variations, progress)
            except runtimes.EngineError:
                # YuE2 failed or sang on every try: ACE-Step, which has a trained "no vocals" mode, makes the track when it is installed.
                entry = _ace_entry() or {}
                if not entry:
                    raise
                engine = entry["name"] + " (YuE2 could not make an instrumental)"
        if not rendered:
            request["synth_model"], request["lm_model"] = entry.get("synth_model", ""), entry.get("lm_model", "")
            with runtimes.ace.use("music") as base:
                conn = clients.Conn(base_url=base, protocol="acestep", label=engine, timeout=1800.0, local=True)
                try:
                    rendered = _render(conn, request, variations, progress)
                except (httpx.TransportError, clients.ProviderCallError) as exc:
                    # The engine can die mid-job (out of video memory): say why, not "connection reset".
                    if not runtimes.ace.alive():
                        raise runtimes.EngineError(f"The music engine {runtimes.ace.crash_reason()}") from exc
                    raise

    results = []
    for ctype, data, plan in rendered:
        digest = hashlib.sha1(data).hexdigest()[:10]
        path = out_dir / f"audio_ai_music_{digest}.{'wav' if 'wav' in ctype else 'mp3'}"
        path.write_bytes(data)
        results.append({
            "path": str(path), "name": path.name, "seconds": _probe_seconds(path),
            "bpm": plan.get("bpm") or request["bpm"], "key": plan.get("keyscale") or key, "caption": text,
            "seed": plan.get("seed", seed), "engine": engine,
        })
    if progress:
        progress({"stage": "done", "percent": 100.0})
    return results
