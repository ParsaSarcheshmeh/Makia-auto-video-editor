"""Companion bridge: the studio's AI engines, offered to MakiaChat on the same computer.

Why it exists
-------------
The graphics card is small (8 GB) and `ai/runtimes.py` owns it: one heavy model at a time, swapped by the managers there. A
second program that started its own llama-server or sd-server would fight the studio for video memory, and both would crash
or crawl. So MakiaChat starts no engine at all; it asks the studio through this bridge, and the studio's own managers start,
share and swap the engines. What that gives the person chatting:

* **The same model, in sync.** A chat request goes to the chat model the studio has loaded right now (Gemma 4 E4B NVFP4 when
  Auto Edit is using it), the very same process; when nothing is loaded, to the model the studio would load for its own main
  work (the `autoedit` route). Switch the studio to another model and MakiaChat follows on its next message.
* **The same painter.** A picture is painted by the model the studio's "image" route names (FLUX.3 Image Klein by default), at
  the quick step count its catalog entry gives, so a chat picture and an Auto Edit picture come from one model.
* **No tug of war.** A picture waits for a running Auto Edit job (the studio's graphics-card lock, `auto.jobs._run_lock`)
  instead of tearing its model down, and two pictures never paint at once.

Who may call
------------
Only programs on this computer (the LAN gate marks every other device as a guest), and only with the key kept in
`cache/companion.key` (made on first use, readable by this user alone). MakiaChat reads that file; a page in a browser
never sees it.

Endpoints
---------
    GET  /api/companion/status              which models answer, what is loaded, whether the card is busy, voices
    POST /api/companion/chat                an OpenAI chat body; streams server-sent events when "stream" is true
    POST /api/companion/image               {prompt, width, height, seed?, references?: [base64 PNG/JPEG]} -> {job}
    GET  /api/companion/image/{job}         {state: waiting|working|done|failed|cancelled, why?, picture? (base64 PNG), seconds}
    DELETE /api/companion/image/{job}       cancel a picture that has not started painting
    POST /api/companion/transcribe          raw audio bytes (any format ffmpeg reads), ?language=auto|fa|en|...
    POST /api/companion/speak               {text, voice?, speed?} -> audio/wav (voice "omni-female"/"omni-male": OmniVoice,
                                            503 when it cannot speak right now; otherwise a Piper voice)
    POST /api/companion/voices/{id}/install download a Piper voice (the studio's own downloader and address list)
    POST /api/companion/free                take the studio's idle engines off the card (a guest is about to load its
                                            own model) -> {freed, busy, working: [engine names still working]}
    POST /api/companion/guests              {name, leave, label}: a program on this computer that runs its own model on
                                            the card; `leave` (a loopback URL) is called before the studio loads one
    GET  /api/companion/models              every installed GGUF chat model that can be chosen (curated, dropped into
                                            models/ai/llm, from Hugging Face, found from other programs), each with where
                                            it would run on this computer (library.py)
    POST /api/companion/llama-command       {id, port, attempt?, ctx?, slots?, fit_target?, vision?}: the llama-server command line for
                                            one of them, with the studio's own settings for it (runtimes.llama_command);
                                            `fit_target` is the MiB of the card the caller keeps free beside the model
                                            (the models list takes the same as ?headroom=)

Guests
------
MakiaChat runs its own chat model, chosen from this library (`/models`) and started with the settings `/llama-command`
returns; the studio does not manage the process. It registers here once that model is up. Whenever the studio is about to start an engine (`runtimes.free_gpu`), `_guests_leave` POSTs to
every registered leave address with the companion key and waits for the answer, so the guest's model is off the card
before the studio's one loads. In the other direction, the guest calls /free before it loads its model.
"""
from __future__ import annotations

import base64
import hmac
import json
import re
import secrets
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

import sharing
import spoken_language
from ai import catalog, ctc, image, router as route, runtimes
from auto import jobs as auto_jobs
from manual import speech

from . import library, omni

KEY_FILE = runtimes.ROOT / "cache" / "companion.key"
IMAGE_MODEL = "qwen-image-2.1-turbo"        # only used when the "image" route names no local picture model and nothing preferred is installed
VISION = Path("llm/mmproj-Qwen3VL-8B-Instruct-F16.gguf")     # lets Qwen-Image read a reference picture (edits), under MODELS_DIR
MAX_AUDIO = 25_000_000          # bytes of uploaded sound accepted (a 2 minute phone recording is a few MB)
MAX_AUDIO_SECONDS = 180
MAX_IMAGE_SIDE = 1344
MAX_IMAGE_PIXELS = 1024 * 1024
# Chat pictures: 6 of the turbo model's 8 steps. On this card a 768 x 768 picture paints in about 19 s instead of 48 s for
# 1024 x 1024 at 8 steps, and the lettering inside pictures stays as sharp (5 steps starts to blur it).
FAST_STEPS = 6
FAST_SIGMAS = "1.0,0.95418,0.89508,0.845148,0.704534,0.414568,0.0"
MIN_IMAGE_SIDE = 256
MAX_REFERENCES = 3
MAX_JOBS = 60
MAX_WAITING = 8                 # pictures queued at once (each takes 15-60 s, so more would wait for many minutes)
_PERSIAN = re.compile(r"[؀-ۿ]")


# ─────────────────────────────────────────────────────────────
# The key
# ─────────────────────────────────────────────────────────────
_key_lock = threading.Lock()


def companion_key() -> str:
    """The shared secret, made once (48 random characters) and kept in a file only this user can read."""
    with _key_lock:
        try:
            text = KEY_FILE.read_text().strip()
            if len(text) >= 32:
                return text
        except OSError:
            pass
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        text = secrets.token_urlsafe(36)
        tmp = KEY_FILE.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.chmod(0o600)
        tmp.replace(KEY_FILE)
        return text


def _guard(request: Request) -> None:
    """Loopback callers with the right key only. Guests (other devices) are refused even with a key."""
    if sharing.is_guest():
        raise HTTPException(403, "The companion bridge only answers programs on this computer")
    given = request.headers.get("x-companion-key", "")
    if not given or not hmac.compare_digest(given.encode(), companion_key().encode()):
        raise HTTPException(401, "Wrong or missing companion key")


# ─────────────────────────────────────────────────────────────
# Which chat model answers
# ─────────────────────────────────────────────────────────────
def _usable_chat(entry: Optional[Dict[str, Any]]) -> bool:
    return bool(entry and entry.get("runtime") == "llama" and catalog.is_installed(entry))


def _has_projector(entry: Dict[str, Any]) -> bool:
    try:
        p = catalog.paths(entry).get("mmproj")
        return bool(p and Path(p).is_file())
    except Exception:  # noqa: BLE001 - a broken entry simply has no projector
        return False


def chat_entry() -> Tuple[Dict[str, Any], bool]:
    """(catalog entry, already loaded?) of the model MakiaChat should talk to.

    1. The model the studio has on the card right now, when it is a general model that can see (the `vision` task): the same
       process answers both apps, so nothing is swapped. A specialist that happens to be loaded (TimeLens watching footage, a
       translation model) is not used for chat.
    2. Otherwise the studio's own main brain: the `autoedit` route (Gemma 4 E4B NVFP4 here), then `ideas`. That is the model
       the studio would load next for its own work, so the two stay on one model.
    Raises route.NoRoute when no local chat model is installed."""
    key = runtimes.llama.key if runtimes.llama.alive() else None
    if key:
        loaded = catalog.get(key[0])
        if _usable_chat(loaded) and "vision" in loaded.get("tasks", []) and _has_projector(loaded):
            return loaded, True
    for task in ("autoedit", "ideas", "vision"):
        try:
            target = route.resolve(task)
        except route.NoRoute:
            continue
        if target.kind == "local" and _usable_chat(target.entry):
            return target.entry, bool(key and key[0] == target.entry["id"])
    raise route.NoRoute("No local chat model is installed in the video studio (AI Models tab).")


def _hears(entry: Dict[str, Any]) -> bool:
    """Gemma 4 E2B/E4B projectors carry an audio encoder; nothing else here does."""
    return entry.get("family") == "gemma" and str(entry.get("generation", "")) == "4" and _has_projector(entry)


# ─────────────────────────────────────────────────────────────
# Pictures
# ─────────────────────────────────────────────────────────────
def image_entry() -> Optional[Dict[str, Any]]:
    """The picture model chat pictures are painted with: the one the studio's "image" route names (FLUX.3 Image Klein unless the
    person chose another), when it is a local stable-diffusion.cpp model; else Qwen-Image Turbo. None when neither exists."""
    try:
        target = route.resolve("image")
        if target.kind == "local" and (target.entry or {}).get("runtime") == "sd":
            return target.entry
    except route.NoRoute:
        pass
    return catalog.get(IMAGE_MODEL)


def _reads_references(entry: Dict[str, Any]) -> bool:
    """Qwen-Image looks at a reference picture through its own vision projector (`--llm_vision`); FLUX.3 takes the pictures as
    reference images directly."""
    return str(entry.get("family", "")).startswith("qwen-image")


def image_ready() -> Tuple[bool, str]:
    entry = image_entry()
    if not entry:
        return False, "No picture model is set up in the video studio (AI Models tab)"
    if not catalog.is_installed(entry):
        return False, f"{entry['name']} is not downloaded (video studio, AI Models tab)"
    if _reads_references(entry) and not (catalog.MODELS_DIR / VISION).is_file():
        return False, f"The picture reader {VISION.name} is missing (needed to edit pictures)"
    if not runtimes.sd_server_bin():
        return False, "The sd-server engine is not built (scripts/setup_ai_engines.sh)"
    return True, ""


def _quick(args: List[str]) -> List[str]:
    """The studio's Qwen-Image command line, tuned for chat speed: FAST_STEPS steps on Qwen's own schedule (FAST_SIGMAS, a
    subset of the 8-step one) and a thin seam between the tiles the picture is decoded in (the default half-tile overlap
    decodes every pixel about four times). Studio pictures keep the full settings; only the chat's engine uses these."""
    out, i = [], 0
    while i < len(args):
        if args[i] in ("--steps", "--sigmas"):
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out + ["--steps", str(FAST_STEPS), "--sigmas", FAST_SIGMAS, "--vae-tile-overlap", "0.125"]


def _image_key() -> Tuple[str, ...]:
    """The sd-server command line. One key for making AND editing pictures, sized 1024 so tiling is on; each request then asks for
    its own width and height (and, for a model with `quick_steps`, its own step count), which sd-server honours, so changing the
    shape of a picture never restarts the engine. Qwen-Image's tuned schedule (`_quick`) and its vision projector are part of
    its key; FLUX.3's key is the studio's own."""
    ok, why = image_ready()
    if not ok:
        raise runtimes.EngineError(why)
    entry = image_entry() or {}
    args = image._model_args(entry, "", 1024, 1024)
    if _reads_references(entry):
        return (runtimes.sd_server_bin() or "", *_quick(args), "--llm_vision", str(catalog.MODELS_DIR / VISION))
    return (runtimes.sd_server_bin() or "", *args)


def _snap(v: float) -> int:
    return int(max(MIN_IMAGE_SIDE, min(MAX_IMAGE_SIDE, round(v / 64) * 64)))


def fit_size(width: int, height: int) -> Tuple[int, int]:
    """Multiples of 64, the long side at most MAX_IMAGE_SIDE and about a megapixel at most, the shape kept.
    Example: 1920 x 1080 -> 1344 x 768."""
    w, h = max(1, int(width)), max(1, int(height))
    scale = min(1.0, MAX_IMAGE_SIDE / max(w, h), (MAX_IMAGE_PIXELS * 1.05 / (w * h)) ** 0.5)
    return _snap(w * scale), _snap(h * scale)


class ImageBody(BaseModel):
    prompt: str
    width: int = 1024
    height: int = 1024
    seed: int = -1
    references: List[str] = []


_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_paint_lock = threading.Lock()          # one picture at a time from this bridge
_order: List[str] = []                  # waiting jobs, first come first served


def _queue_position(job_id: str) -> int:
    with _jobs_lock:
        return _order.index(job_id) if job_id in _order else 0


def _paint(job: Dict[str, Any], body: ImageBody) -> None:
    """Paint one job in its own thread. Waits its turn (other bridge pictures first, then any Auto Edit job), then paints with
    the studio's sd-server manager, which frees the card from the chat model the way the studio itself does."""
    try:
        while True:                                   # first come, first served among this bridge's pictures
            if job.get("cancel"):
                job.update(state="cancelled", why="Cancelled")
                return
            with _jobs_lock:
                first = _order and _order[0] == job["id"]
            if first and _paint_lock.acquire(timeout=0.5):
                break
            time.sleep(0.3)
        try:
            while not auto_jobs._run_lock.acquire(timeout=0.5):   # an Auto Edit job owns the card: wait for it, never interrupt it
                job["waiting_for"] = "studio"
                if job.get("cancel"):
                    job.update(state="cancelled", why="Cancelled")
                    return
            try:
                with _jobs_lock:
                    if job["id"] in _order:
                        _order.remove(job["id"])
                job.update(state="working", started=time.time(), waiting_for="")
                w, h = fit_size(body.width, body.height)
                seed = body.seed if body.seed >= 0 else int(time.time() * 1000) % 2_000_000_000
                req: Dict[str, Any] = {"prompt": body.prompt.strip()[:3000], "width": w, "height": h, "seed": seed, "batch_size": 1}
                quick = image.steps_for(image_entry() or {}, quick=True)
                if quick:
                    req["steps"] = quick
                if body.references:
                    req["extra_images"] = [r.split(",", 1)[-1] for r in body.references[:MAX_REFERENCES]]
                try:
                    with runtimes.sd.use(_image_key()) as base:
                        resp = httpx.post(base + "/sdapi/v1/txt2img", json=req, timeout=900, trust_env=False)
                        resp.raise_for_status()
                        images = resp.json().get("images") or []
                except runtimes.EngineError:
                    raise
                except Exception as e:
                    runtimes.sd.stop()                # a server that failed once is not trusted with the next picture
                    raise RuntimeError(f"the picture engine failed: {e}") from e
                if not images:
                    raise RuntimeError("the picture engine returned nothing")
                job.update(state="done", picture=images[0].split(",", 1)[-1], width=w, height=h, seed=seed)
            finally:
                auto_jobs._run_lock.release()
        finally:
            _paint_lock.release()
    except Exception as e:  # noqa: BLE001 - the reason is shown in the chat as text
        job.update(state="failed", why=str(e) or e.__class__.__name__)
    finally:
        with _jobs_lock:
            if job["id"] in _order:
                _order.remove(job["id"])
        job["ended"] = time.time()


# ─────────────────────────────────────────────────────────────
# Listening and speaking
# ─────────────────────────────────────────────────────────────
def _to_wav(raw: bytes, folder: Path) -> Tuple[Path, float]:
    """Any recording (webm/opus from a browser, m4a from a phone, wav) as 16 kHz mono WAV, and its length in seconds."""
    src, out = folder / "in.bin", folder / "speech.wav"
    src.write_bytes(raw)
    run = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-t", str(MAX_AUDIO_SECONDS), "-ac", "1",
                          "-ar", "16000", "-c:a", "pcm_s16le", str(out)], capture_output=True, text=True, timeout=120)
    if run.returncode != 0 or not out.is_file():
        raise HTTPException(400, "That recording could not be read")
    seconds = max(0.0, (out.stat().st_size - 44) / 32000.0)
    return out, seconds


def _padded(wav: Path, seconds: float) -> Path:
    """A short clip with silence around it (0.3 s before, filled up to 1.6 s). All three recognisers do badly on a word
    cut tight at both ends: Koochik returns nothing, Whisper guesses a random language, and Gemma invents a whole sentence
    ("Hello, and welcome to our podcast...") for a half-second "merci". Longer clips are returned as they are."""
    if seconds >= 1.6:
        return wav
    out = wav.with_name("padded.wav")
    run = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-af", "adelay=300:all=1,apad=whole_dur=1.6",
                          "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)], capture_output=True, text=True, timeout=30)
    return out if run.returncode == 0 and out.is_file() else wav


def _same_words(a: str, b: str) -> bool:
    """The same words, ignoring punctuation, spacing and the zero-width joiner Persian writers use or skip."""
    norm = lambda t: re.sub(r"[\W_\u200c]+", "", t).replace("ي", "ی").replace("ك", "ک")
    return bool(norm(a)) and norm(a) == norm(b)


def _koochik(wav: Path) -> str:
    words, _ = ctc.recognise(wav)
    return " ".join(w["text"] for w in words).strip()


_LANGUAGE_NAMES = {"en": "English", "fa": "Persian", "ar": "Arabic", "tr": "Turkish", "de": "German", "fr": "French",
                   "es": "Spanish", "it": "Italian", "ru": "Russian", "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
                   "hi": "Hindi", "ur": "Urdu", "pt": "Portuguese", "nl": "Dutch", "az": "Azerbaijani", "ps": "Pashto"}


def _spoken_language(wav: Path) -> Optional[Tuple[str, Dict[str, float]]]:
    """Which language the recording is in: (best language code, {code: probability}), from `spoken_language` (Whisper small
    on the processor, the first 30 s of sound, no video memory).

    Why: Gemma transcribes Persian speech poorly and often writes it in another script (romanised "Nemidunam", or even
    Korean letters), so the Persian recogniser could never be chosen from Gemma's text. Whisper's language guess is reliable
    (Persian clips score 0.95-0.99) and quick (about 0.6 s). None when faster-whisper or the cached small model is missing;
    the caller then falls back to Gemma alone."""
    if not spoken_language.available():
        return None
    guess = spoken_language.guess_audio(spoken_language.read_sound(wav, 0.0, spoken_language.WINDOW))
    return (guess.language, guess.ranked) if guess else None


def _gemma_hears(wav: Path, language: str = "") -> Tuple[str, str]:
    """(transcript, model id) from the chat model's own ears, when it has them. Uses the model that is already loaded, so
    nothing is swapped for a voice message. `language` is a name like "English" when it is already known; saying it keeps
    Gemma from guessing the language (and the script) wrong."""
    entry, _ = chat_entry()
    if not _hears(entry):
        raise HTTPException(503, f"{entry['name']} cannot listen; install Gemma 4 E4B in the video studio")
    clip = base64.b64encode(wav.read_bytes()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": clip, "format": "wav"}},
        {"type": "text", "text": "Transcribe this recording exactly as spoken, " +
                                 (f"in {language}, written in its own alphabet" if language else "in the language spoken") +
                                 ", with normal punctuation. Output only the words actually spoken, even if it is a single "
                                 "word; never add or invent words. If nothing is said, output nothing."}]}],
        "temperature": 0, "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False}}
    with runtimes.llama.run(entry["id"], vision=True) as base:
        resp = httpx.post(base + "/chat/completions", json=body, timeout=180, trust_env=False)
        resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"].get("content") or "").strip(), entry["id"]


HEARD_SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}, "text": {"type": "string"}},
    "required": ["language", "text"],
}


def _gemma_decides(wav: Path, guesses: List[Tuple[str, str]], odds: Dict[str, float], prefer: str) -> Optional[Dict[str, str]]:
    """Gemma listens to the recording once more, reads what the other recognisers wrote, and writes what was really said:
    {"language": "fa", "text": "..."}, or None when it cannot answer.

    Each recogniser fails in its own way: Koochik only knows Persian, so English comes out as Persian-sounding words;
    Gemma alone often writes short Persian phrases in Latin letters ("Salut.", "Pormisafza") or in the wrong language; the
    language detector is unsure on clips of a second or two. Shown all of them and the audio, Gemma can tell which one is
    right and fix the small mistakes, the way a person would re-listen with the subtitles in front of them."""
    entry, _ = chat_entry()
    if not _hears(entry):
        return None
    names = {"koochik": "a Persian-only recogniser (it writes everything as Persian, even English speech)",
             "gemma": "a general recogniser (it sometimes writes Persian speech in Latin letters or as another language)",
             "browser": "the web browser's own recogniser"}
    listed = "\n".join(f"- {names.get(who, who)}: \u00ab{text}\u00bb" for who, text in guesses if text.strip()) or "- (none)"
    top = ", ".join(f"{_LANGUAGE_NAMES.get(k, k)} {v:.0%}" for k, v in sorted(odds.items(), key=lambda kv: -kv[1])[:3])
    usual = _LANGUAGE_NAMES.get(prefer, "")
    prompt = (f"Speech recognisers wrote these guesses for this recording:\n{listed}\n"
              + (f"A language detector heard: {top}.\n" if top else "")
              + (f"The user's app is set to {usual}; they mostly speak {usual}, Persian or English. When one guess makes sense "
                 "and another, in a different language, does not (random names, odd words), the sensible one is right.\n"
                 if usual else "")
              + "Listen carefully and write exactly what was said, fixing the guesses where they are wrong. Persian must be "
                "written in Persian script, never in Latin letters; English in English. Write it in the language it was "
                "SPOKEN in, whatever the app's language is: never translate it, and do not answer it. It may be a single word: then write just that word. Never invent words that were not "
                "spoken; a guess that is a long sentence for a very short recording is made up. If nothing is said, text is "
                "empty. Answer with JSON: language is the ISO code (fa, en, ...)")
    clip = base64.b64encode(wav.read_bytes()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": clip, "format": "wav"}}, {"type": "text", "text": prompt}]}],
        "temperature": 0, "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "heard", "schema": HEARD_SCHEMA}}}
    try:
        with runtimes.llama.run(entry["id"], vision=True) as base:
            resp = httpx.post(base + "/chat/completions", json=body, timeout=180, trust_env=False)
            resp.raise_for_status()
        out = json.loads(resp.json()["choices"][0]["message"].get("content") or "{}")
    except Exception:  # noqa: BLE001 - the caller falls back to the best single guess
        return None
    text = " ".join(str(out.get("text", "")).split())
    lang = str(out.get("language", "")).lower()[:3]
    return {"text": text, "language": "fa" if _PERSIAN.search(text) else lang}


def _voice_for(text: str, wanted: str) -> Optional[str]:
    """The voice to speak `text` with: the one asked for when installed, else the first installed voice of the text's
    language (Persian letters -> a Persian voice). None when no fitting voice is installed (the page then speaks it itself)."""
    if wanted and wanted in speech.VOICES and speech.installed(wanted):
        return wanted
    lang = "fa" if len(_PERSIAN.findall(text)) > len(text) * 0.2 else "en"
    for vid, (_, vlang, _, _) in speech.VOICES.items():
        if vlang == lang and speech.installed(vid):
            return vid
    return None


class SpeakBody(BaseModel):
    text: str
    voice: str = ""
    speed: float = 1.0


# ─────────────────────────────────────────────────────────────
# Guests: programs with their own model on the card
# ─────────────────────────────────────────────────────────────
_LOOPBACK = re.compile(r"^http://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?/[\w./-]*$")
_guests: Dict[str, Dict[str, Any]] = {}       # name -> {leave, label, since}


class GuestBody(BaseModel):
    name: str
    leave: str
    label: str = ""


class LaunchBody(BaseModel):
    id: str
    port: int
    attempt: int = 0
    ctx: int = library.CHAT_CONTEXTS[0]
    slots: int = 1
    fit_target: int = 0
    vision: bool = False


def _guests_leave() -> None:
    """A card guest (runtimes.card_guests, called by free_gpu before any engine starts): ask every registered program to
    take its model off the card, and wait for each answer (at most 45 s: the guest first lets a reply it is writing
    finish). A guest that does not answer is skipped; it will be asked again before the next engine starts."""
    for g in list(_guests.values()):
        try:
            httpx.post(g["leave"], headers={"x-companion-key": companion_key()}, timeout=45, trust_env=False)
            g["since"] = 0.0            # its model is off the card now: `guest_active` is false until it registers again
        except Exception:  # noqa: BLE001 - a guest that is down holds no memory
            pass


runtimes.card_guests.append(_guests_leave)

GUEST_FRESH = 150.0         # a guest tells us again every 60 s while its model is up; one not heard from for this long has left


def guest_active() -> bool:
    """Does a program on this computer (MakiaChat) have its own model on the card right now? The studio's background work (writing
    the accounts of past edits, explaining subtitle edits) then waits: starting its own model would send the guest's away, and
    nobody is waiting for that work."""
    now = time.time()
    return any(now - float(g.get("since", 0.0)) < GUEST_FRESH for g in list(_guests.values()))


def _card_owner() -> List[str]:
    """Who is working on the card right now besides idle engines: a picture painting ("picture"), an Auto Edit job ("job")."""
    return (["picture"] if _paint_lock.locked() else []) + (["job"] if auto_jobs.gpu_busy() and not _paint_lock.locked() else [])


def _free_idle_engines() -> List[str]:
    """Stop every studio engine nobody is using right now; returns the names of those still working (left alone).

    While a job or a picture owns the card nothing is stopped: a job's engine is idle between two of its questions, and a
    guest waiting for the card asks again every couple of seconds, so stopping "idle" engines then would make the job load
    its model over and over."""
    owner = _card_owner()
    if owner:
        return owner
    working = []
    for name, manager in (("llama", runtimes.llama), ("sd", runtimes.sd), ("music", runtimes.ace)):
        with manager.cond:
            if not manager.alive():
                continue
            if manager.inflight:
                working.append(name)
                continue
            manager.stop()
    working += _card_owner()                  # one may have started while the engines were being stopped
    if not working:
        runtimes.release_whisper()
    return sorted(set(working))


# ─────────────────────────────────────────────────────────────
# The router
# ─────────────────────────────────────────────────────────────
def _error(message: str, code: int = 503) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "engine_error", "code": code}}, status_code=code)


def build_router() -> APIRouter:
    api = APIRouter()
    companion_key()                     # make the key file at start-up, so MakiaChat finds it before its first call

    @api.get("/api/companion/status", include_in_schema=False)
    def status(request: Request) -> Dict[str, Any]:
        _guard(request)
        try:
            entry, loaded = chat_entry()
            chat = {"ok": True, "id": entry["id"], "name": entry["name"], "loaded": loaded, "hears": _hears(entry),
                    "sees": _has_projector(entry)}
        except route.NoRoute as e:
            chat = {"ok": False, "why": str(e)}
        ok, why = image_ready()
        llama_key = runtimes.llama.key if runtimes.llama.alive() else None
        return {
            "chat": chat,
            "image": {"ok": ok, "why": why, "name": (image_entry() or {}).get("name", IMAGE_MODEL),
                      "loaded": runtimes.sd.alive(), "queue": len(_order)},
            "engines": {"llama": llama_key[0] if llama_key else None, "sd": runtimes.sd.alive(), "music": runtimes.ace.alive()},
            "studio_busy": auto_jobs.gpu_busy() and not _paint_lock.locked(),
            "listen": {"koochik": ctc.usable(), "gemma": chat.get("hears", False), "whisper": spoken_language.available()},
            "guests": [{"name": n, "label": g["label"]} for n, g in _guests.items()],
            "speak": {"engine": speech.engine_ready(),
                      "voices": [{"id": vid, "name": n, "language": lang, "installed": speech.installed(vid)}
                                 for vid, (n, lang, _, _) in speech.VOICES.items()],
                      "omni": {"ready": omni.ready(), "running": omni.running(), "voices": omni.listing()}},
        }

    @api.post("/api/companion/chat", include_in_schema=False)
    async def chat(request: Request):
        _guard(request)
        omni.prepare()          # by the time this answer is written, its voice is loaded (when the card has room)
        try:
            body = await request.json()
        except ValueError:
            return _error("The request body must be JSON", 400)
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return _error("The request needs a list of messages", 400)
        try:
            entry, _ = chat_entry()
        except route.NoRoute as e:
            return _error(str(e))
        vision = _has_projector(entry)          # load with the projector so pictures and voice work and the studio can reuse it
        body["model"] = entry["id"]
        try:
            body["max_tokens"] = max(1, min(int(body.get("max_tokens", 2048)), 8192))
        except (TypeError, ValueError):
            body["max_tokens"] = 2048
        kwargs = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        kwargs.setdefault("enable_thinking", False)     # left unset, Gemma sometimes thinks on its own and spends the answer's budget
        body["chat_template_kwargs"] = kwargs
        meta = json.dumps({"model": entry["id"], "name": entry["name"]})

        if not body.get("stream"):
            import asyncio

            def once() -> Tuple[int, Any]:
                with runtimes.llama.run(entry["id"], vision=vision) as base:
                    resp = httpx.post(base + "/chat/completions", json=body, timeout=900, trust_env=False)
                    try:
                        return resp.status_code, resp.json()
                    except ValueError:
                        return 502, {"error": {"message": "The model engine sent an unreadable reply", "code": 502}}
            try:
                code, data = await asyncio.get_running_loop().run_in_executor(None, once)
            except (runtimes.EngineError, route.NoRoute) as e:
                return _error(str(e))
            except Exception as e:  # noqa: BLE001 - the engine died or refused the connection
                return _error(f"The model engine failed: {e}")
            return JSONResponse(data, status_code=code, headers={"x-companion-model": meta})

        def chunks() -> Iterator[bytes]:
            try:
                with runtimes.llama.run(entry["id"], vision=vision) as base:
                    with httpx.Client(timeout=httpx.Timeout(900, connect=10), trust_env=False) as c:
                        with c.stream("POST", base + "/chat/completions", json=body) as resp:
                            if resp.status_code != 200:
                                detail = resp.read().decode(errors="replace")[:400]
                                raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
                            for piece in resp.iter_raw():
                                yield piece
            except Exception as e:  # noqa: BLE001 - the status line is already sent, so the reason goes in the stream
                payload = json.dumps({"error": {"message": str(e) or e.__class__.__name__, "type": "engine_error", "code": 503}})
                yield f"data: {payload}\n\ndata: [DONE]\n\n".encode()

        return StreamingResponse(chunks(), media_type="text/event-stream", headers={"x-companion-model": meta})

    @api.post("/api/companion/free", include_in_schema=False)
    def free(request: Request) -> Dict[str, Any]:
        """A guest is about to load its own model: the studio's idle engines leave the card. busy=True while one is still
        working (the guest may wait for it rather than squeeze in beside it)."""
        _guard(request)
        working = _free_idle_engines()
        return {"freed": True, "busy": bool(working), "working": working}

    @api.post("/api/companion/guests", include_in_schema=False)
    def guest(body: GuestBody, request: Request) -> Dict[str, Any]:
        """Register (or refresh) a guest's leave address. Only loopback http addresses are accepted: the studio sends its
        key there. The guest's model has just loaded, so OmniVoice is started beside it now, ready for the first sentence."""
        _guard(request)
        if not _LOOPBACK.match(body.leave):
            raise HTTPException(400, "The leave address must be a plain http address on this computer")
        _guests[body.name[:60]] = {"leave": body.leave[:300], "label": body.label[:120], "since": time.time()}
        omni.warm()
        return {"ok": True}

    @api.post("/api/companion/image", include_in_schema=False)
    def image_start(body: ImageBody, request: Request) -> Dict[str, Any]:
        _guard(request)
        if not body.prompt.strip():
            raise HTTPException(400, "Describe the picture")
        if len(body.references) > MAX_REFERENCES or any(len(r) > 20_000_000 for r in body.references):
            raise HTTPException(413, "Too many or too large reference pictures")
        ok, why = image_ready()
        if not ok:
            raise HTTPException(503, why)
        if len(_order) >= MAX_WAITING:
            raise HTTPException(429, "Too many pictures are waiting; try again in a minute")
        job_id = uuid.uuid4().hex[:12]
        job: Dict[str, Any] = {"id": job_id, "state": "waiting", "created": time.time(), "waiting_for": ""}
        with _jobs_lock:
            _jobs[job_id] = job
            _order.append(job_id)
            for old in sorted(_jobs, key=lambda k: _jobs[k]["created"])[:-MAX_JOBS]:
                if _jobs[old]["state"] not in ("waiting", "working"):
                    _jobs.pop(old, None)
        threading.Thread(target=_paint, args=(job, body), daemon=True).start()
        return {"job": job_id}

    @api.get("/api/companion/image/{job_id}", include_in_schema=False)
    def image_job(job_id: str, request: Request) -> Dict[str, Any]:
        _guard(request)
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown picture job")
        out = {k: job[k] for k in ("state", "why", "picture", "width", "height", "seed", "waiting_for") if k in job}
        out["queue"] = _queue_position(job_id)
        out["seconds"] = round(time.time() - job.get("started", job["created"]), 1)
        return out

    @api.delete("/api/companion/image/{job_id}", include_in_schema=False)
    def image_cancel(job_id: str, request: Request) -> Dict[str, Any]:
        _guard(request)
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown picture job")
        job["cancel"] = True
        return {"state": job["state"]}

    @api.post("/api/companion/transcribe", include_in_schema=False)
    async def transcribe(request: Request, language: str = "auto", prefer: str = "", ears: str = "") -> Dict[str, Any]:
        """`language`: auto, or the language the person speaks. `prefer`: the language their app is set to (a hint for
        unsure clips). Header `x-browser-transcript` (URL-encoded): what the browser's own recogniser heard, if anything.
        `ears=cpu`: listen without Gemma (Koochik for Persian, Whisper small on the processor for the rest), for a guest
        whose own model holds the card; an unsure clip then comes back with every guess and the language odds
        ("unsure": true) so the guest's model can settle it by reading them."""
        _guard(request)
        raw = await request.body()
        if not raw:
            raise HTTPException(400, "No recording was sent")
        if len(raw) > MAX_AUDIO:
            raise HTTPException(413, "That recording is too long")
        import asyncio

        from urllib.parse import unquote
        browser = " ".join(unquote(request.headers.get("x-browser-transcript", ""))[:2000].split())
        hint = prefer.lower()[:2]
        cpu = ears.lower() == "cpu"

        def whisper(wav: Path, lang: str) -> str:
            return spoken_language.transcribe(spoken_language.read_sound(wav, 0.0, MAX_AUDIO_SECONDS), lang or None)

        def heard_on_cpu(wav: Path, seconds: float, odds: Dict[str, float]) -> Dict[str, Any]:
            """An unsure clip without Gemma: Koochik and Whisper listen at the same time; the likelier one's text is
            returned, with all the guesses and the odds for the caller to check."""
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(2) as pool:
                fa_job = pool.submit(_koochik, wav) if ctc.usable() else None
                any_job = pool.submit(whisper, wav, "")
                fa_text = fa_job.result() if fa_job else ""
                any_text = any_job.result()
            top = dict(sorted(odds.items(), key=lambda kv: -kv[1])[:5])
            guesses = {"koochik": fa_text, "whisper": any_text, "browser": browser}
            persian = bool(fa_text) and (odds.get("fa", 0.0) >= max(odds.get("en", 0.0), 0.2) or bool(_PERSIAN.search(any_text))
                                         or (hint == "fa" and not any_text))
            if persian:
                text, lang = fa_text, "fa"
            else:
                text = any_text
                lang = "fa" if _PERSIAN.search(text) else next((k for k in top if k != "fa"), "")
            return {"text": text, "language": lang, "engine": "shenava-koochik" if persian else "whisper-small",
                    "seconds": seconds, "unsure": True, "guesses": guesses, "odds": {k: round(v, 3) for k, v in top.items()}}

        def heard_by_all(wav: Path, seconds: float, odds: Dict[str, float]) -> Dict[str, Any]:
            """An unsure clip: Koochik and Gemma transcribe at the same time, then Gemma decides between them (with the
            browser's guess too). About 2-3 s instead of 1, only for the clips that need it."""
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(2) as pool:
                fa_job = pool.submit(_koochik, wav) if ctc.usable() else None
                any_job = pool.submit(_gemma_hears, wav, "")
                fa_text = fa_job.result() if fa_job else ""
                try:
                    any_text, model = any_job.result()
                except HTTPException:
                    any_text, model = "", ""
            guesses = [("koochik", fa_text), ("gemma", any_text), ("browser", browser)]
            if fa_text and _same_words(fa_text, any_text):    # both heard the same Persian: nothing to decide
                return {"text": fa_text, "language": "fa", "engine": "shenava-koochik+gemma", "seconds": seconds}
            decided = _gemma_decides(wav, guesses, odds, hint)
            if decided is not None:
                return {"text": decided["text"], "language": decided["language"], "engine": "gemma-decides", "seconds": seconds,
                        "guesses": dict(guesses)}
            # Gemma could not decide: Persian when it is likelier (or the app is Persian and the clip unclear), else Gemma's.
            persian = fa_text and (odds.get("fa", 0.0) >= max(odds.get("en", 0.0), 0.2) or (hint == "fa" and not any_text))
            if persian:
                return {"text": fa_text, "language": "fa", "engine": "shenava-koochik", "seconds": seconds}
            return {"text": any_text, "language": "fa" if _PERSIAN.search(any_text) else "", "engine": model, "seconds": seconds}

        def work() -> Dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="companion_stt_") as tmp:
                wav, seconds = _to_wav(raw, Path(tmp))
                if seconds < 0.3:
                    return {"text": "", "language": language, "engine": "", "seconds": seconds}
                lang = language.lower().split("-")[0]
                named = ""
                wav = _padded(wav, seconds)
                if lang == "auto":
                    best, odds = _spoken_language(wav) or ("", {})
                    # a guess on under a second and a half of speech is not trusted alone, however sure it sounds
                    sure = odds.get(best, 0.0) >= 0.8 and seconds >= 1.5
                    if best == "fa" and sure:
                        lang = "fa"                   # clearly Persian: Koochik alone, the fastest and best for it
                    elif best and sure and odds.get("fa", 0.0) < 0.05:
                        lang, named = best, _LANGUAGE_NAMES.get(best, "")   # clearly another language: Gemma alone
                    else:
                        return heard_on_cpu(wav, seconds, odds) if cpu else heard_by_all(wav, seconds, odds)
                if lang == "fa" and ctc.usable():
                    return {"text": _koochik(wav), "language": "fa", "engine": "shenava-koochik", "seconds": seconds}
                if cpu:
                    text = whisper(wav, "" if lang == "auto" else lang)
                    return {"text": text, "language": "fa" if _PERSIAN.search(text) else (lang if lang != "auto" else ""),
                            "engine": "whisper-small", "seconds": seconds}
                text, model = _gemma_hears(wav, named or _LANGUAGE_NAMES.get(lang, ""))
                # Gemma hears every language; for Persian the Persian-only recogniser makes about half the mistakes, so it
                # listens again (on the processor, about 80x faster than real time, no video memory).
                if lang in ("auto", "fa") and ctc.usable() and len(_PERSIAN.findall(text)) > len(text) * 0.3:
                    again = _koochik(wav)
                    if again:
                        return {"text": again, "language": "fa", "engine": "shenava-koochik", "seconds": seconds}
                guessed = "fa" if _PERSIAN.search(text) and lang in ("auto", "fa") else (lang if lang != "auto" else "")
                return {"text": text, "language": guessed, "engine": model, "seconds": seconds}

        try:
            return await asyncio.get_running_loop().run_in_executor(None, work)
        except HTTPException:
            raise
        except (runtimes.EngineError, route.NoRoute) as e:
            raise HTTPException(503, str(e)) from e

    @api.post("/api/companion/speak", include_in_schema=False)
    def speak(body: SpeakBody, request: Request) -> Response:
        _guard(request)
        text = " ".join(body.text.split())[: speech.MAX_CHARS]
        if not text:
            raise HTTPException(400, "Nothing to say")
        if body.voice in omni.VOICES:
            # The natural local voice. When it cannot speak right now (no room on the card while a picture is painted,
            # not installed) say so instead of switching to Piper here: MakiaChat picks the next voice itself.
            wav = omni.speak(text, body.voice, body.speed)
            if wav is None:
                raise HTTPException(503, "OmniVoice cannot speak right now")
            return Response(wav, media_type="audio/wav", headers={"x-voice": body.voice})
        if not speech.engine_ready():
            raise HTTPException(503, "The speech engine (piper-tts) is not installed in the studio")
        voice = _voice_for(text, body.voice)
        if not voice:
            raise HTTPException(404, "No voice for this language is installed")
        with tempfile.TemporaryDirectory(prefix="companion_tts_") as tmp:
            try:
                made = speech.say(text, voice, Path(tmp), speed=body.speed)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            data = Path(made["path"]).read_bytes()
        return Response(data, media_type="audio/wav", headers={"x-voice": voice})

    @api.get("/api/companion/models", include_in_schema=False)
    async def models(request: Request, headroom: int = 0):
        _guard(request)
        import asyncio
        return await asyncio.get_running_loop().run_in_executor(None, library.listing, max(0, min(headroom, 4096)))

    @api.post("/api/companion/llama-command", include_in_schema=False)
    async def llama_command(body: LaunchBody, request: Request):
        _guard(request)
        import asyncio
        if not 1024 <= body.port <= 65535:
            return _error("The port must be between 1024 and 65535", 400)
        try:
            return await asyncio.get_running_loop().run_in_executor(
                None, lambda: library.launch(body.id, body.port, max(0, min(body.attempt, 2)), max(2048, min(body.ctx, 131072)),
                                             max(0, min(body.slots, 8)), max(0, min(body.fit_target, 4096)),
                                             body.vision))
        except LookupError as e:
            return _error(str(e), 404)
        except runtimes.EngineError as e:
            return _error(str(e), 409)

    @api.post("/api/companion/voices/{voice_id}/install", include_in_schema=False)
    def voice_install(voice_id: str, request: Request) -> Dict[str, Any]:
        _guard(request)
        try:
            return {"download": speech.install(voice_id)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    return api
