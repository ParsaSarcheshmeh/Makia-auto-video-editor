"""HTTP endpoints for the manual editing tools.

    GET    /api/manual/status                what is ready (writing model, image model, accurate subtitles)
    POST   /api/manual/subtitles             {video_path, language, ...}      -> task: accurate subtitles + doubtful words
    POST   /api/manual/look/design           {video_path, caption, preset, description}  -> task: three drawn looks
    POST   /api/manual/look/preview          {video_path, caption, preset, look}         -> {url}  one exact drawing (fast)
    GET    /api/manual/looks                 the saved looks
    POST   /api/manual/looks                 {name, look}
    DELETE /api/manual/looks/{id}
    POST   /api/manual/picture               {description, ...}               -> task: painted, checked, ranked variants
    POST   /api/manual/picture/sharpen       {path, frame_width}              -> task: the chosen picture at the video's width
    GET    /api/manual/speakers/status       {ready}
    POST   /api/manual/speakers              {video_path} -> task: who speaks when, {turns: [{start, end, speaker}], speakers, duration}
    GET    /api/manual/speech                the voices, which are downloaded, and whether the engine is installed
    POST   /api/manual/speech/install        {voice}                          -> starts downloading a voice
    POST   /api/manual/tidy/dead-air         {video_path, min_gap, keep}      -> cuts that remove silence and noise-only stretches
    GET    /api/manual/tidy/status           {ear: whether the filled-pause model is installed}
    POST   /api/manual/tidy/scan             {video_path, words, dead_air, hiccups, fillers, stretches, min_gap, keep}
                                             -> every cut that tightens the file: pauses, hiccups, thinking sounds (seconds of the file)
    POST   /api/manual/tidy/hiccups          {words, fillers}                 -> stumbled-and-repeated phrases to cut
    POST   /api/manual/speech/say            {text, voice, speed, volume}     -> {path, url, name, duration}  a spoken WAV

A task answers `{task_id}` at once and streams its progress on /ws/progress/{task_id}; the last message carries
`result`. Tasks that use the graphics card take the same lock as Auto Edit jobs, so they wait for a running job
instead of fighting it for memory. Guests on the home network cannot start tasks (same rule as the AI settings).
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from ai import catalog, router
from auto import brain, jobs

from . import looks, pictures, speakers, speech, subtitles, tidy
from .looks import Store


class SubtitlesBody(BaseModel):
    video_path: str
    language: str = "fa"
    listen: bool = True
    highlight: bool = True
    density: float = 0.35
    pacing: str = "rapid"
    task_id: Optional[str] = None


class LookBody(BaseModel):
    video_path: str
    caption: Dict[str, Any]
    preset: Dict[str, Any]
    description: str = ""
    look: Dict[str, Any] = {}
    at: Optional[float] = None
    language: str = "fa"
    task_id: Optional[str] = None


class SaveLookBody(BaseModel):
    name: str
    look: Dict[str, Any]


class PictureBody(BaseModel):
    description: str
    context: str = ""
    aspect: str = "portrait"
    count: int = 2
    style: str = "auto"
    check: bool = True
    improve: bool = True
    quality: str = "standard"
    language: str = "fa"
    task_id: Optional[str] = None


class SpeakBody(BaseModel):
    text: str
    voice: str = "fa_IR-amir-medium"
    speed: float = 1.0
    volume: float = 1.0


class DeadAirBody(BaseModel):
    video_path: str
    min_gap: float = 0.7
    keep: float = 0.3


class HiccupBody(BaseModel):
    words: List[Dict[str, Any]]
    fillers: bool = True


class ScanBody(BaseModel):
    video_path: str
    words: List[Dict[str, Any]] = []
    dead_air: bool = True
    hiccups: bool = True
    fillers: bool = True
    stretches: bool = True
    verbatim: bool = True
    language: str = "fa"
    min_gap: float = 0.5
    keep: float = 0.2
    task_id: Optional[str] = None


class SpeakersBody(BaseModel):
    video_path: str
    task_id: Optional[str] = None


class VoiceBody(BaseModel):
    voice: str


class SharpenBody(BaseModel):
    path: str
    frame_width: int = 1080
    flavor: str = "illustration"
    task_id: Optional[str] = None


def _caption(raw: Dict[str, Any]) -> Dict[str, Any]:
    """A caption that is safe to draw: the fields the renderer reads, numbers as numbers."""
    try:
        words = [{**w, "start": float(w["start"]), "end": float(w["end"]), "text": str(w.get("text", ""))} for w in raw.get("words") or []]
        return {**raw, "id": str(raw.get("id", "cap")), "text": str(raw.get("text", "")), "start": float(raw["start"]), "end": float(raw["end"]), "words": words}
    except (KeyError, TypeError, ValueError):
        raise HTTPException(status_code=422, detail="The subtitle is malformed")


def build_router(*, sync_broadcast: Callable, safe_task_id: Callable, resolve_media_path: Callable[[str], Path], owner_only: Callable[[], None],
                 cache_dir: Path, fonts_dir: Path, uploads_dir: Path) -> APIRouter:
    api = APIRouter()
    work = cache_dir / "manual"
    store = Store(work / "looks.json")

    def media_url(path: Path | str) -> str:
        from urllib.parse import quote
        return "/api/media/stream?path=" + quote(str(path), safe="")

    def task(background: BackgroundTasks, task_id: Optional[str], prefix: str, fn: Callable[[Callable[[float, str], None]], Dict[str, Any]]) -> Dict[str, Any]:
        """Run `fn(progress)` after the graphics lock is free; stream progress; end with the result or the error text."""
        tid = safe_task_id(task_id, prefix)
        send = lambda data: sync_broadcast(tid, data)
        progress = lambda frac, message: send({"stage": "working", "percent": round(max(0.0, min(1.0, frac)) * 100, 1), "message": message})

        def worker() -> None:
            if jobs.gpu_busy():
                send({"stage": "waiting", "percent": 0.0, "message": "waiting for another AI task to finish"})
            try:
                result: Dict[str, Any] = {}

                def run() -> None:
                    nonlocal result
                    result = fn(progress)

                jobs.run_light(run)
                send({"stage": "completed", "percent": 100.0, "done": True, "result": result})
            except Exception as exc:
                message = str(exc.args[0]) if isinstance(exc, (ValueError, KeyError, HTTPException)) and exc.args else str(exc)
                send({"stage": "error", "error": message or exc.__class__.__name__, "done": True})

        background.add_task(worker)
        return {"task_id": tid, "status": "started"}

    @api.get("/api/manual/status")
    def status() -> Dict[str, Any]:
        persian = catalog.get("whisper-large-v3-persian")
        return {"brain": brain.available("fa"), "image": router.describe("image", None), "fonts": looks.FONTS_ALL, "animations": looks.ANIMATIONS,
                "styles": list(pictures.STYLES), "accurate_subtitles": bool(brain.available("fa").get("ok")), "persian_whisper": bool(persian and catalog.is_installed(persian)),
                "fields": {k: list(v) for k, v in looks.FIELDS.items()}}

    @api.post("/api/manual/subtitles")
    def make_subtitles(body: SubtitlesBody, background: BackgroundTasks) -> Dict[str, Any]:
        owner_only()
        video = resolve_media_path(body.video_path)
        ledger_dir = work / f"subs_{video.stem}"

        def run(progress: Callable[[float, str], None]) -> Dict[str, Any]:
            return subtitles.accurate(video, ledger_dir, body.language, listen=body.listen, highlight=body.highlight, density=max(0.0, min(0.8, body.density)),
                                      pacing=body.pacing if body.pacing in ("rapid", "balanced", "longform") else "rapid", progress=progress)

        return task(background, body.task_id, "task_msubs", run)

    @api.post("/api/manual/look/design")
    def design_look(body: LookBody, background: BackgroundTasks) -> Dict[str, Any]:
        owner_only()
        video = resolve_media_path(body.video_path)
        caption = _caption(body.caption)
        if not body.description.strip():
            raise HTTPException(status_code=422, detail="Describe the look you want")

        def run(progress: Callable[[float, str], None]) -> Dict[str, Any]:
            result = looks.design(video, caption, body.preset, body.description, at=body.at, language=body.language, fonts_dir=fonts_dir, out_dir=work / "looks", progress=progress)
            for v in result["variants"]:
                v["preview_url"] = media_url(v["preview"])
            return result

        return task(background, body.task_id, "task_mlook", run)

    @api.post("/api/manual/look/preview")
    def preview_look(body: LookBody) -> Dict[str, Any]:
        video = resolve_media_path(body.video_path)
        caption = _caption(body.caption)
        out_dir = work / "previews"
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.jpg"):                    # previews are throwaway: keep the folder small
            if time.time() - old.stat().st_mtime > 3600:
                old.unlink(missing_ok=True)
        look = looks.clean(body.look, looks.is_rtl(caption["text"]))
        out = out_dir / f"preview_{uuid.uuid4().hex[:10]}.jpg"
        try:
            looks.draw(video, caption, body.preset, look, body.at if body.at is not None else looks.moment_in(caption), fonts_dir, out)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not draw the subtitle: {exc}")
        return {"path": str(out), "url": media_url(out), "look": look}

    @api.post("/api/manual/tidy/dead-air")
    def tidy_dead_air(body: DeadAirBody) -> Dict[str, Any]:
        """Where nobody talks and nothing is heard: the cuts that remove it (seconds of that file), leaving a short natural pause."""
        video = resolve_media_path(body.video_path)
        try:
            return tidy.dead_air(video, min_gap=body.min_gap, keep=body.keep)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not listen to this file: {exc}")

    @api.post("/api/manual/tidy/hiccups")
    def tidy_hiccups(body: HiccupBody) -> Dict[str, Any]:
        """Hiccups in a list of words with times: a phrase said, stumbled on, and said again. Times come back in the same clock."""
        words = [w for w in body.words[:20000] if isinstance(w, dict) and "start" in w and "end" in w]
        return {"hiccups": tidy.find_hiccups(words, fillers=body.fillers)}

    @api.get("/api/manual/tidy/status")
    def tidy_status() -> Dict[str, Any]:
        """Which listeners the tidy scan has: the filled-pause model (ear.py) and the word-by-word Whisper pass (verbatim.py)."""
        from . import ear

        return {"ear": ear.available(), "ear_model": "wav2vec2-bert filled-pause detector", "ear_file": str(ear.MODEL_FILE.relative_to(ear.PROJECT_ROOT))}

    @api.post("/api/manual/tidy/scan")
    def tidy_scan(body: ScanBody, background: BackgroundTasks) -> Dict[str, Any]:
        """Everything that makes a talking video drag, in seconds of that file: dead air, hiccups, thinking sounds (umm, emm) and
        drawn-out sounds. A task (the first listen to a file takes a while: Whisper writes it down as spoken, see verbatim.py; the
        result is cached). The words sent along are used only when that listening is off or fails."""
        owner_only()
        video = resolve_media_path(body.video_path)
        words = [w for w in body.words[:20000] if isinstance(w, dict) and "start" in w and "end" in w]

        def run(progress: Callable[[float, str], None]) -> Dict[str, Any]:
            progress(0.05, "listening to the recording" if not body.verbatim else "writing down every word as it is said")
            result = tidy.scan_file(video, words, dead_air=body.dead_air, hiccups=body.hiccups, fillers=body.fillers, stretches=body.stretches,
                                    min_gap=body.min_gap, keep=body.keep, verbatim=body.verbatim and (body.hiccups or body.fillers), language=body.language)
            progress(1.0, "done")
            return result

        return task(background, body.task_id, "task_tidy", run)

    @api.get("/api/manual/speakers/status")
    def speakers_status() -> Dict[str, Any]:
        return {"ready": speakers.available(), "model": "Nemotron 3 Diarization (up to 8 speakers)"}

    @api.post("/api/manual/speakers")
    def find_speakers(body: SpeakersBody, background: BackgroundTasks) -> Dict[str, Any]:
        """Who speaks when in a file: turns in seconds of that file, with the speakers numbered 1, 2, ... in the order they first speak. A task:
        a long recording takes a little while the first time, and the answer is kept for the next ask."""
        owner_only()
        video = resolve_media_path(body.video_path)
        if not speakers.available():
            raise HTTPException(status_code=409, detail="The speaker model is not installed.")

        def run(progress: Callable[[float, str], None]) -> Dict[str, Any]:
            progress(0.1, "listening for who is speaking")
            return speakers.diarize(video, cache_dir)

        return task(background, body.task_id, "task_spk", run)

    @api.get("/api/manual/speech")
    def speech_status() -> Dict[str, Any]:
        return speech.status()

    @api.post("/api/manual/speech/install")
    def speech_install(body: VoiceBody) -> Dict[str, Any]:
        owner_only()
        try:
            return speech.install(body.voice)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @api.post("/api/manual/speech/say")
    def speech_say(body: SpeakBody) -> Dict[str, Any]:
        """Speak a line and save it where the media routes can serve it, so it can be put on the timeline as a sound."""
        try:
            out = speech.say(body.text, body.voice, uploads_dir, speed=body.speed, volume=body.volume)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return {**out, "url": media_url(out["path"])}

    @api.get("/api/manual/looks")
    def saved_looks() -> List[Dict[str, Any]]:
        return store.all()

    @api.post("/api/manual/looks")
    def save_look(body: SaveLookBody) -> Dict[str, Any]:
        owner_only()
        return store.add(body.name, body.look)

    @api.delete("/api/manual/looks/{look_id}")
    def delete_look(look_id: str) -> Dict[str, Any]:
        owner_only()
        if not store.remove(look_id):
            raise HTTPException(status_code=404, detail="No such saved look")
        return {"ok": True}

    @api.post("/api/manual/picture")
    def make_picture(body: PictureBody, background: BackgroundTasks) -> Dict[str, Any]:
        owner_only()
        if not body.description.strip():
            raise HTTPException(status_code=422, detail="Describe the picture you want")
        if not router.describe("image", None).get("ok"):
            raise HTTPException(status_code=409, detail="No picture model is set up. Install Qwen-Image 2.1 Turbo in the AI Models tab.")

        def run(progress: Callable[[float, str], None]) -> Dict[str, Any]:
            result = pictures.make(body.description, work / "pictures", context=body.context[:400], aspect=body.aspect if body.aspect in ("portrait", "landscape", "square", "tall", "photo") else "portrait",
                                   count=body.count, style=body.style if body.style in pictures.STYLES else "auto", check=body.check, improve=body.improve,
                                   quality=body.quality if body.quality in ("draft", "standard", "high") else "standard", language=body.language, progress=progress)
            for v in result["variants"]:
                v["url"] = media_url(v["path"])
            return result

        return task(background, body.task_id, "task_mpic", run)

    @api.post("/api/manual/picture/sharpen")
    def sharpen_picture(body: SharpenBody, background: BackgroundTasks) -> Dict[str, Any]:
        owner_only()
        source = resolve_media_path(body.path)

        def run(progress: Callable[[float, str], None]) -> Dict[str, Any]:
            progress(0.1, "sharpening the picture")
            made = pictures.sharpen(source, work / "pictures", max(256, min(4096, body.frame_width)), body.flavor)
            return {"path": str(made), "url": media_url(made)}

        return task(background, body.task_id, "task_msharp", run)

    return api
