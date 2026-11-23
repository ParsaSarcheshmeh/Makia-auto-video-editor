"""HTTP endpoints for Auto Edit.

    GET    /api/auto/status                    what is installed, which model thinks, defaults for the form
    POST   /api/auto/start                     {video_path, options} -> {job_id, position}   (one job runs; the others wait in line)
    GET    /api/auto/jobs                      recent jobs
    GET    /api/auto/jobs/{id}                 state; progress also streams on /ws/progress/{id}
    GET    /api/auto/jobs/{id}/project         the studio project (for the Review tab)
    GET    /api/auto/jobs/{id}/report          every check and flag
    POST   /api/auto/jobs/{id}/stop            ask the running job to stop
    DELETE /api/auto/jobs/{id}                 forget a finished job
    POST   /api/auto/jobs/{id}/picture         {slot_id, prompt?} -> remake one picture (judged again)
    POST   /api/auto/jobs/{id}/retry           carry on with a job that stopped: same video and options, finished stages reused
    POST   /api/auto/feedback                  {job_id, subject, kind, action} -> remember what the user did
    POST   /api/auto/jobs/{id}/outcome         {overlays, zooms, project?} -> the edit as the user left it; the editor learns from it (taste.py, profile.py)
    GET    /api/auto/memory                    what the editor has learned: the numbers it will use, its lessons, the journal of past edits
    POST   /api/auto/memory/lesson             {text, on} -> switch one lesson on or off
    POST   /api/auto/memory/summarise          write the pending accounts of past edits now (they are otherwise written while the studio is idle)
    DELETE /api/auto/memory                    forget everything in that memory

Every device that can open the studio can use these (guests on the home network included); the owner-only rule of the AI settings does not apply here.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import subtitle_notes
from ai import catalog, machine, router, runtimes, store

from . import audio_clean, backdrop, backdrop_paint, backdrop_tune, brain, jobs, pipeline, profile, taste, voice_focus
from .options import Options

OPTIONAL = ("acestep-turbo", "realesrgan-ncnn")


def needed(language: str) -> tuple:
    """The models Auto Edit wants on this machine for `language`.

    The thinking model: the NVFP4 build of Gemma 4 E4B only on a Blackwell card (RTX 50), where NVFP4 runs in hardware; the
    ordinary 4-bit build everywhere else. Whichever of the two is already installed is offered, so nobody is asked to download
    the other one. Shenava-Koochik hears Persian only, so it is asked for only when the video is in Persian."""
    route = store.get_routes().get("autoedit") or {}
    chosen = catalog.get(route.get("local_model", "")) if route.get("source") == "local" else None
    fast, plain = catalog.get("gemma-4-e4b-qat-nvfp4"), catalog.get("gemma-4-e4b-qat")
    if chosen:
        brain_model = chosen["id"]                # the model the person routed Auto Edit to, whichever it is
    elif route.get("source") == "provider":
        brain_model = None                        # a provider on the network does the thinking: nothing to download for it
    elif fast and catalog.is_installed(fast):
        brain_model = "gemma-4-e4b-qat-nvfp4"
    elif plain and catalog.is_installed(plain):
        brain_model = "gemma-4-e4b-qat"
    else:
        brain_model = "gemma-4-e4b-qat-nvfp4" if machine.blackwell() else "gemma-4-e4b-qat"
    speech = ("shenava-koochik", "whisper-large-v3-turbo") if (language or "").split("-")[0] == "fa" else ("whisper-large-v3-turbo",)
    painter = _painter()
    return (*((brain_model,) if brain_model else ()), *speech, *((painter,) if painter else ()), "deepfilternet3")


def _painter() -> Optional[str]:
    """The picture model Auto Edit wants: the one the "image" route names, else the first installed of the preferred ones, else the
    first preferred model (FLUX.3 Image Klein). None when a provider on the network paints."""
    route = store.get_routes().get("image") or {}
    chosen = catalog.get(route.get("local_model", "")) if route.get("source") == "local" else None
    if chosen:
        return chosen["id"]
    if route.get("source") == "provider":
        return None
    ranked = [catalog.get(m) for m in router.PREFERENCE["image"]]
    return next((e["id"] for e in ranked if e and catalog.is_installed(e)), router.PREFERENCE["image"][0])


class StartBody(BaseModel):
    video_path: str
    options: Dict[str, Any] = {}


class VoiceBody(BaseModel):
    video_path: str
    start: float = 0.0
    end: Optional[float] = None


class BackdropTryBody(BaseModel):
    video_path: str
    blur: Optional[float] = None


class BackdropTuneBody(BaseModel):
    video_path: str
    action: str                     # open | click | box | text | undo | reset
    backdrop: str = ""
    blur: Optional[float] = None
    mode: str = "keep"              # keep | remove
    x: float = 0.0                  # 0..1 across the picture
    y: float = 0.0                  # 0..1 down the picture
    x2: Optional[float] = None      # the box's other corner
    y2: Optional[float] = None
    text: str = ""
    language: str = "fa"


class RelightBody(BaseModel):
    video_path: str
    mode: str = "auto"              # auto | custom
    light: Dict[str, Any] = {}
    backdrop: str = ""
    blur: Optional[float] = None


class BackdropIdeasBody(BaseModel):
    video_path: str = ""
    text: str = ""
    count: int = 3
    vary: str = "both"              # seeds | words | both
    language: str = "fa"


class BackdropPaintBody(BaseModel):
    name: str = ""
    scene: str
    seed: Optional[int] = None
    last: bool = True               # False while more of the same batch follow: the picture model then stays loaded


class PictureBody(BaseModel):
    slot_id: str
    prompt: Optional[str] = None
    task_id: Optional[str] = None


class OutcomeBody(BaseModel):
    overlays: List[Dict[str, Any]] = []
    zooms: List[Dict[str, Any]] = []
    project: Optional[Dict[str, Any]] = None      # the whole edit as rendered: captions, overlays, tracks, edit, preset


class LessonBody(BaseModel):
    text: str
    on: bool = True


IDLE_EVERY = 75.0            # seconds between looks for accounts to write
IDLE_VRAM_MB = 5600          # the Auto Edit model needs about this much free memory on the graphics card when it is not loaded yet


def _idle_loop() -> None:
    """Write the accounts of past edits, and the reasons for the user's subtitle edits (subtitle_notes.py), while nothing else needs the graphics card: no Auto Edit job running or waiting, the
    lock free, no program such as MakiaChat holding the card with a model of its own, and either the model already loaded or enough
    memory free for it (so a subtitle or picture task the user starts by hand in another tab is not starved)."""
    import logging

    log = logging.getLogger("videostudio.auto.memory")
    while True:
        time.sleep(IDLE_EVERY)
        try:
            if not profile.pending() and not subtitle_notes.work_pending():
                continue
            from companion import api as companion

            if companion.guest_active():
                continue        # MakiaChat holds the card with its own model: this work is not urgent, and loading ours would send its model away
            loaded = bool((runtimes.status().get("llama") or {}).get("running"))
            free = float(machine.profile(str(catalog.MODELS_DIR)).get("vram_free_mb") or 0)
            if not brain.available("fa").get("ok") or (not loaded and free < IDLE_VRAM_MB):
                continue
            busy = lambda: jobs.gpu_busy() or jobs.running() is not None  # noqa: E731
            done = profile.idle_tick(busy, jobs.run_light)
            if done:
                log.info("wrote %d account(s) of past edits", done)
            explained = subtitle_notes.idle_tick(busy, jobs.run_light)
            if explained:
                log.info("explained %d subtitle edit(s)", explained)
        except Exception:
            log.exception("the idle memory pass failed")


_idle_started = False


class FeedbackBody(BaseModel):
    job_id: str
    subject: str
    kind: str
    action: str            # accepted | regenerated | deleted | edited
    detail: Optional[str] = None


def timeline_mapper(job_id: str, plan: Dict[str, Any]) -> Callable[[float], float]:
    """Source seconds -> Review-timeline seconds for this job (after its trim and the cuts of the tighten step); the identity when unknown."""
    project = jobs.read_json(job_id, "project.json") or {}
    e = project.get("edit") or {}
    if not e:
        return lambda t: t
    from editor import Timing

    horizon = max([float(s.get("end", 0)) for s in plan.get("slots", [])] + [float(e.get("trimEnd") or 0.0)]) + 1.0
    timing = Timing({"trim_start": e.get("trimStart", 0.0), "trim_end": e.get("trimEnd", 0.0), "cuts": e.get("cuts", [])}, horizon)
    return timing.map_time


def source_clock(clips: List[Dict[str, Any]]) -> Callable[[float], float]:
    """Timeline second -> second of the source file, from the studio's main-track clips (`{start, srcIn, srcOut, speed}`).

    The studio keeps the video as clips on a timeline: every cut is a gap between two clips' source ranges. A time inside a clip
    maps into its source range; a time past the last clip maps to its end. With no clips the two clocks are the same.
    """
    rows = sorted(({"start": float(c.get("start", 0)), "a": float(c.get("srcIn", 0)), "b": float(c.get("srcOut", 0)), "speed": max(0.05, float(c.get("speed", 1) or 1))}
                   for c in clips if isinstance(c, dict) and c.get("kind", "video") == "video" and not c.get("track") and float(c.get("srcOut", 0)) > float(c.get("srcIn", 0))),
                  key=lambda r: r["start"])
    if not rows:
        return lambda t: t

    def at(t: float) -> float:
        hit = rows[0]
        for r in rows:
            if t >= r["start"] - 1e-6:
                hit = r
        return max(hit["a"], min(hit["b"], hit["a"] + (t - hit["start"]) * hit["speed"]))

    return at


def _same_clock(auto: Dict[str, Any], final: Dict[str, Any]) -> Dict[str, Any]:
    """The rendered project in the editor's own shape and seconds, with only the parts the memory compares.

    The studio sends its state in timeline seconds with the video as clips (`edit.clips`); the editor's project is in seconds
    of the clean video with a trim and cuts. Here every time goes back to source seconds (`source_clock`), and the trim and
    the cuts are read off the clips: the trim is the first and last source second any clip shows, a cut is a gap between the
    source ranges of two neighbouring clips.
    """
    edit = final.get("edit") or {}
    clips = [c for c in edit.get("clips") or [] if isinstance(c, dict)][:2000]
    src = source_clock(clips)
    kept = sorted((float(c["srcIn"]), float(c["srcOut"])) for c in clips
                  if c.get("kind", "video") == "video" and not c.get("track") and float(c.get("srcOut", 0)) > float(c.get("srcIn", 0)))
    if kept:
        trim_start, trim_end = kept[0][0], max(b for _, b in kept)
        cuts, at = [], trim_start
        for a, b in kept:
            if a - at > 0.05:
                cuts.append([round(at, 3), round(a, 3)])
            at = max(at, b)
    else:
        trim_start, trim_end = float(edit.get("trimStart", 0) or 0), float(edit.get("trimEnd", 0) or 0)
        cuts = [[float(c[0]), float(c[1])] for c in edit.get("cuts") or [] if isinstance(c, (list, tuple)) and len(c) == 2]

    def span(item: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(item)
        for k in ("start", "end"):
            if isinstance(item.get(k), (int, float)):
                out[k] = round(src(float(item[k])), 3)
        return out

    captions = [{**span(c), "words": [span(w) for w in c.get("words") or [] if isinstance(w, dict)]} for c in final.get("captions") or [] if isinstance(c, dict)][:5000]
    return {"video": auto.get("video"), "captions": captions, "overlays": [span(o) for o in final.get("overlays") or [] if isinstance(o, dict)][:500],
            "tracks": [t for t in final.get("tracks") or [] if isinstance(t, dict)][:50],
            "edit": {"trimStart": trim_start, "trimEnd": trim_end, "cuts": cuts, "zooms": [span(z) for z in edit.get("zooms") or [] if isinstance(z, dict)][:500]},
            "preset": final.get("preset") if isinstance(final.get("preset"), dict) else {}}


def _file_pictures(job_id: str, plan: Dict[str, Any], overlays: List[Dict[str, Any]], project: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """After a review: hand the job's kept and deleted pictures to the library (gallery.py). A picture counts as kept when a
    layer with its id is still in the edit the user rendered."""
    from . import gallery, render
    from .options import Options

    state = jobs.load(job_id) or {}
    report = jobs.read_json(job_id, "report.json") or {}
    auto = jobs.read_json(job_id, "project.auto.json") or jobs.read_json(job_id, "project.json") or {}
    slots = plan.get("slots", [])
    final = {o["id"] for o in overlays}
    made = {str(i.get("id")) for i in report.get("images", []) if i.get("path")}
    kept = [s["id"] for s in slots if s["id"] in final and s["id"] in made]
    deleted = [s["id"] for s in slots if s["id"] not in final and s["id"] in made]
    lettered = [str(i.get("id")) for i in report.get("images", []) if i.get("lettering")]
    paths = {str(o.get("id")): str(o.get("path")) for o in (project or {}).get("overlays", []) if isinstance(o, dict) and o.get("path")}
    width, height = render._probe_size(Path(auto["video"]))
    return gallery.remember(jobs.job_dir(job_id), slots, kept, deleted, Options.from_dict(state.get("options") or {}), width, height, paths=paths, lettered=lettered)


def build_router(*, sync_broadcast: Callable, safe_task_id: Callable, resolve_media_path: Callable[[str], Path], owner_only: Callable[[], None]) -> APIRouter:
    api = APIRouter()

    global _idle_started
    if not _idle_started:
        import threading

        _idle_started = True
        threading.Thread(target=_idle_loop, name="auto-edit-memory", daemon=True).start()
        # Jobs that were waiting in line when the studio was stopped go back in line.
        jobs.resume_queued(lambda job: (lambda j: pipeline.run(j, Path(j.state["video"]))), emit=sync_broadcast)

    def friendly(exc: Exception) -> HTTPException:
        if isinstance(exc, KeyError):
            return HTTPException(status_code=404, detail="Unknown job")
        return HTTPException(status_code=400, detail=str(exc))

    @api.get("/api/auto/status")
    def status(language: str = "fa") -> Dict[str, Any]:
        language = "".join(c for c in language if c.isalnum() or c == "-")[:8] or "fa"
        prof = machine.profile(str(catalog.MODELS_DIR))
        models = []
        need = needed(language)
        for mid in need + OPTIONAL:
            entry = catalog.get(mid)
            if entry:
                installed = catalog.is_installed(entry)
                models.append({"id": mid, "name": entry["name"], "installed": installed, "size_gb": entry["size_gb"], "required": mid in need,
                               "missing_gb": 0.0 if installed else round(sum(s["size_gb"] for s in entry["files"] if not catalog._complete(s) or entry.get("check")), 2),
                               "note": entry.get("note", "")})
        return {"brain": brain.available(language), "planner": brain.planner_info(), "models": models, "audio": audio_clean.engines(), "voice": voice_focus.status(), "machine": prof, "defaults": Options().to_dict(),
                "running": jobs.running(), "queue": jobs.line(), "engines": runtimes.engines_status()}

    @api.post("/api/auto/start")
    def start(body: StartBody, background: BackgroundTasks) -> Dict[str, Any]:
        """Start a job, or put it in line behind the ones already there (they run one after another, oldest first)."""
        owner_only()
        video = resolve_media_path(body.video_path)
        if any(j.state["video"] == str(video) and j.state["status"] in ("queued", "running") for j in (jobs.get_active(i) for i in jobs.line()) if j):
            raise HTTPException(status_code=409, detail="This video is already being edited or waiting in line.")
        if len(jobs.line()) >= 20:
            raise HTTPException(status_code=409, detail="Twenty videos are already waiting. Let some finish first.")
        options = Options.from_dict(body.options).to_dict()
        job = jobs.create(str(video), options, emit=sync_broadcast)
        return {"job_id": job.id, "position": jobs.enqueue(job, lambda j: pipeline.run(j, video))}

    @api.post("/api/auto/jobs/{job_id}/retry")
    def retry(job_id: str) -> Dict[str, Any]:
        """Carry on with a job that stopped (an error, Stop, the studio closing): a new job for the same video with the same
        options. Nothing it finished is done again: every stage, and every picture, that was completed is kept by the stage
        cache, so the new job starts where the old one stopped."""
        owner_only()
        try:
            old = jobs.load(job_id)
        except KeyError as exc:
            raise friendly(exc)
        if old.get("status") in ("queued", "running"):
            raise HTTPException(status_code=409, detail="This job is still running.")
        return start(StartBody(video_path=str(old["video"]), options={**(old.get("options") or {}), "fresh": False}), BackgroundTasks())

    @api.get("/api/auto/jobs")
    def list_jobs() -> Dict[str, Any]:
        return {"jobs": jobs.list_jobs()}

    @api.get("/api/auto/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        try:
            return jobs.load(job_id)
        except KeyError as exc:
            raise friendly(exc)

    @api.get("/api/auto/jobs/{job_id}/project")
    def get_project(job_id: str) -> Dict[str, Any]:
        try:
            data = jobs.read_json(job_id, "project.json")
        except KeyError as exc:
            raise friendly(exc)
        if data is None:
            raise HTTPException(status_code=404, detail="This job has no project yet")
        return data

    @api.get("/api/auto/jobs/{job_id}/report")
    def get_report(job_id: str) -> Dict[str, Any]:
        try:
            data = jobs.read_json(job_id, "report.json")
        except KeyError as exc:
            raise friendly(exc)
        if data is None:
            raise HTTPException(status_code=404, detail="This job has no report yet")
        return data

    @api.post("/api/auto/jobs/{job_id}/stop")
    def stop(job_id: str) -> Dict[str, Any]:
        owner_only()
        live = jobs.get_active(job_id)
        if live is None:
            raise HTTPException(status_code=404, detail="That job is not running")
        live.cancel_flag.set()
        return {"ok": True}

    @api.get("/api/auto/memory")
    def memory() -> Dict[str, Any]:
        """What the editor has learned from this user's videos and reviews, and the journal it keeps of them."""
        return {**profile.overview(), "taste": taste.profile(), "taste_text": taste.describe()}

    @api.post("/api/auto/memory/lesson")
    def memory_lesson(body: LessonBody) -> Dict[str, Any]:
        owner_only()
        if not profile.set_lesson(body.text, body.on):
            raise HTTPException(status_code=404, detail="No such lesson")
        return {"ok": True}

    @api.post("/api/auto/memory/summarise")
    def memory_summarise(background: BackgroundTasks) -> Dict[str, Any]:
        owner_only()
        todo = len(profile.pending())
        if todo and not jobs.running():
            background.add_task(profile.idle_tick, lambda: jobs.gpu_busy(), jobs.run_light, None, 10)
        return {"pending": todo, "started": bool(todo) and not jobs.running()}

    @api.delete("/api/auto/memory")
    def memory_forget() -> Dict[str, Any]:
        owner_only()
        profile.forget()
        return {"ok": True}

    @api.delete("/api/auto/jobs/{job_id}")
    def delete(job_id: str) -> Dict[str, Any]:
        owner_only()
        try:
            jobs.delete(job_id)
        except (KeyError, ValueError) as exc:
            raise friendly(exc)
        return {"ok": True}

    @api.post("/api/auto/jobs/{job_id}/picture")
    def remake_picture(job_id: str, body: PictureBody, background: BackgroundTasks) -> Dict[str, Any]:
        owner_only()
        if jobs.running():
            raise HTTPException(status_code=409, detail="Another Auto Edit job is running.")
        try:
            jobs.require(job_id)
        except KeyError as exc:
            raise friendly(exc)
        task = safe_task_id(body.task_id, "auto_pic")

        def worker() -> None:
            try:
                overlay = pipeline.regenerate_picture(job_id, body.slot_id, body.prompt, progress=lambda f, m: sync_broadcast(task, {"stage": "picture", "percent": round(f * 100, 1), "message": m}))
                sync_broadcast(task, {"stage": "completed", "percent": 100.0, "done": True, "result": {"overlay": overlay}})
            except Exception as exc:
                sync_broadcast(task, {"stage": "error", "error": str(exc), "done": True})

        background.add_task(jobs.run_light, worker)
        return {"task_id": task}

    # ── BG Replace: a new room behind the presenter (backdrop.py, backdrop_tune.py, backdrop_paint.py) ──
    def backdrop_ready() -> None:
        owner_only()
        if jobs.running():
            raise HTTPException(status_code=409, detail="An Auto Edit job is running. Try again when it has finished.")
        if not backdrop.available():
            raise HTTPException(status_code=400, detail="The subject models are not installed (AI Models, Subject tools).")

    def tried_url(video: Path, ident: str) -> str:
        return f"/api/auto/backdrops/{ident}/image?video={quote(str(video), safe='')}&v={int(time.time() * 1000)}"

    @api.get("/api/auto/backdrops")
    def backdrops() -> Dict[str, Any]:
        """The backgrounds on offer, each with the address of a small picture of it and the sentence it was painted from."""
        return {"ready": backdrop.available(), "blur": backdrop.BLUR,
                "items": [{"id": b["id"], "name": b["name"], "url": f"/api/auto/backdrops/{b['id']}/image", "scene": backdrop_paint.note_of(b["id"]).get("scene", "")} for b in backdrop.library()]}

    @api.get("/api/auto/backdrops/{backdrop_id}/image")
    def backdrop_image(backdrop_id: str, video: str = "") -> FileResponse:
        """A small picture of one background; with `video`, the try-on picture made for that video (see /try)."""
        clean = Options.from_dict({"backdrop": backdrop_id}).backdrop
        if video:
            tried = backdrop.CACHE / "tryon" / backdrop.video_key(resolve_media_path(video)) / f"{clean}.jpg"
            if tried.is_file():
                return FileResponse(tried, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        thumb = backdrop_paint.thumbnail(clean)
        if not thumb:
            raise HTTPException(status_code=404, detail="Unknown background")
        return FileResponse(thumb, media_type="image/jpeg")

    @api.post("/api/auto/backdrops/try")
    def backdrop_try(body: BackdropTryBody) -> Dict[str, Any]:
        """Show the presenter of this video in front of every background (one frame each), so one can be chosen by eye."""
        backdrop_ready()
        video = resolve_media_path(body.video_path)
        tried = backdrop_tune.try_on(video, body.blur if body.blur is not None else backdrop.BLUR)
        if not tried["ok"]:
            raise HTTPException(status_code=400, detail=f"The background of this video cannot be replaced: {tried['why']}.")
        return {"items": [{"id": i["id"], "name": i["name"], "url": tried_url(video, i["id"])} for i in tried["items"]]}

    @api.post("/api/auto/backdrops/tune")
    def backdrop_tune_step(body: BackdropTuneBody) -> Dict[str, Any]:
        """One step in the tune window: open it, click or box a thing to keep or remove, describe things in words, undo, reset."""
        backdrop_ready()
        video = resolve_media_path(body.video_path)
        if body.action not in ("open", "click", "box", "text", "undo", "reset"):
            raise HTTPException(status_code=400, detail="Unknown action")
        try:
            state = backdrop_tune.act(video, body.action, backdrop_id=Options.from_dict({"backdrop": body.backdrop}).backdrop, blur=body.blur if body.blur is not None else backdrop.BLUR,
                                      mode=body.mode, x=body.x, y=body.y, x2=body.x2, y2=body.y2, text=body.text, language=body.language)
        finally:
            if body.action == "text":
                runtimes.llama.release()
        if not state["ok"]:
            raise HTTPException(status_code=400, detail=f"The background of this video cannot be replaced: {state['why']}.")
        stamp = int(time.time() * 1000)
        at = quote(str(video), safe="")
        return {"marks": state["marks"], "notes": state["notes"], "preview": f"/api/auto/backdrop-tune/image?video={at}&which=preview&v={stamp}",
                "frame": f"/api/auto/backdrop-tune/image?video={at}&which=frame"}

    @api.get("/api/auto/backdrop-tune/image")
    def backdrop_tune_image(video: str, which: str = "preview") -> FileResponse:
        name = {"frame": "frame.jpg", "relight": "relight.jpg", "unlit": "unlit.jpg"}.get(which, "preview.jpg")
        path = backdrop.CACHE / "tune" / backdrop.video_key(resolve_media_path(video)) / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Open the tune window first")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @api.post("/api/auto/relight/preview")
    def relight_preview(body: RelightBody) -> Dict[str, Any]:
        """One frame as Relight would leave it. "auto" also answers with the settings it chose and why."""
        backdrop_ready()
        video = resolve_media_path(body.video_path)
        state = backdrop_tune.relit(video, "auto" if body.mode == "auto" else "custom", body.light, Options.from_dict({"backdrop": body.backdrop}).backdrop,
                                    body.blur if body.blur is not None else backdrop.BLUR)
        if not state["ok"]:
            raise HTTPException(status_code=400, detail=f"This video cannot be relit: {state['why']}.")
        at, stamp = quote(str(video), safe=""), int(time.time() * 1000)
        return {"light": state["light"], "reasons": state["reasons"], "preview": f"/api/auto/backdrop-tune/image?video={at}&which=relight&v={stamp}",
                "before": f"/api/auto/backdrop-tune/image?video={at}&which=unlit&v={stamp}"}

    @api.post("/api/auto/backdrops/ideas")
    def backdrop_ideas(body: BackdropIdeasBody) -> Dict[str, Any]:
        """Rooms to paint: several takes on a description, or (with no description) rooms that suit this video and this presenter."""
        backdrop_ready()
        video = resolve_media_path(body.video_path) if body.video_path else None
        try:
            return backdrop_paint.ideas(body.count, body.text, body.vary if body.vary in ("seeds", "words", "both") else "both", video, body.language)
        finally:
            runtimes.llama.release()

    @api.post("/api/auto/backdrops/paint")
    def backdrop_paint_one(body: BackdropPaintBody) -> Dict[str, Any]:
        """Paint one background from a description and add it to the library (about three quarters of a minute)."""
        backdrop_ready()
        backdrop_tune.forget()          # the picture model needs the memory the tune window was holding
        try:
            made = backdrop_paint.paint(body.name, body.scene, body.seed if body.seed is not None else -1)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"The background could not be painted: {exc}")
        finally:
            if body.last:
                runtimes.stop_all()
        return {"id": made["id"], "name": made["name"], "url": f"/api/auto/backdrops/{made['id']}/image", "scene": body.scene}

    @api.get("/api/auto/voice")
    def voice_status() -> Dict[str, Any]:
        """Whether other voices can be removed here, and whether the user has taught the studio their voice."""
        return voice_focus.status()

    @api.post("/api/auto/voice")
    def voice_learn(body: VoiceBody) -> Dict[str, Any]:
        """Remember the voice in a stretch of a video (the user alone) as "my voice" for every later recording."""
        owner_only()
        video = resolve_media_path(body.video_path)
        try:
            saved = voice_focus.enroll(video, max(0.0, body.start), body.end if body.end and body.end > body.start else None)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        finally:
            voice_focus.release()
        return {**voice_focus.status(), **saved}

    @api.delete("/api/auto/voice")
    def voice_forget() -> Dict[str, Any]:
        owner_only()
        voice_focus.forget()
        return voice_focus.status()

    @api.post("/api/auto/feedback")
    def feedback(body: FeedbackBody) -> Dict[str, Any]:
        """Append what the user did with an AI decision. This file is the data the thresholds are calibrated on later."""
        owner_only()
        try:
            jobs.require(body.job_id)
        except KeyError as exc:
            raise friendly(exc)
        clipped = {k: (v[:300] if isinstance(v, str) else v) for k, v in body.model_dump().items()}      # never let one request write a huge line
        line = json.dumps({**clipped, "at": round(time.time(), 1)}, ensure_ascii=False)
        with open(jobs.JOBS_DIR / "feedback.jsonl", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return {"ok": True}

    @api.post("/api/auto/jobs/{job_id}/outcome")
    def outcome(job_id: str, body: OutcomeBody) -> Dict[str, Any]:
        """The pictures and zooms as they stand when the user renders. Compared with the plan to learn how long this user keeps pictures."""
        owner_only()
        try:
            jobs.require(job_id)
            plan = jobs.read_json(job_id, "plan.json")
        except KeyError as exc:
            raise friendly(exc)
        if not plan:
            raise HTTPException(status_code=404, detail="This job has no plan yet")
        try:
            numbers = ("start", "end", "scale")
            overlays = [{"id": str(o.get("id", ""))[:40], **{k: float(o[k]) for k in numbers if isinstance(o.get(k), (int, float))}} for o in body.overlays[:300] if isinstance(o, dict)]
            zooms = [{k: float(z[k]) for k in ("start", "end") if isinstance(z.get(k), (int, float))} for z in body.zooms[:300] if isinstance(z, dict)]
            stored = taste.record(job_id, plan.get("slots", []), overlays, plan.get("zooms", []), zooms, to_timeline=timeline_mapper(job_id, plan))
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        draft = bool((jobs.load(job_id).get("options") or {}).get("draft"))
        if draft:
            # A draft's pictures were planned without thought and painted once: what the user does with them says nothing
            # about the pictures of a finished edit, so nothing is learned from them (the cuts and words below still count).
            taste.forget(job_id)
            stored = {"draft": True}
        else:
            try:        # the pictures that stayed go into the library the next videos take from; the deleted are never handed back
                stored["library"] = _file_pictures(job_id, plan, overlays, body.project)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                stored["library"] = {"error": str(exc)[:200]}
        changes: Dict[str, Any] = {}
        if body.project:
            # Everything else the user changed (cuts, highlighted words, sound, style), against the edit as the editor made it.
            auto = jobs.read_json(job_id, "project.auto.json") or jobs.read_json(job_id, "project.json")
            report = jobs.read_json(job_id, "report.json") or {}
            if auto and len(json.dumps(body.project)) < 8_000_000:
                try:
                    found = profile.review(job_id, auto, _same_clock(auto, body.project), (report.get("tighten") or {}).get("items"), pictures=not draft)
                    changes = {"pictures_deleted": len(found["pictures"]["deleted"]), "cuts_restored": sum(found["cuts"]["restored"].values()), "cuts_added": found["cuts"]["added"],
                               "highlights_removed": len(found["emphasis"]["removed"]), "highlights_added": len(found["emphasis"]["added"])}
                except (ValueError, KeyError, TypeError) as exc:
                    changes = {"error": str(exc)[:200]}
        return {"ok": True, **stored, "taste": taste.describe(), "changes": changes}

    return api
