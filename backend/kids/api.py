"""HTTP side of Magic Crayons, the drawing toy at /kids.

    GET  /kids                      the page (one self-contained HTML file, page.html)
    GET  /api/kids/status           {ready, why, busy}
    POST /api/kids/magic            {mode, picture, marks?, look?, dx?, dy?}  -> {job}
                                    mode: improve | doodle | remove | move; pictures are data URLs
    GET  /api/kids/job/{job}        {state: waiting|working|done|failed, picture?, why?, seconds}
    GET  /api/kids/gallery          the latest pictures made, newest first: [{name, url}]
    GET  /api/kids/pic/{name}       one saved picture

Making a picture takes tens of seconds, longer than a tablet browser happily waits on one request, so /magic answers at once
with a job id and the page asks /job every second. One picture is made at a time (a second one waits its turn), and the
studio's graphics-card lock is held while painting, so an Auto Edit job and the toy never fight for video memory.

Results are kept in output/kids/ so the gallery survives a restart. Names there are made by this module, and /pic only accepts
that shape of name, so nothing outside the folder can be read through it.
"""
from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from auto import jobs as auto_jobs

from . import magic

PAGE = Path(__file__).with_name("page.html")
_NAME_RE = re.compile(r"^kid_\d{8}_\d{6}_[0-9a-f]{6}\.(?:png|jpg)$")
MAX_JOBS = 40                   # finished jobs remembered (their pictures stay on disk either way)
MAX_DATA = 12_000_000           # largest data URL accepted (a 768 square PNG is well under 2 MB)


class MagicBody(BaseModel):
    mode: str
    picture: str
    marks: Optional[str] = None
    look: str = ""
    dx: float = 0.0
    dy: float = 0.0


_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_paint_lock = threading.Lock()
_seen = {"at": 0.0}                 # when the page last checked in; the picture engine is kept loaded while it is open
WARM_FOR = 600.0                    # seconds after the page's last check-in that the engine is still kept loaded


def _keep_warm() -> None:
    """The studio stops the picture server after 90 s idle; a child thinks for longer than that between pictures, and loading
    it again costs about 15 s. While the page is open, its idle clock is reset so it stays loaded."""
    while True:
        time.sleep(20)
        try:
            if time.time() - _seen["at"] < WARM_FOR and magic.engine_loaded():
                with magic.runtimes.sd.cond:
                    magic.runtimes.sd.last_used = time.time()
        except Exception:  # noqa: BLE001 - keeping warm is a nicety
            pass


def _warm() -> None:
    """Load everything in the background when the page opens, unless the card is busy with something else."""
    if not _paint_lock.acquire(blocking=False):
        return
    try:
        if auto_jobs.gpu_busy() or magic.engine_loaded():
            magic.reader.warm()
            return
        with auto_jobs._run_lock:
            magic.warm_up()
    except Exception:  # noqa: BLE001
        pass
    finally:
        _paint_lock.release()


threading.Thread(target=_keep_warm, daemon=True).start()


def _save(folder: Path, bgr: np.ndarray, ext: str = "png") -> str:
    folder.mkdir(parents=True, exist_ok=True)
    name = f"kid_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.{ext}"
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if ext == "jpg" else []
    cv2.imwrite(str(folder / name), bgr, params)
    return name


def _work(job: Dict[str, Any], body: MagicBody, folder: Path) -> None:
    """Paint one request (in its own thread) and put the outcome on the job."""
    try:
        with _paint_lock:
            job["state"] = "working"
            _seen["at"] = time.time()
            job["started"] = time.time()
            picture = magic.decode(body.picture)
            marks = magic.decode(body.marks, gray=True) if body.marks else np.zeros((magic.SIZE, magic.SIZE), np.float32)
            with auto_jobs._run_lock:
                if body.mode == "improve":
                    out = magic.improve(picture, body.look)
                elif body.mode == "doodle":
                    out = magic.doodle(picture, marks, body.look)
                elif body.mode == "remove":
                    out, _ = magic.remove(picture, marks)
                else:
                    s = magic.SIZE
                    out, _ = magic.move(picture, marks, int(round(body.dx * s)), int(round(body.dy * s)))
            name = _save(folder, out)
            job.update(state="done", name=name, picture="data:image/png;base64," + magic.encode(out))
    except Exception as e:  # noqa: BLE001 - whatever went wrong is shown to the grown-up as text
        job.update(state="failed", why=str(e) or e.__class__.__name__)
    finally:
        job["ended"] = time.time()


def build_router(output_dir: Path) -> APIRouter:
    folder = output_dir / "kids"
    api = APIRouter()

    @api.get("/kids", include_in_schema=False)
    @api.get("/kids/", include_in_schema=False)
    def page() -> HTMLResponse:
        return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @api.get("/api/kids/status")
    def status() -> Dict[str, Any]:
        ok, why = magic.ready()
        first = time.time() - _seen["at"] > WARM_FOR
        _seen["at"] = time.time()
        if ok and (first or not magic.engine_loaded()):
            threading.Thread(target=_warm, daemon=True).start()
        return {"ready": ok, "why": why, "busy": _paint_lock.locked() or auto_jobs.gpu_busy(), "size": magic.SIZE,
                "looks": list(magic.LOOKS)}

    @api.post("/api/kids/magic")
    def start(body: MagicBody) -> Dict[str, Any]:
        if body.mode not in ("improve", "doodle", "remove", "move"):
            raise HTTPException(400, "Unknown mode")
        if len(body.picture) > MAX_DATA or len(body.marks or "") > MAX_DATA:
            raise HTTPException(413, "Picture too large")
        if body.mode in ("remove", "move") and not body.marks:
            raise HTTPException(400, "Draw on the thing first")
        if not -1.0 <= body.dx <= 1.0 or not -1.0 <= body.dy <= 1.0:
            raise HTTPException(400, "Moved too far")
        ok, why = magic.ready()
        if not ok:
            raise HTTPException(503, why)
        job_id = uuid.uuid4().hex[:12]
        job: Dict[str, Any] = {"id": job_id, "state": "waiting", "created": time.time()}
        with _jobs_lock:
            _jobs[job_id] = job
            for old in sorted(_jobs, key=lambda k: _jobs[k]["created"])[:-MAX_JOBS]:
                _jobs.pop(old, None)
        threading.Thread(target=_work, args=(job, body, folder), daemon=True).start()
        return {"job": job_id}

    @api.get("/api/kids/job/{job_id}")
    def job(job_id: str) -> Dict[str, Any]:
        found = _jobs.get(job_id)
        if not found:
            raise HTTPException(404, "Unknown job")
        out = {k: v for k, v in found.items() if k in ("state", "picture", "why", "name")}
        out["seconds"] = round(time.time() - found.get("started", found["created"]), 1)
        return out

    @api.get("/api/kids/gallery")
    def gallery() -> Dict[str, Any]:
        items = sorted(folder.glob("kid_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[:30] if folder.is_dir() else []
        return {"pictures": [{"name": p.name, "url": f"/api/kids/pic/{p.name}"} for p in items]}

    @api.get("/api/kids/pic/{name}")
    def pic(name: str) -> FileResponse:
        if not _NAME_RE.match(name) or not (folder / name).is_file():
            raise HTTPException(404, "No such picture")
        return FileResponse(folder / name, headers={"Cache-Control": "max-age=86400"})

    return api
