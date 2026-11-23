"""One Auto Edit job = one folder + one state file.

    cache/auto/<job id>/
        job.json        status, stage, percent, per-stage results, options, outputs
        project.json    the studio project the pipeline built (captions, overlays ...)
        report.json     every verification the pipeline ran and what it decided
        clean.wav ...   intermediate files (sound, pictures, music, previews)

State lives on disk, not only in memory, so the page can be reloaded, the
server restarted, and the Review tab can open a finished job days later.

A `Job` is written by exactly one worker thread. `update()` rewrites job.json
atomically (temp file + rename) so a reader never sees half a file, and calls
`emit` so the WebSocket progress stream and the saved state always agree.

Only one job runs at a time: every stage shares one 8 GB GPU. Starting a job while another runs puts it in a queue
(`enqueue`): one worker thread takes the jobs in the order they were added, so several recordings can be left to run one
after another. A job still waiting when the studio is restarted is put back in the queue (`resume_queued`).
"""
from __future__ import annotations

import json
import os
import queue as queue_mod
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
JOBS_DIR = ROOT / "cache" / "auto"

# Share of the whole job each stage is worth, for one smooth overall percentage.
STAGES: List[tuple] = [
    ("audio", "Cleaning the sound", 8),
    ("transcribe", "Writing the subtitles", 22),
    ("analyze", "Understanding the video", 6),
    ("plan", "Planning the edit", 8),
    ("assets", "Making and checking pictures", 34),
    ("render", "Rendering the video", 17),
    ("verify", "Final check", 5),
]
STAGE_IDS = [s[0] for s in STAGES]
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_run_lock = threading.Lock()
_active: Dict[str, "Job"] = {}
_waiting: "queue_mod.Queue[tuple]" = queue_mod.Queue()
_order: List[str] = []                     # ids of the jobs waiting or running, in the order they will run
_worker: Optional[threading.Thread] = None
_worker_lock = threading.Lock()


class Cancelled(Exception):
    """Raised inside a stage when the user pressed Stop."""


def safe_id(job_id: str) -> str:
    if not _ID_RE.match(job_id or ""):
        raise KeyError("Unknown job")
    return job_id


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / safe_id(job_id)


class Job:
    def __init__(self, job_id: str, video: str, options: Dict[str, Any], emit: Optional[Callable[[str, Dict[str, Any]], None]] = None,
                 state: Optional[Dict[str, Any]] = None):
        self.id = job_id
        self.dir = job_dir(job_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.emit = emit
        self.cancel_flag = threading.Event()
        self.lock = threading.RLock()
        if state is not None:               # a job read back from disk (it was waiting when the studio stopped)
            self.state = state
            return
        self.state: Dict[str, Any] = {
            "id": job_id, "video": video, "options": options, "status": "queued", "stage": "", "message": "",
            "percent": 0.0, "created": time.time(), "updated": time.time(),
            "stages": {sid: {"status": "pending", "label": label, "seconds": 0.0} for sid, label, _ in STAGES},
            "outputs": {}, "error": "",
        }
        self.save()

    # -- persistence -------------------------------------------------
    def save(self) -> None:
        with self.lock:
            self.state["updated"] = time.time()
            tmp = self.dir / "job.json.tmp"
            tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.dir / "job.json")

    def write(self, name: str, data: Any) -> Path:
        path = self.dir / name
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return path

    # -- progress ----------------------------------------------------
    def overall(self, stage: str, within: float) -> float:
        total = sum(w for _, _, w in STAGES)
        done = 0.0
        for sid, _, weight in STAGES:
            if sid == stage:
                return round(min(99.0, (done + weight * max(0.0, min(100.0, within)) / 100.0) / total * 100.0), 1)
            done += weight
        return 0.0

    def progress(self, stage: str, within: float, message: str = "", **extra: Any) -> None:
        """Report `within` percent (0-100) of `stage`; raises Cancelled if Stop was pressed."""
        self.check()
        with self.lock:
            self.state.update(status="running", stage=stage, percent=self.overall(stage, within), message=message or self.state["message"])
            self.state["stages"][stage]["status"] = "running"
            self.state["stages"][stage]["percent"] = round(within, 1)
            self.save()
            payload = {"stage": stage, "percent": self.state["percent"], "stage_percent": round(within, 1), "message": self.state["message"], **extra}
        if self.emit:
            self.emit(self.id, payload)

    def finish_stage(self, stage: str, seconds: float, result: Optional[Dict[str, Any]] = None) -> None:
        with self.lock:
            self.state["stages"][stage].update(status="done", percent=100.0, seconds=round(seconds, 1))
            if result is not None:
                self.state["stages"][stage]["result"] = result
            self.save()

    def check(self) -> None:
        if self.cancel_flag.is_set():
            raise Cancelled()

    def finish(self, status: str, error: str = "") -> None:
        with self.lock:
            self.state.update(status=status, error=error)
            if status == "done":
                self.state.update(percent=100.0, stage="done", message="Finished")
            self.save()
        if self.emit:
            self.emit(self.id, {"stage": self.state["stage"], "percent": self.state["percent"], "done": True, "status": status,
                                "error": error, "message": self.state["message"]})


# ─────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────
def create(video: str, options: Dict[str, Any], emit: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> Job:
    job = Job(f"auto_{uuid.uuid4().hex[:10]}", video, options, emit)
    _active[job.id] = job
    return job


def get_active(job_id: str) -> Optional[Job]:
    return _active.get(job_id)


def running() -> Optional[str]:
    """The job that is running now, else the first one waiting, else None."""
    live = [jid for jid, job in _active.items() if job.state["status"] in ("queued", "running")]
    return next((jid for jid in live if _active[jid].state["status"] == "running"), live[0] if live else None)


def enqueue(job: Job, fn: Callable[[Job], None]) -> int:
    """Add a job to the line; it runs when the jobs before it have ended. Returns its place (0 = it is next or running)."""
    global _worker
    with _worker_lock:
        _order.append(job.id)
        _waiting.put((job, fn))
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name="auto-edit-queue", daemon=True)
            _worker.start()
        return len(_order) - 1


def _work() -> None:
    while True:
        job, fn = _waiting.get()
        try:
            if job.dir.is_dir():            # a waiting job that was deleted is simply skipped
                run_exclusive(job, fn)
        finally:
            with _worker_lock:
                if job.id in _order:
                    _order.remove(job.id)


def position(job_id: str) -> Optional[int]:
    """How many jobs run before this one (0 = running or next); None when it is not in the line."""
    with _worker_lock:
        return _order.index(job_id) if job_id in _order else None


def line() -> List[str]:
    """Ids of the jobs running or waiting, in order."""
    with _worker_lock:
        return list(_order)


def resume_queued(make_fn: Callable[[Job], Callable[[Job], None]], emit: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> List[str]:
    """Put the jobs that were still waiting when the studio stopped back in the line, oldest first. `make_fn(job)` gives the
    function that runs a job. A job that was *running* is not resumed: whatever stopped the studio may be what it was doing."""
    found = []
    if not JOBS_DIR.is_dir():
        return found
    for path in sorted(JOBS_DIR.glob("auto_*/job.json"), key=lambda p: p.stat().st_mtime):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if state.get("status") != "queued" or state.get("id") in _active or not Path(str(state.get("video", ""))).is_file():
            continue
        job = Job(state["id"], state["video"], state.get("options") or {}, emit, state=state)
        _active[job.id] = job
        enqueue(job, make_fn(job))
        found.append(job.id)
    return found


def run_exclusive(job: Job, fn: Callable[[Job], None]) -> None:
    """Run `fn(job)` once no other job is running; mark the job's final status from how it ended."""
    with _run_lock:
        try:
            job.check()
            fn(job)
            job.finish("done")
        except Cancelled:
            job.finish("cancelled", "Stopped")
        except Exception as exc:  # the message is shown to the user; the traceback goes to the log
            import logging
            logging.getLogger("videostudio.auto").exception("Auto Edit job %s failed", job.id)
            job.finish("error", str(exc) or exc.__class__.__name__)


def require(job_id: str) -> Path:
    """The job's folder, or KeyError when there is no such job (an id can be well-formed and still unknown)."""
    folder = job_dir(job_id)
    if not (folder / "job.json").is_file():
        raise KeyError("Unknown job")
    return folder


def gpu_busy() -> bool:
    """True while some job or task holds the graphics-card lock (a new task would have to wait)."""
    return _run_lock.locked()


def run_light(fn: Callable[[], None]) -> None:
    """Run a short GPU task (remaking one picture) once no job is running; it never creates a job."""
    with _run_lock:
        fn()


def load(job_id: str) -> Dict[str, Any]:
    path = job_dir(job_id) / "job.json"
    if not path.is_file():
        raise KeyError("Unknown job")
    data = json.loads(path.read_text(encoding="utf-8"))
    live = _active.get(job_id)
    if data.get("status") in ("queued", "running") and live is None:
        data["status"] = "error"
        data["error"] = "The studio restarted while this job was running."
    return data


def read_json(job_id: str, name: str) -> Optional[Dict[str, Any]]:
    path = job_dir(job_id) / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_jobs(limit: int = 30) -> List[Dict[str, Any]]:
    out = []
    if not JOBS_DIR.is_dir():
        return out
    for path in sorted(JOBS_DIR.glob("auto_*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        try:
            data = load(path.parent.name)
        except Exception:
            continue
        out.append({**{k: data.get(k) for k in ("id", "video", "status", "stage", "percent", "created", "updated", "outputs", "error")}, "position": position(data.get("id", ""))})
    return out


def delete(job_id: str) -> None:
    import shutil
    if job_id in _active and _active[job_id].state["status"] == "running":
        raise ValueError("Stop the job before deleting it")
    if job_id in _active and _active[job_id].state["status"] == "queued":
        _active[job_id].cancel_flag.set()            # still waiting: it is skipped when its turn comes
    shutil.rmtree(job_dir(job_id), ignore_errors=True)
    _active.pop(job_id, None)
