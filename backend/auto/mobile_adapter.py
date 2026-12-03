"""Private mobile Auto Edit supervisor. The only caller is the authenticated Rust worker bridge."""
from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

from . import jobs

ROOT = Path(__file__).resolve().parents[2]
FLAG = "VIDEOSTUDIO_REMOTE_AUTO_EDIT"
MAX_INPUT = 512 * 1024**2
MAX_RESULT = 1024**3
JOB_BYTES = 2 * 1024**3
SPACE_BYTES = 6 * 1024**3
MAX_JOBS = 8
JOB_TIMEOUT = 30 * 60
MAX_STATE = 16 * 1024
_ID = re.compile(r"[a-f0-9]{32}")
_CLIP = re.compile(r"[a-f0-9]{32}\.(mp4|mov|m4v|mkv|webm)")
_STAGES = frozenset(jobs.STAGE_IDS)
_STATUS = frozenset({"queued", "running", "done", "cancelled", "error"})
_FONTS = (
    "Anton-Regular.ttf", "BebasNeue-Regular.ttf", "Lalezar-Regular.ttf", "MarkaziText-Bold.ttf",
    "Montserrat-Variable.ttf", *(f"Vazirmatn-{weight}.ttf" for weight in (
        "Black", "Bold", "ExtraBold", "ExtraLight", "Light", "Medium", "Regular", "SemiBold", "Thin",
    )),
)
_lock = threading.RLock()
_active: tuple[str, threading.Event] | None = None
_probe: tuple[float, bool] | None = None
_probe_lock = threading.Lock()


class Problem(Exception):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(detail)


def _not_found() -> Problem:
    return Problem(404, "No such mobile Auto Edit job")


def _ready_problem() -> Problem:
    return Problem(503, "Private local Auto Edit is unavailable on this host")


def _directory(path: Path) -> Path:
    try:
        meta = path.lstat()
        if not stat.S_ISDIR(meta.st_mode) or path.resolve(strict=True) != path:
            raise ValueError
        if meta.st_uid != os.getuid() or meta.st_mode & 0o077:
            raise ValueError
        return path
    except (OSError, RuntimeError, ValueError):
        raise _not_found() from None


def _regular(path: Path, limit: int) -> int:
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or path.resolve(strict=True) != path or not 0 < meta.st_size <= limit:
        raise ValueError("Invalid workspace file")
    return meta.st_size


def _read(path: Path, limit: int = MAX_STATE) -> dict:
    _regular(path, limit)
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    value = json.loads(raw)
    if len(raw) > limit or not isinstance(value, dict):
        raise ValueError("Invalid workspace data")
    return value


def _write(path: Path, value: dict) -> None:
    raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".mobile-meta-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(raw)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _paths(job_id: str) -> tuple[Path, Path]:
    if not isinstance(job_id, str) or _ID.fullmatch(job_id) is None:
        raise _not_found()
    base = _directory(ROOT / "remote-edit")
    return _directory(_directory(base / "auto") / job_id), _directory(base / "uploads")


def _source(uploads: Path, clip_id: str) -> Path:
    if not isinstance(clip_id, str) or _CLIP.fullmatch(clip_id) is None:
        raise Problem(422, "A paired mobile upload is required")
    source = uploads / clip_id
    try:
        _regular(source, MAX_INPUT)
    except (OSError, RuntimeError, ValueError):
        raise Problem(422, "A paired mobile upload is required") from None
    return source


def _env() -> dict[str, str]:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": "/studio/work/home",
        "XDG_CACHE_HOME": "/studio/work/cache",
        "PYTHONPYCACHEPREFIX": "/studio/work/home/pycache",
        "HF_HOME": "/studio/work/cache/hf",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NO_PROXY": "127.0.0.1,localhost,::1",
    }


def _sandbox() -> list[str]:
    bwrap = shutil.which("bwrap", path="/usr/bin:/bin")
    if not bwrap or not sys.platform.startswith("linux"):
        raise _ready_problem()
    args = [
        bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
        "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev",
        "--tmpfs", "/tmp", "--tmpfs", "/studio",
    ]
    for source in ("/bin", "/lib", "/lib64", "/sbin"):
        if os.path.islink(source):
            args += ["--symlink", os.readlink(source), source]
        elif os.path.isdir(source):
            args += ["--ro-bind", source, source]
    for source in ("/etc/fonts", "/etc/ld.so.cache", "/etc/vulkan", "/etc/OpenCL/vendors", "/sys"):
        if os.path.exists(source):
            args += ["--ro-bind", source, source]
    for raw in sorted(set([sys.prefix, sys.base_prefix])):
        path = Path(raw).absolute()
        if path == Path("/") or path == ROOT or path in ROOT.parents and not path.is_relative_to("/usr"):
            raise _ready_problem()
        if not path.is_relative_to("/usr"):
            args += ["--ro-bind", str(path), str(path)]
    for node in ("/dev/dri", "/dev/nvidiactl", "/dev/nvidia0", "/dev/nvidia1", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"):
        if os.path.exists(node):
            args += ["--dev-bind", node, node]
    return args


def _namespace_ready() -> bool:
    global _probe
    with _probe_lock:
        now = time.monotonic()
        if _probe and now - _probe[0] < 30:
            return _probe[1]
        try:
            check = (
                "import pathlib,socket; "
                "assert {name for _,name in socket.if_nameindex()} == {'lo'}; "
                "assert not pathlib.Path('/etc/passwd').exists()"
            )
            okay = subprocess.run(
                [*_sandbox(), "--chdir", "/studio", "--", sys.executable, "-I", "-c", check], env=_env(),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=4, check=False,
            ).returncode == 0
        except (Problem, OSError, subprocess.TimeoutExpired):
            okay = False
        _probe = (now, okay)
        return okay


def readiness() -> dict:
    if os.environ.get(FLAG) != "1":
        return {"ready": False, "reason": "disabled"}
    if not _namespace_ready():
        return {"ready": False, "reason": "private_namespace_unavailable"}
    try:
        from ai import catalog, router, runtimes
        import importlib.util

        llm = any((entry := catalog.get(name)) and catalog.is_installed(entry) for name in router.PREFERENCE["autoedit"])
        speech = catalog.get("whisper-large-v3-turbo")
        ffmpeg = shutil.which("ffmpeg") or next((ROOT / "engines" / "ffmpeg").glob("*/bin/ffmpeg"), None)
        if (llm and speech and catalog.is_installed(speech) and runtimes.llama_server_bin() and ffmpeg
                and importlib.util.find_spec("faster_whisper") and importlib.util.find_spec("cv2")):
            return {"ready": True}
    except (ImportError, OSError, ValueError):
        pass
    return {"ready": False, "reason": "local_models_or_tools_missing"}


def _options(raw) -> dict:
    from .mobile_controls import validate_options

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise Problem(422, "Invalid mobile Auto Edit options")
    raw = dict(raw)
    captions = raw.pop("captions", True)
    enhance = raw.pop("enhance", None)
    if type(captions) is not bool or (enhance is not None and type(enhance) is not bool):
        raise Problem(422, "Invalid mobile Auto Edit options")
    if enhance is not None and "quality" not in raw:
        raw["quality"] = "high" if enhance else "standard"
    if raw.get("language") == "auto":
        raw["language"] = "fa"
        raw["language_auto"] = True
    try:
        return {"desktop": validate_options(raw), "captions": captions}
    except (TypeError, ValueError):
        raise Problem(422, "Invalid mobile Auto Edit options") from None


def _command(work: Path, source: Path) -> list[str]:
    args = _sandbox()
    args += ["--ro-bind", str(ROOT / "backend"), "/studio/backend",
             "--dir", "/studio/fonts", "--dir", "/studio/presets"]
    for rel in ("presets/default_presets.json", *(f"fonts/{name}" for name in _FONTS)):
        src = ROOT / rel
        if src.is_file() and src.resolve() == src:
            args += ["--ro-bind", str(src), "/studio/" + rel]
    engines = ROOT / "engines"
    if engines.is_dir() and not engines.is_symlink():
        args += ["--ro-bind", str(engines), "/studio/engines"]
    # Do not mount app settings, owner caches, outputs, uploads, HF registry,
    # or other files in the project/model roots.
    builtins = ROOT / "models" / "ai"
    if builtins.is_dir() and builtins.resolve() == builtins:
        for model in sorted(builtins.iterdir()):
            if (model.is_dir() and not model.is_symlink()
                    and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", model.name) and not model.name.startswith("_")):
                args += ["--ro-bind", str(model), "/studio/models/ai/" + model.name]
    return [*args, "--bind", str(work), "/studio/work",
            "--symlink", "/studio/work/cache", "/studio/cache",
            "--symlink", "/studio/work/output", "/studio/output",
            "--symlink", "/studio/work/memory", "/studio/memory",
            "--ro-bind", str(source), "/studio/input" + source.suffix,
            "--chdir", "/studio", "--", sys.executable, "/studio/backend/auto/mobile_runner.py", source.suffix]


def _clamp(value, upper: float = 100) -> float:
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        return 0
    return float(min(upper, max(0, value)))


def _installed(work: Path) -> bool:
    try:
        _regular(work / "result.mp4", MAX_RESULT)
        with (work / "result.mp4").open("rb") as stream:
            return stream.read(12)[4:8] == b"ftyp"
    except (OSError, RuntimeError, ValueError):
        return False


def _status(job_id: str, work: Path) -> dict:
    try:
        meta = _read(work / "adapter.json")
    except (OSError, ValueError, RuntimeError):
        raise _not_found() from None
    status = meta.get("status")
    if status not in _STATUS:
        raise _not_found()
    stage, progress = status, 100 if status == "done" else 0
    if status in {"queued", "running"}:
        if _active is None or _active[0] != job_id:
            status, stage = "error", "error"
        else:
            try:
                pipeline = _read(work / "cache" / "auto" / job_id / "job.json", 2 * 1024**2)
                raw_stage = pipeline.get("stage")
                if raw_stage in _STAGES:
                    stage = raw_stage
                    progress = _clamp(pipeline.get("percent"), 99)
            except (OSError, TypeError, ValueError, RuntimeError):
                pass
    done = status in {"done", "error", "cancelled"}
    export = status == "done" and _installed(work)
    return {"job_id": job_id, "status": status, "stage": stage, "percent": progress, "done": done,
            "can_retry": status in {"error", "cancelled"}, "can_review": export, "can_export": export}


def _used(path: Path) -> int:
    total = 0
    for base, _, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += (Path(base) / name).lstat().st_size
            except FileNotFoundError:
                continue
    return total


def _public_review(job_id: str, path: Path) -> dict:
    # Treat file output from the child as data; do not reflect any model payload
    # apart from the bounded typed review projection.
    from .mobile_runner import sanitize_review

    return sanitize_review(job_id, _read(path, 30 * 1024))


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=4)


def _run(job_id: str, path: Path, source: Path, meta: dict, cancel: threading.Event) -> None:
    global _active
    proc = None
    work = path / "work"
    final = "error"
    started = time.monotonic()
    last_budget = started
    try:
        if cancel.is_set():
            final = "cancelled"
            return
        _write(path / "adapter.json", {**meta, "status": "running"})
        proc = subprocess.Popen(
            _command(work, source), env=_env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        while not cancel.wait(0.35):
            if proc.poll() is not None:
                if proc.returncode == 0 and _installed(work) and _used(work) <= JOB_BYTES:
                    _write(path / "review.json", _public_review(job_id, work / "review.json"))
                    (work / "result.mp4").replace(path / "result.mp4")
                    final = "done"
                break
            now = time.monotonic()
            if now - started > JOB_TIMEOUT:
                break
            if now - last_budget >= 2:
                last_budget = now
                if _used(work) > JOB_BYTES:
                    break
        if cancel.is_set() and final != "done":
            final = "cancelled"
    except (OSError, RuntimeError, ValueError):
        pass
    finally:
        try:
            if proc is not None:
                _stop(proc)
        finally:
            # No owner state is read or written. Retain only bounded same-job
            # work for explicit retry; successful renders retain projection+MP4.
            try:
                if final == "done" or (work.exists() and _used(work) > JOB_BYTES):
                    shutil.rmtree(work, ignore_errors=True)
            except OSError:
                pass
            with _lock:
                try:
                    _write(path / "adapter.json", {**meta, "status": final})
                finally:
                    _active = None
                    jobs._run_lock.release()


def _submit(job_id: str, path: Path, uploads: Path, clip: str, options: dict) -> dict:
    global _active
    source = _source(uploads, clip)
    parent = _directory(path.parent)
    try:
        if (sum(1 for entry in parent.iterdir() if _ID.fullmatch(entry.name)) > MAX_JOBS
                or shutil.disk_usage(parent).free < JOB_BYTES
                or _used(parent) > SPACE_BYTES - JOB_BYTES):
            raise Problem(429, "Mobile Auto Edit workspace capacity reached")
    except OSError:
        raise _ready_problem() from None
    if not readiness()["ready"]:
        raise _ready_problem()
    try:
        identity_stat = source.stat(follow_symlinks=False)
    except OSError:
        raise Problem(422, "A paired mobile upload is required") from None
    if not stat.S_ISREG(identity_stat.st_mode):
        raise Problem(422, "A paired mobile upload is required")
    identity = [identity_stat.st_dev, identity_stat.st_ino, identity_stat.st_size, identity_stat.st_mtime_ns]
    cancel = threading.Event()
    work = path / "work"
    if _active is not None or not jobs._run_lock.acquire(blocking=False):
        raise Problem(429, "An Auto Edit job is already running")
    meta = {"job_id": job_id, "clip_id": clip, "options": options, "identity": identity}
    try:
        work.mkdir(mode=0o700, exist_ok=True)
        _directory(work)
        for name in ("cache", "output", "memory", "home"):
            folder = work / name
            folder.mkdir(mode=0o700, exist_ok=True)
            _directory(folder)
        for target in (work / "result.mp4", work / "review.json"):
            target.unlink(missing_ok=True)
        _write(work / "request.json", meta)
        _write(path / "adapter.json", {**meta, "status": "queued"})
        _active = (job_id, cancel)
        threading.Thread(target=_run, args=(job_id, path, source, meta, cancel),
                         name="mobile-auto-edit", daemon=True).start()
    except (OSError, ValueError, RuntimeError, Problem):
        _active = None
        jobs._run_lock.release()
        raise _ready_problem() from None
    return {"job_id": job_id, "status": "queued", "stage": "queued", "percent": 0, "done": False,
            "can_retry": False, "can_review": False, "can_export": False}


def dispatch(action: str, body: dict) -> dict:
    if action == "options" and body == {}:
        from .mobile_controls import schema
        return schema()
    if action == "prepare":
        if not body.keys() <= {"options"}:
            raise Problem(422, "Invalid mobile Auto Edit request")
        if "options" in body:
            _options(body["options"])
        return readiness()
    if os.environ.get(FLAG) != "1":
        raise _ready_problem()
    if action not in {"start", "status", "cancel", "retry", "review", "export"}:
        raise _not_found()
    required = {"job_id", "clip_id"} if action == "start" else {"job_id"}
    allowed = required | ({"options"} if action == "start" else set())
    if not required <= body.keys() <= allowed:
        raise Problem(422, "Invalid mobile Auto Edit request")
    job_id = body["job_id"]
    path, uploads = _paths(job_id)
    with _lock:
        if action == "start":
            if (path / "adapter.json").exists():
                raise Problem(409, "This mobile Auto Edit job has already started")
            return _submit(job_id, path, uploads, body["clip_id"], _options(body.get("options")))
        status = _status(job_id, path)
        if action == "status":
            return status
        if action == "cancel":
            if _active is not None and _active[0] == job_id and not status["done"]:
                _active[1].set()
            return status
        if action == "retry":
            if not status["can_retry"]:
                raise Problem(409, "This mobile Auto Edit job cannot be retried")
            saved = _read(path / "adapter.json")
            source = _source(uploads, saved["clip_id"]).stat()
            if saved.get("identity") != [source.st_dev, source.st_ino, source.st_size, source.st_mtime_ns]:
                raise Problem(409, "The original mobile upload is no longer available")
            return _submit(job_id, path, uploads, saved["clip_id"], saved["options"])
        if not status["can_export"]:
            raise Problem(409, "The mobile edit is not ready")
        if action == "review":
            return _public_review(job_id, path / "review.json")
        return {"job_id": job_id, "ready": True, "size_bytes": _regular(path / "result.mp4", MAX_RESULT)}


@atexit.register
def _cancel_at_exit() -> None:
    if _active is not None:
        _active[1].set()
