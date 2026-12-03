#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
api.py — FastAPI production backend for the Video Editor & Subtitle Studio.
Provides REST APIs for video upload/loading, quality analysis, smart enhancement,
compression, CUDA transcription, caption CRUD, 180+ presets, and NVENC rendering.
Also includes WebSocket event streaming for real-time progress.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import queue
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    BackgroundTasks, FastAPI, File, Form, HTTPException, Request,
    UploadFile, WebSocket, WebSocketDisconnect
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

log = logging.getLogger("videostudio.api")

from ass_engine import AssEngine, burn_subtitles_nvenc
from compressor import compress_video, get_available_encoders
from emoji_engine import EMOJI_CATEGORIES, annotate_words_with_emojis
from audio_restorer import ai_denoise_available, build_audio_filters, restore_audio_preview
import analyzer
import compose
import drafts as drafts_api
import memory_api
import effects as effects_catalog
import music_library
import sharing
from editor import export_edit, opening, output_suffix, picture_lead, probe_media
from enhancer import enhance_video, generate_ab_comparison_frame
from preset_manager import PresetManager
from quality_detector import VideoQualityDetector
from text_normalizer import ai_status, auto_normalize_captions, normalize_captions
from transcriber import VideoTranscriber, extract_waveform_peaks
from ai import api as ai_api, providers_api as ai_providers_api, transcribe as ai_transcribe
from auto import api as auto_api
from manual import api as manual_api
from kids import api as kids_api
from companion import api as companion_api
from agent import api as agent_api

# Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUT_DIR = PROJECT_ROOT / "output"
CACHE_DIR = PROJECT_ROOT / "cache"
FONTS_DIR = PROJECT_ROOT / "fonts"
DRAFTS_DIR = PROJECT_ROOT / "drafts"

for d in (UPLOADS_DIR, OUTPUT_DIR, CACHE_DIR, FONTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Video-Editor AI Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Outermost: decides whether another device on the Wi-Fi may use the studio.
app.add_middleware(sharing.LanGate)

# In-memory progress tracking and WebSocket manager
active_websockets: Dict[str, List[WebSocket]] = {}
task_progress: Dict[str, Dict[str, Any]] = {}
task_timestamps: Dict[str, float] = {}
preset_mgr = PresetManager()
_loop: Optional[asyncio.AbstractEventLoop] = None
_loop_lock = threading.Lock()

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _safe_task_id(task_id: Optional[str], prefix: str = "task") -> str:
    """Validate task_id format strictly to prevent path traversal or malformed identifiers."""
    if task_id and isinstance(task_id, str) and _TASK_ID_RE.match(task_id):
        return task_id
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _prune_stale_tasks():
    """Remove task progress records older than 30 minutes to prevent memory leaks."""
    now = time.time()
    stale = [tid for tid, ts in task_timestamps.items() if now - ts > 1800]
    for tid in stale:
        task_progress.pop(tid, None)
        task_timestamps.pop(tid, None)
        active_websockets.pop(tid, None)


# Preview/scratch artifacts pile up in cache/ forever otherwise. Only the
# throwaway A/B images, audio-preview clips and one-off export ASS files are
# swept — transcription audio caches ("*_audio.wav") are kept so re-transcribes
# stay fast.
_CACHE_ARTIFACT_GLOBS = ("ab_preview_*.jpg", "audio_preview_*.wav", "export_*.ass", "fxpreview_*.jpg")
_CACHE_ARTIFACT_TTL = 6 * 3600  # seconds


def _prune_cache_artifacts(ttl: float = _CACHE_ARTIFACT_TTL) -> None:
    now = time.time()
    for pattern in _CACHE_ARTIFACT_GLOBS:
        for f in CACHE_DIR.glob(pattern):
            try:
                if now - f.stat().st_mtime > ttl:
                    f.unlink(missing_ok=True)
            except OSError:
                pass


class ConnectionManager:
    async def connect(self, task_id: str, websocket: WebSocket):
        _prune_stale_tasks()
        await websocket.accept()
        if task_id not in active_websockets:
            active_websockets[task_id] = []
        active_websockets[task_id].append(websocket)
        # Send existing progress if any
        if task_id in task_progress:
            await websocket.send_text(json.dumps(task_progress[task_id]))

    def disconnect(self, task_id: str, websocket: WebSocket):
        if task_id in active_websockets:
            if websocket in active_websockets[task_id]:
                active_websockets[task_id].remove(websocket)
            if not active_websockets[task_id]:
                del active_websockets[task_id]

    async def broadcast_progress(self, task_id: str, data: Dict[str, Any]):
        data["task_id"] = task_id
        task_progress[task_id] = data
        task_timestamps[task_id] = time.time()
        if task_id in active_websockets:
            msg = json.dumps(data)
            dead = []
            for ws in list(active_websockets[task_id]):
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            for d in dead:
                self.disconnect(task_id, d)


ws_manager = ConnectionManager()


# Behind the Rust front door (rust/) the page's progress websocket is answered by Rust, so every progress message is also
# sent there: VIDEOSTUDIO_FRONT is its loopback address, VIDEOSTUDIO_INTERNAL_KEY the key it gave this process. One
# thread sends them in order from a queue, so a task never waits on the network; if the queue is full a message is
# dropped (the next one carries the newer state anyway).
_FRONT = os.environ.get("VIDEOSTUDIO_FRONT", "").rstrip("/")
_FRONT_KEY = os.environ.get("VIDEOSTUDIO_INTERNAL_KEY", "")
_front_queue: "queue.Queue[tuple[str, str]]" = queue.Queue(maxsize=10000)


def _send_progress_to_front() -> None:
    import httpx

    with httpx.Client(timeout=5, trust_env=False) as client:
        while True:
            task_id, payload = _front_queue.get()
            try:
                client.post(f"{_FRONT}/internal/progress/{task_id}", content=payload,
                            headers={"x-videostudio-key": _FRONT_KEY, "content-type": "application/json"})
            except Exception:  # noqa: BLE001 - the front door restarting must not break a task
                pass


if _FRONT and _FRONT_KEY:
    threading.Thread(target=_send_progress_to_front, daemon=True, name="progress-to-front").start()

# When the Rust server runs this backend as its helper (worker.py), progress goes back to it over the worker's pipe
# instead: worker.py sets this to its frame writer.
_progress_sink: Optional[Any] = None


def set_progress_sink(sink) -> None:
    """worker.py: send every progress message through `sink(task_id, data)` (the pipe to the Rust server)."""
    global _progress_sink
    _progress_sink = sink


def sync_broadcast(task_id: str, data: Dict[str, Any]):
    """Sync wrapper to schedule WebSocket broadcast on the server event loop."""
    task_progress[task_id] = {**data, "task_id": task_id}
    task_timestamps[task_id] = time.time()
    if _progress_sink is not None:
        try:
            _progress_sink(task_id, data)
        except Exception:  # noqa: BLE001 - the server going away must not break a task
            pass
        return
    if _FRONT and _FRONT_KEY:
        try:
            _front_queue.put_nowait((task_id, json.dumps(data, default=str)))
        except queue.Full:
            pass
    loop = _loop
    if loop is None or not loop.is_running():
        return
    try:
        asyncio.run_coroutine_threadsafe(ws_manager.broadcast_progress(task_id, data), loop)
    except Exception:
        pass


@app.on_event("startup")
def _seed_ai_settings() -> None:
    """Import a hosted subtitle LLM set through SUBTITLE_LLM_URL as a visible provider (first run only; nothing without it)."""
    if os.environ.get("VS_NO_SEED") == "1":
        return
    import text_normalizer as tn
    from ai import store as ai_store
    ai_store.seed_legacy(
        "Hosted subtitle model (earlier setup)",
        os.environ.get("SUBTITLE_LLM_URL") or "",
        tn._configured_api_key(),
        os.environ.get("SUBTITLE_LLM_MODEL") or "",
    )


@app.on_event("startup")
async def _capture_loop() -> None:
    global _loop
    with _loop_lock:
        _loop = asyncio.get_running_loop()
    # Sweep stale preview/scratch files left over from previous sessions.
    try:
        _prune_cache_artifacts()
    except Exception:
        pass


@app.on_event("startup")
def _reap_stale_engines() -> None:
    """Free the VRAM held by engines an earlier run of the studio left behind.

    llama-server and ace-server are started in their own session so they outlive
    a crash and can be reused, but a studio that was closed or killed takes its
    children with it only if it was lucky. The ones that survive keep their share
    of an 8 GB card forever, and the model this run wants to load no longer
    fits. Nothing still owned by a live studio is stopped.
    """
    try:
        from ai import runtimes
        for line in runtimes.reap_orphans():
            log.warning("stopped a leftover engine — %s", line)
    except Exception as exc:
        log.warning("could not sweep leftover engines: %s", exc)


# ─────────────────────────────────────────────────────────────
# Range Request Video Streaming & File ACL
# ─────────────────────────────────────────────────────────────
ALLOWED_MEDIA_EXTENSIONS = frozenset({
    ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".ts",
    ".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a", ".opus",
    ".png", ".jpg", ".jpeg", ".webp", ".gif",
})


def _is_within_allowed_roots(path: Path) -> bool:
    """Check if path is inside permitted roots without requiring the file to exist yet."""
    try:
        resolved = path.resolve()
    except Exception:
        return False
    # Deny hidden files/paths to avoid leaking dotfiles or ssh keys
    if any(part.startswith(".") and part not in (".", "..") for part in resolved.parts):
        return False

    allowed_roots = [UPLOADS_DIR.resolve(), OUTPUT_DIR.resolve(), CACHE_DIR.resolve()]
    for root in allowed_roots:
        if resolved == root or root in resolved.parents:
            return True
    # Family members on the Wi-Fi only see the studio's own folders, never
    # the rest of the owner's home directory.
    if sharing.is_guest():
        return False
    home = Path.home().resolve()
    return home == resolved or home in resolved.parents


def _is_allowed_media(path: Path) -> bool:
    """Only stream media files within uploads, output, cache, or the user's home directory."""
    if not _is_within_allowed_roots(path):
        return False
    try:
        resolved = path.resolve()
    except Exception:
        return False
    if not resolved.is_file():
        return False
    if resolved.suffix.lower() not in ALLOWED_MEDIA_EXTENSIONS:
        return False
    return True


def resolve_media_path(path_str: str) -> Path:
    """Resolve, validate existence, and enforce media ACL."""
    if not path_str or not isinstance(path_str, str):
        raise HTTPException(status_code=400, detail="Invalid media path parameter")
    try:
        p = Path(path_str).expanduser().resolve()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Malformed path: {exc}")
    if not _is_within_allowed_roots(p):
        raise HTTPException(status_code=403, detail="Access denied: path is outside allowed media directories")
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"Media file not found: {p.name}")
    if p.suffix.lower() not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(status_code=403, detail="Access denied: file extension not allowed")
    return p


@app.get("/health")
@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "videostudio-ai"}


@app.get("/api/system/encoders")
def system_encoders():
    """The encoder each codec family will really use on this machine (hwenc.py), for the compression menu.

    {"gpu": "NVIDIA GeForce RTX 4060" | null, "families": {"h264": {"encoder": "h264_nvenc", "hardware": true}, ...}}
    A family whose encoders are all missing reports the H.264 fallback the compressor would use instead."""
    import hwenc

    families = {}
    for family in hwenc.FAMILIES:
        name = hwenc.pick(family)
        families[family] = {"encoder": name, "hardware": hwenc.is_hardware(name), "fallback": name not in hwenc.FAMILIES[family]}
    return {"gpu": hwenc.gpu_name(), "families": families}


# ─────────────────────────────────────────────────────────────
# Preview proxies: why a cut-up video stutters in the editor
# ─────────────────────────────────────────────────────────────
# A phone video usually has one full picture (keyframe) every 2 to 8 seconds. After a cut the player has to jump into the middle of
# such a stretch, and the browser must decode everything from the last keyframe up to that frame first: 0.3 to 1 s of frozen picture at
# every cut. A small copy with a keyframe every 8 frames makes those jumps instant. It is only for the preview: exports always read the
# original file.
PROXY_DIR = CACHE_DIR / "proxies"
_proxy_state: Dict[str, str] = {}
_proxy_lock = threading.Lock()


def _keyframe_gap(path: Path) -> float:
    """Average seconds between keyframes of the first video stream (large when the file has very few)."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=flags", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=60).stdout
        keys = sum(1 for line in out.splitlines() if "K" in line)
        from quality_detector import probe_metadata
        return float(probe_metadata(path).duration) / max(1, keys)
    except Exception:
        return 99.0


# The codecs and pixel formats the preview element can show as they are. A phone that records HEVC, a camera that records
# ProRes or a 10-bit file imports and exports fine but the browser paints nothing, so a proxy is made even when the file
# seeks fast. H.264 8-bit is the common case and is played from the original.
PREVIEW_CODECS = {"h264", "vp8", "vp9", "av1"}
PREVIEW_PIX = {"yuv420p", "yuvj420p"}
_preview_fast: Dict[str, bool] = {}


def _preview_needs_copy(path: Path, key: str) -> bool:
    """True when the preview should use a small H.264 copy instead of the file itself.

    Two reasons: the file has few keyframes, so every jump after a cut waits for a decode; or its codec is one the
    browser cannot decode at all. The answer is remembered per file (key includes size and modification time).
    """
    if key in _preview_fast:
        return _preview_fast[key]
    needs = _keyframe_gap(path) > 1.0
    if not needs:
        try:
            from quality_detector import probe_metadata
            meta = probe_metadata(path)
            codec = (getattr(meta, "vcodec", "") or "").lower()
            pix = (getattr(meta, "pix_fmt", "") or "").lower()
            needs = codec not in PREVIEW_CODECS or pix not in PREVIEW_PIX
        except Exception:
            needs = False      # a probe that fails here says nothing about the browser: keep the original
    _preview_fast[key] = needs
    return needs


def _proxy_key(path: Path) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:16]


class ProxyRequest(BaseModel):
    path: str


@app.post("/api/media/proxy")
def media_proxy(req: ProxyRequest):
    """Make (once) a small, seek-friendly copy of a video for the preview. Returns `{state}`: `native` (the file already seeks fast),
    `building` (ask again in a moment), `ready` (+ `url` to stream) or `failed`."""
    src = resolve_media_path(req.path)
    if src.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm", ".m4v"):
        return {"state": "native"}
    key = _proxy_key(src)
    out = PROXY_DIR / f"{key}.mp4"
    if out.is_file():
        return {"state": "ready", "path": str(out), "url": f"/api/media/stream?path={_quote(str(out))}"}
    with _proxy_lock:
        state = _proxy_state.get(key)
        if state in ("building", "failed", "native"):
            return {"state": state}
        _proxy_state[key] = "building"

    def work() -> None:
        try:
            if not _preview_needs_copy(src, key):
                _proxy_state[key] = "native"
                return
            PROXY_DIR.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part.mp4")
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
                   "-vf", "scale='if(gt(iw,ih),960,-2)':'if(gt(iw,ih),-2,960)'", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "27", "-g", "8", "-keyint_min", "8",
                   "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if proc.returncode != 0 or not tmp.is_file():
                raise RuntimeError(proc.stderr[-300:])
            tmp.replace(out)
            _proxy_state.pop(key, None)
        except Exception as exc:
            logging.getLogger("videostudio.proxy").warning("proxy of %s failed: %s", src.name, exc)
            _proxy_state[key] = "failed"

    threading.Thread(target=work, daemon=True, name=f"proxy-{key}").start()
    return {"state": "building"}


@app.get("/api/media/filmstrip")
def media_filmstrip(path: str, count: int = 24, height: int = 56):
    """One wide JPEG of `count` evenly spaced frames, left to right, for the timeline's video lane. Cached per file."""
    fpath = resolve_media_path(path)
    count = max(4, min(60, int(count)))
    height = max(24, min(160, int(height)))
    out_dir = CACHE_DIR / "filmstrips"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{fpath.stem}_{int(fpath.stat().st_mtime)}_{count}x{height}.jpg"
    if not out.is_file():
        from editor import probe_media
        seconds = max(0.5, probe_media(fpath).get("duration") or 0.5)
        tmp = out.with_suffix(".part.jpg")
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(fpath), "-an", "-vf", f"fps={count / seconds:.5f},scale=-2:{height},tile={count}x1", "-frames:v", "1", "-q:v", "5", str(tmp)],
            capture_output=True, timeout=300)
        if proc.returncode != 0 or not tmp.is_file():
            raise HTTPException(status_code=422, detail="Could not read frames from this video")
        tmp.replace(out)
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.api_route("/api/media/stream", methods=["GET", "HEAD"])
def stream_media(path: str):
    """Stream video with native HTTP 206 range support for instant video scrubbing."""
    fpath = resolve_media_path(path)

    import mimetypes
    mime, _ = mimetypes.guess_type(str(fpath))
    return FileResponse(fpath, media_type=mime or "video/mp4")


# ─────────────────────────────────────────────────────────────
# Upload and File Management
# ─────────────────────────────────────────────────────────────
@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video or image file in chunks with size limit."""
    ext = Path(file.filename or "video.mp4").suffix.lower()
    kind = (file.content_type or "").lower()
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
    video_exts = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
    audio_exts = {".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a", ".opus", ".webm"}
    if ext in image_exts or kind.startswith("image/"):
        if ext not in image_exts:
            ext = ".png"
        unique_name = f"image_{uuid.uuid4().hex[:8]}{ext}"
    elif kind.startswith("audio/") or (ext in audio_exts and ext not in video_exts):
        # Music files and voice-over recordings (browsers record audio/webm).
        if ext not in audio_exts:
            ext = ".webm" if "webm" in kind else ".ogg" if "ogg" in kind else ".mp3"
        unique_name = f"audio_{uuid.uuid4().hex[:8]}{ext}"
    elif ext in video_exts:
        unique_name = f"video_{uuid.uuid4().hex[:8]}{ext}"
    else:
        raise HTTPException(status_code=400, detail="Upload a supported video, image or audio format")
    dest = UPLOADS_DIR / unique_name

    MAX_BYTES = 10 * 1024 * 1024 * 1024  # 10 GB limit
    total_bytes = 0
    try:
        try:
            with open(dest, "wb") as buffer:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_BYTES:
                        raise HTTPException(status_code=413, detail="File size exceeds maximum allowed limit (10 GB)")
                    buffer.write(chunk)
        except Exception:
            # Never keep a half-written upload behind on a failed/aborted transfer.
            dest.unlink(missing_ok=True)
            raise
    finally:
        await file.close()

    return {
        "status": "success",
        "file_path": str(dest),
        "file_name": dest.name,
        "size_bytes": dest.stat().st_size
    }


class LocalLoadRequest(BaseModel):
    path: str


@app.post("/api/load-local")
def load_local_video(req: LocalLoadRequest):
    """Load an existing local video path without uploading."""
    p = resolve_media_path(req.path)

    return {
        "status": "success",
        "file_path": str(p),
        "file_name": p.name,
        "size_bytes": p.stat().st_size
    }


# ─────────────────────────────────────────────────────────────
# Quality Analysis & Preview
# ─────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    video_path: str


@app.post("/api/quality/analyze")
def analyze_video_quality(req: AnalyzeRequest):
    p = resolve_media_path(req.video_path)

    try:
        detector = VideoQualityDetector(p)
        report = detector.analyze()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Quality analysis failed: {exc}")

    from dataclasses import asdict
    return asdict(report)


class ComparisonPreviewRequest(BaseModel):
    video_path: str
    config: Dict[str, Any]
    timestamp_sec: float = 3.0


@app.post("/api/quality/preview")
def preview_enhancement(req: ComparisonPreviewRequest):
    p = resolve_media_path(req.video_path)
    _prune_cache_artifacts()

    out_img = CACHE_DIR / f"ab_preview_{uuid.uuid4().hex[:6]}.jpg"
    try:
        generate_ab_comparison_frame(p, out_img, req.config, max(0.0, float(req.timestamp_sec)))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to generate A/B preview: {exc}")

    return {
        "preview_url": f"/api/cache/{out_img.name}",
        "preview_path": str(out_img)
    }


# ─────────────────────────────────────────────────────────────
# Enhancement & Compression Runners
# ─────────────────────────────────────────────────────────────
class EditExportRequest(BaseModel):
    video_path: str
    trim_start: float = 0.0
    trim_end: float = 0.0
    volume: float = 1.0
    mute: bool = False
    fade_in: float = 0.0
    fade_out: float = 0.0
    speed: float = 1.0
    cuts: List[List[float]] = []
    crop: Optional[Dict[str, float]] = None
    rotate: int = 0
    hflip: bool = False
    vflip: bool = False
    filters: Optional[Dict[str, float]] = None
    overlays: List[Dict[str, Any]] = []
    texts: List[Dict[str, Any]] = []
    # Creative extras (see editor.py / effects.py for the meaning of each).
    look: Optional[str] = None
    look_strength: float = 1.0
    adjust: Optional[Dict[str, float]] = None
    effects: Optional[Dict[str, float]] = None
    custom_fx: List[Dict[str, Any]] = []
    stabilize: bool = False
    canvas: Optional[Dict[str, Any]] = None
    transition: Optional[str] = None
    vfade_in: float = 0.0
    vfade_out: float = 0.0
    playback: str = "normal"
    freezes: List[Dict[str, float]] = []
    zooms: List[Dict[str, Any]] = []        # {start, end, amount} plus optional ramp_in, ramp_out, fx, fy and notes (kind, why)
    fx_ranges: List[Dict[str, Any]] = []
    # The main video track in timeline seconds (see compose.py). Empty means `video_path` is the whole track.
    clips: List[Dict[str, Any]] = []
    audio_fx: Optional[Dict[str, Any]] = None
    tracks: List[Dict[str, Any]] = []
    output: Optional[Dict[str, Any]] = None
    # Optional: burn captions in the same pass ({"captions": [...], "preset": {...}}, source seconds).
    subtitles: Optional[Dict[str, Any]] = None
    task_id: Optional[str] = None


def _checked_path(raw: Any, what: str) -> str:
    try:
        return str(resolve_media_path(str(raw or "")))
    except HTTPException as exc:
        raise HTTPException(status_code=422, detail=f"Invalid {what} path '{raw}': {exc.detail}")


@app.post("/api/edit/export")
def export_timeline_edit(req: EditExportRequest, background_tasks: BackgroundTasks):
    video_path = resolve_media_path(req.video_path)
    from quality_detector import probe_metadata
    try:
        meta = probe_metadata(video_path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot probe video: {exc}")
    clips = [{**c, "path": _checked_path(c.get("path"), "clip")} for c in req.clips]
    compose_first = bool(clips) and not compose.is_plain(clips)
    source_duration = meta.duration
    if clips and not compose_first:
        # One untouched clip: the file itself is the track, only its end may be trimmed.
        video_path = Path(clips[0]["path"])
        source_duration = meta.duration if video_path.samefile(resolve_media_path(req.video_path)) else probe_metadata(video_path).duration

    task_id = _safe_task_id(req.task_id, "task_edit")
    overlays = []
    tracks = []
    for item in req.overlays:
        layer = {**item, "path": _checked_path(item.get("path"), "layer")}
        overlays.append(layer)
        # A video layer's own sound joins the mix like any other track.
        if layer.get("kind") == "video" and float(layer.get("volume") or 0) > 0.001:
            tracks.append({
                "path": layer["path"], "start": layer.get("start", 0), "trim_in": layer.get("trim_in", 0),
                "duration": max(0.05, float(layer.get("end", 0)) - float(layer.get("start", 0))),
                "volume": layer.get("volume", 1.0),
            })
    for item in req.tracks:
        tracks.append({**item, "path": _checked_path(item.get("path"), "audio track")})

    edit = {
        "trim_start": req.trim_start,
        "trim_end": req.trim_end,
        "volume": 0.0 if req.mute else req.volume,
        "fade_in": req.fade_in,
        "fade_out": req.fade_out,
        "speed": req.speed,
        "cuts": req.cuts,
        "crop": req.crop,
        "rotate": req.rotate,
        "hflip": req.hflip,
        "vflip": req.vflip,
        "filters": req.filters,
        "texts": req.texts,
        "look": req.look,
        "look_strength": req.look_strength,
        "adjust": req.adjust,
        "effects": req.effects,
        "custom_fx": req.custom_fx,
        "stabilize": req.stabilize,
        "canvas": req.canvas,
        "transition": req.transition,
        "vfade_in": req.vfade_in,
        "vfade_out": req.vfade_out,
        "playback": req.playback,
        "freezes": req.freezes,
        "zooms": req.zooms,
        "fx_ranges": req.fx_ranges,
        "audio_fx": req.audio_fx,
        "output": req.output,
        "subtitles": req.subtitles,
    }
    if clips and not compose_first:
        end = float(clips[0].get("src_out") or 0)
        if 0 < end < source_duration - 0.05:
            edit["trim_end"] = min(edit["trim_end"], end) if edit["trim_end"] > 0 else end
    out_path = OUTPUT_DIR / f"{video_path.stem}_edit{output_suffix(edit)}"

    def run_worker():
        main = video_path
        try:
            length = source_duration
            if compose_first:
                main = CACHE_DIR / "compose" / f"{task_id}_main.mkv"
                length = compose.compose_main(clips, main, progress=lambda data: sync_broadcast(task_id, {**data, "percent": data.get("percent", 0) * 0.4}))
            export_edit(
                main,
                out_path,
                edit,
                overlays,
                length,
                progress_callback=lambda data: sync_broadcast(task_id, {**data, "percent": 40 + data.get("percent", 0) * 0.6} if compose_first else data),
                tracks=tracks,
            )
            sync_broadcast(task_id, {
                "stage": "completed",
                "percent": 100.0,
                "done": True,
                "output_path": str(out_path),
                "output_name": out_path.name,
                "size_bytes": out_path.stat().st_size,
            })
        except Exception as exc:
            sync_broadcast(task_id, {"stage": "error", "error": str(exc), "done": True})
        finally:
            if compose_first:
                main.unlink(missing_ok=True)

    background_tasks.add_task(run_worker)
    return {"task_id": task_id, "output_path": str(out_path)}


class EnhanceRequest(BaseModel):
    video_path: str
    config: Dict[str, Any]
    task_id: Optional[str] = None
    # Names the result: `<video>_<label>.mp4`. Sound-only and picture-only runs from the Studio use their own labels.
    label: str = "enhanced"


@app.post("/api/quality/enhance")
def trigger_enhancement(req: EnhanceRequest, background_tasks: BackgroundTasks):
    video_path = resolve_media_path(req.video_path)
    task_id = _safe_task_id(req.task_id, "task_enh")
    label = req.label if req.label in ("enhanced", "denoised", "sharpened") else "enhanced"
    out_name = f"{video_path.stem}_{label}.mp4"
    out_path = OUTPUT_DIR / out_name

    def run_worker():
        try:
            from quality_detector import probe_metadata
            meta = probe_metadata(video_path)

            def cb(data):
                sync_broadcast(task_id, data)

            enhance_video(
                video_path,
                out_path,
                req.config,
                total_duration=meta.duration,
                audio_channels=meta.audio_channels or 2,
                progress_callback=cb,
            )
            sync_broadcast(task_id, {
                "stage": "completed",
                "percent": 100.0,
                "done": True,
                "output_path": str(out_path),
                "output_name": out_path.name
            })
        except Exception as e:
            sync_broadcast(task_id, {"stage": "error", "error": str(e), "done": True})

    background_tasks.add_task(run_worker)
    return {"task_id": task_id, "output_path": str(out_path)}


class CompressRequest(BaseModel):
    video_path: str
    config: Dict[str, Any]
    task_id: Optional[str] = None


@app.post("/api/compression/run")
def trigger_compression(req: CompressRequest, background_tasks: BackgroundTasks):
    video_path = resolve_media_path(req.video_path)
    task_id = _safe_task_id(req.task_id, "task_comp")
    out_name = f"{video_path.stem}_compressed.mp4"
    out_path = OUTPUT_DIR / out_name

    def run_worker():
        try:
            from quality_detector import probe_metadata
            meta = probe_metadata(video_path)

            def cb(data):
                sync_broadcast(task_id, data)

            compress_video(video_path, out_path, req.config, duration_sec=meta.duration, progress_callback=cb)
            sync_broadcast(task_id, {
                "stage": "completed",
                "percent": 100.0,
                "done": True,
                "output_path": str(out_path),
                "output_name": out_path.name,
                "size_bytes": out_path.stat().st_size
            })
        except Exception as e:
            sync_broadcast(task_id, {"stage": "error", "error": str(e), "done": True})

    background_tasks.add_task(run_worker)
    return {"task_id": task_id, "output_path": str(out_path)}


class AudioPreviewRequest(BaseModel):
    video_path: str
    config: Dict[str, Any]
    start_sec: float = 1.0
    duration_sec: float = 8.0


@app.get("/api/audio/capabilities")
def audio_capabilities():
    return {
        "ai_denoise": ai_denoise_available(),
        "engines": ["ai", "classic"] if ai_denoise_available() else ["classic"],
        "model": "rnnoise",
    }


@app.post("/api/audio/preview")
def preview_audio_restoration(req: AudioPreviewRequest):
    """Render a short restored WAV so the studio can A/B the noise removal."""
    video_path = resolve_media_path(req.video_path)

    from quality_detector import probe_metadata
    try:
        meta = probe_metadata(video_path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot probe audio: {exc}")

    if not meta.has_audio:
        raise HTTPException(status_code=400, detail="Video has no audio stream")

    _prune_cache_artifacts()
    out_wav = CACHE_DIR / f"audio_preview_{uuid.uuid4().hex[:8]}.wav"
    try:
        restore_audio_preview(
            video_path,
            out_wav,
            req.config,
            channels=meta.audio_channels or 2,
            start_sec=req.start_sec,
            duration_sec=min(20.0, max(1.0, req.duration_sec)),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    graph = build_audio_filters(req.config, channels=meta.audio_channels or 2)
    return {
        "preview_url": f"/api/cache/{out_wav.name}",
        "preview_path": str(out_wav),
        "filtergraph": graph or "",
    }


# ─────────────────────────────────────────────────────────────
# Transcription & Speech Recognition
# ─────────────────────────────────────────────────────────────
def _learned_hotwords() -> Optional[str]:
    """The words the user has corrected to before, handed to Whisper as hints (empty when nothing is learned)."""
    try:
        import learn

        return learn.hotwords() or None
    except Exception:
        return None


class TranscribeRequest(BaseModel):
    video_path: str
    language: Optional[str] = "fa"
    pacing: str = "rapid"
    # "auto" lets the AI Models routing choose; any Whisper size name overrides it.
    model_size: str = "auto"
    auto_emoji: bool = True
    # Post-transcription repair: rules always, LLM when one is reachable.
    auto_normalize: bool = True
    ai_normalize: bool = False
    aggressive: bool = False
    hotwords: Optional[str] = None
    task_id: Optional[str] = None


@app.post("/api/transcribe")
def transcribe_video_endpoint(req: TranscribeRequest, background_tasks: BackgroundTasks):
    video_path = resolve_media_path(req.video_path)
    task_id = _safe_task_id(req.task_id, "task_trans")

    def run_worker():
        try:
            def cb(data):
                sync_broadcast(task_id, data)

            # The router picks who transcribes: a local Whisper build or a provider.
            result, engine = ai_transcribe.run(
                video_path,
                CACHE_DIR,
                language=req.language,
                pacing=req.pacing,
                auto_emoji=req.auto_emoji,
                hotwords=req.hotwords or _learned_hotwords(),
                model_size=req.model_size,
                progress=cb,
            )
            from dataclasses import asdict
            payload = asdict(result)
            payload["engine"] = {k: v for k, v in engine.items() if k != "second_text"}
            normalize_report = None

            if req.auto_normalize and payload.get("captions"):
                captions, normalize_report = auto_normalize_captions(
                    payload["captions"],
                    language=req.language or "fa",
                    use_ai=req.ai_normalize,
                    aggressive=req.aggressive,
                    progress_callback=cb,
                )
                payload["captions"] = captions
            elif req.ai_normalize and payload.get("captions"):
                captions, normalize_report = auto_normalize_captions(
                    payload["captions"], language=req.language or "fa", use_ai=True,
                    aggressive=req.aggressive, progress_callback=cb,
                )
                payload["captions"] = captions

            sync_broadcast(task_id, {
                "stage": "completed",
                "percent": 100.0,
                "done": True,
                "result": payload,
                "normalize_report": normalize_report,
            })
        except Exception as e:
            sync_broadcast(task_id, {"stage": "error", "error": str(e), "done": True})

    background_tasks.add_task(run_worker)
    return {"task_id": task_id, "status": "started"}


# ─────────────────────────────────────────────────────────────
# Word Normalization ("Auto-Correct")
# ─────────────────────────────────────────────────────────────
class NormalizeRequest(BaseModel):
    captions: List[Dict[str, Any]]
    language: str = "fa"
    aggressive: bool = False
    drop_hallucinations: bool = False
    task_id: Optional[str] = None


@app.get("/api/normalize/capabilities")
def normalize_capabilities(language: str = "fa"):
    """Tell the studio whether only the rules engine or also an LLM is usable."""
    ai = ai_status(language=language)
    return {"rules": True, "ai": ai}


@app.post("/api/normalize/captions")
def normalize_captions_endpoint(req: NormalizeRequest):
    """Deterministic rules pass — synchronous, no GPU, safe to call on every edit."""
    captions, report = normalize_captions(
        req.captions,
        language=req.language,
        aggressive=req.aggressive,
        drop_hallucinations=req.drop_hallucinations,
    )
    return {"captions": captions, "report": report}


@app.post("/api/normalize/ai")
def normalize_captions_ai_endpoint(req: NormalizeRequest, background_tasks: BackgroundTasks):
    """Rules + local-LLM proofread as a background task (streams WS progress)."""
    task_id = _safe_task_id(req.task_id, "task_norm")

    def run_worker():
        try:
            def cb(data):
                sync_broadcast(task_id, data)

            captions, report = auto_normalize_captions(
                req.captions,
                language=req.language,
                use_ai=True,
                aggressive=req.aggressive,
                drop_hallucinations=req.drop_hallucinations,
                progress_callback=cb,
            )
            sync_broadcast(task_id, {
                "stage": "completed",
                "percent": 100.0,
                "done": True,
                "result": {"captions": captions},
                "normalize_report": report,
            })
        except Exception as exc:
            sync_broadcast(task_id, {"stage": "error", "error": str(exc), "done": True})

    background_tasks.add_task(run_worker)
    return {"task_id": task_id, "status": "started"}


# ─────────────────────────────────────────────────────────────
# Emojis & Catalogs
# ─────────────────────────────────────────────────────────────
@app.get("/api/emojis/catalog")
def get_emoji_catalog():
    return EMOJI_CATEGORIES


class AutoEmojiRequest(BaseModel):
    captions: List[Dict[str, Any]]


@app.post("/api/emojis/auto")
def auto_annotate_emojis_endpoint(req: AutoEmojiRequest):
    updated = []
    for cap in req.captions:
        cap_copy = dict(cap)
        if "words" in cap_copy and cap_copy["words"]:
            cap_copy["words"] = annotate_words_with_emojis(cap_copy["words"])
        updated.append(cap_copy)
    return updated


# ─────────────────────────────────────────────────────────────
# Presets CRUD
# ─────────────────────────────────────────────────────────────
@app.get("/api/presets")
def list_presets():
    return preset_mgr.get_all_presets()


@app.get("/api/presets/{preset_id}")
def get_preset(preset_id: str):
    p = preset_mgr.get_preset_by_id(preset_id)
    if not p:
        raise HTTPException(status_code=404, detail="Preset not found")
    return p


class PresetBody(BaseModel):
    preset: Dict[str, Any]


@app.post("/api/presets")
async def save_custom_preset_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON in request body")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Preset body must be an object")
    preset = body.get("preset") if isinstance(body.get("preset"), dict) else body
    saved = preset_mgr.save_custom_preset(preset)
    return saved


@app.delete("/api/presets/{preset_id}")
def delete_custom_preset_endpoint(preset_id: str):
    ok = preset_mgr.delete_custom_preset(preset_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Custom preset not found or cannot delete built-in")
    return {"status": "deleted"}


# ─────────────────────────────────────────────────────────────
# Subtitle Rendering & Burning
# ─────────────────────────────────────────────────────────────
class RenderRequest(BaseModel):
    video_path: str
    captions: List[Dict[str, Any]]
    preset: Dict[str, Any]
    task_id: Optional[str] = None


@app.post("/api/render")
def render_subtitles_endpoint(req: RenderRequest, background_tasks: BackgroundTasks):
    video_path = resolve_media_path(req.video_path)
    task_id = _safe_task_id(req.task_id, "task_render")
    out_ass = CACHE_DIR / f"{video_path.stem}_{task_id}.ass"
    out_mp4 = OUTPUT_DIR / f"{video_path.stem}_subtitled.mp4"

    from quality_detector import probe_metadata
    try:
        meta = probe_metadata(video_path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot probe video: {exc}")

    # 1. Generate ASS file
    engine = AssEngine(video_w=meta.width, video_h=meta.height, fps=meta.fps)
    engine.generate(req.captions, req.preset, out_ass)

    # 2. Asynchronous NVENC burn
    def run_worker():
        try:
            def cb(data):
                sync_broadcast(task_id, data)

            burn_subtitles_nvenc(
                video_path,
                out_ass,
                out_mp4,
                FONTS_DIR,
                total_duration=meta.duration,
                progress_callback=cb
            )
            sync_broadcast(task_id, {
                "stage": "completed",
                "percent": 100.0,
                "done": True,
                "output_path": str(out_mp4),
                "output_name": out_mp4.name,
                "size_bytes": out_mp4.stat().st_size
            })
        except Exception as e:
            sync_broadcast(task_id, {"stage": "error", "error": str(e), "done": True})

    background_tasks.add_task(run_worker)
    return {
        "task_id": task_id,
        "ass_path": str(out_ass),
        "output_path": str(out_mp4)
    }


# ─────────────────────────────────────────────────────────────
# Export Formats (SRT, ASS, VTT)
# ─────────────────────────────────────────────────────────────
class ExportRequest(BaseModel):
    captions: List[Dict[str, Any]]
    preset: Optional[Dict[str, Any]] = None
    format: str = "srt"  # "srt" | "ass" | "vtt"
    video_path: Optional[str] = None  # used to match the ASS canvas to the clip


@app.post("/api/export")
def export_subtitles(req: ExportRequest):
    if req.format == "srt":
        lines = []
        for idx, cap in enumerate(req.captions, 1):
            try:
                s_sec, e_sec = float(cap.get("start", 0)), float(cap.get("end", 0))
            except (ValueError, TypeError):
                continue
            s_str = f"{int(s_sec//3600):02d}:{int((s_sec%3600)//60):02d}:{int(s_sec%60):02d},{int((s_sec%1)*1000):03d}"
            e_str = f"{int(e_sec//3600):02d}:{int((e_sec%3600)//60):02d}:{int(e_sec%60):02d},{int((e_sec%1)*1000):03d}"
            text = str(cap.get("text") or "")
            lines.append(f"{idx}\n{s_str} --> {e_str}\n{text}\n")
        return {"content": "\n".join(lines), "mime": "text/plain", "filename": "subtitles.srt"}

    elif req.format == "vtt":
        lines = ["WEBVTT\n"]
        for idx, cap in enumerate(req.captions, 1):
            try:
                s_sec, e_sec = float(cap.get("start", 0)), float(cap.get("end", 0))
            except (ValueError, TypeError):
                continue
            s_str = f"{int(s_sec//3600):02d}:{int((s_sec%3600)//60):02d}:{int(s_sec%60):02d}.{int((s_sec%1)*1000):03d}"
            e_str = f"{int(e_sec//3600):02d}:{int((e_sec%3600)//60):02d}:{int(e_sec%60):02d}.{int((e_sec%1)*1000):03d}"
            text = str(cap.get("text") or "")
            lines.append(f"{idx}\n{s_str} --> {e_str}\n{text}\n")
        return {"content": "\n".join(lines), "mime": "text/vtt", "filename": "subtitles.vtt"}

    elif req.format == "ass":
        preset = req.preset or preset_mgr.get_all_presets()[0]
        # Match the ASS canvas to the real clip so positions/font sizes hold.
        width, height, fps = 1080, 1920, 30.0
        if req.video_path:
            try:
                from quality_detector import probe_metadata
                meta = probe_metadata(resolve_media_path(req.video_path))
                width, height, fps = meta.width, meta.height, meta.fps or 30.0
            except Exception:
                pass
        engine = AssEngine(width, height, fps)
        tmp_ass = CACHE_DIR / f"export_{uuid.uuid4().hex[:6]}.ass"
        try:
            engine.generate(req.captions, preset, tmp_ass)
            content = tmp_ass.read_text(encoding="utf-8")
        finally:
            tmp_ass.unlink(missing_ok=True)
        return {"content": content, "mime": "text/x-ssa", "filename": "subtitles.ass"}

    raise HTTPException(status_code=400, detail="Unsupported format. Supported: srt, ass, vtt")


# ─────────────────────────────────────────────────────────────
# Effects catalog, media info, frame snapshot
# ─────────────────────────────────────────────────────────────
@app.get("/api/effects/catalog")
def get_effects_catalog():
    return effects_catalog.catalog()


class MediaInfoRequest(BaseModel):
    path: str


@app.post("/api/media/info")
def media_info(req: MediaInfoRequest):
    p = resolve_media_path(req.path)
    try:
        info = probe_media(p)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot read media: {exc}")
    return {**info, "path": str(p), "name": p.name,
            "url": f"/api/media/stream?path={_quote(str(p))}"}


@app.get("/api/media/thumb")
def media_thumb(path: str, t: float = 0.0, height: int = 96):
    """One small JPEG of a video or picture at second `t`, for the media bin and clip previews. Cached per file and second."""
    fpath = resolve_media_path(path)
    height = max(24, min(360, int(height)))
    at = max(0.0, float(t))
    out_dir = CACHE_DIR / "thumbs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{fpath.stem}_{int(fpath.stat().st_mtime)}_{int(at * 10)}_{height}.jpg"
    if not out.is_file():
        proc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{at:.3f}", "-i", str(fpath), "-frames:v", "1", "-vf", f"scale=-2:{height}", "-q:v", "5", str(out)],
                              capture_output=True, timeout=60)
        if proc.returncode != 0 or not out.is_file():
            raise HTTPException(status_code=422, detail="Could not read a frame from this file")
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/media/spoken-language")
def media_spoken_language(path: str):
    """The language spoken in a video, heard on the processor (`spoken_language.py`): {language, probability, ranked} or
    {language: null, why} when it cannot tell (no sound, no speech, or the small Whisper model is not on this machine).
    The page uses it to follow each video's language instead of the browser's."""
    import spoken_language
    fpath = resolve_media_path(path)
    if not spoken_language.available():
        return {"language": None, "probability": 0.0, "ranked": {}, "why": "The language guesser (Whisper small) is not installed."}
    guess = spoken_language.guess_file(fpath)
    if guess is None:
        return {"language": None, "probability": 0.0, "ranked": {}, "why": "No speech was heard in this file."}
    return guess.to_dict()


@app.get("/api/media/mask")
def media_mask(shape: str = "circle", x: float = 50, y: float = 50, w: float = 60, h: float = 60, rotation: float = 0, feather: float = 6, radius: float = 0,
               invert: bool = False, width: int = 270, height: int = 480):
    """The picture of a clip mask (PNG, white = shown) at a given size, drawn by the same code the export uses, so the preview matches."""
    import masks
    spec = {"shape": shape, "x": x, "y": y, "w": w, "h": h, "rotation": rotation, "feather": feather, "radius": radius, "invert": invert}
    width = max(8, min(1080, int(width)))
    height = max(8, min(1920, int(height)))
    return Response(content=masks.png(spec, width, height), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


class ExtractAudioRequest(BaseModel):
    path: str
    start: float = 0.0
    end: float = 0.0


@app.post("/api/media/extract-audio")
def extract_audio(req: ExtractAudioRequest):
    """Copy the sound of a video (or a stretch of it) into its own audio file, so it can be moved apart from the picture."""
    src = resolve_media_path(req.path)
    info = probe_media(src)
    if not info.get("has_audio"):
        raise HTTPException(status_code=422, detail="This video has no sound")
    start = max(0.0, float(req.start))
    end = float(req.end) if req.end > start else float(info.get("duration") or 0.0)
    out = UPLOADS_DIR / f"audio_{src.stem}_{int(start * 1000)}_{uuid.uuid4().hex[:5]}.m4a"
    # A start before the picture's first frame must not be an input seek: it would drop the sound before that frame
    # (editor.Opening). Then the file is read from the top and the start is cut off at the output instead.
    open_at = opening(start, picture_lead(src))
    cmd = ["ffmpeg", "-v", "error", "-y", *open_at.input_args(max(0.1, end - start)), "-i", str(src),
           *(["-ss", f"{open_at.skip:.3f}"] if open_at.skip > 0.0005 else []), "-vn", "-c:a", "aac", "-b:a", "256k", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not out.is_file():
        raise HTTPException(status_code=422, detail="Could not take the sound out of this video")
    return {"path": str(out), "name": out.name, "url": f"/api/media/stream?path={_quote(str(out))}", "duration": max(0.1, end - start)}


class FrameRequest(BaseModel):
    video_path: str
    time: float = 0.0


@app.post("/api/frame")
def snapshot_frame(req: FrameRequest):
    """Save the frame under the playhead as a full-resolution PNG."""
    p = resolve_media_path(req.video_path)
    out = OUTPUT_DIR / f"{p.stem}_frame_{int(max(0.0, req.time) * 1000)}.png"
    import subprocess
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, req.time):.3f}", "-i", str(p),
         "-frames:v", "1", str(out)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not out.is_file():
        raise HTTPException(status_code=422, detail=f"Could not grab the frame: {proc.stderr[-300:]}")
    return {"output_path": str(out), "output_name": out.name, "url": f"/api/output/{_quote(out.name)}"}


def _quote(text: str) -> str:
    from urllib.parse import quote
    return quote(text, safe="")


# ─────────────────────────────────────────────────────────────
# Video analyzer & beat detection
# ─────────────────────────────────────────────────────────────
class AnalyzeEditRequest(BaseModel):
    video_path: str
    min_silence: float = 0.6
    pad: float = 0.12
    silence_db: Optional[float] = None
    task_id: Optional[str] = None


@app.post("/api/analyze")
def analyze_endpoint(req: AnalyzeEditRequest, background_tasks: BackgroundTasks):
    video_path = resolve_media_path(req.video_path)
    task_id = _safe_task_id(req.task_id, "task_an")

    def run_worker():
        try:
            sync_broadcast(task_id, {"stage": "analyzing", "percent": 10.0})
            info = probe_media(video_path)
            result = analyzer.analyze(
                video_path, info["duration"], pad=max(0.0, min(0.5, req.pad)),
                min_silence=max(0.2, min(5.0, req.min_silence)), silence_db=req.silence_db,
            )
            sync_broadcast(task_id, {"stage": "completed", "percent": 100.0, "done": True, "analysis": result})
        except Exception as exc:
            sync_broadcast(task_id, {"stage": "error", "error": str(exc), "done": True})

    background_tasks.add_task(run_worker)
    return {"task_id": task_id, "status": "started"}


class BeatsRequest(BaseModel):
    path: str


@app.post("/api/audio/beats")
def audio_beats(req: BeatsRequest):
    p = resolve_media_path(req.path)
    try:
        return analyzer.detect_beats(p)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Beat detection failed: {exc}")


# ─────────────────────────────────────────────────────────────
# Free music & sound effects library
# ─────────────────────────────────────────────────────────────
@app.get("/api/music/catalog")
def music_catalog():
    return music_library.catalog()


@app.get("/api/music/search")
def music_search(q: str = "", kind: str = "music", mood: str = "", page: int = 1, usage: str = "personal"):
    return music_library.search(q, kind=kind, mood=mood, page=page, usage=usage)


class MusicFetchRequest(BaseModel):
    url: str
    title: str = ""


@app.post("/api/music/fetch")
def music_fetch(req: MusicFetchRequest):
    """Download a library track into uploads/ (cached) so it can be previewed and mixed."""
    try:
        path = music_library.download(req.url, UPLOADS_DIR, req.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Download failed: {exc}")
    info = probe_media(path)
    return {"path": str(path), "name": path.name, "duration": info["duration"],
            "url": f"/api/media/stream?path={_quote(str(path))}"}


@app.get("/api/library/audio")
def audio_library():
    """Audio already on this computer: uploads, recordings and downloaded music."""
    items = []
    exts = {".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a", ".opus", ".webm"}
    for f in sorted(UPLOADS_DIR.iterdir(), key=lambda x: -x.stat().st_mtime):
        if f.is_file() and f.suffix.lower() in exts and f.name.startswith(("audio_", "music_")):
            items.append({"path": str(f), "name": f.name, "size_bytes": f.stat().st_size,
                          "url": f"/api/media/stream?path={_quote(str(f))}"})
    return items[:200]


# ─────────────────────────────────────────────────────────────
# Home network sharing, share links, exported files
# ─────────────────────────────────────────────────────────────
def _owner_only():
    if sharing.is_guest():
        raise HTTPException(status_code=403, detail="Only the laptop owner can change this")


def _internal_ok(request: Request) -> bool:
    """A call from the Rust front door: from this computer, with the key it gave this process at start."""
    import hmac

    host = request.client.host if request.client else ""
    key = request.headers.get("x-videostudio-key", "")
    return bool(_FRONT_KEY) and host in ("127.0.0.1", "::1") and hmac.compare_digest(key.encode(), _FRONT_KEY.encode())


@app.post("/internal/mobile/auto/{action}")
def internal_mobile_auto_edit(action: str, request: Request, body: Dict[str, Any]):
    if not _internal_ok(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    from auto import mobile_adapter

    try:
        return mobile_adapter.dispatch(action, body)
    except mobile_adapter.Problem as error:
        raise HTTPException(status_code=error.status, detail=error.detail) from None
    except Exception:
        # Model, media and filesystem diagnostics never cross the bridge.
        raise HTTPException(status_code=500, detail="Mobile Auto Edit could not complete the request") from None


@app.post("/internal/mobile/assistant-ready")
def internal_mobile_assistant_ready(request: Request, body: Dict[str, Any]):
    if not _internal_ok(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    from ai.mobile_control import ready
    return {"ready": ready(body.get("model_id"))}


@app.post("/internal/mobile/assistant-chat")
def internal_mobile_assistant_chat(request: Request, body: Dict[str, Any]):
    if not _internal_ok(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    from ai.mobile_control import answer, Busy, NotReady
    try:
        return answer(body)
    except Busy:
        raise HTTPException(status_code=429, detail="Mobile assistant is busy") from None
    except NotReady:
        raise HTTPException(status_code=503, detail="Local assistant model is not ready") from None
    except Exception:
        # Do not leak prompts, runtime URLs, local paths or engine diagnostics to a client.
        raise HTTPException(status_code=502, detail="Local assistant could not answer") from None


@app.get("/internal/ai/runtime")
def internal_ai_runtime(request: Request):
    """What the engines this process runs are doing, for the AI overview the front door serves."""
    if not _internal_ok(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    from ai import improve, runtimes

    return {"runtime": runtimes.status(), "improve": improve.engines()}


@app.post("/internal/ai/engines-changed")
def internal_engines_changed(request: Request):
    """The front door unpacked llama.cpp or ffmpeg: look for their programs again."""
    if not _internal_ok(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    from ai import runtimes, setup, tools

    tools.activate()
    runtimes.forget_llama_bin()
    setup._system_ffmpeg_ok.cache_clear()
    return {"ok": True}


@app.get("/api/share/status")
def share_status(request: Request):
    port = request.url.port or sharing.public_port()
    return sharing.status(port, owner=not sharing.is_guest())


class ShareSettingsRequest(BaseModel):
    lan_enabled: Optional[bool] = None
    pin: Optional[str] = None
    clear_pin: bool = False


@app.post("/api/share/settings")
def share_settings(req: ShareSettingsRequest, request: Request):
    _owner_only()
    if req.lan_enabled is not None:
        sharing.set_lan(req.lan_enabled)
    try:
        if req.clear_pin:
            sharing.set_pin(None)
        elif req.pin:
            sharing.set_pin(req.pin)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return share_status(request)


class LoginRequest(BaseModel):
    pin: str = ""


@app.post("/api/share/login")
def share_login(req: LoginRequest, request: Request):
    client = request.client.host if request.client else "?"
    try:
        value = sharing.check_login(req.pin, client)
    except PermissionError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    if not value:
        raise HTTPException(status_code=401, detail="Wrong PIN")
    resp = JSONResponse({"status": "ok"})
    resp.set_cookie(sharing.COOKIE, value, max_age=180 * 24 * 3600, httponly=True, samesite="lax")
    return resp


class ShareCreateRequest(BaseModel):
    path: str
    title: str = ""


@app.post("/api/share/create")
def share_create(req: ShareCreateRequest):
    p = resolve_media_path(req.path)
    roots = (OUTPUT_DIR.resolve(), UPLOADS_DIR.resolve())
    if not any(root in p.parents for root in roots):
        raise HTTPException(status_code=400, detail="Only exported or uploaded files can be shared")
    return sharing.create_share(p, req.title)


@app.get("/api/share/list")
def share_list():
    return sharing.list_shares()


@app.delete("/api/share/{token}")
def share_delete(token: str):
    _owner_only()
    if not sharing.delete_share(token):
        raise HTTPException(status_code=404, detail="Share link not found")
    return {"status": "deleted"}


@app.api_route("/api/share/file/{token}", methods=["GET", "HEAD"])
def share_file(token: str, download: int = 0):
    item = sharing.get_share(token)
    if not item:
        raise HTTPException(status_code=404, detail="This share link has expired or was removed")
    p = Path(item["path"])
    import mimetypes
    mime, _ = mimetypes.guess_type(str(p))
    if download:
        return FileResponse(p, media_type=mime or "application/octet-stream", filename=p.name)
    return FileResponse(p, media_type=mime or "video/mp4")


@app.get("/watch/{token}")
def share_watch(token: str):
    from fastapi.responses import HTMLResponse
    item = sharing.get_share(token)
    if not item:
        return HTMLResponse("<h2 style='font-family:sans-serif'>This share link has expired or was removed.</h2>",
                            status_code=404)
    return HTMLResponse(sharing.watch_page(token, item))


@app.get("/api/outputs")
def list_outputs():
    """Finished exports, newest first, with their share token when shared."""
    shared = {s["path"]: s["token"] for s in sharing.list_shares()}
    items = []
    for f in sorted(OUTPUT_DIR.iterdir(), key=lambda x: -x.stat().st_mtime):
        if f.is_file() and f.suffix.lower() in ALLOWED_MEDIA_EXTENSIONS:
            st = f.stat()
            items.append({"path": str(f), "name": f.name, "size_bytes": st.st_size, "modified": st.st_mtime,
                          "url": f"/api/output/{_quote(f.name)}", "share_token": shared.get(str(f))})
    return items[:300]


@app.delete("/api/outputs/{name}")
def delete_output(name: str):
    _owner_only()
    p = (OUTPUT_DIR / name).resolve()
    if p.parent != OUTPUT_DIR.resolve() or not p.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    p.unlink()
    return {"status": "deleted"}


# Mount static folders for previews and outputs
app.mount("/api/cache", StaticFiles(directory=str(CACHE_DIR)), name="cache")
app.mount("/api/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")
app.mount("/api/fonts", StaticFiles(directory=str(FONTS_DIR)), name="fonts")


# ─────────────────────────────────────────────────────────────
# WebSocket Real-Time Stream
# ─────────────────────────────────────────────────────────────
# AI hub + every AI feature (providers, routing, models, subtitles AI, music,
# vision, ideas, effects, images, improver, device gateway).
app.include_router(ai_api.build_router(
    sync_broadcast=sync_broadcast, safe_task_id=_safe_task_id, resolve_media_path=resolve_media_path,
    owner_only=_owner_only, uploads_dir=UPLOADS_DIR, cache_dir=CACHE_DIR,
    port=sharing.public_port(),
))

# Local model detection, capability records and the bench. Mounted under its
# own prefix because the AI hub already owns /api/ai/models for its curated
# catalog; these routes describe what is installed or reachable outside it.
app.include_router(ai_providers_api.router)


# Auto Edit: one-click pipeline (clean sound, subtitles, pictures, render) and its Review data.
# Auto Edit is for every device that may open the studio (the family on the home network, once sharing is on and the PIN is entered), not only the
# laptop: starting, stopping, remaking pictures and deleting jobs are open to guests. What a guest can read or start is still limited to the
# studio's own folders by `resolve_media_path`, and one job runs at a time. Changing AI settings, sharing and deleting exports stay owner-only.
app.include_router(auto_api.build_router(sync_broadcast=sync_broadcast, safe_task_id=_safe_task_id, resolve_media_path=resolve_media_path, owner_only=lambda: None))
# Manual editing tools: accurate subtitles, custom subtitle looks, pictures described in words.
app.include_router(manual_api.build_router(sync_broadcast=sync_broadcast, safe_task_id=_safe_task_id, resolve_media_path=resolve_media_path, owner_only=_owner_only,
                                           cache_dir=CACHE_DIR, fonts_dir=FONTS_DIR, uploads_dir=UPLOADS_DIR))


# What the studio has learned from your edits (subtitle wording fixes), kept between sessions.
app.include_router(memory_api.build_router(owner_only=_owner_only, resolve_media_path=resolve_media_path))
# Drafts: named saves of a project, kept on this computer.
app.include_router(drafts_api.build_router(owner_only=_owner_only, drafts_dir=DRAFTS_DIR))

# The chat editing agent. Its "apply" saves exactly the same kind of draft as the Drafts tab, into the same folder.
app.include_router(agent_api.build_router(sync_broadcast=sync_broadcast, safe_task_id=_safe_task_id, resolve_media_path=resolve_media_path,
                                          owner_only=_owner_only, cache_dir=CACHE_DIR, drafts_dir=DRAFTS_DIR))


# Magic Crayons (/kids): a drawing toy for small children on the Qwen-Image 2.1 Turbo engine. Open to the home network like the
# studio itself (sharing on, PIN if one is set); it can only write new pictures into output/kids/.
app.include_router(kids_api.build_router(OUTPUT_DIR))

# Companion bridge: MakiaChat (its own service on another port) uses this studio's engines through it, so both apps share one
# loaded model and never fight over the graphics card. Programs on this computer with the key in cache/companion.key only.
app.include_router(companion_api.build_router())


@app.websocket("/ws/progress/{task_id}")
async def websocket_progress(websocket: WebSocket, task_id: str):
    clean_task_id = _safe_task_id(task_id, "task_ws")
    await ws_manager.connect(clean_task_id, websocket)
    try:
        while True:
            # Keep alive
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(clean_task_id, websocket)


# Mount built frontend if available
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

