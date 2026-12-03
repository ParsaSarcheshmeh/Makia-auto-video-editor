"""HTTP endpoints for the chat editing agent.

Every turn is answered on the request itself (the agent loop with tools takes seconds, not minutes), and its
result is kept on disk under `cache/agent/turns/<turn_id>.json` so the page can show it again after a reload:

    POST   /api/agent/route/init          register the local agent model (idempotent)           owner
    GET    /api/agent/health              model reachable? route set?                             any
    POST   /api/agent/chat                {project, duration, video_path, message, history?, with_frame?} -> turn
    GET    /api/agent/turns/{turn_id}     the saved turn
    POST   /api/agent/turn/{turn_id}/apply   save the turn's project as a normal draft          owner
    POST   /api/agent/turn/{turn_id}/discard delete the turn's saved file
    GET    /api/agent/memory?video=...    what the agent remembers about a video
    DELETE /api/agent/memory?video=...    forget it (one line with ?line=)

Covers, drawn next to the reply in the same chat panel:

    POST   /api/agent/cover               {headline, kicker, accent?, brand?, tagline?} -> the drawn picture
    POST   /api/agent/cover/plan          {brief, count?} -> candidate headlines (needs the `thumbtext` model)
    GET    /api/agent/site                is the website's session still good?
    POST   /api/agent/site/code           {email} -> the site mails a sign-in code
    POST   /api/agent/site/verify         {email, code} -> keeps the session for the uploads that follow
    POST   /api/agent/cover/{id}/upload   {name?} -> publishes the picture to the website's media library
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ai import clients, router as ai_router, runtimes, store

from . import agent, covers, memory, ops, route, thumb

TURN_RE = re.compile(r"^t_[a-f0-9]{10}$")
MAX_TURNS = 200          # how many answered turns are kept on disk; the oldest go first
COVER_RE = re.compile(r"^c_[a-f0-9]{10}$")


class CoverBody(BaseModel):
    headline: str
    kicker: str = ""
    accent: Optional[str] = None
    brand: Optional[str] = None
    tagline: Optional[str] = None


class BriefBody(BaseModel):
    brief: str
    count: int = 3


class CodeBody(BaseModel):
    email: str


class VerifyBody(BaseModel):
    email: str
    code: str


class UploadBody(BaseModel):
    name: Optional[str] = None


class ChatBody(BaseModel):
    project: Optional[Dict[str, Any]] = None
    duration: float = 0.0
    video_path: Optional[str] = None
    message: str
    history: Optional[List[Dict[str, Any]]] = None
    with_frame: bool = False
    task_id: Optional[str] = None


def _summary(project: Dict[str, Any]) -> Dict[str, int]:
    """The same counts drafts.py stores, so an agent draft looks like every other draft."""
    edit = project.get("edit") or {}
    return {"clips": len(edit.get("clips") or []), "subtitles": len(project.get("captions") or []), "pictures": len(project.get("overlays") or []),
            "titles": len(project.get("texts") or []), "sounds": len(project.get("tracks") or [])}


def build_router(*, sync_broadcast: Callable, safe_task_id: Callable, resolve_media_path: Callable[[str], Path],
                 owner_only: Callable[[], None], cache_dir: Path, drafts_dir: Path,
                 memory_root: Optional[Path] = None, run: Callable[..., Dict[str, Any]] = agent.run,
                 site: Optional[covers.Site] = None) -> APIRouter:
    """`memory_root` is where agent memory lives (default `cache/agent`); `run` is the agent turn, replaceable by
    tests; `site` is the website session covers are published through (default the brand's own site)."""
    api = APIRouter()
    turns_dir = cache_dir / "agent" / "turns"
    covers_dir = cache_dir / "agent" / "covers"
    mem = memory_root or (cache_dir / "agent")
    publisher = site or covers.Site()
    _lock = threading.Lock()

    def _store_turn(data: Dict[str, Any]) -> None:
        """Write one turn, then drop the oldest files: every turn carries a whole project, so they cannot pile up."""
        turns_dir.mkdir(parents=True, exist_ok=True)
        tmp = turns_dir / (data["id"] + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(turns_dir / (data["id"] + ".json"))
        keep = set()
        for old in sorted((p for p in turns_dir.glob("t_*.json")), key=lambda p: p.stat().st_mtime, reverse=True)[:MAX_TURNS]:
            keep.add(old.name)
        for old in turns_dir.glob("t_*.json"):
            if old.name not in keep:
                try:
                    old.unlink()
                except OSError:
                    pass

    def _load_turn(turn_id: str) -> Dict[str, Any]:
        if not TURN_RE.match(turn_id or ""):
            raise HTTPException(status_code=404, detail="No such turn")
        path = turns_dir / f"{turn_id}.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="No such turn")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise HTTPException(status_code=422, detail="This turn's file is damaged")
        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="This turn's file is damaged")
        return data

    def _view(data: Dict[str, Any], with_project: bool = False) -> Dict[str, Any]:
        out = {k: data.get(k) for k in ("id", "created", "message", "reply", "ops", "verification", "model", "seconds", "video_path", "duration", "applied_draft")}
        out["ops"] = data.get("ops") or []
        if with_project:
            out["after"] = data.get("after")
        return out

    def _path_of(raw: str) -> Path:
        """A media path the caller may use (same rules as every other media endpoint)."""
        try:
            return resolve_media_path(raw)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Bad media path: {exc}")

    @api.post("/api/agent/route/init")
    def route_init() -> Dict[str, Any]:
        owner_only()
        probe = route.probe()
        name = None
        if not probe.get("ok"):
            # The configured port is silent, but PolyStrata or llama.cpp may be serving Inkling on theirs.
            found = route.discover()
            if found:
                route.BASE_URL, route.MODEL = found["base_url"], found["model"]
                name = found["label"]
                probe = route.probe()
        if not probe.get("ok"):
            raise HTTPException(status_code=503, detail=probe.get("message") or "Start the local Inkling server first.")
        try:
            # This endpoint is the explicit "Connect local Inkling" click, so it may re-point a provider route that
            # is down. A managed local model remains the person's deliberate pick and is left alone.
            saved = store.get_routes().get("agent") or {}
            made = route.ensure_route(name=name, force=bool(name) or saved.get("source", "auto") != "local")
        except store.ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {**made, "probe": probe}

    @api.get("/api/agent/health")
    def health() -> Dict[str, Any]:
        saved = store.get_routes().get("agent") or {}
        # Offered while the assistant is not ready: a provider route may be a local engine on a port that stopped
        # answering (PolyStrata and llama.cpp use their own), and an explicit click may re-point it. A managed local
        # model is a deliberate pick, so it is left to AI Models.
        can_connect_inkling = not saved.get("fallback") and saved.get("source", "auto") != "local"
        try:
            target = ai_router.resolve("agent")
        except ai_router.NoRoute as exc:
            return {"can_connect_inkling": can_connect_inkling, "route": {"ok": False, "message": str(exc)}, "probe": {"ok": False, "has_model": False, "models": []}}
        if target.kind == "local":
            # Health checks should not load multi-gigabyte weights just because the Assistant tab was opened.
            ready = bool(runtimes.llama_server_bin())
            probe = {"ok": ready, "has_model": True, "models": [target.model],
                     "message": "" if ready else "Install the llama.cpp engine in AI Models."}
        else:
            probe = clients.probe(target.conn_for_provider())
            models = probe.get("models") or []
            probe["has_model"] = bool(target.model in models if target.model else models)
            if probe["ok"] and not probe["has_model"]:
                probe.update(ok=False, message=f"Choose a model offered by {target.label} in AI Models.")
        return {"can_connect_inkling": can_connect_inkling, "route": {"ok": True, **target.meta(), "supports_vision": target.supports_vision}, "probe": probe}

    @api.post("/api/agent/chat")
    def chat(body: ChatBody) -> Dict[str, Any]:
        if body.project is None:
            raise HTTPException(status_code=422, detail="Send the open project")
        video = body.video_path or str(body.project.get("video") or "")
        project = dict(body.project)
        if video:
            video = str(_path_of(video))
            project["video"] = video
        for raw in ops.media_paths(project):
            _path_of(raw)
        roots = [str(Path(video).parent)] if video else []
        tid = safe_task_id(body.task_id, "task_agent") if body.task_id else None
        progress = (lambda data: sync_broadcast(tid, data)) if tid else None
        try:
            result = run(project, body.duration, video or None, body.message, history=body.history,
                         with_frame=body.with_frame, roots=roots or None, root=mem, progress=progress, resolve_media=_path_of)
        except agent.AgentError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except clients.ProviderCallError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        turn = {"id": "t_" + uuid.uuid4().hex[:10], "created": time.time(), "message": body.message,
                "video_path": str(video or ""), "duration": float(body.duration or 0.0), "applied_draft": None, **result}
        with _lock:
            _store_turn(turn)
        return _view(turn, with_project=True)

    @api.get("/api/agent/turns/{turn_id}")
    def get_turn(turn_id: str) -> Dict[str, Any]:
        return _view(_load_turn(turn_id), with_project=True)

    @api.post("/api/agent/turn/{turn_id}/apply")
    def apply_turn(turn_id: str) -> Dict[str, Any]:
        """Save the turn's project as a draft in drafts.py's own format, so GET /api/drafts/{id} serves it."""
        owner_only()
        data = _load_turn(turn_id)
        project = data.get("after")
        if not isinstance(project, dict):
            raise HTTPException(status_code=422, detail="This turn has no project to save")
        now = time.time()
        draft = {"id": f"d_{uuid.uuid4().hex[:10]}",
                 "name": "Agent: " + " ".join(str(data.get("message") or "edit").split())[:60],
                 "video_path": data.get("video_path") or str(project.get("video") or ""),
                 "created": now, "updated": now, "duration": float(data.get("duration") or 0.0),
                 "summary": _summary(project), "project": project}
        drafts_dir.mkdir(parents=True, exist_ok=True)
        path = drafts_dir / f"{draft['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        data["applied_draft"] = draft["id"]
        with _lock:
            _store_turn(data)
        return {"draft_id": draft["id"], "name": draft["name"], "summary": draft["summary"]}

    @api.post("/api/agent/turn/{turn_id}/discard")
    def discard_turn(turn_id: str) -> Dict[str, Any]:
        owner_only()
        _load_turn(turn_id)
        with _lock:
            try:
                (turns_dir / f"{turn_id}.json").unlink()
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="No such turn")
        return {"ok": True}

    @api.get("/api/agent/memory")
    def get_memory(video: str = "") -> Dict[str, Any]:
        if not video:
            return {"video": "", "items": []}
        return {"video": video, "items": memory.recall(video, limit=100, root=mem)}

    @api.delete("/api/agent/memory")
    def clear_memory(video: str, line: Optional[str] = None) -> Dict[str, Any]:
        owner_only()
        if not video:
            raise HTTPException(status_code=422, detail="Name the video whose memory to forget")
        return {"ok": True, "removed": memory.forget(video, line, root=mem)}

    # ── covers ────────────────────────────────────────────────────────────────────────────────────────
    def _cover_path(cover_id: str) -> Path:
        """Where a drawn cover lives, refusing anything that is not one of the ids this router made itself."""
        if not COVER_RE.match(cover_id or ""):
            raise HTTPException(status_code=404, detail="No such cover")
        path = covers_dir / f"{cover_id}.png"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="No such cover")
        return path

    @api.post("/api/agent/cover")
    def make_cover(body: CoverBody) -> Dict[str, Any]:
        """Draw a cover and keep it under `cache/agent/covers`, where the media endpoint can serve it."""
        owner_only()
        words = " ".join(str(body.headline or "").split())
        if not words:
            raise HTTPException(status_code=422, detail="Write the headline first")
        cover = {"id": "c_" + uuid.uuid4().hex[:10], "headline": words, "kicker": " ".join(str(body.kicker or "").split()),
                 "accent": body.accent if body.accent in thumb.TONES else "anar"}
        for key in ("brand", "tagline"):
            if getattr(body, key):
                cover[key] = getattr(body, key)
        path = covers_dir / f"{cover['id']}.png"
        try:
            thumb.render(cover, path)
        except thumb.CoverError as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        return {**cover, "path": str(path), "url": ops.media_url(str(path)), "width": thumb.W, "height": thumb.H}

    @api.post("/api/agent/cover/plan")
    def plan_cover(body: BriefBody) -> Dict[str, Any]:
        """Candidate headlines for a brief; an empty list means no model answered, so write the words yourself."""
        owner_only()
        brief = " ".join(str(body.brief or "").split())
        if not brief:
            raise HTTPException(status_code=422, detail="Describe the video first")
        return {"brief": brief, "plans": thumb.plan(brief, count=body.count)}

    @api.get("/api/agent/site")
    def site_state() -> Dict[str, Any]:
        return {"site": publisher.origin, "signed_in": publisher.signed_in()}

    @api.post("/api/agent/site/code")
    def site_code(body: CodeBody) -> Dict[str, Any]:
        owner_only()
        try:
            return {"ok": True, "reply": publisher.request_code(body.email)}
        except covers.SiteError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @api.post("/api/agent/site/verify")
    def site_verify(body: VerifyBody) -> Dict[str, Any]:
        owner_only()
        try:
            publisher.verify_code(body.email, body.code)
        except covers.SiteError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "signed_in": publisher.signed_in()}

    @api.post("/api/agent/site/signout")
    def site_signout() -> Dict[str, Any]:
        owner_only()
        publisher.forget()
        return {"ok": True, "signed_in": False}

    @api.post("/api/agent/cover/{cover_id}/upload")
    def upload_cover(cover_id: str, body: UploadBody) -> Dict[str, Any]:
        """Publish a drawn cover to the website's media library and answer with the media id."""
        owner_only()
        path = _cover_path(cover_id)
        try:
            sent = publisher.upload_image(path, name=body.name)
        except covers.SiteError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "cover_id": cover_id, "media": sent, "site": publisher.origin}

    return api
