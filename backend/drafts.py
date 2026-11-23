# -*- coding: utf-8 -*-
"""
drafts.py — named saves of a project, kept on the computer.

A draft is everything the editor holds for one video (subtitles, pictures, titles, sounds, the clips and every setting) plus
a name. The browser keeps an automatic copy per video; drafts are the saves you make on purpose: several per video, they
survive clearing the browser, and one can be opened later to carry on where you stopped.

    GET    /api/drafts              the drafts, newest first (no project data)
    POST   /api/drafts              {name, video_path, project, duration}            -> the new draft
    GET    /api/drafts/{id}         the draft with its project, and which files it needs that are gone
    PUT    /api/drafts/{id}         {name?, project?, video_path?, duration?}        -> the updated draft
    DELETE /api/drafts/{id}

Each draft is one JSON file in `drafts/`, written to a temporary name first and moved into place, so a crash while saving
never leaves half a draft. The project is stored as given (the editor decides what is in it); only its size is limited.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

MAX_BYTES = 30 * 1024 * 1024
ID_RE = re.compile(r"^d_[a-f0-9]{10}$")


class DraftBody(BaseModel):
    name: Optional[str] = None
    video_path: Optional[str] = None
    project: Optional[Dict[str, Any]] = None
    duration: Optional[float] = None


def _clean_name(raw: Optional[str], fallback: str) -> str:
    name = " ".join(str(raw or "").split())[:80]
    return name or fallback


def _paths_in(project: Dict[str, Any], video_path: str) -> List[str]:
    """Every file a project points to, so a draft can say which of them are gone."""
    found = {video_path} if video_path else set()
    edit = project.get("edit") or {}
    for group in (edit.get("clips"), project.get("overlays"), project.get("tracks"), project.get("media")):
        for item in group or []:
            p = item.get("path") if isinstance(item, dict) else None
            if isinstance(p, str) and p:
                found.add(p)
    return sorted(found)


def build_router(*, owner_only: Callable[[], None], drafts_dir: Path) -> APIRouter:
    api = APIRouter()

    def file_of(draft_id: str) -> Path:
        if not ID_RE.match(draft_id):
            raise HTTPException(status_code=404, detail="No such draft")
        return drafts_dir / f"{draft_id}.json"

    def read(draft_id: str) -> Dict[str, Any]:
        path = file_of(draft_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="No such draft")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise HTTPException(status_code=422, detail="This draft is damaged")

    def write(data: Dict[str, Any]) -> None:
        text = json.dumps(data, ensure_ascii=False)
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="This project is too big to save as a draft")
        drafts_dir.mkdir(parents=True, exist_ok=True)
        path = file_of(data["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    def meta(data: Dict[str, Any]) -> Dict[str, Any]:
        return {k: data.get(k) for k in ("id", "name", "video_path", "created", "updated", "duration", "summary")}

    def summary(project: Dict[str, Any]) -> Dict[str, int]:
        edit = project.get("edit") or {}
        return {"clips": len(edit.get("clips") or []), "subtitles": len(project.get("captions") or []), "pictures": len(project.get("overlays") or []),
                "titles": len(project.get("texts") or []), "sounds": len(project.get("tracks") or [])}

    @api.get("/api/drafts")
    def list_drafts() -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for path in drafts_dir.glob("d_*.json") if drafts_dir.is_dir() else []:
            try:
                out.append(meta(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError):
                continue
        return sorted(out, key=lambda d: d.get("updated") or 0, reverse=True)

    @api.post("/api/drafts")
    def create_draft(body: DraftBody) -> Dict[str, Any]:
        owner_only()
        if body.project is None:
            raise HTTPException(status_code=422, detail="Nothing to save")
        now = time.time()
        data = {"id": f"d_{uuid.uuid4().hex[:10]}", "name": _clean_name(body.name, time.strftime("Draft %d %b %H:%M", time.localtime(now))), "video_path": body.video_path or "",
                "created": now, "updated": now, "duration": float(body.duration or 0), "summary": summary(body.project), "project": body.project}
        write(data)
        return meta(data)

    @api.get("/api/drafts/{draft_id}")
    def get_draft(draft_id: str) -> Dict[str, Any]:
        data = read(draft_id)
        missing = [p for p in _paths_in(data.get("project") or {}, data.get("video_path") or "") if not Path(p).exists()]
        return {**data, "missing": missing}

    @api.put("/api/drafts/{draft_id}")
    def update_draft(draft_id: str, body: DraftBody) -> Dict[str, Any]:
        owner_only()
        data = read(draft_id)
        if body.name is not None:
            data["name"] = _clean_name(body.name, data["name"])
        if body.project is not None:
            data["project"] = body.project
            data["summary"] = summary(body.project)
        if body.video_path is not None:
            data["video_path"] = body.video_path
        if body.duration is not None:
            data["duration"] = float(body.duration)
        data["updated"] = time.time()
        write(data)
        return meta(data)

    @api.delete("/api/drafts/{draft_id}")
    def delete_draft(draft_id: str) -> Dict[str, Any]:
        owner_only()
        path = file_of(draft_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="No such draft")
        path.unlink()
        return {"ok": True}

    return api
