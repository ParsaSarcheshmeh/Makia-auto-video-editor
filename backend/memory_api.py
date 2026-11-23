# -*- coding: utf-8 -*-
"""HTTP endpoints for the learning memory (learn.py).

    GET    /api/memory                         the corrections learned so far and the remembered settings
    POST   /api/memory/learn                   {before, after}      note the wording fixes that turn one text into the other
    POST   /api/memory/corrections             {wrong, right}       add one by hand (pinned: always applied)
    PUT    /api/memory/corrections/{id}        {enabled?, pinned?, inflect?, wrong?, right?}
    DELETE /api/memory/corrections/{id}
    POST   /api/memory/apply                   {captions}           the captions with every learned fix applied, and what changed
    POST   /api/memory/prefs                   {settings}           remember small settings
    POST   /api/memory/subtitle-edit           {kind, before, after, prev, next, video}   note a subtitle added, deleted, changed, split or joined
    GET    /api/memory/notes                   the notebook of those edits: reasons, and the rules drawn from them (subtitle_notes.py)
    POST   /api/memory/notes/review            explain the waiting edits now and rewrite the rules (when the graphics card is free)
    PUT    /api/memory/notes/rules/{id}        {on}                 switch a rule on or off
    DELETE /api/memory/notes/{id}              forget one rule or one note
    GET    /api/memory/pictures                the pictures kept in reviews, which later videos reuse (auto/gallery.py)
    DELETE /api/memory/pictures/{name}         forget one kept picture ("all": every kept and every refused one)

Changing the memory is for the owner only (guests on the home network can read it, not write it).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

import learn
import said
import subtitle_notes


class LearnBody(BaseModel):
    before: str
    after: str


class PairBody(BaseModel):
    wrong: str
    right: str


class ChangeBody(BaseModel):
    enabled: bool | None = None
    pinned: bool | None = None
    inflect: bool | None = None
    wrong: str | None = None
    right: str | None = None


class ApplyBody(BaseModel):
    captions: List[Dict[str, Any]]


class PlaceBody(BaseModel):
    video_path: str
    words: List[Dict[str, Any]]          # the subtitle's words in the media file's seconds: id, text, start, end
    new_ids: List[str]
    remember: bool = True


class EditBody(BaseModel):
    kind: str
    before: str = ""
    after: str = ""
    prev: str = ""
    next: str = ""
    video: str = ""


class OnBody(BaseModel):
    on: bool


class PrefsBody(BaseModel):
    settings: Dict[str, Any]


def build_router(*, owner_only: Callable[[], None], resolve_media_path: Callable[[str], Any] = None) -> APIRouter:
    api = APIRouter()

    @api.get("/api/memory")
    def memory() -> Dict[str, Any]:
        return learn.listing()

    @api.post("/api/memory/learn")
    def learn_edit(body: LearnBody) -> Dict[str, Any]:
        owner_only()
        return {"learned": [learn.public(e) for e in learn.learn(body.before, body.after)]}

    @api.post("/api/memory/corrections")
    def add(body: PairBody) -> Dict[str, Any]:
        owner_only()
        try:
            return learn.add_manual(body.wrong, body.right)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @api.put("/api/memory/corrections/{entry_id}")
    def change(entry_id: str, body: ChangeBody) -> Dict[str, Any]:
        owner_only()
        try:
            return learn.update(entry_id, body.model_dump(exclude_none=True))
        except KeyError:
            raise HTTPException(status_code=404, detail="No such correction")

    @api.delete("/api/memory/corrections/{entry_id}")
    def delete(entry_id: str) -> Dict[str, Any]:
        owner_only()
        if not learn.remove(entry_id):
            raise HTTPException(status_code=404, detail="No such correction")
        return {"ok": True}

    @api.post("/api/memory/apply")
    def apply(body: ApplyBody) -> Dict[str, Any]:
        captions, changes = learn.apply_to_captions(body.captions)
        return {"captions": captions, "changes": changes}

    @api.post("/api/memory/place")
    def place(body: PlaceBody) -> Dict[str, Any]:
        """Find the words the user just added to a subtitle in the sound, and remember them for this video."""
        owner_only()
        video = resolve_media_path(body.video_path)
        words = [{"id": str(w.get("id")), "text": str(w.get("text", "")), "start": float(w.get("start", 0)), "end": float(w.get("end", 0))} for w in body.words][:60]
        found = said.place(video, words, body.new_ids)
        timed = {p["id"]: p for p in found["words"]}
        final = [{**w, **{k: timed[w["id"]][k] for k in ("start", "end")}} if w["id"] in timed else w for w in words]
        found["remembered"] = said.remember(video, final, body.new_ids) if body.remember else 0
        return found

    @api.post("/api/memory/prefs")
    def prefs(body: PrefsBody) -> Dict[str, Any]:
        owner_only()
        return learn.set_prefs(body.settings)

    @api.post("/api/memory/subtitle-edit")
    def subtitle_edit(body: EditBody) -> Dict[str, Any]:
        owner_only()
        try:
            return {"note": subtitle_notes.record(body.kind, body.before, body.after, body.prev, body.next, body.video)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @api.get("/api/memory/notes")
    def notes() -> Dict[str, Any]:
        return subtitle_notes.listing()

    @api.post("/api/memory/notes/review")
    def notes_review(background: BackgroundTasks) -> Dict[str, Any]:
        """Explain the waiting edits now instead of at the next idle moment, and rewrite the rules from whatever is explained."""
        owner_only()
        from auto import jobs

        waiting = len(subtitle_notes.pending())
        free = not jobs.running() and not jobs.gpu_busy()

        def work() -> None:
            def both() -> None:
                while subtitle_notes.pending() and subtitle_notes.review():
                    pass
                subtitle_notes.compact(force=True)

            jobs.run_light(both)

        if free:
            background.add_task(work)
        return {"waiting": waiting, "started": free}

    @api.put("/api/memory/notes/rules/{rule_id}")
    def notes_rule(rule_id: str, body: OnBody) -> Dict[str, Any]:
        owner_only()
        if not subtitle_notes.set_rule(rule_id, body.on):
            raise HTTPException(status_code=404, detail="No such rule")
        return {"ok": True}

    @api.delete("/api/memory/notes/{item_id}")
    def notes_remove(item_id: str) -> Dict[str, Any]:
        owner_only()
        if not subtitle_notes.remove(item_id):
            raise HTTPException(status_code=404, detail="No such rule or note")
        return {"ok": True}

    @api.get("/api/memory/pictures")
    def pictures() -> Dict[str, Any]:
        from auto import gallery

        return gallery.overview()

    @api.delete("/api/memory/pictures/{name}")
    def pictures_forget(name: str) -> Dict[str, Any]:
        owner_only()
        from auto import gallery

        if name != "all" and not name.isalnum():
            raise HTTPException(status_code=404, detail="No such picture")
        return {"ok": True, "removed": gallery.forget("" if name == "all" else name)}

    return api
