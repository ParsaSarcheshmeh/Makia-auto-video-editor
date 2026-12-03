"""HTTP endpoints for the AI hub and every AI feature.

`build_router(...)` receives the few helpers it needs from the main API
(progress broadcast, path checks, the owner check) so this file never imports
`api.py` back.

Who may do what:
    owner (this laptop)   everything;
    family on the Wi-Fi   run AI features, read the overview (never any key),
                          but not change providers, routes, downloads or prefs.

Long jobs follow the studio's usual pattern: the POST returns `{task_id}`
immediately and progress/results arrive on the `/ws/progress/<task_id>`
WebSocket (`{stage, percent, done, result | error}`).
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import socket
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

import custom_fx
import effects
from . import (catalog, clients, download, effects_ai, hf, ideas as ideas_mod, image as image_mod, improve,
               install, llm, machine, music, router as route, runtimes, store, subtitles,
               transcribe as transcribe_mod, vision)

log = logging.getLogger("ai")

TASK_INFO: Dict[str, Dict[str, str]] = {
    "transcribe": {"label": "Speech to text", "group": "Subtitles", "hint": "Turns the voice in your video into captions."},
    "verify": {"label": "Check & fix text", "group": "Subtitles", "hint": "Finds recognition mistakes and proposes fixes."},
    "emphasis": {"label": "Highlight words", "group": "Subtitles", "hint": "Chooses which words to emphasize in the captions."},
    "translate": {"label": "Translation", "group": "Subtitles", "hint": "Translates captions into another language."},
    "music": {"label": "Music generation", "group": "Create", "hint": "Makes instrumental background music from a description."},
    "vision": {"label": "Video understanding", "group": "Analyze", "hint": "Looks at frames and writes an editing brief."},
    "ideas": {"label": "Ideas & suggestions", "group": "Create", "hint": "Video ideas, titles, hashtags and music suggestions."},
    "effects": {"label": "Effect creator", "group": "Create", "hint": "Turns a description into a look and effects recipe."},
    "image": {"label": "Image generation", "group": "Create", "hint": "Draws pictures to use as layers, covers or thumbnails."},
    "autoedit": {"label": "Auto Edit brain", "group": "Auto Edit", "hint": "Reads, corrects and writes the Persian (subtitles, chapter titles) and judges every picture. Needs a model that can see."},
    "watch": {"label": "Watching the video", "group": "Auto Edit", "hint": "Finds when something is seen in the footage (reaching for the camera, fixing clothes, looking away, showing an object), so Auto Edit can trim it, flag it or keep pictures off it. TimeLens2 2B does this; it sees frames, not sound."},
    "plan": {"label": "Auto Edit planner", "group": "Auto Edit", "hint": "Thinks through the edit: where pictures and zooms go and how long each stays. Qwen3.5 4B (it reasons before it answers) does this; Gemma plans when it is not installed."},
    "agent": {"label": "Chat editing agent", "group": "Chat", "hint": "Edits the open project from a conversation: zooms, trim, pictures, titles, captions, music. It calls editing tools and checks every change, so it needs a model that supports tool calls and sees pictures."},
    "thumbtext": {"label": "Thumbnail wording", "group": "Create", "hint": "Writes the short, punchy words that go on a thumbnail and the title that goes with it."},
}

_gateway_fails: Dict[str, List[float]] = {}


class SetupBody(BaseModel):
    ids: List[str] = []


class ProviderBody(BaseModel):
    name: Optional[str] = None
    protocol: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    headers: Optional[Dict[str, str]] = None
    verify_tls: Optional[bool] = None
    timeout: Optional[float] = None
    enabled: Optional[bool] = None
    notes: Optional[str] = None


class RouteBody(BaseModel):
    source: str = "auto"
    provider_id: str = ""
    model: str = ""
    local_model: str = ""
    fallback: str = ""


class PrefsBody(BaseModel):
    keep_alive_min: Optional[int] = None
    serve_enabled: Optional[bool] = None
    rotate_serve_key: Optional[bool] = None


class SubtitleBody(BaseModel):
    captions: List[Dict[str, Any]]
    language: str = "fa"
    task_id: Optional[str] = None

class VerifyBody(SubtitleBody):
    scope: str = "flagged"

class FixesBody(BaseModel):
    captions: List[Dict[str, Any]]
    fixes: List[Dict[str, str]]

class EmphasizeBody(SubtitleBody):
    mode: str = "auto"
    density: float = 0.35
    colorize: bool = False
    replace: bool = False
    video_path: Optional[str] = None

class TranslateBody(BaseModel):
    captions: List[Dict[str, Any]]
    source: str = "fa"
    target: str = "en"
    task_id: Optional[str] = None

class MusicBody(BaseModel):
    caption: str = ""
    mood: str = ""
    duration: float = 60
    bpm: int = 0
    key: str = ""
    seed: int = -1
    variations: int = 1
    task_id: Optional[str] = None

class MusicSuggestBody(BaseModel):
    brief: Optional[Dict[str, Any]] = None
    analysis: Optional[Dict[str, Any]] = None
    transcript: str = ""
    language: str = "en"

class VisionBody(BaseModel):
    video_path: str
    duration: float = 0
    language: str = "en"
    frames: int = 8
    transcript: str = ""
    analysis: Optional[Dict[str, Any]] = None
    task_id: Optional[str] = None

class IdeasBody(BaseModel):
    topic: str
    platform: str = "tiktok"
    tone: str = ""
    language: str = "en"
    count: int = 4
    audience: str = ""
    context: str = ""
    task_id: Optional[str] = None

class ExpandBody(BaseModel):
    idea: Dict[str, Any]
    language: str = "en"
    platform: str = "tiktok"
    task_id: Optional[str] = None

class PackBody(BaseModel):
    brief: Optional[Dict[str, Any]] = None
    transcript: str = ""
    platform: str = "tiktok"
    language: str = "en"
    task_id: Optional[str] = None

class EffectCreateBody(BaseModel):
    prompt: str
    language: str = "en"
    task_id: Optional[str] = None

class EffectPreviewBody(BaseModel):
    video_path: str
    time: float = 0.0
    recipe: Dict[str, Any]

class EffectSaveBody(BaseModel):
    recipe: Dict[str, Any]
    name: str = ""
    id: str = ""

class ImageBody(BaseModel):
    prompt: str
    aspect: str = "square"
    quality: str = "standard"
    seed: int = -1
    negative: str = ""
    improve_prompt: bool = False
    language: str = "en"
    task_id: Optional[str] = None

class ImproveBody(BaseModel):
    video_path: str
    ops: Dict[str, Any]
    task_id: Optional[str] = None

class RecommendBody(BaseModel):
    video_path: str
    brief: Optional[Dict[str, Any]] = None
    analysis: Optional[Dict[str, Any]] = None


class HfSearchBody(BaseModel):
    query: str = ""
    section: str = ""
    author: str = ""
    gguf_only: bool = False
    limit: int = 25


class HfInstallBody(BaseModel):
    repo: str
    choice: str = ""
    files: List[str] = []          # older clients named the file instead of the quantization
    section: str = ""
    context: int = 0
    thinking: Optional[bool] = None


def build_router(*, sync_broadcast: Callable, safe_task_id: Callable, resolve_media_path: Callable[[str], Path],
                 owner_only: Callable[[], None], uploads_dir: Path, cache_dir: Path, port: int) -> APIRouter:
    api = APIRouter()

    # ── helpers ──────────────────────────────────────────────
    def friendly(exc: Exception) -> str:
        known = (route.NoRoute, clients.ProviderCallError, runtimes.EngineError, improve.ImproveError, store.ProviderError,
                 ValueError, KeyError)
        if isinstance(exc, known):
            return str(exc.args[0] if isinstance(exc, KeyError) and exc.args else exc)
        log.exception("AI task failed")
        return f"Something went wrong: {exc}"

    def start_task(background: BackgroundTasks, task_id: Optional[str], prefix: str, fn: Callable[[Callable], Any]) -> Dict[str, Any]:
        tid = safe_task_id(task_id, prefix)

        def worker() -> None:
            try:
                result = fn(lambda data: sync_broadcast(tid, data))
                sync_broadcast(tid, {"stage": "completed", "percent": 100.0, "done": True, "result": result})
            except Exception as exc:
                sync_broadcast(tid, {"stage": "error", "error": friendly(exc), "done": True})

        background.add_task(worker)
        return {"task_id": tid, "status": "started"}

    def wav_for(video_path: Optional[str]) -> Optional[Path]:
        """The cached 16 kHz wav of a video (for word loudness), if it exists."""
        if not video_path:
            return None
        try:
            p = resolve_media_path(video_path)
        except HTTPException:
            return None
        from transcriber import audio_cache_path
        wav = audio_cache_path(p, cache_dir)
        return wav if wav.is_file() else None

    # ── overview ─────────────────────────────────────────────
    @api.get("/api/ai/overview")
    def overview(request: Request) -> Dict[str, Any]:
        routes = store.get_routes()
        providers = store.list_providers()
        status = catalog.status()
        installed = {m["id"] for m in status["models"] if m["installed"]}
        tasks = []
        for tid, info in TASK_INFO.items():
            tasks.append({
                "id": tid, **info, "route": routes.get(tid, {}),
                "current": route.describe(tid, None),
                "providers": [p["id"] for p in providers if tid in p["tasks"]],
                "local": [m["id"] for m in status["models"] if tid in m["tasks"] and m["id"] in installed],
                "candidates": [m["id"] for m in status["models"] if tid in m["tasks"]],
            })
        prefs = store.get_prefs()
        owner = not _is_guest()
        gateway_urls = [f"http://{ip}:{port}/ai/v1" for ip in _lan_ips()] if prefs.get("serve_enabled") and owner else []
        return {
            "machine": status["machine"], "models": status["models"], "providers": providers, "tasks": tasks,
            "runtime": runtimes.status(), "downloads": download.active(), "improve": improve.engines(),
            "prefs": {"keep_alive_min": prefs.get("keep_alive_min", 5), "serve_enabled": bool(prefs.get("serve_enabled")),
                      "serve_key": prefs.get("serve_key", "") if owner else "", "serve_urls": gateway_urls},
            "is_owner": owner,
        }

    def _is_guest() -> bool:
        try:
            owner_only()
            return False
        except HTTPException:
            return True

    def _lan_ips() -> List[str]:
        import sharing
        try:
            return sharing.lan_addresses()
        except Exception:
            return []

    # ── providers ────────────────────────────────────────────
    @api.post("/api/ai/providers")
    def provider_add(body: ProviderBody) -> Dict[str, Any]:
        owner_only()
        try:
            return store.add_provider(body.model_dump(exclude_none=True))
        except store.ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @api.put("/api/ai/providers/{provider_id}")
    def provider_update(provider_id: str, body: ProviderBody) -> Dict[str, Any]:
        owner_only()
        try:
            return store.update_provider(provider_id, body.model_dump(exclude_none=True))
        except store.ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @api.delete("/api/ai/providers/{provider_id}")
    def provider_delete(provider_id: str) -> Dict[str, Any]:
        owner_only()
        store.delete_provider(provider_id)
        return {"ok": True}

    def _conn_from(body: ProviderBody, provider_id: str = "") -> clients.Conn:
        """Connection for a test: saved provider, optionally overridden by unsaved form values."""
        base = store.get_provider(provider_id) if provider_id else None
        merged = {**(base or {}), **body.model_dump(exclude_none=True)}
        protocol = merged.get("protocol", "openai")
        url = store.normalize_url(merged.get("base_url", ""), protocol)
        return clients.Conn(base_url=url, api_key=merged.get("api_key", ""), headers=merged.get("headers") or {},
                            verify_tls=merged.get("verify_tls", True), timeout=float(merged.get("timeout", 30)),
                            protocol=protocol, label=merged.get("name", ""))

    @api.post("/api/ai/providers/test")
    def provider_test(body: ProviderBody, provider_id: str = "") -> Dict[str, Any]:
        """Check an address (and key) works, before or after saving."""
        owner_only()
        try:
            return clients.probe(_conn_from(body, provider_id))
        except store.ProviderError as exc:
            return {"ok": False, "ms": 0, "models": [], "message": str(exc)}

    @api.put("/api/ai/routes/{task}")
    def route_set(task: str, body: RouteBody) -> Dict[str, Any]:
        owner_only()
        try:
            return store.set_route(task, body.model_dump())
        except store.ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @api.put("/api/ai/prefs")
    def prefs_set(body: PrefsBody) -> Dict[str, Any]:
        owner_only()
        prefs = store.set_prefs(body.model_dump(exclude_none=True))
        return {"keep_alive_min": prefs["keep_alive_min"], "serve_enabled": prefs["serve_enabled"]}

    # ── local models ─────────────────────────────────────────
    @api.get("/api/ai/models")
    def models_status() -> Dict[str, Any]:
        return catalog.status()

    @api.post("/api/ai/models/{model_id}/install")
    def model_install(model_id: str) -> Dict[str, Any]:
        owner_only()
        try:
            return catalog.install(model_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown model")
        except ValueError as exc:          # something to build that needs a program this computer lacks: the message says which
            raise HTTPException(status_code=400, detail=str(exc))

    # ── first-time setup: everything a new computer needs, one button (setup.py) ──
    @api.get("/api/setup/plan")
    def setup_plan(language: str = "en") -> Dict[str, Any]:
        from . import setup

        return setup.plan("".join(c for c in language if c.isalnum() or c == "-")[:8])

    @api.post("/api/setup/install")
    def setup_install(body: SetupBody) -> Dict[str, Any]:
        owner_only()
        from . import setup

        return setup.install([str(i)[:120] for i in body.ids[:40]])

    @api.post("/api/setup/stop")
    def setup_stop() -> Dict[str, Any]:
        owner_only()
        from . import setup

        setup.stop()
        return {"ok": True}

    @api.post("/api/ai/models/{model_id}/cancel")
    def model_cancel(model_id: str) -> Dict[str, Any]:
        owner_only()
        download.cancel(model_id)
        return {"ok": True}

    @api.delete("/api/ai/models/{model_id}")
    def model_remove(model_id: str) -> Dict[str, Any]:
        owner_only()
        try:
            return {"freed_bytes": catalog.remove(model_id)}
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown model")

    # ── the Hugging Face browser ─────────────────────────────
    @api.get("/api/ai/hf/sections")
    def hf_sections() -> Dict[str, Any]:
        return {"sections": hf.SECTIONS}

    @api.post("/api/ai/hf/search")
    def hf_search(body: HfSearchBody) -> Dict[str, Any]:
        return hf.search(body.query, limit=max(1, min(body.limit, 60)), section=body.section,
                         author=body.author, gguf_only=body.gguf_only)

    @api.get("/api/ai/hf/model")
    def hf_model(repo: str) -> Dict[str, Any]:
        info = hf.model_info(repo, disk_free_gb=machine.profile(str(catalog.MODELS_DIR))["disk_free_gb"])
        if not info.get("ok"):
            raise HTTPException(status_code=404, detail=info.get("error", "Not found"))
        return info

    @api.get("/api/ai/hf/ladder")
    def hf_ladder() -> Dict[str, Any]:
        """Every family's release ladder, as the hub currently serves it."""
        return {"ladders": hf.refresh_ladders(),
                "families": [{"key": f.key, "note": f.note, "sizes": list(f.sizes)} for f in hf.FAMILIES]}

    @api.get("/api/ai/hf/siblings")
    def hf_siblings(repo: str) -> Dict[str, Any]:
        return hf.siblings(repo)

    @api.get("/api/ai/hf/upgrades")
    def hf_upgrades() -> Dict[str, Any]:
        return {"upgrades": install.upgrades()}

    @api.get("/api/ai/hf/installed")
    def hf_installed() -> Dict[str, Any]:
        return {"models": install.entries()}

    @api.post("/api/ai/hf/install")
    def hf_install(body: HfInstallBody) -> Dict[str, Any]:
        owner_only()
        # The client may name the quantization ("UD-Q4_K_XL") or, from an older
        # page, one file of it; either resolves to the same complete group.
        choice = body.choice or (body.files[0] if body.files else "")
        try:
            return install.add(body.repo, choice, section=body.section,
                               context=body.context, thinking=body.thinking,
                               disk_free_gb=machine.profile(str(catalog.MODELS_DIR))["disk_free_gb"])
        except install.InstallError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            log.warning("hf install failed for %s: %s", body.repo, exc)
            raise HTTPException(status_code=502, detail=f"Hugging Face could not be reached: {exc}")

    @api.delete("/api/ai/hf/install")
    def hf_uninstall(repo: str) -> Dict[str, Any]:
        owner_only()
        try:
            return install.remove(repo)
        except KeyError:
            raise HTTPException(status_code=404, detail="That model is not installed")

    @api.post("/api/ai/runtime/stop")
    def runtime_stop() -> Dict[str, Any]:
        owner_only()
        runtimes.stop_all()
        runtimes.release_whisper()
        return {"ok": True}

    # ── subtitles ────────────────────────────────────────────


    @api.get("/api/ai/languages")
    def languages() -> List[Dict[str, str]]:
        return [{"code": c, "name": n} for c, n in subtitles.LANG_NAMES.items()]

    @api.post("/api/ai/subtitles/check")
    def subtitles_check(body: SubtitleBody) -> Dict[str, Any]:
        """Model-free checks only: instant, no GPU."""
        return {"flags": subtitles.check_captions(body.captions, body.language)}

    @api.post("/api/ai/subtitles/verify")
    def subtitles_verify(body: VerifyBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, body.task_id, "task_verify",
                          lambda cb: subtitles.verify(body.captions, body.language, scope=body.scope, progress=cb))

    @api.post("/api/ai/subtitles/apply-fixes")
    def subtitles_apply(body: FixesBody) -> Dict[str, Any]:
        return {"captions": subtitles.apply_fixes(body.captions, body.fixes)}

    @api.post("/api/ai/subtitles/emphasize")
    def subtitles_emphasize(body: EmphasizeBody, background: BackgroundTasks) -> Dict[str, Any]:
        wav = wav_for(body.video_path)
        return start_task(background, body.task_id, "task_emph",
                          lambda cb: subtitles.emphasize(body.captions, body.language, mode=body.mode, density=body.density,
                                                         colorize=body.colorize, replace=body.replace, wav=wav, progress=cb))

    @api.post("/api/ai/subtitles/translate")
    def subtitles_translate(body: TranslateBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, body.task_id, "task_translate",
                          lambda cb: subtitles.translate(body.captions, body.source, body.target, progress=cb))

    # ── music ────────────────────────────────────────────────


    @api.get("/api/ai/music/moods")
    def music_moods() -> List[Dict[str, Any]]:
        return music.moods_public()

    @api.post("/api/ai/music/generate")
    def music_generate(body: MusicBody, background: BackgroundTasks) -> Dict[str, Any]:
        def job(cb: Callable) -> Dict[str, Any]:
            tracks = music.generate(body.caption, body.duration, uploads_dir, bpm=body.bpm, key=body.key, seed=body.seed,
                                    variations=body.variations, mood_id=body.mood, progress=cb)
            return {"tracks": tracks}
        return start_task(background, body.task_id, "task_music", job)

    @api.post("/api/ai/music/suggest")
    def music_suggest(body: MusicSuggestBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, None, "task_msuggest",
                          lambda cb: ideas_mod.suggest_music(body.brief, body.analysis, body.transcript, body.language))

    # ── video understanding ──────────────────────────────────

    @api.post("/api/ai/vision/analyze")
    def vision_analyze(body: VisionBody, background: BackgroundTasks) -> Dict[str, Any]:
        video = resolve_media_path(body.video_path)
        return start_task(background, body.task_id, "task_vision",
                          lambda cb: vision.read_video(video, body.duration or 0.0, language=body.language, frame_count=body.frames,
                                                       transcript=body.transcript, analysis=body.analysis, progress=cb))

    # ── ideas ────────────────────────────────────────────────


    @api.get("/api/ai/ideas/platforms")
    def ideas_platforms() -> List[Dict[str, str]]:
        return [{"id": k, "label": v.split(":")[0]} for k, v in ideas_mod.PLATFORMS.items()]

    @api.post("/api/ai/ideas")
    def ideas_run(body: IdeasBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, body.task_id, "task_ideas", lambda cb: {"ideas": ideas_mod.ideas(
            body.topic, body.platform, body.tone, body.language, body.count, body.audience, body.context)})

    @api.post("/api/ai/ideas/expand")
    def ideas_expand(body: ExpandBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, body.task_id, "task_expand", lambda cb: ideas_mod.expand_idea(body.idea, body.language, body.platform))

    @api.post("/api/ai/pack")
    def ideas_pack(body: PackBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, body.task_id, "task_pack",
                          lambda cb: ideas_mod.content_pack(body.brief or {}, body.transcript, body.platform, body.language))

    # ── effects ──────────────────────────────────────────────


    @api.get("/api/ai/effects/nodes")
    def effect_nodes() -> List[Dict[str, Any]]:
        return custom_fx.catalog()

    @api.post("/api/ai/effects/create")
    def effect_create(body: EffectCreateBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, body.task_id, "task_fxcreate", lambda cb: effects_ai.create(body.prompt, body.language))

    @api.post("/api/ai/effects/preview")
    def effect_preview(body: EffectPreviewBody) -> Dict[str, Any]:
        video = resolve_media_path(body.video_path)
        import hashlib
        import json
        key = hashlib.sha1((str(video) + f"{body.time:.2f}" + json.dumps(effects_ai.sanitize(body.recipe), sort_keys=True)).encode()).hexdigest()[:12]
        out = cache_dir / f"fxpreview_{key}.jpg"
        try:
            if not out.is_file():
                effects_ai.preview_frame(video, body.time, body.recipe, out)
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return {"path": str(out), "url": f"/api/media/stream?path={quote(str(out))}"}

    @api.get("/api/ai/effects/saved")
    def effect_saved() -> List[Dict[str, Any]]:
        return effects_ai.list_saved()

    @api.post("/api/ai/effects/saved")
    def effect_save(body: EffectSaveBody) -> Dict[str, Any]:
        return effects_ai.save(body.recipe, body.name, body.id)

    @api.delete("/api/ai/effects/saved/{saved_id}")
    def effect_delete(saved_id: str) -> Dict[str, Any]:
        effects_ai.delete_saved(saved_id)
        return {"ok": True}

    # ── images ───────────────────────────────────────────────

    @api.post("/api/ai/image/generate")
    def image_generate(body: ImageBody, background: BackgroundTasks) -> Dict[str, Any]:
        return start_task(background, body.task_id, "task_image", lambda cb: image_mod.generate(
            body.prompt, uploads_dir, aspect=body.aspect, quality=body.quality, seed=body.seed, negative=body.negative,
            improve_prompt=body.improve_prompt, language=body.language, progress=cb))

    # ── video improver ───────────────────────────────────────


    @api.post("/api/ai/improve/recommend")
    def improve_recommend(body: RecommendBody) -> Dict[str, Any]:
        video = resolve_media_path(body.video_path)
        return {"recommendations": improve.recommend(video, body.brief, body.analysis), "engines": improve.engines()}

    @api.post("/api/ai/improve/run")
    def improve_run(body: ImproveBody, background: BackgroundTasks) -> Dict[str, Any]:
        video = resolve_media_path(body.video_path)
        return start_task(background, body.task_id, "task_improve", lambda cb: improve.run(video, uploads_dir, body.ops, cb))

    # ── OpenAI-compatible gateway for the user's own devices ──
    def _sse_error(message: str) -> bytes:
        """One OpenAI-style error frame for a stream that has already started.

        The HTTP status is already sent by then, so the client only learns what
        went wrong from this frame; it is the last thing the stream carries.
        """
        payload = json.dumps({"error": {"message": message, "type": "engine_error", "code": 503}})
        return f"data: {payload}\n\ndata: [DONE]\n\n".encode()

    def gateway_auth(request: Request) -> None:
        """The bearer key must match; repeated failures from one address are throttled."""
        prefs = store.get_prefs()
        if not prefs.get("serve_enabled"):
            raise HTTPException(status_code=403, detail="Serving models to other devices is switched off")
        ip = (request.client.host if request.client else "?")
        now = time.time()
        fails = [t for t in _gateway_fails.get(ip, []) if now - t < 60]
        if len(fails) >= 10:
            raise HTTPException(status_code=429, detail="Too many wrong keys; wait a minute")
        given = request.headers.get("authorization", "")
        given = given[7:] if given.lower().startswith("bearer ") else given
        if not given or not hmac.compare_digest(given.encode(), str(prefs.get("serve_key", "")).encode()):
            fails.append(now)
            _gateway_fails[ip] = fails
            raise HTTPException(status_code=401, detail="Wrong or missing API key")

    @api.get("/ai/v1/models")
    def gateway_models(request: Request) -> Dict[str, Any]:
        gateway_auth(request)
        data = [{"id": e["id"], "object": "model", "owned_by": "videostudio"}
                for e in catalog.all_entries() if e["runtime"] == "llama" and catalog.is_installed(e)]
        return {"object": "list", "data": data}

    def _gateway_error(message: str, code: int = 503) -> JSONResponse:
        """Errors in the OpenAI shape, so a client library shows the reason."""
        return JSONResponse({"error": {"message": message, "type": "engine_error", "code": code}}, status_code=code)

    @api.post("/ai/v1/chat/completions")
    async def gateway_chat(request: Request):
        gateway_auth(request)
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="The request body must be a JSON object")
        wanted = str(body.get("model", "auto"))
        entry = catalog.get(wanted)
        if not (entry and entry["runtime"] == "llama" and catalog.is_installed(entry)):
            # "auto", a model from another provider, or one that is not downloaded:
            # fall back to whatever local chat model this machine has.
            target = route.pick_local("ideas")
            entry = target.entry if target and target.entry["runtime"] == "llama" else None
        if not entry:
            return _gateway_error("No local chat model is installed")
        messages = body.get("messages")
        has_images = isinstance(messages, list) and any(
            isinstance(m, dict) and isinstance(m.get("content"), list) for m in messages)
        body["model"] = entry["id"]
        try:
            body["max_tokens"] = min(int(body.get("max_tokens", 1024)), 8192)
        except (TypeError, ValueError):
            body["max_tokens"] = 1024
        stream = bool(body.get("stream"))

        # A cold model takes many seconds to load, so both paths run in a worker
        # thread; a failure there must come back as a readable error, never a 500.
        if not stream:
            def once() -> Any:
                with runtimes.llama.run(entry["id"], vision=has_images) as base:
                    with httpx.Client(timeout=600, trust_env=False) as c:
                        resp = c.post(base + "/chat/completions", json=body)
                        try:
                            return resp.status_code, resp.json()
                        except ValueError:
                            return 502, {"error": {"message": "The model engine sent an unreadable reply",
                                                   "type": "engine_error", "code": 502}}
            try:
                code, data = await asyncio.get_running_loop().run_in_executor(None, once)
            except (runtimes.EngineError, route.NoRoute) as exc:
                return _gateway_error(str(exc))
            except Exception as exc:  # the engine died or refused the connection
                log.warning("gateway chat failed: %s", exc)
                return _gateway_error(f"The model engine failed: {exc}")
            return JSONResponse(data, status_code=code)

        def chunks():
            try:
                with runtimes.llama.run(entry["id"], vision=has_images) as base:
                    with httpx.Client(timeout=None, trust_env=False) as c:
                        with c.stream("POST", base + "/chat/completions", json=body) as resp:
                            for piece in resp.iter_raw():
                                yield piece
            except (runtimes.EngineError, route.NoRoute) as exc:
                yield _sse_error(str(exc))
            except Exception as exc:
                log.warning("gateway stream failed: %s", exc)
                yield _sse_error(f"The model engine failed: {exc}")

        return StreamingResponse(chunks(), media_type="text/event-stream")

    return api
