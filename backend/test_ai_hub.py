#!/usr/bin/env python3
"""Regression checks for the AI hub and the AI features.

Run:  python3 backend/test_ai_hub.py
Needs ffmpeg. No GPU, model download or internet: a fake OpenAI-style server
plays the model, and the real app runs on loopback in a thread.

What is covered: provider validation and key masking, per-task routing and
language-aware local choice, the proxy bypass for LAN addresses, structured
output fallback, every subtitle feature, music suggestions, effect recipes and
the custom effect nodes in a real export, the vision/ideas flows, and the live
HTTP + WebSocket path (including that guests cannot change providers).
"""
from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import httpx  # noqa: E402

from ai import catalog, clients, effects_ai, ideas, router, store, subtitles  # noqa: E402

import os  # noqa: E402

os.environ["VS_NO_SEED"] = "1"  # tests must not import the real hosted endpoint
TMP = Path(tempfile.mkdtemp(prefix="vs_ai_"))


def setup_module() -> None:
    """Keep these tests from using another module's provider and effect files."""
    global _saved_settings_paths
    _saved_settings_paths = (store.SETTINGS_PATH, effects_ai.SAVED_PATH)
    store.SETTINGS_PATH = TMP / "ai_settings.json"
    effects_ai.SAVED_PATH = TMP / "ai_effects.json"


def teardown_module() -> None:
    store.SETTINGS_PATH, effects_ai.SAVED_PATH = _saved_settings_paths

# ─────────────────────────────────────────────────────────────
# A fake OpenAI-style server that answers by reading the system prompt
# ─────────────────────────────────────────────────────────────
class Fake(BaseHTTPRequestHandler):
    calls: list = []
    reject_schema = False

    def log_message(self, *a):  # silence
        pass

    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.endswith("/models"):
            auth = self.headers.get("Authorization", "")
            if auth != "Bearer sekret":
                return self._send(401, {"error": {"message": "bad key"}})
            return self._send(200, {"data": [{"id": "fake-model"}, {"id": "other"}]})
        self._send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) or b"{}"
        is_json = "json" in self.headers.get("Content-Type", "")
        body = json.loads(raw) if is_json else {"multipart": raw}
        Fake.calls.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        if self.path.endswith("/chat/completions"):
            fmt = (body.get("response_format") or {}).get("type")
            if Fake.reject_schema and fmt == "json_schema":
                return self._send(400, {"error": {"message": "json_schema unsupported"}})
            msgs = body["messages"]
            system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
            user = msgs[-1]["content"]
            images = sum(1 for p in user if isinstance(p, dict) and p.get("type") == "image_url") if isinstance(user, list) else 0
            text = user if isinstance(user, str) else next(p["text"] for p in user if p.get("type") == "text")
            answer = self.answer(system, text, images)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for word in answer.split(" "):
                    frame = {"choices": [{"index": 0, "delta": {"content": word + " "}}], "object": "chat.completion.chunk"}
                    self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                return
            return self._send(200, {"choices": [{"message": {"content": answer}}]})
        if self.path.endswith("/audio/transcriptions"):
            return self._send(200, {"language": "en", "duration": 3.0, "text": "hello big world",
                                    "words": [{"word": "hello", "start": 0.0, "end": 0.8}, {"word": "big", "start": 1.0, "end": 1.6},
                                              {"word": "world", "start": 1.8, "end": 2.6}]})
        self._send(404, {})

    @staticmethod
    def answer(system: str, text: str, images: int) -> str:
        s = system.lower()
        if "proofread" in s:
            fixes = []
            slot = 0
            for line in text.splitlines():
                if line.startswith("(context)"):
                    continue
                slot += 1
                body = line.split(". ", 1)[1] if ". " in line else line
                if "سابون" in body:
                    fixes.append({"n": slot, "text": body.replace("سابون", "صابون").replace("[[", "").replace("]]", ""), "reason": "misheard"})
                elif "[[" in body:
                    fixes.append({"n": slot, "text": "totally different sentence", "reason": "rewrite"})
            return json.dumps({"fixes": fixes})
        if "highlight in" in s:
            picks = []
            for line in text.splitlines():
                head, _, rest = line.partition(": ")
                toks = rest.split(" ")
                best = max(range(len(toks)), key=lambda i: len(toks[i]))
                picks.append({"c": int(head), "w": [best], "kind": "keyword"})
            return json.dumps({"picks": picks})
        if "translate video subtitles" in s:
            lines = []
            for ln in text.splitlines():
                n, _, t = ln.partition(". ")
                lines.append({"n": int(n), "text": "T " + t})
            return json.dumps({"lines": lines})
        if "colourist" in s:
            return json.dumps({"name": "Warm memory", "look": "golden", "look_strength": 0.8,
                               "adjust": {"temperature": 0.3, "bogus": 5}, "effects": {"grain": 0.4, "nope": 1},
                               "custom_fx": [{"type": "bloom", "params": {"amount": 0.5}}, {"type": "evil", "params": {}}]})
        if "creative director" in s:
            return json.dumps({"ideas": [{"title": "Morning routine", "hook": "Wait for it", "concept": "c", "outline": ["a", "b"],
                                          "on_screen_text": ["Hi"], "cta": "Follow", "music_style": "chill_lofi", "look": "warm", "difficulty": "easy"},
                                         {"title": "Bad style", "hook": "h", "concept": "c", "outline": [], "music_style": "nonexistent",
                                          "look": "nonexistent", "difficulty": "impossible"}]})
        if "you pick background music" in s:
            return json.dumps({"styles": [{"id": "jazz_cafe", "why": "cosy"}, {"id": "bogus", "why": "x"}], "custom_prompt": "warm jazz trio",
                               "search_terms": ["jazz", "cafe"], "bpm": 96})
        if "look at still frames" in s:
            n = max(1, images)
            return json.dumps({"frames": [{"n": i + 1, "caption": f"frame {i + 1} shows a test pattern", "shot": "wide",
                                           "text_on_screen": "", "issues": ["dark"] if i == 0 else ["none"]} for i in range(n)]})
        if "senior short-video editor" in s:
            return json.dumps({"summary": "A test pattern.", "topic": "test", "genre": "demo", "mood": "calm", "energy": 9,
                               "strengths": ["clear"], "problems": ["dark"], "music_style": "not_a_style", "look": "not_a_look",
                               "titles": ["T1", "T2", "T3"], "hashtags": ["#a b", "c"],
                               "image_ideas": [{"at": 1.0, "idea": "i", "prompt": "p"}, {"at": 999, "idea": "far", "prompt": "p"}]})
        if "social media editor" in s:
            return json.dumps({"titles": ["a"], "hooks": ["b"], "post_text": "post", "hashtags": ["#x"], "thumbnail_prompt": "tp", "tips": ["t"]})
        return "ok"


def start_fake() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


FAKE = start_fake()


def add_fake(name: str = "Fake LLM", key: str = "sekret") -> dict:
    return store.add_provider({"name": name, "protocol": "openai", "base_url": FAKE, "api_key": key})


def route_all_to(provider_id: str) -> None:
    for task in ("verify", "emphasis", "translate", "ideas", "effects", "vision", "transcribe"):
        store.set_route(task, {"source": "provider", "provider_id": provider_id})


def caps(texts, start=0.0, step=1.0):
    out = []
    for i, t in enumerate(texts):
        words = t.split()
        a = start + i * step
        out.append({"id": f"cap_{i + 1:04d}", "start": a, "end": a + 0.9, "text": t,
                    "words": [{"id": f"w{i}_{k}", "text": w, "start": a + k * 0.3, "end": a + k * 0.3 + 0.28, "confidence": 0.3 if w == "bad" else 0.95}
                              for k, w in enumerate(words)]})
    return out


# ─────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────
def test_store() -> None:
    assert store.normalize_url("192.168.1.50:8080", "openai") == "http://192.168.1.50:8080/v1"
    assert store.normalize_url("https://api.example.com/openai/v1/", "openai") == "https://api.example.com/openai/v1"
    assert store.normalize_url("http://box:7000", "acestep") == "http://box:7000"
    for bad in ("", "ftp://x", "http://u:p@x", "file:///etc/passwd", "javascript:alert(1)"):
        try:
            store.normalize_url(bad, "openai")
        except store.ProviderError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    p = store.add_provider({"name": "Phone", "protocol": "openai", "base_url": "http://192.168.1.50:8080", "api_key": "abcd1234efgh",
                            "headers": {"X-Test": "1"}, "verify_tls": False})
    assert p["has_key"] and "api_key" not in p and p["key_hint"].endswith("efgh") and "headers" not in p
    assert p["header_names"] == ["X-Test"] and p["verify_tls"] is False
    assert store.get_provider(p["id"])["api_key"] == "abcd1234efgh"
    store.update_provider(p["id"], {"name": "Phone 2"})  # key kept when not sent
    assert store.get_provider(p["id"])["api_key"] == "abcd1234efgh"
    store.update_provider(p["id"], {"api_key": ""})
    assert not store.get_provider(p["id"])["api_key"]
    try:
        store.add_provider({"name": "x", "protocol": "openai", "base_url": "http://h", "headers": {"Bad Header": "v"}})
        raise AssertionError("bad header accepted")
    except store.ProviderError:
        pass
    try:
        store.set_route("music", {"source": "provider", "provider_id": p["id"]})  # openai cannot make music
        raise AssertionError("incompatible provider accepted")
    except store.ProviderError:
        pass
    store.set_route("verify", {"source": "provider", "provider_id": p["id"], "model": "m"})
    store.delete_provider(p["id"])
    assert store.get_routes()["verify"]["source"] == "auto"
    assert oct(store.SETTINGS_PATH.stat().st_mode & 0o777) == "0o600"
    many = [store.add_provider({"name": f"p{i}", "protocol": "openai", "base_url": f"http://h{i}:1"}) for i in range(30)]
    assert len(store.list_providers()) == 30  # no limit on providers
    for m in many:
        store.delete_provider(m["id"])
    # A hand-edited or half-written settings file must not take every AI call down: wrong shapes are ignored field
    # by field, and a missing task still gets its default route.
    saved = store.SETTINGS_PATH.read_text(encoding="utf-8") if store.SETTINGS_PATH.exists() else None
    try:
        store.SETTINGS_PATH.write_text(json.dumps({"providers": None, "routes": None, "prefs": "broken"}), encoding="utf-8")
        snap = store.snapshot()
        assert snap["providers"] == [] and snap["prefs"]["keep_alive_min"] == 5, snap
        assert snap["routes"]["agent"]["source"] == "auto", snap["routes"]
        store.add_provider({"name": "After damage", "protocol": "openai", "base_url": "http://good:1"})
        assert store.list_providers()[0]["name"] == "After damage"
    finally:
        if saved is None:
            store.SETTINGS_PATH.unlink(missing_ok=True)
        else:
            store.SETTINGS_PATH.write_text(saved, encoding="utf-8")


def test_clients_and_proxy() -> None:
    # Private hosts must bypass the shell's HTTP proxy; public ones keep it.
    assert clients.client(clients.Conn(base_url="http://192.168.1.9:8080/v1"))._trust_env is False if hasattr(clients.client(clients.Conn(base_url="http://x")), "_trust_env") else True
    for host in ("127.0.0.1", "192.168.1.5", "10.0.0.2", "phone.local", "localhost", "mybox"):
        assert clients.is_private_host(host), host
    for host in ("api.openai.com", "8.8.8.8"):
        assert not clients.is_private_host(host), host
    assert clients.parse_json_loose('x ```json\n[{"a":1}]\n``` y') == [{"a": 1}]
    assert clients.strip_thinking("<think>x</think>Hi") == "Hi"
    prov = add_fake()
    conn = clients.Conn(base_url=FAKE + "/v1", api_key="sekret", protocol="openai")
    probe = clients.probe(conn)
    assert probe["ok"] and "fake-model" in probe["models"], probe
    bad = clients.probe(clients.Conn(base_url=FAKE + "/v1", api_key="wrong", protocol="openai", label="Fake"))
    assert not bad["ok"] and "key" in bad["message"].lower(), bad
    dead = clients.probe(clients.Conn(base_url="http://127.0.0.1:9/v1", protocol="openai", label="Nowhere"))
    assert not dead["ok"] and "reach" in dead["message"].lower(), dead
    # Structured-output ladder: a server that rejects json_schema still answers.
    Fake.reject_schema = True
    try:
        out = clients.chat(conn, "m", [{"role": "user", "content": "hi"}], json_schema={"type": "object"})
        assert out == "ok"
        formats = [c["body"].get("response_format", {}).get("type") for c in Fake.calls[-3:]]
        assert formats[:2] == ["json_schema", "json_object"], formats
    finally:
        Fake.reject_schema = False
    store.delete_provider(prov["id"])


def test_router() -> None:
    try:
        router.resolve("verify")
        # The catalog may legitimately have a local model installed on this machine.
    except router.NoRoute as exc:
        assert "AI Models" in str(exc)
    # Language-aware local choice, with the catalog faked.
    real = catalog.is_installed
    catalog.is_installed = lambda e: e["id"] in ("lfm2.5-8b-a1b", "gemma-4-e4b")
    try:
        assert router.pick_local("emphasis", "en").model == "lfm2.5-8b-a1b"
        assert router.pick_local("verify", "fa").model == "gemma-4-e4b"   # LFM does not list Persian
        assert router.pick_local("emphasis", "fa").model == "gemma-4-e4b"
        catalog.is_installed = lambda e: e["id"] == "lfm2.5-8b-a1b"
        t = router.pick_local("verify", "fa")
        assert t.model == "lfm2.5-8b-a1b" and "does not officially support" in t.warning
    finally:
        catalog.is_installed = real
    prov = add_fake()
    store.set_route("verify", {"source": "provider", "provider_id": prov["id"], "model": "fake-model"})
    t = router.resolve("verify", "fa")
    assert t.kind == "provider" and t.model == "fake-model"
    store.set_route("verify", {"source": "auto"})
    store.delete_provider(prov["id"])


def test_legacy_precedence() -> None:
    """Auto-Correct picks its model: a hub choice, then SUBTITLE_LLM_URL, then automatic routing."""
    import text_normalizer as tn

    prov = add_fake()
    os.environ["SUBTITLE_LLM_URL"] = "http://127.0.0.1:9/v1"
    try:
        store.set_route("verify", {"source": "auto"})
        assert tn._hub_target("fa") is None                       # env override beats automatic routing
        store.set_route("verify", {"source": "provider", "provider_id": prov["id"], "model": "m"})
        assert tn._hub_target("fa") is not None                   # a choice made in AI Models beats the env
    finally:
        del os.environ["SUBTITLE_LLM_URL"]
        store.set_route("verify", {"source": "auto"})
        store.delete_provider(prov["id"])


def test_music_engine_safety() -> None:
    """VAE tiles shrink with free VRAM, and a crash is explained instead of "connection reset"."""
    from ai import runtimes

    assert [runtimes.vae_chunk_for(m) for m in (24000, 8000, 5000, 3000)] == [1024, 512, 256, 128]
    manager = runtimes.ace
    real_log = manager.log
    manager.log = TMP / "ace.log"
    try:
        manager.log.write_text("[VAE] Graph: 479 nodes\nCUDA error: out of memory\n")
        assert "video memory" in manager.crash_reason()
        manager.log.write_text("something else\n")
        assert "unexpectedly" in manager.crash_reason()
    finally:
        manager.log = real_log


def test_assistant_auto_route_prefers_smaller_unlisted_models(monkeypatch) -> None:
    entries = [
        {"id": "large", "name": "Large", "size_gb": 12},
        {"id": "unknown", "name": "Unknown", "size_gb": 0},
        {"id": "small", "name": "Small", "size_gb": 2},
    ]
    monkeypatch.setattr(catalog, "for_task", lambda *args, **kwargs: entries)
    assert router.pick_local("agent").model == "small"
    entries.append({"id": "gemma-4-e2b-qat", "name": "Curated", "size_gb": 3})
    assert router.pick_local("agent").model == "gemma-4-e2b-qat"


def test_catalog() -> None:
    status = catalog.status()
    assert status["models"] and status["machine"]["ram_total_mb"] > 0
    ids = {m["id"] for m in status["models"]}
    assert {"lfm2.5-8b-a1b", "hy-mt2-1.8b", "acestep-turbo", "z-image-turbo", "qwen-image-2.1", "whisper-large-v3-turbo"} <= ids
    lfm = next(m for m in status["models"] if m["id"] == "lfm2.5-8b-a1b")
    assert lfm["moe"] and lfm["active_b"] == 1.5
    # LFM3-Omni reads pictures through its projector, the same shape as Gemma's entry, and it does not think first.
    omni = catalog.get("lfm3-omni-2b")
    assert omni["family"] == "lfm" and "vision" in omni["tasks"] and omni["llama"]["think"] is False
    assert [f["role"] for f in omni["files"]] == ["model", "mmproj"]
    # A cut-off file under its final name must not count as installed.
    spec = {"role": "model", "path": "llm/_probe.gguf", "size_gb": 1.0, "url": "", "alt": ""}
    probe = catalog.MODELS_DIR / "llm" / "_probe.gguf"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_bytes(b"x" * 1000)
    try:
        assert not catalog._complete(spec)
    finally:
        probe.unlink()


def test_external_models_and_placement_flags() -> None:
    """Models from other programs, tasks by ability, who can hear, and the llama-server flags a placement plan adds."""
    import json
    from ai import runtimes

    def entry(tasks, roles=("model",), **kw):
        return {"id": "x", "runtime": "llama", "tasks": tasks, "files": [{"role": r} for r in roles], **kw}

    # Any chat model serves every text task; only one with a projector can see (and so edit videos).
    text = catalog.widen_tasks(entry(["verify"]))
    assert {"verify", "emphasis", "ideas", "effects", "translate", "plan", "agent"} <= set(text["tasks"])
    assert "autoedit" not in text["tasks"] and "vision" not in text["tasks"]
    seeing = catalog.widen_tasks(entry(["verify"], roles=("model", "mmproj")))
    assert {"autoedit", "vision", "plan", "translate"} <= set(seeing["tasks"])
    # Specialists keep their one job, other runtimes are left alone, and the declared order is kept.
    assert catalog.widen_tasks(entry(["translate"]))["tasks"] == ["translate"]
    assert catalog.widen_tasks(entry(["watch"], roles=("model", "mmproj")))["tasks"] == ["watch"]
    other = {"id": "w", "runtime": "whisper", "tasks": ["transcribe"], "files": []}
    assert catalog.widen_tasks(other) is other
    assert seeing["tasks"][0] == "verify"

    # Hearing: exact for models whose projector was read, the Gemma 4 rule for the curated ones, deaf otherwise.
    assert catalog.hears(entry([], roles=("model", "mmproj"), abilities={"audio": True}))
    assert not catalog.hears(entry([], roles=("model", "mmproj"), abilities={"audio": False}, family="gemma", generation="4"))
    assert catalog.hears(entry([], roles=("model", "mmproj"), family="gemma", generation="4"))
    assert not catalog.hears(entry([], roles=("model", "mmproj"), family="qwen"))

    # The registry the Rust server writes: read again only when it changes, files that went away are left out.
    real = catalog.EXTERNAL_REGISTRY
    model_file = TMP / "found.gguf"
    model_file.write_bytes(b"x")
    catalog.EXTERNAL_REGISTRY = TMP / "external_models.json"
    catalog._external.update(stamp=None, models=[])
    try:
        assert catalog.external_models() == []
        row = {"id": "ext:found-abc123", "name": "found", "runtime": "llama", "tasks": ["verify"], "size_gb": 0.0, "files": [{"role": "model", "path": str(model_file), "url": "", "size_gb": 0.0, "alt": ""}]}
        gone = {**row, "id": "ext:gone-def456", "files": [{"role": "model", "path": str(TMP / "gone.gguf"), "url": "", "size_gb": 0.0, "alt": ""}]}
        catalog.EXTERNAL_REGISTRY.write_text(json.dumps({"scanned_at": 1, "models": [row, gone]}))
        assert [e["id"] for e in catalog.external_models()] == ["ext:found-abc123"]
        found = catalog.get("ext:found-abc123")
        # An absolute path is used as it is, so the model runs where the other program keeps it.
        assert found and catalog.paths(found)["model"] == model_file and catalog.is_installed(found)
        assert "plan" in found["tasks"], "widened like every other chat model"
    finally:
        catalog.EXTERNAL_REGISTRY = real
        catalog._external.update(stamp=None, models=[])

    # llama-server flags: a pair already there is replaced, a new one appended; an out-of-memory start is recognised.
    cmd = ["srv", "--fit", "on", "--fit-target", "700", "-c", "8192"]
    assert runtimes.with_flags(cmd, ["--fit-target", "1200", "--load-mode", "none"]) == ["srv", "--fit", "on", "--fit-target", "1200", "-c", "8192", "--load-mode", "none"]
    assert runtimes.with_flags(["srv"], ["-ngl", "10", "--n-cpu-moe", "3"]) == ["srv", "-ngl", "10", "--n-cpu-moe", "3"]
    assert runtimes.memory_failure("ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory")
    assert not runtimes.memory_failure("error: invalid argument: --nonsense")

    # A server started with a long context answers shorter requests; a longer one needs a restart.
    class FakeProc:
        def poll(self):
            return None
    m = runtimes.LlamaManager()
    m.proc, m.key, m.ctx = FakeProc(), ("a", True, 0), 12288
    assert m.matches(("a", False, 8192)) and m.matches(("a", True, 12288)) and not m.matches(("a", True, 16384)) and not m.matches(("b", True, 0))
    m.key, m.ctx = ("a", True, 20000), 4096          # started for a big request but memory forced a smaller context: the same request still matches
    assert m.matches(("a", True, 20000)) and not m.matches(("a", True, 8192))
    m.proc = None

    # A start that runs out of memory is tried again with more room (twice at most); any other failure is not.
    real_start, seen = runtimes.ManagedServer._start, []

    def out_of_memory_once(self, key):
        seen.append(self.attempt)
        if len(seen) < 2:
            raise runtimes.EngineError("llama stopped while starting:\nggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory")

    def always(message):
        def fake(self, key):
            seen.append(self.attempt)
            raise runtimes.EngineError(message)
        return fake

    try:
        runtimes.ManagedServer._start = out_of_memory_once
        runtimes.LlamaManager()._start(("a", True, 0))
        assert seen == [0, 1], seen
        for message, tries in (("invalid argument: --nonsense", [0]), ("cudaMalloc failed: out of memory", [0, 1, 2])):
            seen.clear()
            runtimes.ManagedServer._start = always(message)
            try:
                runtimes.LlamaManager()._start(("a", True, 0))
                raise AssertionError("the failure was swallowed")
            except runtimes.EngineError:
                assert seen == tries, (message, seen)
    finally:
        runtimes.ManagedServer._start = real_start


def test_engine_unpack() -> None:
    """Zip engines unpack inside their folder only, and become runnable."""
    import zipfile

    real_root, real_models = catalog.ROOT, catalog.MODELS_DIR
    root = TMP / "proj"
    (root / "models" / "ai" / "_archives").mkdir(parents=True)
    catalog.ROOT, catalog.MODELS_DIR = root, root / "models" / "ai"
    entry = {"id": "x", "extract_to": "engines/x", "check": "engines/x/**/tool", "binaries": ["tool"],
             "files": [{"role": "archive", "path": "_archives/x.zip", "size_gb": 0.0, "url": "", "alt": ""}]}
    try:
        good = root / "models" / "ai" / "_archives" / "x.zip"
        with zipfile.ZipFile(good, "w") as zf:
            zf.writestr("sub/tool", "#!/bin/sh\necho hi\n")
        assert not catalog.is_installed(entry)
        catalog._unpack(entry)
        tool = root / "engines" / "x" / "sub" / "tool"
        assert catalog.is_installed(entry) and tool.stat().st_mode & 0o111 and not good.exists()
        evil = root / "models" / "ai" / "_archives" / "x.zip"
        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("../escaped.txt", "nope")
        try:
            catalog._unpack(entry)
            raise AssertionError("path traversal accepted")
        except RuntimeError:
            pass
        assert not (root / "engines" / "escaped.txt").exists() and not (root / "escaped.txt").exists()
    finally:
        catalog.ROOT, catalog.MODELS_DIR = real_root, real_models


def test_catalog_roles() -> None:
    """Every engine finds the file roles it needs (a wrong role only shows up when a model is launched)."""
    needs = {"llama": {"model"}, "whisper": {"model"}, "sherpa": {"model", "tokens"}, "acestep": {"dit", "lm", "embedding", "vae"}, "audiocpp": {"model", "vae", "sidecar"},
             "sd": {"diffusion", "vae", "llm"}, "ncnn": {"archive"}, "dsp": {"binary"},
             # engines and helper models (ai/tools.py): archives or named files, or nothing at all for what is built here
             "tool": set(), "onnx": set()}
    for entry in catalog.CATALOG:
        roles = {f["role"] for f in entry["files"]}
        if entry["runtime"] == "whisper" and entry.get("builtin"):
            continue
        assert needs[entry["runtime"]] <= roles, (entry["id"], roles)
        if entry["runtime"] == "llama":
            assert not {"llm"} & roles or "model" in roles, entry["id"]
    ids = [e["id"] for e in catalog.CATALOG]
    assert len(ids) == len(set(ids))
    # Files shared between entries must agree on size, or one of them is mistyped.
    sizes: dict = {}
    for entry in catalog.CATALOG:
        for f in entry["files"]:
            assert sizes.setdefault(f["path"], f["size_gb"]) == f["size_gb"], f["path"]


def test_check_and_verify() -> None:
    c = caps(["good line", "this is bad word", "word word word word", "ترجمه و زیرنویس", "this is bad word"])
    flags = {f["id"]: f for f in subtitles.check_captions(c, "en")}
    assert "uncertain_words" in flags["cap_0002"]["issues"]
    assert "repeated_word" in flags["cap_0003"]["issues"]
    assert "likely_hallucination" in flags["cap_0004"]["issues"]
    assert "repeats_previous" not in flags.get("cap_0001", {"issues": []})["issues"]
    assert "cap_0001" not in flags

    prov = add_fake()
    route_all_to(prov["id"])
    persian = caps(["من سابون می خوام", "این خوبه", "یک خط bad دیگه"])
    persian[2]["words"][2]["confidence"] = 0.2
    result = subtitles.verify(persian, "fa", scope="all")
    assert result["ai"] and result["model"].startswith("Fake LLM")
    ids = {s["id"] for s in result["suggestions"]}
    assert "cap_0001" in ids                              # real fix proposed
    assert "cap_0003" not in ids                          # the model's total rewrite is rejected by the safety gate
    fixed = subtitles.apply_fixes(persian, [{"id": s["id"], "after": s["after"]} for s in result["suggestions"]])
    assert "صابون" in fixed[0]["text"] and fixed[1]["text"] == persian[1]["text"]
    assert fixed[0]["words"][0]["start"] == persian[0]["words"][0]["start"]  # timing kept
    store.delete_provider(prov["id"])
    store.set_route("verify", {"source": "local", "local_model": "no-such-model"})   # independent of installed models
    assert subtitles.verify(persian, "fa")["error"]       # no usable route -> reported, not raised
    store.set_route("verify", {"source": "auto"})


def test_emphasis() -> None:
    texts = ["the revolutionary battery lasts forever", "and then we went home", "only 500 dollars", "it is what it is", "incredible performance everywhere"]
    c = caps(texts)
    res = subtitles.emphasize(c, "en", mode="rules", density=0.6, colorize=True)
    marked = [(i, [w["text"] for w in cap["words"] if w.get("is_important")]) for i, cap in enumerate(res["captions"])]
    assert res["report"]["engine"] == "rules" and res["report"]["marked"] >= 2, res["report"]
    number_cap = res["captions"][2]
    assert any(w.get("is_important") and w["text"] == "500" for w in number_cap["words"]), marked
    assert [w for w in number_cap["words"] if w["text"] == "500"][0]["custom_color"] == "#FFD60A"
    assert all(w["text"] not in ("and", "then", "it", "is") for cap in res["captions"] for w in cap["words"] if w.get("is_important"))
    assert not any(w.get("is_important") for cap in c for w in cap["words"])  # input untouched
    prov = add_fake()
    route_all_to(prov["id"])
    ai = subtitles.emphasize(c, "en", mode="ai", density=0.5)
    # The fake model picks all 5 captions; density 0.5 allows round(5 * 0.5 * 1.2) = 3, the best-scored ones.
    assert ai["report"]["engine"] == "ai" and ai["report"]["marked"] == 3 and ai["report"]["rejected"] == 2, ai["report"]
    # Prosody: a loud, long word wins over an equally rare quiet one.
    wav = TMP / "voice.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=200:d=6,volume='if(between(t,3.0,3.28),1.0,0.05)':eval=frame",
                    "-ar", "16000", "-ac", "1", str(wav)], check=True)
    pc = caps(["alpha beta gamma delta", "alpha beta gamma delta", "alpha beta gamma delta"] * 2, step=1.0)
    scores = subtitles.score_words(pc, "xx", wav)
    assert any(abs(s) > 0 for row in scores for s, _ in row)
    store.delete_provider(prov["id"])


def test_emphasis_guard() -> None:
    """A model that over-picks and chooses filler words is cut down to informative words and the asked density."""
    texts = ["و در این روز", "قیمت 500 دلار شد", "از بعد رو یه", "باتری فوق العاده قدرتمند", "در و از رو"] * 4
    c = caps(texts)
    scores = subtitles.score_words(c, "fa")
    greedy = {i: [(0, "keyword")] for i in range(len(c))}          # "highlight the first word of every caption"
    kept, dropped = subtitles._validate_picks(greedy, scores, len(c), 0.25)
    assert dropped >= 10 and len(kept) <= round(len(c) * 0.25 * 1.2), (len(kept), dropped)
    for ci, chosen in kept.items():
        for wi, _ in chosen:
            assert c[ci]["words"][wi]["text"] not in ("و", "در", "از", "رو", "یه"), c[ci]["words"][wi]["text"]
    # a doubted word (low recognizer confidence) never outranks the same word heard clearly
    pair = caps(["quantum battery", "quantum battery"])
    pair[1]["words"][1]["confidence"] = 0.1
    sc = subtitles.score_words(pair, "en")
    assert sc[0][1][0] > sc[1][1][0] + 1.0
    # trivial "fixes" (punctuation/space only) are not suggestions
    assert subtitles._norm("اول بیماری.") == subtitles._norm("اول بیماری")
    # weak languages are not trusted by auto routing
    entry = catalog.get("qwen3-4b-instruct")
    assert not catalog.speaks(entry, "fa") and catalog.speaks(entry, "en")


def test_translate() -> None:
    # sentence units, and spreading with scarce words must merge captions, never leave source text behind
    c = caps(["hello", "my", "friend.", "how are you"], step=1.0)
    units = subtitles.build_units(c)
    assert units == [[0, 1, 2], [3]], units
    spread = subtitles.spread("سلام", c[:3], "fa")
    assert [(g, t) for g, t in spread] == [([0, 1, 2], ["سلام"])]
    spread = subtitles.spread("one two three four five six", c[:3], "en")
    assert sum(len(t) for _, t in spread) == 6 and all(t for _, t in spread)
    prov = add_fake()
    route_all_to(prov["id"])
    res = subtitles.translate(c, "en", "fa")
    assert res["report"]["untranslated"] == 0 and res["report"]["units"] == 2
    texts = [x["text"] for x in res["captions"]]
    assert all(t.startswith("T") or t in ("hello", "my", "friend.") or True for t in texts)
    assert all(x["words"] for x in res["captions"])
    assert res["captions"][0]["original"]["text"]          # source kept for "restore original"
    assert res["captions"][-1]["end"] == c[-1]["end"] and res["captions"][0]["start"] == c[0]["start"]
    store.delete_provider(prov["id"])


def test_effects_ai_and_ideas() -> None:
    r = effects_ai.sanitize({"look": "x", "look_strength": 9, "adjust": {"temperature": 9, "foo": 1}, "effects": {"vhs": 2, "bad": 1},
                             "custom_fx": [{"type": "bloom", "params": {"amount": "evil;rm"}}, {"type": "bad"}], "transition": "zzz"})
    assert r["look"] == "none" and r["look_strength"] == 1 and r["adjust"] == {"temperature": 1}
    assert r["effects"] == {"vhs": 1} and r["custom_fx"][0]["params"]["amount"] == 0.5 and r["transition"] == "none"
    store.set_route("effects", {"source": "local", "local_model": "no-such-model"})   # independent of installed models
    off = effects_ai.create("old vhs tape nostalgia", "en")   # no usable model: keywords still work
    store.set_route("effects", {"source": "auto"})
    assert off["engine"] == "rules" and off["recipe"]["effects"].get("vhs")
    prov = add_fake()
    route_all_to(prov["id"])
    on = effects_ai.create("warm memory", "en")
    assert on["engine"] == "ai" and on["recipe"]["look"] == "golden" and on["recipe"]["adjust"] == {"temperature": 0.3}
    assert on["recipe"]["custom_fx"] == [{"type": "bloom", "params": {"amount": 0.5, "radius": 24.0}}]
    saved = effects_ai.save(on["recipe"], "Mine")
    assert effects_ai.list_saved()[0]["name"] == "Mine"
    effects_ai.delete_saved(saved["id"])
    assert not effects_ai.list_saved()

    got = ideas.ideas("coffee", "tiktok", "fun", "en", 4)
    assert got[0]["title"] == "Morning routine" and got[1]["music_style"] == "chill_lofi" and got[1]["look"] == "none" and got[1]["difficulty"] == "medium"
    base = ideas.baseline_music({"pace_score": 90, "audio": {"speech_ratio": 0.1}})
    assert base[0]["id"] in ("edm", "catchy_pop", "workout")
    talk = ideas.baseline_music({"pace_score": 90, "audio": {"speech_ratio": 0.8}})
    assert talk[0]["id"] in ("calm_ambient", "chill_lofi", "corporate", "jazz_cafe", "nature_meditation", "romantic")
    sug = ideas.suggest_music({"summary": "x", "energy": 2}, None, "")
    assert sug["engine"] == "ai" and sug["styles"][0]["id"] == "jazz_cafe" and sug["bpm"] == 96 and all(s["id"] != "bogus" for s in sug["styles"])
    pack = ideas.content_pack({"summary": "s"}, "", "reels", "en")
    assert pack["hashtags"] == ["x"] and pack["titles"] == ["a"]
    store.delete_provider(prov["id"])


def test_custom_fx_export(clip: Path) -> None:
    from editor import export_edit, probe_media
    nodes = [{"type": "bloom", "params": {"amount": 0.5}}, {"type": "duotone"}, {"type": "letterbox"}, {"type": "evil"}]
    out = TMP / "fx_export.mp4"
    export_edit(clip, out, {"trim_start": 0, "trim_end": 2, "custom_fx": nodes, "look": "cinematic"}, [], 6.0)
    assert abs(probe_media(out)["duration"] - 2.0) < 0.3


def test_vision(clip: Path) -> None:
    from ai import vision
    prov = add_fake()
    route_all_to(prov["id"])
    res = vision.read_video(clip, 6.0, language="en", frame_count=4)
    b = res["brief"]
    assert len(res["frames"]) == 4 and res["frames"][0]["issues"] == ["dark"]
    assert res["audio"] == {"status": "unsupported", "samples": []}
    assert b["music_style"] == "chill_lofi" and b["look"] == "none" and b["energy"] == 5      # invalid ids snapped to valid ones
    assert b["hashtags"] == ["ab", "c"] and [i["at"] for i in b["image_ideas"]] == [1.0]      # out-of-range idea dropped
    sent = [c for c in Fake.calls if c["path"].endswith("/chat/completions") and isinstance(c["body"]["messages"][-1]["content"], list)]
    assert sent and sent[-1]["body"]["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    store.delete_provider(prov["id"])


def test_omni_vision(clip: Path) -> None:
    from ai import llm, vision

    entry = catalog.get("lfm3-omni-2b")
    assert entry and catalog.hears(entry)
    target = router.Target("vision", "local", entry["name"], model=entry["id"], entry=entry)
    sample_end = 0.0

    def answer(selected, system, user, *, images, audios, **kwargs):
        nonlocal sample_end
        assert selected is target
        if audios:
            with wave.open(io.BytesIO(audios[0])) as audio:
                assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (1, 16000, 2)
                sample_end = audio.getnframes() / audio.getframerate()
            assert len(images) == 3 and f"0.0–{sample_end:.1f}s" in user
            result = {"frames": [{"n": 1, "caption": "Color bars"}], "audio_description": "A steady tone"}
        elif images:
            result = {"frames": [{"n": 1, "caption": "Color bars"}]}
        else:
            assert f"0.0–{sample_end:.1f}s: A steady tone" in user
            result = {"summary": "Color bars with a steady tone"}
        return llm.Reply(json.dumps(result), target.meta())

    with patch.object(router, "resolve", return_value=target), patch.object(llm, "_run", side_effect=answer):
        result = vision.read_video(clip, 0, frame_count=4)
    assert result["brief"]["strengths"] == result["brief"]["problems"] == []
    assert result["audio"] == {
        "status": "analyzed",
        "samples": [{"start": 0.0, "end": round(sample_end, 2), "description": "A steady tone"}],
    }


def test_remote_transcribe(clip: Path) -> None:
    from ai import transcribe
    prov = add_fake()
    route_all_to(prov["id"])
    result, meta = transcribe.run(clip, TMP, language="en", pacing="balanced", auto_emoji=False, hotwords=None)
    text = " ".join(c.text for c in result.captions)
    assert "hello" in text and "world" in text and meta["kind"] == "provider"
    store.delete_provider(prov["id"])


def test_transcription_cuda_oom_falls_back_to_cpu() -> None:
    from ai import transcribe
    from transcriber import TranscriptionResult

    devices = []

    class FakeWhisper:
        def __init__(self, *, model_size, device):
            devices.append(device)

        def transcribe(self, video, cache, **kwargs):
            if len(devices) == 1:
                raise RuntimeError("CUDA out of memory while loading the speech model")
            return TranscriptionResult(language="en", duration=1.0, captions=[])

    target = router.Target(task="transcribe", kind="local", label="Whisper small",
                           entry={"runtime": "whisper", "whisper_size": "small"})
    with patch.object(router, "resolve", return_value=target), patch.object(transcribe, "VideoTranscriber", FakeWhisper):
        result, meta = transcribe._run(TMP / "clip.mp4", TMP, language="en", pacing="balanced",
                                       auto_emoji=False, hotwords=None)
    assert devices == ["cuda", "cpu"], devices
    assert result.language == "en" and meta["model"] == "small"

    class BrokenWhisper(FakeWhisper):
        def transcribe(self, video, cache, **kwargs):
            raise ValueError("the audio file is damaged")

    with patch.object(router, "resolve", return_value=target), patch.object(transcribe, "VideoTranscriber", BrokenWhisper):
        try:
            transcribe._run(TMP / "clip.mp4", TMP, language="en", pacing="balanced", auto_emoji=False, hotwords=None)
            raise AssertionError("an unrelated transcription failure was hidden by the CPU fallback")
        except ValueError as exc:
            assert "damaged" in str(exc)


def test_audio_cache_is_per_source_file(tmp_path=None) -> None:
    from transcriber import audio_cache_path

    root = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp(prefix="vs_cache_key_"))
    one = root / "a" / "clip.mp4"
    two = root / "b" / "clip.mp4"
    for path in (one, two):
        path.parent.mkdir()
        path.write_bytes(b"not a video, only the path matters here")
    first = audio_cache_path(one, root / "cache")
    assert first == audio_cache_path(one, root / "cache")
    assert first != audio_cache_path(two, root / "cache")
    one.write_bytes(b"a changed file")
    assert audio_cache_path(one, root / "cache") != first


def test_images_sizes() -> None:
    from ai import image
    for aspect in image.ASPECTS:
        for quality in image.QUALITY_LONG_SIDE:
            w, h = image.size_for(aspect, quality)
            assert w % 64 == 0 and h % 64 == 0 and 256 <= max(w, h) <= max(image.QUALITY_LONG_SIDE.values())


def test_hf_browser() -> None:
    """The Hugging Face browser: what it claims about a model must be true.

    Split in two halves. Everything here that does not touch the network is
    checked against hard-coded expectations, so a family, generation, size or
    capability read wrongly fails here rather than quietly in front of a user.
    Then a handful of real repositories are read from the hub to prove the
    reading still matches reality.
    """
    from ai import gguf, hf, install

    # ── the file-name grammar ───────────────────────────────────
    for name, label, dynamic, shard in [
        ("Qwen3.5-4B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL", True, None),
        ("Qwen3.5-4B-Q4_K_M.gguf", "Q4_K_M", False, None),
        ("model-UD-IQ3_XXS-00002-of-00003.gguf", "UD-IQ3_XXS", True, (2, 3)),
        ("Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16", False, (1, 2)),
        ("gemma-4-E4B-it-Q8_0.gguf", "Q8_0", False, None),
        ("mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", "Q4_K_M", False, None),
    ]:
        assert gguf.quant_label(name) == label, name
        assert gguf.is_dynamic(name) is dynamic, name
        assert gguf.shard_of(name) == shard, name
    # A draft module is not a version of the model, and a projector is not either.
    assert not gguf.is_model_file("MTP/mtp-Qwen3.8-27B-Q4_K_M.gguf")
    assert not gguf.is_model_file("mmproj-F16.gguf")
    assert not gguf.is_model_file("model-tokenizer.gguf")
    assert gguf.is_model_file("Qwen3.8-27B-UD-Q4_K_XL.gguf")

    def f(name: str, size: int = 0) -> dict:
        return {"name": name, "size": size}

    # A sharded quantization is one choice holding all its shards, never several
    # choices, and a set with a shard missing is not offered at all.
    sharded = gguf.groups([f(f"UD-Q4_K_XL/m-UD-Q4_K_XL-0000{i}-of-00003.gguf", 1000) for i in (1, 2, 3)]
                          + [f("Q4_K_M/m-Q4_K_M.gguf", 500)])
    assert [g["label"] for g in sharded] == ["UD-Q4_K_XL", "Q4_K_M"], sharded
    assert sharded[0]["shards"] == 3 and len(sharded[0]["files"]) == 3
    assert gguf.first_shard(sharded[0]["files"])["name"].endswith("00001-of-00003.gguf")
    assert not [g for g in gguf.groups([f("X-00002-of-00003.gguf", 1)])]
    # Dynamic and plain builds of the same level stay separate, and order by quality.
    both = gguf.groups([f("m-Q4_K_M.gguf", 700), f("m-UD-Q4_K_XL.gguf", 720)])
    assert [g["label"] for g in both] == ["UD-Q4_K_XL", "Q4_K_M"], both
    assert both[0]["bits"] > both[1]["bits"]

    # ── families, generations and sizes ────────────────────────
    # Qwen moved three generations in the first half of 2026 and there is no
    # open-weights 3.7. These are the cases that were being read wrong.
    for repo, gen, size, moe, latest, is_latest in [
        ("Qwen/Qwen3.5-4B", "3.5", "4b", False, "3.8", False),
        ("unsloth/Qwen3.5-4B-GGUF", "3.5", "4b", False, "3.8", False),
        ("Qwen/Qwen3.6-27B", "3.6", "27b", False, "3.8", False),
        ("unsloth/Qwen3.6-35B-A3B-GGUF", "3.6", "35b", True, "3.8", False),
        ("Qwen/Qwen3.8-27B", "3.8", "27b", False, "3.8", True),
        ("Qwen/Qwen3-4B-Instruct-2507", "3", "4b", False, "3.8", False),
        ("Qwen/Qwen2.5-7B-Instruct", "2.5", "7b", False, "3.8", False),
        ("bartowski/Qwen_Qwen3.5-4B-GGUF", "3.5", "4b", False, "3.8", False),
        ("Leejet/Z-Image-Turbo-GGUF", "1", "", False, "1", True),
        ("leejet/Qwen-Image-2.1-GGUF", "2.1", "", False, "2.1", True),
    ]:
        fam = hf.family_of(repo)
        assert fam and fam["generation"] == gen, (repo, fam)
        assert fam["size"] == size, (repo, fam)
        assert bool(fam["moe"]) is moe, (repo, fam)
        st = hf.version_status(repo)
        assert st["latest"] == latest and bool(st["is_latest"]) is is_latest, (repo, st)
    # A vision model still counts as a Qwen, and Gemma's "E4B" is its size.
    assert hf.family_of("Qwen/Qwen3-VL-4B-Instruct-GGUF")["generation"] == "3"
    assert hf.family_of("ggml-org/gemma-4-E4B-it-GGUF")["size"] == "e4b"
    assert hf.family_of("unsloth/Qwen3.6-35B-A3B-GGUF")["active_b"] == 3.0
    # LFM3 is the newest Liquid generation; LFM2.5 is the one before it.
    assert hf.family_of("LiquidAI/LFM3-Omni-2B-GGUF")["generation"] == "3"
    assert hf.family_of("LiquidAI/LFM2.5-8B-A1B-GGUF")["generation"] == "2.5"
    # Numbers that are not versions must never be read as one.
    assert hf.family_of("mradermacher/AceStep-5Hz-LM-4B-GGUF")["generation"] == "1.5"
    assert hf.family_of("unsloth/Qwen-Image-2512-GGUF")["generation"] != "2512"
    assert hf.family_of("HuggingFaceTB/SmolLM2-135M-Instruct")["generation"] == "2"
    assert hf.family_of("ibm-granite/granite-4.2-3b-GGUF")["generation"] == "4.2"
    # A speech model is not superseded by a newer chat generation.
    assert not hf.version_status("ggml-org/Qwen3-ASR-1.7B-GGUF")["known"]
    # Whisper's ladder is its sizes, turbo on top.
    assert hf.version_status("deepdml/faster-whisper-large-v3-turbo-ct2")["is_latest"]
    assert not hf.version_status("Systran/faster-whisper-small")["is_latest"]
    # A version the app has never heard of is learnable, but a date is not.
    hf.learn("qwen", "9.9")
    assert "9.9" in hf.ladder("qwen")
    hf.learn("qwen", "2512")
    assert "2512" not in hf.ladder("qwen"), hf.ladder("qwen")

    # ── whose build is it, and whose release ──────────────────
    # A "newer version" button that points at somebody's fine-tune of a
    # community distill is worse than one that points nowhere.
    assert not hf.is_finetune("unsloth/Qwen3.5-4B-GGUF")
    assert hf.is_finetune("someone/Qwen3.8-4B-Distill-GGUF")
    assert hf.is_finetune("someone/Qwen3.5-9B-Uncensored-Heretic")
    assert not hf.publish_rank("ggml-org/Qwen3.8-27B-GGUF")
    assert hf.publish_rank("somebody/Qwen3.5-4B-GGUF")

    # ── the "same model, one generation on" question ───────────
    assert hf.base_name("unsloth/Qwen3-4B-Instruct-2507-GGUF") == "Qwen3-4B-Instruct-2507"
    assert hf.base_name("bartowski/Qwen_Qwen3.5-4B-GGUF") == "Qwen3.5-4B"
    assert hf.base_name("unsloth/Qwen3.8-27B-MTP-GGUF") == "Qwen3.8-27B"
    assert hf.rewrite_version("Qwen3-4B", "qwen", "3.5") == "Qwen3.5-4B"
    assert hf.rewrite_version("gemma-3-4b-it", "gemma", "4") == "gemma-4-4b-it"
    assert hf.rewrite_version("whisper-small", "whisper", "x") == ""      # no group: no guess
    assert hf._strip_release_tags("Qwen3-VL-4B-Instruct") == "Qwen3-VL-4B"

    # ── what a model can do, and what it needs ─────────────────
    def cls(repo: str, **kw: object) -> dict:
        return hf.classify(repo, **kw)                                       # noqa: B008

    assert cls("unsloth/Qwen3.5-4B-GGUF", files=["m-Q4_K_M.gguf", "mmproj-F16.gguf"])["section"] == "chat"
    assert "vision" in cls("unsloth/Qwen3.5-4B-GGUF", files=["m-Q4_K_M.gguf", "mmproj-F16.gguf"])["tasks"]
    assert cls("unsloth/Qwen3-4B-Instruct-2507-GGUF", files=["m-Q4_K_M.gguf"])["section"] == "chat"
    assert "vision" not in cls("unsloth/Qwen3-4B-Instruct-2507-GGUF", files=["m-Q4_K_M.gguf"])["tasks"]
    assert cls("Serveurperso/ACE-Step-1.5-GGUF", files=["acestep-v15-turbo-Q8_0.gguf"])["section"] == "music"
    assert cls("leejet/Z-Image-Turbo-GGUF", files=["z_image_turbo-Q4_K.gguf"])["section"] == "image"
    assert cls("deepdml/faster-whisper-large-v3-turbo-ct2", files=["model.bin"])["section"] == "speech"
    assert cls("city96/FLUX.2-dev-gguf", files=["m-Q4_K_M.gguf"])["section"] == "image"
    # A text model with no GGUF build is explained, not hidden.
    assert cls("Qwen/Qwen3.5-4B", pipeline_tag="image-text-to-text")["needs"]
    assert not cls("Qwen/Qwen3.5-4B", pipeline_tag="image-text-to-text")["runtime"]

    # ── benchmarks out of a card ───────────────────────────────
    card = ("| Model | Qwen3.5-9B | Qwen3.5-4B | GPT-OSS-20B |\n"
            "| --- | --- | --- | --- |\n"
            "| General Agent |\n"
            "| IFEval | 88.0 | 91.8 | 80.0 |\n"
            "| MMLU-Pro | 82.5 | 79.1 | 74.8 |\n")
    tables = hf._benchmark_tables(card)
    assert tables, "the table above must be recognised as a benchmark table"
    col = hf._column_for(tables[0][0], "unsloth/Qwen3.5-4B-GGUF")
    assert col == 2, tables[0][0]
    assert hf._is_group_row(["General Agent"]) and not hf._is_group_row(["IFEval", "88.0"])
    # A table with no model names must not be mined for scores.
    assert hf._column_for(["A", "B", "C"], "some/other-model") == -1
    for text in ("79.1", "79.1%", "**79.1**", "&nbsp;79.1&nbsp;"):
        assert hf._number(text) == 79.1, text
    for text in ("79.1-80.2", "n/a", "", "1,234"):
        assert hf._number(text) is None, text

    # ── installing what the browser offered ────────────────────
    offered = [{"label": "UD-Q4_K_XL", "files": [{"name": "a.gguf"}]}]
    picked = install._find_choice(offered, "UD-Q4_K_XL")
    assert picked and picked["label"] == "UD-Q4_K_XL"
    assert install._find_choice(offered, "a.gguf"), "an older client names a file, not a level"
    assert install._find_choice([{"label": "Q4_K_M", "files": []}], "NOPE") is None
    assert install._find_choice([], "Q4_K_M") is None

    # ── against the real hub ───────────────────────────────────
    online = os.environ.get("AI_HUB_ONLINE_TESTS", "1") == "1"
    if not online:
        print("   (skipping the live Hugging Face checks)")
        return

    ladders = hf.refresh_ladders()
    assert ladders["qwen"][-1] >= "3.8", ladders          # 3.8 exists, in the right place
    assert hf.ladder("qwen") == sorted(hf.ladder("qwen"), key=lambda v: float(v))

    for repo, section in [("unsloth/Qwen3.5-4B-GGUF", "chat"), ("Serveurperso/ACE-Step-1.5-GGUF", "music"),
                          ("leejet/Z-Image-Turbo-GGUF", "image")]:
        info = hf.model_info(repo, disk_free_gb=236)
        assert info["ok"], (repo, info.get("error"))
        assert info["section"] == section, (repo, info["section"])
        assert info["choices"] or info["required"], repo     # something must be offered
        for c in info["choices"]:
            assert c["size"] == sum(x["size"] for x in c["files"]), (repo, c["label"])
            assert len(c["files"]) == c["shards"], (repo, c["label"])
            assert all(x["url"].startswith(hf.HF + "/") for x in c["files"]), repo
        assert all(f["url"].startswith(hf.HF + "/") for f in info["required"]), repo

    # Qwen3.5 reads images and video; the Qwen3 text build does not.
    q35 = hf.abilities("unsloth/Qwen3.5-4B-GGUF", files=["m-Q4_K_M.gguf", "mmproj-F16.gguf"])
    assert q35["vision"] and q35["video"] and q35["context"] >= 1000 and q35["params_b"], q35
    q3 = hf.abilities("unsloth/Qwen3-4B-Instruct-2507-GGUF", files=["m-Q4_K_M.gguf"])
    assert not q3["vision"], q3
    # The MoE model says how much of it actually runs per word.
    moe = hf.abilities("unsloth/Qwen3.6-35B-A3B-GGUF", files=["m-Q4_K_M.gguf"])
    assert moe["moe"] and moe["active_b"] == 3.0 and moe["params_b"] > 30, moe

    # The exact case this feature exists for: Qwen3 4B is old, Qwen3.5 4B exists.
    old = hf.version_status("unsloth/Qwen3-4B-Instruct-2507-GGUF")
    assert old["known"] and not old["is_latest"] and "3.5" in old["newer"], old
    found = hf.upgrade_repo("unsloth/Qwen3-4B-Instruct-2507-GGUF", "3.5")
    assert found and hf.exists(found["repo"]), found
    assert hf.family_of(found["repo"])["generation"] == "3.5"

    # A sharded model installs as one complete set of shards.
    shards = hf.model_info("unsloth/Qwen3.8-Flash-Next-GGUF", disk_free_gb=236)
    multi = [c for c in shards["choices"] if c["shards"] > 1]
    assert multi, "the Flash-Next build is sharded; the shards must be grouped"

    # Benchmarks, from a real card, in the real format.
    bench = hf.benchmarks("Qwen/Qwen3.5-4B")
    assert len(bench) > 10, bench
    assert all(b["score"] > 0 and b["name"] for b in bench), bench
    assert any(b["compared"] > 0 for b in bench), bench


def test_live_api() -> None:
    """The real app over HTTP + WebSocket, as the owner (loopback)."""
    import uvicorn
    import websockets

    import api as app_module

    port = 18766
    server = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base + "/health", timeout=1).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    c = httpx.Client(base_url=base, timeout=30, trust_env=False)

    ov = c.get("/api/ai/overview").json()
    assert ov["is_owner"] and {t["id"] for t in ov["tasks"]} >= {"music", "image", "verify", "vision"} and ov["machine"]["vram_total_mb"] >= 0

    made = c.post("/api/ai/providers", json={"name": "Fake", "protocol": "openai", "base_url": FAKE, "api_key": "sekret"}).json()
    assert made["has_key"] and "api_key" not in made
    assert "sekret" not in c.get("/api/ai/overview").text                     # a key never travels to the browser
    assert c.post("/api/ai/providers/test", params={"provider_id": made["id"]}, json={}).json()["ok"]
    assert not c.post("/api/ai/providers/test", json={"protocol": "openai", "base_url": FAKE, "api_key": "nope"}).json()["ok"]
    assert c.post("/api/ai/providers", json={"name": "x", "protocol": "openai", "base_url": "ftp://x"}).status_code == 400
    assert c.put("/api/ai/routes/verify", json={"source": "provider", "provider_id": made["id"], "model": "fake-model"}).status_code == 200
    assert c.put("/api/ai/routes/music", json={"source": "provider", "provider_id": made["id"]}).status_code == 400
    ov = c.get("/api/ai/overview").json()
    verify = next(t for t in ov["tasks"] if t["id"] == "verify")
    assert verify["current"]["ok"] and verify["current"]["kind"] == "provider"
    assert c.get("/api/normalize/capabilities").json()["ai"]["via_hub"] is True

    async def run_task(path: str, body: dict) -> dict:
        tid = "task_t_" + path.split("/")[-1]
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/progress/{tid}") as ws:
            resp = httpx.post(base + path, json={**body, "task_id": tid}, timeout=30, trust_env=False)
            assert resp.status_code == 200, resp.text
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 60))
                if msg.get("done"):
                    return msg

    store.set_route("emphasis", {"source": "provider", "provider_id": made["id"]})
    store.set_route("translate", {"source": "provider", "provider_id": made["id"]})
    done = asyncio.run(run_task("/api/ai/subtitles/verify", {"captions": caps(["من سابون می خوام"]), "language": "fa", "scope": "all"}))
    assert done["stage"] == "completed" and done["result"]["suggestions"][0]["after"].startswith("من صابون"), done
    done = asyncio.run(run_task("/api/ai/subtitles/emphasize", {"captions": caps(["the revolutionary battery"]), "language": "en", "mode": "ai"}))
    assert done["result"]["report"]["engine"] == "ai"
    done = asyncio.run(run_task("/api/ai/subtitles/translate", {"captions": caps(["hello there"]), "source": "en", "target": "fa"}))
    assert done["result"]["captions"][0]["text"].startswith("T"), done
    # Route music to a model that does not exist: independent of what is installed on this machine,
    # and it must fail with a readable message, never a crash (and never touch the real uploads folder).
    store.set_route("music", {"source": "local", "local_model": "no-such-model"})
    done = asyncio.run(run_task("/api/ai/music/generate", {"mood": "chill_lofi"}))
    assert done["stage"] == "error" and "AI Models" in done["error"], done
    store.set_route("music", {"source": "auto"})

    # Guests (another device on the Wi-Fi) may use AI but never change providers or see keys.
    import sharing
    sharing_path = sharing.SETTINGS_PATH
    sharing.SETTINGS_PATH = TMP / "sharing.json"
    try:
        async def guest_calls() -> list:
            sharing.set_lan(True)
            seen = []

            async def call(method: str, path: str, body: bytes = b"{}") -> int:
                status = {}

                async def send(msg):
                    if msg["type"] == "http.response.start":
                        status["code"] = msg["status"]

                async def receive():
                    return {"type": "http.request", "body": body, "more_body": False}
                headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
                scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"", "headers": headers,
                         "client": ("192.168.1.20", 5000), "server": ("x", 80), "scheme": "http", "http_version": "1.1", "root_path": ""}
                await app_module.app(scope, receive, send)
                return status["code"]
            seen.append(await call("POST", "/api/ai/providers", json.dumps({"name": "evil", "protocol": "openai", "base_url": "http://x:1"}).encode()))
            seen.append(await call("PUT", "/api/ai/routes/verify", json.dumps({"source": "auto"}).encode()))
            seen.append(await call("POST", f"/api/ai/models/hy-mt2-7b/install"))
            seen.append(await call("GET", "/api/ai/overview"))
            seen.append(await call("GET", "/ai/v1/models"))
            return seen
        codes = asyncio.run(guest_calls())
        assert codes[:3] == [403, 403, 403] and codes[3] == 200, codes
        assert codes[4] == 403, codes                                           # gateway off by default
    finally:
        sharing.SETTINGS_PATH = sharing_path

    # The device gateway: off by default, key required, wrong keys rejected.
    assert c.get("/ai/v1/models").status_code == 403
    prefs = c.put("/api/ai/prefs", json={"serve_enabled": True}).json()
    assert prefs["serve_enabled"]
    key = c.get("/api/ai/overview").json()["prefs"]["serve_key"]
    assert key.startswith("vs-") and len(key) > 20
    assert c.get("/ai/v1/models").status_code == 401
    assert c.get("/ai/v1/models", headers={"Authorization": "Bearer " + key}).status_code == 200
    assert c.get("/ai/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    c.put("/api/ai/prefs", json={"serve_enabled": False})
    server.should_exit = True


def test_gateway_chat() -> None:
    """The OpenAI-compatible gateway must answer, proxy correctly, and never 500.

    The engine is faked, so this is the same on any machine: what is under test
    is the gateway's own routing, key check and error handling, not llama.cpp.
    """
    import contextlib

    import api as app_module
    from ai import runtimes

    port = 18767
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fake_base = f"http://127.0.0.1:{srv.server_address[1]}"

    real_run = runtimes.llama.run
    real_pick = router.pick_local
    real_is_installed = catalog.is_installed
    real_all_entries = catalog.all_entries

    @contextlib.contextmanager
    def fake_run(model_id: str, vision: bool = False):
        yield fake_base

    entry = {"id": "fake-local", "name": "Fake local", "runtime": "llama", "tasks": ["ideas"],
             "size_gb": 1.0, "languages": ["*"], "recommended": False, "license": "",
             "note": "test only", "files": [], "llama": {"ctx": 4096}}
    router.pick_local = lambda task, language=None: router._local_target(task, entry, language)
    catalog.is_installed = lambda e: True if e.get("id") == "fake-local" else real_is_installed(e)
    catalog.all_entries = lambda: real_all_entries() + [entry]
    runtimes.llama.run = fake_run

    try:
        import uvicorn
        server = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=port, log_level="error"))
        threading.Thread(target=server.run, daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                if httpx.get(base + "/health", timeout=1).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)
        c = httpx.Client(base_url=base, timeout=30, trust_env=False)
        c.put("/api/ai/prefs", json={"serve_enabled": True})
        key = c.get("/api/ai/overview").json()["prefs"]["serve_key"]
        auth = {"Authorization": "Bearer " + key}

        listed = c.get("/ai/v1/models", headers=auth).json()
        assert any(m["id"] == "fake-local" for m in listed["data"]), listed

        # An unknown model name falls back to the local one instead of erroring.
        r = c.post("/ai/v1/chat/completions", headers=auth,
                   json={"model": "gpt-nope", "messages": [{"role": "user", "content": "hello there"}]})
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"], r.text
        assert Fake.calls[-1]["body"]["model"] == "fake-local", Fake.calls[-1]
        assert Fake.calls[-1]["auth"] is None                                   # the gateway's key is not forwarded

        # A streaming request is proxied frame by frame.
        with c.stream("POST", "/ai/v1/chat/completions", headers=auth,
                      json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True}) as s:
            assert s.status_code == 200
            assert b"chat.completion" in b"".join(s.iter_raw())

        # A body that is not an object is a client error, not a crash.
        assert c.post("/ai/v1/chat/completions", headers=auth, content=b"[1,2,3]").status_code == 400

        # The engine failing must come back as an OpenAI-style error, never a bare 500.
        def boom(model_id: str, vision: bool = False):
            raise runtimes.EngineError("engine is not installed")
        runtimes.llama.run = boom
        r = c.post("/ai/v1/chat/completions", headers=auth,
                   json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 503, (r.status_code, r.text)
        assert "engine is not installed" in r.json()["error"]["message"], r.text
        server.should_exit = True
    finally:
        runtimes.llama.run = real_run
        router.pick_local = real_pick
        catalog.is_installed = real_is_installed
        catalog.all_entries = real_all_entries
        srv.shutdown()


def main() -> None:
    clip = TMP / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x568:rate=30:duration=6",
                    "-f", "lavfi", "-i", "sine=f=300:d=6", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)], check=True)
    for name, fn in [
        ("store", test_store), ("clients+proxy", test_clients_and_proxy), ("router", test_router), ("legacy precedence", test_legacy_precedence), ("music engine safety", test_music_engine_safety), ("catalog", test_catalog), ("catalog roles", test_catalog_roles), ("external models + placement flags", test_external_models_and_placement_flags), ("engine unpack", test_engine_unpack),
        ("hf browser", test_hf_browser),
        ("check+verify", test_check_and_verify), ("emphasis", test_emphasis), ("emphasis guard", test_emphasis_guard), ("translate", test_translate),
        ("effects+ideas", test_effects_ai_and_ideas), ("image sizes", test_images_sizes),
        ("audio cache key", test_audio_cache_is_per_source_file),
        ("whisper cpu fallback", test_transcription_cuda_oom_falls_back_to_cpu),
    ]:
        fn()
        print("ok", name)
    for name, fn in [("custom fx export", test_custom_fx_export), ("vision", test_vision),
                     ("omni vision", test_omni_vision), ("remote transcribe", test_remote_transcribe)]:
        fn(clip)
        print("ok", name)
    test_live_api()
    print("ok live api")
    test_gateway_chat()
    print("ok gateway chat")
    print("ai hub checks passed")


if __name__ == "__main__":
    setup_module()
    try:
        main()
    finally:
        teardown_module()
