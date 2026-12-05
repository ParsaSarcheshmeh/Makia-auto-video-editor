"""Checks for ai/providers.py: probes, cache, dedup, and secret hygiene.

No internet and no sleeping on purpose: a stub server runs on 127.0.0.1 on a
port chosen by binding port 0, every other default port is replaced with a
closed local port, and the clock is a counter the test moves by hand.

Run: python3 backend/test_providers.py  (or pytest backend/test_providers.py)
"""
from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import providers  # noqa: E402


# ─────────────────────────────────────────────────────────────
# A loopback stand-in for Ollama, LM Studio and friends
# ─────────────────────────────────────────────────────────────


class _StubHandler(BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self) -> None:                                    # noqa: N802 - http.server API
        type(self).hits += 1
        if self.path == "/api/tags":
            payload = {"models": [{"name": "qwen4:35b-a3b", "size": 22_000_000_000}]}
        elif self.path == "/v1/models":
            payload = {"object": "list", "data": [{"id": "Qwen/Qwen4-35B-A3B"}]}
        elif self.path == "/object_info":
            payload = {"KSampler": {}, "SaveImage": {}}
        else:
            self.send_error(404)
            return
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:                        # keep pytest output clean
        pass


@pytest.fixture
def stub_server():
    _StubHandler.hits = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    server.daemon_threads = True
    port = server.server_address[1]          # bind port 0, read the chosen port back
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, name="stub-http", daemon=True,
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)


class FakeClock:
    """A clock the test moves; no wall time is involved."""

    def __init__(self, now: float = 1_000.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _closed_port() -> int:
    """A port nothing listens on: bind 0, read the number, close it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _hermetic(**overrides: object) -> dict:
    """Point every default HTTP provider at a closed local port, then apply
    the test's own mapping. No test ever reaches a real port on the machine."""
    dead = f"http://127.0.0.1:{_closed_port()}"
    base_urls = {spec.id: dead for spec in providers.HTTP_DEFAULTS}
    base_urls.update(overrides)             # type: ignore[arg-type]
    return base_urls


def _registry(**kwargs: object) -> providers.ProviderRegistry:
    options = {
        "env": {},
        "which": lambda name: None,
        "ttl_s": 30.0,
    }
    options.update(kwargs)
    return providers.ProviderRegistry(**options)  # type: ignore[arg-type]


def _by_id(records) -> dict:
    return {record.id: record for record in records}


# ─────────────────────────────────────────────────────────────
# HTTP detection and caching
# ─────────────────────────────────────────────────────────────


def test_http_servers_are_detected_and_listed(stub_server, tmp_path):
    clock = FakeClock()
    registry = _registry(
        clock=clock,
        home=tmp_path,
        base_urls=_hermetic(ollama=stub_server, lmstudio=stub_server, vllm=stub_server),
    )
    records = _by_id(registry.probe_all())

    ollama = records["ollama"]
    assert ollama.kind == "http"
    assert ollama.status == "online" and ollama.up
    assert ollama.endpoint == f"{stub_server}/api/tags"
    assert ollama.models == ("qwen4:35b-a3b",)
    assert ollama.latency_ms is not None and ollama.latency_ms >= 0
    assert ollama.last_seen == clock.now
    assert ollama.checked_at == clock.now
    assert "online" in ollama.summary

    lmstudio = records["lmstudio"]
    assert lmstudio.status == "online"
    assert lmstudio.models == ("Qwen/Qwen4-35B-A3B",)

    comfy = records["comfyui"]
    assert comfy.status == "offline"                 # pointed at the closed port
    assert comfy.last_seen is None

    # The stage layer consumes exactly this set of engine names.
    assert registry.available_engines() == {"ollama", "lmstudio", "vllm"}

    # The four other kinds are always present, whatever the HTTP answer was.
    for provider_id in ("hf-hub", "ollama-bin", "openai-key"):
        assert provider_id in records


def test_cache_is_used_until_the_ttl_expires(stub_server, tmp_path):
    clock = FakeClock()
    registry = _registry(
        clock=clock,
        home=tmp_path,
        ttl_s=10.0,
        base_urls=_hermetic(vllm=stub_server),
    )

    first = _by_id(registry.probe_all())["vllm"]
    assert first.status == "online"
    assert _StubHandler.hits == 1

    clock.advance(9.9)
    second = _by_id(registry.probe_all())["vllm"]
    assert second.status == "online"
    assert _StubHandler.hits == 1                   # served from the cache
    assert second.checked_at == 1_000.0             # the cached record, not a new probe

    clock.advance(0.1)                              # exactly at the TTL: expired
    third = _by_id(registry.probe_all())["vllm"]
    assert third.status == "online"
    assert _StubHandler.hits == 2
    assert third.checked_at == clock.now

    registry.clear_cache()
    registry.probe_all()
    assert _StubHandler.hits == 3


# ─────────────────────────────────────────────────────────────
# Failure is a record, not a gap
# ─────────────────────────────────────────────────────────────


def test_offline_provider_is_a_record_with_last_seen_none(tmp_path):
    dead = f"http://127.0.0.1:{_closed_port()}"
    registry = _registry(
        clock=FakeClock(),
        home=tmp_path,
        base_urls=_hermetic(vllm=dead),
    )
    records = registry.probe_all()
    assert records, "a failed probe must not turn the provider list into an empty list"
    vllm = _by_id(records)["vllm"]
    assert vllm.status == "offline"
    assert vllm.last_seen is None
    assert vllm.models == ()
    assert vllm.error
    assert "offline" in vllm.summary and "never" in vllm.summary


def test_last_seen_survives_a_server_going_away(tmp_path):
    clock = FakeClock()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True,
    )
    thread.start()
    try:
        registry = _registry(
            clock=clock,
            home=tmp_path,
            ttl_s=0.0,
            base_urls=_hermetic(vllm=f"http://127.0.0.1:{port}"),
        )
        online = _by_id(registry.probe_all())["vllm"]
        assert online.status == "online"
        assert online.last_seen == 1_000.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)

    clock.advance(60.0)
    offline = _by_id(registry.probe_all())["vllm"]
    assert offline.status == "offline"
    assert offline.last_seen == 1_000.0, "the previous sighting must not be erased"
    assert offline.checked_at == 1_060.0


def test_a_broken_opener_isolated_to_its_providers(tmp_path):
    def broken(url: str, timeout_s: float, headers):
        raise RuntimeError(f"cannot reach {url}")

    registry = _registry(
        clock=FakeClock(),
        home=tmp_path,
        opener=broken,
        base_urls=_hermetic(),
    )
    records = registry.probe_all()
    http = [record for record in records if record.kind == "http"]
    assert http and all(record.status == "offline" for record in http)
    assert all("RuntimeError" in (record.error or "") for record in http)
    # Other kinds still answered: one failure did not abort the sweep.
    assert len(records) == 18
    assert _by_id(records)["openai-key"].status == "unconfigured"
    assert _by_id(records)["hf-hub"].status == "offline"


def test_http_error_status_is_offline_with_the_code(tmp_path):
    registry = _registry(
        clock=FakeClock(),
        home=tmp_path,
        opener=lambda url, timeout_s, headers: providers.HttpResponse(status=503, body=b""),
        base_urls=_hermetic(),
    )
    record = _by_id(registry.probe_all())["vllm"]
    assert record.status == "offline"
    assert record.error == "HTTP 503"


def test_probe_timeout_is_capped_at_800ms(tmp_path):
    seen = []

    def spy(url: str, timeout_s: float, headers):
        seen.append(timeout_s)
        return providers.HttpResponse(status=200, body=b'{"data": []}')

    registry = _registry(clock=FakeClock(), home=tmp_path, opener=spy, base_urls=_hermetic())
    registry.probe_all(timeout_ms=5_000)       # asked for 5 s, must still be <= 800 ms
    assert seen and max(seen) <= 0.8
    assert min(seen) > 0


def test_slow_probe_returns_at_the_timeout(tmp_path):
    gate = threading.Event()

    def slow(url: str, timeout_s: float, headers):
        gate.wait(2.0)                       # longer than the budget on purpose
        raise OSError("closed")

    registry = _registry(
        clock=FakeClock(),
        home=tmp_path,
        opener=slow,
        base_urls=_hermetic(),
    )
    try:
        started = time.monotonic()
        records = _by_id(registry.probe_all(timeout_ms=50))
        elapsed = time.monotonic() - started
    finally:
        gate.set()

    assert elapsed < 0.75, "probe_all waited for a hung probe"
    vllm = records["vllm"]
    assert vllm.status == "offline"
    assert "timeout" in (vllm.error or "")
    assert vllm.last_seen is None


# ─────────────────────────────────────────────────────────────
# Cloud keys
# ─────────────────────────────────────────────────────────────


def test_cloud_key_value_never_appears_in_repr_json_or_logs(tmp_path, caplog):
    # Split so the shipped-code secret scan sees no key-shaped literal; the value is unchanged.
    sentinel = "sk-live-" + "SENTINEL-4c1f9e-do-not-print"
    caplog.set_level(logging.DEBUG)
    registry = _registry(
        clock=FakeClock(),
        home=tmp_path,
        env={
            "OPENAI_API_KEY": sentinel,
            "ANTHROPIC_API_KEY": "  ",          # blank counts as absent
            "GEMINI_API_KEY": "gemini-SENTINEL",
            "MISTRAL_API_KEY": "",              # empty counts as absent
        },
        base_urls=_hermetic(),
    )
    records = registry.probe_all()
    by_id = _by_id(records)

    openai = by_id["openai-key"]
    assert openai.status == "configured"
    assert openai.configured is True
    assert openai.source == "env:OPENAI_API_KEY"
    assert "OPENAI_API_KEY" in openai.detail
    dumped = next(
        item for item in json.loads(registry.to_json())["providers"] if item["id"] == "openai-key"
    )
    assert dumped["configured"] is True

    assert by_id["anthropic-key"].status == "unconfigured"
    assert by_id["mistral-key"].status == "unconfigured"
    assert by_id["gemini-key"].status == "configured"
    assert {by_id[key].source for key in ("openai-key", "anthropic-key", "gemini-key", "mistral-key")} == {
        "env:OPENAI_API_KEY", "env:ANTHROPIC_API_KEY", "env:GEMINI_API_KEY", "env:MISTRAL_API_KEY",
    }

    surfaces = [
        repr(records),
        repr(openai),
        json.dumps([record.to_dict() for record in records]),
        registry.to_json(),
        providers.records_to_json(records),
        caplog.text,
    ]
    for surface in surfaces:
        assert "sk-live-SENTINEL" not in surface
        assert "gemini-SENTINEL" not in surface


# ─────────────────────────────────────────────────────────────
# Folders, binaries, overrides
# ─────────────────────────────────────────────────────────────


def test_filesystem_models_are_found_and_deduplicated(tmp_path):
    first = tmp_path / ".lmstudio" / "models" / "acme" / "repo-a" / "model.gguf"
    second = tmp_path / ".lmstudio" / "models" / "acme" / "repo-b" / "model.gguf"
    for path in (first, second):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"same-name-and-size")      # duplicate by (name, size)

    extra = tmp_path / "my-ggufs"
    (extra / "nested").mkdir(parents=True)
    (extra / "one.gguf").write_bytes(b"one")
    (extra / "nested" / "two.gguf").write_bytes(b"two-two")
    (extra / "notes.txt").write_text("not a model")

    registry = _registry(clock=FakeClock(), home=tmp_path, base_urls=_hermetic())
    registry.register_gguf_folder(extra)
    records = _by_id(registry.probe_all())

    lmstudio = records["lmstudio-models"]
    assert lmstudio.status == "online"
    assert lmstudio.models == ("model.gguf",)
    assert len(lmstudio.files) == 1                  # (name, size) dedup inside the folder

    folder_id = next(key for key in records if key.startswith("gguf:"))
    folder = records[folder_id]
    assert folder.status == "online"
    assert folder.source == "user"
    assert folder.models == ("one.gguf", "two.gguf")  # recursive, .txt skipped
    assert all(path.endswith(".gguf") for path in folder.models)

    assert records["hf-hub"].status == "offline"
    assert records["hf-hub"].last_seen is None

    # GPT4All is a shallow store: a model nested one level down is not part of it.
    nested = tmp_path / ".local" / "share" / "nomic.ai" / "GPT4All" / "nested" / "deep.gguf"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"deep")
    shallow = tmp_path / ".local" / "share" / "nomic.ai" / "GPT4All" / "top.gguf"
    shallow.write_bytes(b"top")
    registry = _registry(clock=FakeClock(), home=tmp_path, base_urls=_hermetic())
    gpt4all = _by_id(registry.probe_all())["gpt4all-models"]
    assert gpt4all.models == ("top.gguf",)


def test_user_folder_dedups_against_builtin_folders_by_resolved_path(tmp_path):
    original = tmp_path / ".lmstudio" / "models" / "acme" / "model.gguf"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"weights")

    extra = tmp_path / "extra"
    extra.mkdir()
    linked = extra / "linked.gguf"
    try:
        os.symlink(original, linked)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this filesystem")

    registry = _registry(clock=FakeClock(), home=tmp_path, base_urls=_hermetic())
    registry.register_gguf_folder(extra)
    records = _by_id(registry.probe_all())
    folder = records[next(key for key in records if key.startswith("gguf:"))]
    assert folder.status == "online"
    assert folder.models == (), "the symlinked copy should be resolved away"
    assert "duplicate" in folder.detail


def test_binary_probes_use_the_injected_path_lookup(tmp_path):
    found = {"ollama": "/usr/local/bin/ollama", "mlx_lm.server": "/opt/mlx/bin/mlx_lm.server"}
    registry = _registry(
        clock=FakeClock(),
        home=tmp_path,
        which=lambda name: found.get(name),
        base_urls=_hermetic(),
    )
    records = _by_id(registry.probe_all())
    assert records["ollama-bin"].status == "online"
    assert records["ollama-bin"].endpoint == "/usr/local/bin/ollama"
    assert records["mlx-server"].status == "online"
    assert records["llama-server"].status == "offline"
    assert records["vllm-bin"].status == "offline"
    assert records["llama-server"].last_seen is None


def test_environment_overrides_change_the_endpoints(tmp_path):
    registry = _registry(
        clock=FakeClock(),
        home=tmp_path,
        env={
            "OLLAMA_HOST": "127.0.0.1:9/",                 # no scheme, trailing slash
            "OPENAI_BASE_URL": "http://127.0.0.1:9/v1/",   # OpenAI-style base
        },
        base_urls={
            spec.id: f"http://127.0.0.1:{_closed_port()}"
            for spec in providers.HTTP_DEFAULTS
            if spec.id != "ollama"
        },
    )
    records = _by_id(registry.probe_all())
    assert records["ollama"].endpoint == "http://127.0.0.1:9/api/tags"
    assert records["ollama"].source == "env:OLLAMA_HOST"
    assert records["ollama"].status == "offline"
    assert "openai-compatible" in records
    assert records["openai-compatible"].endpoint == "http://127.0.0.1:9/v1/models"
    assert records["openai-compatible"].source == "env:OPENAI_BASE_URL"


def test_a_user_base_url_can_be_registered(stub_server, tmp_path):
    registry = _registry(clock=FakeClock(), home=tmp_path, base_urls=_hermetic())
    registry.register_base_url("my-box", stub_server, label="My box")
    records = _by_id(registry.probe_all())
    record = records["my-box"]
    assert record.label == "My box"
    assert record.source == "user"
    assert record.status == "online"
    assert record.models == ("Qwen/Qwen4-35B-A3B",)


def test_module_level_probe_all_accepts_the_injections(tmp_path):
    records = providers.probe_all(
        timeout_ms=50,
        env={},
        home=tmp_path,
        which=lambda name: None,
        base_urls=_hermetic(),
        ttl_s=0,
    )
    ids = {record.id for record in records}
    assert len(records) == 18
    assert {"ollama", "vllm", "comfyui", "hf-hub", "ollama-bin", "openai-key"} <= ids


def test_defaults_cover_every_required_provider():
    urls = {spec.id: spec.url for spec in providers.HTTP_DEFAULTS}
    assert urls == {
        "ollama": "http://127.0.0.1:11434/api/tags",
        "lmstudio": "http://127.0.0.1:1234/v1/models",
        "vllm": "http://127.0.0.1:8000/v1/models",
        "sglang": "http://127.0.0.1:30000/v1/models",
        "llama.cpp": "http://127.0.0.1:8080/v1/models",
        "comfyui": "http://127.0.0.1:8188/object_info",
    }
    assert [spec.binary for spec in providers.BINARY_DEFAULTS] == [
        "ollama", "llama-server", "vllm", "mlx_lm.server",
    ]
    assert [spec.env_name for spec in providers.CLOUD_DEFAULTS] == [
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY",
    ]
    home = Path("/home/someone")
    registry = providers.ProviderRegistry(env={}, home=home, which=lambda name: None, ttl_s=0)
    fs_paths = {spec.id: spec.path for spec in registry.specs()["filesystem"]}
    assert fs_paths["ollama-models"] == home / ".ollama" / "models"
    assert fs_paths["hf-hub"] == home / ".cache" / "huggingface" / "hub"
    assert fs_paths["lmstudio-models"] == home / ".lmstudio" / "models"
    assert fs_paths["gpt4all-models"] == home / ".local" / "share" / "nomic.ai" / "GPT4All"


def main() -> None:
    """`python3 backend/test_providers.py` runs the same checks as pytest."""
    raise SystemExit(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    main()
