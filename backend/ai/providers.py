"""Where the models and the keys actually are, asked without blocking the UI.

The app can run a model from six local servers, from four on-disk model
folders, from four command line programs, or from a cloud key in the
environment. Every one of those is a different kind of question, and all of
them must answer quickly even when nothing is running:

    http        GET a small endpoint with a hard socket timeout (<= 800 ms)
    filesystem  look in a folder, never hash a file
    binary      ask PATH for a program
    cloud key   look at an environment variable's presence, never its value

Three rules shape the module:

1. **A provider is a record, not a row in a list.** When a probe fails, the
   record still exists and says `offline`, with the last time it was seen
   (`last_seen`) or `None`. An unreachable vLLM therefore shows up as
   "vLLM - offline" rather than quietly disappearing from the UI.

2. **Probes run side by side and are capped.** `probe_all` starts every
   uncached probe in a daemon thread and stops waiting after the timeout
   budget, so one dead port cannot hold the settings page for 8 seconds.
   Results are cached for `ttl_s` seconds against an injectable clock.

3. **Secrets are never copied.** A cloud key is reduced to a boolean while
   the environment is read; the value is not put in the record, the JSON
   dump, or the log line. `source` names the variable, nothing more.

Everything that touches the outside world is injected: `clock`, `opener`,
`env`, `home` and `which`. Tests bind a real stub server on loopback, pass a
fake clock, and never depend on what happens to be installed on the machine.

Model files are deduplicated by resolved path and by `(name, size)` instead of
by hashing: a 20 GB GGUF takes long enough to read that hashing it would be a
worse hang than any probe, while name+size already catches the copies,
symlinked snapshots and re-downloaded duplicates we care about.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

log = logging.getLogger("videostudio.ai.providers")

# A probe may never wait longer than this, whatever the caller asks for.
MAX_PROBE_TIMEOUT_MS = 800
# Extra wall time allowed for a thread to be scheduled and hand back a result.
_SCHEDULING_SLACK_S = 0.10
DEFAULT_TTL_S = 15.0
_MAX_SCAN_ENTRIES = 4_000
_MAX_BODY_BYTES = 16_000_000


class Status:
    """The four states a provider record can be in."""

    ONLINE = "online"
    OFFLINE = "offline"
    UNCONFIGURED = "unconfigured"
    CONFIGURED = "configured"
    ALL = (ONLINE, OFFLINE, UNCONFIGURED, CONFIGURED)


class Kind:
    HTTP = "http"
    FILESYSTEM = "filesystem"
    BINARY = "binary"
    CLOUD = "cloud"


# ─────────────────────────────────────────────────────────────
# Records
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelFile:
    """One weight file found on disk. `path` is resolved, so two symlinked
    snapshots of the same blob compare equal."""

    name: str
    size: int
    path: str

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "size": self.size, "path": self.path}


@dataclass(frozen=True)
class ProviderRecord:
    """What one probe found. A failed probe is a record with status offline."""

    id: str
    label: str
    kind: str
    status: str
    source: str = "default"
    endpoint: Optional[str] = None
    models: Tuple[str, ...] = ()
    files: Tuple[ModelFile, ...] = ()
    detail: str = ""
    error: Optional[str] = None
    last_seen: Optional[float] = None
    checked_at: Optional[float] = None
    latency_ms: Optional[float] = None

    @property
    def up(self) -> bool:
        """True when the provider can be used right now."""
        return self.status in (Status.ONLINE, Status.CONFIGURED)

    @property
    def configured(self) -> bool:
        """For a cloud key: present or not. Always False for other kinds."""
        return self.status == Status.CONFIGURED

    @property
    def summary(self) -> str:
        """A one-line status for the settings page."""
        bits: List[str] = [self.label, self.status]
        if self.models:
            bits.append(f"{len(self.models)} model{'s' if len(self.models) != 1 else ''}")
        if self.status == Status.OFFLINE:
            seen = (
                time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(self.last_seen))
                if self.last_seen is not None
                else "never"
            )
            bits.append(f"last seen {seen}")
        if self.status == Status.ONLINE and self.latency_ms is not None:
            bits.append(f"{self.latency_ms:.0f} ms")
        return " · ".join(bits)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe view. Nothing here can contain a secret: cloud records
        carry only the variable name in `source`."""
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "status": self.status,
            "source": self.source,
            "endpoint": self.endpoint,
            "models": list(self.models),
            "files": [f.to_dict() for f in self.files],
            "detail": self.detail,
            "error": self.error,
            "last_seen": self.last_seen,
            "checked_at": self.checked_at,
            "latency_ms": self.latency_ms,
            "up": self.up,
            "configured": self.configured,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class _CacheEntry:
    record: ProviderRecord
    at: float


# ─────────────────────────────────────────────────────────────
# What to probe
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class HttpSpec:
    id: str
    label: str
    base_url: str
    models_path: str = "/v1/models"
    source: str = "default"

    @property
    def url(self) -> str:
        path = self.models_path if self.models_path.startswith("/") else f"/{self.models_path}"
        return f"{self.base_url.rstrip('/')}{path}"


@dataclass(frozen=True)
class FsSpec:
    id: str
    label: str
    path: Path
    mode: str = "weights"          # "weights" | "gguf" | "ollama"
    recursive: bool = True
    source: str = "default"


@dataclass(frozen=True)
class BinarySpec:
    id: str
    label: str
    binary: str


@dataclass(frozen=True)
class CloudSpec:
    id: str
    label: str
    env_name: str


HTTP_DEFAULTS: Tuple[HttpSpec, ...] = (
    HttpSpec("ollama", "Ollama", "http://127.0.0.1:11434", "/api/tags"),
    HttpSpec("lmstudio", "LM Studio", "http://127.0.0.1:1234", "/v1/models"),
    HttpSpec("vllm", "vLLM", "http://127.0.0.1:8000", "/v1/models"),
    HttpSpec("sglang", "SGLang", "http://127.0.0.1:30000", "/v1/models"),
    HttpSpec("llama.cpp", "llama.cpp (llama-server)", "http://127.0.0.1:8080", "/v1/models"),
    HttpSpec("comfyui", "ComfyUI", "http://127.0.0.1:8188", "/object_info"),
)

FS_DEFAULTS: Tuple[Tuple[str, str, Path, str, bool], ...] = (
    ("ollama-models", "Ollama model store", Path(".ollama") / "models", "ollama", True),
    ("hf-hub", "Hugging Face cache", Path(".cache") / "huggingface" / "hub", "weights", True),
    ("lmstudio-models", "LM Studio models", Path(".lmstudio") / "models", "weights", True),
    ("gpt4all-models", "GPT4All models", Path(".local") / "share" / "nomic.ai" / "GPT4All", "weights", False),
)

BINARY_DEFAULTS: Tuple[BinarySpec, ...] = (
    BinarySpec("ollama-bin", "Ollama program", "ollama"),
    BinarySpec("llama-server", "llama.cpp server program", "llama-server"),
    BinarySpec("vllm-bin", "vLLM program", "vllm"),
    BinarySpec("mlx-server", "MLX server program", "mlx_lm.server"),
)

CLOUD_DEFAULTS: Tuple[CloudSpec, ...] = (
    CloudSpec("openai-key", "OpenAI key", "OPENAI_API_KEY"),
    CloudSpec("anthropic-key", "Anthropic key", "ANTHROPIC_API_KEY"),
    CloudSpec("gemini-key", "Gemini key", "GEMINI_API_KEY"),
    CloudSpec("mistral-key", "Mistral key", "MISTRAL_API_KEY"),
)

_WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".mlx")
_GGUF_SUFFIXES = (".gguf",)


# ─────────────────────────────────────────────────────────────
# The HTTP question
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes


# Loopback probes never go through an HTTP proxy: a stale HTTP_PROXY would
# otherwise make every local server look offline. Remote base URLs still
# follow the environment's proxy settings.
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_loopback(host: Optional[str]) -> bool:
    if not host:
        return False
    name = host.strip("[]").lower()
    return name in {"localhost", "::1"} or name.startswith("127.")


def urllib_open(url: str, timeout_s: float, headers: Mapping[str, str]) -> HttpResponse:
    """The default opener: one GET, bounded body, bounded time."""
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    open_url = _DIRECT_OPENER.open if _is_loopback(urlsplit(url).hostname) else urllib.request.urlopen
    try:
        with open_url(request, timeout=timeout_s) as response:
            return HttpResponse(
                status=int(getattr(response, "status", 0) or 0),
                body=response.read(_MAX_BODY_BYTES),
            )
    except urllib.error.HTTPError as exc:
        # A real answer from the server, just not a 200: keep the status.
        return HttpResponse(status=int(exc.code), body=b"")


def _safe_url(url: str) -> str:
    """Drop userinfo, query and fragment: a key pasted into a URL must not be
    copied into a record or a log line."""
    try:
        parts = urlsplit(url)
        netloc = parts.netloc
        if parts.username or parts.password:
            host = parts.hostname or ""
            try:
                port = parts.port
            except ValueError:
                port = None
            netloc = f"{host}:{port}" if port else host
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        return "<invalid url>"


_USERINFO = re.compile(r"(://)[^/@\s]+@")


def _clean_error(exc: BaseException) -> str:
    text = _USERINFO.sub(r"\1***@", str(exc)).strip()
    return text[:200] if text else type(exc).__name__


def _normalize_base(url: str) -> str:
    """`localhost:11434`, `http://host:11434/` and `http://host:11434/api`
    all become `http://host:11434`."""
    value = (url or "").strip().rstrip("/")
    if not value:
        return ""
    if "://" not in value:
        value = "http://" + value
    if value.endswith("/api"):
        value = value[:-4]
    return value


def _openai_root(url: str) -> str:
    base = _normalize_base(url)
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def _parse_models(provider_id: str, payload: Any) -> Tuple[Tuple[str, ...], str]:
    """Read a model list out of the four shapes the servers use."""
    if not isinstance(payload, dict):
        return (), "answer was not a JSON object"
    if provider_id == "comfyui":
        return (), f"answered with {len(payload)} node types"

    names: List[str] = []
    rows = payload.get("models")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                name = row.get("name") or row.get("model") or row.get("id")
            elif isinstance(row, str):
                name = row
            else:
                name = None
            if name:
                names.append(str(name))
    if not names:
        rows = payload.get("data")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row.get("id"):
                    names.append(str(row["id"]))
                elif isinstance(row, str):
                    names.append(row)
    if not names:
        return (), "the answer had no model list"
    ordered = tuple(sorted(dict.fromkeys(names)))
    return ordered, f"{len(ordered)} model{'s' if len(ordered) != 1 else ''}"


# ─────────────────────────────────────────────────────────────
# The filesystem question
# ─────────────────────────────────────────────────────────────


def scan_model_files(
    root: Path,
    *,
    suffixes: Sequence[str] = _WEIGHT_SUFFIXES,
    max_entries: int = _MAX_SCAN_ENTRIES,
    name_from_parent: bool = False,
    recursive: bool = True,
) -> Tuple[List[ModelFile], bool]:
    """Walk `root` for weight files, deduplicated by resolved path and
    `(name, size)`. Returns the files and whether the entry cap was hit.

    No file is opened: size comes from `stat`, so scanning a 100 GB folder is
    a directory walk rather than a read of every model.
    """
    found: List[ModelFile] = []
    seen_paths: set[str] = set()
    seen_pairs: set[Tuple[str, int]] = set()
    visited = 0
    truncated = False
    lower_suffixes = tuple(s.lower() for s in suffixes)

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if not recursive:
            dirnames.clear()               # root entries only
        visited += len(dirnames)
        for filename in sorted(filenames):
            visited += 1
            if visited > max_entries:
                truncated = True
                break
            if lower_suffixes and not filename.lower().endswith(lower_suffixes):
                continue
            path = Path(dirpath) / filename
            try:
                resolved = path.resolve(strict=True)
                stat = resolved.stat()
            except (OSError, RuntimeError):
                continue                       # broken symlink, symlink loop, or a race with a download
            key = str(resolved)
            pair = (filename, int(stat.st_size))
            if key in seen_paths or pair in seen_pairs:
                continue
            seen_paths.add(key)
            seen_pairs.add(pair)
            name = f"{Path(dirpath).name}:{filename}" if name_from_parent else filename
            found.append(ModelFile(name=name, size=int(stat.st_size), path=key))
        if truncated:
            break

    found.sort(key=lambda f: f.name)
    return found, truncated


def _dedupe_files(records: Sequence[ProviderRecord]) -> List[ProviderRecord]:
    """Drop files already reported by an earlier folder, so a user folder that
    contains a copy of the LM Studio store is one entry per model, not two."""
    seen_paths: set[str] = set()
    seen_pairs: set[Tuple[str, int]] = set()
    out: List[ProviderRecord] = []
    for record in records:
        kept: List[ModelFile] = []
        dropped = 0
        for model_file in record.files:
            pair = (model_file.name, model_file.size)
            if model_file.path in seen_paths or pair in seen_pairs:
                dropped += 1
                continue
            seen_paths.add(model_file.path)
            seen_pairs.add(pair)
            kept.append(model_file)
        if dropped:
            detail = record.detail
            if detail:
                detail += " · "
            detail += f"{dropped} duplicate file{'s' if dropped != 1 else ''} skipped"
            record = replace(record, files=tuple(kept), models=tuple(f.name for f in kept), detail=detail)
        out.append(record)
    return out


# ─────────────────────────────────────────────────────────────
# The registry
# ─────────────────────────────────────────────────────────────


class ProviderRegistry:
    """The list of things to ask, and the answers for the next `ttl_s` seconds.

    >>> registry = ProviderRegistry(clock=fake_clock, opener=fake_opener)
    >>> for record in registry.probe_all():
    ...     print(record.summary)

    The constructor's injections are the whole outside world:

        clock        () -> seconds, for the TTL cache and `checked_at`
        opener       (url, timeout_s, headers) -> HttpResponse
        env          mapping used instead of os.environ
        home         folder the four default model stores hang off
        which        (program) -> path or None
        base_urls    provider id -> base URL, highest priority
        ttl_s        cache lifetime; 0 disables caching
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        opener: Optional[Callable[[str, float, Mapping[str, str]], HttpResponse]] = None,
        env: Optional[Mapping[str, str]] = None,
        home: Optional[os.PathLike[str] | str] = None,
        which: Optional[Callable[[str], Optional[str]]] = None,
        base_urls: Optional[Mapping[str, str]] = None,
        ttl_s: float = DEFAULT_TTL_S,
        max_scan_entries: int = _MAX_SCAN_ENTRIES,
    ) -> None:
        self._clock = clock
        self._opener = opener or urllib_open
        self._env: Dict[str, str] = dict(os.environ if env is None else env)
        self._home = Path(home).expanduser() if home is not None else Path.home()
        self._which = which or shutil.which
        self._ttl_s = max(0.0, float(ttl_s))
        self._max_scan_entries = max(1, int(max_scan_entries))

        self._http: Dict[str, HttpSpec] = {}
        self._fs: Dict[str, FsSpec] = {}
        self._bin: Dict[str, BinarySpec] = {}
        self._cloud: Dict[str, CloudSpec] = {}
        self._cache: Dict[str, _CacheEntry] = {}
        self._last_seen: Dict[str, float] = {}
        self._last: List[ProviderRecord] = []

        self._add_defaults()
        self._apply_environment()
        for provider_id, url in (base_urls or {}).items():
            self.register_base_url(provider_id, url, source="mapping")

    # ── configuration ────────────────────────────────────────

    def _add_defaults(self) -> None:
        for spec in HTTP_DEFAULTS:
            self._http[spec.id] = spec
        for provider_id, label, relative, mode, recursive in FS_DEFAULTS:
            self._fs[provider_id] = FsSpec(
                id=provider_id,
                label=label,
                path=self._home / relative,
                mode=mode,
                recursive=recursive,
            )
        for spec in BINARY_DEFAULTS:
            self._bin[spec.id] = spec
        for spec in CLOUD_DEFAULTS:
            self._cloud[spec.id] = spec

    def _apply_environment(self) -> None:
        ollama_host = self._env.get("OLLAMA_HOST", "").strip()
        if ollama_host:
            current = self._http["ollama"]
            self._http["ollama"] = replace(
                current,
                base_url=_normalize_base(ollama_host),
                source="env:OLLAMA_HOST",
            )
        openai_base = self._env.get("OPENAI_BASE_URL", "").strip()
        if openai_base:
            self._http["openai-compatible"] = HttpSpec(
                id="openai-compatible",
                label="OpenAI-compatible endpoint",
                base_url=_openai_root(openai_base),
                models_path="/v1/models",
                source="env:OPENAI_BASE_URL",
            )

    def register_base_url(
        self,
        provider_id: str,
        base_url: str,
        *,
        label: Optional[str] = None,
        models_path: Optional[str] = None,
        source: str = "user",
    ) -> HttpSpec:
        """Register a server the user typed in. Overrides the default URL for a
        known id (keeping its endpoint shape); unknown ids get `/v1/models`."""
        provider_id = str(provider_id).strip()
        base = _normalize_base(base_url)
        if not provider_id or not base:
            raise ValueError("a provider id and a base URL are both required")
        if provider_id in self._bin or provider_id in self._fs or provider_id in self._cloud:
            raise ValueError(f"{provider_id!r} is already used by another kind of provider")
        existing = self._http.get(provider_id)
        if models_path is None:
            models_path = existing.models_path if existing is not None else "/v1/models"
        spec = HttpSpec(
            id=provider_id,
            label=label or (existing.label if existing is not None else provider_id),
            base_url=base,
            models_path=models_path,
            source=source,
        )
        self._http[provider_id] = spec
        self._forget(f"http:{provider_id}:")
        return spec

    def register_gguf_folder(self, folder: os.PathLike[str] | str, *, label: Optional[str] = None) -> str:
        """Add a folder to search for GGUF files, recursively."""
        path = Path(folder).expanduser()
        try:
            resolved = path.resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = path.absolute()
        digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:8]
        provider_id = f"gguf:{_slug(str(resolved))[-48:]}-{digest}"
        self._fs[provider_id] = FsSpec(
            id=provider_id,
            label=label or f"GGUF folder - {resolved.name or resolved}",
            path=resolved,
            mode="gguf",
            recursive=True,
            source="user",
        )
        self._forget(f"fs:{provider_id}:")
        return provider_id

    def _forget(self, prefix: str) -> None:
        for key in [k for k in self._cache if k.startswith(prefix)]:
            del self._cache[key]

    def clear_cache(self) -> None:
        self._cache.clear()

    def provider_ids(self) -> Tuple[str, ...]:
        return (
            tuple(self._http)
            + tuple(self._fs)
            + tuple(self._bin)
            + tuple(self._cloud)
        )

    def specs(self) -> Dict[str, Tuple[Any, ...]]:
        """The configured specs, by kind - what the settings page lists before
        any probe has run."""
        return {
            Kind.HTTP: tuple(self._http.values()),
            Kind.FILESYSTEM: tuple(self._fs.values()),
            Kind.BINARY: tuple(self._bin.values()),
            Kind.CLOUD: tuple(self._cloud.values()),
        }

    # ── cache ────────────────────────────────────────────────

    def _cached(self, key: str, now: float) -> Optional[ProviderRecord]:
        entry = self._cache.get(key)
        if entry is None:
            return None
        if self._ttl_s <= 0 or (now - entry.at) >= self._ttl_s:
            return None
        return entry.record

    def _remember(self, key: str, record: ProviderRecord, now: float) -> ProviderRecord:
        self._cache[key] = _CacheEntry(record=record, at=now)
        return record

    # ── probes ───────────────────────────────────────────────

    def _probe_http(self, spec: HttpSpec, key: str, timeout_s: float, now: float) -> ProviderRecord:
        url = spec.url
        endpoint = _safe_url(url)
        started = time.monotonic()
        record = ProviderRecord(
            id=spec.id,
            label=spec.label,
            kind=Kind.HTTP,
            status=Status.OFFLINE,
            source=spec.source,
            endpoint=endpoint,
            checked_at=now,
        )
        try:
            response = self._opener(url, timeout_s, {"Accept": "application/json"})
            latency = (time.monotonic() - started) * 1000.0
            status_code = int(getattr(response, "status", 0) or 0)
            if status_code and status_code >= 400:
                return replace(
                    record,
                    error=f"HTTP {status_code}",
                    detail=f"the server answered HTTP {status_code}",
                    last_seen=self._last_seen.get(key),
                )
            body = getattr(response, "body", b"") or b""
            if not body:
                return replace(
                    record,
                    error="empty response",
                    detail="the server answered with an empty body",
                    last_seen=self._last_seen.get(key),
                )
            try:
                payload = json.loads(body.decode("utf-8", "replace"))
            except ValueError as exc:
                return replace(
                    record,
                    error=f"invalid JSON: {_clean_error(exc)}",
                    detail="the server answered, but not with JSON",
                    last_seen=self._last_seen.get(key),
                )
            models, detail = _parse_models(spec.id, payload)
            self._last_seen[key] = now
            return replace(
                record,
                status=Status.ONLINE,
                models=models,
                detail=detail,
                latency_ms=latency,
                last_seen=now,
            )
        except Exception as exc:               # noqa: BLE001 - a probe must never escape
            log.debug("probe %s failed: %s", spec.id, type(exc).__name__)
            return replace(
                record,
                error=f"{type(exc).__name__}: {_clean_error(exc)}",
                detail="no answer from the server",
                last_seen=self._last_seen.get(key),
            )

    def _probe_fs(self, spec: FsSpec, key: str, now: float) -> ProviderRecord:
        root = spec.path
        record = ProviderRecord(
            id=spec.id,
            label=spec.label,
            kind=Kind.FILESYSTEM,
            status=Status.OFFLINE,
            source=spec.source,
            endpoint=str(root),
            checked_at=now,
        )
        try:
            is_dir = root.is_dir()
        except (OSError, RuntimeError):
            is_dir = False
        if not is_dir:
            return replace(
                record,
                error="missing folder",
                detail=f"{root} does not exist",
                last_seen=self._last_seen.get(key),
            )

        base = root
        suffixes: Sequence[str] = _WEIGHT_SUFFIXES
        name_from_parent = False
        recursive = spec.recursive
        if spec.mode == "ollama":
            base = root / "manifests"
            suffixes = ()
            name_from_parent = True
            recursive = True                        # manifests live in nested registry folders
            try:
                manifests_exist = base.is_dir()
            except (OSError, RuntimeError):
                manifests_exist = False
            if not manifests_exist:
                self._last_seen[key] = now
                return replace(
                    record,
                    status=Status.ONLINE,
                    detail=f"{root} exists but has no manifests/ yet",
                    last_seen=now,
                )
        elif spec.mode == "gguf":
            suffixes = _GGUF_SUFFIXES

        try:
            files, truncated = scan_model_files(
                base,
                suffixes=suffixes,
                max_entries=self._max_scan_entries,
                name_from_parent=name_from_parent,
                recursive=recursive,
            )
        except OSError as exc:
            return replace(
                record,
                error=f"{type(exc).__name__}: {_clean_error(exc)}",
                detail=f"could not read {base}",
                last_seen=self._last_seen.get(key),
            )

        detail = f"{len(files)} model file{'s' if len(files) != 1 else ''} under {base}"
        if truncated:
            detail += f" · scan stopped after {self._max_scan_entries} entries"
        self._last_seen[key] = now
        return replace(
            record,
            status=Status.ONLINE,
            models=tuple(f.name for f in files),
            files=tuple(files),
            detail=detail,
            last_seen=now,
        )

    def _probe_binary(self, spec: BinarySpec, key: str, now: float) -> ProviderRecord:
        record = ProviderRecord(
            id=spec.id,
            label=spec.label,
            kind=Kind.BINARY,
            status=Status.OFFLINE,
            source="PATH",
            checked_at=now,
        )
        path = self._which(spec.binary)
        if path:
            self._last_seen[key] = now
            return replace(
                record,
                status=Status.ONLINE,
                endpoint=str(path),
                detail=f"{spec.binary} found on PATH",
                last_seen=now,
            )
        return replace(
            record,
            error="missing program",
            detail=f"{spec.binary} is not on PATH",
            last_seen=self._last_seen.get(key),
        )

    def _probe_cloud(self, spec: CloudSpec, now: float) -> ProviderRecord:
        # The value exists only in this local variable. It is not stored,
        # returned, or logged; the record keeps the variable's name.
        value = self._env.get(spec.env_name, "")
        present = bool(value and value.strip())
        record = ProviderRecord(
            id=spec.id,
            label=spec.label,
            kind=Kind.CLOUD,
            status=Status.CONFIGURED if present else Status.UNCONFIGURED,
            source=f"env:{spec.env_name}",
            checked_at=now,
            detail=(
                f"{spec.env_name} is set; its value is never stored or logged"
                if present
                else f"{spec.env_name} is not set"
            ),
        )
        log.debug("cloud key %s is %s", spec.env_name, "set" if present else "missing")
        return record

    # ── assembly ─────────────────────────────────────────────

    def probe_all(self, timeout_ms: int = MAX_PROBE_TIMEOUT_MS, *, force: bool = False) -> List[ProviderRecord]:
        """Ask every provider and return one record each, in a stable order.

        Uncached probes run in parallel; the call waits at most `timeout_ms`
        (capped at 800 ms) plus scheduling slack. A probe that misses the
        budget becomes an offline record with a timeout error - never a
        missing entry. That failure is cached like any other, so a dead port
        is asked once per `ttl_s`, not once per repaint; `force=True` retries.
        """
        timeout_ms = max(1, min(int(timeout_ms), MAX_PROBE_TIMEOUT_MS))
        timeout_s = timeout_ms / 1000.0
        now = float(self._clock())

        records: Dict[str, ProviderRecord] = {}
        jobs: List[Tuple[str, Callable[[], ProviderRecord]]] = []
        meta: Dict[str, Dict[str, Any]] = {}
        keys: Dict[str, str] = {}

        def schedule(provider_id: str, kind: str, label: str, source: str, endpoint: Optional[str],
                     key: str, probe: Callable[[], ProviderRecord]) -> None:
            cached = None if force else self._cached(key, now)
            if cached is not None:
                records[provider_id] = cached
                return
            keys[provider_id] = key
            meta[provider_id] = {
                "kind": kind,
                "label": label,
                "source": source,
                "endpoint": endpoint,
            }
            jobs.append((provider_id, probe))

        for spec in self._http.values():
            key = f"http:{spec.id}:{spec.url}"
            schedule(
                spec.id, Kind.HTTP, spec.label, spec.source, _safe_url(spec.url), key,
                lambda spec=spec, key=key: self._probe_http(spec, key, timeout_s, now),
            )
        for spec in self._fs.values():
            key = f"fs:{spec.id}:{spec.path}"
            schedule(
                spec.id, Kind.FILESYSTEM, spec.label, spec.source, str(spec.path), key,
                lambda spec=spec, key=key: self._probe_fs(spec, key, now),
            )
        for spec in self._bin.values():
            key = f"bin:{spec.id}:{spec.binary}"
            schedule(
                spec.id, Kind.BINARY, spec.label, "PATH", None, key,
                lambda spec=spec, key=key: self._probe_binary(spec, key, now),
            )
        for spec in self._cloud.values():
            key = f"cloud:{spec.id}:{spec.env_name}"
            schedule(
                spec.id, Kind.CLOUD, spec.label, f"env:{spec.env_name}", None, key,
                lambda spec=spec: self._probe_cloud(spec, now),
            )

        done = self._run_jobs(jobs, timeout_s)

        for provider_id, (record, error) in done.items():
            if record is None:
                info = meta[provider_id]
                record = ProviderRecord(
                    id=provider_id,
                    label=info["label"],
                    kind=info["kind"],
                    status=Status.OFFLINE,
                    source=info["source"],
                    endpoint=info["endpoint"],
                    error=f"{type(error).__name__}: {_clean_error(error)}" if error else "probe failed",
                    detail="the probe raised before it could answer",
                    checked_at=now,
                    last_seen=self._last_seen.get(keys[provider_id]),
                )
            records[provider_id] = self._remember(keys[provider_id], record, now)

        for provider_id, info in meta.items():
            if provider_id in records:
                continue
            # No result within the budget: a visible offline record, not a gap.
            timed_out = ProviderRecord(
                id=provider_id,
                label=info["label"],
                kind=info["kind"],
                status=Status.OFFLINE,
                source=info["source"],
                endpoint=info["endpoint"],
                error=f"timeout after {timeout_ms} ms",
                detail="the probe did not answer within the budget",
                checked_at=now,
                last_seen=self._last_seen.get(keys[provider_id]),
            )
            records[provider_id] = self._remember(keys[provider_id], timed_out, now)

        http_records = [records[spec.id] for spec in self._http.values()]
        fs_records = _dedupe_files([records[spec.id] for spec in self._fs.values()])
        binary_records = [records[spec.id] for spec in self._bin.values()]
        cloud_records = [records[spec.id] for spec in self._cloud.values()]

        self._last = http_records + fs_records + binary_records + cloud_records
        return list(self._last)

    @staticmethod
    def _run_jobs(
        jobs: Sequence[Tuple[str, Callable[[], ProviderRecord]]],
        timeout_s: float,
    ) -> Dict[str, Tuple[Optional[ProviderRecord], Optional[BaseException]]]:
        """Run probes in daemon threads and stop waiting at the deadline."""
        if not jobs:
            return {}
        results: "queue.Queue[Tuple[str, Optional[ProviderRecord], Optional[BaseException]]]" = queue.Queue()

        def runner(provider_id: str, probe: Callable[[], ProviderRecord]) -> None:
            try:
                results.put((provider_id, probe(), None))
            except BaseException as exc:       # noqa: BLE001 - isolate every probe
                results.put((provider_id, None, exc))

        for provider_id, probe in jobs:
            thread = threading.Thread(
                target=runner,
                args=(provider_id, probe),
                name=f"probe-{provider_id}",
                daemon=True,
            )
            thread.start()

        deadline = time.monotonic() + timeout_s + _SCHEDULING_SLACK_S
        done: Dict[str, Tuple[Optional[ProviderRecord], Optional[BaseException]]] = {}
        while len(done) < len(jobs):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                provider_id, record, error = results.get(timeout=remaining)
            except queue.Empty:
                break
            done[provider_id] = (record, error)
        return done

    # ── views ────────────────────────────────────────────────

    @property
    def last_records(self) -> Tuple[ProviderRecord, ...]:
        return tuple(self._last)

    def available_engines(self, records: Optional[Sequence[ProviderRecord]] = None) -> frozenset[str]:
        """Ids of the HTTP servers that answered, for stage validation.

        Cloud keys are deliberately not folded in: a configured key says an
        account exists, not that a local engine can serve a model.
        """
        chosen = records if records is not None else self._last
        return frozenset(r.id for r in chosen if r.kind == Kind.HTTP and r.status == Status.ONLINE)

    def to_dict(self, records: Optional[Sequence[ProviderRecord]] = None) -> Dict[str, Any]:
        chosen = records if records is not None else self._last
        return {
            "ttl_s": self._ttl_s,
            "checked_at": float(self._clock()),
            "providers": [record.to_dict() for record in chosen],
        }

    def to_json(self, records: Optional[Sequence[ProviderRecord]] = None) -> str:
        """Stable JSON for the settings page. No environment value is read
        while dumping, so a key cannot leak through this path."""
        return json.dumps(self.to_dict(records), indent=2, sort_keys=True)


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[-60:] or "folder"


def probe_all(
    timeout_ms: int = MAX_PROBE_TIMEOUT_MS,
    *,
    registry: Optional[ProviderRegistry] = None,
    **options: Any,
) -> List[ProviderRecord]:
    """Probe every provider once, without building a registry first.

    `options` are the `ProviderRegistry` injections (`clock`, `opener`, `env`,
    `home`, `which`, `base_urls`, `ttl_s`, `max_scan_entries`). Pass an
    existing `registry` to reuse its TTL cache; a new one here has an empty
    cache by design and is meant for one-off checks.
    """
    target = registry if registry is not None else ProviderRegistry(**options)
    return target.probe_all(timeout_ms)


def records_to_json(records: Sequence[ProviderRecord]) -> str:
    """Dump records that came from more than one registry."""
    return json.dumps([record.to_dict() for record in records], indent=2, sort_keys=True)
