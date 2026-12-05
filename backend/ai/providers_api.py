"""HTTP endpoints for the model layer: providers, models, stages and the bench.

A self-contained `APIRouter` - `api.py` is not touched; whoever mounts the app
does `app.include_router(providers_api.router)` and gets seven calls over six paths:

    GET  /api/ai/providers          every provider as a record, offline included
    POST /api/ai/providers/rescan   the same, after asking every port again
    GET  /api/ai/models             the registry, capabilities, and the memory fit
    GET  /api/ai/stages             the saved assignment and the reason for each stage
    PUT  /api/ai/stages             validate, then save to cache/ai/stages.json
    POST /api/ai/bench              run one BenchSpec through the wired runner
    GET  /api/ai/bench              the stored results, summarized

Two rules hold everywhere in this file:

1. **Nothing in the environment is ever echoed.** A cloud key reaches this
   layer as `providers.ProviderRecord.source`, which is the *variable name*
   (`env:OPENAI_API_KEY`), never its value. `_scrub()` then walks every payload
   before it leaves and replaces any string equal to - or containing - a
   secret-looking environment value with `[redacted]`, so a future field that
   accidentally copies one cannot ship it either.

2. **Everything expensive is injected.** Six module-level hooks (and a
   `reset()`) stand in for the outside world, so tests bind fakes and
   production wires the real thing:

       set_registry(ProviderRegistry)   the probe cache (else a real one)
       set_models(mapping)              the model catalogue (else MODELS)
       set_machine_snapshot(mapping)    VRAM/RAM (else machine.profile())
       set_bench_runner(callable)       who actually runs a benchmark
       set_bench_store(path_or_store)   where results are appended
       set_stages_path(path)            where the assignment is saved
       reset()                          back to production defaults

   The provider probe never blocks this file: `providers.probe_all` caps itself
   at 800 ms and answers "offline" for whatever missed the budget.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel, Field

from . import bench, machine, model_registry, providers, stages

log = logging.getLogger("videostudio.ai.providers_api")

ROOT = Path(__file__).resolve().parents[2]
STAGES_PATH = ROOT / "cache" / "ai" / "stages.json"
BENCH_PATH = ROOT / "cache" / "ai" / "bench.jsonl"
REDACTED = "[redacted]"

router = APIRouter(tags=["ai-models"])

# Environment names that hold a credential. Only their values are scrubbed;
# PATH or HOME are not secrets and scrubbing them would mangle file paths.
_SECRET_HINTS: Tuple[str, ...] = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "PASSWD")
_MIN_SECRET_LEN = 6

# ─────────────────────────────────────────────────────────────
# The injected outside world
# ─────────────────────────────────────────────────────────────

_registry: Optional[providers.ProviderRegistry] = None
_catalogue: Optional[Mapping[str, model_registry.ModelEntry]] = None
_snapshot: Optional[Callable[[], Mapping[str, Any]]] = None
_runner: Optional[bench.Runner] = None
_store = bench.BenchStore(BENCH_PATH)
_stages_path: Path = STAGES_PATH


def set_registry(registry: Optional[providers.ProviderRegistry]) -> None:
    """Use `registry` for every probe; None goes back to the real machine."""
    global _registry
    if registry is not None and not isinstance(registry, providers.ProviderRegistry):
        raise TypeError("set_registry expects a ProviderRegistry")
    _registry = registry


def provider_registry() -> providers.ProviderRegistry:
    """The registry this router asks. The default one reads the real machine."""
    global _registry
    if _registry is None:
        _registry = providers.ProviderRegistry()
    return _registry


def set_models(catalogue: Optional[Mapping[str, model_registry.ModelEntry]]) -> None:
    """Use this model catalogue instead of `model_registry.MODELS`."""
    global _catalogue
    if catalogue is not None and not isinstance(catalogue, Mapping):
        raise TypeError("set_models expects a mapping of id -> ModelEntry")
    _catalogue = catalogue


def models() -> Mapping[str, model_registry.ModelEntry]:
    return model_registry.MODELS if _catalogue is None else _catalogue


def set_machine_snapshot(snapshot: Optional[Mapping[str, Any] | Callable[[], Mapping[str, Any]]]) -> None:
    """Pin the VRAM/RAM figures the fit is computed against.

    A mapping is held, a callable is asked on every request (what production
    wants, since free VRAM moves whenever a model loads), and None falls back
    to `machine.profile()`.
    """
    global _snapshot
    if snapshot is not None and not isinstance(snapshot, Mapping) and not callable(snapshot):
        raise TypeError("set_machine_snapshot expects a mapping, a callable, or None")
    _snapshot = None if snapshot is None else (snapshot if callable(snapshot) else (lambda: dict(snapshot)))


def machine_snapshot() -> Mapping[str, Any]:
    if _snapshot is None:
        return machine.profile()
    return _snapshot()


def set_bench_runner(runner: Optional[bench.Runner]) -> None:
    """Wire the runtime that runs one benchmark; None disables POST /api/ai/bench.

    This is the seam the task asks for: tests inject a lambda, production
    injects the real chat runtime's "run this prompt on this model" callable.
    """
    global _runner
    if runner is not None and not callable(runner):
        raise TypeError("set_bench_runner expects a callable or None")
    _runner = runner


def bench_runner() -> Optional[bench.Runner]:
    return _runner


def set_bench_store(store: os.PathLike[str] | str | bench.BenchStore | None) -> None:
    """Point the results file at `store` (a path or a BenchStore)."""
    global _store
    if store is None:
        _store = bench.BenchStore(BENCH_PATH)
    elif isinstance(store, bench.BenchStore):
        _store = store
    else:
        _store = bench.BenchStore(store)


def bench_store() -> bench.BenchStore:
    return _store


def set_stages_path(path: os.PathLike[str] | str | None) -> None:
    global _stages_path
    if path is None:
        _stages_path = STAGES_PATH
        return
    if not str(path):
        raise ValueError("a stages path cannot be empty")
    _stages_path = Path(path)


def stages_path() -> Path:
    return _stages_path


def reset() -> None:
    """Put every hook back to production's defaults; tests call this around a run."""
    global _registry, _catalogue, _snapshot, _runner
    _registry = None
    _catalogue = None
    _snapshot = None
    _runner = None
    set_bench_store(None)
    set_stages_path(None)


# ─────────────────────────────────────────────────────────────
# Secret hygiene
# ─────────────────────────────────────────────────────────────


def _secret_values(env: Optional[Mapping[str, str]] = None) -> List[str]:
    """The values of credential-like variables. They are read, never returned."""
    source = os.environ if env is None else env
    values: List[str] = []
    for name, value in source.items():
        text = str(value or "")
        if len(text) < _MIN_SECRET_LEN:
            continue
        if any(hint in str(name).upper() for hint in _SECRET_HINTS):
            values.append(text)
    # Longest first, so a key that contains another one is replaced whole.
    return sorted(set(values), key=len, reverse=True)


def _scrub(payload: Any, *, env: Optional[Mapping[str, str]] = None) -> Any:
    """JSON-safe copy with secret values removed and non-finite floats nulled.

    A value that would make the response invalid JSON (`nan`, `inf`) becomes
    None: an invented number is worse than a missing one, here as everywhere.
    """
    secrets = _secret_values(env)
    return _scrub_value(payload, secrets)


def _scrub_value(value: Any, secrets: Sequence[str]) -> Any:
    if isinstance(value, str):
        text = value
        for secret in secrets:
            if secret in text:
                text = text.replace(secret, REDACTED)
        return text
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, Mapping):
        return {str(key): _scrub_value(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_scrub_value(item, secrets) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, int):
        return value
    if hasattr(value, "to_dict"):
        return _scrub_value(value.to_dict(), secrets)
    return str(value)


# ─────────────────────────────────────────────────────────────
# Providers
# ─────────────────────────────────────────────────────────────

_STATUS_ORDER: Tuple[str, ...] = (providers.Status.ONLINE, providers.Status.CONFIGURED,
                                  providers.Status.OFFLINE, providers.Status.UNCONFIGURED)


def _providers_payload(
    registry: providers.ProviderRegistry,
    records: Sequence[providers.ProviderRecord],
    *,
    forced: bool = False,
) -> Dict[str, Any]:
    """Every record, offline ones included, plus the counts the page shows."""
    payload = registry.to_dict(records)
    counts = {status: 0 for status in _STATUS_ORDER}
    for record in records:
        counts[record.status] = counts.get(record.status, 0) + 1
    payload["forced"] = forced
    payload["counts"] = {"total": len(records), **counts}
    # Cloud keys are listed by the variable that holds them, nothing else.
    payload["cloud_keys"] = [
        {"id": record.id, "label": record.label, "source": record.source, "configured": record.configured}
        for record in records
        if record.kind == providers.Kind.CLOUD
    ]
    return payload


@router.get("/api/ai/model-layer/providers")
def list_providers() -> Dict[str, Any]:
    """The provider records. A dead port is an `offline` record, never a gap."""
    registry = provider_registry()
    return _scrub(_providers_payload(registry, registry.probe_all()))


@router.post("/api/ai/model-layer/providers/rescan")
def rescan_providers() -> Dict[str, Any]:
    """Ignore the cache and ask every provider again."""
    registry = provider_registry()
    return _scrub(_providers_payload(registry, registry.probe_all(force=True), forced=True))


# ─────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────


def _machine_view(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    """The snapshot with every key present, so the arithmetic cannot KeyError."""
    return {
        "gpu_name": str(snapshot.get("gpu_name") or "") or "unknown",
        "vram_total_mb": int(snapshot.get("vram_total_mb") or 0),
        "vram_free_mb": int(snapshot.get("vram_free_mb") or 0),
        "ram_total_mb": int(snapshot.get("ram_total_mb") or 0),
        "ram_free_mb": int(snapshot.get("ram_free_mb") or 0),
        "cpu_threads": int(snapshot.get("cpu_threads") or 0),
        "disk_free_gb": float(snapshot.get("disk_free_gb") or 0.0),
    }


def _available_memory(view: Mapping[str, Any]) -> Tuple[int, str]:
    """Free VRAM plus 85% of free RAM, in bytes, with the working shown.

    The 85% is `machine.fit`'s own tolerance (the operating system needs the
    rest), so the number printed here and the placement it produces agree.
    """
    vram = int(view["vram_free_mb"])
    ram = int(view["ram_free_mb"])
    megabytes = int(vram + ram * 0.85)          # whole MB first: the line below adds up
    available = megabytes * 1024 * 1024
    arithmetic = (
        f"{vram} MB free VRAM + 85% of {ram} MB free RAM = {megabytes} MB "
        f"= {available} bytes"
    )
    return available, arithmetic


def _memory_fit(entry: model_registry.ModelEntry, available_bytes: int) -> Dict[str, Any]:
    """The smallest quantization of *this* model that fits, and the arithmetic.

    `model_registry.smallest_quant_that_fits` answers for the reference 35B
    table; every entry here is asked with its own parameter count, using the
    same rule and printing the same working.
    """
    for spec in model_registry.QUANTS:                  # ordered smallest first
        estimate = model_registry.estimate_memory(spec.name, total_params=entry.facts.total_params)
        if estimate.total_bytes <= available_bytes:
            return {
                "fits": True,
                "quant": spec.name,
                "total_bytes": estimate.total_bytes,
                "arithmetic": (
                    f"{spec.name}: {estimate.weights_bytes} bytes of weights + "
                    f"{estimate.overhead_bytes} bytes overhead = {estimate.total_bytes} bytes "
                    f"<= {available_bytes} bytes available"
                ),
            }
    smallest = model_registry.QUANTS[0].name
    estimate = model_registry.estimate_memory(smallest, total_params=entry.facts.total_params)
    return {
        "fits": False,
        "quant": None,
        "total_bytes": None,
        "arithmetic": (
            f"nothing fits: the smallest quantization, {smallest}, needs {estimate.total_bytes} "
            f"bytes but only {available_bytes} bytes are available "
            f"({estimate.total_bytes - available_bytes} bytes short)"
        ),
    }


def _model_payload(entry: model_registry.ModelEntry, available_bytes: int, view: Mapping[str, Any]) -> Dict[str, Any]:
    capability = entry.capability()
    estimate = model_registry.estimate_memory(
        entry.default_quantization, total_params=entry.facts.total_params
    )
    return {
        "id": entry.id,
        "display_name": entry.display_name,
        "aliases": list(entry.aliases),
        "providers": list(entry.providers()),
        "default_quantization": entry.default_quantization,
        "facts": entry.facts.to_dict(),
        "wiring": {name: row.to_dict() for name, row in entry.wiring.items()},
        # The record as numbers, and the same record as sentences with
        # "unknown" wherever a value is genuinely not known.
        "capabilities": capability.to_dict(),
        "capability_text": capability.render_unknown(),
        "memory": estimate.to_dict(),
        "fit": _memory_fit(entry, available_bytes),
        "placement": machine.fit(estimate.total_bytes / 1_000_000_000, prof=dict(view)),
    }


def _models_payload() -> Dict[str, Any]:
    view = _machine_view(machine_snapshot())
    available, arithmetic = _available_memory(view)
    entries = [models()[key] for key in sorted(models())]
    return {
        "machine": view,
        "available": {
            "bytes": available,
            "human": model_registry.human_bytes(available),
            "arithmetic": arithmetic,
        },
        "count": len(entries),
        "models": [_model_payload(entry, available, view) for entry in entries],
    }


@router.get("/api/ai/model-layer/models")
def list_models() -> Dict[str, Any]:
    """The catalogue, each model's capabilities, and what fits on this machine."""
    return _scrub(_models_payload())


# ─────────────────────────────────────────────────────────────
# Stages
# ─────────────────────────────────────────────────────────────


def _read_assignment() -> Tuple[stages.Assignment, Optional[str], bool]:
    """(the saved assignment, an error sentence or None, whether the file exists)."""
    path = stages_path()
    try:
        if not path.is_file():
            return stages.Assignment({}), None, False
        return stages.Assignment.from_json(path.read_text(encoding="utf-8")), None, True
    except (OSError, stages.AssignmentError) as exc:
        return stages.Assignment({}), f"{path.name} could not be read: {exc}", True


def _write_assignment(path: Path, assignment: stages.Assignment) -> None:
    """Save through a temporary sibling, so a crash cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(assignment.to_json() + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _check_chains(
    assignment: stages.Assignment,
    *,
    known: frozenset[str],
    up: frozenset[str],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """(errors, warnings) for one assignment.

    Three separate questions, because they need three different answers:
    is the model in the catalogue (`unknown_model`), does this machine have any
    provider that serves it (`unknown_provider`, refused), and is that provider
    answering right now (`provider_offline`, saved anyway - a stopped server is
    not a reason to throw away a chain the user built).
    """
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    entries = models()
    for stage in stages.STAGES:
        for model_id in assignment.chain(stage):
            entry = model_registry.resolve_in(model_id, entries)
            if entry is None:
                errors.append({
                    "stage": stage,
                    "model": model_id,
                    "code": "unknown_model",
                    "message": f"{stage}: {model_id!r} is not in the model registry",
                })
                continue
            offered = list(entry.providers())
            usable = [name for name in offered if name.strip().lower() in known]
            if not usable:
                errors.append({
                    "stage": stage,
                    "model": model_id,
                    "code": "unknown_provider",
                    "message": (
                        f"{stage}: {entry.display_name} needs one of "
                        f"{', '.join(offered) or 'no provider'}, but no such provider is "
                        f"configured here (known: {', '.join(sorted(known)) or 'none'})"
                    ),
                })
                continue
            if up and not any(name.strip().lower() in up for name in usable):
                warnings.append({
                    "stage": stage,
                    "model": model_id,
                    "code": "provider_offline",
                    "message": (
                        f"{stage}: {entry.display_name} is saved, but "
                        f"{', '.join(usable)} is not answering right now"
                    ),
                })
    return errors, warnings


def _assignment_from_body(body: Any) -> stages.Assignment:
    """Read a PUT body as an assignment, with a 422 for every way it can be wrong."""
    if not isinstance(body, dict):
        raise HTTPException(422, detail="an assignment is a JSON object of stage -> model ids")
    try:
        return stages.Assignment.from_json(json.dumps(body))
    except stages.AssignmentError as exc:
        raise HTTPException(422, detail=str(exc)) from None


def _stages_payload(
    assignment: stages.Assignment,
    *,
    saved: bool,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    registry = provider_registry()
    up = registry.available_engines()
    probed = bool(registry.last_records)
    errors, warnings = _check_chains(assignment, known=frozenset(registry.provider_ids()), up=up)
    return {
        "path": str(stages_path()),
        "saved": saved,
        # Whether anything has been probed yet: the explanations are written
        # against the last probe, so the page knows to ask /providers first.
        "probed": probed,
        "available": sorted(up),
        "assignment": assignment.to_dict(),
        "explanations": stages.explain_all(assignment, up, models=models()),
        "errors": errors,
        "warnings": warnings,
        "error": error,
    }


@router.get("/api/ai/model-layer/stages")
def get_stages() -> Dict[str, Any]:
    """The saved assignment and one sentence per stage explaining the choice."""
    assignment, error, saved = _read_assignment()
    return _scrub(_stages_payload(assignment, saved=saved, error=error))


@router.put("/api/ai/model-layer/stages")
def put_stages(body: Any = Body(...)) -> Dict[str, Any]:
    """Validate an assignment and save it to cache/ai/stages.json.

    A PUT body may be `{"version": 1, "stages": {...}}` or the bare
    `{stage: [model ids]}`. Unknown stages, unknown models and models no
    provider here can serve are refused with a 422 naming the stage.
    """
    assignment = _assignment_from_body(body)
    known = frozenset(provider_registry().provider_ids())
    errors, _ = _check_chains(assignment, known=known, up=frozenset())
    if errors:
        raise HTTPException(
            422,
            detail={
                "message": "; ".join(str(error["message"]) for error in errors),
                "errors": errors,
            },
        )
    path = stages_path()
    try:
        _write_assignment(path, assignment)
    except OSError as exc:
        raise HTTPException(500, detail=f"{path} could not be written: {exc}") from None
    log.info("stages saved to %s", path)
    return _scrub(_stages_payload(assignment, saved=True))


# ─────────────────────────────────────────────────────────────
# Bench
# ─────────────────────────────────────────────────────────────


class BenchParamsBody(BaseModel):
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: Optional[int] = 0


class BenchRequestBody(BaseModel):
    """A BenchSpec plus the two fields a human adds afterwards."""

    clip: str
    prompt: str
    model_id: str
    provider: str
    params: Optional[BenchParamsBody] = Field(default=None)
    sample_fps: float = 1.0
    thumbs: Optional[str] = None
    note: str = ""


def _bench_summary(store: bench.BenchStore) -> Optional[Dict[str, Any]]:
    """The summary of what is stored, or None when the file cannot be read."""
    try:
        return bench.summarize(store.load())
    except bench.BenchStoreError:
        return None


@router.post("/api/ai/model-layer/bench")
def post_bench(body: BenchRequestBody) -> Dict[str, Any]:
    """Run one spec through the injected runner and append the result.

    A runner that raises is *recorded* (with its error and no latency) rather
    than turned into a 500: a failed run is a measurement too. A runner that
    answers with nonsense gets a 422, because that is a wiring bug.
    """
    runner = bench_runner()
    if runner is None:
        raise HTTPException(
            503,
            detail=(
                "no bench runner is wired: call providers_api.set_bench_runner() with the "
                "runtime's runner before asking for a benchmark"
            ),
        )
    if body.thumbs is not None and body.thumbs not in bench.THUMBS:
        raise HTTPException(422, detail=f"thumbs must be 'up', 'down' or null, got {body.thumbs!r}")
    try:
        spec = bench.BenchSpec(
            clip=body.clip,
            prompt=body.prompt,
            model_id=body.model_id,
            provider=body.provider,
            params=None if body.params is None else body.params.model_dump(),
            sample_fps=body.sample_fps,
        )
    except bench.BenchError as exc:
        raise HTTPException(422, detail=str(exc)) from None

    try:
        result = bench.run_bench(spec, runner, time.time)
    except bench.InvalidRunnerOutput as exc:
        raise HTTPException(422, detail=str(exc)) from None
    # The rating and the human's note belong to the record that is stored.
    stored_result = replace(result, thumbs=body.thumbs, note=body.note or result.note)

    store = bench_store()
    try:
        stored = store.append(stored_result)
    except OSError as exc:
        raise HTTPException(500, detail=f"{store.path} could not be written: {exc}") from None
    return _scrub({
        "store": str(store.path),
        "spec_hash": stored.spec_hash,
        "spec": spec.to_dict(),
        "result": stored.to_dict(),
        "summary": _bench_summary(store),
    })


@router.get("/api/ai/model-layer/bench")
def list_bench() -> Dict[str, Any]:
    """Every stored result, sorted the way the exports sort, and the summary."""
    store = bench_store()
    try:
        results = store.load()
    except bench.BenchStoreError as exc:
        raise HTTPException(500, detail=f"the stored results could not be read: {exc}") from None
    return _scrub({
        "store": str(store.path),
        "count": len(results),
        "results": [result.to_dict() for result in bench.sorted_results(results)],
        "summary": bench.summarize(results),
    })
