"""One clip, one prompt, one set of parameters - run twice, written down.

A benchmark is only worth something if the second run is the *same* question.
So the unit here is a `BenchSpec`, and it answers with a fingerprint:

    spec = BenchSpec(clip="uploads/clip.mp4", prompt="Describe the shot.",
                     model_id="qwen4-35b-a3b", provider="ollama",
                     params=BenchParams(temperature=0.2, seed=7),
                     sample_fps=2.0)
    spec.hash                 -> "3f6c1c0e..."   (sha256 of the canonical JSON)

Two runs share a hash only when the clip path, the prompt, every sampling
parameter, the model and the provider are all equal. The hash, not a human
label, is what decides whether two numbers may sit side by side
(`comparable`), and it is what the export sorts by.

Three rules shape the module:

1. **The runner is injected, and this module never calls a model.**
   `run_bench(spec, runner, clock)` calls `runner(spec)` once and records what
   came back. Production wires the real runtime; tests pass a lambda. There is
   no HTTP, no thread pool and no sleeping in here.

2. **No number is invented.** A runner that omits `ttft_ms` produces a result
   whose `ttft_ms` is `None`, and every median in `summarize` is taken over
   non-None values only, beside the number of samples it was taken over. A
   runner that *raises* is recorded as a failed run - with `ok=False`, the
   error text, and no latency at all - because a failure is data too. A runner
   that answers with nonsense (a string where a millisecond count belongs)
   raises `InvalidRunnerOutput` instead of being stored: that is a bug in the
   wiring, not a measurement.

3. **The cost is None unless someone real said otherwise.** A provider that
   runs on this computer is not metered, so `cost_estimate` is `None` and
   `cost_reason` says why. A cloud provider is priced only from a rate the
   caller registered with `register_price()` (price lists change weekly, so
   none is baked in here) or from a cost the runner itself reported.

The store is one JSON object per line, appended - the same shape as the rest
of the studio's notebooks (`cache/agent/memory.jsonl`, `decisions.jsonl`), so a
crashed run costs at most its own line. `export_csv` and `export_json` are
deterministic: sorted by spec hash, then by `ran_at`, with `None` written as an
empty CSV field.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import providers

log = logging.getLogger("videostudio.ai.bench")

SPEC_VERSION = 1

# The two ratings a result can carry. Unrated results exist (None) but cannot
# be compared: an unrated number has not been judged yet.
THUMBS: Tuple[Optional[str], ...] = (None, "up", "down")

# Provider ids that run on this computer. Derived from `providers` so the two
# modules cannot drift apart; anything outside this set is treated as metered
# (its price still has to be registered before a cost can be printed).
LOCAL_PROVIDERS: frozenset[str] = frozenset(
    {spec.id for spec in providers.HTTP_DEFAULTS}
    | {spec.id for spec in providers.BINARY_DEFAULTS}
    | {"mlx", "hf-transformers"}
)

# USD per 1M output tokens, per provider. Empty on purpose: see `register_price`.
_PRICES: Dict[str, float] = {}
_PRICE_LOCK = threading.Lock()

Runner = Callable[["BenchSpec"], Mapping[str, Any]]


class BenchError(ValueError):
    """A spec, a result or a stored line that cannot be understood."""


class InvalidRunnerOutput(BenchError):
    """The runner answered with something this module will not record."""


class BenchStoreError(BenchError):
    """A JSONL file that cannot be read back."""


# ─────────────────────────────────────────────────────────────
# Small validators - shared by specs and by runner output
# ─────────────────────────────────────────────────────────────


def _number(name: str, value: Any) -> float:
    """A finite, non-negative number, or a message saying what was wrong."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise BenchError(f"{name} must be a finite number, got {value!r}")
    if number < 0:
        raise BenchError(f"{name} must not be negative, got {value!r}")
    return number


def _bounded(name: str, value: Any, *, low: float, high: float) -> float:
    number = _number(name, value)
    if not low <= number <= high:
        raise BenchError(f"{name} must be between {low:g} and {high:g}, got {value!r}")
    return number


def _whole(name: str, value: Any, *, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchError(f"{name} must be a whole number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number != int(number):
        raise BenchError(f"{name} must be a whole number, got {value!r}")
    whole = int(number)
    if whole < low:
        raise BenchError(f"{name} must be at least {low}, got {value!r}")
    return whole


def _text(name: str, value: Any) -> str:
    """A stripped, non-empty string."""
    if not isinstance(value, str):
        raise BenchError(f"{name} must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise BenchError(f"{name} must not be empty")
    return text


def _short(hash_value: str) -> str:
    return hash_value[:12] if hash_value else "<no hash>"


def _clean_error(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return text[:200] if text else type(exc).__name__


# ─────────────────────────────────────────────────────────────
# The question
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BenchParams:
    """The sampling settings that must stay fixed between two runs.

    Every value is normalized on the way in (`0` becomes `0.0`), so the same
    intent always hashes the same: a spec built with integers and one built
    with floats are the *same* spec.
    """

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: Optional[int] = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "temperature", _bounded("temperature", self.temperature, low=0.0, high=2.0))
        object.__setattr__(self, "top_p", _bounded("top_p", self.top_p, low=0.0, high=1.0))
        object.__setattr__(self, "max_tokens", _whole("max_tokens", self.max_tokens, low=1))
        seed = None if self.seed is None else _whole("seed", self.seed, low=0)
        object.__setattr__(self, "seed", seed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class BenchSpec:
    """What was asked: this clip, this prompt, these parameters, this model.

    `hash` is the sha256 of `canonical_json()` - sorted keys, no whitespace, no
    floats re-formatted - so it is stable across processes and machines for the
    same inputs, and two stored results can be matched to one question.

    The clip is identified by its path, not by its bytes: hashing a 4 GB video
    on every settings-page visit would cost more than the benchmark. Replacing
    the file behind the same path therefore keeps the hash - the note is worth
    knowing, and the caller still has `ran_at` to see when it ran.
    """

    clip: str
    prompt: str
    model_id: str
    provider: str
    params: BenchParams = field(default_factory=BenchParams)
    sample_fps: float = 1.0
    _digest: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        clip = os.path.normpath(_text("clip", self.clip))
        prompt = _text("prompt", self.prompt)
        model_id = _text("model_id", self.model_id)
        provider = _text("provider", self.provider)
        sample_fps = _number("sample_fps", self.sample_fps)
        if sample_fps <= 0:
            raise BenchError(f"sample_fps must be greater than zero, got {self.sample_fps!r}")

        params = self.params
        if params is None:
            params = BenchParams()
        elif isinstance(params, Mapping):
            params = BenchParams(**dict(params))
        elif not isinstance(params, BenchParams):
            raise BenchError(f"params must be BenchParams or a mapping, got {type(params).__name__}")

        object.__setattr__(self, "clip", clip)
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "sample_fps", sample_fps)
        object.__setattr__(self, "_digest", _sha256(self.canonical_json()))

    def to_dict(self) -> Dict[str, Any]:
        """The canonical payload the hash is taken over."""
        return {
            "version": SPEC_VERSION,
            "clip": self.clip,
            "prompt": self.prompt,
            "model_id": self.model_id,
            "provider": self.provider,
            "sample_fps": self.sample_fps,
            "params": self.params.to_dict(),
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    @property
    def hash(self) -> str:
        return self._digest


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────
# The answer
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BenchResult:
    """One run, exactly as it happened.

    Every metric is optional. `None` means "the runner did not report it", and
    it stays None through the store, the exports and the medians - a missing
    measurement is never filled in with a zero or an average.

    `ok` is False for a run that raised; those records keep `error` and carry no
    latency, so a failed run can never improve a median.
    """

    spec_hash: str
    model_id: str
    provider: str
    ran_at: float
    ttft_ms: Optional[float] = None
    total_ms: Optional[float] = None
    tokens_out: Optional[int] = None
    cost_estimate: Optional[float] = None
    cost_reason: str = ""
    thumbs: Optional[str] = None
    note: str = ""
    ok: bool = True
    error: Optional[str] = None
    warnings: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("spec_hash", "model_id", "provider"):
            object.__setattr__(self, name, str(getattr(self, name) or ""))
        object.__setattr__(self, "ran_at", _number("ran_at", self.ran_at))
        for name in ("ttft_ms", "total_ms", "cost_estimate"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None else _number(name, value))
        if self.tokens_out is not None:
            object.__setattr__(self, "tokens_out", _whole("tokens_out", self.tokens_out, low=0))
        if self.thumbs not in THUMBS:
            raise BenchError(f"thumbs must be one of None, 'up', 'down', got {self.thumbs!r}")
        object.__setattr__(self, "cost_reason", str(self.cost_reason or ""))
        object.__setattr__(self, "note", str(self.note or ""))
        object.__setattr__(self, "ok", bool(self.ok))
        object.__setattr__(self, "error", None if self.error is None else str(self.error))
        warnings = self.warnings or ()
        if isinstance(warnings, str):
            warnings = (warnings,)
        object.__setattr__(self, "warnings", tuple(str(w) for w in warnings))

    @property
    def rated(self) -> bool:
        return self.thumbs is not None

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe, with every field present so a reader needs no defaults."""
        return {
            "spec_hash": self.spec_hash,
            "model_id": self.model_id,
            "provider": self.provider,
            "ran_at": self.ran_at,
            "ttft_ms": self.ttft_ms,
            "total_ms": self.total_ms,
            "tokens_out": self.tokens_out,
            "cost_estimate": self.cost_estimate,
            "cost_reason": self.cost_reason,
            "thumbs": self.thumbs,
            "note": self.note,
            "ok": self.ok,
            "error": self.error,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BenchResult":
        """Read one stored line back; unknown keys are ignored, missing ones
        are errors only when they are the identity of the record."""
        if not isinstance(payload, Mapping):
            raise BenchStoreError(f"a bench result is a JSON object, not {type(payload).__name__}")
        missing = [name for name in ("spec_hash", "model_id", "provider", "ran_at") if name not in payload]
        if missing:
            raise BenchStoreError(f"the record has no {', '.join(missing)}")
        warnings = payload.get("warnings") or ()
        if isinstance(warnings, str):
            warnings = (warnings,)
        return cls(
            spec_hash=payload["spec_hash"],
            model_id=payload["model_id"],
            provider=payload["provider"],
            ran_at=payload["ran_at"],
            ttft_ms=payload.get("ttft_ms"),
            total_ms=payload.get("total_ms"),
            tokens_out=payload.get("tokens_out"),
            cost_estimate=payload.get("cost_estimate"),
            cost_reason=payload.get("cost_reason") or "",
            thumbs=payload.get("thumbs"),
            note=payload.get("note") or "",
            ok=payload.get("ok", True),
            error=payload.get("error"),
            warnings=tuple(warnings),
        )

    def with_thumb(self, thumb: Optional[str], note: Optional[str] = None) -> "BenchResult":
        """The same run, rated. `replace` re-validates the rating."""
        return replace(self, thumbs=thumb, note=self.note if note is None else note)


# ─────────────────────────────────────────────────────────────
# Does a cost exist at all?
# ─────────────────────────────────────────────────────────────


def register_price(provider: str, usd_per_mtok_out: float) -> None:
    """Record what one provider charges per 1M output tokens.

    Nothing is preloaded: published rates differ per model, per region and per
    month, and a stale constant would silently invent money. Until a rate is
    registered here, a cloud run's `cost_estimate` is None with a reason.
    """
    name = _text("provider", provider)
    value = _number("usd_per_mtok_out", usd_per_mtok_out)
    with _PRICE_LOCK:
        _PRICES[name.strip().lower()] = value


def clear_prices() -> None:
    with _PRICE_LOCK:
        _PRICES.clear()


def prices() -> Dict[str, float]:
    with _PRICE_LOCK:
        return dict(_PRICES)


def is_local(provider: str) -> bool:
    """Whether this provider id names an engine on this computer."""
    return str(provider or "").strip().lower() in LOCAL_PROVIDERS


def cost_for(
    provider: str,
    tokens_out: Optional[int],
    *,
    reported: Optional[float] = None,
    rates: Optional[Mapping[str, float]] = None,
) -> Tuple[Optional[float], str]:
    """(estimate in USD or None, the sentence saying why).

    A cost the runner reported wins (it may know the billed amount); then a
    local provider is explicitly unmetered; then a registered rate is applied.
    Every path that cannot produce a number says so in words.
    """
    name = str(provider or "").strip().lower()
    if reported is not None:
        return _number("reported cost", reported), "reported by the runner, not estimated here"
    if not name:
        return None, "no provider was recorded, so there is nothing to price"
    if is_local(name):
        return None, f"{name} runs on this computer, so a run has no metered cost"
    if tokens_out is None:
        return None, f"the runner reported no token count for {name}, so no cost can be estimated"
    table = prices() if rates is None else dict(rates)
    rate = table.get(name)
    if rate is None:
        return None, (
            f"no price is registered for {name}; register_price() records one from its "
            "current price list"
        )
    cost = tokens_out / 1_000_000 * float(rate)
    return cost, f"{tokens_out} tokens out * ${float(rate):g} per 1M tokens = ${cost:.6f}"


# ─────────────────────────────────────────────────────────────
# Running
# ─────────────────────────────────────────────────────────────

_NUMBER_FIELDS: Tuple[str, ...] = ("ttft_ms", "total_ms", "tokens_out", "cost_estimate")


def _read_metric(payload: Mapping[str, Any], name: str) -> Any:
    """Read one optional metric; a bad type is the runner's bug, not a zero."""
    value = payload.get(name)
    if value is None:
        return None
    try:
        return _whole(name, value, low=0) if name == "tokens_out" else _number(name, value)
    except BenchError as exc:
        raise InvalidRunnerOutput(f"the runner's answer is not usable: {exc}") from None


def run_bench(spec: BenchSpec, runner: Runner, clock: Callable[[], float]) -> BenchResult:
    """Call `runner(spec)` once and record what it answered.

    The clock is injected, so `ran_at` is the caller's time, not this module's.
    An exception from the runner becomes a failed record; a wrongly typed value
    raises `InvalidRunnerOutput`, because that is a wiring bug and storing it
    would put a lie in the file.
    """
    if not isinstance(spec, BenchSpec):
        raise TypeError("run_bench expects a BenchSpec")
    if not callable(runner):
        raise TypeError("a bench runner must be callable")
    ran_at = float(clock())

    try:
        payload = runner(spec)
    except Exception as exc:                       # noqa: BLE001 - a failed run is data
        log.debug("bench run failed: %s", type(exc).__name__)
        return BenchResult(
            spec_hash=spec.hash,
            model_id=spec.model_id,
            provider=spec.provider,
            ran_at=ran_at,
            ok=False,
            error=f"{type(exc).__name__}: {_clean_error(exc)}",
            cost_estimate=None,
            cost_reason="the run failed, so there is no usage to price",
            warnings=("the run failed, so no latency or token count was recorded",),
        )

    if not isinstance(payload, Mapping):
        raise InvalidRunnerOutput(
            f"the runner must return a mapping, got {type(payload).__name__}"
        )

    metrics = {name: _read_metric(payload, name) for name in _NUMBER_FIELDS}
    note = payload.get("note") or ""
    if not isinstance(note, str):
        raise InvalidRunnerOutput(f"note must be a string, got {type(note).__name__}")

    warnings: List[str] = []
    ttft, total = metrics["ttft_ms"], metrics["total_ms"]
    if ttft is not None and total is not None and ttft > total:
        warnings.append(
            f"the reported first token ({ttft:g} ms) came after the run finished ({total:g} ms)"
        )

    tokens = metrics["tokens_out"]
    cost, reason = cost_for(spec.provider, tokens, reported=metrics["cost_estimate"])
    return BenchResult(
        spec_hash=spec.hash,
        model_id=spec.model_id,
        provider=spec.provider,
        ran_at=ran_at,
        ttft_ms=ttft,
        total_ms=total,
        tokens_out=tokens,
        cost_estimate=cost,
        cost_reason=reason,
        note=note,
        ok=True,
        warnings=tuple(warnings),
    )


# ─────────────────────────────────────────────────────────────
# Are two runs comparable?
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Comparability:
    """Whether two results may be read side by side, and why not.

    `if comparability:` is the intended way to ask; `reason` is written for a
    human, so a refused pair says which rule stopped it.
    """

    comparable: bool
    reason: str

    def __bool__(self) -> bool:
        return self.comparable

    def to_dict(self) -> Dict[str, Any]:
        return {"comparable": self.comparable, "reason": self.reason}


def comparable(left: BenchResult, right: BenchResult) -> Comparability:
    """Same spec hash, and both runs rated - nothing else counts.

    An unrated run has not been judged, so ranking it would be guessing; a
    different hash means the clip, the prompt or the parameters moved, so the
    difference between the two numbers is not (only) the model.
    """
    if left.spec_hash != right.spec_hash:
        return Comparability(
            False,
            (
                f"different specs ({_short(left.spec_hash)} vs {_short(right.spec_hash)}): "
                "the clip, prompt, parameters or model changed, so the numbers answer "
                "different questions"
            ),
        )
    unrated = [name for name, result in (("left", left), ("right", right)) if not result.rated]
    if unrated:
        missing = "neither run is rated yet" if len(unrated) == 2 else f"the {unrated[0]} run is not rated yet"
        return Comparability(False, f"both runs must be rated up or down first, but {missing}")
    return Comparability(
        True,
        f"same spec ({_short(left.spec_hash)}) and both runs rated {left.thumbs}/{right.thumbs}",
    )


# ─────────────────────────────────────────────────────────────
# The file
# ─────────────────────────────────────────────────────────────


class BenchStore:
    """Append-only JSONL of results at a path the caller chooses.

    Appending is one `write` of one line under a lock, so a crash costs the
    line being written and never the file. `set_thumb` is the one operation
    that rewrites: it replaces the file through a temporary sibling, because a
    rating is a change to an existing record and two half-written files would
    be worse than a missing rating.
    """

    def __init__(self, path: os.PathLike[str] | str) -> None:
        if not str(path):
            raise BenchStoreError("a bench store needs a file path")
        self._path = Path(path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def __repr__(self) -> str:
        return f"BenchStore({str(self._path)!r})"

    def append(self, result: BenchResult) -> BenchResult:
        """Add one line. Returns the result so callers can chain."""
        if not isinstance(result, BenchResult):
            raise TypeError("append expects a BenchResult")
        line = json.dumps(result.to_dict(), sort_keys=True, ensure_ascii=False)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        return result

    def load(self) -> List[BenchResult]:
        """Every stored result, in the order it was written.

        A malformed line is an error naming its number: silently dropping it
        would make a missing run look like a run that never happened.
        """
        with self._lock:
            return self._read()

    def _read(self) -> List[BenchResult]:
        """The reader itself, without the lock: callers already hold it."""
        if not self._path.exists():
            return []
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise BenchStoreError(f"{self._path} could not be read: {_clean_error(exc)}") from None
        results: List[BenchResult] = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except ValueError as exc:
                raise BenchStoreError(f"{self._path}: line {number} is not JSON: {exc}") from None
            try:
                results.append(BenchResult.from_dict(payload))
            except BenchError as exc:
                raise BenchStoreError(f"{self._path}: line {number}: {exc}") from None
        return results

    def set_thumb(self, spec_hash: str, ran_at: float, thumb: Optional[str], note: Optional[str] = None) -> BenchResult:
        """Rate the stored run for `(spec_hash, ran_at)` and rewrite the file."""
        if thumb not in THUMBS:
            raise BenchError(f"thumbs must be one of None, 'up', 'down', got {thumb!r}")
        wanted = float(ran_at)
        with self._lock:
            results = self._read()
            for index, result in enumerate(results):
                if result.spec_hash == spec_hash and result.ran_at == wanted:
                    updated = result.with_thumb(thumb, note)
                    results[index] = updated
                    self._rewrite(results)
                    return updated
        raise BenchStoreError(f"no stored run for {_short(spec_hash)} at {ran_at!r}")

    def _rewrite(self, results: Sequence[BenchResult]) -> None:
        temporary = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "w", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps(result.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self._path)

    # ── exports and summary ──

    def export_csv(self, results: Optional[Iterable[BenchResult]] = None) -> str:
        return export_csv(self.load() if results is None else results)

    def export_json(self, results: Optional[Iterable[BenchResult]] = None) -> str:
        return export_json(self.load() if results is None else results)

    def summary(self, results: Optional[Iterable[BenchResult]] = None) -> Dict[str, Any]:
        return summarize(self.load() if results is None else results)


def sorted_results(results: Iterable[BenchResult]) -> List[BenchResult]:
    """Spec hash, then time, then model - one order for every export."""
    return sorted(
        results,
        key=lambda r: (r.spec_hash, r.ran_at, r.model_id, r.provider, r.note),
    )


# ─────────────────────────────────────────────────────────────
# Exports
# ─────────────────────────────────────────────────────────────

CSV_COLUMNS: Tuple[str, ...] = (
    "spec_hash", "ran_at", "model_id", "provider", "ttft_ms", "total_ms", "tokens_out",
    "cost_estimate", "cost_reason", "thumbs", "note", "ok", "error", "warnings",
)


def _csv_value(value: Any) -> str:
    """`None` is an empty field; a bool is a small word; a float keeps every
    digit Python printed, so a CSV row and a JSON record never disagree."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value)
    return str(value)


def export_csv(results: Iterable[BenchResult]) -> str:
    """The results as CSV, sorted, with a newline after every row."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for result in sorted_results(results):
        row = result.to_dict()
        writer.writerow([_csv_value(row.get(column)) for column in CSV_COLUMNS])
    return buffer.getvalue()


def export_json(results: Iterable[BenchResult]) -> str:
    """The results as an indented JSON array, sorted, keys sorted too."""
    payload = [result.to_dict() for result in sorted_results(results)]
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# ─────────────────────────────────────────────────────────────
# The summary
# ─────────────────────────────────────────────────────────────

_METRICS: Tuple[str, ...] = ("ttft_ms", "total_ms", "tokens_out", "cost_estimate")


def _median(values: Sequence[float]) -> Optional[float]:
    ordered = sorted(values)
    count = len(ordered)
    if not count:
        return None
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _stats(values: Iterable[Optional[Any]]) -> Dict[str, Any]:
    """A median over the values that exist, next to how many there were."""
    present = [value for value in values if value is not None]
    return {"samples": len(present), "median": _median(present)}


def summarize(results: Iterable[BenchResult]) -> Dict[str, Any]:
    """Counts and medians, over non-None values only, with sample counts.

    A missing measurement reduces `samples`; it never moves the median, and a
    metric nobody reported comes back as `{"samples": 0, "median": None}` rather
    than a zero that would look like a very fast run.
    """
    items = list(results)
    thumbs = {"up": 0, "down": 0, "unrated": 0}
    rated_by_spec: Dict[str, int] = {}
    for result in items:
        if result.thumbs is None:
            thumbs["unrated"] += 1
        else:
            thumbs[result.thumbs] += 1
            rated_by_spec[result.spec_hash] = rated_by_spec.get(result.spec_hash, 0) + 1
    # Unordered pairs of rated runs that answer the same question.
    comparable_pairs = sum(count * (count - 1) // 2 for count in rated_by_spec.values())
    summary: Dict[str, Any] = {
        "count": len(items),
        "ok": sum(1 for result in items if result.ok),
        "failed": sum(1 for result in items if not result.ok),
        "thumbs": thumbs,
        "specs": len({result.spec_hash for result in items}),
        "comparable_pairs": comparable_pairs,
    }
    for metric in _METRICS:
        summary[metric] = _stats(getattr(result, metric) for result in items)
    return summary
