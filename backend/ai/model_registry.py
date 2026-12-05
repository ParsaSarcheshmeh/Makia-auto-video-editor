"""One model, written down: Qwen4-35B-A3B, what it can do and what it costs.

This module is a *catalogue of facts*, not a router. Every number below has a
source or an arithmetic rule beside it, because the editing features have to
decide things like "can this model read the scene frames?" and "does the 4-bit
file fit in 16 GB?" without guessing:

    QWEN4.facts.total_params          35e9 (about 35B)
    QWEN4.facts.active_params         3.8e9, the 8 routed + 1 shared experts
    QWEN4.facts.context_length        1_048_576 tokens
    estimate_memory("Q4_K_M")         35e9 * 0.5 bytes + 2 GiB overhead

The memory table is arithmetic, shown in `MemoryEstimate.formula`, so the
settings page can print the working and not just a number. `smallest_quant_that_fits`
answers the follow-up question (which quantization fits the free memory)
against the same table.

A capability whose value is not known stays `None`. `CapabilityRecord.render_unknown()`
turns that into the word "unknown" for the UI; it never invents a quantization,
a context length or a speed class. For the same reason `nearest_alternative`
returns an explicit `Suggestion` - with the reason, and `requires_confirmation`
set - instead of quietly loading a different model when the requested one is
missing.

Aliases cover the three names the same model travels under: the app id
(`qwen4-35b-a3b`), the Hugging Face repo (`Qwen/Qwen4-35B-A3B` and the `-FP8`
checkpoint), and the Ollama tag family (`qwen4:35b-a3b`, `-fp8`, `-q4_K_M`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

# ─────────────────────────────────────────────────────────────
# The model's published facts
# ─────────────────────────────────────────────────────────────

TOTAL_PARAMS = 35_000_000_000          # ~35B, exactly 35e9 for the arithmetic
ACTIVE_PARAMS = 3_800_000_000          # ~3.8B active per token
EXPERTS_TOTAL = 256
EXPERTS_ROUTED = 8
EXPERTS_SHARED = 1
CONTEXT_LENGTH = 1_048_576
LICENSE = "Apache-2.0"
UPSTREAM = "Qwen/Qwen4-35B-A3B"

# KV cache + runtime + the bits around the weights. A flat figure is honest
# here: the real KV size depends on batch and context, which this layer is not
# told, so it is stated as an overhead rather than pretended to be exact.
OVERHEAD_BYTES = 2 * 1024 ** 3


@dataclass(frozen=True)
class QuantSpec:
    """A quantization level and the bytes per parameter it costs."""

    name: str
    bits_per_param: int
    aliases: Tuple[str, ...]
    note: str

    @property
    def bytes_per_param(self) -> float:
        return self.bits_per_param / 8


QUANTS: Tuple[QuantSpec, ...] = (
    QuantSpec(
        "Q4_K_M",
        4,
        ("q4_k_m", "q4-k-m", "q4", "4-bit", "4bit"),
        "Unsloth/llama.cpp 4-bit K-quant: the usual local choice.",
    ),
    QuantSpec(
        "FP8",
        8,
        ("fp8", "w8a8", "8-bit", "8bit"),
        "8-bit float checkpoint, the format the FP8 repository ships.",
    ),
    QuantSpec(
        "BF16",
        16,
        ("bf16", "bfloat16", "16-bit", "16bit"),
        "Full bfloat16 weights, the reference precision.",
    ),
)

QUANT_INDEX: Dict[str, QuantSpec] = {
    key.lower(): spec
    for spec in QUANTS
    for key in (spec.name, *spec.aliases)
}


def quant_spec(name: str) -> QuantSpec:
    """Look a quantization up by canonical name or any alias."""
    try:
        return QUANT_INDEX[str(name).strip().lower()]
    except KeyError:
        known = ", ".join(spec.name for spec in QUANTS)
        raise ValueError(f"unknown quantization {name!r}; known: {known}") from None


def _param_label(total_params: int) -> str:
    """`35e9` for the Qwen entry, `2e9` for a smaller one, without floats."""
    if total_params >= 1_000_000_000:
        value = total_params / 1_000_000_000
        return f"{value:g}e9"
    value = total_params / 1_000_000
    return f"{value:g}e6"


def _gb(n: int) -> str:
    return f"{n / 1_000_000_000:.2f}"


def _gib(n: int) -> str:
    return f"{n / (1024 ** 3):.2f}"


def human_bytes(n: Optional[int]) -> str:
    """A compact size for the UI; `unknown` stays unknown."""
    if n is None:
        return "unknown"
    for unit, size in (("GiB", 1024 ** 3), ("MiB", 1024 ** 2), ("KiB", 1024)):
        if n >= size:
            return f"{n / size:.2f} {unit}"
    return f"{n} B"


@dataclass(frozen=True)
class MemoryEstimate:
    """Weights plus overhead, with the arithmetic that produced it.

    `.total_bytes` is what has to be available; `.weights_bytes` is only the
    quantized parameters. The formula is a string on purpose: the UI shows the
    working instead of a mysterious number.
    """

    quant: str
    bits_per_param: int
    weights_bytes: int
    overhead_bytes: int
    total_bytes: int
    human: str
    formula: str

    @property
    def bytes(self) -> int:
        return self.total_bytes

    @property
    def gib(self) -> float:
        return self.total_bytes / (1024 ** 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "quant": self.quant,
            "bits_per_param": self.bits_per_param,
            "weights_bytes": self.weights_bytes,
            "overhead_bytes": self.overhead_bytes,
            "total_bytes": self.total_bytes,
            "human": self.human,
            "formula": self.formula,
        }


def estimate_memory(
    quant: str = "Q4_K_M",
    *,
    total_params: int = TOTAL_PARAMS,
    overhead_bytes: int = OVERHEAD_BYTES,
) -> MemoryEstimate:
    """Estimate weights + overhead for one quantization.

    The arithmetic is integer-exact for 4-bit, FP8 and BF16:

        4-bit   35e9 * 0.5 bytes = 17_500_000_000 bytes
        FP8     35e9 * 1.0 bytes = 35_000_000_000 bytes
        BF16    35e9 * 2.0 bytes = 70_000_000_000 bytes
    """
    spec = quant_spec(quant)
    params = int(total_params)
    overhead = int(overhead_bytes)
    weights = params * spec.bits_per_param // 8
    total = weights + overhead
    formula = (
        f"{_param_label(params)} params * {spec.bytes_per_param:g} bytes/param "
        f"({spec.name}) = {weights} bytes; + {overhead} bytes overhead = {total} bytes"
    )
    human = f"{_gb(weights)} GB weights + {_gib(overhead)} GiB overhead = {_gb(total)} GB"
    return MemoryEstimate(
        quant=spec.name,
        bits_per_param=spec.bits_per_param,
        weights_bytes=weights,
        overhead_bytes=overhead,
        total_bytes=total,
        human=human,
        formula=formula,
    )


MEMORY: Dict[str, MemoryEstimate] = {spec.name: estimate_memory(spec.name) for spec in QUANTS}


@dataclass(frozen=True)
class QuantFit:
    """The answer to "what is the smallest quantization that fits?".

    `quant` is None when nothing fits; `arithmetic` always carries the working
    that led to the answer.
    """

    quant: Optional[str]
    total_bytes: Optional[int]
    arithmetic: str

    @property
    def fits(self) -> bool:
        return self.quant is not None

    def __bool__(self) -> bool:                     # `if fit:` reads naturally
        return self.fits

    def __iter__(self):
        """`name, arithmetic = smallest_quant_that_fits(...)` also works."""
        yield self.quant
        yield self.arithmetic

    def to_dict(self) -> Dict[str, Any]:
        return {
            "quant": self.quant,
            "total_bytes": self.total_bytes,
            "arithmetic": self.arithmetic,
        }


def smallest_quant_that_fits(available_bytes: int) -> QuantFit:
    """The most-compressed quantization whose total fits `available_bytes`.

    Boundaries are inclusive: exactly the needed total fits. Below the 4-bit
    total nothing fits and the answer is an explicit `QuantFit(None, ...)`
    with the missing byte count, never a best guess.
    """
    available = int(available_bytes)
    for spec in QUANTS:                    # QUANTS is ordered smallest first
        estimate = MEMORY[spec.name]
        if estimate.total_bytes <= available:
            return QuantFit(
                quant=spec.name,
                total_bytes=estimate.total_bytes,
                arithmetic=(
                    f"{spec.name}: {estimate.weights_bytes} bytes of weights + "
                    f"{estimate.overhead_bytes} bytes overhead = {estimate.total_bytes} bytes "
                    f"<= {available} bytes available"
                ),
            )
    smallest = MEMORY[QUANTS[0].name]
    return QuantFit(
        quant=None,
        total_bytes=None,
        arithmetic=(
            f"nothing fits: the smallest quantization, {QUANTS[0].name}, needs "
            f"{smallest.total_bytes} bytes but only {available} bytes are available "
            f"({smallest.total_bytes - available} bytes short)"
        ),
    )


def largest_quant_that_fits(available_bytes: int) -> QuantFit:
    """The highest-precision quantization whose total fits `available_bytes`.

    The other half of the question: with 40 GB free, FP8 fits and BF16 does
    not, while `smallest_quant_that_fits` still answers Q4_K_M because it is
    the smallest one that fits. Boundaries are inclusive.
    """
    available = int(available_bytes)
    for spec in reversed(QUANTS):          # largest first
        estimate = MEMORY[spec.name]
        if estimate.total_bytes <= available:
            return QuantFit(
                quant=spec.name,
                total_bytes=estimate.total_bytes,
                arithmetic=(
                    f"{spec.name}: {estimate.weights_bytes} bytes of weights + "
                    f"{estimate.overhead_bytes} bytes overhead = {estimate.total_bytes} bytes "
                    f"<= {available} bytes available"
                ),
            )
    smallest = MEMORY[QUANTS[0].name]
    return QuantFit(
        quant=None,
        total_bytes=None,
        arithmetic=(
            f"nothing fits: even {QUANTS[0].name} needs {smallest.total_bytes} bytes, "
            f"but only {available} bytes are available"
        ),
    )


# ─────────────────────────────────────────────────────────────
# Capabilities
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CapabilityRecord:
    """What one model can do. An unknown field is None, never a guess.

    `modality` is an immutable tuple of input modality names; `to_dict()` and
    `render_unknown()` render it as the list the UI expects.

    `vram_estimate_bytes` and `ram_estimate_bytes` are the same total here:
    the weights have to live somewhere, and how the runtime splits them
    between VRAM and RAM is its decision, not this record's.
    """

    modality: Optional[Tuple[str, ...]] = None
    context_length: Optional[int] = None
    quantization: Optional[str] = None
    vram_estimate_bytes: Optional[int] = None
    ram_estimate_bytes: Optional[int] = None
    supports_tools: Optional[bool] = None
    supports_reasoning: Optional[bool] = None
    speed_class: Optional[str] = None
    source: Optional[str] = None

    def render_unknown(self) -> Dict[str, str]:
        """Human strings for every field, with "unknown" where the value is None."""
        def yes_no(value: Optional[bool]) -> str:
            return "unknown" if value is None else ("yes" if value else "no")

        def size(value: Optional[int]) -> str:
            return "unknown" if value is None else f"{human_bytes(value)} ({value:,} bytes)"

        return {
            "modality": ", ".join(self.modality) if self.modality else "unknown",
            "context_length": "unknown" if self.context_length is None else f"{self.context_length:,} tokens",
            "quantization": self.quantization or "unknown",
            "vram_estimate_bytes": size(self.vram_estimate_bytes),
            "ram_estimate_bytes": size(self.ram_estimate_bytes),
            "supports_tools": yes_no(self.supports_tools),
            "supports_reasoning": yes_no(self.supports_reasoning),
            "speed_class": self.speed_class or "unknown",
            "source": self.source or "unknown",
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": list(self.modality) if self.modality is not None else None,
            "context_length": self.context_length,
            "quantization": self.quantization,
            "vram_estimate_bytes": self.vram_estimate_bytes,
            "ram_estimate_bytes": self.ram_estimate_bytes,
            "supports_tools": self.supports_tools,
            "supports_reasoning": self.supports_reasoning,
            "speed_class": self.speed_class,
            "source": self.source,
        }


# ─────────────────────────────────────────────────────────────
# Model entries
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelFacts:
    """Published facts about a model. Optional fields are None when unknown."""

    total_params: int
    active_params: Optional[int] = None
    experts_total: Optional[int] = None
    experts_routed: Optional[int] = None
    experts_shared: Optional[int] = None
    input_modalities: Tuple[str, ...] = ()
    output_modalities: Tuple[str, ...] = ()
    context_length: Optional[int] = None
    license: Optional[str] = None
    reasoning: Optional[bool] = None
    tool_calling: Optional[bool] = None
    speed_class: Optional[str] = None
    architecture: Optional[str] = None
    upstream: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_params": self.total_params,
            "active_params": self.active_params,
            "experts_total": self.experts_total,
            "experts_routed": self.experts_routed,
            "experts_shared": self.experts_shared,
            "input_modalities": list(self.input_modalities),
            "output_modalities": list(self.output_modalities),
            "context_length": self.context_length,
            "license": self.license,
            "reasoning": self.reasoning,
            "tool_calling": self.tool_calling,
            "speed_class": self.speed_class,
            "architecture": self.architecture,
            "upstream": self.upstream,
        }


@dataclass(frozen=True)
class ProviderWiring:
    """Whether a runtime can serve the model, and the honest caveat."""

    provider: str
    supports: bool
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return {"provider": self.provider, "supports": self.supports, "note": self.note}


@dataclass(frozen=True)
class ModelEntry:
    """A model plus its aliases, wiring and capability record."""

    id: str
    display_name: str
    facts: ModelFacts
    wiring: Mapping[str, ProviderWiring]
    aliases: Tuple[str, ...] = ()
    default_quantization: str = "Q4_K_M"

    def supports_provider(self, provider: str) -> bool:
        wanted = _norm(provider)
        return any(_norm(name) == wanted and row.supports for name, row in self.wiring.items())

    def providers(self) -> Tuple[str, ...]:
        return tuple(name for name, row in self.wiring.items() if row.supports)

    def capability(self, quantization: Optional[str] = None, *, source: Optional[str] = None) -> CapabilityRecord:
        """A capability record for this model at one quantization."""
        spec = quant_spec(quantization or self.default_quantization)
        estimate = estimate_memory(spec.name, total_params=self.facts.total_params)
        modality = tuple(self.facts.input_modalities) or None
        origin = self.facts.upstream or self.display_name
        return CapabilityRecord(
            modality=modality,
            context_length=self.facts.context_length,
            quantization=spec.name,
            vram_estimate_bytes=estimate.total_bytes,
            ram_estimate_bytes=estimate.total_bytes,
            supports_tools=self.facts.tool_calling,
            supports_reasoning=self.facts.reasoning,
            speed_class=self.facts.speed_class,
            source=source or f"{origin} model card; memory: {estimate.formula}",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "aliases": list(self.aliases),
            "facts": self.facts.to_dict(),
            "wiring": {name: row.to_dict() for name, row in self.wiring.items()},
            "default_quantization": self.default_quantization,
            "capabilities": self.capability().to_dict(),
        }


def _norm(text: Any) -> str:
    return " ".join(str(text).strip().split()).lower()


# ─────────────────────────────────────────────────────────────
# Qwen4-35B-A3B
# ─────────────────────────────────────────────────────────────

MODEL_WIRING: Dict[str, ProviderWiring] = {
    "vllm": ProviderWiring(
        "vllm",
        True,
        "Serves the FP8 and BF16 checkpoints behind /v1/chat/completions; expert "
        "parallelism splits the 256 experts across GPUs and the multimodal "
        "processor handles image and video parts.",
    ),
    "sglang": ProviderWiring(
        "sglang",
        True,
        "Serves FP8 or BF16 with radix prefix caching, which pays off when scene "
        "frames and a long transcript are reused between stages.",
    ),
    "ollama": ProviderWiring(
        "ollama",
        True,
        "Use the qwen4:35b-a3b tag family (-fp8, -q4_K_M). Ollama keeps the whole "
        "model resident, so when VRAM is short it offloads experts to system RAM "
        "and throughput drops.",
    ),
    "llama.cpp": ProviderWiring(
        "llama.cpp",
        True,
        "GGUF only: a Q4_K_M build plus the matching mmproj projector for image "
        "and video frames; experts can stay in system RAM (--n-cpu-moe), which is "
        "what makes 35B usable on a small GPU.",
    ),
    "mlx": ProviderWiring(
        "mlx",
        True,
        "Apple silicon only: needs an MLX-converted 4-bit or BF16 checkpoint; MLX "
        "has no FP8 weight format, so the FP8 repository is not an MLX build.",
    ),
    "hf-transformers": ProviderWiring(
        "hf-transformers",
        True,
        "The reference path: full BF16 weights (~70 GB before activations) need a "
        "large GPU or CPU offload, so it is for verification rather than editing.",
    ),
    "openai-compatible": ProviderWiring(
        "openai-compatible",
        True,
        "Any server that speaks /v1/chat/completions and accepts image/video "
        "content parts; the served model id is whatever that server exposes.",
    ),
}

QWEN4_ALIASES: Tuple[str, ...] = (
    "qwen4-35b-a3b",
    "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen4-35B-A3B-FP8",
    "qwen4:35b-a3b",
    "qwen4:35b-a3b-fp8",
    "qwen4:35b-a3b-q4_K_M",
)

QWEN4 = ModelEntry(
    id="qwen4-35b-a3b",
    display_name="Qwen4 35B-A3B",
    facts=ModelFacts(
        total_params=TOTAL_PARAMS,
        active_params=ACTIVE_PARAMS,
        experts_total=EXPERTS_TOTAL,
        experts_routed=EXPERTS_ROUTED,
        experts_shared=EXPERTS_SHARED,
        input_modalities=("text", "image", "video"),
        output_modalities=("text",),
        context_length=CONTEXT_LENGTH,
        license=LICENSE,
        reasoning=True,
        tool_calling=True,
        speed_class="balanced",
        architecture="sparse MoE: 256 experts (8 routed + 1 shared), 3.8B active of 35B",
        upstream=UPSTREAM,
    ),
    wiring=MODEL_WIRING,
    aliases=QWEN4_ALIASES,
    default_quantization="Q4_K_M",
)

MODELS: Dict[str, ModelEntry] = {QWEN4.id: QWEN4}

# The alias that names a specific checkpoint also names its precision; the
# generic aliases leave the choice to the entry's default.
_ALIAS_QUANT: Dict[str, str] = {
    _norm("Qwen/Qwen4-35B-A3B-FP8"): "FP8",
    _norm("qwen4:35b-a3b-fp8"): "FP8",
    _norm("qwen4:35b-a3b-q4_K_M"): "Q4_K_M",
}


def register_model(entry: ModelEntry) -> ModelEntry:
    """Add a model to the registry (used by tests and future entries)."""
    if not entry.id:
        raise ValueError("a model entry needs an id")
    MODELS[entry.id] = entry
    return entry


def resolve_in(name: str, entries: Mapping[str, ModelEntry]) -> Optional[ModelEntry]:
    """Resolve a name against a specific mapping, without touching the global one."""
    if not isinstance(name, str):
        return None
    key = _norm(name)
    if not key:
        return None
    for entry in entries.values():
        if key == _norm(entry.id):
            return entry
        if any(key == _norm(alias) for alias in entry.aliases):
            return entry
    return None


def resolve(name: str) -> Optional[ModelEntry]:
    """The model for an app id, HF repo or Ollama tag; None when unknown."""
    return resolve_in(name, MODELS)


def quantization_for(name: str) -> Optional[str]:
    """The quantization an alias names (FP8, Q4_K_M), or None when it does not
    name one. Never inferred from a model's identity."""
    return _ALIAS_QUANT.get(_norm(name))


# ─────────────────────────────────────────────────────────────
# Suggestions, never silent substitutions
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Suggestion:
    """An explicit answer to "the requested model is not usable; now what?".

    `alternative` is only filled when a different registered model covers the
    requested modalities and context; `requires_confirmation` is then True and
    `reason` says what changes. Nothing here is applied automatically.
    """

    requested: str
    model: Optional[ModelEntry]
    provider: Optional[str]
    alternative: Optional[ModelEntry]
    alternative_provider: Optional[str]
    reason: str
    requires_confirmation: bool

    @property
    def is_substitution(self) -> bool:
        return self.alternative is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested": self.requested,
            "model": self.model.id if self.model else None,
            "provider": self.provider,
            "alternative": self.alternative.id if self.alternative else None,
            "alternative_provider": self.alternative_provider,
            "reason": self.reason,
            "requires_confirmation": self.requires_confirmation,
        }


def _usable_providers(entry: ModelEntry, available: frozenset[str]) -> List[str]:
    return sorted(
        name for name, row in entry.wiring.items()
        if row.supports and _norm(name) in available
    )


def _covers(candidate: ModelEntry, requested: ModelEntry) -> bool:
    """Whether `candidate` matches every *declared* need of `requested`."""
    want, have = requested.facts, candidate.facts
    if not set(want.input_modalities).issubset(set(have.input_modalities)):
        return False
    if not set(want.output_modalities).issubset(set(have.output_modalities)):
        return False
    if want.context_length is not None and (have.context_length or 0) < want.context_length:
        return False
    if want.tool_calling and have.tool_calling is not True:
        return False
    if want.reasoning and have.reasoning is not True:
        return False
    return True


def nearest_alternative(
    name: str,
    available_providers: Iterable[str],
    *,
    models: Optional[Mapping[str, ModelEntry]] = None,
) -> Suggestion:
    """Explain why a model cannot run here, and name a substitute only if one
    genuinely covers its needs - explicitly, with `requires_confirmation`."""
    entries = MODELS if models is None else models
    if isinstance(available_providers, str):
        available_providers = [available_providers]
    available = frozenset(_norm(p) for p in available_providers if _norm(p))
    available_text = ", ".join(sorted(available)) if available else "none"
    entry = resolve_in(name, entries)

    if entry is None:
        known = ", ".join(sorted(entries))
        return Suggestion(
            requested=name,
            model=None,
            provider=None,
            alternative=None,
            alternative_provider=None,
            reason=(
                f"{name!r} is not in the model registry (known: {known}); "
                "nothing is substituted unless you ask."
            ),
            requires_confirmation=False,
        )

    usable = _usable_providers(entry, available)
    if usable:
        return Suggestion(
            requested=name,
            model=entry,
            provider=usable[0],
            alternative=None,
            alternative_provider=None,
            reason=f"{entry.display_name} is available on {', '.join(usable)}; no substitution is needed.",
            requires_confirmation=False,
        )

    needed = ", ".join(sorted(entry.providers()))
    candidates = []
    for candidate in entries.values():
        if candidate.id == entry.id:
            continue
        candidate_providers = _usable_providers(candidate, available)
        if not candidate_providers or not _covers(candidate, entry):
            continue
        candidates.append((candidate, candidate_providers[0]))
    candidates.sort(key=lambda pair: (pair[0].facts.total_params, pair[0].id))

    if candidates:
        candidate, provider = candidates[0]
        return Suggestion(
            requested=name,
            model=entry,
            provider=None,
            alternative=candidate,
            alternative_provider=provider,
            reason=(
                f"{entry.display_name} needs one of {needed}; available now: {available_text}. "
                f"{candidate.display_name} is the closest registered model that covers the same "
                f"modalities and context on {provider}, but it is a substitution "
                f"({_param_label(candidate.facts.total_params)} vs {_param_label(entry.facts.total_params)} "
                f"parameters) - ask before switching."
            ),
            requires_confirmation=True,
        )

    return Suggestion(
        requested=name,
        model=entry,
        provider=None,
        alternative=None,
        alternative_provider=None,
        reason=(
            f"{entry.display_name} needs one of {needed}; available now: {available_text}. "
            "No other registered model covers its modalities, context and capabilities, "
            "so no substitute is proposed."
        ),
        requires_confirmation=False,
    )
