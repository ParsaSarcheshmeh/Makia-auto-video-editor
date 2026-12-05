"""Which model handles which stage, with a fallback chain and a stated reason.

A stage assignment is a small, diffable document:

    script:     [qwen4-35b-a3b, qwen4:35b-a3b-fp8]
    captions:   [qwen4-35b-a3b]

Plain model ids in priority order, no provider syntax hidden in the string.
The provider comes from `model_registry`, which records what serves each model,
so validation asks two questions per entry and nothing else:

    can the registry resolve this model id?
    does at least one *available* provider support that model?

An empty list is valid and means "nothing assigned" - useful while a user is
still choosing. `explain()` returns None for those, and a sentence built from
real facts (declared input modalities, context length, speed class) otherwise.
It never says "best model": if the first entry cannot read the stage's input,
it says so, because a confident wrong reason is worse than no assignment.

`to_json` writes all seven stages, sorted, so two assignments diff cleanly and
`from_json` gives back an equal object.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import model_registry

STAGES: Tuple[str, ...] = (
    "transcription",
    "scene_understanding",
    "shot_planning",
    "script",
    "captions",
    "color_notes",
    "render_decisions",
)
_STAGE_SET = frozenset(STAGES)

SPEED_RANK: Dict[str, int] = {"fast": 0, "balanced": 1, "quality": 2}
ASSIGNMENT_VERSION = 1


class AssignmentError(ValueError):
    """A stage document that cannot be understood."""


# ─────────────────────────────────────────────────────────────
# What each stage needs
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StageNeed:
    """A stage's input and size requirements - the data `explain` reasons over.

    `context_tokens` is the working set the stage needs in one prompt, not the
    model's window: a script pass reads the transcript and the brief, a caption
    pass reads one line at a time.
    """

    stage: str
    label: str
    inputs: Tuple[str, ...]
    context_tokens: int
    speed: str
    tools: bool = False
    reasoning: bool = False


STAGE_NEEDS: Dict[str, StageNeed] = {
    "transcription": StageNeed(
        "transcription", "transcription", ("audio",), 16_384, "fast",
    ),
    "scene_understanding": StageNeed(
        "scene_understanding", "scene understanding", ("video", "image"), 32_768, "balanced",
        reasoning=True,
    ),
    "shot_planning": StageNeed(
        "shot_planning", "shot planning", ("text", "image"), 131_072, "balanced",
        tools=True, reasoning=True,
    ),
    "script": StageNeed(
        "script", "script", ("text",), 262_144, "quality", reasoning=True,
    ),
    "captions": StageNeed(
        "captions", "captions", ("text",), 16_384, "fast",
    ),
    "color_notes": StageNeed(
        "color_notes", "color notes", ("text", "image"), 65_536, "balanced",
        reasoning=True,
    ),
    "render_decisions": StageNeed(
        "render_decisions", "render decisions", ("text",), 32_768, "fast",
        tools=True,
    ),
}


def stage_need(stage: str) -> StageNeed:
    try:
        return STAGE_NEEDS[stage]
    except KeyError:
        raise AssignmentError(f"unknown stage {stage!r}; known: {', '.join(STAGES)}") from None


# ─────────────────────────────────────────────────────────────
# The document
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Assignment:
    """stage -> ordered model ids. Every stage is present after construction."""

    chains: Mapping[str, Tuple[str, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.chains, Mapping):
            raise AssignmentError("an assignment is a mapping of stage to model ids")
        unknown = [key for key in self.chains if key not in _STAGE_SET]
        if unknown:
            raise AssignmentError(
                f"unknown stage(s): {', '.join(sorted(unknown))}; known: {', '.join(STAGES)}"
            )
        normalized: Dict[str, Tuple[str, ...]] = {}
        for stage in STAGES:
            chain = self.chains.get(stage, ())
            if isinstance(chain, str):
                raise AssignmentError(f"{stage}: a chain is a list of model ids, not a single string")
            cleaned: List[str] = []
            for model in chain:
                if not isinstance(model, str) or not model.strip():
                    raise AssignmentError(f"{stage}: model ids must be non-empty strings")
                cleaned.append(model.strip())
            normalized[stage] = tuple(cleaned)
        object.__setattr__(self, "chains", normalized)

    def chain(self, stage: str) -> Tuple[str, ...]:
        if stage not in _STAGE_SET:
            raise AssignmentError(f"unknown stage {stage!r}; known: {', '.join(STAGES)}")
        return self.chains[stage]

    def with_chain(self, stage: str, models: Iterable[str]) -> "Assignment":
        if stage not in _STAGE_SET:
            raise AssignmentError(f"unknown stage {stage!r}; known: {', '.join(STAGES)}")
        chains = dict(self.chains)
        chains[stage] = models
        return Assignment(chains)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": ASSIGNMENT_VERSION,
            "stages": {stage: list(self.chains[stage]) for stage in STAGES},
        }

    def to_json(self) -> str:
        """Canonical JSON: all stages, sorted keys, two-space indent."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Assignment":
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise AssignmentError(f"not valid JSON: {exc}") from None
        if not isinstance(payload, dict):
            raise AssignmentError("an assignment must be a JSON object")
        if "stages" in payload:
            version = payload.get("version", ASSIGNMENT_VERSION)
            if version != ASSIGNMENT_VERSION:
                raise AssignmentError(f"unsupported assignment version {version!r}")
            stages = payload["stages"]
        else:
            stages = payload
        if not isinstance(stages, dict):
            raise AssignmentError("'stages' must be an object of stage -> model list")
        unknown = [key for key in stages if key not in _STAGE_SET]
        if unknown:
            raise AssignmentError(
                f"unknown stage(s): {', '.join(sorted(unknown))}; known: {', '.join(STAGES)}"
            )
        chains: Dict[str, Tuple[str, ...]] = {}
        for stage, value in stages.items():
            if not isinstance(value, (list, tuple)):
                raise AssignmentError(f"{stage}: expected a list of model ids")
            chains[stage] = tuple(value)
        return cls(chains)

    def diff(self, other: "Assignment") -> Dict[str, Dict[str, List[str]]]:
        """Only the stages that differ, before/after - ready to show or log."""
        if not isinstance(other, Assignment):
            raise TypeError("diff expects another Assignment")
        return {
            stage: {"before": list(self.chains[stage]), "after": list(other.chains[stage])}
            for stage in STAGES
            if self.chains[stage] != other.chains[stage]
        }


def _as_assignment(value: Any) -> Assignment:
    if isinstance(value, Assignment):
        return value
    if isinstance(value, Mapping):
        return Assignment(value)
    raise TypeError("expected an Assignment or a mapping of stage -> model ids")


# ─────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ChainError:
    stage: str
    model: str
    code: str                 # "unknown_model" | "provider_unavailable"
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"stage": self.stage, "model": self.model, "code": self.code, "message": self.message}


@dataclass(frozen=True)
class Validation:
    errors: Tuple[ChainError, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def codes(self) -> Tuple[str, ...]:
        return tuple(error.code for error in self.errors)

    def raise_if_invalid(self) -> None:
        if self.errors:
            raise AssignmentError("; ".join(error.message for error in self.errors))

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "errors": [error.to_dict() for error in self.errors]}


def _available_set(available: Optional[Iterable[str] | Mapping[str, Any]]) -> frozenset[str]:
    if available is None:
        return frozenset()
    if isinstance(available, str):
        return frozenset({available.strip().lower()})
    if isinstance(available, Mapping):
        return frozenset(
            str(name).strip().lower()
            for name, state in available.items()
            if _state_is_up(state)
        )
    return frozenset(str(name).strip().lower() for name in available if str(name).strip())


def _state_is_up(state: Any) -> bool:
    if isinstance(state, str):
        return state.strip().lower() in {"online", "configured", "up", "ready", "true", "1"}
    if hasattr(state, "status"):
        status = getattr(state, "status")
        return str(status).strip().lower() in {"online", "configured"}
    return bool(state)


def _usable_providers(entry: model_registry.ModelEntry, available: frozenset[str]) -> List[str]:
    return [name for name in entry.providers() if name.strip().lower() in available]


def _resolve(model_id: str, models: Optional[Mapping[str, model_registry.ModelEntry]]) -> Optional[model_registry.ModelEntry]:
    if models is None:
        return model_registry.resolve(model_id)
    return model_registry.resolve_in(model_id, models)


def validate(
    assignment: Assignment | Mapping[str, Sequence[str]],
    available: Optional[Iterable[str] | Mapping[str, Any]],
    *,
    models: Optional[Mapping[str, model_registry.ModelEntry]] = None,
) -> Validation:
    """Reject a chain with an unknown model, or one no available provider serves."""
    document = _as_assignment(assignment)
    available_set = _available_set(available)
    errors: List[ChainError] = []
    for stage in STAGES:
        for model_id in document.chains[stage]:
            entry = _resolve(model_id, models)
            if entry is None:
                errors.append(ChainError(
                    stage=stage,
                    model=model_id,
                    code="unknown_model",
                    message=f"{stage}: {model_id!r} is not in the model registry",
                ))
                continue
            if not _usable_providers(entry, available_set):
                offered = ", ".join(entry.providers()) or "no provider"
                errors.append(ChainError(
                    stage=stage,
                    model=model_id,
                    code="provider_unavailable",
                    message=(
                        f"{stage}: {entry.display_name} needs one of {offered}, "
                        f"but available providers are {', '.join(sorted(available_set)) or 'none'}"
                    ),
                ))
    return Validation(tuple(errors))


# ─────────────────────────────────────────────────────────────
# Why
# ─────────────────────────────────────────────────────────────


def explain(
    stage: str,
    assignment: Assignment | Mapping[str, Sequence[str]],
    available: Optional[Iterable[str] | Mapping[str, Any]],
    *,
    models: Optional[Mapping[str, model_registry.ModelEntry]] = None,
) -> Optional[str]:
    """One sentence saying why the first model in the chain was chosen.

    The clauses come from declared facts only: input modalities, context
    length, speed class, tool and reasoning switches. None when the stage has
    nothing assigned.
    """
    need = stage_need(stage)
    document = _as_assignment(assignment)
    chain = document.chains[stage]
    if not chain:
        return None

    model_id = chain[0]
    entry = _resolve(model_id, models)
    if entry is None:
        return (
            f"{need.label}: {model_id!r} is not in the model registry, "
            "so there is no recorded reason to pick it."
        )

    available_set = _available_set(available)
    usable = _usable_providers(entry, available_set)
    if not usable:
        offered = ", ".join(entry.providers()) or "no provider"
        return (
            f"{need.label}: {entry.display_name} is assigned, but none of the providers that "
            f"serve it ({offered}) is available, so the chain cannot run as written."
        )

    facts = entry.facts
    missing = [name for name in need.inputs if name not in facts.input_modalities]
    if missing:
        return (
            f"{need.label}: {entry.id} is assigned, but it does not read "
            f"{' or '.join(missing)}, so it cannot do this stage."
        )

    reasons: List[str] = [f"it reads {' and '.join(need.inputs)}"]
    if facts.context_length is not None:
        if facts.context_length >= need.context_tokens:
            reasons.append(
                f"its {facts.context_length:,}-token context covers the "
                f"~{need.context_tokens:,}-token need"
            )
        else:
            reasons.append(
                f"its {facts.context_length:,}-token context falls short of the "
                f"~{need.context_tokens:,}-token need"
            )

    if facts.speed_class:
        have = SPEED_RANK.get(facts.speed_class)
        want = SPEED_RANK.get(need.speed)
        if have is not None and want is not None:
            if have >= want:
                reasons.append(f"its {facts.speed_class} speed meets the {need.speed} target")
            else:
                reasons.append(
                    f"its {facts.speed_class} speed is below the {need.speed} target, "
                    "the trade-off this chain accepts"
                )

    if need.tools:
        if facts.tool_calling is True:
            reasons.append("its tool calling covers the structured output")
        else:
            reasons.append("it has no tool calling, which this stage would use")

    if need.reasoning:
        if facts.reasoning is True:
            reasons.append("its reasoning mode is available for the judgement calls")
        else:
            reasons.append("it has no reasoning mode, which this stage would use")

    reasons.append(f"it is served by {usable[0]}")
    sentence = f"{need.label}: {entry.id} - " + "; ".join(reasons) + "."

    if len(chain) > 1:
        fallbacks = ", ".join(chain[1:])
        sentence = sentence[:-1] + f"; if it is unavailable the chain falls back to {fallbacks}."
    return sentence


def explain_all(
    assignment: Assignment | Mapping[str, Sequence[str]],
    available: Optional[Iterable[str] | Mapping[str, Any]],
    *,
    models: Optional[Mapping[str, model_registry.ModelEntry]] = None,
) -> Dict[str, Optional[str]]:
    """The `explain` sentence for every stage, in stage order."""
    document = _as_assignment(assignment)
    return {
        stage: explain(stage, document, available, models=models)
        for stage in STAGES
    }


# ─────────────────────────────────────────────────────────────
# A suggestion, not a decision
# ─────────────────────────────────────────────────────────────


def suggest_assignment(
    available: Optional[Iterable[str] | Mapping[str, Any]],
    *,
    models: Optional[Mapping[str, model_registry.ModelEntry]] = None,
) -> Assignment:
    """A starting assignment built only from declared capabilities.

    A stage stays empty when no registered model declares the input it needs
    (audio, for transcription) or enough context. It is a suggestion to show
    the user, never applied on its own.
    """
    entries = (model_registry.MODELS if models is None else models).values()
    available_set = _available_set(available)
    ranked = sorted(entries, key=lambda entry: (entry.facts.total_params, entry.id))
    chains: Dict[str, Tuple[str, ...]] = {}
    for stage in STAGES:
        need = STAGE_NEEDS[stage]
        chosen: Tuple[str, ...] = ()
        for entry in ranked:
            facts = entry.facts
            if not set(need.inputs).issubset(set(facts.input_modalities)):
                continue
            if facts.context_length is None or facts.context_length < need.context_tokens:
                continue
            if need.tools and facts.tool_calling is not True:
                continue
            if need.reasoning and facts.reasoning is not True:
                continue
            if not _usable_providers(entry, available_set):
                continue
            chosen = (entry.id,)
            break
        chains[stage] = chosen
    return Assignment(chains)
