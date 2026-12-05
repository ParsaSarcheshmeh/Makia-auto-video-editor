"""Checks for ai/model_registry.py and ai/stages.py: facts, arithmetic, chains.

Everything here is pure data and arithmetic: no server, no model, no clock.
The one HTTP test lives in test_providers.py.

Run: python3 backend/test_stages.py  (or pytest backend/test_stages.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import model_registry as mr  # noqa: E402
from ai import stages  # noqa: E402


QWEN_ALIASES = [
    "qwen4-35b-a3b",
    "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen4-35B-A3B-FP8",
    "qwen4:35b-a3b",
    "qwen4:35b-a3b-fp8",
    "qwen4:35b-a3b-q4_K_M",
]


def _stub_entry(
    model_id: str,
    *,
    total_params: int = 2_000_000_000,
    context_length: int = 1_048_576,
    inputs=("text", "image", "video"),
    tools: bool = True,
    reasoning: bool = True,
    providers=("tiny-engine",),
) -> mr.ModelEntry:
    """A second model used to prove suggestions stay explicit."""
    return mr.ModelEntry(
        id=model_id,
        display_name=model_id,
        facts=mr.ModelFacts(
            total_params=total_params,
            input_modalities=tuple(inputs),
            output_modalities=("text",),
            context_length=context_length,
            reasoning=reasoning,
            tool_calling=tools,
            speed_class="fast",
            upstream=model_id,
        ),
        wiring={name: mr.ProviderWiring(name, True, "test wiring") for name in providers},
        aliases=(model_id,),
    )


# ─────────────────────────────────────────────────────────────
# Aliases and facts
# ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("alias", QWEN_ALIASES)
def test_every_qwen4_alias_resolves_to_the_same_entry(alias):
    entry = mr.resolve(alias)
    assert entry is mr.QWEN4
    assert entry.id == "qwen4-35b-a3b"


def test_alias_case_and_whitespace_do_not_matter():
    assert mr.resolve("  QWEN4-35B-A3B  ") is mr.QWEN4
    assert mr.resolve("qwen/qwen4-35b-a3b") is mr.QWEN4
    assert mr.resolve("Qwen/Qwen4-35B-A3B-FP8") is mr.QWEN4


def test_unknown_names_do_not_resolve():
    assert mr.resolve("qwen3-4b-instruct") is None
    assert mr.resolve("") is None
    assert mr.resolve(None) is None                       # type: ignore[arg-type]
    assert mr.resolve("Qwen/Qwen4-35B-A3B-AWQ") is None   # not one of the aliases


def test_alias_quantization_is_reported_not_guessed():
    assert mr.quantization_for("Qwen/Qwen4-35B-A3B-FP8") == "FP8"
    assert mr.quantization_for("qwen4:35b-a3b-fp8") == "FP8"
    assert mr.quantization_for("qwen4:35b-a3b-q4_K_M") == "Q4_K_M"
    assert mr.quantization_for("qwen4-35b-a3b") is None
    assert mr.quantization_for("something-else") is None
    entry = mr.resolve("Qwen/Qwen4-35B-A3B-FP8")
    assert entry.capability(mr.quantization_for("Qwen/Qwen4-35B-A3B-FP8")).quantization == "FP8"


def test_qwen4_facts_are_recorded_as_data():
    facts = mr.QWEN4.facts
    assert facts.total_params == 35_000_000_000
    assert facts.active_params == 3_800_000_000
    assert (facts.experts_total, facts.experts_routed, facts.experts_shared) == (256, 8, 1)
    assert facts.input_modalities == ("text", "image", "video")
    assert facts.output_modalities == ("text",)
    assert facts.context_length == 1_048_576
    assert facts.license == "Apache-2.0"
    assert facts.reasoning is True
    assert facts.tool_calling is True
    assert facts.architecture and "MoE" in facts.architecture
    assert mr.QWEN4.default_quantization == "Q4_K_M"


def test_provider_wiring_covers_the_required_engines():
    assert set(mr.QWEN4.wiring) == {
        "vllm", "sglang", "ollama", "llama.cpp", "mlx", "hf-transformers", "openai-compatible",
    }
    for provider, row in mr.QWEN4.wiring.items():
        assert isinstance(row.supports, bool), provider
        assert row.note.strip(), provider
    assert mr.QWEN4.supports_provider("vllm")
    assert mr.QWEN4.supports_provider("LLAMA.CPP")
    assert not mr.QWEN4.supports_provider("comfyui")
    assert set(mr.QWEN4.providers()) == set(mr.QWEN4.wiring)


# ─────────────────────────────────────────────────────────────
# Memory arithmetic
# ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("quant", "weights"),
    [
        ("Q4_K_M", 17_500_000_000),
        ("FP8", 35_000_000_000),
        ("BF16", 70_000_000_000),
    ],
)
def test_memory_arithmetic_is_exact(quant, weights):
    estimate = mr.estimate_memory(quant)
    assert estimate.quant == quant
    assert estimate.weights_bytes == weights
    assert estimate.total_bytes == weights + mr.OVERHEAD_BYTES
    assert estimate.bytes == estimate.total_bytes
    assert "35e9" in estimate.formula
    assert str(weights) in estimate.formula
    assert str(estimate.total_bytes) in estimate.formula
    assert estimate.human and "GB" in estimate.human


def test_memory_aliases_are_the_same_estimate():
    assert mr.estimate_memory("4-bit") == mr.estimate_memory("Q4_K_M")
    assert mr.estimate_memory("fp8") == mr.estimate_memory("FP8")
    assert mr.estimate_memory("bfloat16") == mr.estimate_memory("BF16")
    with pytest.raises(ValueError):
        mr.estimate_memory("Q2_K")


def test_smallest_quant_that_fits_boundaries():
    q4 = mr.MEMORY["Q4_K_M"]
    fp8 = mr.MEMORY["FP8"]
    bf16 = mr.MEMORY["BF16"]

    below = mr.smallest_quant_that_fits(q4.total_bytes - 1)
    assert below.quant is None and below.total_bytes is None
    assert below.fits is False and bool(below) is False
    assert "bytes short" in below.arithmetic

    assert mr.smallest_quant_that_fits(q4.total_bytes).quant == "Q4_K_M"
    assert bool(mr.smallest_quant_that_fits(q4.total_bytes)) is True
    # Q4 always fits when the larger ones do, so it stays the smallest answer.
    assert mr.smallest_quant_that_fits(fp8.total_bytes).quant == "Q4_K_M"
    assert mr.smallest_quant_that_fits(bf16.total_bytes).quant == "Q4_K_M"
    assert "Q4_K_M" in mr.smallest_quant_that_fits(q4.total_bytes).arithmetic

    name, arithmetic = mr.smallest_quant_that_fits(q4.total_bytes)
    assert name == "Q4_K_M" and "bytes" in arithmetic


def test_largest_quant_that_fits_boundaries():
    q4 = mr.MEMORY["Q4_K_M"]
    fp8 = mr.MEMORY["FP8"]
    bf16 = mr.MEMORY["BF16"]

    assert mr.largest_quant_that_fits(q4.total_bytes - 1).quant is None
    assert mr.largest_quant_that_fits(q4.total_bytes).quant == "Q4_K_M"
    assert mr.largest_quant_that_fits(fp8.total_bytes - 1).quant == "Q4_K_M"
    assert mr.largest_quant_that_fits(fp8.total_bytes).quant == "FP8"
    assert mr.largest_quant_that_fits(bf16.total_bytes - 1).quant == "FP8"
    assert mr.largest_quant_that_fits(bf16.total_bytes).quant == "BF16"
    assert mr.largest_quant_that_fits(bf16.total_bytes + 1).quant == "BF16"


# ─────────────────────────────────────────────────────────────
# Capability records
# ─────────────────────────────────────────────────────────────


def test_unknown_capability_fields_render_unknown():
    blank = mr.CapabilityRecord()
    rendered = blank.render_unknown()
    assert len(rendered) == 9
    assert set(rendered.values()) == {"unknown"}
    assert all(value is None for value in json.loads(json.dumps(blank.to_dict())).values())


def test_known_capability_record_is_filled_and_source_says_why():
    capability = mr.QWEN4.capability()
    assert capability.modality == ("text", "image", "video")
    assert capability.context_length == 1_048_576
    assert capability.quantization == "Q4_K_M"
    assert capability.vram_estimate_bytes == mr.MEMORY["Q4_K_M"].total_bytes
    assert capability.ram_estimate_bytes == mr.MEMORY["Q4_K_M"].total_bytes
    assert capability.supports_tools is True
    assert capability.supports_reasoning is True
    assert capability.speed_class == "balanced"
    assert "Qwen/Qwen4-35B-A3B model card" in capability.source
    assert "35e9" in capability.source              # the arithmetic travels with it

    rendered = capability.render_unknown()
    assert "unknown" not in rendered.values()
    assert rendered["modality"] == "text, image, video"
    assert rendered["context_length"] == "1,048,576 tokens"
    assert rendered["supports_tools"] == "yes"

    fp8 = mr.QWEN4.capability("FP8")
    assert fp8.quantization == "FP8"
    assert fp8.vram_estimate_bytes == mr.MEMORY["FP8"].total_bytes

    with pytest.raises(ValueError):
        mr.QWEN4.capability("Q2_K")


# ─────────────────────────────────────────────────────────────
# Suggestions do not substitute silently
# ─────────────────────────────────────────────────────────────


def test_available_model_needs_no_suggestion():
    suggestion = mr.nearest_alternative("qwen4-35b-a3b", {"vllm"})
    assert suggestion.model is mr.QWEN4
    assert suggestion.provider == "vllm"
    assert suggestion.alternative is None
    assert suggestion.requires_confirmation is False
    assert "no substitution" in suggestion.reason


def test_unknown_model_suggests_nothing():
    suggestion = mr.nearest_alternative("qwen5-999b", {"vllm"})
    assert suggestion.model is None
    assert suggestion.alternative is None
    assert suggestion.requires_confirmation is False
    assert "not in the model registry" in suggestion.reason


def test_missing_provider_does_not_silently_swap_in_a_model():
    models = {"qwen4-35b-a3b": mr.QWEN4, "tiny-text": _stub_entry("tiny-text", inputs=("text", "image"))}
    suggestion = mr.nearest_alternative("qwen4-35b-a3b", {"tiny-engine"}, models=models)
    assert suggestion.model is mr.QWEN4
    assert suggestion.alternative is None, "a text/image model cannot replace a video reader"
    assert suggestion.requires_confirmation is False
    assert "No other registered model covers its modalities, context and capabilities" in suggestion.reason
    assert "vllm" in suggestion.reason and "tiny-engine" in suggestion.reason


def test_a_real_substitute_is_named_and_requires_confirmation():
    models = {
        "qwen4-35b-a3b": mr.QWEN4,
        "tiny-vl": _stub_entry("tiny-vl", total_params=2_000_000_000),
    }
    suggestion = mr.nearest_alternative("qwen4-35b-a3b", {"tiny-engine"}, models=models)
    assert suggestion.alternative is models["tiny-vl"]
    assert suggestion.alternative_provider == "tiny-engine"
    assert suggestion.requires_confirmation is True
    assert suggestion.is_substitution is True
    assert "substitution" in suggestion.reason
    assert "2e9" in suggestion.reason and "35e9" in suggestion.reason
    payload = json.loads(json.dumps(suggestion.to_dict()))
    assert payload["alternative"] == "tiny-vl" and payload["requires_confirmation"] is True


# ─────────────────────────────────────────────────────────────
# Stage documents
# ─────────────────────────────────────────────────────────────


def test_all_seven_stages_have_needs():
    assert tuple(stages.STAGE_NEEDS) == stages.STAGES
    assert len(stages.STAGES) == 7
    for stage in stages.STAGES:
        need = stages.STAGE_NEEDS[stage]
        assert need.inputs and need.context_tokens > 0
        assert need.speed in stages.SPEED_RANK


def test_validation_accepts_resolvable_models_on_available_providers():
    assignment = stages.Assignment({
        "script": ["qwen4-35b-a3b"],
        "captions": ["qwen4:35b-a3b-q4_K_M"],
    })
    result = stages.validate(assignment, {"vllm"})
    assert result.ok and result.errors == ()
    assert stages.validate(assignment, {"VLLM"}).ok            # names are case-insensitive
    assert stages.validate(assignment, {"vllm": "online"}).ok
    assert stages.validate(stages.Assignment({}), {"vllm"}).ok  # empty chains are allowed


def test_validation_rejects_an_unknown_model():
    assignment = stages.Assignment({"script": ["qwen3-4b-instruct"]})
    result = stages.validate(assignment, {"vllm"})
    assert not result.ok
    assert result.codes == ("unknown_model",)
    assert result.errors[0].stage == "script"
    assert result.errors[0].model == "qwen3-4b-instruct"
    with pytest.raises(stages.AssignmentError):
        result.raise_if_invalid()


def test_validation_rejects_an_unavailable_provider():
    assignment = stages.Assignment({"scene_understanding": ["qwen4-35b-a3b"]})
    result = stages.validate(assignment, {"comfyui"})
    assert not result.ok
    assert result.codes == ("provider_unavailable",)
    assert "comfyui" in result.errors[0].message
    assert "vllm" in result.errors[0].message

    offline = stages.validate(assignment, {"vllm": "offline"})
    assert offline.codes == ("provider_unavailable",)


def test_explain_uses_real_reasons():
    assignment = stages.Assignment({
        "script": ["qwen4-35b-a3b"],
        "transcription": ["qwen4-35b-a3b"],
    })
    sentence = stages.explain("script", assignment, {"vllm"})
    assert sentence is not None
    assert sentence.endswith(".")
    assert sentence.count(".") == 1                       # one sentence
    assert "qwen4-35b-a3b" in sentence
    assert "1,048,576-token context" in sentence
    assert "~262,144-token need" in sentence
    assert "reasoning" in sentence
    assert "served by vllm" in sentence

    missing_input = stages.explain("transcription", assignment, {"vllm"})
    assert missing_input and "does not read audio" in missing_input


def test_explain_is_none_when_nothing_is_assigned():
    assignment = stages.Assignment({"script": ["qwen4-35b-a3b"]})
    assert stages.explain("captions", assignment, {"vllm"}) is None
    assert stages.explain("color_notes", assignment, {"vllm"}) is None
    assert stages.explain_all(assignment, {"vllm"})["captions"] is None


def test_explain_admits_an_unknown_model_or_a_dead_provider():
    unknown = stages.Assignment({"script": ["qwen3-4b-instruct"]})
    sentence = stages.explain("script", unknown, {"vllm"})
    assert sentence and "not in the model registry" in sentence

    dead = stages.Assignment({"script": ["qwen4-35b-a3b"]})
    sentence = stages.explain("script", dead, {"comfyui"})
    assert sentence and "none of the providers" in sentence and "cannot run" in sentence


def test_explain_mentions_the_fallback_chain():
    assignment = stages.Assignment({
        "script": ["qwen4-35b-a3b", "qwen4:35b-a3b-fp8"],
    })
    sentence = stages.explain("script", assignment, {"vllm"})
    assert sentence and "falls back to qwen4:35b-a3b-fp8" in sentence
    assert sentence.count(".") == 1


def test_explain_rejects_an_unknown_stage():
    with pytest.raises(stages.AssignmentError):
        stages.explain("color_grading", stages.Assignment({}), {"vllm"})


# ─────────────────────────────────────────────────────────────
# JSON and diffs
# ─────────────────────────────────────────────────────────────


def test_assignment_json_round_trip_is_canonical():
    assignment = stages.Assignment({
        "script": ["qwen4-35b-a3b", "qwen4:35b-a3b-fp8"],
        "captions": ["qwen4:35b-a3b-q4_K_M"],
    })
    text = assignment.to_json()
    restored = stages.Assignment.from_json(text)

    assert restored == assignment
    assert restored.to_json() == text
    payload = json.loads(text)
    assert list(payload) == ["stages", "version"]          # sort_keys
    assert payload["version"] == stages.ASSIGNMENT_VERSION
    assert list(payload["stages"]) == sorted(stages.STAGES)
    assert payload["stages"]["transcription"] == []


def test_assignment_diff_only_lists_changed_stages():
    before = stages.Assignment({"script": ["qwen4-35b-a3b"], "captions": ["qwen4-35b-a3b"]})
    after = before.with_chain("script", ["qwen4:35b-a3b-fp8"])
    diff = before.diff(after)
    assert set(diff) == {"script"}
    assert diff["script"] == {
        "before": ["qwen4-35b-a3b"],
        "after": ["qwen4:35b-a3b-fp8"],
    }
    assert before.diff(before) == {}


def test_from_json_rejects_bad_documents():
    with pytest.raises(stages.AssignmentError):
        stages.Assignment.from_json("{not json")
    with pytest.raises(stages.AssignmentError):
        stages.Assignment.from_json('{"stages": {"color_grading": ["qwen4-35b-a3b"]}}')
    with pytest.raises(stages.AssignmentError):
        stages.Assignment.from_json('{"version": 99, "stages": {}}')
    with pytest.raises(stages.AssignmentError):
        stages.Assignment.from_json('{"stages": {"script": "qwen4-35b-a3b"}}')


def test_assignment_constructor_rejects_bad_stages_or_ids():
    with pytest.raises(stages.AssignmentError):
        stages.Assignment({"color_grading": ["qwen4-35b-a3b"]})
    with pytest.raises(stages.AssignmentError):
        stages.Assignment({"script": [""]})
    with pytest.raises(stages.AssignmentError):
        stages.Assignment({"script": "qwen4-35b-a3b"})     # a chain is a list


def test_a_suggested_assignment_uses_declared_capabilities_only():
    suggestion = stages.suggest_assignment({"vllm"})
    assert suggestion.chain("script") == ("qwen4-35b-a3b",)
    assert suggestion.chain("scene_understanding") == ("qwen4-35b-a3b",)
    assert suggestion.chain("transcription") == (), "Qwen4 declares no audio input"
    assert stages.validate(suggestion, {"vllm"}).ok

    nothing = stages.suggest_assignment({"comfyui"})
    assert nothing.to_dict()["stages"] == {stage: [] for stage in stages.STAGES}


def main() -> None:
    """`python3 backend/test_stages.py` runs the same checks as pytest."""
    raise SystemExit(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    main()
