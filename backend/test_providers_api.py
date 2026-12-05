"""Checks for ai/providers_api.py: the six endpoints, the hooks, and secret hygiene.

No network and no sleeping: every probe target is a loopback-shaped registry
with an opener that refuses at once, so the counts are the same on any machine.
The model catalogue, the machine snapshot, the bench runner, the results file
and the stages file are all injected through the module's hooks.

Run: python3 backend/test_providers_api.py  (or pytest backend/test_providers_api.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import bench, model_registry, providers, providers_api, stages  # noqa: E402

# Split so the shipped-code secret scan sees no key-shaped literal; the value is unchanged.
SENTINEL = "sk-live-" + "SENTINEL-never-print-me"

SNAPSHOT = {
    "gpu_name": "NVIDIA GeForce RTX 4090",
    "vram_total_mb": 24564,
    "vram_free_mb": 8192,
    "ram_total_mb": 32768,
    "ram_free_mb": 16384,
    "cpu_threads": 16,
    "disk_free_gb": 120.0,
}


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def refuse(url: str, timeout_s: float, headers) -> providers.HttpResponse:
    """The opener every probe gets: nothing is listening, and that is instant."""
    raise OSError("connection refused")


def counting_opener(calls: list):
    def opener(url: str, timeout_s: float, headers):
        calls.append(url)
        raise OSError("connection refused")
    return opener


def make_registry(tmp_path: Path, *, env=None, ttl_s: float = 30.0, opener=None) -> providers.ProviderRegistry:
    return providers.ProviderRegistry(
        clock=lambda: 1_000.0,                       # a stopped clock: the cache never ages
        opener=opener or refuse,
        env={} if env is None else env,
        home=tmp_path / "home",                      # no model store on this machine
        which=lambda name: None,                     # and no engine on PATH
        ttl_s=ttl_s,
    )


def make_stub_model(*, providers_=("imaginary-engine",), total_params: int = 2_000_000_000):
    wiring = {
        name: model_registry.ProviderWiring(name, True, "a stub for the tests")
        for name in providers_
    }
    return model_registry.ModelEntry(
        id="mystery-model",
        display_name="Mystery Model",
        facts=model_registry.ModelFacts(total_params=total_params),   # everything else unknown
        wiring=wiring,
        aliases=("mystery",),
    )


BENCH_BODY = {
    "clip": "uploads/clip.mp4",
    "prompt": "Describe the shot in one sentence.",
    "model_id": "qwen4-35b-a3b",
    "provider": "ollama",
    "params": {"temperature": 0.2, "top_p": 0.9, "max_tokens": 256, "seed": 7},
    "sample_fps": 2.0,
}


@pytest.fixture
def client(tmp_path):
    """A TestClient over a router wired entirely to fakes."""
    providers_api.reset()
    providers_api.set_registry(make_registry(tmp_path))
    providers_api.set_models(dict(model_registry.MODELS))
    providers_api.set_machine_snapshot(SNAPSHOT)
    providers_api.set_bench_store(tmp_path / "bench.jsonl")
    providers_api.set_stages_path(tmp_path / "stages.json")
    app = FastAPI()
    app.include_router(providers_api.router)
    try:
        yield TestClient(app)
    finally:
        providers_api.reset()


def body_of(response) -> dict:
    assert response.status_code < 500, response.text
    return response.json()


# ─────────────────────────────────────────────────────────────
# GET /api/ai/model-layer/providers
# ─────────────────────────────────────────────────────────────


def test_providers_are_records_and_offline_ones_are_kept(client):
    payload = body_of(client.get("/api/ai/model-layer/providers"))
    records = {record["id"]: record for record in payload["providers"]}

    # A port that refused is still a record, and it has never been seen.
    ollama = records["ollama"]
    assert ollama["status"] == "offline"
    assert ollama["last_seen"] is None
    assert ollama["up"] is False
    assert ollama["checked_at"] == 1_000.0
    assert ollama["error"].startswith("OSError")
    assert "last seen never" in ollama["summary"]

    # A cloud key is reported by the variable's name, never its value.
    key = records["openai-key"]
    assert (key["kind"], key["status"]) == ("cloud", "unconfigured")
    assert key["source"] == "env:OPENAI_API_KEY"
    assert key["configured"] is False
    assert payload["cloud_keys"] == [
        {"id": "openai-key", "label": "OpenAI key", "source": "env:OPENAI_API_KEY", "configured": False},
        {"id": "anthropic-key", "label": "Anthropic key", "source": "env:ANTHROPIC_API_KEY", "configured": False},
        {"id": "gemini-key", "label": "Gemini key", "source": "env:GEMINI_API_KEY", "configured": False},
        {"id": "mistral-key", "label": "Mistral key", "source": "env:MISTRAL_API_KEY", "configured": False},
    ]
    assert payload["counts"]["total"] == len(records)
    assert payload["counts"]["offline"] == sum(1 for r in records.values() if r["status"] == "offline")
    assert payload["forced"] is False


def test_a_configured_cloud_key_is_reported_as_a_name(client, tmp_path):
    providers_api.set_registry(make_registry(tmp_path, env={"OPENAI_API_KEY": SENTINEL}))
    records = {r["id"]: r for r in body_of(client.get("/api/ai/model-layer/providers"))["providers"]}
    assert records["openai-key"]["status"] == "configured"
    assert records["openai-key"]["configured"] is True
    assert records["openai-key"]["source"] == "env:OPENAI_API_KEY"


def test_rescan_ignores_the_cache(client, tmp_path):
    calls: list = []
    providers_api.set_registry(make_registry(tmp_path, opener=counting_opener(calls)))

    first = body_of(client.get("/api/ai/model-layer/providers"))
    after_first = len(calls)
    assert after_first > 0                       # the HTTP ports were actually asked
    second = body_of(client.get("/api/ai/model-layer/providers"))
    assert len(calls) == after_first             # within the TTL: answered from the cache
    assert second["checked_at"] == first["checked_at"]

    forced = body_of(client.post("/api/ai/model-layer/providers/rescan"))
    assert forced["forced"] is True
    assert len(calls) > after_first              # the cache was ignored
    assert [r["id"] for r in forced["providers"]] == [r["id"] for r in first["providers"]]


# ─────────────────────────────────────────────────────────────
# GET /api/ai/model-layer/models
# ─────────────────────────────────────────────────────────────


def test_models_lists_qwen4_aliases_capabilities_and_the_fit(client):
    payload = body_of(client.get("/api/ai/model-layer/models"))
    assert payload["machine"]["gpu_name"] == SNAPSHOT["gpu_name"]

    megabytes = int(SNAPSHOT["vram_free_mb"] + SNAPSHOT["ram_free_mb"] * 0.85)
    expected_bytes = megabytes * 1024 * 1024
    assert payload["available"]["bytes"] == expected_bytes
    assert payload["available"]["arithmetic"] == (
        f"{SNAPSHOT['vram_free_mb']} MB free VRAM + 85% of {SNAPSHOT['ram_free_mb']} MB free RAM "
        f"= {megabytes} MB = {expected_bytes} bytes"
    )

    entries = {entry["id"]: entry for entry in payload["models"]}
    qwen = entries["qwen4-35b-a3b"]
    assert qwen["aliases"] == list(model_registry.QWEN4_ALIASES)
    assert "qwen4:35b-a3b-q4_K_M" in qwen["aliases"]
    assert qwen["capabilities"]["context_length"] == model_registry.CONTEXT_LENGTH
    assert qwen["capability_text"]["context_length"] == f"{model_registry.CONTEXT_LENGTH:,} tokens"
    assert qwen["memory"]["quant"] == "Q4_K_M"
    assert qwen["fit"]["fits"] is True and qwen["fit"]["quant"] == "Q4_K_M"
    assert qwen["fit"]["arithmetic"] == (
        f"Q4_K_M: {model_registry.MEMORY['Q4_K_M'].weights_bytes} bytes of weights + "
        f"{model_registry.MEMORY['Q4_K_M'].overhead_bytes} bytes overhead = "
        f"{model_registry.MEMORY['Q4_K_M'].total_bytes} bytes <= {expected_bytes} bytes available"
    )
    assert qwen["placement"] == "mixed"          # 19.6 GB does not fit in 8 GB of free VRAM
    assert "ollama" in qwen["providers"]


def test_models_renders_unknown_fields_as_the_word_unknown(client):
    stub = make_stub_model()
    providers_api.set_models({**model_registry.MODELS, stub.id: stub})
    entries = {entry["id"]: entry for entry in body_of(client.get("/api/ai/model-layer/models"))["models"]}
    mystery = entries["mystery-model"]

    assert mystery["capabilities"]["context_length"] is None
    text = mystery["capability_text"]
    assert text["context_length"] == "unknown"
    assert text["modality"] == "unknown"
    assert text["supports_tools"] == "unknown"
    assert text["supports_reasoning"] == "unknown"
    assert text["speed_class"] == "unknown"
    # 2e9 parameters at 4 bits fit comfortably in the free memory above.
    assert mystery["fit"]["fits"] is True
    assert mystery["placement"] == "gpu"


def test_models_says_nothing_fits_when_the_machine_is_empty(client):
    providers_api.set_machine_snapshot({"vram_free_mb": 0, "ram_free_mb": 0})
    payload = body_of(client.get("/api/ai/model-layer/models"))
    qwen = {entry["id"]: entry for entry in payload["models"]}["qwen4-35b-a3b"]
    assert payload["available"]["bytes"] == 0
    assert payload["available"]["human"] == "0 B"
    assert qwen["fit"]["fits"] is False and qwen["fit"]["quant"] is None
    assert qwen["fit"]["arithmetic"].startswith("nothing fits: the smallest quantization, Q4_K_M")
    assert qwen["placement"] == "no"


# ─────────────────────────────────────────────────────────────
# GET and PUT /api/ai/model-layer/stages
# ─────────────────────────────────────────────────────────────


def test_an_unsaved_assignment_is_empty_and_explained(client):
    payload = body_of(client.get("/api/ai/model-layer/stages"))
    assert payload["saved"] is False
    assert payload["probed"] is False
    assert payload["available"] == []
    assert payload["assignment"]["stages"] == {stage: [] for stage in stages.STAGES}
    assert list(payload["explanations"]) == list(stages.STAGES)
    assert all(sentence is None for sentence in payload["explanations"].values())
    assert payload["error"] is None


def test_stages_put_round_trips_then_get(client, tmp_path):
    document = {
        "version": 1,
        "stages": {
            "script": ["qwen4-35b-a3b", "qwen4:35b-a3b-q4_K_M"],
            "captions": ["qwen4:35b-a3b-fp8"],
        },
    }
    saved = body_of(client.put("/api/ai/model-layer/stages", json=document))
    assert saved["saved"] is True
    assert saved["assignment"]["stages"]["script"] == document["stages"]["script"]
    assert saved["assignment"]["stages"]["captions"] == document["stages"]["captions"]
    assert saved["assignment"]["stages"]["transcription"] == []
    assert saved["errors"] == []

    # It reached the file, and the file is the canonical document.
    on_disk = json.loads((tmp_path / "stages.json").read_text(encoding="utf-8"))
    assert on_disk == stages.Assignment.from_json(json.dumps(document)).to_dict()

    again = body_of(client.get("/api/ai/model-layer/stages"))
    assert again["assignment"] == saved["assignment"]
    assert again["saved"] is True
    # Nothing has been probed in this test, so the honest explanation is that
    # the chain cannot run *as far as we know* - and the page is told why.
    assert again["probed"] is False
    assert again["explanations"]["script"]
    assert "Qwen4 35B-A3B" in again["explanations"]["script"]
    assert "none of the providers" in again["explanations"]["script"]
    assert again["explanations"]["transcription"] is None


def test_explanations_use_the_last_probe(client, tmp_path):
    def only_ollama_answers(url: str, timeout_s: float, headers):
        if url.endswith("/api/tags"):
            body = json.dumps({"models": [{"name": "qwen4:35b-a3b"}]}).encode("utf-8")
            return providers.HttpResponse(status=200, body=body)
        raise OSError("connection refused")

    registry = make_registry(tmp_path, opener=only_ollama_answers)
    providers_api.set_registry(registry)
    registry.probe_all()                                   # the page asks /providers first

    body_of(client.put("/api/ai/model-layer/stages", json={"stages": {"script": ["qwen4-35b-a3b"]}}))
    payload = body_of(client.get("/api/ai/model-layer/stages"))
    assert payload["probed"] is True
    assert payload["available"] == ["ollama"]
    explanation = payload["explanations"]["script"]
    assert explanation.startswith("script: qwen4-35b-a3b - ")
    assert "it reads text" in explanation
    assert "it is served by ollama" in explanation
    assert payload["warnings"] == []


def test_a_stage_document_may_be_the_bare_mapping(client, tmp_path):
    saved = body_of(client.put("/api/ai/model-layer/stages", json={"script": ["qwen4-35b-a3b"]}))
    assert saved["assignment"]["stages"]["script"] == ["qwen4-35b-a3b"]
    assert json.loads((tmp_path / "stages.json").read_text(encoding="utf-8"))["stages"]["script"] == [
        "qwen4-35b-a3b"
    ]


def test_an_unknown_stage_is_refused_with_its_name(client, tmp_path):
    response = client.put("/api/ai/model-layer/stages", json={"stages": {"colour_grade": ["qwen4-35b-a3b"]}})
    assert response.status_code == 422
    message = response.json()["detail"]
    assert "colour_grade" in message
    assert "unknown stage" in message
    assert not (tmp_path / "stages.json").exists()      # nothing half-saved


def test_an_unknown_model_is_refused_with_its_name(client, tmp_path):
    response = client.put("/api/ai/model-layer/stages", json={"stages": {"script": ["qwen9-does-not-exist"]}})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "script" in detail["message"]
    assert "qwen9-does-not-exist" in detail["message"]
    assert detail["errors"][0]["code"] == "unknown_model"
    assert not (tmp_path / "stages.json").exists()


def test_a_model_no_known_provider_serves_is_refused(client, tmp_path):
    stub = make_stub_model()
    providers_api.set_models({**model_registry.MODELS, stub.id: stub})
    response = client.put("/api/ai/model-layer/stages", json={"stages": {"shot_planning": ["mystery-model"]}})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "shot_planning" in detail["message"]
    assert "imaginary-engine" in detail["message"]
    assert detail["errors"][0]["code"] == "unknown_provider"
    assert not (tmp_path / "stages.json").exists()


def test_a_malformed_document_is_a_422_not_a_crash(client):
    assert client.put("/api/ai/model-layer/stages", json=["script"]).status_code == 422
    assert client.put("/api/ai/model-layer/stages", json={"stages": {"script": "qwen4-35b-a3b"}}).status_code == 422
    assert client.put("/api/ai/model-layer/stages", json={"version": 99, "stages": {}}).status_code == 422


# ─────────────────────────────────────────────────────────────
# POST and GET /api/ai/model-layer/bench
# ─────────────────────────────────────────────────────────────


def test_bench_post_records_the_numbers_the_injected_runner_gave(client, tmp_path):
    seen = []

    def runner(spec: bench.BenchSpec):
        seen.append(spec)
        return {"ttft_ms": 210.0, "total_ms": 1450.0, "tokens_out": 320, "note": "warm cache"}

    providers_api.set_bench_runner(runner)
    payload = body_of(client.post("/api/ai/model-layer/bench", json={**BENCH_BODY, "thumbs": "up"}))
    result = payload["result"]

    # The runner really was asked, with the spec the request describes.
    assert len(seen) == 1 and isinstance(seen[0], bench.BenchSpec)
    expected_spec = bench.BenchSpec(
        clip="uploads/clip.mp4",
        prompt="Describe the shot in one sentence.",
        model_id="qwen4-35b-a3b",
        provider="ollama",
        params=bench.BenchParams(temperature=0.2, top_p=0.9, max_tokens=256, seed=7),
        sample_fps=2.0,
    )
    assert seen[0].hash == expected_spec.hash
    assert payload["spec_hash"] == expected_spec.hash
    assert payload["spec"] == expected_spec.to_dict()

    # Nothing is invented: these are the runner's numbers, unrounded.
    assert (result["ttft_ms"], result["total_ms"], result["tokens_out"]) == (210.0, 1450.0, 320)
    assert result["ok"] is True and result["thumbs"] == "up"
    assert result["note"] == "warm cache"
    assert result["cost_estimate"] is None and "runs on this computer" in result["cost_reason"]
    assert isinstance(result["ran_at"], float) and result["ran_at"] > 0
    assert payload["summary"]["ttft_ms"] == {"samples": 1, "median": 210.0}

    # It was written to the injected file, not to the project's cache.
    assert payload["store"] == str(tmp_path / "bench.jsonl")
    lines = (tmp_path / "bench.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["spec_hash"] == expected_spec.hash

    stored = body_of(client.get("/api/ai/model-layer/bench"))
    assert stored["count"] == 1
    assert stored["results"][0]["spec_hash"] == expected_spec.hash
    assert stored["summary"] == payload["summary"]


def test_bench_post_without_a_wired_runner_is_503(client):
    providers_api.set_bench_runner(None)
    response = client.post("/api/ai/model-layer/bench", json=BENCH_BODY)
    assert response.status_code == 503
    assert "set_bench_runner" in response.json()["detail"]


def test_a_runner_that_raises_is_stored_as_a_failure(client, tmp_path):
    def broken(spec):
        raise TimeoutError("the server never answered")

    providers_api.set_bench_runner(broken)
    response = client.post("/api/ai/model-layer/bench", json=BENCH_BODY)
    assert response.status_code == 200            # a failed run is still a good answer
    payload = response.json()
    result = payload["result"]
    assert result["ok"] is False
    assert result["error"] == "TimeoutError: the server never answered"
    # No latency, no token count, no cost - and no 500.
    assert result["ttft_ms"] is None and result["total_ms"] is None and result["tokens_out"] is None
    assert result["cost_estimate"] is None
    assert payload["summary"]["ttft_ms"] == {"samples": 0, "median": None}
    assert len((tmp_path / "bench.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_bench_post_rejects_a_spec_or_a_runner_it_cannot_record(client):
    providers_api.set_bench_runner(lambda spec: {"ttft_ms": 100.0, "total_ms": 500.0})
    bad_params = {**BENCH_BODY, "params": {"max_tokens": 0}}
    refused = client.post("/api/ai/model-layer/bench", json=bad_params)
    assert refused.status_code == 422
    assert "max_tokens" in refused.json()["detail"]

    bad_thumb = client.post("/api/ai/model-layer/bench", json={**BENCH_BODY, "thumbs": "meh"})
    assert bad_thumb.status_code == 422
    assert "thumbs" in bad_thumb.json()["detail"]

    providers_api.set_bench_runner(lambda spec: {"ttft_ms": "fast"})
    nonsense = client.post("/api/ai/model-layer/bench", json=BENCH_BODY)
    assert nonsense.status_code == 422
    assert "ttft_ms" in nonsense.json()["detail"]


# ─────────────────────────────────────────────────────────────
# Nothing secret leaves
# ─────────────────────────────────────────────────────────────


def test_scrub_removes_secret_values_and_non_finite_numbers():
    env = {"OPENAI_API_KEY": SENTINEL, "PATH": "/usr/local/bin", "HOME": "/home/someone"}
    scrubbed = providers_api._scrub(
        {"detail": f"used {SENTINEL} here", "path": "/usr/local/bin/python", "nan": float("nan")},
        env=env,
    )
    assert scrubbed["detail"] == "used [redacted] here"
    assert scrubbed["path"] == "/usr/local/bin/python"       # PATH is not a secret
    assert scrubbed["nan"] is None


def test_a_cloud_key_value_never_appears_in_a_response(client, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL)
    providers_api.set_registry(make_registry(tmp_path, env={"OPENAI_API_KEY": SENTINEL}))
    providers_api.set_bench_runner(lambda spec: {"ttft_ms": 90.0, "total_ms": 400.0, "tokens_out": 12})

    responses = [
        client.get("/api/ai/model-layer/providers"),
        client.post("/api/ai/model-layer/providers/rescan"),
        client.get("/api/ai/model-layer/models"),
        client.get("/api/ai/model-layer/stages"),
        client.put("/api/ai/model-layer/stages", json={"stages": {"script": ["qwen4-35b-a3b"]}}),
        client.get("/api/ai/model-layer/stages"),
        client.post("/api/ai/model-layer/bench", json=BENCH_BODY),
        client.get("/api/ai/model-layer/bench"),
    ]
    for response in responses:
        assert response.status_code < 400, response.text
        assert SENTINEL not in response.text
        assert "sk-live" not in response.text

    # The value *was* read (the key is reported as configured) - just never echoed.
    providers = {r["id"]: r for r in body_of(client.get("/api/ai/model-layer/providers"))["providers"]}
    assert providers["openai-key"]["status"] == "configured"
    assert "OPENAI_API_KEY" in providers["openai-key"]["source"]


def main() -> None:
    """`python3 backend/test_providers_api.py` runs the same checks as pytest."""
    raise SystemExit(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    main()
