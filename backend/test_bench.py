"""Checks for ai/bench.py: the spec fingerprint, the store, the exports, the medians.

Everything here is deterministic on purpose: the clock is a constant passed in,
the runner is a lambda, and no model, server or network is involved. The clip
path is a string that is never opened - the benchmark identifies a clip by name,
so no fixture video is needed either.

Run: python3 backend/test_bench.py  (or pytest backend/test_bench.py)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import bench  # noqa: E402

CLIP = "uploads/clip.mp4"
PROMPT = "Describe the shot in one sentence."
MODEL = "qwen4-35b-a3b"
PROVIDER = "ollama"
RAN_AT = 1_700_000_000.0


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def make_spec(**overrides) -> bench.BenchSpec:
    fields = {
        "clip": CLIP,
        "prompt": PROMPT,
        "model_id": MODEL,
        "provider": PROVIDER,
        "params": bench.BenchParams(temperature=0.2, top_p=0.9, max_tokens=256, seed=7),
        "sample_fps": 2.0,
    }
    fields.update(overrides)
    return bench.BenchSpec(**fields)


def make_runner(*, ttft=120.0, total=900.0, tokens=180, note="", extra=None):
    """A runner that answers with exactly these numbers."""
    def runner(spec: bench.BenchSpec):
        answer = {"ttft_ms": ttft, "total_ms": total, "tokens_out": tokens, "note": note}
        answer.update(extra or {})
        return answer
    return runner


def clock_at(value: float = RAN_AT):
    return lambda: value


def make_result(spec: bench.BenchSpec | None = None, *, ran_at=RAN_AT, thumbs=None, **overrides) -> bench.BenchResult:
    spec = spec or make_spec()
    result = bench.run_bench(spec, make_runner(), clock_at(ran_at))
    return bench.BenchResult.from_dict({**result.to_dict(), "thumbs": thumbs, **overrides})


# ─────────────────────────────────────────────────────────────
# The fingerprint
# ─────────────────────────────────────────────────────────────


def test_spec_hash_is_the_sha256_of_the_canonical_json():
    spec = make_spec()
    expected = {
        "version": 1,
        "clip": CLIP,
        "prompt": PROMPT,
        "model_id": MODEL,
        "provider": PROVIDER,
        "sample_fps": 2.0,
        "params": {"temperature": 0.2, "top_p": 0.9, "max_tokens": 256, "seed": 7},
    }
    canonical = json.dumps(expected, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert spec.canonical_json() == canonical
    assert spec.hash == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert len(spec.hash) == 64
    assert spec.to_dict() == expected


def test_the_same_intent_hashes_the_same():
    # Integers and floats with the same value are the same sampling setting.
    one = make_spec(params=bench.BenchParams(temperature=0, top_p=1, max_tokens=512, seed=0))
    two = make_spec(params=bench.BenchParams(temperature=0.0, top_p=1.0, max_tokens=512, seed=0))
    assert one.hash == two.hash
    # A relative path and a padded prompt are normalized before hashing.
    three = make_spec(clip="./uploads/../uploads/clip.mp4", prompt=f"  {PROMPT}  ")
    assert three.clip == CLIP and three.prompt == PROMPT
    assert three.hash == make_spec().hash
    # A rebuilt spec (fresh object, same fields) is the same question.
    assert make_spec().hash == make_spec().hash


def test_any_changed_field_changes_the_hash():
    base = make_spec()
    variants = [
        make_spec(prompt=PROMPT + " Be brief."),
        make_spec(model_id="qwen4:35b-a3b-fp8"),
        make_spec(provider="vllm"),
        make_spec(sample_fps=1.0),
        make_spec(clip="uploads/other.mp4"),
        make_spec(params=bench.BenchParams(temperature=0.2, top_p=0.9, max_tokens=256, seed=8)),
    ]
    hashes = {variant.hash for variant in variants}
    assert base.hash not in hashes
    assert len(hashes) == len(variants)


@pytest.mark.parametrize(
    "broken, message",
    [
        (lambda: {"prompt": "   "}, "prompt"),
        (lambda: {"clip": ""}, "clip"),
        (lambda: {"model_id": ""}, "model_id"),
        (lambda: {"provider": ""}, "provider"),
        (lambda: {"sample_fps": 0.0}, "sample_fps"),
        (lambda: {"sample_fps": -1.0}, "sample_fps"),
        (lambda: {"params": bench.BenchParams(temperature=3.0)}, "temperature"),
        (lambda: {"params": bench.BenchParams(top_p=1.5)}, "top_p"),
        (lambda: {"params": bench.BenchParams(max_tokens=0)}, "max_tokens"),
        (lambda: {"params": bench.BenchParams(seed=-1)}, "seed"),
        (lambda: {"params": 42}, "params"),
    ],
)
def test_a_spec_that_cannot_be_run_is_refused(broken, message):
    """Refused where it is built, so a meaningless spec can never be hashed."""
    with pytest.raises(bench.BenchError) as caught:
        make_spec(**broken())
    assert message in str(caught.value)


def test_params_may_arrive_as_a_mapping():
    from_mapping = make_spec(params={"temperature": 0.2, "top_p": 0.9, "max_tokens": 256, "seed": 7})
    assert from_mapping.hash == make_spec().hash


# ─────────────────────────────────────────────────────────────
# Running
# ─────────────────────────────────────────────────────────────


def test_the_result_is_what_the_runner_reported():
    result = bench.run_bench(make_spec(), make_runner(note="warm cache"), clock_at())
    assert result.spec_hash == make_spec().hash
    assert (result.model_id, result.provider) == (MODEL, PROVIDER)
    assert result.ran_at == RAN_AT
    assert (result.ttft_ms, result.total_ms, result.tokens_out) == (120.0, 900.0, 180)
    assert result.ok is True and result.error is None
    assert result.note == "warm cache"
    assert result.thumbs is None and result.warnings == ()
    # A local provider is not metered, and the record says so in words.
    assert result.cost_estimate is None
    assert "runs on this computer" in result.cost_reason


def test_a_missing_measurement_stays_none():
    runner = lambda spec: {"total_ms": 640.0}                     # noqa: E731 - no ttft at all
    result = bench.run_bench(make_spec(), runner, clock_at())
    assert result.ttft_ms is None
    assert result.total_ms == 640.0
    assert result.tokens_out is None
    stored = bench.BenchResult.from_dict(result.to_dict())
    assert stored.ttft_ms is None and stored.tokens_out is None
    assert stored == result
    assert bench.summarize([result])["ttft_ms"] == {"samples": 0, "median": None}


@pytest.mark.parametrize(
    "answer",
    [
        {"ttft_ms": "fast"},
        {"total_ms": -1},
        {"tokens_out": 12.5},
        {"tokens_out": True},
        {"cost_estimate": float("inf")},
        {"note": 7},
        ["not", "a", "mapping"],
    ],
)
def test_output_that_cannot_be_recorded_is_refused(answer):
    with pytest.raises(bench.InvalidRunnerOutput):
        bench.run_bench(make_spec(), lambda spec: answer, clock_at())


def test_a_runner_that_raises_is_recorded_as_failed():
    def broken(spec):
        raise RuntimeError("  server closed the connection  ")

    result = bench.run_bench(make_spec(), broken, clock_at())
    assert result.ok is False
    assert result.error == "RuntimeError: server closed the connection"
    # Nothing is invented: no latency, no token count, no cost.
    assert result.ttft_ms is None and result.total_ms is None and result.tokens_out is None
    assert result.cost_estimate is None
    assert "the run failed" in result.cost_reason
    assert result.warnings and "no latency" in result.warnings[0]
    assert result.spec_hash == make_spec().hash
    assert bench.summarize([result])["failed"] == 1
    assert bench.summarize([result])["ttft_ms"]["median"] is None


def test_a_first_token_after_the_end_is_flagged():
    result = bench.run_bench(make_spec(), make_runner(ttft=1800.0, total=900.0), clock_at())
    assert result.warnings and "came after the run finished" in result.warnings[0]
    assert (result.ttft_ms, result.total_ms) == (1800.0, 900.0)       # kept, not "fixed"


def test_a_priced_cloud_provider_gets_an_estimate():
    spec = make_spec(provider="openai")
    try:
        bench.register_price("openai", 10.0)
        result = bench.run_bench(spec, make_runner(tokens=2_500_000), clock_at())
    finally:
        bench.clear_prices()
    assert result.cost_estimate == 25.0
    assert "2500000 tokens out" in result.cost_reason


def test_a_cloud_provider_without_a_registered_price_has_no_estimate():
    bench.clear_prices()
    result = bench.run_bench(make_spec(provider="openai"), make_runner(), clock_at())
    assert result.cost_estimate is None
    assert "no price is registered" in result.cost_reason
    # A registered rate does not make a local engine metered.
    try:
        bench.register_price("ollama", 99.0)
        local = bench.run_bench(make_spec(), make_runner(), clock_at())
    finally:
        bench.clear_prices()
    assert local.cost_estimate is None
    assert "runs on this computer" in local.cost_reason


# ─────────────────────────────────────────────────────────────
# Comparability
# ─────────────────────────────────────────────────────────────


def test_two_runs_are_comparable_only_for_one_spec_and_two_ratings():
    left = make_result(ran_at=10.0, thumbs="up")
    right = make_result(ran_at=20.0, thumbs="down")
    same = bench.comparable(left, right)
    assert bool(same) is True and same.comparable is True
    assert left.spec_hash[:12] in same.reason

    unrated = bench.comparable(left, make_result(ran_at=20.0))
    assert bool(unrated) is False
    assert "rated" in unrated.reason

    other_spec = bench.comparable(left, make_result(make_spec(prompt="Another prompt."), thumbs="up"))
    assert bool(other_spec) is False
    assert "different specs" in other_spec.reason
    assert other_spec.to_dict()["comparable"] is False


# ─────────────────────────────────────────────────────────────
# The store
# ─────────────────────────────────────────────────────────────


def test_jsonl_round_trip(tmp_path):
    path = tmp_path / "cache" / "bench.jsonl"
    store = bench.BenchStore(path)
    assert store.load() == []

    first = bench.run_bench(make_spec(), make_runner(), clock_at(10.0))
    second = bench.run_bench(make_spec(prompt="Second prompt."), make_runner(ttft=None), clock_at(20.0))
    store.append(first)
    store.append(second)

    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    loaded = store.load()
    assert loaded == [first, second]
    assert loaded[1].ttft_ms is None
    line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert line["spec_hash"] == first.spec_hash and line["tokens_out"] == 180


def test_a_broken_line_is_named_not_skipped(tmp_path):
    path = tmp_path / "bench.jsonl"
    path.write_text(json.dumps({"spec_hash": "x" * 64, "model_id": MODEL, "provider": PROVIDER,
                                "ran_at": 1.0}) + "\nnot json\n", encoding="utf-8")
    with pytest.raises(bench.BenchStoreError) as caught:
        bench.BenchStore(path).load()
    assert "line 2" in str(caught.value)


def test_rating_a_stored_run_makes_two_runs_comparable(tmp_path):
    store = bench.BenchStore(tmp_path / "bench.jsonl")
    first = store.append(bench.run_bench(make_spec(), make_runner(), clock_at(10.0)))
    second = store.append(bench.run_bench(make_spec(), make_runner(total=800.0), clock_at(20.0)))
    assert not bench.comparable(*store.load())

    store.set_thumb(first.spec_hash, first.ran_at, "up", note="sharper descriptions")
    store.set_thumb(second.spec_hash, second.ran_at, "down")
    left, right = store.load()
    assert (left.thumbs, right.thumbs) == ("up", "down")
    assert left.note == "sharper descriptions"
    assert bench.comparable(left, right).comparable is True
    assert bench.summarize(store.load())["comparable_pairs"] == 1
    with pytest.raises(bench.BenchStoreError):
        store.set_thumb(first.spec_hash, 999.0, "up")


# ─────────────────────────────────────────────────────────────
# Exports
# ─────────────────────────────────────────────────────────────


def test_csv_header_and_escaping():
    tricky = 'He said "no", then stopped.\nToo long.'
    result = make_result(ran_at=10.0, thumbs="up", note=tricky, error="ValueError: x")
    text = bench.export_csv([result])

    lines = text.splitlines()
    assert lines[0] == (
        "spec_hash,ran_at,model_id,provider,ttft_ms,total_ms,tokens_out,"
        "cost_estimate,cost_reason,thumbs,note,ok,error,warnings"
    )
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == list(bench.CSV_COLUMNS)
    assert len(rows) == 2
    row = dict(zip(rows[0], rows[1]))
    assert row["note"] == tricky                       # comma, quote and newline survive
    assert row["ok"] == "true"
    assert row["tokens_out"] == "180"
    assert row["cost_estimate"] == ""                  # None is an empty field, not a 0
    assert row["ttft_ms"] == "120.0"
    assert '""no""' in text                            # quotes inside a field are doubled
    assert text.endswith("\n")


def test_exports_are_sorted_by_spec_hash_then_time():
    one = make_result(make_spec(prompt="one"), ran_at=30.0)
    two = make_result(make_spec(prompt="one"), ran_at=10.0)
    three = make_result(make_spec(prompt="three"), ran_at=20.0)
    # Deliberately out of order, and two runs share a spec hash.
    exported = bench.sorted_results([one, three, two])
    assert [result.ran_at for result in exported] == [10.0, 30.0, 20.0]
    assert exported[-1].spec_hash == three.spec_hash
    assert exported[0].spec_hash == exported[1].spec_hash == one.spec_hash

    rows = list(csv.reader(io.StringIO(bench.export_csv([three, one, two]))))[1:]
    assert [float(row[1]) for row in rows] == [10.0, 30.0, 20.0]

    payload = json.loads(bench.export_json([three, one, two]))
    assert [entry["ran_at"] for entry in payload] == [10.0, 30.0, 20.0]
    assert list(payload[0]) == sorted(payload[0])       # keys sorted, so diffs are clean


def test_exports_from_the_store_match_its_contents(tmp_path):
    store = bench.BenchStore(tmp_path / "bench.jsonl")
    store.append(bench.run_bench(make_spec(), make_runner(), clock_at()))
    assert store.export_csv() == bench.export_csv(store.load())
    assert store.export_json() == bench.export_json(store.load())
    assert store.summary() == bench.summarize(store.load())


# ─────────────────────────────────────────────────────────────
# The summary
# ─────────────────────────────────────────────────────────────


def test_medians_ignore_missing_values_and_report_their_samples():
    results = [
        make_result(ran_at=1.0, thumbs="up", ttft_ms=100.0, total_ms=400.0, tokens_out=100),
        make_result(ran_at=2.0, thumbs="down", ttft_ms=200.0, total_ms=600.0, tokens_out=200),
        make_result(ran_at=3.0, thumbs="up", ttft_ms=None, total_ms=800.0, tokens_out=None),
    ]
    summary = bench.summarize(results)
    assert summary["count"] == 3
    assert (summary["ok"], summary["failed"]) == (3, 0)
    assert summary["thumbs"] == {"up": 2, "down": 1, "unrated": 0}
    assert summary["specs"] == 1
    assert summary["ttft_ms"] == {"samples": 2, "median": 150.0}
    assert summary["total_ms"] == {"samples": 3, "median": 600.0}
    assert summary["tokens_out"] == {"samples": 2, "median": 150.0}
    assert summary["cost_estimate"] == {"samples": 0, "median": None}


def test_a_failed_run_never_moves_a_median():
    good = make_result(ran_at=1.0, ttft_ms=100.0)

    def broken(spec):
        raise TimeoutError("no answer within 30 s")

    failed = bench.run_bench(make_spec(), broken, clock_at(2.0))
    summary = bench.summarize([good, failed])
    assert summary["ttft_ms"] == {"samples": 1, "median": 100.0}
    assert (summary["ok"], summary["failed"]) == (1, 1)
    assert summary["specs"] == 1
    assert bench.summarize([])["ttft_ms"] == {"samples": 0, "median": None}


def main() -> None:
    """`python3 backend/test_bench.py` runs the same checks as pytest."""
    raise SystemExit(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    main()
