#!/usr/bin/env python3
"""Checks the Rust Hugging Face browser (rust/crates/server/src/ai/hf.rs, gguf.rs) against backend/ai/hf.py and gguf.py.

Part 1, offline: real hub data is recorded once (searches across every family the studio knows, the file lists of a
few dozen repositories, their model cards) into the scratch folder, then every pure function must give the same
answer on it: classify, family_of, version / specialist / fine-tune checks, base names and the names of the next
generation, the browser rows, the quantization groups, the files picked for each choice, and the benchmarks read
out of the cards.

Part 2, live (with --live): the browser routes on both servers, asked at the same moment.

    /home/parsa/video-subtitle-ai/venv/bin/python3 rust/scripts/hf_check.py [--record] [--live]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
from ai import gguf, hf  # noqa: E402

DATA = Path(os.environ.get("HF_FIXTURES", "/tmp/vs-hf-fixtures.json"))
QUERIES = ["GGUF", "qwen", "qwen3.5", "qwen3.6", "gemma", "gemma-4", "lfm", "lfm2.5", "whisper", "faster-whisper", "flux", "qwen-image", "z-image",
           "ace-step", "hy-mt", "granite", "smollm", "llama", "mistral", "phi", "deepseek", "vl", "mmproj", "embedding", "asr", "tts", "sdxl",
           "stable-diffusion", "nllb", "opus-mt", "translate", "music", "vision", "minicpm", "internvl", "pixtral", "llava", "moondream", "unsloth",
           "bartowski", "abliterated", "distill", "MoE A3B", "35B-A3B", "Q4_K_M", "UD", "NVFP4", "ct2"]
FILE_REPOS = ["unsloth/Qwen3.5-4B-GGUF", "unsloth/Qwen3.5-35B-A3B-GGUF", "bartowski/Qwen_Qwen3.5-4B-GGUF", "ggml-org/gemma-3-4b-it-GGUF",
              "unsloth/gemma-4-E4B-it-GGUF", "unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen/Qwen3-VL-8B-Instruct-GGUF", "unsloth/Qwen3.6-35B-A3B-GGUF",
              "deepdml/faster-whisper-large-v3-turbo-ct2", "Serveurperso/ACE-Step-1.5-GGUF", "city96/FLUX.1-dev-gguf", "leejet/Z-Image-Turbo-GGUF",
              "unsloth/Qwen-Image-Edit-2509-GGUF", "LiquidAI/LFM2.5-1.2B-Instruct-GGUF", "tencent/Hy-MT2-1.8B-GGUF", "ibm-granite/granite-4.0-h-tiny-GGUF",
              "HuggingFaceTB/SmolLM3-3B-GGUF", "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF", "lmstudio-community/Qwen3-30B-A3B-GGUF", "Qwen/Qwen3.5-4B",
              "google/gemma-3-4b-it", "openai/whisper-large-v3", "unsloth/Llama-3.2-3B-Instruct-GGUF", "mradermacher/Qwen3-8B-abliterated-GGUF",
              "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF", "openbmb/MiniCPM-V-4_5-gguf", "ggml-org/SmolVLM2-2.2B-Instruct-GGUF",
              "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen/Qwen3-ASR-1.7B", "unsloth/gpt-oss-20b-GGUF"]


def get_json(url: str):
    return hf._client.get(url).json()


def record() -> None:
    rows = {}
    for q in QUERIES:
        for m in hf._search_api(q, limit=100):
            rows[m["id"]] = m
    files = {}
    cards = {}
    for repo in FILE_REPOS:
        try:
            raw = hf._client.get(f"{hf.API}/models/{repo}", params={"blobs": "true"}).json()
        except Exception:
            continue
        if not isinstance(raw, dict) or not raw.get("siblings"):
            continue
        files[repo] = {"files": [{"name": s["rfilename"], "size": int(s.get("size") or 0) if s.get("size") else 0} for s in raw["siblings"] if s.get("rfilename")],
                       "tags": raw.get("tags") or [], "pipeline_tag": raw.get("pipeline_tag", ""),
                       "base_model": ((raw.get("cardData") or {}).get("base_model") or "")}
        card = hf._read_card_text(repo)
        if card:
            cards[repo] = card
    DATA.write_text(json.dumps({"rows": list(rows.values()), "files": files, "cards": cards}))
    print(f"recorded {len(rows)} rows, {len(files)} file lists, {len(cards)} cards -> {DATA}")


def rust(cases):
    out = subprocess.run([str(BIN), "check", "hf"], input=("\n".join(json.dumps(c) for c in cases) + "\n").encode(), capture_output=True, check=True)
    return [json.loads(line) for line in out.stdout.decode().splitlines()]


def compare(label, cases, python):
    got = rust(cases)
    want = [python(c) for c in cases]
    bad = [(c, w, g) for c, w, g in zip(cases, want, got) if json.dumps(w, sort_keys=False) != json.dumps(g, sort_keys=False)]
    print(f"{label:14} {len(cases) - len(bad)}/{len(cases)} identical")
    for c, w, g in bad[:4]:
        print(f"   case {json.dumps(c)[:300]}\n   py {json.dumps(w)[:400]}\n   rs {json.dumps(g)[:400]}")
    return not bad


def offline() -> bool:
    data = json.loads(DATA.read_text())
    rows, files, cards = data["rows"], data["files"], data["cards"]
    ids = [m["id"] for m in rows]
    ok = True
    ok &= compare("classify/row", [{"op": "row", "m": m} for m in rows], lambda c: hf._row(c["m"]))
    ok &= compare("classify/files", [{"op": "classify", "repo": r, "tags": d["tags"], "pipeline_tag": d["pipeline_tag"], "files": [f["name"] for f in d["files"]],
                                      "base_model": d["base_model"] if isinstance(d["base_model"], str) else (d["base_model"] or [""])[0]} for r, d in files.items()],
                  lambda c: hf.classify(c["repo"], tags=c["tags"], pipeline_tag=c["pipeline_tag"], files=c["files"], base_model=c["base_model"]))
    variants = ids + [i.upper() for i in ids[:300]] + [i.replace("-", "_") for i in ids[:300]]
    ok &= compare("family_of", [{"op": "family_of", "repo": r} for r in variants], lambda c: hf.family_of(c["repo"]))
    ok &= compare("checks", [{"op": "status", "repo": r} for r in variants],
                  lambda c: [hf.is_specialist(c["repo"]), hf.is_finetune(c["repo"]), hf.publish_rank(c["repo"]), hf.base_name(c["repo"])])
    name_cases = []
    for r in ids:
        fam = hf.family_of(r)
        if fam:
            for g in (fam["ladder"] or [""])[-3:]:
                name_cases.append({"op": "names", "repo": r, "generation": g})
    def names(c):
        fam = hf.family_of(c["repo"])
        key = fam["key"] if fam else ""
        base = hf.base_name(c["repo"])
        variants = hf._name_variants(base, key, c["generation"])
        return {"rewrite": hf.rewrite_version(base, key, c["generation"]), "variants": variants, "repos": hf.gguf_repos(base, key)}
    ok &= compare("next names", name_cases, names)
    all_names = [f["name"] for d in files.values() for f in d["files"]]
    ok &= compare("labels", [{"op": "labels", "names": all_names[i:i + 50]} for i in range(0, len(all_names), 50)],
                  lambda c: [[gguf.quant_label(n), gguf.is_model_file(n), gguf.is_auxiliary(n), list(gguf.shard_of(n)) if gguf.shard_of(n) else None] for n in c["names"]])
    ok &= compare("groups", [{"op": "groups", "files": d["files"]} for d in files.values()], lambda c: gguf.groups(c["files"]))
    pick_cases = []
    for r, d in files.items():
        names_ = [f["name"] for f in d["files"]]
        cls = hf.classify(r, tags=d["tags"], pipeline_tag=d["pipeline_tag"], files=names_)
        for budget, disk in ((4.5, 100.0), (20.0, 5.0), (1.0, 0.0)):
            pick_cases.append({"op": "pick_files", "repo": r, "files": d["files"], "cls": cls, "budget": budget, "disk": disk})
    ok &= compare("pick_files", pick_cases, lambda c: hf._pick_files(c["repo"], c["files"], c["cls"], c["disk"], c["budget"]))
    def py_bench(c):
        hf._cache[f"card:{c['repo']}"] = (1e18, c["card"])
        return hf.benchmarks(c["repo"])
    ok &= compare("benchmarks", [{"op": "benchmarks", "repo": r, "card": t} for r, t in cards.items()], py_bench)
    return ok


def call(port: int, method: str, path: str, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def live() -> bool:
    from concurrent.futures import ThreadPoolExecutor
    py, rs = int(os.environ.get("PY_PORT", 18001)), 18000
    asks = [("GET", "/api/ai/hf/sections", None), ("GET", "/api/ai/hf/ladder", None)]
    asks += [("POST", "/api/ai/hf/search", b) for b in ({}, {"query": "qwen3.5"}, {"query": "gemma", "section": "vision"}, {"query": "whisper", "limit": 10},
                                                         {"author": "unsloth", "gguf_only": True}, {"query": "flux", "section": "image"}, {"limit": 999})]
    asks += [("GET", f"/api/ai/hf/siblings?repo={r}", None) for r in ("unsloth/Qwen3.5-4B-GGUF", "ggml-org/gemma-3-4b-it-GGUF", "nobody/nothing")]
    asks += [("GET", f"/api/ai/hf/model?repo={r}", None) for r in ("unsloth/Qwen3.5-4B-GGUF", "deepdml/faster-whisper-large-v3-turbo-ct2", "nobody/nothing-here")]
    asks += [("GET", "/api/ai/hf/upgrades", None)]
    ok = True
    for method, path, body in asks:
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(lambda port: call(port, method, path, body), (py, rs))
        scrub = lambda v: json.loads(json.dumps(v).replace('"ram_free_mb"', '"ram"'))
        same = scrub(a) == scrub(b)
        ok &= same
        print(f"{'ok  ' if same else 'DIFF'} {method} {path} {json.dumps(body) if body else ''}")
        if not same:
            x, y = json.dumps(a), json.dumps(b)
            at = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            print(f"    at {at}\n    py ...{x[max(0, at - 200):at + 200]}\n    rs ...{y[max(0, at - 200):at + 200]}")
    return ok


def main() -> int:
    if "--record" in sys.argv or not DATA.exists():
        record()
    ok = offline()
    if "--live" in sys.argv:
        ok &= live()
    print("all same" if ok else "differences found")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
