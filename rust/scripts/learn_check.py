#!/usr/bin/env python3
"""Checks the Rust port of the learning memory (rust/crates/server/src/learn.rs) against backend/learn.py on real data.

Both sides start from a copy of the real memory/learned.json (the real file is never written):
  1. every caption of every Auto Edit job in cache/auto is corrected by both (/api/memory/apply vs learn.apply_to_captions);
  2. hundreds of subtitle edits made from real captions (a word swapped for a known mishearing, an ending changed, a fix
     undone, words added or dropped) are learned by both, one by one, and each answer is compared;
  3. the two memory files must then hold the same corrections (ids, times and the judge's verdict fields aside).

The judge (judge.rs) lives only in the Rust server and writes its verdict (`scope`, `why`, `note`, `hot`) into the file; backend/learn.py
obeys it. So the Python side starts from the file the server has already judged, and the verdict fields are left out of the
comparisons (judge.rs has its own tests). `VS_BIN` names another build of the server (default: the release build).

    python3 rust/scripts/learn_check.py
"""
from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("VS_BIN") or ROOT / "rust" / "target" / "release" / "videostudio")
sys.path.insert(0, str(ROOT / "backend"))
import learn  # noqa: E402

VOLATILE = {"id", "first", "last", "caption_id", "scope", "why", "note", "hot", "undone", "undone_at", "learning"}


def strip(v):
    """The value without ids and times, which are random or clock-based on each side."""
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k not in VOLATILE}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def main() -> None:
    random.seed(7)
    tmp = Path(tempfile.mkdtemp(prefix="vs-learn-"))
    rust_root, py_file = tmp / "rust", tmp / "py" / "learned.json"
    (rust_root / "backend").mkdir(parents=True)
    (rust_root / "backend" / "worker.py").write_text("# test root\n")
    (rust_root / "memory").mkdir()
    py_file.parent.mkdir()
    real = ROOT / "memory" / "learned.json"
    for dst in (rust_root / "memory" / "learned.json", py_file):
        shutil.copy(real, dst)
    learn.configure(py_file)
    env = {**os.environ, "VIDEOSTUDIO_ROOT": str(rust_root), "PORT": "18300"}
    server = subprocess.Popen([str(BIN), "--no-python"], env=env, stderr=subprocess.DEVNULL)
    bad: list[str] = []
    try:
        rs = httpx.Client(base_url="http://127.0.0.1:18300", timeout=60, trust_env=False)
        for _ in range(50):
            try:
                rs.get("/api/health")
                break
            except httpx.HTTPError:
                time.sleep(0.1)

        shutil.copy(rust_root / "memory" / "learned.json", py_file)      # the server judged the file when it started
        captions = []
        for f in sorted((ROOT / "cache" / "auto").glob("auto_*/captions.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            captions.extend(data if isinstance(data, list) else data.get("captions", []))
        print(f"1. applying the learned fixes to {len(captions)} real captions")
        same = 0
        for i in range(0, len(captions), 50):
            chunk = captions[i:i + 50]
            r = rs.post("/api/memory/apply", json={"captions": chunk}).json()
            p_caps, p_changes = learn.apply_to_captions(chunk)
            if strip(r["captions"]) == strip(p_caps) and strip(r["changes"]) == strip(p_changes):
                same += len(chunk)
            else:
                for a, b in zip(r["captions"], p_caps):
                    if strip(a) != strip(b):
                        bad.append(f"apply: {strip(a).get('text')!r} vs {strip(b).get('text')!r}")
                        break
        print(f"   {same}/{len(captions)} identical")

        texts = [c.get("text", "") for c in captions if len(str(c.get("text", "")).split()) >= 3]
        pairs = [(e["wrong"], e["right"]) for e in learn.load()["corrections"]]
        endings = ["ها", "های", "هایی", "ی", "تر", "اش", ""]
        edits = []
        for text in random.sample(texts, min(300, len(texts))):
            words = text.split()
            kind = random.choice(["mishear", "ending", "undo", "add", "drop", "swap2"])
            j = random.randrange(len(words))
            after = list(words)
            if kind == "mishear" and pairs:
                wrong, right = random.choice(pairs)
                before = list(words)
                before[j] = wrong + random.choice(endings)
                after = list(before)
                after[j] = right + before[j][len(wrong):]
                edits.append((" ".join(before), " ".join(after)))
                continue
            if kind == "ending":
                after[j] = words[j] + random.choice(endings[:-1])
            elif kind == "undo" and pairs:
                wrong, right = random.choice(pairs)
                edits.append((right + " " + text, wrong + " " + text))
                continue
            elif kind == "add":
                after.insert(j, random.choice(words))
            elif kind == "drop" and len(words) > 1:
                after.pop(j)
            else:
                k = random.randrange(len(words))
                after[j], after[k] = after[k], after[j]
            edits.append((text, " ".join(after)))
        print(f"2. learning from {len(edits)} edits, one by one")
        same = 0
        for before, after in edits:
            r = rs.post("/api/memory/learn", json={"before": before, "after": after}).json()["learned"]
            p = [learn.public(e) for e in learn.learn(before, after)]
            if strip(r) == strip(p):
                same += 1
            elif len(bad) < 15:
                bad.append(f"learn {before!r} -> {after!r}: rust {strip(r)} python {strip(p)}")
        print(f"   {same}/{len(edits)} identical")

        rust_mem = json.loads((rust_root / "memory" / "learned.json").read_text(encoding="utf-8"))
        py_mem = json.loads(py_file.read_text(encoding="utf-8"))
        key = lambda e: (e["wrong"], e["right"])
        same_files = strip(sorted(rust_mem["corrections"], key=key)) == strip(sorted(py_mem["corrections"], key=key))
        print(f"3. memory files hold the same corrections: {same_files} ({len(rust_mem['corrections'])} entries)")
        if not same_files:
            bad.append("final memory differs")

        print("4. management routes")
        r = rs.post("/api/memory/corrections", json={"wrong": "تسد", "right": "تست"}).json()
        p = learn.add_manual("تسد", "تست")
        ok = strip(r) == strip(p)
        r2 = rs.put(f"/api/memory/corrections/{r['id']}", json={"inflect": False, "right": " تستی "}).json()
        p2 = learn.update(p["id"], {"inflect": False, "right": " تستی "})
        ok &= strip(r2) == strip(p2)
        ok &= rs.post("/api/memory/corrections", json={"wrong": "x", "right": "X"}).status_code == 422
        ok &= rs.post("/api/memory/prefs", json={"settings": {"tighten.gap": 0.6, "Bad": 1, "long": "x" * 300, "ok_flag": True}}).json() == learn.set_prefs({"tighten.gap": 0.6, "Bad": 1, "long": "x" * 300, "ok_flag": True})
        ok &= rs.delete(f"/api/memory/corrections/{r['id']}").json() == {"ok": True} and learn.remove(p["id"])
        ok &= rs.delete("/api/memory/corrections/m_nothere").status_code == 404
        listing = strip(rs.get("/api/memory").json())
        ok &= listing["prefs"] == learn.listing()["prefs"]
        print(f"   {'same' if ok else 'DIFFERENT'}")
        if not ok:
            bad.append("management routes")
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=10)
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    for b in bad:
        print("  -", b)
    print("all learning checks passed" if not bad else f"{len(bad)} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
