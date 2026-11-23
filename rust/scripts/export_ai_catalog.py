#!/usr/bin/env python3
"""Writes rust/crates/server/data/ai_catalog.json (the curated model list of backend/ai/catalog.py) and ai_tables.json (the
hub's fixed tables: task names, routing preferences, languages ...), for the Rust server.

Only the fixed part is exported. The engine entries (ai/tools.py) depend on this computer (CUDA version, graphics card)
and are built by the Rust code itself, the user's own GGUF files and Hugging Face installs are read from disk at run
time. The home folder in `alt` paths is written as "~/" and expanded by the server, so the file is the same on every
computer. Numbers keep their int/float kind (1 vs 1.0), because the routes return them as they are.

Run it again whenever ai/catalog.py changes:

    /home/parsa/video-subtitle-ai/venv/bin/python3 rust/scripts/export_ai_catalog.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from ai import catalog, tools  # noqa: E402


def main() -> None:
    tool_ids = {e["id"] for e in tools.entries()}
    home = str(Path.home())
    base = []
    for entry in catalog.CATALOG:
        if entry["id"] in tool_ids:
            continue
        entry = json.loads(json.dumps(entry))
        for spec in entry["files"]:
            if spec["alt"].startswith(home + "/"):
                spec["alt"] = "~/" + spec["alt"][len(home) + 1:]
        base.append(entry)
    out = ROOT / "rust" / "crates" / "server" / "data" / "ai_catalog.json"
    out.write_text(json.dumps({"catalog": base, "task_of_runtime": catalog.TASK_OF_RUNTIME}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(base)} entries -> {out}")
    # The fixed tables the hub's routes read.
    from ai import api as ai_api, ideas, music, router, setup, store, subtitles
    tables = {
        "task_info": ai_api.TASK_INFO,
        "preference": router.PREFERENCE,
        "protocols": list(store.PROTOCOLS),
        "protocol_tasks": {k: list(v) for k, v in store.PROTOCOL_TASKS.items()},
        "tasks": list(store.TASKS),
        "setup_why": setup._WHY,
        "languages": [{"code": c, "name": n} for c, n in subtitles.LANG_NAMES.items()],
        "platforms": [{"id": k, "label": v.split(":")[0]} for k, v in ideas.PLATFORMS.items()],
        "music_moods": music.moods_public(),
        "hf_sections": __import__("ai.hf", fromlist=["SECTIONS"]).SECTIONS,
    }
    out = out.with_name("ai_tables.json")
    out.write_text(json.dumps(tables, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"tables -> {out}")


if __name__ == "__main__":
    main()
