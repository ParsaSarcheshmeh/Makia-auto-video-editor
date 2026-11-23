#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
server.py — Application entry point for running the Video Editor Studio backend.
Pre-loads standard library modules to ensure Python 3.14 compatibility.
"""
import logging
import os
import sys
from pathlib import Path

# Ensure CUDA 12 compat libraries are visible to the dynamic linker.
# LD_LIBRARY_PATH is consulted by ld.so only at process startup, so setting
# os.environ here is too late for ctranslate2's runtime dlopen of
# libcublas.so.12. When the launcher (run.sh) didn't already export the path,
# inject it and re-exec once so the restarted process starts with it in place.
# The _CUDA12_REEXEC guard (shared with transcriber.py) prevents a re-exec loop.
cuda12 = Path.home() / ".local" / "bin" / "cuda_v12"
if cuda12.exists() and os.environ.get("_CUDA12_REEXEC") != "1":
    cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if str(cuda12) not in cur_ld.split(os.pathsep):
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (str(cuda12), "/opt/cuda/lib64", cur_ld) if p
        )
        os.environ["_CUDA12_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai import tools  # noqa: E402

tools.activate()        # an ffmpeg downloaded in the AI Models tab goes first on PATH, before anything runs it

import uvicorn  # noqa: E402
from api import app  # noqa: E402

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))
    print(f"🚀 Starting VideoStudio AI Server on http://localhost:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
