#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# run.sh — Makia-auto-video-editor launcher
#   ./run.sh           open the interactive terminal console
#   ./run.sh --serve   run the server directly (services and scripts)
#   ./run.sh --open    the same, and open it in the browser once it answers (or just open it when it is already running)
#   ./run.sh --open-only   wait until a studio started elsewhere (the autostart service) answers, open it, and exit
#   ./run.sh --dev     server + Vite with hot reload, for working on the web page

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ $# -eq 0 || "${1:-}" == "--tui" ]]; then
    if [[ ! -t 0 || ! -t 1 ]]; then
        echo "Open Makia-auto-video-editor in an interactive terminal. For a service or script, use ./run.sh --serve." >&2
        exit 1
    fi
    terminal_python="${VIDEOSTUDIO_PYTHON:-}"
    if [ -z "$terminal_python" ] && [ -x "$SCRIPT_DIR/.venv/bin/python3" ]; then
        terminal_python="$SCRIPT_DIR/.venv/bin/python3"
    fi
    terminal_python="${terminal_python:-$(command -v python3 || true)}"
    [ -n "$terminal_python" ] || { echo "Python 3 is required for the terminal console." >&2; exit 1; }
    exec "$terminal_python" "$SCRIPT_DIR/scripts/studio_tui.py"
fi
if [ "${1:-}" = "--serve" ]; then
    shift
fi

# Ensure CUDA 12 compatibility libraries are found first
export LD_LIBRARY_PATH="$HOME/.local/bin/cuda_v12:/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"

# The Python that runs the studio's Python helper (backend/worker.py, started by the server over pipes, no port of its
# own), first found of: $VIDEOSTUDIO_PYTHON, the .venv that setup.sh makes, an older environment at
# ~/video-subtitle-ai/venv, and python3 on PATH.
PYTHON_BIN="${VIDEOSTUDIO_PYTHON:-}"
for candidate in "$SCRIPT_DIR/.venv/bin/python3" "$HOME/video-subtitle-ai/venv/bin/python3"; do
    [ -z "$PYTHON_BIN" ] && [ -x "$candidate" ] && PYTHON_BIN="$candidate"
done
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"
if [ -z "$PYTHON_BIN" ] || ! "$PYTHON_BIN" -c "import fastapi" 2>/dev/null; then
    echo "Error: no Python with the studio's packages was found. Run ./setup.sh first"
    echo "(or point VIDEOSTUDIO_PYTHON at a Python that has requirements.txt installed)."
    exit 1
fi

# On NVIDIA computers the installer puts CUDA 12 libraries (cuBLAS, cuDNN) into the studio's Python, for Whisper and
# onnxruntime. They are added after anything already set, so a CUDA set up by hand still wins.
NV_LIBS="$("$PYTHON_BIN" -c 'import glob, os, site; print(":".join(d for b in site.getsitepackages() for d in sorted(glob.glob(os.path.join(b, "nvidia", "*", "lib")))))' 2>/dev/null || true)"
[ -n "$NV_LIBS" ] && export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$NV_LIBS"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
export HOST PORT

URL="http://localhost:$PORT"
alive() { "$PYTHON_BIN" -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2)" "$URL/api/health" >/dev/null 2>&1; }
if [ "${1:-}" == "--open-only" ]; then
    for _ in $(seq 1 180); do
        if alive; then xdg-open "$URL" >/dev/null 2>&1 || echo "Open $URL in your browser."; exit 0; fi
        sleep 1
    done
    echo "The studio did not answer on $URL; see the log (videostudio log)."
    exit 1
fi
if [ "${1:-}" == "--open" ]; then
    shift
    if alive; then
        xdg-open "$URL" >/dev/null 2>&1 || echo "Open $URL in your browser."
        exit 0
    fi
    ( for _ in $(seq 1 180); do sleep 1; if alive; then xdg-open "$URL" >/dev/null 2>&1 || echo "Open $URL in your browser."; break; fi; done ) &
fi

echo "============================================================"
echo "🎬 Makia-auto-video-editor — Subtitle Maker & Enhancement Studio"
echo "============================================================"
GPU_NAME=""
if [ "${VIDEOSTUDIO_CPU_INFERENCE:-}" != 1 ]; then
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)" || GPU_NAME=""
    GPU_NAME="${GPU_NAME%%$'\n'*}"
fi
echo "Python                : $PYTHON_BIN"
echo "Graphics card         : ${GPU_NAME:-none found (everything runs on the processor)}"
echo "Server URL            : http://localhost:$PORT"
echo "============================================================"

# The studio server (rust/, built with `cargo build --release` there, or shipped as bin/videostudio). It is the only
# server: it listens on $PORT and runs the Python helper itself.
SERVER=""
for candidate in "$SCRIPT_DIR/bin/videostudio" "$SCRIPT_DIR/rust/target/release/videostudio"; do
    [ -z "$SERVER" ] && [ -x "$candidate" ] && SERVER="$candidate"
done
if [ -z "$SERVER" ]; then
    if command -v cargo >/dev/null 2>&1; then
        echo "Building the studio server (first start only)..."
        (cd rust && cargo build --locked --release -p videostudio --target-dir target)
        SERVER="$SCRIPT_DIR/rust/target/release/videostudio"
    else
        echo "Error: the studio server is not built. Install Rust (https://rustup.rs) and run ./setup.sh again."
        exit 1
    fi
fi
export VIDEOSTUDIO_PYTHON="$PYTHON_BIN"

if [ "${1:-}" == "--dev" ]; then
    echo "Starting in DEV mode (studio server on :$PORT + Vite with hot reload on :5173)..."
    (cd frontend && npm run dev) &
    VITE_PID=$!
    "$SERVER" &
    SERVER_PID=$!
    trap 'kill -INT $SERVER_PID 2>/dev/null; kill $VITE_PID 2>/dev/null || true' EXIT
    wait
else
    # Build frontend if needed
    if [ ! -d "frontend/dist" ]; then
        echo "Building frontend static assets..."
        cd frontend && npm run build && cd ..
    fi
    echo "Starting the studio at http://localhost:$PORT..."
    exec "$SERVER"
fi
