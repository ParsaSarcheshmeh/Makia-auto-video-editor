#!/usr/bin/env bash
# setup.sh — install Makia-auto-video-editor from this folder (for developers; everyone else uses VideoStudio-Setup.run).
#
# What it does, each step safe to run again:
#   1. checks Python, FFmpeg, Node.js, Rust and OpenCV, with install hints for missing tools;
#   2. makes a virtual environment in ./.venv and installs requirements.txt into it
#      (plus requirements-nvidia.txt, the CUDA libraries for Whisper, when an NVIDIA card is found);
#   3. builds the web page and the Rust server.
# Then start the studio with ./run.sh and open http://localhost:8000.
#
# The AI models are not downloaded here: open the "AI Models" tab in the studio and pick what you want.
# The optional C++ engines (image and music generation) are built by ./scripts/setup_ai_engines.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing: $1 — $2"; exit 1; }; }
need "$PY" "install Python 3.10 or newer (e.g. 'sudo apt install python3 python3-venv' or 'sudo pacman -S python')"
need ffmpeg "install ffmpeg (e.g. 'sudo apt install ffmpeg', 'sudo pacman -S ffmpeg')"
need ffprobe "install ffmpeg with ffprobe"
need node "install Node.js 22.12 or newer (https://nodejs.org)"
need npm "install npm with Node.js"
need cargo "install stable Rust and Cargo (https://rustup.rs)"
need pkg-config "install pkg-config"
if ! pkg-config --exists opencv4; then
    echo "Install the OpenCV development libraries (e.g. sudo apt install libopencv-dev libclang-dev)." >&2
    exit 1
fi

node -e 'const [major, minor] = process.versions.node.split(".").map(Number); if (major < 22 || (major === 22 && minor < 12)) { console.error("Node.js 22.12 or newer is required"); process.exit(1); }'

"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python 3.10 or newer is needed, this is {sys.version.split()[0]}")
EOF

filters="$(ffmpeg -hide_banner -filters 2>/dev/null)"
encoders="$(ffmpeg -hide_banner -encoders 2>/dev/null)"
if [[ "$filters" != *" subtitles "* || "$encoders" != *" libx264 "* ]]; then
    echo "Install an ffmpeg build with libass and libx264 for subtitle rendering and software export." >&2
    exit 1
fi

if [ ! -x .venv/bin/python3 ]; then
    echo "Making the Python environment in .venv ..."
    "$PY" -m venv .venv
fi
.venv/bin/python3 -m pip install --upgrade pip wheel >/dev/null

.venv/bin/python3 -m pip install -r requirements.txt
if [ "${VIDEOSTUDIO_CPU_INFERENCE:-}" != 1 ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA card found: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    .venv/bin/python3 -m pip install -r requirements-nvidia.txt
else
    echo "CUDA packages skipped. Software encoding and CPU speech recognition are available."
fi

echo "Building the web page ..."
(cd frontend && npm ci && npm run build)

echo "Building the studio server ..."
(cd rust && cargo build --locked --release -p videostudio --target-dir target)

echo
echo "Done. Start the studio with:  ./run.sh"
echo "Then open http://localhost:8000 and download the models you want in the AI Models tab."
