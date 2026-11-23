#!/usr/bin/env bash
# setup.sh — install MakiaAutoVideo from this folder (for developers; everyone else uses VideoStudio-Setup.run).
#
# What it does, each step safe to run again:
#   1. checks that python3 (3.10+), ffmpeg and Node.js are there, and says what to install when one is not;
#   2. makes a virtual environment in ./.venv and installs requirements.txt into it
#      (plus requirements-nvidia.txt, the CUDA libraries for Whisper, when an NVIDIA card is found);
#   3. builds the web page (frontend/dist).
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
need ffmpeg "install ffmpeg (e.g. 'sudo apt install ffmpeg', 'sudo pacman -S ffmpeg' or 'brew install ffmpeg')"
need npm "install Node.js 20 or newer (https://nodejs.org)"

"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python 3.10 or newer is needed, this is {sys.version.split()[0]}")
EOF

if ! ffmpeg -hide_banner -filters 2>/dev/null | grep -q " subtitles "; then
    echo "Warning: this ffmpeg was built without libass, so subtitles cannot be burned into videos."
fi

if [ ! -x .venv/bin/python3 ]; then
    echo "Making the Python environment in .venv ..."
    "$PY" -m venv .venv
fi
.venv/bin/python3 -m pip install --upgrade pip wheel >/dev/null

.venv/bin/python3 -m pip install -r requirements.txt
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA card found: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    .venv/bin/python3 -m pip install -r requirements-nvidia.txt
else
    echo "No NVIDIA card found: everything runs on the processor (slower, same results)."
fi

echo "Building the web page ..."
(cd frontend && npm ci && npm run build)

echo
echo "Done. Start the studio with:  ./run.sh"
echo "Then open http://localhost:8000 and download the models you want in the AI Models tab."
