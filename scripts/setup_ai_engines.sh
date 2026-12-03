#!/usr/bin/env bash
# Builds the C++ AI engines the studio uses, into ./engines:
#   acestep.cpp            music generation (ACE-Step 1.5, GGUF)
#   audio.cpp              music generation (YuE2, GGUF)
#   stable-diffusion.cpp   image generation (Z-Image, FLUX.2 klein, Qwen-Image 2.1 ...)
# Both use CUDA when nvcc is found, otherwise they build for CPU.
#
# Run once:   ./scripts/setup_ai_engines.sh            (both)
#             ./scripts/setup_ai_engines.sh music      (ACE-Step and YuE2)
#             ./scripts/setup_ai_engines.sh ace        (ACE-Step only)
#             ./scripts/setup_ai_engines.sh yue        (YuE2 only)
#             ./scripts/setup_ai_engines.sh images     (only images)
# Safe to run again: existing checkouts are updated and rebuilt.
#
# Model files are NOT downloaded here: use the "AI Models" tab in the studio.
# The chat engine (llama.cpp) is expected on PATH or at ~/llama.cpp; build it
# the same way if you do not have it: cmake -B build -DGGML_CUDA=ON.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINES="$ROOT/engines"
WHAT="${1:-all}"
mkdir -p "$ENGINES"

JOBS="$(nproc)"
CUDA_FLAGS=()
if command -v nvcc >/dev/null 2>&1; then
  # Compute capability of the first GPU ("12.0" -> "120"); lets nvcc build only for this card.
  ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.' || true)"
  CUDA_FLAGS=("-DCMAKE_CUDA_ARCHITECTURES=${ARCH:-native}")
  echo "CUDA found (architecture ${ARCH:-native})"
else
  echo "nvcc not found: building for CPU only (much slower)"
fi

# clone <url> <dir>: clone with submodules, or update an existing checkout.
clone() {
  if [ -d "$2/.git" ]; then
    git -C "$2" pull --ff-only
    git -C "$2" submodule update --init --recursive --depth 1
  else
    git clone --depth 1 --recurse-submodules --shallow-submodules "$1" "$2"
  fi
}

build_ace() {
  clone https://github.com/ServeurpersoCom/acestep.cpp "$ENGINES/acestep.cpp"
  local gpu=OFF
  [ "${#CUDA_FLAGS[@]}" -gt 0 ] && gpu=ON
  cmake -S "$ENGINES/acestep.cpp" -B "$ENGINES/acestep.cpp/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA="$gpu" "${CUDA_FLAGS[@]}"
  cmake --build "$ENGINES/acestep.cpp/build" --config Release --target ace-server -j "$JOBS"
  echo "music engine: $ENGINES/acestep.cpp/build/ace-server"
}

build_yue() {
  local gpu=OFF
  [ "${#CUDA_FLAGS[@]}" -gt 0 ] && gpu=ON
  # YuE2 runs on audio.cpp (its YuE2 code is on the dev branch); only that model family is built, which keeps the build short.
  if [ -d "$ENGINES/audio.cpp/.git" ]; then
    git -C "$ENGINES/audio.cpp" pull --ff-only
  else
    git clone --depth 1 -b dev https://github.com/0xShug0/audio.cpp "$ENGINES/audio.cpp"
  fi
  local backend=cpu
  [ "$gpu" = ON ] && backend=cuda
  (cd "$ENGINES/audio.cpp" && scripts/build_linux.sh --backend "$backend" --build-type Release --model-set custom --models yue2 --target audiocpp_cli -j "$JOBS")
  echo "music engine (YuE2): $ENGINES/audio.cpp/build/linux-$backend-release/bin/audiocpp_cli"
}

build_images() {
  clone https://github.com/leejet/stable-diffusion.cpp "$ENGINES/sd.cpp"
  local gpu=OFF
  [ "${#CUDA_FLAGS[@]}" -gt 0 ] && gpu=ON
  cmake -S "$ENGINES/sd.cpp" -B "$ENGINES/sd.cpp/build" -DCMAKE_BUILD_TYPE=Release -DSD_CUDA="$gpu" "${CUDA_FLAGS[@]}"
  cmake --build "$ENGINES/sd.cpp/build" --config Release -j "$JOBS"
  echo "image engine: $ENGINES/sd.cpp/build/bin/sd-cli"
}

case "$WHAT" in
  music) build_ace; build_yue ;;
  ace) build_ace ;;
  yue) build_yue ;;
  images) build_images ;;
  all) build_ace; build_yue; build_images ;;
  *) echo "usage: $0 [all|music|ace|yue|images]"; exit 2 ;;
esac
echo "Done. Open the studio's AI Models tab to download the models."
