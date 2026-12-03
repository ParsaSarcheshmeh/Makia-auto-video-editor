"""The engines and helper models the studio downloads for itself (AI Models tab, "Engines & tools" and "Editing helpers").

Before this, these were put in place by hand: llama.cpp and stable-diffusion.cpp were compiled, ffmpeg came from the system,
the BG Replace, voice and speaker models were fetched one by one. Here each is a catalog entry like any model, so the tab can
show it and fetch it with one button (catalog.install), and `setup.py` can offer all of them at once on a new computer.

Three kinds of entries (catalog.py reads them all):

    archive   ready-made program from the project's own GitHub release, unpacked into `extract_to` (catalog._unpack:
              zip, tar.gz and tar.xz). `check` is a glob, or a list of globs that must ALL match, telling whether it is there.
    files     plain model files saved under models/ai/<path>, exactly as before for every other model.
    build     no ready-made download exists: `build` holds a bash script that makes it on this computer (download.start_command
              runs it as a job with a log); `needs` names the programs the script cannot do without.

Which build of an engine is offered depends on the machine, decided once when the catalog is loaded:

    llama.cpp       NVIDIA driver for CUDA 13+ -> the CUDA 13.4 build, CUDA 12.8+ -> the CUDA 12.8 build (each with the CUDA
                    runtime libraries beside it, so no CUDA toolkit is needed); any other card or none -> the Vulkan build,
                    which also runs on the processor when there is no card.
    stable-diff.    any graphics card -> Vulkan build (the project publishes no Linux CUDA build), none -> processor build.

The versions are pinned: a new release is taken on purpose, after the studio was tried with it.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import machine

ROOT = Path(__file__).resolve().parents[2]
ENGINES = ROOT / "engines"
_GH = "https://github.com"
_HF = "https://huggingface.co"

LLAMA_TAG = "b12054"
SD_TAG, SD_COMMIT = "master-948-228c707", "228c707"
FFMPEG_ASSET = "ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz"
NEMO_SPEECH = "0.2.0"


def _file(role: str, path: str, url: str, size_gb: float) -> Dict[str, Any]:
    return {"role": role, "path": path, "url": url, "size_gb": size_gb, "alt": ""}


def _archive(name: str, url: str, size_gb: float) -> Dict[str, Any]:
    """A download that is unpacked and then deleted (it waits in models/ai/_archives meanwhile)."""
    return _file("archive", f"_archives/{name}", url, size_gb)


def _llama() -> Dict[str, Any]:
    cuda = machine.cuda_driver_version()
    base = f"{_GH}/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
    if cuda >= 12.8:
        flavour, sizes = ("cuda-13.4", (0.164, 0.440)) if cuda >= 13.4 else ("cuda-12.8", (0.183, 0.594))
        files = [_archive(f"llama-{flavour}.tar.gz", f"{base}/llama-{LLAMA_TAG}-bin-ubuntu-{flavour}-x64.tar.gz", sizes[0]),
                 _archive(f"cudart-{flavour}.tar.gz", f"{base}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-{flavour}-x64.tar.gz", sizes[1])]
        how = f"the CUDA build for your NVIDIA card (with the CUDA {flavour[5:]} libraries, so nothing else is needed)"
    elif machine.any_gpu():
        files = [_archive("llama-vulkan.tar.gz", f"{base}/llama-{LLAMA_TAG}-bin-ubuntu-vulkan-x64.tar.gz", 0.036)]
        how = "the Vulkan build: it uses an AMD, Intel or older NVIDIA card through Vulkan, and the processor when there is none"
    else:
        files = [_archive("llama-cpu.tar.gz", f"{base}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz", 0.023)]
        how = "the processor build, which does not require a Vulkan driver"
    return {
        "id": "llama-engine", "name": "AI engine (llama.cpp)", "runtime": "tool", "tasks": ["engine"],
        "size_gb": round(sum(f["size_gb"] for f in files), 3), "languages": ["*"], "recommended": True, "license": "MIT", "family": "engine",
        "note": f"Runs every chat and vision model of the studio (Auto Edit, subtitle checks, ideas, translation). This is {how}. "
                f"Release {LLAMA_TAG}.",
        "extract_to": "engines/llama", "check": "engines/llama/**/llama-server", "binaries": ["llama-server"], "files": files,
        # The CUDA runtime comes in an archive of its own: its libraries are moved next to llama-server, where the program looks.
        "libs_beside": "llama-server",
    }


def _sd() -> Dict[str, Any]:
    gpu = machine.any_gpu()
    suffix = "-vulkan" if gpu else ""
    url = f"{_GH}/leejet/stable-diffusion.cpp/releases/download/{SD_TAG}/sd-master-{SD_COMMIT}-bin-Linux-Ubuntu-24.04-x86_64{suffix}.zip"
    return {
        "id": "sd-engine", "name": "Picture engine (stable-diffusion.cpp)", "runtime": "tool", "tasks": ["engine"],
        "size_gb": 0.037 if gpu else 0.026, "languages": ["*"], "recommended": True, "license": "MIT", "family": "engine",
        "note": "Paints the AI pictures (Create tab, Auto Edit pictures, BG Replace backgrounds). "
                + ("Vulkan build: runs on your graphics card." if gpu else "Processor build: no graphics card was found, so pictures are slow."),
        "extract_to": "engines/sd.cpp/build/bin", "check": "engines/sd.cpp/build/bin/sd-cli", "binaries": ["sd-cli", "sd-server"],
        "files": [_archive(f"sd{suffix or '-cpu'}.zip", url, 0.037 if gpu else 0.026)],
    }


def _ffmpeg() -> Dict[str, Any]:
    return {
        "id": "ffmpeg-static", "name": "ffmpeg (video tools)", "runtime": "tool", "tasks": ["engine"],
        "size_gb": 0.150, "languages": ["*"], "recommended": False, "license": "GPL-3.0", "family": "engine",
        "note": "A complete ffmpeg 8.1 with every encoder the studio uses (x264, x265, SVT-AV1, NVENC) and libass for subtitles. "
                "Only needed when the system's ffmpeg is missing or was built without libass; once downloaded it is used instead of it.",
        "extract_to": "engines/ffmpeg", "check": "engines/ffmpeg/*/bin/ffmpeg", "binaries": ["ffmpeg", "ffprobe"],
        "files": [_archive("ffmpeg.tar.xz", f"{_GH}/BtbN/FFmpeg-Builds/releases/download/latest/{FFMPEG_ASSET}", 0.150)],
    }


def _music_script(engine: str, label: str) -> str:
    return f'echo "@@step 1 Building {label} (several minutes)"\nbash scripts/setup_ai_engines.sh {engine}\n'


def _filler_script() -> str:
    return (
        'WORK="engines/_build/filler"\n'
        'echo "@@step 1 Making a separate Python for the conversion"\n'
        '"$UV" venv --python 3.11 "$WORK/venv"\n'
        'echo "@@step 2 Installing PyTorch for the processor and transformers (about 1 GB)"\n'
        '"$UV" pip install --python "$WORK/venv/bin/python" torch --index-url https://download.pytorch.org/whl/cpu\n'
        '"$UV" pip install --python "$WORK/venv/bin/python" "transformers==4.57.6" "huggingface_hub<1.0" onnx onnxruntime safetensors numpy\n'
        'echo "@@step 3 Downloading the model (2.3 GB) and converting it"\n'
        '"$WORK/venv/bin/python" scripts/export_filled_pause.py\n'
        'echo "@@step 4 Cleaning up"\n'
        'rm -rf "$WORK"\n'
    )


def entries() -> List[Dict[str, Any]]:
    """Every tool entry, with the builds chosen for this machine."""
    gh_nemo = f"{_GH}/NVIDIA/NeMo-Speech.cpp/releases/download/v{NEMO_SPEECH}/nemo-speech-{NEMO_SPEECH}-linux-x86_64-cpu.tar.gz"
    return [
        _llama(),
        _sd(),
        _ffmpeg(),
        {
            "id": "subject-models", "name": "Subject tools (BG Replace, Relight, framing)", "runtime": "onnx", "tasks": ["subject"],
            "size_gb": 0.109, "languages": ["*"], "recommended": True, "license": "Apache-2.0 / BRIA non-commercial / AGPL-3.0", "family": "subject",
            "note": "Small models that run on the processor: MODNet and RMBG-1.4 cut the presenter out for BG Replace and Relight, SlimSAM "
                    "finds the things you click in 'Tune what stays' and the blank spots for picture lettering, and YOLO26 pose finds the "
                    "face so Auto Edit's push-ins aim at it. RMBG-1.4 is for non-commercial use.",
            "files": [
                _file("person", "subject/modnet_fp16.onnx", f"{_HF}/Xenova/modnet/resolve/main/onnx/model_fp16.onnx", 0.0130),
                _file("scene", "subject/rmbg14_int8.onnx", f"{_HF}/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx", 0.0444),
                _file("sam_encoder", "subject/slimsam_encoder.onnx", f"{_HF}/Xenova/slimsam-77-uniform/resolve/main/onnx/vision_encoder.onnx", 0.0233),
                _file("sam_decoder", "subject/slimsam_decoder.onnx", f"{_HF}/Xenova/slimsam-77-uniform/resolve/main/onnx/prompt_encoder_mask_decoder.onnx", 0.0166),
                _file("pose", "subject/yolo_pose_nano.onnx", f"{_HF}/onnx-community/yolo26n-pose-ONNX/resolve/main/onnx/model.onnx", 0.0121),
            ],
        },
        {
            "id": "voice-models", "name": "Only-my-voice models", "runtime": "onnx", "tasks": ["voice"],
            "size_gb": 0.131, "languages": ["*"], "recommended": True, "license": "Apache-2.0 / CC-BY-4.0", "family": "voice",
            "note": "Take other people's voices out of your recording (Auto Edit, Sound): MossFormer2 splits two talking voices apart and "
                    "NVIDIA TitaNet-small says which of them is you. Both run on the processor.",
            "files": [
                _file("separator", "voice/mossformer2-ss-16k.int8.onnx", f"{_HF}/ipsilondev/MossFormer2-SS-16K-ONNX/resolve/main/model.int8.onnx", 0.0909),
                _file("voiceprint", "voice/nemo_en_titanet_small.onnx",
                      f"{_GH}/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx", 0.0403),
            ],
        },
        {
            "id": "speaker-engine", "name": "Who is speaking (NeMo-Speech + Nemotron diarization)", "runtime": "onnx", "tasks": ["speakers"],
            "size_gb": 0.114, "languages": ["*"], "recommended": False, "license": "Apache-2.0 / NVIDIA Open Model", "family": "speakers",
            "note": "Tells speakers apart in a recording with several people, so subtitles and cuts can follow who is talking. "
                    "NVIDIA's own native runtime on the processor, no Python packages.",
            "extract_to": "engines/nemo-speech", "binaries": ["nemo-speech"],
            "check": ["engines/nemo-speech/*/bin/nemo-speech", "models/ai/ears/Nemotron-3-Diarization.q8_0.gguf"],
            "files": [
                _archive("nemo-speech.tar.gz", gh_nemo, 0.0067),
                _file("model", "ears/Nemotron-3-Diarization.q8_0.gguf",
                      f"{_HF}/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf", 0.107),
            ],
        },
        {
            "id": "filler-detector", "name": "Thinking-sound detector (umm / emm)", "runtime": "tool", "tasks": ["engine"],
            "size_gb": 3.5, "languages": ["*"], "recommended": False, "license": "Apache-2.0", "family": "ear",
            "note": "Hears 'umm', 'emm' and 'eee' in any language so they can be cut, even when the subtitles left them out. The model "
                    "(classla/wav2vecbert2-filledPause) is published only for PyTorch, so it is converted here once: about 3.5 GB is "
                    "downloaded and 0.6 GB stays. Takes 10-20 minutes. Without it pauses and repeats are still cut.",
            "check": "models/ai/ears/filledpause-w2vbert-int8.onnx", "build": _filler_script(), "needs": ["uv"], "files": [],
        },
        {
            "id": "music-engine", "name": "ACE-Step music engine", "runtime": "tool", "tasks": ["engine"],
            "size_gb": 0.5, "languages": ["*"], "recommended": False, "license": "MIT", "family": "engine",
            "note": "Builds the local ACE-Step synthesizer for Create, Auto Edit and Assistant. Needs git, cmake and a C++ compiler. "
                    "The CUDA toolkit enables NVIDIA acceleration when available.",
            "check": "engines/acestep.cpp/build/ace-server",
            "build": _music_script("ace", "ACE-Step"), "needs": ["git", "cmake", "c++"], "files": [],
        },
        {
            "id": "yue-music-engine", "name": "YuE2 music engine", "runtime": "tool", "tasks": ["engine"],
            "size_gb": 0.5, "languages": ["*"], "recommended": False, "license": "MIT", "family": "engine",
            "note": "Builds the optional YuE2 runtime. Its model weights have separate non-commercial terms.",
            "check": "engines/audio.cpp/build/*/bin/audiocpp_cli",
            "build": _music_script("yue", "YuE2"), "needs": ["git", "cmake", "c++"], "files": [],
        },
    ]


def uv_bin() -> Optional[str]:
    """The `uv` program: the one the installer put in tools/, else one on PATH."""
    own = ROOT / "tools" / "uv" / "uv"
    return str(own) if own.is_file() else shutil.which("uv")


def missing_needs(entry: Dict[str, Any]) -> List[str]:
    """Programs a build entry needs that this computer does not have."""
    out = []
    for need in entry.get("needs", []):
        if need == "uv":
            found = uv_bin()
        elif need == "c++":
            found = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        else:
            found = shutil.which(need)
        if not found:
            out.append(need)
    return out


def ffmpeg_dir() -> Optional[Path]:
    """The bin folder of the downloaded ffmpeg, or None."""
    found = sorted(ENGINES.glob("ffmpeg/*/bin/ffmpeg"))
    return found[0].parent if found else None


def activate() -> None:
    """Put the downloaded ffmpeg first on PATH, for this process and every program it starts. Every part of the studio calls
    plain "ffmpeg", so this is all it takes. Safe to call again (after a download); clears the cached encoder test."""
    import os

    folder = ffmpeg_dir()
    if not folder:
        return
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if str(folder) not in parts:
        os.environ["PATH"] = os.pathsep.join([str(folder), *parts])
    try:
        import hwenc

        hwenc.usable.cache_clear()
    except Exception:
        pass
