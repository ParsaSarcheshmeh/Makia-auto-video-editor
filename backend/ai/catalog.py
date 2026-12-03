"""The curated list of local AI models, and which of them this computer has.

Each entry says what the model is for (`tasks`), which engine runs it
(`runtime`), exactly which files to download and their sizes, and a short
honest note. `status()` adds three live facts: whether every file is on disk
(`installed`), whether it fits this machine (`fit`: gpu / mixed / no) and any
running download.

Runtimes:
    llama    llama.cpp `llama-server` (text and vision GGUF models)
    whisper  faster-whisper (CTranslate2) inside this process
    sherpa   sherpa-onnx inside this process, on the processor (ai/ctc.py)
    acestep  `ace-server` from acestep.cpp (music)
    sd       stable-diffusion.cpp `sd-cli` (images)

Files inside one entry are named by role so the runtimes know which is which
(`model` + `mmproj` for vision, `diffusion` + `vae` + `llm` for images ...).
Files shared between entries (the Qwen3-4B text encoder is also a chat model)
use the same relative path, so they are downloaded once.

Any extra `.gguf` dropped into `models/ai/llm/` shows up as a "custom" text
model automatically.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from . import download, machine, tools

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models" / "ai"
HOME_MODELS = Path.home() / "models"

HF = "https://huggingface.co"

# Languages the small multilingual models officially list. "*" = very broad.
_LFM_LANGS = ["en", "ar", "zh", "fr", "de", "it", "ja", "ko", "pt", "es"]
_LFM3_LANGS = _LFM_LANGS + ["vi", "th", "id", "hi", "ru", "pl", "da", "el", "fi", "he", "nl", "sv", "tr"]


def _hf(repo: str, name: str, subdir: str = "") -> str:
    return f"{HF}/{repo}/resolve/main/{subdir + '/' if subdir else ''}{name}"


def _f(role: str, path: str, url: str, size_gb: float, alt: Optional[Path] = None) -> Dict[str, Any]:
    return {"role": role, "path": path, "url": url, "size_gb": size_gb, "alt": str(alt) if alt else ""}


# Shared by every ACE-Step build.
_ACE_REPO = "Serveurperso/ACE-Step-1.5-GGUF"
_ACE_VAE = _f("vae", "acestep/vae-BF16.gguf", _hf(_ACE_REPO, "vae-BF16.gguf"), 0.34)
_ACE_EMB = _f("embedding", "acestep/Qwen3-Embedding-0.6B-Q8_0.gguf", _hf(_ACE_REPO, "Qwen3-Embedding-0.6B-Q8_0.gguf"), 0.78)

_QWEN3_4B = _f("llm", "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
               _hf("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"), 2.5)
_QWEN3VL_4B = _f("llm", "llm/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                 _hf("Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q4_K_M.gguf"), 2.5)
_QWEN3VL_8B = _f("llm", "llm/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                 _hf("Qwen/Qwen3-VL-8B-Instruct-GGUF", "Qwen3VL-8B-Instruct-Q4_K_M.gguf"), 5.03)

# The Qwen3.5 line. Two things changed and both matter here: the vision tower is
# part of the model, so there is no `-VL` in the name, and Unsloth's dynamic
# quants (`UD-`) keep the important tensors at a higher precision than the bulk,
# which is why a UD-Q4_K_XL beats a plain Q4_K_M of nearly the same size. Both are
# verified against the hub by `test_ai_hub.py`.
_QWEN35_2B = _f("model", "llm/Qwen3.5-2B-UD-Q4_K_XL.gguf",
                _hf("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-UD-Q4_K_XL.gguf"), 1.34)
_QWEN35_4B = _f("model", "llm/Qwen3.5-4B-UD-Q4_K_XL.gguf",
                _hf("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-UD-Q4_K_XL.gguf"), 2.91)
# F16 rather than F32: llama.cpp is tested with it and it is half the size for no
# visible difference in what the projector reads.
_QWEN35_4B_MM = _f("mmproj", "llm/mmproj-Qwen3.5-4B-F16.gguf",
                   _hf("unsloth/Qwen3.5-4B-GGUF", "mmproj-F16.gguf"), 0.672)

CATALOG: List[Dict[str, Any]] = [
    # ── Speech to text ────────────────────────────────────────
    {
        "id": "shenava-koochik", "name": "Shenava-Koochik v1.0 (Persian)", "runtime": "sherpa",
        "tasks": ["transcribe"], "size_gb": 0.46, "languages": ["fa"], "recommended": True,
        "license": "Apache-2.0", "family": "shenava",
        "note": "The most accurate Persian recogniser tested here: 9.8% wrong characters on the PSRB benchmark against 18.9% for "
                "Whisper large-v3-turbo, and it keeps the speaker's spoken forms. Persian only, runs on the processor about 80x "
                "faster than real time, so it needs no video memory. Writes little punctuation; Whisper is kept for other languages.",
        "files": [
            _f("model", "asr/shenava-koochik/model.onnx", _hf("Reza2kn/Shenava-Koochik-v1.0-sherpa-onnx", "model.onnx"), 0.459),
            _f("tokens", "asr/shenava-koochik/tokens.txt", _hf("Reza2kn/Shenava-Koochik-v1.0-sherpa-onnx", "tokens.txt"), 0.0),
        ],
    },
    {
        "id": "whisper-small", "name": "Whisper small (built in)", "runtime": "whisper",
        "tasks": ["transcribe"], "size_gb": 0.48, "languages": ["*"], "recommended": False,
        "license": "MIT", "family": "whisper", "whisper_size": "small", "builtin": True,
        "note": "The model the studio shipped with: quick, but it makes more mistakes than large-v3-turbo, "
                "especially with Persian and background noise.",
        "files": [],
    },
    {
        "id": "whisper-large-v3-turbo", "name": "Whisper large-v3-turbo", "runtime": "whisper",
        "tasks": ["transcribe"], "size_gb": 1.62, "languages": ["*"], "recommended": True,
        "license": "MIT", "family": "whisper", "whisper_size": "large-v3-turbo",
        "note": "Best accuracy/speed balance for subtitles: 99 languages including Persian, word timestamps, "
                "about 8x faster than large-v3 with close accuracy. Fits in VRAM with room to spare.",
        "files": [
            _f("model", "whisper/large-v3-turbo/model.bin", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "model.bin"), 1.62),
            _f("aux", "whisper/large-v3-turbo/config.json", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "config.json"), 0.0),
            _f("aux", "whisper/large-v3-turbo/tokenizer.json", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "tokenizer.json"), 0.003),
            _f("aux", "whisper/large-v3-turbo/vocabulary.json", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "vocabulary.json"), 0.001),
            _f("aux", "whisper/large-v3-turbo/preprocessor_config.json", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "preprocessor_config.json"), 0.0),
        ],
    },
    {
        "id": "whisper-large-v3-persian", "name": "Whisper large-v3 Persian (community)", "runtime": "whisper",
        "tasks": ["transcribe"], "size_gb": 1.55, "languages": ["fa"], "recommended": False,
        "license": "Apache-2.0", "family": "whisper", "whisper_size": "persian-large-v3",
        "note": "Community Persian fine-tune of large-v3, int8. Measured here it was the least accurate Persian option "
                "(27.6% wrong characters on PSRB) and the slowest, so nothing uses it unless you route to it yourself.",
        "files": [
            _f("model", "whisper/large-v3-persian/model.bin", _hf("AmirMohseni/whisper-large-v3-persian-ct2-int8", "model.bin"), 1.55),
            _f("aux", "whisper/large-v3-persian/config.json", _hf("AmirMohseni/whisper-large-v3-persian-ct2-int8", "config.json"), 0.0),
            _f("aux", "whisper/large-v3-persian/tokenizer.json", _hf("AmirMohseni/whisper-large-v3-persian-ct2-int8", "tokenizer.json"), 0.004),
            _f("aux", "whisper/large-v3-persian/vocabulary.json", _hf("AmirMohseni/whisper-large-v3-persian-ct2-int8", "vocabulary.json"), 0.001),
            _f("aux", "whisper/large-v3-persian/preprocessor_config.json", _hf("AmirMohseni/whisper-large-v3-persian-ct2-int8", "preprocessor_config.json"), 0.0),
        ],
    },
    # ── Text models (verify, emphasis, ideas, effects) ────────
    {
        "id": "lfm2.5-8b-a1b", "name": "LFM2.5 8B-A1B (MoE)", "runtime": "llama", "moe": True, "active_b": 1.5,
        "tasks": ["emphasis", "ideas", "effects", "verify", "translate"], "size_gb": 5.16,
        "languages": _LFM_LANGS, "recommended": True, "license": "LFM 1.0", "family": "lfm",
        "note": "Mixture-of-experts: 8.3B parameters but only 1.5B active per word, so it is very fast and its "
                "experts can sit in RAM. Built for structured output (IFEval 91.8). Persian is not on its official "
                "language list, so Persian proofreading prefers Gemma.",
        "files": [_f("model", "llm/LFM2.5-8B-A1B-Q4_K_M.gguf", _hf("LiquidAI/LFM2.5-8B-A1B-GGUF", "LFM2.5-8B-A1B-Q4_K_M.gguf"), 5.16)],
        "llama": {"ctx": 16384, "think": "request", "top_k": 80, "repeat_penalty": 1.05},
    },
    {
        "id": "lfm2.5-24b-a2b-nvfp4", "name": "LFM2.5 24B-A2B NVFP4 (MoE, thinks first)", "runtime": "llama", "moe": True, "active_b": 2.45,
        "tasks": ["ideas", "effects", "emphasis", "verify", "translate"], "size_gb": 13.58,
        "languages": _LFM_LANGS, "recommended": False, "license": "LFM 1.0", "family": "lfm",
        "note": "The largest LFM2.5: 24B parameters with about 2.45B active per word, stored as NVFP4 for RTX 50 cards. "
                "13.6 GB does not fit an 8 GB card, so part of its experts run from system memory; measured on an RTX 5070 "
                "laptop it filled the card (about 7 GB) and still wrote about 40 tokens a second, following JSON schemas. "
                "It always reasons before answering (it cannot be switched off), so short answers take several seconds. "
                "Persian is not on its language list: it understands Persian but turns spoken Persian into formal, so "
                "subtitles and Auto Edit stay with Gemma.",
        "files": [_f("model", "llm/lfm2.5-24b-a2b-nvfp4.gguf", _hf("WhiskyAKM/LFM2.5-24B-A2B-NVFP4-GGUF", "lfm2.5-24b-a2b-nvfp4.gguf"), 13.58)],
        "llama": {"ctx": 16384, "think": True},
    },
    {
        "id": "lfm3-omni-2b", "name": "LFM3-Omni 2B (text, video, audio)", "runtime": "llama",
        "tasks": ["verify", "emphasis", "ideas", "effects", "vision", "translate"], "size_gb": 2.36,
        "languages": _LFM3_LANGS, "recommended": False, "license": "LFM 1.0", "family": "lfm",
        "abilities": {"audio": True},
        "note": "Liquid AI's LFM3-Omni reads text, pictures and audio. Analyze samples video frames and the original soundtrack "
                "to build an editing brief. Needs llama.cpp b11960 or newer. Persian proofreading prefers Gemma.",
        "files": [
            _f("model", "llm/LFM3-Omni-2B-Q8_0.gguf", _hf("LiquidAI/LFM3-Omni-2B-GGUF", "LFM3-Omni-2B-Q8_0.gguf"), 1.85),
            _f("mmproj", "llm/mmproj-LFM3-Omni-2B-Q8_0.gguf", _hf("LiquidAI/LFM3-Omni-2B-GGUF", "mmproj-LFM3-Omni-2B-Q8_0.gguf"), 0.51),
        ],
        "llama": {"ctx": 16384, "think": False},
    },
    {
        "id": "gemma-4-e2b-qat", "name": "Gemma 4 E2B QAT (Auto Edit brain)", "runtime": "llama",
        "tasks": ["agent", "autoedit", "verify", "emphasis", "ideas", "effects", "vision", "translate", "plan"], "size_gb": 3.61,
        "languages": ["*"], "recommended": True, "license": "Apache-2.0", "family": "gemma", "generation": "4",
        "note": "Google's 2.3B-effective multimodal model trained for 4-bit (QAT), so the 4-bit file keeps bf16 quality: "
                "Persian and 140 other languages, reads pictures and frames, listens to speech, follows JSON schemas. "
                "Most of its 5.1B stored parameters are per-layer lookup tables that sit in RAM, so it needs about 2 GB of "
                "video memory. The model Auto Edit uses to correct subtitles, plan the edit and judge every picture.",
        "files": [
            _f("model", "llm/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf", _hf("unsloth/gemma-4-E2B-it-qat-GGUF", "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf"), 2.62),
            _f("mmproj", "llm/mmproj-gemma-4-E2B-it-qat-F16.gguf", _hf("unsloth/gemma-4-E2B-it-qat-GGUF", "mmproj-F16.gguf"), 0.986),
        ],
        "llama": {"slots": 4, "ctx": 12288, "think": "request"},
    },
    {
        "id": "gemma-4-e4b-qat-nvfp4", "name": "Gemma 4 E4B QAT NVFP4 (Auto Edit, fastest on RTX 50)", "runtime": "llama",
        "tasks": ["autoedit", "plan", "verify", "emphasis", "ideas", "effects", "vision", "translate"], "size_gb": 5.42,
        "languages": ["*"], "recommended": True, "license": "Apache-2.0", "family": "gemma", "generation": "4",
        "note": "The same Gemma 4 E4B QAT model stored as NVFP4, the 4-bit floating-point format of NVIDIA's Blackwell cards "
                "(RTX 50), with its draft head for multi-token prediction. Measured on an RTX 5070 laptop: 100 tokens a second "
                "against 62-77 for the Q4_K_XL build, in the same memory. On older cards llama.cpp still runs it, without the "
                "speed advantage.",
        "files": [
            _f("model", "llm/gemma-4-E4B-it-qat-fast-nvfp4.gguf", _hf("WhiskyAKM/Gemma-4-E4B-it-qat-NVFP4-GGUF", "gemma-4-E4B-it-qat-fast-nvfp4.gguf"), 4.26),
            _f("mmproj", "llm/mmproj-gemma-4-E4B-it-qat-F16.gguf", _hf("unsloth/gemma-4-E4B-it-qat-GGUF", "mmproj-F16.gguf"), 0.99),
            _f("draft", "llm/gemma-4-E4B-it-qat-mtp-bf16.gguf", _hf("WhiskyAKM/Gemma-4-E4B-it-qat-NVFP4-GGUF", "mtp-bf16.gguf"), 0.17),
        ],
        "llama": {"slots": 4, "ctx": 12288, "think": "request", "spec": "draft-mtp"},
    },
    {
        "id": "gemma-4-e4b-qat", "name": "Gemma 4 E4B QAT (Auto Edit, one model for everything)", "runtime": "llama",
        "tasks": ["agent", "autoedit", "plan", "verify", "emphasis", "ideas", "effects", "vision", "translate"], "size_gb": 5.21,
        "languages": ["*"], "recommended": True, "license": "Apache-2.0", "family": "gemma", "generation": "4",
        "note": "The bigger brother of E2B, also trained for 4-bit (QAT): reads and writes Persian, sees pictures, hears "
                "speech, and reasons well enough to plan the edit too. With it Auto Edit uses ONE model for subtitles, "
                "planning, checking and judging pictures, so no model is swapped in the middle of a job. Larger than "
                "E2B: on an 8 GB card shared with the desktop part of it may run on the CPU.",
        "files": [
            _f("model", "llm/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf", _hf("unsloth/gemma-4-E4B-it-qat-GGUF", "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"), 4.22),
            _f("mmproj", "llm/mmproj-gemma-4-E4B-it-qat-F16.gguf", _hf("unsloth/gemma-4-E4B-it-qat-GGUF", "mmproj-F16.gguf"), 0.99),
        ],
        "llama": {"slots": 4, "ctx": 12288, "think": "request"},
    },
    {
        "id": "gemma-4-e4b", "name": "Gemma 4 E4B (text + vision)", "runtime": "llama",
        "tasks": ["verify", "emphasis", "ideas", "effects", "vision", "translate", "plan"], "size_gb": 5.15,
        "languages": ["*"], "recommended": True, "license": "Apache-2.0", "family": "gemma",
        "note": "Google's small multimodal model: 140+ languages (Persian included), reads images and video frames, "
                "Apache-2.0. The one model that does Persian proofreading and scene description.",
        "files": [
            _f("model", "llm/gemma-4-E4B-it-Q4_0.gguf", _hf("ggml-org/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_0.gguf"), 4.59),
            _f("mmproj", "llm/mmproj-gemma-4-E4B-it-Q8_0.gguf", _hf("ggml-org/gemma-4-E4B-it-GGUF", "mmproj-gemma-4-E4B-it-Q8_0.gguf"), 0.56),
        ],
        "llama": {"ctx": 12288, "think": "request"},
    },
    {
        "id": "qwen3.5-4b", "name": "Qwen3.5 4B (writing + vision)", "runtime": "llama",
        "tasks": ["agent", "verify", "emphasis", "ideas", "effects", "vision"], "size_gb": 3.61, "languages": ["*"],
        "weak_languages": ["fa"],
        "recommended": True, "license": "Apache-2.0", "family": "qwen", "generation": "3.5",
        "note": "Qwen's current small model, and the one we recommend: 2.9 GB of Unsloth Dynamic 4-bit plus a 0.7 GB "
                "projector. Better than the Qwen3 4B it replaces on every published benchmark, and unlike it it can read "
                "frames, so one model now covers writing and video understanding. In our test on real Persian speech it "
                "still left most recognition mistakes uncorrected, so use Gemma for Persian proofreading. Also the text "
                "encoder Z-Image and FLUX.2 klein need.",
        "files": [_QWEN35_4B, _QWEN35_4B_MM],
        "llama": {"ctx": 8192, "think": False},
    },
    {
        "id": "qwen3.5-2b", "name": "Qwen3.5 2B (fastest small)", "runtime": "llama",
        "tasks": ["verify", "emphasis", "ideas", "effects"], "size_gb": 1.34, "languages": ["*"],
        "recommended": False, "license": "Apache-2.0", "family": "qwen", "generation": "3.5",
        "note": "The same generation at half the size: 1.3 GB, so it stays on the GPU alongside something else and "
                "answers noticeably faster. Clear quality drop from the 4B — use it for picking highlight words and "
                "generating ideas, not for rewriting subtitles.",
        "files": [_QWEN35_2B],
        "llama": {"ctx": 8192, "think": False},
    },
    {
        "id": "qwen3.6-35b-a3b", "name": "Qwen3.6 35B-A3B (quality, slower)", "runtime": "llama", "moe": True, "active_b": 3.0,
        "tasks": ["verify", "emphasis", "ideas", "effects", "vision"], "size_gb": 23.12, "languages": ["*"],
        "recommended": False, "license": "Apache-2.0", "family": "qwen", "generation": "3.6",
        "note": "35B of parameters but only 3B run per word, so it is roughly as quick as a 4B while writing far better. "
                "It is 22 GB of weights, though: it spills into system memory and every token is slower. Worth it for "
                "subtle Persian rewriting when you can wait, not for interactive work.",
        "files": [_f("model", "llm/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
                     _hf("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"), 22.13),
                  _f("mmproj", "llm/mmproj-Qwen3.6-35B-A3B-F16.gguf",
                     _hf("unsloth/Qwen3.6-35B-A3B-GGUF", "mmproj-F16.gguf"), 0.899)],
        "llama": {"ctx": 8192, "think": False},
    },
    {
        "id": "qwen3-4b-instruct", "name": "Qwen3 4B Instruct 2507 (superseded)", "runtime": "llama",
        "tasks": ["verify", "emphasis", "ideas", "effects"], "size_gb": 2.5, "languages": ["*"], "weak_languages": ["fa"],
        "recommended": False, "license": "Apache-2.0", "family": "qwen", "generation": "3",
        "note": "Two generations behind, kept because it is the text encoder Z-Image and FLUX.2 klein need. For writing "
                "and chat, download Qwen3.5 4B instead — it scores higher on every published benchmark and can also read "
                "frames. It is text-only, so it cannot do the video-understanding job at all.",
        "files": [{**_QWEN3_4B, "role": "model"}],   # as a chat model its role is "model"; the image models use it as "llm"
        "llama": {"ctx": 8192, "think": False},
    },
    # ── Translation ───────────────────────────────────────────
    {
        "id": "hy-mt2-1.8b", "name": "Hy-MT2 1.8B (translation)", "runtime": "llama",
        "tasks": ["translate"], "size_gb": 1.13, "languages": ["*"], "recommended": True,
        "license": "Apache-2.0", "family": "hymt",
        "note": "Tencent's translation-only model, 36 languages including Persian, and still the best open one for this "
                "job. At Q4_K_M it is 1.13 GB instead of the 1.91 GB the Q8_0 build costs, with no visible loss on subtitle "
                "lines. It is a chat-style translator rather than an aligner, so the studio keeps the line count itself.",
        "files": [_f("model", "llm/Hy-MT2-1.8B-Q4_K_M.gguf", _hf("tencent/Hy-MT2-1.8B-GGUF", "Hy-MT2-1.8B-Q4_K_M.gguf"), 1.133,
                     alt=HOME_MODELS / "hy-mt2" / "Hy-MT2-1.8B-Q4_K_M.gguf")],
        "llama": {"ctx": 4096, "think": False, "temp": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05},
    },
    {
        "id": "hy-mt2-7b", "name": "Hy-MT2 7B (translation)", "runtime": "llama",
        "tasks": ["translate"], "size_gb": 4.62, "languages": ["*"], "recommended": False,
        "license": "Apache-2.0", "family": "hymt",
        "note": "Same family, larger: better with idioms and long sentences. Fits the GPU at Q4_K_M.",
        "files": [_f("model", "llm/Hy-MT2-7B-Q4_K_M.gguf", _hf("tencent/Hy-MT2-7B-GGUF", "Hy-MT2-7B-Q4_K_M.gguf"), 4.62)],
        "llama": {"ctx": 4096, "think": False, "temp": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05},
    },
    # ── Video understanding ───────────────────────────────────
    # Qwen3.5 replaced the dedicated `-VL` line: vision is now part of every model
    # in it, so Qwen3.5 4B (above) already does this job and is the default. What
    # is left here are the alternatives worth having.
    {
        "id": "qwen3-vl-4b", "name": "Qwen3-VL 4B (vision, older line)", "runtime": "llama",
        "tasks": ["vision", "ideas", "effects"], "size_gb": 3.34, "languages": ["*"], "recommended": False,
        "license": "Apache-2.0", "family": "qwen", "generation": "3",
        "note": "The last dedicated vision-only line, and the strongest of it for dense reading: Qwen reports it beating "
                "Qwen3.5 on OCR-heavy work. Superseded for general use — Qwen3.5 4B reads frames and video too — so this is "
                "only worth having if you find Qwen3.5 misses text burned into the picture. The projector here is 0.84 GB, "
                "bigger than Qwen3.5's, which is most of the price difference.",
        "files": [
            _f("model", "llm/Qwen3VL-4B-Instruct-Q4_K_M.gguf", _hf("Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q4_K_M.gguf"), 2.5),
            _f("mmproj", "llm/mmproj-Qwen3VL-4B-Instruct-F16.gguf", _hf("Qwen/Qwen3-VL-4B-Instruct-GGUF", "mmproj-Qwen3VL-4B-Instruct-F16.gguf"), 0.84),
        ],
        "llama": {"ctx": 8192, "think": False},
    },
    {
        "id": "qwen3-vl-8b", "name": "Qwen3-VL 8B (vision, for image generation)", "runtime": "llama",
        "tasks": ["vision"], "size_gb": 6.23, "languages": ["*"], "recommended": False,
        "license": "Apache-2.0", "family": "qwen", "generation": "3",
        "note": "Kept mainly because Qwen-Image-2.1 needs this exact model as its text encoder, so downloading it once "
                "gives you both. On its own it is too big for an 8 GB card and two generations behind; reach for "
                "Qwen3.5 4B for understanding frames.",
        "files": [
            {**_QWEN3VL_8B, "role": "model"},
            _f("mmproj", "llm/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf", _hf("Qwen/Qwen3-VL-8B-Instruct-GGUF", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"), 0.75),
        ],
        "llama": {"ctx": 8192, "think": False},
    },
    # ── Watching video ────────────────────────────────────────
    {
        "id": "timelens2-2b", "name": "TimeLens2 2B (watches the video)", "runtime": "llama",
        "tasks": ["watch"], "size_gb": 2.49, "languages": ["*"], "recommended": True,
        "license": "Apache-2.0", "family": "qwen", "generation": "3",
        "note": "Finds WHEN something is seen in a video (reaching for the camera, fixing clothes, looking away, holding "
                "something up) and answers in seconds. A Qwen3-VL-2B fine-tune for temporal grounding; it sees frames, "
                "not sound, so pauses and hiccups are still found by listening. About 4 GB of video memory while it runs.",
        "files": [
            _f("model", "video/TimeLens2-2B.Q6_K.gguf", _hf("mradermacher/TimeLens2-2B-GGUF", "TimeLens2-2B.Q6_K.gguf"), 1.67),
            _f("mmproj", "video/TimeLens2-2B.mmproj-f16.gguf", _hf("mradermacher/TimeLens2-2B-GGUF", "TimeLens2-2B.mmproj-f16.gguf"), 0.82),
        ],
        "llama": {"ctx": 16384, "think": False},
    },
    # ── Music ─────────────────────────────────────────────────
    {
        "id": "yue2-3b", "name": "YuE2 3B Q4 (music)", "runtime": "audiocpp",
        "tasks": ["music"], "size_gb": 3.07, "languages": ["*"], "recommended": True,
        "license": "CC BY-NC 4.0 (non-commercial)", "family": "yue2",
        "note": "The strongest open music model on SongBench (6.73 against 6.01 for ACE-Step 1.5), made for songs with a sung "
                "lyric. Here it is asked for instrumentals, and on an 8 GB card it sang anyway in about half of the test tracks, "
                "so every track is checked for a voice and made again with a new seed when one is heard; ACE-Step, if installed, "
                "takes over when it keeps singing. Makes 40 s at a time (about 12 s of work), looped to the length you ask for.",
        "files": [
            _f("model", "yue2/yue2-3b-q4_0.gguf", _hf("audio-cpp/Yue2-3B-GGUF", "yue2-3b-q4_0.gguf"), 2.67),
            _f("vae", "yue2/yue2-vae-f16.gguf", _hf("audio-cpp/Yue2-3B-GGUF", "yue2-vae-f16.gguf"), 0.27),
            _f("lora", "yue2/ar_lora_inst_v3abc.bf16.safetensors", _hf("Mothersuperior/YuE2-instrumental-cot-full-loras", "ar_lora_inst_v3abc.bf16.safetensors"), 0.14),
            _f("sidecar", "yue2/sidecars/yue2-model-config.json", _hf("audio-cpp/Yue2-3B-GGUF", "yue2-model-config.json", "sidecars"), 0.0),
            _f("sidecar", "yue2/sidecars/yue2-generation-config.json", _hf("audio-cpp/Yue2-3B-GGUF", "yue2-generation-config.json", "sidecars"), 0.0),
            _f("sidecar", "yue2/sidecars/yue2-qwen.tiktoken", _hf("audio-cpp/Yue2-3B-GGUF", "yue2-qwen.tiktoken", "sidecars"), 0.0),
            _f("sidecar", "yue2/sidecars/yue2-vae-config.json", _hf("audio-cpp/Yue2-3B-GGUF", "yue2-vae-config.json", "sidecars"), 0.0),
        ],
    },
    {
        "id": "acestep-turbo", "name": "ACE-Step 1.5 turbo (music)", "runtime": "acestep",
        "tasks": ["music"], "size_gb": 5.65, "languages": ["*"], "recommended": True,
        "license": "MIT", "family": "acestep", "synth_model": "acestep-v15-turbo-Q8_0.gguf",
        "lm_model": "acestep-5Hz-lm-1.7B-Q8_0.gguf",
        "note": "Text-to-music in a few seconds per minute of audio, 8 diffusion steps. Instrumental only here. "
                "Only one part sits in VRAM at a time, so it runs on an 8 GB card.",
        "files": [
            _ACE_VAE, _ACE_EMB,
            _f("lm", "acestep/acestep-5Hz-lm-1.7B-Q8_0.gguf", _hf(_ACE_REPO, "acestep-5Hz-lm-1.7B-Q8_0.gguf"), 1.98),
            _f("dit", "acestep/acestep-v15-turbo-Q8_0.gguf", _hf(_ACE_REPO, "acestep-v15-turbo-Q8_0.gguf"), 2.55),
        ],
    },
    {
        "id": "acestep-turbo-lite", "name": "ACE-Step 1.5 turbo lite (music)", "runtime": "acestep",
        "tasks": ["music"], "size_gb": 3.28, "languages": ["*"], "recommended": False,
        "license": "MIT", "family": "acestep", "synth_model": "acestep-v15-turbo-Q4_K_M.gguf",
        "lm_model": "acestep-5Hz-lm-0.6B-Q8_0.gguf",
        "note": "Smaller 4-bit DiT and the 0.6B planner: about half the download, slightly less detail.",
        "files": [
            _ACE_VAE, _ACE_EMB,
            _f("lm", "acestep/acestep-5Hz-lm-0.6B-Q8_0.gguf", _hf(_ACE_REPO, "acestep-5Hz-lm-0.6B-Q8_0.gguf"), 0.71),
            _f("dit", "acestep/acestep-v15-turbo-Q4_K_M.gguf", _hf(_ACE_REPO, "acestep-v15-turbo-Q4_K_M.gguf"), 1.45),
        ],
    },
    # ── Images ────────────────────────────────────────────────
    {
        "id": "z-image-turbo", "name": "Z-Image Turbo Q4 (images)", "runtime": "sd",
        "tasks": ["image"], "size_gb": 6.7, "languages": ["en", "zh"], "recommended": True,
        "license": "Apache-2.0", "family": "z-image", "steps": 8, "cfg": 1.0,
        "note": "6B image model distilled to 8 steps: the fastest good-looking option here. The Q4 DiT plus the "
                "Qwen3-4B encoder stay under 7 GB and offload to RAM while the GPU is busy.",
        "files": [
            _f("diffusion", "image/z-image-turbo/z_image_turbo-Q4_K.gguf", _hf("leejet/Z-Image-Turbo-GGUF", "z_image_turbo-Q4_K.gguf"), 3.86),
            _f("vae", "image/z-image-turbo/ae.safetensors", _hf("Comfy-Org/z_image_turbo", "ae.safetensors", "split_files/vae"), 0.34),
            _QWEN3_4B,
        ],
    },
    {
        "id": "qwen-image-2.1", "name": "Qwen-Image 2.1 Q4 (images)", "runtime": "sd",
        "tasks": ["image"], "size_gb": 9.9, "languages": ["en", "zh"], "recommended": False,
        "license": "Apache-2.0", "family": "qwen-image-2.1", "steps": 20, "cfg": 6.0,
        "note": "7B generator with native 2K output and strong text rendering, using Qwen3-VL-8B as its text "
                "encoder. Needs RAM offloading on 8 GB cards, so each image takes longer; large download.",
        "files": [
            _f("diffusion", "image/qwen-image-2.1/qwen_image_2.1-Q4_K.gguf", _hf("leejet/Qwen-Image-2.1-GGUF", "qwen_image_2.1-Q4_K.gguf"), 4.2),
            _f("vae", "image/qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors", _hf("Comfy-Org/Qwen-Image-2.1", "qwen_image_2.1_vae_bf16.safetensors", "vae"), 0.68),
            _QWEN3VL_8B,
        ],
    },
    {
        "id": "qwen-image-2.1-turbo", "name": "Qwen-Image 2.1 Turbo Q4 (images, 8 steps)", "runtime": "sd",
        "tasks": ["image"], "size_gb": 9.91, "languages": ["en", "zh"], "recommended": True,
        "license": "Qwen research (non-commercial)", "family": "qwen-image-2.1-turbo", "steps": 8, "cfg": 1.0,
        # Qwen's own schedule for this checkpoint (`sample_sigmas` in its model_index.json), plus the final 0.
        "sigmas": "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0",
        "note": "Qwen's official few-step version of Qwen-Image 2.1: 8 steps instead of 40 and no guidance pass, so about five "
                "times faster than the full model with close to the same picture quality, and it edits pictures too. Unsloth's "
                "Dynamic Q4_K_M weights keep the card under 6 GB. Non-commercial licence: fine for personal and educational videos.",
        "files": [
            _f("diffusion", "image/qwen-image-2.1-turbo/qwen-image-2.1-turbo-Q4_K_M.gguf",
               _hf("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf"), 4.2),
            _f("vae", "image/qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors", _hf("Comfy-Org/Qwen-Image-2.1", "qwen_image_2.1_vae_bf16.safetensors", "vae"), 0.68),
            _QWEN3VL_8B,
        ],
    },
    {
        "id": "flux2-klein-4b", "name": "FLUX.2 klein 4B Q4 (images)", "runtime": "sd",
        "tasks": ["image"], "size_gb": 5.3, "languages": ["en"], "recommended": False,
        "license": "Apache-2.0", "family": "flux2-klein", "steps": 4, "cfg": 1.0,
        "note": "4B model that needs only 4 steps; the smallest of the three.",
        "files": [
            _f("diffusion", "image/flux2-klein/flux-2-klein-4b-Q4_0.gguf", _hf("leejet/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_0.gguf"), 2.46),
            _f("vae", "image/flux2-klein/flux2-vae.safetensors", _hf("Comfy-Org/flux2-dev", "flux2-vae.safetensors", "split_files/vae"), 0.34),
            _QWEN3_4B,
        ],
    },
    {
        "id": "flux3-klein", "name": "FLUX.3 Image Klein UD-Q4_K_XL (images, 8-16 steps)", "runtime": "sd",
        "tasks": ["image"], "size_gb": 6.77, "languages": ["en"], "recommended": False,
        "license": "FLUX Kommunity License (non-commercial; commercial output only for Qualifying Users)",
        # `steps` is the full schedule (high and ultra pictures); `steps_by_quality` shortens it for drafts and standard pictures and
        # `quick_steps` is what a chat picture uses. On this card at 768 x 768: 16 steps 17.9 s, 12 steps 13.6 s, 8 steps 9.5 s, and
        # the 8-step picture shows the same scene as the 16-step one from the same seed. The server takes the step count per picture.
        "family": "flux3-klein", "steps": 16, "cfg": 1.0, "quick_steps": 8,
        "steps_by_quality": {"draft": 8, "standard": 12, "high": 16, "ultra": 16},
        "note": "Black Forest Labs' newest small model (5.6B): text to picture, and picture editing, in one model, with text drawn "
                "inside the picture. Unsloth's Dynamic Q4_K_XL, 3.9 GB: the layers that matter most keep more bits than in a plain "
                "Q4_K. Qwen3-VL 4B is its text encoder (2.5 GB) and the FLUX.2 picture decoder finishes the picture. Up to 16 steps "
                "(8 for a quick one: about twice as fast as Qwen-Image Turbo for a picture as good), so slower than the 4-step "
                "FLUX.2 klein. It wants a full scene description as the prompt, not a few words. Not the "
                "NVFP4 build: that one is packaged for NVIDIA's own loader, which the studio's engine cannot read.",
        "files": [
            _f("diffusion", "image/flux3-klein/flux-3-image-klein-UD-Q4_K_XL.gguf",
               _hf("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-UD-Q4_K_XL.gguf"), 3.93),
            _f("vae", "image/flux2-klein/flux2-vae.safetensors", _hf("Comfy-Org/flux2-dev", "flux2-vae.safetensors", "split_files/vae"), 0.34),
            _QWEN3VL_4B,
        ],
    },
]

# Engines that ship as a zip: unpacked into `engines/<name>` after download.
# `check` is a glob (relative to the project) that must match once installed.
CATALOG += [
    {
        "id": "deepfilternet3", "name": "DeepFilterNet3 noise remover", "runtime": "dsp", "tasks": ["denoise"],
        "size_gb": 0.036, "languages": ["*"], "recommended": True, "license": "MIT / Apache-2.0", "family": "denoise",
        "note": "2M-parameter speech denoiser that runs on the CPU (about 13x faster than real time, no video memory). "
                "Removes hiss, hum, fans and room noise from phone recordings and keeps the voice natural.",
        "place_to": "engines/deepfilter/deep-filter", "check": "engines/deepfilter/deep-filter", "binaries": ["deep-filter"],
        "files": [_f("binary", "_archives/deep-filter",
                     "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl", 0.0364)],
    },
    {
        "id": "realesrgan-ncnn", "name": "Real-ESRGAN AI upscaler", "runtime": "ncnn", "tasks": ["improve"],
        "size_gb": 0.047, "languages": ["*"], "recommended": True, "license": "BSD-3-Clause", "family": "upscale",
        "note": "Enlarges small or soft video with AI-drawn detail (2x to 4x). Runs on any GPU through Vulkan; tiny download.",
        "extract_to": "engines/realesrgan", "check": "engines/realesrgan/realesrgan-ncnn-vulkan", "binaries": ["realesrgan-ncnn-vulkan"],
        "files": [_f("archive", "_archives/realesrgan.zip",
                     "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip", 0.047)],
    },
    {
        "id": "rife-ncnn", "name": "RIFE frame interpolation", "runtime": "ncnn", "tasks": ["improve"],
        "size_gb": 0.431, "languages": ["*"], "recommended": True, "license": "MIT", "family": "interpolate",
        "note": "Invents the in-between frames: smoother 60 fps motion, or clean slow motion. Runs through Vulkan.",
        "extract_to": "engines/rife", "check": "engines/rife/**/rife-ncnn-vulkan", "binaries": ["rife-ncnn-vulkan"],
        "files": [_f("archive", "_archives/rife.zip",
                     "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip", 0.431)],
    },
]

# Engines, helper models and things built on this computer (ai/tools.py): llama.cpp, stable-diffusion.cpp, ffmpeg, the BG Replace
# and voice models, the speaker engine, the thinking-sound detector and the music engines.
CATALOG += tools.entries()

TASK_OF_RUNTIME = {"llama": "text", "whisper": "speech", "sherpa": "speech", "acestep": "music", "audiocpp": "music", "sd": "image", "ncnn": "improve", "dsp": "audio",
                   "tool": "engine", "onnx": "helper"}

# Written into a folder this studio unpacked an engine into: only such a folder is deleted by `remove` (a folder someone built by
# hand, like engines/sd.cpp/build/bin, is never touched).
OWN_MARK = ".unpacked-by-videostudio"


# ─────────────────────────────────────────────────────────────
# Lookup
# ─────────────────────────────────────────────────────────────
def file_path(entry: Dict[str, Any], spec: Dict[str, Any]) -> Path:
    """Where this file lives: the project folder, or the `alt` location if only that exists."""
    primary = MODELS_DIR / spec["path"]
    if primary.exists() or not spec.get("alt"):
        return primary
    alt = Path(spec["alt"])
    return alt if alt.exists() else primary


def paths(entry: Dict[str, Any]) -> Dict[str, Path]:
    """Role -> absolute path (the first file of a role wins)."""
    out: Dict[str, Path] = {}
    for spec in entry["files"]:
        out.setdefault(spec["role"], file_path(entry, spec))
    return out


def _complete(spec: Dict[str, Any]) -> bool:
    """Is this file fully on disk?

    Present is not enough: a download cut off by another tool leaves a file
    under its final name. Files are therefore also compared with the size in
    the catalog (97% tolerance, as those sizes are rounded); tiny helper files
    declared as 0 GB only need to exist.
    """
    p = file_path({}, spec)
    if not p.exists() or p.with_name(p.name + ".part").exists():
        return False
    want = spec["size_gb"] * 1e9
    return want < 1e7 or p.stat().st_size >= want * 0.97


def is_installed(entry: Dict[str, Any]) -> bool:
    check = entry.get("check")
    if check:  # engines: the unpacked (or built) program is the proof; a list of globs must all match
        globs = [check] if isinstance(check, str) else check
        return all(any(p.is_file() for p in ROOT.glob(g)) for g in globs)
    return all(_complete(spec) for spec in entry["files"])


def custom_models() -> List[Dict[str, Any]]:
    """Text GGUFs the user dropped into models/ai/llm that the catalog doesn't know."""
    known = {Path(s["path"]).name for e in CATALOG for s in e["files"]}
    out: List[Dict[str, Any]] = []
    folder = MODELS_DIR / "llm"
    if not folder.is_dir():
        return out
    for gguf in sorted(folder.glob("*.gguf")):
        if gguf.name in known or gguf.name.startswith("mmproj"):
            continue
        mm = next(iter(sorted(folder.glob(f"mmproj*{gguf.stem.split('-')[0]}*.gguf"))), None)
        files = [{"role": "model", "path": f"llm/{gguf.name}", "url": "", "size_gb": round(gguf.stat().st_size / 1e9, 2), "alt": ""}]
        if mm:
            files.append({"role": "mmproj", "path": f"llm/{mm.name}", "url": "", "size_gb": 0.0, "alt": ""})
        out.append({
            "id": "custom:" + gguf.name, "name": gguf.stem, "runtime": "llama", "tasks": ["verify", "emphasis", "ideas", "effects"],
            "size_gb": files[0]["size_gb"], "languages": ["*"], "recommended": False, "license": "", "family": "custom",
            "note": "Your own GGUF file from models/ai/llm.", "files": files, "llama": {"ctx": 8192, "think": False}, "custom": True,
        })
    return out


EXTERNAL_REGISTRY = MODELS_DIR / "external_models.json"
_external: Dict[str, Any] = {"stamp": None, "models": []}

TEXT_TASKS = ("verify", "emphasis", "ideas", "effects", "translate", "plan", "thumbtext", "agent")
SEEING_TASKS = ("vision", "autoedit")


def external_models() -> List[Dict[str, Any]]:
    """Models other programs keep on this computer (LM Studio, Ollama, llama.cpp, Jan, the Hugging Face cache, folders the
    person added). The Rust server finds them (ai/discover.rs) and writes `external_models.json`; this only reads it, and
    only again when the file changed. Entries whose files have gone are left out."""
    try:
        stamp = EXTERNAL_REGISTRY.stat().st_mtime_ns
    except OSError:
        return []
    if _external["stamp"] != stamp:
        try:
            import json
            models = json.loads(EXTERNAL_REGISTRY.read_text()).get("models", [])
        except Exception:  # noqa: BLE001 - a half-written file is read again on the next change
            models = []
        _external.update(stamp=stamp, models=models if isinstance(models, list) else [])
    return [e for e in _external["models"] if all(Path(f["path"]).is_file() for f in e.get("files", []))]


def widen_tasks(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The entry with every task its abilities allow (the same rule as `widen_tasks` in ai/catalog.rs).

    Whoever installed a model guessed its tasks; what it can do follows from what it is. Any chat model reads and writes
    text, so it can serve every text task; one with a vision projector can also look at pictures, which Auto Edit and the
    vision tasks need. Specialists keep their one job: a translator is not a proofreader, and the video model answers in
    seconds of film."""
    if entry.get("runtime") != "llama":
        return entry
    declared = list(entry.get("tasks", []))
    if all(t == "translate" for t in declared) or all(t == "watch" for t in declared):
        return entry
    sees = any(f.get("role") == "mmproj" for f in entry.get("files", []))
    wanted = TEXT_TASKS + (SEEING_TASKS if sees else ())
    extra = [t for t in wanted if t not in declared]
    return {**entry, "tasks": declared + extra} if extra else entry


def tune_llama(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The entry with the number of questions its server answers at once (`llama.slots`) set when it names none (the same rule as
    `tune_llama` in ai/catalog.rs). A dense chat model of 9-14 billion parameters that is split between the card and RAM answers
    four at a time: the Gemma 4 12B measured here judges 24 words in 13.2 s one at a time, 9.9 s two at a time and 8.2 s four at a time,
    with the same memory (the slots share one context pool)."""
    if entry.get("runtime") != "llama" or "slots" in (entry.get("llama") or {}):
        return entry
    facts = entry.get("abilities") or {}
    params = float(facts.get("params_b") or 0.0)
    if facts.get("moe") or entry.get("moe") or not 9.0 <= params <= 14.0:
        return entry
    return {**entry, "llama": {**(entry.get("llama") or {}), "slots": 4}}


def hears(entry: Dict[str, Any]) -> bool:
    """Can the model take sound as input? Known exactly for models whose projector was read (`abilities.audio`); for the
    curated Gemma 4 E2B/E4B it is their projector's audio encoder; every other model is taken as deaf."""
    abilities = entry.get("abilities")
    if isinstance(abilities, dict) and "audio" in abilities:
        return bool(abilities["audio"])
    return entry.get("family") == "gemma" and str(entry.get("generation", "")) == "4" and any(f.get("role") == "mmproj" for f in entry.get("files", []))


def all_entries() -> List[Dict[str, Any]]:
    """The curated list, the user's own GGUF files, Hugging Face installs and models found from other programs, each with
    the tasks its abilities allow.

    `install` imports this module, so it is imported here (lazily) rather than
    at the top: the two would otherwise import each other on startup.
    """
    from . import install
    return [tune_llama(widen_tasks(e)) for e in CATALOG + custom_models() + install.entries() + external_models()]


def get(model_id: str) -> Optional[Dict[str, Any]]:
    for entry in all_entries():
        if entry["id"] == model_id:
            return entry
    return None


def for_task(task: str, installed_only: bool = True) -> List[Dict[str, Any]]:
    return [e for e in all_entries() if task in e["tasks"] and (is_installed(e) or not installed_only)]


def speaks(entry: Dict[str, Any], language: str) -> bool:
    """Can this model be trusted with `language`? False for unlisted languages and for ones tested as weak."""
    code = (language or "").split("-")[0]
    if code and code in entry.get("weak_languages", []):
        return False
    langs = entry.get("languages", ["*"])
    return "*" in langs or not language or language == "auto" or code in langs


# ─────────────────────────────────────────────────────────────
# What the UI shows
# ─────────────────────────────────────────────────────────────
def status() -> Dict[str, Any]:
    prof = machine.profile(str(MODELS_DIR))
    jobs = {j["id"]: j for j in download.active()}
    items = []
    from . import runtimes

    for e in all_entries():
        installed = is_installed(e)
        # A llama.cpp built or installed some other way (~/llama.cpp, a package) does the same job: shown as there, never deleted.
        # A model found in another program's folder carries its own external flag and the app it belongs to.
        external = bool(e.get("external")) or (e["id"] == "llama-engine" and not installed and bool(runtimes.llama_server_bin()))
        installed = installed or external
        # Only the files still missing count towards what a download will cost.
        missing_gb = 0.0 if installed else round(sum(s["size_gb"] for s in e["files"] if not _complete(s) or e.get("check")), 2)
        items.append({
            **{k: e[k] for k in ("id", "name", "runtime", "tasks", "size_gb", "languages", "recommended", "license", "note")},
            "moe": bool(e.get("moe")), "active_b": e.get("active_b"), "custom": bool(e.get("custom")), "build": bool(e.get("build")), "external": external,
            "installed": installed, "missing_gb": missing_gb,
            "fit": machine.fit(e["size_gb"], bool(e.get("moe")), prof) if e["runtime"] in ("llama", "sd") else "gpu",
            "download": jobs.get(e["id"]),
            **({"external_app": e["external_app"]} if e.get("external_app") else {}),
        })
    return {"machine": prof, "models": items}


def install(model_id: str) -> Dict[str, Any]:
    """Start downloading whatever is missing for one model."""
    entry = get(model_id)
    if not entry or entry.get("custom"):
        raise KeyError("Unknown model")
    if entry.get("place_to"):
        dest = ROOT / entry["place_to"]
        todo = [] if is_installed(entry) else [(entry["files"][0]["url"], dest)]
        if not todo:
            return {"id": model_id, "state": "done", "percent": 100.0, "files": [], "total_bytes": 0, "done_bytes": 0, "speed": 0, "error": ""}
        return download.start(model_id, todo, after=lambda: dest.chmod(0o755))
    if entry.get("build"):
        if is_installed(entry):
            return {"id": model_id, "state": "done", "percent": 100.0, "files": [], "total_bytes": 0, "done_bytes": 0, "speed": 0, "error": ""}
        missing = tools.missing_needs(entry)
        if missing:
            raise ValueError(f"{entry['name']} has to be built on this computer and needs {', '.join(missing)}: " + _install_hint(missing))
        env = {"UV": tools.uv_bin() or "uv"}
        return download.start_command(model_id, entry["build"], cwd=ROOT, env=env, after=lambda: _built(entry))
    if entry.get("check") and is_installed(entry):
        todo = []
    elif entry.get("check"):
        # Archives are deleted once unpacked, so they are always fetched; plain files only when missing.
        todo = [(s["url"], MODELS_DIR / s["path"]) for s in entry["files"] if s["role"] == "archive" or not _complete(s)]
    else:
        todo = [(s["url"], MODELS_DIR / s["path"]) for s in entry["files"] if not _complete(s)]
    if not todo:
        return {"id": model_id, "state": "done", "percent": 100.0, "files": [], "total_bytes": 0, "done_bytes": 0, "speed": 0, "error": ""}
    return download.start(model_id, todo, after=(lambda: _unpack(entry)) if entry.get("extract_to") else None)


def _install_hint(missing: List[str]) -> str:
    """How to get the programs a build needs, in the words of this computer's package manager."""
    import shutil as _sh

    names = {"c++": "a C++ compiler", "uv": "uv (https://docs.astral.sh/uv)"}
    pkgs = {"apt": {"c++": "build-essential"}, "dnf": {"c++": "gcc-c++"}, "pacman": {"c++": "base-devel"}, "zypper": {"c++": "gcc-c++"}}
    for pm, cmd in (("apt", "sudo apt install"), ("dnf", "sudo dnf install"), ("pacman", "sudo pacman -S"), ("zypper", "sudo zypper install")):
        if _sh.which(pm) or (pm == "apt" and _sh.which("apt-get")):
            wanted = [pkgs[pm].get(m, m) for m in missing if m != "uv"]
            extra = " and uv (https://docs.astral.sh/uv)" if "uv" in missing else ""
            return (f"install them with: {cmd} {' '.join(wanted)}" if wanted else "install") + extra + ", then press the button again."
    return "install " + ", ".join(names.get(m, m) for m in missing) + ", then press the button again."


def _built(entry: Dict[str, Any]) -> None:
    if not is_installed(entry):
        raise RuntimeError("The build finished but its result was not found; the log above says why")


def _unpack(entry: Dict[str, Any]) -> None:
    """Unpack an engine's archives (zip, tar.gz, tar.xz) into its folder, refusing paths that escape it, then make programs
    runnable. Plain model files of the same entry stay where they were downloaded."""
    import tarfile
    import zipfile

    target = (ROOT / entry["extract_to"]).resolve()
    target.mkdir(parents=True, exist_ok=True)

    def inside(name: str) -> None:
        dest = (target / name).resolve()
        if target != dest and target not in dest.parents:
            raise RuntimeError("The archive contains an unsafe path")

    for spec in entry["files"]:
        if spec["role"] != "archive":
            continue
        archive = MODELS_DIR / spec["path"]
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    inside(info.filename)
                zf.extractall(target)
        else:
            with tarfile.open(archive) as tf:
                for member in tf.getmembers():
                    inside(member.name)
                    # A link may only point inside the folder too (the libraries link to their versioned files).
                    if member.issym():
                        inside(str(Path(member.name).parent / member.linkname))
                    elif member.islnk():
                        inside(member.linkname)
                if hasattr(tarfile, "data_filter"):     # Python 3.12+: the paths were checked above
                    tf.extractall(target, filter="fully_trusted")
                else:
                    tf.extractall(target)
        archive.unlink(missing_ok=True)
    beside = entry.get("libs_beside")
    if beside:
        import shutil as _sh

        home = next((p.parent for p in target.glob(f"**/{beside}")), None)
        if home is not None:
            for folder in [p for p in target.iterdir() if p.is_dir() and p != home and home not in p.parents and p not in home.parents]:
                for lib in folder.rglob("*"):
                    if lib.is_file() or lib.is_symlink():
                        lib.replace(home / lib.name)
                _sh.rmtree(folder, ignore_errors=True)
    for name in entry.get("binaries", []):
        for program in target.glob(f"**/{name}"):
            program.chmod(0o755)
    (target / OWN_MARK).write_text(entry["id"], encoding="utf-8")
    if not is_installed(entry):
        raise RuntimeError("The engine was unpacked but its program was not found")
    if entry["id"] == "ffmpeg-static":
        tools.activate()
    if entry["id"] == "llama-engine":
        from . import runtimes

        runtimes.forget_llama_bin()


def remove(model_id: str) -> int:
    """Delete this model's files, except ones another installed model still needs."""
    entry = get(model_id)
    if not entry or entry.get("custom"):
        raise KeyError("Unknown model")
    if entry.get("installed_from") == "huggingface":
        from . import install
        return install.remove(model_id)["freed_bytes"]
    if entry.get("place_to"):
        target = ROOT / entry["place_to"]
        size = target.stat().st_size if target.exists() else 0
        target.unlink(missing_ok=True)
        return size
    freed = 0
    if entry.get("extract_to"):
        import shutil as _sh

        folder = (ROOT / entry["extract_to"]).resolve()
        if (folder / OWN_MARK).is_file() and (ROOT / "engines").resolve() in folder.parents:
            freed += sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
            _sh.rmtree(folder)
    in_use = {s["path"] for e in all_entries() if e["id"] != model_id and is_installed(e) for s in e["files"]}
    for spec in entry["files"]:
        target = MODELS_DIR / spec["path"]
        if spec["path"] in in_use or not target.exists():
            continue
        freed += target.stat().st_size
        target.unlink()
    return freed
