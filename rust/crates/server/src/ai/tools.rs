//! The engines and helper models the studio downloads for itself (a port of `backend/ai/tools.py`): catalog entries
//! like any model, so the AI Models tab can show and fetch them and first-time setup can offer them all at once.
//!
//! Three kinds of entries:
//! * archive: a ready-made program from the project's own release, unpacked into `extract_to`; `check` is a glob (or a
//!   list of globs that must all match) proving it is there;
//! * files: plain model files under models/ai/<path>;
//! * build: no ready-made download exists; `build` is a bash script run on this computer, `needs` the programs it uses.
//!
//! Which build of an engine is offered depends on the machine: llama.cpp gets the CUDA 13.4 build with a driver for
//! CUDA 13.4+, the CUDA 12.8 build with 12.8+, else the Vulkan build (which also runs on the processor);
//! stable-diffusion.cpp gets the Vulkan build with any card, else the processor build. Versions are pinned.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::machine;

const GH: &str = "https://github.com";
const HF: &str = "https://huggingface.co";
const LLAMA_TAG: &str = "b12054";
const SD_TAG: &str = "master-948-228c707";
const SD_COMMIT: &str = "228c707";
const FFMPEG_ASSET: &str = "ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz";
const NEMO_SPEECH: &str = "0.2.0";

fn file(role: &str, path: &str, url: &str, size_gb: f64) -> Value {
    json!({"role": role, "path": path, "url": url, "size_gb": size_gb, "alt": ""})
}

/// A download that is unpacked and then deleted (it waits in models/ai/_archives meanwhile).
fn archive(name: &str, url: &str, size_gb: f64) -> Value {
    file("archive", &format!("_archives/{name}"), url, size_gb)
}

fn llama() -> Value {
    let cuda = machine::cuda_driver_version();
    let base = format!("{GH}/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}");
    let (files, how) = if cuda >= 12.8 {
        let (flavour, sizes) = if cuda >= 13.4 { ("cuda-13.4", (0.164, 0.440)) } else { ("cuda-12.8", (0.183, 0.594)) };
        (
            vec![
                archive(&format!("llama-{flavour}.tar.gz"), &format!("{base}/llama-{LLAMA_TAG}-bin-ubuntu-{flavour}-x64.tar.gz"), sizes.0),
                archive(
                    &format!("cudart-{flavour}.tar.gz"),
                    &format!("{base}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-{flavour}-x64.tar.gz"),
                    sizes.1,
                ),
            ],
            format!("the CUDA build for your NVIDIA card (with the CUDA {} libraries, so nothing else is needed)", &flavour[5..]),
        )
    } else if machine::any_gpu() {
        (
            vec![archive("llama-vulkan.tar.gz", &format!("{base}/llama-{LLAMA_TAG}-bin-ubuntu-vulkan-x64.tar.gz"), 0.036)],
            "the Vulkan build: it uses an AMD, Intel or older NVIDIA card through Vulkan, and the processor when there is none".to_owned(),
        )
    } else {
        (
            vec![archive("llama-cpu.tar.gz", &format!("{base}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"), 0.023)],
            "the processor build, which does not require a Vulkan driver".to_owned(),
        )
    };
    let size = crate::util::py_round(crate::util::py_sum(files.iter().map(|f| f["size_gb"].as_f64().unwrap_or(0.0))), 3);
    json!({
        "id": "llama-engine", "name": "AI engine (llama.cpp)", "runtime": "tool", "tasks": ["engine"],
        "size_gb": size, "languages": ["*"], "recommended": true, "license": "MIT", "family": "engine",
        "note": format!("Runs every chat and vision model of the studio (Auto Edit, subtitle checks, ideas, translation). This is {how}. Release {LLAMA_TAG}."),
        "extract_to": "engines/llama", "check": "engines/llama/**/llama-server", "binaries": ["llama-server"], "files": files,
        "libs_beside": "llama-server",
    })
}

fn sd() -> Value {
    let gpu = machine::any_gpu();
    let suffix = if gpu { "-vulkan" } else { "" };
    let url = format!(
        "{GH}/leejet/stable-diffusion.cpp/releases/download/{SD_TAG}/sd-master-{SD_COMMIT}-bin-Linux-Ubuntu-24.04-x86_64{suffix}.zip"
    );
    let size = if gpu { 0.037 } else { 0.026 };
    let note = format!(
        "Paints the AI pictures (Create tab, Auto Edit pictures, BG Replace backgrounds). {}",
        if gpu {
            "Vulkan build: runs on your graphics card."
        } else {
            "Processor build: no graphics card was found, so pictures are slow."
        }
    );
    json!({
        "id": "sd-engine", "name": "Picture engine (stable-diffusion.cpp)", "runtime": "tool", "tasks": ["engine"],
        "size_gb": size, "languages": ["*"], "recommended": true, "license": "MIT", "family": "engine", "note": note,
        "extract_to": "engines/sd.cpp/build/bin", "check": "engines/sd.cpp/build/bin/sd-cli", "binaries": ["sd-cli", "sd-server"],
        "files": [archive(&format!("sd{}.zip", if gpu { suffix } else { "-cpu" }), &url, size)],
    })
}

fn filler_script() -> &'static str {
    concat!(
        "WORK=\"engines/_build/filler\"\n",
        "echo \"@@step 1 Making a separate Python for the conversion\"\n",
        "\"$UV\" venv --python 3.11 \"$WORK/venv\"\n",
        "echo \"@@step 2 Installing PyTorch for the processor and transformers (about 1 GB)\"\n",
        "\"$UV\" pip install --python \"$WORK/venv/bin/python\" torch --index-url https://download.pytorch.org/whl/cpu\n",
        "\"$UV\" pip install --python \"$WORK/venv/bin/python\" \"transformers==4.57.6\" \"huggingface_hub<1.0\" onnx onnxruntime safetensors numpy\n",
        "echo \"@@step 3 Downloading the model (2.3 GB) and converting it\"\n",
        "\"$WORK/venv/bin/python\" scripts/export_filled_pause.py\n",
        "echo \"@@step 4 Cleaning up\"\n",
        "rm -rf \"$WORK\"\n",
    )
}

/// Every engine entry, with the builds chosen for this machine (tools.entries).
pub fn entries() -> Vec<Value> {
    let nemo = format!("{GH}/NVIDIA/NeMo-Speech.cpp/releases/download/v{NEMO_SPEECH}/nemo-speech-{NEMO_SPEECH}-linux-x86_64-cpu.tar.gz");
    vec![
        llama(),
        sd(),
        json!({
            "id": "ffmpeg-static", "name": "ffmpeg (video tools)", "runtime": "tool", "tasks": ["engine"],
            "size_gb": 0.150, "languages": ["*"], "recommended": false, "license": "GPL-3.0", "family": "engine",
            "note": "A complete ffmpeg 8.1 with every encoder the studio uses (x264, x265, SVT-AV1, NVENC) and libass for subtitles. Only needed when the system's ffmpeg is missing or was built without libass; once downloaded it is used instead of it.",
            "extract_to": "engines/ffmpeg", "check": "engines/ffmpeg/*/bin/ffmpeg", "binaries": ["ffmpeg", "ffprobe"],
            "files": [archive("ffmpeg.tar.xz", &format!("{GH}/BtbN/FFmpeg-Builds/releases/download/latest/{FFMPEG_ASSET}"), 0.150)],
        }),
        json!({
            "id": "subject-models", "name": "Subject tools (BG Replace, Relight, framing)", "runtime": "onnx", "tasks": ["subject"],
            "size_gb": 0.109, "languages": ["*"], "recommended": true, "license": "Apache-2.0 / BRIA non-commercial / AGPL-3.0", "family": "subject",
            "note": "Small models that run on the processor: MODNet and RMBG-1.4 cut the presenter out for BG Replace and Relight, SlimSAM finds the things you click in 'Tune what stays' and the blank spots for picture lettering, and YOLO26 pose finds the face so Auto Edit's push-ins aim at it. RMBG-1.4 is for non-commercial use.",
            "files": [
                file("person", "subject/modnet_fp16.onnx", &format!("{HF}/Xenova/modnet/resolve/main/onnx/model_fp16.onnx"), 0.0130),
                file("scene", "subject/rmbg14_int8.onnx", &format!("{HF}/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx"), 0.0444),
                file("sam_encoder", "subject/slimsam_encoder.onnx", &format!("{HF}/Xenova/slimsam-77-uniform/resolve/main/onnx/vision_encoder.onnx"), 0.0233),
                file("sam_decoder", "subject/slimsam_decoder.onnx", &format!("{HF}/Xenova/slimsam-77-uniform/resolve/main/onnx/prompt_encoder_mask_decoder.onnx"), 0.0166),
                file("pose", "subject/yolo_pose_nano.onnx", &format!("{HF}/onnx-community/yolo26n-pose-ONNX/resolve/main/onnx/model.onnx"), 0.0121),
            ],
        }),
        json!({
            "id": "voice-models", "name": "Only-my-voice models", "runtime": "onnx", "tasks": ["voice"],
            "size_gb": 0.131, "languages": ["*"], "recommended": true, "license": "Apache-2.0 / CC-BY-4.0", "family": "voice",
            "note": "Take other people's voices out of your recording (Auto Edit, Sound): MossFormer2 splits two talking voices apart and NVIDIA TitaNet-small says which of them is you. Both run on the processor.",
            "files": [
                file("separator", "voice/mossformer2-ss-16k.int8.onnx", &format!("{HF}/ipsilondev/MossFormer2-SS-16K-ONNX/resolve/main/model.int8.onnx"), 0.0909),
                file("voiceprint", "voice/nemo_en_titanet_small.onnx", &format!("{GH}/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx"), 0.0403),
            ],
        }),
        json!({
            "id": "speaker-engine", "name": "Who is speaking (NeMo-Speech + Nemotron diarization)", "runtime": "onnx", "tasks": ["speakers"],
            "size_gb": 0.114, "languages": ["*"], "recommended": false, "license": "Apache-2.0 / NVIDIA Open Model", "family": "speakers",
            "note": "Tells speakers apart in a recording with several people, so subtitles and cuts can follow who is talking. NVIDIA's own native runtime on the processor, no Python packages.",
            "extract_to": "engines/nemo-speech", "binaries": ["nemo-speech"],
            "check": ["engines/nemo-speech/*/bin/nemo-speech", "models/ai/ears/Nemotron-3-Diarization.q8_0.gguf"],
            "files": [
                archive("nemo-speech.tar.gz", &nemo, 0.0067),
                file("model", "ears/Nemotron-3-Diarization.q8_0.gguf", &format!("{HF}/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf"), 0.107),
            ],
        }),
        json!({
            "id": "filler-detector", "name": "Thinking-sound detector (umm / emm)", "runtime": "tool", "tasks": ["engine"],
            "size_gb": 3.5, "languages": ["*"], "recommended": false, "license": "Apache-2.0", "family": "ear",
            "note": "Hears 'umm', 'emm' and 'eee' in any language so they can be cut, even when the subtitles left them out. The model (classla/wav2vecbert2-filledPause) is published only for PyTorch, so it is converted here once: about 3.5 GB is downloaded and 0.6 GB stays. Takes 10-20 minutes. Without it pauses and repeats are still cut.",
            "check": "models/ai/ears/filledpause-w2vbert-int8.onnx", "build": filler_script(), "needs": ["uv"], "files": [],
        }),
        json!({
            "id": "music-engine", "name": "ACE-Step music engine", "runtime": "tool", "tasks": ["engine"],
            "size_gb": 0.5, "languages": ["*"], "recommended": false, "license": "MIT", "family": "engine",
            "note": "Builds the local ACE-Step synthesizer for Create, Auto Edit and Assistant. Needs git, cmake and a C++ compiler. The CUDA toolkit enables NVIDIA acceleration when available.",
            "check": "engines/acestep.cpp/build/ace-server",
            "build": "echo \"@@step 1 Building the ACE-Step music engine (several minutes)\"\nbash scripts/setup_ai_engines.sh ace\n", "needs": ["git", "cmake", "c++"], "files": [],
        }),
        json!({
            "id": "yue-music-engine", "name": "YuE2 music engine", "runtime": "tool", "tasks": ["engine"],
            "size_gb": 0.5, "languages": ["*"], "recommended": false, "license": "MIT", "family": "engine",
            "note": "Builds the optional YuE2 runtime. Its model weights have separate non-commercial terms.",
            "check": "engines/audio.cpp/build/*/bin/audiocpp_cli",
            "build": "echo \"@@step 1 Building the YuE2 music engine (several minutes)\"\nbash scripts/setup_ai_engines.sh yue\n", "needs": ["git", "cmake", "c++"], "files": [],
        }),
    ]
}

/// A program on PATH (shutil.which).
pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let names: Vec<std::ffi::OsString> = if cfg!(windows) {
        let mut n = vec![std::ffi::OsString::from(name)];
        for ext in ["exe", "cmd", "bat"] {
            n.push(std::ffi::OsString::from(format!("{name}.{ext}")));
        }
        n
    } else {
        vec![std::ffi::OsString::from(name)]
    };
    std::env::split_paths(&path).find_map(|dir| {
        names.iter().map(|n| dir.join(n)).find(|p| {
            let runnable = if cfg!(windows) {
                true
            } else {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    std::fs::metadata(p).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
                }
                #[cfg(not(unix))]
                true
            };
            runnable && std::fs::metadata(p).is_ok_and(|m| m.is_file())
        })
    })
}

/// The `uv` program: the installer's copy in tools/, else one on PATH.
pub fn uv_bin(root: &Path) -> Option<PathBuf> {
    let own = root.join("tools/uv/uv");
    if own.is_file() { Some(own) } else { which("uv") }
}

/// The programs a build entry needs that this computer lacks.
pub fn missing_needs(root: &Path, entry: &Value) -> Vec<String> {
    entry["needs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|need| match *need {
            "uv" => uv_bin(root).is_none(),
            "c++" => which("c++").or_else(|| which("g++")).or_else(|| which("clang++")).is_none(),
            other => which(other).is_none(),
        })
        .map(str::to_owned)
        .collect()
}
