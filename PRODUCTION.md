# Platform and deployment guide

Use the editor on a local workstation. The workstation owns the video files, model files, working cache and finished exports.

## Windows 11 x64

The Windows distribution path runs the Linux server inside Ubuntu 24.04 on WSL 2 and opens the Windows browser. A native Windows executable is outside this distribution path. From administrator PowerShell:

```powershell
wsl --install -d Ubuntu-24.04
wsl --list --verbose
```

Restart if Windows requests it, complete Ubuntu's first-run setup, and confirm the distro reports WSL version 2. In Ubuntu install `curl`, `ca-certificates`, `ffmpeg` and the OpenCV runtime for the Ubuntu 24.04 package:

```bash
sudo apt update
sudo apt install curl ca-certificates ffmpeg libopencv-imgcodecs406t64 libopencv-imgproc406t64
VIDEOSTUDIO_CPU_INFERENCE=1 bash "/mnt/c/Users/YOUR_NAME/Downloads/VideoStudio-Setup.run" --yes --no-start
```

Use the **Ubuntu 24.04 x86-64** build for this environment. Keep the installation and model files in Ubuntu's Linux filesystem. In Windows PowerShell, run `.\scripts\start-windows.ps1` from the extracted release artifact or source checkout. It opens the terminal console for the default installation. Press Enter to start the server on loopback with CPU speech/chat inference and software encoding, and press O to open the Windows browser. Pass `-Browser` to skip the console. Upload footage using the Windows browser at <http://localhost:8000>. When typing a disk path into the editor instead, use the Ubuntu path, such as `/mnt/c/Users/YOUR_NAME/Videos/example.mp4`.

For a custom install location, open the console with the following command inside that directory, then press Enter:

```bash
HOST=127.0.0.1 VIDEOSTUDIO_SOFTWARE_ONLY=1 VIDEOSTUDIO_CPU_INFERENCE=1 ./run.sh
```

If Windows cannot reach the editor, test `curl http://127.0.0.1:8000/api/health` inside Ubuntu first. If it works there, check Windows localhost forwarding and whether port 8000 is already occupied on Windows. The launcher assumes the default distro, install location, and port. [Microsoft WSL installation](https://learn.microsoft.com/windows/wsl/install) · [Microsoft WSL networking](https://learn.microsoft.com/windows/wsl/networking)

## Hardware and editing

| Scenario | Setup and feature expectations |
|---|---|
| CPU-only PC or unstable GPU drivers | Set `VIDEOSTUDIO_SOFTWARE_ONLY=1 VIDEOSTUDIO_CPU_INFERENCE=1`. Try a small Whisper model and a small quantized GGUF. Image and music engines have their own hardware requirements. |
| NVIDIA on Linux | The studio probes its usable video encoders and chooses a llama.cpp CUDA download based on the driver's supported CUDA version. Keep sufficient free VRAM for the selected model and test a short export before a long job. |
| NVIDIA under WSL 2 | Start with the CPU profile. To evaluate CUDA, use a supported Windows NVIDIA driver and follow NVIDIA's WSL setup. Validate video encoding separately from model inference. [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) |
| AMD, Intel, or an iGPU | Software encoding and CPU Whisper are the baseline. Vulkan inference depends on the driver and the chosen engine. Integrated graphics also use system RAM. |
| Low storage or memory | Use short previews, choose lighter models, close memory-heavy apps, and check free space on the installation volume. An upload, its proxies, a working render, and the export may all coexist. |
| Phone footage, screen recordings, HEVC, or variable frame rate | Try the built-in preview proxy when the browser cannot play the source. Validate exported playback and audio sync with a short clip first. Export to H.264/AAC MP4 for a broadly compatible delivery format. |
| Windows ARM, macOS, older Windows, or restricted corporate PCs | Require their own validation before deployment. An x86-64 Ubuntu release may be incompatible with those systems. |

## Restricted networks and offline setup

Editing and software export can run without AI. Dependency downloads and model acquisition are separate. Availability of GitHub, PyPI, Hugging Face and hosted providers varies by network, region, account and provider policy. Use an organization-approved proxy or fetch assets on an authorized connected machine. Keep TLS certificate checking enabled. A proxy or corporate CA may need to be configured separately in Linux or WSL.

For an offline installer run, prepare a wheelhouse on a connected Ubuntu 24.04 x86-64 machine with Python 3.12, using the same release's requirements:

```bash
python3.12 -m pip download --only-binary=:all: -r requirements.txt -d wheelhouse
```

Transfer the matching installer and the complete wheelhouse. Preinstall Python 3.12 with venv support, the matching OpenCV runtime and FFmpeg with libass, libx264 and ffprobe. Then run:

```bash
bash VideoStudio-Setup.run --yes --no-start --wheelhouse ./wheelhouse
```

The wheelhouse path skips managed Python, CUDA-library and FFmpeg downloads. To transfer models, copy complete model directories and matching Linux engines from a prepared machine while both studios are stopped. Preserve relative paths under `models` and `engines`, including Hugging Face snapshot symlinks and their target files. Avoid copying `ai_settings.json` or `settings.json` because those can hold keys or sharing settings. For cached Hugging Face inference, `HF_HUB_OFFLINE=1` also stops the Hub library from refreshing metadata. Local providers such as llama.cpp must be reachable from the studio process. [Hugging Face offline settings](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)

For commercial work, check each chosen model and media asset's license. The bundled subject-tools catalog includes RMBG-1.4 with non-commercial terms. A project's video language and script should be tested separately from the workstation's country. For example, check Persian recognition and right-to-left subtitles on a short export before delivery.
