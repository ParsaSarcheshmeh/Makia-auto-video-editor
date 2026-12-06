# Platform and deployment guide

Use the editor on a local workstation. The workstation owns the video files, model files, working cache and finished exports.

## Desktop app (Windows, Linux, macOS)

The desktop app is the download-and-run path: a native window (`rust/crates/desktop`) that fetches what the studio needs
on its first start into your user folder, then serves the editor on `http://localhost:8000` inside the app.

- **Windows**: the `.exe` installer (NSIS). No WSL needed.
- **Linux**: AppImage or `.deb`.
- **macOS**: `.dmg`, for Apple Silicon and Intel.

The builds come from the *Desktop apps* workflow (`.github/workflows/desktop.yml`), which runs on every `v*` release
tag and adds its installers to that same GitHub release (or by hand, keeping them as workflow artifacts). What it downloads on first start (all into the app's data folder, about 2 GB with the packages):

| Step | What | Where |
|---|---|---|
| Python | `uv` brings a managed CPython 3.12 | `<data>/tools/python` |
| Packages | `requirements.txt` (+ the CUDA libraries for Whisper on an NVIDIA card) | `<data>/.venv` |
| ffmpeg | only when the system has none that can draw subtitles | `<data>/engines/ffmpeg` |

Advanced users can take over at any step: `VIDEOSTUDIO_PYTHON` to use your own Python, `VIDEOSTUDIO_ROOT` to use an
existing studio folder, `VIDEOSTUDIO_SKIP_SETUP=1` to skip the setup entirely, `PORT` for another port. The data folder is
`%LOCALAPPDATA%\Makia-auto-video-editor` on Windows, `~/Library/Application Support/Makia-auto-video-editor` on macOS and
`~/.local/share/videostudio` on Linux.

## Quick install (Linux x86-64)

Once a stable GitHub release is published, install it from a terminal with:

```bash
curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | bash
```

The script fetches the latest stable release and its SHA-256 file over HTTPS, verifies the installer, then runs it as the current user. It does not use `sudo`; the installer downloads Python, packages and FFmpeg as needed. AI models are separate downloads from the studio. To install without starting the server, run `curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | bash -s -- --no-start`. This quick path supports Linux x86-64 only.

The default listener is loopback-only. For a trusted home LAN, opt in explicitly with `curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | bash -s -- --host 0.0.0.0`; this makes the editor reachable on every network interface. Do not expose it directly to the public internet.



## Android remote editing

Use a host that runs Makia-auto-video-editor, not just an AI model API. The app does not
require a separate API vendor: the HTTPS URL can point to a managed host, your
VPS, or a home laptop running this server. The app saves connection URLs,
not tokens. Each connection uses its own token, which you re-enter after
restarting the app. Basic mobile trim, mute, playback speed and rotation render on
the selected host as MP4. The desktop editing UI, project store, shell, AI
configuration, and plain HTTP are not exposed by the mobile API.

Install a build that includes remote editing and FFmpeg with `libx264`, AAC,
and ffprobe. Run it as an unprivileged user. Keep the existing **owner** port
(8000) on loopback; never point a public proxy at that port, even through
loopback. Configure the separate mobile port (8043 in this example):

```bash
install -d -m 700 "$HOME/.config/makiaautovideo"
( umask 077; set -C; openssl rand -hex 32 > "$HOME/.config/makiaautovideo/mobile.token" )
HOST=127.0.0.1 PORT=8000 \
  VIDEOSTUDIO_REMOTE_PORT=8043 \
  VIDEOSTUDIO_REMOTE_TOKEN_FILE="$HOME/.config/makiaautovideo/mobile.token" \
  ./run.sh --serve
```

If the token file already exists, the command leaves it untouched. Transfer the
token value privately to the Android app and enter the **HTTPS origin**, not a
path or the local owner URL. Never include the token in a link, logs, or
screenshots. To rotate the token, replace the private file and restart the
server, then update the app. To disable remote editing, unset both
`VIDEOSTUDIO_REMOTE_*` settings and restart; remove the matching proxy route.

| Host | How to connect |
|---|---|
| Managed provider | Use a provider that permits running the Studio Linux process and a same-host HTTPS proxy/sidecar, with persistent private storage and support for large streaming uploads. An AI API URL, static hosting, or a provider that cannot reach the dedicated loopback port is not sufficient. Verify routing and limits before uploading. |
| VPS | Put a TLS-terminating reverse proxy on the same host, point it only at `127.0.0.1:8043`, and use a DNS name and a certificate Android trusts. Allow only the proxy's HTTPS port through the firewall; do not publish 8000 or 8043. Restrict the operator or network at ingress where possible. |
| Home laptop | Use private [Tailscale Serve](https://tailscale.com/docs/reference/tailscale-cli/serve) with the phone signed into the same tailnet: `tailscale serve --bg 8043`. Visit the `https://…ts.net` origin reported by Serve, not the bare machine name. Use Serve, **not Funnel**. Alternatively use a LAN-only HTTPS proxy with a hostname/certificate trusted by Android and allow only the LAN in the firewall; no port forwarding. |

The trusted local proxy must forward `Authorization` and replace the incoming
`X-Forwarded-Proto` with `https` **only on TLS-verified ingress**. Do not expose
the raw mobile port or let a client supply that header directly. For a Caddy
proxy that terminates TLS itself:

```caddyfile
studio.example.com {
    reverse_proxy 127.0.0.1:8043
}
```

Caddy supplies the forwarded scheme and disregards client-provided forwarded
scheme values by default. [Caddy reverse proxy documentation](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy)

Verify the selected proxy before uploading: `GET /api/health` at the HTTPS
origin should return 401 without a token (not a desktop health page or an
HTML sign-in form). A 403 can indicate that the proxy did not send the trusted
HTTPS scheme; correct the same-host proxy rather than disabling the check.
With the correct token, the mobile app's connection test should report that
remote editing is ready. Test a short clip first. The server streams MP4, MOV,
M4V, MKV and WebM uploads up to 1 GiB. The proxy may have a lower body or
request-time limit. The server keeps one mobile render active, rejects inputs
and final exports over 1 GiB, and reserves space within an 8 GiB / 512-entry
workspace limit while preserving at least 512 MiB of free space on the host.
Uploads and completed exports stay under the separate `remote-edit/` directory.
If it is full, stop the server and remove only files you no longer need from
that directory. An internet-facing operator should also configure ingress rate
limits and keep the OS and FFmpeg patched. Treat the token as full permission
to use the mobile workspace.

For developers with a compiled server, ffmpeg, ffprobe and OpenSSL, run
`python3 scripts/test_mobile_remote.py rust/target/debug/videostudio` to test
the dedicated listener, authentication, edit, poll, and media download against
an ephemeral local TLS proxy.

### Optional Android Control Room

Enable `VIDEOSTUDIO_REMOTE_CONTROL=1` in the server environment, in addition to
the separate HTTPS mobile listener and Bearer token above, then restart Studio.
This enables the authenticated model catalog and assistant. Server-side upload
and render are blocked until the pinned assistant model and a functioning local
Studio helper and llama.cpp executable are available. An older host with
Control Room disabled continues to offer its original manual remote editing API;
locally running the desktop editor does not require a model.

Use desktop **AI Models** to install the llama.cpp runtime. The approved
assistant model is Gemma 4 E2B QAT. The host verifies both pinned Gemma files in
a background task, once per distinct on-disk file identity. The phone does not
supply model paths, URLs, provider keys, or shell commands. The stable pinned
revision is `66a399f68ddd113b06dff02fca9523e55465d11d`; if the desktop
catalog has advanced, an existing mismatched model is not overwritten remotely.
Manage existing files on that host and use the pinned mobile installation
option if you want this exact supported revision.

To separately allow the authenticated phone to request this one download, set
`VIDEOSTUDIO_REMOTE_MODEL_INSTALL=1` together with the Control Room flag.
The host needs at least 6 GB free and direct HTTPS to the official Hugging Face
artifact service and its recognized CDN hosts. The bundle transfers roughly
3.6 GB. The host caps the transfer by exact file size, checks SHA-256 for both
files, never overwrites existing owner files, and rejects unrecognized
redirects. Model installation is disabled by default; health and status still
work without this permission and without a model. Use only with a phone you
trust to use the host's resources.

The assistant sees the prompt and scalar clip settings, not the uploaded media,
the desktop AI providers, or local paths. It can return a reviewed trim,
mute, speed, or rotation suggestion, never an automatic edit or export. It
does not provide the desktop Auto Edit, transcription, model management, or
arbitrary tool execution. Use the desktop UI for those features.

## Windows 11 x64 (WSL 2 alternative)

The desktop app above is the native Windows path. This section is for running the Linux server inside Ubuntu 24.04 on
WSL 2 instead, which some people prefer for the Linux tooling. From administrator PowerShell:

```powershell
wsl --install -d Ubuntu-24.04
wsl --list --verbose
```

Complete Ubuntu's first-run setup and confirm the distro reports WSL version 2. Install the runtime dependencies, then install the latest stable build:

```bash
sudo apt update
sudo apt install curl ca-certificates libopencv-imgcodecs406t64 libopencv-imgproc406t64
curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | VIDEOSTUDIO_CPU_INFERENCE=1 VIDEOSTUDIO_SOFTWARE_ONLY=1 bash
```

Open <http://localhost:8000> in the Windows browser after the installer says the studio is starting. The server listens on loopback. Use the **Ubuntu 24.04 x86-64** environment and keep installation and model files in Ubuntu's Linux filesystem. When typing a disk path into the editor, use the Ubuntu path, such as `/mnt/c/Users/YOUR_NAME/Videos/example.mp4`.


For a custom install, pass its Linux path. You can also override the distribution name and port:

```powershell
.\scripts\start-windows.ps1 -Distribution Ubuntu-24.04 -InstallDirectory '/home/you/offline studio' -Port 9000
```

If Windows cannot reach the editor, test its health endpoint inside Ubuntu first, for example `curl http://127.0.0.1:8000/api/health`. If it works there, check Windows localhost forwarding and whether the same port is occupied on Windows. [Microsoft WSL installation](https://learn.microsoft.com/windows/wsl/install) · [Microsoft WSL networking](https://learn.microsoft.com/windows/wsl/networking)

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
