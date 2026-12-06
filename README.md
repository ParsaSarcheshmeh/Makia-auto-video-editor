# Makia-auto-video-editor

**Your own video studio, on your own computer.** Cut a clip, caption it, clean up the sound, grade the picture and export
it for TikTok, YouTube or a WhatsApp group — without an account, a subscription, or a single frame leaving your machine.

[![Studio checks](https://github.com/ParsaSarcheshmeh/Makia-auto-video-editor/actions/workflows/checks.yml/badge.svg)](https://github.com/ParsaSarcheshmeh/Makia-auto-video-editor/actions/workflows/checks.yml)
![Linux x86-64](https://img.shields.io/badge/platform-Linux%20x86--64-2b2b2b)
![Android](https://img.shields.io/badge/companion-Makia%20Auto%20Video%20Mobile-c91864)
![GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-2b2b2b)

![The editor](docs/screenshots/editor.png)

## What you get

- **Captions that look designed.** Transcribe in one press, then pick from 216 animated styles — karaoke highlighting,
  shifting highlight boxes, pop, neon, cinema — in English or Persian, with emoji placed by meaning.
- **A cleaner picture and sound.** It measures the clip, then sharpens, denoises, fixes loudness and repairs clipped
  audio, with an A/B frame you can check before you commit.
- **Exports that fit where they are going.** Small for Discord, smaller for WhatsApp, or a 4K master. Hardware NVENC when
  you have it, software when you do not.
- **A real editor.** Multitrack timeline, trims, speed, freeze frames, layers, titles, stickers, music, voice-overs,
  effects and beat-synced cuts.
- **Auto Edit.** Hand it a raw recording and it finds the good moments, cleans the sound, writes the subtitles and cuts a
  first version for you to review.
- **AI on your own hardware.** Local models for transcription, proofreading, ideas and music; or point it at a provider
  you already use. Keys never leave your computer.

## Install

The easy way is the **desktop app** for Windows (`.exe` installer), Linux (AppImage or `.deb`) and macOS (`.dmg`): a
small native window that, on its first start, downloads the Python, the studio's packages and ffmpeg it needs into your
user folder, then opens the editor. Nothing else to install, no terminal. Advanced users can point it at their own
Python (`VIDEOSTUDIO_PYTHON`) or skip the setup (`VIDEOSTUDIO_SKIP_SETUP=1`) and run the server themselves.

On **Linux x86-64** there is also the one-command install (no `sudo`):

```bash
curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | bash
```

It verifies the download, installs the studio for your user and opens it at <http://localhost:8000>. Drop a clip in with
**Upload** and start cutting. AI models are optional and installed separately from the **AI Models** tab.

On **Windows** you can also use Windows 11 with Ubuntu 24.04 on WSL 2 — see [PRODUCTION.md](PRODUCTION.md).
The desktop app is built by the *Desktop apps* workflow (`.github/workflows/desktop.yml`).

**From source** (Python 3.12, Node 22.12+, stable Rust, FFmpeg, OpenCV headers):

```bash
git clone https://github.com/ParsaSarcheshmeh/Makia-auto-video-editor.git
cd Makia-auto-video-editor
./setup.sh && ./run.sh
```

The Linux installer is x86-64 only; the desktop app builds for x64 and Apple Silicon macOS. There is a guide for
everything in [docs/GUIDE.md](docs/GUIDE.md).

## Pair your phone

Press **Phone** in the header. One card, one QR code, one scan.

![Pair with phone](docs/screenshots/pair-with-phone.png)

The card offers two phones:

- **Android app** — [Makia Auto Video Mobile](android/README.md) renders the heavy work on the studio and previews on the
  phone. Press **Scan QR code** inside the app; the desktop opens a small HTTPS listener on the home network, creates a
  persistent pairing token, and includes its certificate pin in the QR code, so a normal home laptop needs no domain or
  manual token entry. For a public deployment, set `VIDEOSTUDIO_REMOTE_PORT`, `VIDEOSTUDIO_REMOTE_TOKEN_FILE`, and
  `VIDEOSTUDIO_REMOTE_PUBLIC_ORIGIN=https://...` behind a real TLS proxy; that QR uses ordinary public HTTPS trust.
  With `VIDEOSTUDIO_REMOTE_FULL_UI=1` the app also has **Open the full studio**: the whole editor, every tab, on the phone.
- **Browser** — nothing to install. The code opens the studio on the phone, already signed in, and the same card lists the
  phones that scanned, shows which one is on right now, and signs them all out in one press.

<p align="center">
  <img src="docs/screenshots/phone.png" width="300" alt="The studio on a phone: send clips, watch finished videos">
</p>

From the browser page a phone can send photos and videos straight into the editor's uploads and watch what the studio
rendered. Pairing codes are 128 random bits, good for ten minutes, shown only on your screen — and pressing **Pair with
phone** opens the home-network side for that run, so nothing is reachable from another device until you ask.
[How pairing works →](docs/GUIDE.md#pairing-a-phone)

## A look inside

**Auto Edit** — one press, then review what it chose and fix what it got wrong.

![Auto Edit](docs/screenshots/auto-edit.png)

**Subtitles** — 216 styles, previewed on your own frame, word by word.

![Subtitles](docs/screenshots/subtitles.png)

## Where to read more

- **[The detailed guide](docs/GUIDE.md)** — every tab, every option, the AI models, the API, the architecture.
- **[PRODUCTION.md](PRODUCTION.md)** — Windows and WSL 2, hardware choices, offline installs.
- **[android/README.md](android/README.md)** — building Makia Auto Video Mobile, and the remote editing API it calls.
- **Keyboard**: `Space` play/pause, `S` split, `M` merge, `H` highlight, arrows step one frame.

## What it needs

A Linux x86-64 computer, Python 3.12, Node 22.12+, stable Rust and FFmpeg, plus OpenCV and libclang development headers
(`sudo apt install build-essential pkg-config libopencv-dev libclang-dev python3-venv ffmpeg` on Ubuntu or Debian). A
graphics card makes exports and AI much faster; without one, editing and software exports still work.

Your files stay yours: uploads, exports, drafts and AI models live in folders inside the project (`uploads/`, `output/`,
`drafts/`, `models/`), and nothing is uploaded anywhere unless you choose to send it to a provider you configured.

## License

The original project code in this repository is licensed under the
[GNU General Public License, version 3 only](LICENSE) (SPDX: `GPL-3.0-only`). Third-party fonts, data, dependencies, and
separately downloaded models retain their own terms — see [Third-party notices](THIRD_PARTY_NOTICES.md). This notice does
not change the terms of previously distributed versions.
