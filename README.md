# MakiaAutoVideo

**Your own video studio, on your own computer.** Cut a clip, caption it, clean up the sound, grade the picture and export
it for TikTok, YouTube or a WhatsApp group — without an account, a subscription, or a single frame leaving your machine.

[![Studio checks](https://github.com/ParsaSarcheshmeh/Makia-auto-video-editor/actions/workflows/checks.yml/badge.svg)](https://github.com/ParsaSarcheshmeh/Makia-auto-video-editor/actions/workflows/checks.yml)
![Linux x86-64](https://img.shields.io/badge/platform-Linux%20x86--64-2b2b2b)
![No account](https://img.shields.io/badge/account-not%20needed-2b2b2b)
![Local AI](https://img.shields.io/badge/AI-runs%20on%20your%20PC-c91864)

![The MakiaAutoVideo editor](docs/screenshots/editor.png)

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

On **Linux x86-64**, one command (no `sudo`):

```bash
curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | bash
```

It verifies the download, installs the studio for your user and opens it at <http://localhost:8000>. Drop a clip in with
**Upload** and start cutting. AI models are optional and installed separately from the **AI Models** tab.

On **Windows**, use Windows 11 with Ubuntu 24.04 on WSL 2 — see [PRODUCTION.md](PRODUCTION.md).

**From source** (Python 3.12, Node 22.12+, stable Rust, FFmpeg, OpenCV headers):

```bash
git clone https://github.com/ParsaSarcheshmeh/Makia-auto-video-editor.git
cd Makia-auto-video-editor
./setup.sh && ./run.sh
```

macOS and ARM are not supported yet. There is a guide for everything in [docs/GUIDE.md](docs/GUIDE.md).

## Pair your phone

Press **Phone** in the header. A QR code appears. Point your phone's camera at it — that is the whole setup.

![Pair with phone](docs/screenshots/pair-with-phone.png)

The phone opens the studio already connected: no address to type, no PIN, no app store. Send photos and videos straight
from the camera roll (or the camera) into the editor's uploads, and watch what the studio rendered while you are away
from the desk.

<p align="center">
  <img src="docs/screenshots/phone.png" width="300" alt="The studio on a phone: send clips, watch finished videos">
</p>

The code is the permission: 128 random bits, good for ten minutes, shown only on your screen. Paired phones are listed in
that same card, and one press signs all of them out again. [How pairing works →](docs/GUIDE.md#pairing-a-phone)

## A look inside

**Auto Edit** — one press, then review what it chose and fix what it got wrong.

![Auto Edit](docs/screenshots/auto-edit.png)

**Subtitles** — 216 styles, previewed on your own frame, word by word.

![Subtitles](docs/screenshots/subtitles.png)

## Where to read more

- **[The detailed guide](docs/GUIDE.md)** — every tab, every option, the AI models, the API, the architecture.
- **[PRODUCTION.md](PRODUCTION.md)** — Windows and WSL 2, hardware choices, offline installs.
- **[install.sh](install.sh)** — what the one-line installer does, and its flags.
- **Keyboard**: `Space` play/pause, `S` split, `M` merge, `H` highlight, arrows step one frame.

## What it needs

A Linux x86-64 computer, Python 3.12, Node 22.12+, stable Rust and FFmpeg, plus OpenCV and libclang development headers
(`sudo apt install build-essential pkg-config libopencv-dev libclang-dev python3-venv ffmpeg` on Ubuntu or Debian). A
graphics card makes exports and AI much faster; without one, editing and software exports still work.

Your files stay yours: uploads, exports, drafts and AI models live in folders inside the project (`uploads/`, `output/`,
`drafts/`, `models/`), and nothing is uploaded anywhere unless you choose to send it to a provider you configured.
