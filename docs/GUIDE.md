# Makia-auto-video-editor — the detailed guide

This is the long version: every tab, every option, the AI models, the API and how the pieces fit. If you only want to
install it and start cutting, read the [short README](../README.md) instead.

Makia-auto-video-editor is a studio-grade web video editor, AI subtitle maker, quality enhancer and smart NVENC compressor that
runs on your own computer. It works on Linux x86-64. Manual editing and software exports work without a discrete GPU;
AI features need the model files, with memory and disk requirements that vary by model.

![The editor](screenshots/editor.png)

### In this guide

- [Getting started](#getting-started) — release installer, source build, Windows, the terminal console
- [Core features](#core-features) — the eleven parts of the studio, one by one
- [Pairing a phone](#pairing-a-phone) — one QR code, no setup
- [Family use on the home Wi-Fi](#family-use-on-the-home-wi-fi) — guests, the family PIN, watch links
- [Running it day to day](#running-it-day-to-day) — launch, hot-reload, ports, profiles
- [Auto-correct and the local proofreader](#auto-correct-and-the-local-proofreader)
- [AI models, providers and local engines](#ai-models-providers-and-local-engines)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Architecture](#architecture)

---

## Getting started

### Linux x86-64

Install the latest stable release with one command:

```bash
curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | bash
```

The quick installer downloads the Linux x86-64 release and verifies its SHA-256 before running the per-user installer; no `sudo` is needed. It installs the editor and starts it at <http://localhost:8000>. AI models are downloaded separately from **AI Models**. For options, pass them through, for example `curl -fsSL https://raw.githubusercontent.com/ParsaSarcheshmeh/Makia-auto-video-editor/main/install.sh | bash -s -- --no-start`.

The command needs a public GitHub release and supports Linux x86-64. The desktop app (see the README) covers Windows, Linux and macOS. Windows users can also follow the WSL 2 guide below.

### From source

Install Python with virtual environment support (3.12 recommended), FFmpeg with libass and libx264, Node.js 22.12+
(or Node.js 24 LTS), stable Rust/Cargo, OpenCV development headers, libclang, and a C/C++ toolchain.
On Ubuntu or Debian, install the system packages with:

```bash
sudo apt install build-essential pkg-config libopencv-dev libclang-dev python3-venv ffmpeg
```

In your checkout, run:

```bash
./setup.sh
./run.sh
```

Press **Enter** to start the server and **O** to open the editor. Use **Upload** to try a clip. Exports are saved in `output/` and can be downloaded
from the studio. To run with Vite hot reload, use `./run.sh --dev`. Use `PORT=9000 ./run.sh` to change the port,
or `VIDEOSTUDIO_SOFTWARE_ONLY=1 ./run.sh` to force software video encoding.

### Windows PCs

Use Windows 11 x64 with Ubuntu 24.04 on WSL 2 and the matching Ubuntu release build. The
[platform and deployment guide](../PRODUCTION.md) covers the Windows launcher, hardware choices and offline setup.

### Interactive terminal console

Run `./run.sh` from source, or select **Makia-auto-video-editor** from the Linux applications menu after installing.
The `videostudio` command opens the same console. On Windows, run
`.\scripts\start-windows.ps1` from PowerShell in Windows Terminal. Switch views with Tab, 1–3, or a mouse click.
Enter starts the server, O opens the editing workspace, C changes the next start's CPU profile, and Activity shows
live logs. S stops a server started by the console. Q quits and stops its managed server, while an existing studio
session stays running. Scripts and services can use `./run.sh --serve` for direct startup.

### Local models

Open **AI Models → Set up the studio**. Install Whisper for captions. For the assistant and model-driven edits, install
the suggested llama.cpp engine and a GGUF model that fits your machine. Choose one listed for **Chat editing agent**.
An existing local Ollama, LM Studio, or llama.cpp server can also be added under **Providers**.
For an Inkling 2 Mini server already running on this PC, the Assistant's **Connect local Inkling** button finds it on the
usual engine ports (18000, 8092 and 8091) and saves it as the provider, so PolyStrata, Maya and llama.cpp can be switched
between without editing settings by hand.
For local soundtrack generation from **Assistant** or **Create**, install the **ACE-Step music engine** and the
ACE-Step model suggested by setup. On a PC with less than 7.5 GB of detected VRAM, setup suggests **turbo lite**.
Initial dependency and model downloads require internet. Once installed, local inference uses the files on your PC.
Features routed to an external provider use that provider's network connection. Your studio data lives in local
`uploads/`, `output/`, `drafts/`, `memory/`, and `models/` folders.

Developers can build the Linux x86-64 release asset with `./scripts/make_installer.sh`.

---

## Core features

### 1. WebUI Subtitle Studio
- **60 FPS Real-Time Canvas Preview**: Zero-latency word pop and shifting highlight box previews directly synchronized with `video.currentTime` without requiring intermediate video re-renders.
- **Drag-to-Position**: Click and drag subtitle text anywhere on the video frame to adjust vertical safe margins.
- **TikTok / Instagram Reels Safe Zones**: One-click toggleable mobile overlay showing header, like/share buttons, and audio caption boundaries.
- **Word-by-Word Editing**: Click any word to edit text, toggle emphasis/importance (`H`), attach/remove emojis, or customize individual word colors.
- **Auto-Correct Word Repair**: Two-stage post-transcription cleaner.
  - *Rules stage* (always on, ~30 ms for a 100 s clip): Arabic/Persian character folding (`ي→ی`, `ك→ک`, `ة→ه`), broken ZWNJ compounds (`می رود → میرود`), duplicated-word/loop collapse, digit and punctuation normalisation, a Whisper mishearing dictionary, and a confusion-pair fixer for `ق/غ`, `ت/ط`, `س/ص`, `ز/ذ/ض`, `ه/ح`.
  - *AI stage* (optional): proofreads in context with a local LLM (llama.cpp, Ollama or LM Studio) and is rejected line-by-line when it rewrites too much, so it can never translate or hallucinate over the transcript.
  - Every edit is re-mapped onto the existing word timestamps, so karaoke highlighting, word colours and emoji anchors survive the repair.
- **Multitrack Audio Timeline**: Audio waveform peaks visualization, interactive caption segment blocks, boundary trimming, playhead scrubbing, split (`S`), and merge (`M`).

### 2. 180+ Visual & Animation Subtitle Presets
- **15 Animation Behaviors**: Shifting Pill Highlighter, Bouncy Pop, Karaoke Wave, Alex Hormozi Flash, MrBeast Impact, Ali Abdaal Minimal, Cyber Neon Glow, Laser Underline, Typewriter Snap, 3D Kinetic Tilt, Widescreen Cinema, Pastel Soft Badge, Comic Book, Luminescent Wave, Rapid RSVP.
- **12 Curated Color Themes**: Solar Yellow, Toxic Emerald, Cyber Cyan, Fiery Coral, Electric Violet, Sunset Orange, Clean Studio, High Contrast Mono, Golden Luxury, Nordic Ice, Crimson Ruby, Deep Slate.
- **Multi-Script Typography**: Vazirmatn (Persian/Arabic all weights), Anton, Bebas Neue, Montserrat, Inter, Poppins.
- **AI Contextual Emoji Engine**: 150+ keyword-to-emoji mappings in Persian and English (money $\rightarrow$ 💰, fire $\rightarrow$ 🔥, win $\rightarrow$ 🏆, etc.) with one-click "Auto Emojis" insertion.
- **Custom Preset Studio**: Live sliders for font size, box padding, corner radius, pop scale, and colors with "Save Custom Preset" storage.

### 3. Automated Video Quality Detection & Auto-Enhancement
- **PyAV Frame-Level Diagnostics**:
  - Laplacian variance sharpness score (detects soft focus or blurry footage).
  - High-pass temporal/spatial sensor noise metric.
  - 8×8 macroblocking discontinuity score.
  - Dynamic range and exposure percentiles (p5, p50, p95).
  - Chrominance vibrance and gradient banding detection.
- **EBU R128 Audio Analysis**: Integrated loudness (LUFS), True Peak (dBFS), and low-frequency rumble ratio.
- **Adaptive FFmpeg Filter Complex**:
  - AMD Contrast Adaptive Sharpening (CAS `cas=strength=0.1..0.8`).
  - Dual temporal/spatial denoiser (`atadenoise` + `hqdn3d`).
  - Lanczos high-fidelity upscaling to 1080p with error diffusion dithering.
  - Color & contrast curve grading with debanding.
  - Audio restoration: RNNoise speech denoiser (or an FFT fallback), click/clip repair, rumble cut, vocal presence, compression, and -14 LUFS normalization. A short restored excerpt can be previewed before the full encode.
- **Instant A/B Split Preview**: Generates a side-by-side (Original vs Enhanced) comparison frame in <1 second.

### 4. Smart Hardware NVENC Compression
- **Smart Lossless (CQ)**: Cuts bloated camera bitrates (50–90 Mbps) down to 8–12 Mbps (~60% size reduction) with zero visible degradation using `hevc_nvenc` or `av1_nvenc` preset `p6`.
- **Target File Size**: Automatic 2-pass bitrate budgeting for Discord (<25 MB), WhatsApp (<16 MB), or custom megabyte limits.
- **Fast Web Streaming**: Embeds `-movflags +faststart` for instantaneous browser and mobile playback.

### 5. Full Editing Toolkit (Edit · Layers · Audio · Effects · Analyze · Share tabs)
- **Edit**: trim, cut out sections, speed 0.25×–4×, freeze frame, reverse and boomerang, crop/rotate/mirror, stabilize, canvas aspect ratios (9:16, 1:1, 4:5, 16:9, 4:3, 3:4, 21:9) with blurred/colour background or fill, export as MP4, WebM, GIF, MP3 or WAV at 480p–4K and 24/30/60 fps, save the current frame as PNG.
- **Layers**: text titles with 5 fonts, outline or background box and 9 animations (fade, pop, slide, zoom, spin, word-by-word typewriter, blink); emoji, badge and shape stickers; pictures and picture-in-picture video with rotation, mirror, fades, opacity and green-screen (chroma key); layer order and duplicate.
- **Audio**: unlimited music / sound-effect / voice-over / audio tracks with start, trim, length, loop, volume, fades, speed, auto-ducking under the voice, beat detection; voice-over recording with teleprompter; voice changer (chipmunk, deep, monster, robot, alien, telephone, radio, megaphone, underwater, lo-fi, echo, hall, cave, chorus, vibrato, tremolo, flanger, 8D, bass boost, clear vocal, nightcore, slowed + reverb), 3-band EQ, pitch, noise reduction and loudness normalising — for the original sound and every track.
- **Free music & sound effects**: search Creative Commons music and SFX from Jamendo, Freesound and Wikimedia (via Openverse) and ccMixter, by mood or keyword, preview, add in one click. Licence filter (family/personal vs any use) and an automatic credits list for CC BY tracks.
- **Effects**: 22 looks (cinematic, vintage, noir, golden hour, cyber neon…) with strength, 15 fine adjustments (temperature, tint, vibrance, highlights, shadows, fade, sharpen…), 15 effects (grain, VHS, RGB glitch, pixelate, posterize, sketch, neon edges, mirror, slow zoom, camera shake, rainbow, strobe…), punch-in zoom moments, transitions at every cut (dip to black, flash, zoom punch, blur) and fade from/to black.
- **Analyze**: finds pauses, dead air at the start/end, static shots, black frames, long shots without a cut and quiet sound; gives a pace score, a loudness graph and one-click fixes (jump-cut all pauses, auto zooms, add a hook title, cover a pause with a picture, add music, fix loudness). Silences and scene cuts are marked on the timeline.
- **Share**: home Wi-Fi sharing with QR code, optional family PIN, watch links for finished videos, a gallery of exports, and a link formatter that turns words into a clickable link for Telegram (rich-text copy, Markdown, HTML, BBCode, plain, and "share to a Telegram chat").

### 6. AI Tools (Subtitles · Analyze · Effects · Create · AI Models tabs)
- **AI subtitles** (Subtitles tab, in the inspector): *Check & fix text* finds recognition mistakes (low word confidence, repeated words, impossible reading speed, Whisper's invented "subtitles by…" credits) and proposes fixes you accept one by one; *Highlight words* chooses which words to emphasize, scored from word rarity, numbers, names and how loud and long each word was actually spoken, with a model's choices validated against that scorer; *Translate* translates whole sentences and spreads them back over the original caption timings, with one-click restore.
- **The AI model for Auto Edit** is Gemma 4 E4B QAT stored as **NVFP4**, the 4-bit floating-point weight format of NVIDIA's Blackwell cards (RTX 50), which llama.cpp reads as a GGUF type with a Blackwell-specific path, run with the model's draft head (multi-token prediction: the head guesses the next three tokens and the model checks them in one pass, so the text is the same and arrives sooner). Measured on an RTX 5070 laptop (8 GB): 75 tokens/s for NVFP4 alone and 100 with the draft head, against 62-77 for the Q4_K_XL build in the same memory; the director stage of a 55 s lesson went from about 72 s to 43 s with 5-7 pictures per run. Qwen3.5-9B NVFP4 was tried too and does not fit this card beside the desktop (16 tokens/s with its vision part, 25-33 without), so it is not used. Koochik v1.5 was also checked: its recommended CTC head is bit-identical to v1.0's, and its new RNNT head scored slightly worse here (10.3% against 9.8% wrong characters on PSRB), so v1.0 stays.
- **NVFP4 is not used for pictures.** stable-diffusion.cpp can convert a model to NVFP4 itself, and on this card the 6-step Qwen-Image 2.1 turbo then samples about 22% faster (17.3 s -> 13.5 s of a 25 s picture). But the conversion is plain rounding with no calibration: converted from the Q8 file the picture comes out paler and softer and loses background detail next to the Q4_K_M file in use (converted from the Q4 file it is worse still), and the NVFP4 text encoder was slower (2.3 s -> 4.0 s). Fewer than 6 steps turns the same picture to mush (5, 4 and 3 steps were tried with several schedules): 6 is the fewest this distillation supports. The calibrated NVFP4 release of Qwen-Image 2.1 on the hub is the 40-step base model in ComfyUI's format, which this engine does not read. A text encoder also cannot use a draft model: it runs once over the prompt and writes no tokens, so there is nothing to guess ahead.
- **Speech to text**: routed. For Persian the default is **Shenava-Koochik v1.0** (a 459 MB Persian-only FastConformer run by sherpa-onnx on the processor, about 80x real time, no video memory); other languages use Whisper large-v3-turbo or the built-in Whisper small, and any OpenAI-style Whisper provider can be routed instead. Nine recognisers were measured on PSRB (344 real-world Persian clips with human transcripts): Koochik got 9.8% of the characters wrong, Whisper large-v3-turbo 18.9%, the Persian Whisper fine-tunes 15.2-27.6%, Qwen3-ASR-1.7B 19.6% (16.4% for its Persian fine-tune). Koochik's own word times come about half a second late and wander, so when Whisper large-v3-turbo is installed it hears the recording too, the two transcripts are aligned, and every word both wrote takes Whisper's start and end; Whisper's punctuation is copied the same way, because Koochik writes almost none. Needs `pip install sherpa-onnx`.
- **AI music** (Create → Music, also in the music library): instrumental music from a style or description, run locally. **YuE2 3B** (Q4, on audio.cpp) is tried first: the stronger model by benchmark (SongBench 6.73 against 6.01 for ACE-Step 1.5), but a song model that sang in about half of our "instrumental" test tracks on an 8 GB card, so every YuE2 track is checked for a voice (Whisper hears 3-4 stray words in real instrumentals and 11-30 in sung ones), made again with a new seed when one is heard (about 12 s a try), and handed to **ACE-Step 1.5** (which has a trained no-vocals mode) when all three tries sing. YuE2 makes 40 s at a time; longer tracks are that piece looped with crossfades. Its licence is CC BY-NC 4.0 (non-commercial). 19 styles (chill lo-fi, calm ambient, catchy pop, cinematic, jazz, synthwave…), length matched to your video, tempo, several versions, and "suggest music for my video".
- **Video understanding** (Analyze tab): a vision model looks at frames and writes an editing brief: what it is, mood, energy, strengths, problems, titles, hashtags, a music style, a look, and where a picture would help.
- **Ideas** (Create → Ideas): video concepts for a topic and platform, scripts and shot lists, plus titles, opening lines, caption and hashtags written from the video that is open.
- **Image generation** (Create → Images): local image models (Z-Image Turbo, FLUX.2 klein, FLUX.3 Image Klein, Qwen-Image 2.1) through stable-diffusion.cpp, or any provider; add pictures as layers or cover shots. FLUX.3 Image Klein (UD-Q4_K_XL) is the first choice: on an 8 GB card a 768 × 768 picture takes 17.9 s at its full 16 steps, 13.6 s at 12 and 9.5 s at 8 (the same scene from the same seed), so draft and standard pictures use 8 and 12 steps, high ones 16, and MakiaChat's chat pictures 8; the step count is sent with each picture, so the engine is never restarted for it.
- **Effect creator** (Effects tab): describe a look in words and get a recipe from the studio's own looks and effects plus 12 new effect nodes (bloom, halation, chromatic aberration, duotone, split-tone, colour pop, cinema bars, scanlines, lens bulge, motion echo, tone curve, clarity). Preview any frame exactly, save as "My effects".
- **Improve the picture** (Analyze tab): AI upscaling (Real-ESRGAN), AI frame interpolation / slow motion (RIFE), smooth stabilization (vid.stab) and a measured exposure/colour fix.
- **AI Models tab**: choose what powers each feature, add any number of custom providers, download local models, and serve your models to other devices. See below.

### 7. Auto Edit & Review (Auto Edit · Review tabs)
One click turns a raw talking-head lesson into a finished video, then hands it to you for a final check:

- **Sound**: DeepFilterNet3 removes noise on the CPU (no video memory), loudness is set to -16 LUFS with a measured linear gain, and a judge compares the result with the original (voice level, speech-band shape, how much quieter the pauses got). If the voice would be damaged it backs off to a gentler setting, then a classic filter, and finally keeps the original.
- **Only your voice** (`backend/auto/voice_focus.py`, option *Other people's voices*): a noise remover keeps everything that sounds like speech, so somebody else talking in the room came through untouched (measured: 1.5 dB quieter). Before the noise remover runs, three small models on the processor take them out. MossFormer2 (Alibaba ClearerVoice, 16 kHz, 91 MB) splits every four seconds into two streams; a voiceprint model (NVIDIA TitaNet-small, 40 MB, the clearest of five tried: the presenter's own streams 0.8, four other Persian speakers at most 0.19) says which stream is yours, where "you" is the voice you taught the studio (*Teach my voice from this video*, kept in `memory/voiceprint.json`) or else the loudest voice of the recording; and the separated stream is used only as a guide to carve your voice out of the original 48 kHz sound (a share per 10 ms and per 25 Hz, extended above 8 kHz from the 3-8 kHz band), so what you hear is your own recording with the rest turned down, never a re-synthesis. By default only the stretches where the speaker model hears somebody else are separated (a video with nobody else costs about 20 s of checking); *Remove everywhere* separates the whole recording, which also turns down music under the voice and takes about 1.5x the video's length. Measured on a lesson mixed with four other Persian speakers, music and hiss: closeness to the clean voice (SI-SDR) 8.0 dB -> 19.7 dB, other voices in your pauses 21.6 dB quieter, wrong characters in the transcript 21.9% -> 2.7% (with the others at -3 dB and louder music: 3.2 -> 14.4 dB, 30.7% -> 6.2%). Limits: two voices at once is what the separator was trained for, and a voice very like yours can be mistaken for you. Tried and not used: Meta's SAM-Audio (run by audio.cpp) removes music and noise well but cannot pick one speaker out of several by text or time anchors, the small build damages speech, and its video-guided mode crashes in the current port.
- **Subtitles**: Shenava-Koochik writes the Persian words (Whisper large-v3-turbo keeps their timing and is the second opinion on the text); the AI model, which also hears audio, writes its own version too. Because Koochik is usually right, a word only one other listener disputes is changed only when the AI model judges Koochik's word wrong or its choice is decisive (0.9), never when the change only adds or drops letters at an end of the word, and a listener that missed a word is not read as "two words heard as one". On 18 unseen lecture clips this pipeline got 7.1% of the characters wrong (Koochik alone 7.8%; the previous Whisper-based pipeline 9.2%, Whisper alone 11.0%) and ran a fifth faster. Where they disagree, the AI model is shown the sentence with the word blanked and returns a *probability* for each candidate (a "decision model" readout from the answer's log-probabilities). A candidate replaces Whisper's word only if it wins clearly; close calls stay as Whisper wrote them and go to Review. Casual spoken forms (`ندارن`) are kept, and a confident fix is re-checked and reused everywhere the same mistake appears.
- **Big words**: highlighted words are drawn about 45% larger than the rest, and each one is double-checked by the model.
- **Pictures (the AI director)**: with **Gemma 4 E4B QAT** installed, ONE model does everything in Auto Edit (subtitle votes, the English meaning of each line, planning, checking the plan, judging pictures), so no model is swapped in the middle of a job; it fits an 8 GB card whole (about 4.1 GB with its vision and audio projector) and writes about 71 tokens a second there. Without it the work is split as described next: two models share it and check each other. First *Gemma 4 E2B QAT* (route `autoedit`, it reads Persian well) writes every narration line's English meaning once, so the planner plans on meaning instead of guessing at Persian (it had taken شور, salty, for sour). The *planner* (Qwen3.5 4B; route `plan`) then walks the narration in small windows (about 6 lines, 14 s, so it cannot get lazy half way through a video), sees each line as `Persian = English` with the lines around it and the concepts already used, and decides pictures and zooms from numbered rules and a worked example; a window it left bare while the presenter has been alone for 9 s or more is asked again with that fact. *How long it thinks*: at *Light* (the default) the planner answers straight away and Gemma thinks briefly before it checks; *Normal* and *Deep* let the planner think too (measured on a real lesson: 2 to 4 times slower, no better pictures). Gemma then **checks every step**, several windows per call: its answer has one required verdict per picture (keep / change / drop), so none is skipped, it fixes a wrong, too literal or too broad concept, and adds the pictures that were missed; answers are size-limited in the grammar so they are never cut off, and a chunk it cannot answer is asked again window by window; it reviews the whole timeline once and checks line by line that no picture outlasts its subject. Everything is in line numbers and words (models count seconds badly); code turns that into seconds and refuses what breaks a rule (overlap, less than 3 s of presenter between two pictures (one right after another reads as a slideshow; a picture may wait up to 1 s for that gap and is dropped rather than shown seconds after its word), more than 55% of the video covered, the same subject twice (plurals and adjectives folded: "salty foods" repeats "salty food"; an action is not a repeat of an object), a second picture for the same spoken word, an idea instead of a thing ("small amount", "correction", "health benefit"), a prompt with Persian letters). The same gate applies to every concept the checker changes. The prompts tell the models what the code will refuse instead of letting them find out: every line that cannot take a picture is marked `[no picture: too close to «…»]`, and a short *Limits* list (how many lines apart, what was shown in the last 20 s, what was already refused as an idea) is put last, next to the answer. Opinions never delete a picture on their own: a checker's `drop` needs the measured match question on its side ("Is that picture a correct illustration of what the narrator is talking about here?": right pictures score 0.98 or more, wrong ones 0.16 or less), and the last review may only drop a duplicate or a picture on the sign-off. A recurring subject may be pictured again after 20 s, so a lesson that keeps returning to its topic is illustrated to the end. Measured over repeated runs on a real lesson with Gemma E4B: 6 pictures every time, where the earlier prompts gave between 1 and 5. **A picture is tied to ONE spoken word**: `concept` is one or two English words (food, fat, stomach), `kind` is `object` (a named thing; an organ or body system is a plain anatomical illustration) or `action` (someone eating, swallowing, drinking, cooking: a flat illustration with hands or a faceless figure, so the video feels lively and immersive), and `stay` decides how long it stays after its word: *flash* 1.4 s, *short* 2.0 s, *long* 3.0 s (never above the limit you set, default 6 s), so pictures leave before they lose relevance and there are more of them: about one every 5 to 8 seconds wherever the narration names or does something. Full screen up to 4 s, a card over the presenter longer. Lengths count what is left on screen after the cuts. **It learns**: when you press *Render* in Review, the pictures and zooms as you left them are compared with the plan (a render without changes never wipes an earlier review that did change something); how much longer or shorter you keep pictures, which kind you delete and which layout you keep become a small profile (`backend/auto/taste.py`, shrunk toward "no opinion") that is told to the planner and applied to its lengths. With the director off, or no model, the older rule-based plan runs. Each picture is painted (Qwen-Image 2.1 Turbo, 6 steps), then Gemma looks at it and answers seven typed questions (an action picture may show hands or a faceless figure, never a face); failed pictures get a rewritten prompt and a new seed, up to your retry limit. Pictures are sharpened with Real-ESRGAN. Highlighted subtitle words are also spread over the whole video (`ai_subs.top_up_emphasis`: every 10 s window gets its share), not only where the model happened to pick them.
- **Export and preview match the timeline**: *Export Subtitled Video* used to burn the subtitles onto the original file, ignoring every cut, picture and zoom, so subtitles came out at the wrong second after cuts; it now runs the whole edit export with the subtitles drawn in the same pass. The editor's preview stuttered at every cut because phone videos have a full picture only every few seconds and the browser must decode from the last one after each jump; the server now makes (once, in the background, `POST /api/media/proxy`) a small copy with a full picture every 8 frames for the preview only (exports read the original), and the player's clock waits for the picture after a jump instead of running ahead.
- **Framing** (`backend/auto/framing.py`): an educational talking head is kept alive by changing the framing every few seconds (wide, a push-in to about 111%, wide, a tighter 120%), and by timing each change to something that hides it. The schedule weighs possible switch points: inside a full-screen picture (4), right after a cut the tighten step made (3; every cut is a jump cut, and a change of framing there makes it look intentional), the start of a sentence after a pause (2), any subtitle (1). A shot lasts at least *min* and at most *max* seconds on screen after the cuts (*Calm* 7 to 18 s, *Balanced* 4.5 to 11 s, *Dynamic* 3 to 7.5 s), the heaviest candidate in that window wins, the first shot is a push-in (a slightly tight opening grabs attention), a hidden switch is hard (0.04 s) and a visible one a smooth 0.45 s push. The presenter's face is found in nine frames with the pose model already installed (`models/ai/subject/yolo_pose_nano.onnx`), and every push goes toward the face instead of the middle of the frame (this also fixes zooms that used to drift toward the top-left corner: the crop now follows the growth); a presenter who already fills the frame is zoomed less. Zooms you delete in Review make the next plan calmer. Balanced pushes in for about 40 to 55% of the time.
- **Edit**: punch-in zooms the director places on stressed sentences (+15% / +25% / +35%, at most 2.5 s, never under a picture) stay on top of the framing. Framing push-ins are short and frequent: a push-in lasts 45% less than a wide shot (2.5-6 s at *balanced*), which gives about 30% more of them, each 15% to 35% into the picture and aimed at the presenter's face; a short fade of picture and sound ends the video; **chapters** (`backend/auto/chapters.py`): the model marks where a new part of the lesson begins and names it, the list ("0:00 Title", seconds of the finished video) is in Review with a copy button, dead air trimmed at the start and end only, optional quiet music (ACE-Step, checked for singing and glitches, ducked under the voice).
- **Zooms always move.** A framing shot that started at a jump cut or under a picture used to switch in 0.04 s, on the idea that the cut hides it; most cuts remove a fraction of a second, so on screen it was a sudden snap. Those switches now take 0.3 s, every ramp is eased (slow, fast, slow) in both the preview and the export, and framing shots in projects made earlier are drawn the same way. Only the very first and last frame of a video may start or end zoomed in.
- **Watching the footage** (`backend/auto/watch.py`, option *Watch the footage*): a video model (TimeLens2 2B, a temporal-grounding fine-tune of Qwen3-VL-2B, run by llama.cpp with each frame preceded by its time) is asked when the presenter reaches for the camera, fixes clothes or hair, looks away or leaves the frame. It is good at finding that something unusual happens and when, poor at telling which, and it invents nothing only because a second witness checks it: movement per second against the video's own median (talking measured 0.5-1.6x, reaching for the phone 4-9x). A confirmed moment before the first word or after the last moves the trim; a silent one in the middle is cut like dead air; one during speech is listed in Review. It sees frames, not sound: asked about "speaking" and "silent" it answered the whole clip for both, so pauses, hiccups and restarts are still found by listening (*Tighten*).
- **Quality**: *Standard* keeps the footage as is; *Higher* adds a measured exposure/colour correction; *Maximum* upscales every frame 2× with Real-ESRGAN (slow).
- **Render**: one ffmpeg pass (trim, zooms, pictures with fades, music, subtitles drawn by libass), so subtitles cost no extra re-encode. The finished frames are then checked: pictures on screen by pixel correlation, subtitles readable and the presenter visible by the model, and cut-off subtitles by measurement (each checked subtitle is drawn alone by the same engine and any pixel touching the frame edge counts; the model's own "is it cut off?" answer was a coin toss). A doubtful word that a later step already settled is not listed in Review.
- **Review tab**: opens the result as a normal studio project. Every doubtful word is listed with one-click fixes (or type your own), every picture has Remake / Edit prompt / Remove, every automatic subtitle change can be undone, and *Render* re-renders with your edits. What you accept, change or delete is logged so thresholds can be calibrated to your taste later.

Jobs live in `cache/auto/<id>/` (state, `project.json`, `report.json`, `decisions.jsonl`) and survive a restart.

**Second takes.** A whole sentence said twice (you say it, are not happy, say it again) is found by comparing each spoken sentence with the next one (`manual/tidy.py: find_retakes`): the next sentence must begin the same way and bring back most of the first one's words in order. The last take stays. A first take is cut by itself only when at least four words and 80% of them came back and it says nothing the second take lacks; otherwise the AI model reads both takes and may confirm it, and a take that would lose words is never cut, only listed in Review with a "Cut the first take" button. On 29 real recordings this found 11 true second takes and no false one; made-up look-alike sentences ("first press the button and wait" / "first press the button and then open the file") are all left alone.

**A second opinion on doubtful cuts** (`auto/cutcheck.py`). Thinking sounds the detector only half-heard are played to the AI model (two seconds around the moment); it cuts them when it hears a hesitation. Measured before it was built in: it agreed on 17 of 24 real thinking sounds and stayed under 0.07 on plain speech, so it only ever breaks ties.

**Pictures that mean what the sentence means** (`auto/director.py`). Before planning, the Persian-reading model marks what each line gives to show (`understand`): a thing or an action, and whether the narrator says to do it or NOT to. Then the planner plans and the second editor checks, as before.
- *"Do not"*: when the narrator tells the viewer not to do or use something («بکاپ نگیرید», «از این پورت استفاده نکنید»), the picture is drawn as usual and the studio draws a red "do not" mark over it in code (`assets.stamp_no`); the mark lands at the moment the negative word is said. Because a wrong cross says the opposite of the lesson, no model's opinion decides it alone: a three-way log-probability readout (`refused_probability`) has the last word. On 17 test sentences every real prohibition scored 0.98 or more and every sentence where the thing itself is acting («فن‌ها نمی‌ذارن دما بالا بره …») scored 0.02 or less; a yes/no question could not separate them. A condition ("when you do not have enough RAM") is not crossed out: the lack itself is pictured (an empty RAM slot).
- *Timing*: a picture arrives with its word, about 0.8 s before it, or just after it (`settle_timing`). Early when a list is being opened ("first of all, lemon") or an action is shown as its object is named; late when the picture is the payoff: a result ("… causes headache") or the answer to a question just asked. The rule reads the sentence; the model's own timing answer was "early" for nearly everything, so it is only a hint.
- Pictures of ideas built on verbs ("prevention of sluggishness") or qualities ("sourness") are refused.

**Sound effects** (`auto/sfx.py`). A soft whoosh as each picture arrives, a small pop on some highlighted words (never closer than 2.5 s, never on top of a whoosh), a low thud when a "do not" mark lands. They are synthesised by the studio (no sample files) into one track you can turn down, mute or delete in Review.

**Publishing kit** (`auto/kit.py`). Three titles, a description with the chapter list, search tags and a thumbnail (a sharp frame with you in it, a few big words drawn by the subtitle engine). In Review under "To publish with", with copy buttons; also saved as `output/<name>_kit.txt` and `output/<name>_thumbnail.jpg`.

**Several videos in a row.** Start Auto Edit while another runs, or choose "Several videos": each is put in line and edited in turn (`auto/jobs.py: enqueue`). Videos still waiting when the studio is restarted go back in line.

**Only what changed is redone** (`auto/stagecache.py`). Each stage's result is kept under a key made from everything it depends on: the file, the options that stage reads, what the memory taught, the code of the stage itself. Run the same video again with one option changed and the earlier stages come back from the cache. Measured on a 55 s lesson: 6 minutes the first time, 77 seconds when nothing changed (only the render and the final checks ran). "Start from scratch" ignores the cache.

**It learns how you edit and how you speak** (`auto/profile.py`, `memory/profile.json`; the card "What it has learned" in the Auto Edit tab).
- After every job it remembers the video: topic, your pace, sentence length and pauses, how often you hesitate, the words you use most, how you open and close, and everything it did.
- When you render from Review, your version is compared with its own: pictures deleted, moved or made longer, cuts put back or added, highlighted words removed or added, music and sound-effect levels, subtitle style, the trim.
- From those it sets, for the next edit: how short a pause is cut and how much of it stays, kinds of cut you keep putting back (no longer made), how many pictures to plan, how far to move pictures of each timing, concepts never to show again, the share of highlighted words, music and effect levels (effects stop being added when you keep muting them), subtitle style fields you change the same way twice, and your own vocabulary as hints for the speech recogniser and the word vote. Every number is pulled toward its default until several reviews agree, so one unusual edit changes nothing.
- While nothing else needs the graphics card (no job running, enough memory free), the AI model writes a short account of each edit and, for reviewed ones, up to four general lessons ("do not picture abstract ideas"). Lessons are given to the picture planner; each can be switched off in the card, and "Forget" empties this memory.

Tests for all of the above: `backend/test_learning.py` (no model or GPU needed).

**BG Replace: another room behind you** (`auto/backdrop.py`, `backdrop_tune.py`, `backdrop_paint.py`; the "BG Replace" block in the Auto Edit tab).
- Only the wall and what hangs on it are replaced. You, the chair, the table and what lies on it stay. A portrait matting model (MODNet) finds you in every frame, steadied with the frames either side so a one-frame dropout does not flash; a "what is the subject" model (RMBG 1.4) looks at sixteen frames once and finds the still things, which are then always kept (a shadow or a reflection on the table cannot open a hole in it). Both are in `models/ai/subject` and run on the processor, about 0.1 s a frame.
- It needs a camera that stands still. A video with no person in it, or a moving camera, is left alone and the reason is listed in the job's notes.
- **Try on this video** shows you in front of every background before a job is run.
- **Tune what stays** opens a window on one frame: click a thing, or drag a box around it, to keep it or to remove it with the wall; or say it in your own words in any language ("قاب عکس بمونه، جعبه آبی حذف بشه"). A click is outlined by SlimSAM. A sentence is split into things by the AI model, which is then shown every region of the picture cut out on its own and asked yes or no; a thing it does not find is reported, not guessed. The marks are stored per video and used by the job.
- **Make backgrounds** paints new ones with the picture model at 768 x 1344, sharpened to 1080 x 1920: from a description (the same words with different chance, reworded by the AI model into different rooms of that kind, or both), or with no description at all, rooms proposed from what the video is about and what you chose before. They live in the `backdrops` folder, each with a note of the sentence it was painted from; put any picture of your own there and it is offered too.
- The new room is drawn slightly out of focus (three settings), so you are what is sharp.

**Relight** (`auto/relight.py`; the "Relight" row in the Auto Edit tab). Done in the same pass over the frames as BG Replace.
- A key light from any side and height in any colour, an edge light from behind on the far side, softer harsh shadows, brightness, warmth, and a darker or brighter background. The window shows one real frame lit by the server after every change; the round pad places the light.
- The shape the light falls on is made from the cut-out (inflated like a balloon) plus a little relief from the picture's own brightness. It is a guess, good for soft studio light, not for hard theatrical shadows.
- **Automatic** measures five frames (how bright the face is, how deep its shadows, whether whites lean blue or orange, which side is darker) and chooses modest settings, tries them on those frames and turns them down until you are no more than an eighth brighter and nothing washes out; brightening lifts colour only half as far as brightness. With a new background the key comes from that room's bright side and takes a little of its colour. Every choice comes back with its reason and is an ordinary setting to change.
- Relight alone also works on a video whose camera moves (only the person is found in it).

**Words and numbers in pictures are set by code** (`auto/lettering.py`; the switch "Write words and numbers on pictures properly").
- An image model paints the look of writing, not writing. For a picture whose subject or sentence mentions a number or a thing that carries writing, the AI model is asked whether the picture needs readable words or numbers. If so it plans what is written (in the narration's language, Persian digits), on what surface, in which face and colour, and rewrites the prompt so the surface is painted large and blank.
- After painting, the blank surface is found in the picture (SlimSAM regions, each put to the AI model as a yes or no question), and the writing is set inside it by libass in a real font: sized to the surface, tilted with it, the ink switched to dark or light if it would not stand out. When no surface is found the writing goes on a panel of its own over the lower part of the picture.

Tests for these three: `backend/test_backdrop.py` (no model or GPU needed).

**Pictures are chosen the way a picture editor would** (`auto/picture_craft.py`, used by `auto/director.py`).
- Three finished videos (a graphics card review, a laptop that freezes under load, an SSD upgrade) were read line by line beside the pictures the model had chosen and what was deleted in Review. The pictures were vague ("the hardware" painted as one grey box on white), drew ideas as things ("performance", "thermal throttling"), hung on the wrong line (a general word such as «دستگاه» of another sentence, six seconds early) or showed things nobody said (a server rack in a sentence about an SSD), while the moments a viewer recognises were left bare. The file holds what was learned, as text the models are given and as code that has the last word.
- **What earns a picture**, in order: the video's subject in its first sentence; every organ named; every symptom a person can be seen having (heartburn, thirst, no appetite), shown as hands and a body with no face, modestly dressed; other foods named and the next video's subject; people named; an amount hands can show (a pinch). Never a quality or a process (warming, moisture, temperament, penetration).
- **Naming**: a category cannot be painted, so a taste becomes what stands on an Iranian table ("salty food" is pickled cucumbers, olives and salted nuts); "blood pressure being regulated" is a cuff on an arm. The trigger word must name the thing: a general word alone («بدن», «طعم») is widened to the word beside it («طعم شور») or the picture is refused. An organ is shown only where the lines speak of it.
- **The prompt**: named things together filling the frame on a wooden table, organs as one large medical illustration, people from the shoulders down. Code checks that every prompt is about its concept and builds one when the model's is about something else or copies the instructions (that used to paint the wrong picture after the second editor changed a concept).
- **The editor's word list** (`LEXICON`): Persian words that always give a picture (organs, symptoms, tastes, a few foods). After both models have had their say, a stretch of more than 11 seconds with no picture is read against it and filled on the word, and a picture the model hung on a word the list knows better is corrected (the recogniser writes «سفرا» for «صفرا», bile, and the model read "a spread of food").
- The same picture is never shown twice, and a red cross goes only over a thing or somebody using one. Reviews made before this craft no longer steer the director (`SINCE`): they judged the old pictures.
- Measured on the three lessons with the Auto Edit model: the salty-foods lesson gets 7 pictures (the spread at the first sentence, sweets, appetite, the digestive system, a plate pushed away, a pinch of salt, bacteria), where it had 8 of which 5 were deleted. The model still varies from run to run and still misreads some lines; planning takes about twice as long (3 to 4 minutes for a 90 second lesson) because the instructions are longer.

**Pictures you kept come back, pictures you deleted do not** (`auto/gallery.py`).
- When you render after a review, every picture still in the edit is filed in `memory/pictures` with what it shows; every picture you deleted is noted by its content. A later video that calls for the same subject (the same content words, plurals and fillers aside; the same kind, style and frame size) gets the kept picture instead of a new one being painted and judged. A deleted picture is never handed back by the stage cache: the subject is painted anew. Pictures with writing set on them are not filed. `GET /api/memory/pictures` lists the library, `DELETE /api/memory/pictures/{name}` forgets one (`all`: everything).
- Still pictures move (`render.picture_push`, editor layer field `push`): each grows or settles by 1.5% of its size per second on screen, at most 8%, every other one the other way, a small card half as much. The Review preview shows the same move. "Pictures move slowly" in the Auto Edit options switches it off.

**Draft first** (option `draft`, `Options.drafted`).
- A quick look at the cuts, the subtitles and where pictures would go. What decides the cuts and the subtitles runs in full and is kept for the real run; what only polishes is left out: the planner does not think before each step, each picture is painted once and not sharpened, the room, light and colour stay as filmed, and no title or thumbnail is written. Nothing is learned from the pictures of a draft. Measured planning time for a 95 second lesson: 101 s without thinking, 118 s with "light", about 200 s with "normal".

**Smaller things that used to need a second run or a second look.**
- The new room and light now cover six seconds either side of the part the edit shows (they are still learned only from that part), so the start and the end can be moved that far in Review without the old room coming back.
- A camera held in the hand no longer stops BG Replace (`backdrop._align`, `backdrop.follow`): the sample frames are laid over one another by following points on the wall, and in every frame the kept furniture, the wall's usual look and the new background are moved by what the camera moved, so the new room moves with the camera. Checked on a recording shaken by code (shift, turn, two speeds); a real hand-held recording, where near and far things move by different amounts, has not been tried. A camera more than 12% of the frame's width from its usual place, or a wall with nothing on it to follow, is still refused.
- Two neighbouring words heard wrong together («شرو عور» for «شور رو») are read again as a pair (`transcript.pair_read`): the model names such pairs, and a pair is replaced only when it is made of the same sounds and the judge finds the old pair unlikely (under 0.5) and the new one sure (0.9 or more). On eight earlier transcripts it fixed that pair in both lessons that had it and changed nothing else.
- A job that stopped (an error, Stop) has a "Carry on from where it stopped" button (`POST /api/auto/jobs/{id}/retry`): the same video and options again, with every finished stage and picture taken from the stage cache.

**Two halves of the machine at once** (`auto/pipeline.py` `Beside`, `auto/brain.py` `together`, `auto/fastpix.py`).
- Measured first: in a job the planning and the painting kept the graphics card at 90% and the processor at 6%, then the new room and light kept the processor busy for six minutes with the card idle. Work that does not need the card now runs beside the stages that do, in its own thread, and the stage that needs its result waits for it: the colour fix, new room and new light run beside the planning and the painting; the thinking-sound model listens beside the subtitle stage; the presenter's face is found and the chapters are named beside the director; the title, description and thumbnail are written beside the render.
- While other models hold the card, that picture work encodes on the processor (libx264 veryfast, crf 9: 48.0 dB against the unencoded frames, the card's encoder at cq 17 gives 48.1), so it takes no video memory from them. Quality "high" together with a new room or light is now one pass and one encode instead of two (the filters are put on the frames as they are read).
- The per-pixel arithmetic of BG Replace and Relight is compiled (numba): one walk over each frame instead of about twenty. Compose went from 30 ms to 3 ms a frame, the light from 51 to 28; the result differs from the numpy version by at most one grey level on about one pixel in six million (`test_backdrop.py` compares them).
- **Two model tiers** (`backend/auto/tier.py`). The numbers of the stages were measured on Gemma 4 E4B (the *small* tier, kept as it was). A 9B+ model such as Gemma 4 12B QAT (*large*) is trusted at a lower bar and spared work a small model needs: it translates the narration without thinking (45 s against 128 s for the same 38 lines), and it answers four questions at once (the 12B judges 24 words in 13.2 s one at a time, 8.2 s four at a time, same memory). Measured on the 12B here and not adopted: a bigger prompt batch (`-ub 2048`: +15% prompt speed, -10% generation), a smaller memory margin or an 8-bit key-value cache (+3 to +14%, less headroom), and speculative decoding with Google's 12B draft head (slower: 7.6 against 13 tokens a second). The 12B cannot hear, so the audio listener contributes nothing with it.
- The model server answers four questions at once (`-np 4 -kvu`, same video memory): 97 tokens a second for one request, 308 in total for four. Questions that do not depend on each other are asked together: the listening pass, the word votes, the second read, the highlight checks, the cut checks, the line meanings and the judging of the pictures. The director's own steps stay one after another, because each one builds on the last.
- The person model of BG Replace and Relight runs on the graphics card when it can (`auto/backdrop.py` `_card_session`). It needs onnxruntime's CUDA build (`pip install "onnxruntime-gpu[cuda,cudnn]"` in the app's Python environment, about 1.3 GB with NVIDIA's libraries; without it everything works as before, on the processor). On the card the model alone does 50 frames a second against 15, and a whole pass over a video 33 against 11, for about a gigabyte of video memory while it runs; its answers differ from the processor's by a ten-thousandth on average (16-bit against 32-bit arithmetic). It is a guest there: it goes on the card only while no chat, image or music engine is running, and when one is about to start it is taken off first (`runtimes.free_gpu` calls `backdrop.leave_card`, which returns once no frame is in the model, about half a second) and the video carries on with the processor. Measured the other way, sharing the card with the planning model made every planning step slower (14 s against 12) for no gain, because in a job where nothing is reused that pass is hidden behind the planning anyway. Where it counts is a second run of the same video and the Studio's own background tools: the 95 second lesson run again with only the background's blur changed (plan and pictures reused) takes 141 s, of which the pass is 90 s; on the processor that pass alone is 300 s. The model is only spoken to from two threads: onnxruntime keeps CUDA handles per calling thread, and from ten threads it took 2.5 GB.
- The same 95 second 1080p lesson with a new room, automatic light, quality "high" and 8 to 9 pictures, nothing reused: 839 s before, 417 to 471 s now (the spread is how many pictures the judge sends back to be painted again), with the same cuts, the same render check and the same picture (the two finished backgrounds are 44 dB apart, which is the difference between two encodes). What still limits it: the person model on the processor (about 11 frames a second whatever the number of threads; it is bound by memory speed) and the director's steps (about 11 s each).

**The picture is worked on after the edit is decided** (`auto/pipeline.py`, step 6).
- Colour and sharpness, the new room and the new light used to be the first thing done, on the whole recording. They are now done after the cuts, the pictures and the zooms are planned and just before the render, and only on the part the edit shows (from one second before the first shown second to one second after the last). The seconds where the presenter leans in to start and stop the camera are no longer studied or changed: they cost no time, and they no longer count when the scene's "usual" look and the light are measured. The file keeps its length, so every time in the edit still fits.
- The result is then looked at again (`backdrop.check`): frames spread over the shown part, with its first and last half second, must show the new background on at least half of what was found to be wall. A frame that does not is flagged in Review with its time. If the start or the end is moved further out than that second of margin in Review, the edit has to be run again for the new room to reach there (the notes say so).

- **A phone re-setting its exposure is not a moving camera** (`backdrop.study`, `backdrop.exposure`). The test for a moving camera compared every sample with the first one, so a recording that got darker after fifteen seconds (the wall went from grey level 214 to 176) was refused with "the camera moves". Each sample is now brought to one brightness first, read off the bare wall, and compared with the middle picture; every frame's exposure is read the same way when the wall is compared and when its colour is taken out of soft edges.

**Subtitles are read again by someone who knows the subject** (`auto/transcript.second_read`).
- The vote only looks at words two listeners wrote differently. A word they all wrote the same wrong way is never questioned, and it is the kind a reader catches at once: «قضاییت» in a talk about food is «غذاییت». So after the vote the AI model reads the transcript, twelve words to a line and four lines at a time (shown more, it stops noticing single words), knowing what the talk is about, and names the words that cannot be right there and what was said instead.
- That answer is only a list of places to look. A replacement is used when it sounds like the word, when it is not the same word in its written form, when it is not the word with letters added or dropped or its plural, and when one of two readouts is sure of it (the choice among spellings at 0.9, or the spelling judged alone at 0.9 and 0.5 ahead; 0.8 and 0.3 when it is pronounced exactly like the word and is the one the reader named). On the user's lesson with the mistake put back this fixed «قضاییت» and «اشتی» → «اشتهای» and nothing else; on five other finished lessons it made one change, a right one («بایددها» → «بایدها»). It costs about 8 seconds for a 45 second lesson.
- **Spoken Persian stays spoken** (`backend/persian_voice.py`): the regular ways speech differs from writing («ـه» for «است», «ـن» for «ـند», «رو» for «را», «ون» for «ان», the short verbs) are given to the reader and to the Subtitles tab's Auto-Correct, and code throws away any "fix" that only turns a spoken form into the written one. The title and description are written with a list of the habits that make Persian read as machine-written (openers like «در این ویدیو به بررسی ... می‌پردازیم», connectors like «همچنین» and «علاوه بر این», phrases translated from English, «می‌باشد»).

**Every subtitle edit is remembered with its reason** (`backend/subtitle_notes.py`; Studio tab, *Why you edited*).
- A subtitle you add, delete, re-word, split or join by hand is noted with the subtitles around it (typing is one note from the first text to the last; an edit you undo is no note; subtitles that go away with a cut are not deletions). While the graphics card is idle, or at once with *Think about my edits now*, the AI model reads each edit, is shown exactly which words went out and came in, and writes why you made it and what it asks of the next video.
- When twelve explained edits have gathered the model rewrites a short list of rules from them, naming the old rules and the edits each rule comes from. Code counts the edits behind every rule from that, keeps a rule the model forgot to mention, turns the lesson of an edit it left out into a rule of its own, and drops a rule that names no source. So the memory gets shorter and nothing is lost by a model's omission. Each rule can be switched off or forgotten.
- The rules are handed to the second read above and to Auto-Correct, so the same kind of mistake is looked for before you have to fix it again. Tests: `backend/test_subtitle_notes.py` (no model needed).

**Colour is corrected by the extremes of the picture, not its average** (`ai/improve.enhance_filter`). A presenter in white before a white wall has a low average colour and is still a colourful picture; judged by the average, the old step stretched the contrast by 1.7 and added 35% colour, which doubled the colour of skin and clothes. The range is now stretched only as far as the darkest and brightest things fall short (10% at most), and colour is added only when nothing in the frame is colourful.


### 8. Studio: edit by hand (Studio tab) and the multitrack timeline
The Studio tab is the hands-on counterpart of Auto Edit: tools on the left, the picked item's editor on the right, and the timeline underneath. Everything you pick (a subtitle, a picture, a title, a song, a zoom, a filter, a cut) opens its own editor.

- **Accurate subtitles**: the Auto Edit transcript method on its own (the Persian speech model, Whisper and the AI model vote on disputed words). Words the AI could not settle are listed with one-click alternatives; words it changed can be put back.
- **A look for one subtitle**: describe it in any language ("neon pink glow on a dark panel with a gold border"). Code reads what you named (colours, glow, panel, pill, bar), the AI model designs three variants, code makes sure what you asked for is in each and that the text is readable on that very frame, and the real subtitle engine draws each one over the frame, so the preview is exactly what the export shows. The AI then checks each drawing against your words. Apply it to one subtitle, from here on, or all; save it to *My looks*; or fine-tune every colour, outline, glow, pill, panel, bar and motion by hand (shift-drag a subtitle on the video to move only that one).
- **AI pictures by description**: any language in, the model writes the English prompt, paints 1-4 variants, checks each (shows what you asked? broken? stray text?), repaints failures from a rewritten prompt, and sharpens the one you add. Drag a variant onto the timeline or press *Add to video*; download any of them.
- **Timeline**: a filmstrip of the video with trim handles, stretches you cut out (hatched), freeze frames, zoom moments and filters for part of the video (colour, black & white, blur, looks), the sound, subtitles, pictures and titles (stacked in rows so none hides another), and music and sounds with trim handles. Drag across the video to select a stretch, then *Cut out*, *Keep only*, *Filter*, *Zoom*, *Title* or *Picture*. Everything snaps to the playhead and to the edges of other items (hold Shift to skip), Ctrl+wheel zooms, the panel can be dragged taller, and the preview skips cut stretches and stops at the trim. Pictures, songs and idea titles from the Create tab can be dragged onto it, and pictures, songs, ideas, scripts and posting material can be downloaded.
- **One undo** covers subtitles, pictures and titles together.

### 9. A real editing timeline (Premiere · CapCut · KineMaster style)
The video is no longer one file with a trim: it is **clips on a main track in timeline seconds**, like in the desktop and phone editors, and everything else (subtitles, pictures, titles, sounds, zooms, filters, markers) sits in the same seconds. Older projects and Auto Edit results are converted when they open.

- **Split cuts what you picked.** Pick a clip, move the playhead, press `S` (or `Ctrl+B`, or Split): only that clip is cut. Nothing picked: every clip under the playhead. The same works for pictures, titles, sounds, zooms and filters. The Blade tool (`C`) cuts wherever you click (Shift cuts every clip).
- **Magnet and ripple.** With the main-track magnet on (CapCut), clips stay end to end: deleting one closes the gap, dragging one onto another reorders. With it off (Premiere), clips stay where you put them and `Shift+Delete` closes a gap. "Move everything together" makes cuts take the subtitles, pictures, titles and sounds after them along, so nothing falls out of sync.
- **Per clip:** trim by either edge, slip (`Y`), speed 0.1-8× (the clip's length and the clips after it follow), play backwards, freeze a frame, volume and fades, detach the sound to its own track, zoom/position/rotate/mirror/opacity (fit or fill), its own filters and looks, and a transition into it.
- **Media list:** import videos, pictures and sounds, drag them onto the timeline (main track, over the video, or as sound), or use the buttons. Drop files from your computer onto the list. Record a voice-over from the microphone at the playhead.
- **Keys:** Space, `J K L` (each extra press is faster), arrows (Shift: 5 frames), `↑ ↓` previous/next cut, `Home End`, `I O` mark a stretch, `Q W` trim the clip to the playhead, `X` pick the clip under the playhead, `M` marker, `Delete`, `Shift+Delete`, `Ctrl+D/C/X/V`, `Alt+arrows` nudge, `+ - \` zoom the timeline. `Ctrl+Z` undoes everything.
- **Export:** the main track is rendered first (`backend/compose.py`: speed, direction, volume, fades, filters, position, pictures, held frames, gaps, transitions), then the usual export puts pictures, titles, subtitles, music and the look of the whole video on top. A single untouched clip skips the first step.
- Research notes: `notes/nle-feature-matrix.md`.

### 10. Layers, motion and voices (the rest of the desktop and phone editors)
- **Video tracks above the main one** (up to four, "Video 2"…): drop or add a video or picture there (*Add → Video on a new track*, the *Track* button in the media list, or drag a clip up from the main track), and move clips between tracks by dragging up and down. Upper tracks are free layout (the magnet only acts on the main track), may overlap the main video, and mix their sound into the export. A picture layer can be turned into a track clip (*Move to a video track*).
- **Blend modes** for a clip on an upper track: Multiply, Screen, Overlay, Darken, Lighten, Colour dodge/burn, Soft and Hard light, Difference, Exclusion, Add. The part of the frame the clip does not cover is left alone.
- **Keyframes**: every Size-and-position slider (zoom, left/right, up/down, rotate, opacity) has a ◆. Press it to start animating that property at the playhead; then move the playhead and change the slider, and each change is saved as a keyframe. ‹ › jump between keyframes, the Keyframes panel sets how each move behaves (even, ease in, ease out, smooth, jump), and diamonds show on the clip in the timeline.
- **Speed ramps**: Montage, Hero, Bullet, Jump cut, Flash in/out, or draw your own on the graph (drag the dots, click to add one, double-click to remove). The clip's length, split, trim and the clips after it follow the curve; the sound is stretched with it.
- **Masks**: circle, rectangle (with round corners), line, band, heart, star; position, size, turn, soft edge and invert. The preview and the export use the same picture of the mask (`/api/media/mask`, drawn by `backend/masks.py`).
- **Real transitions**: *Cross dissolve*, fade through black/white, wipes, pushes, circle, clock wipe, pixelate and zoom blend the clip before the cut with the clip after it, using the footage on both sides of the cut (so the clips do not move; a clip with no spare footage holds its first or last picture). The short effects (dip to black, flash, zoom punch, blur) are still there. The transition has a length slider.
- **Rolling edit (`N`) and Slide (`U`)** tools: *Rolling* drags the cut between two clips (one gets longer, the other shorter, the total stays); *Slide* drags a clip between its neighbours without changing what it shows.
- **AI clean-ups before exporting** (Studio → *Clean up with AI*): the noise remover (AI RNNoise or the classic filter, strength, clicks, loudness) and the picture improver (sharpen, grain, colour, enlarge). Each can be tried first (8 seconds of sound from the playhead, or one frame split before/after) and then applied: it writes a new copy of the video file (only the sound or only the picture is re-encoded, the other stream is copied untouched), the clips on the timeline switch to it so nothing moves, and the step shows in *Done so far* with an undo button. The Quality tab's enhance and compress now switch the clips over too.
- **It learns from your edits** (Studio → *What I have learned*): every wording fix you make to a subtitle («قضا» → «غذا») is remembered in `memory/learned.json`, so it is still there in later sessions, and is used when subtitles are made (Subtitles, Studio and Auto Edit all go through the same rules pass) and as hot words for the speech recogniser. A fix also covers the word with an ending («قضا» → «غذا» fixes «قضاها», «قضاهای», «قضاهایی», «قضایی» too, and a fix typed for «قضاهای» → «غذاهای» is remembered as the stem); the *ها* button on a fix turns that off. Every fix is **judged** before it is used (`rust/crates/server/src/judge.rs`, with a Persian word list of 38,577 spoken-Persian words in `data/fa_words.txt.gz`, built from the OpenSubtitles-based FrequencyWords list by Hermit Dave, CC-BY-SA-4.0): a fix seen once, or one whose wrong word is a very common one («یا»، «که»، «اینکه»), is used only where the neighbouring words are the same; a fix between two real words («طبق» → «طب») is used where the AI model, shown the sentence, agrees it is right (Auto Edit) and otherwise only next to the same words; a fix that puts in a word that is not a word («یا» → «یاعسه»), or that you changed back later (the newest decision wins, even over a pin), is held back; only a mishearing that is no word at all («هومون» → «هورمون») seen twice or pinned is used everywhere. The panel says why next to each fix. In Auto Edit the model also reads each place a fix would change (`transcript.memory_read`) and refuses one that makes the sentence worse. You can switch each one off, pin it, delete it, add your own pair (a hand-typed pair between real words is used everywhere), or press *Fix the subtitles now* to apply everything learned to the subtitles on the timeline. «قضا» → «غذا» is in from the start. Changes made by the AI (transcription, auto-correct) and undo/redo are not learned from. Fixing a fix back the other way switches the old one off. The notebook of edit reasons is judged the same way: a model that explains an edit also says whether it is sound Persian, an edit that put in a word the list does not know teaches nothing, and an edit a later edit took back is dropped.
- **Words you add to a subtitle** (`backend/said.py`): typing a word into a subtitle used to break the timing of every word after it in the Subtitles tab (words were re-matched by position); every unchanged word now keeps its own time, highlight, colour and emoji wherever the edit is, even when several places are edited at once. A word you add has no time of its own, so a moment after you stop typing the studio listens again to the seconds around that subtitle, with your sentence given to Whisper as what to expect, and gives the word the time it was really said at (checked on a lesson: 12 of 12 words found within 0.15 s); its neighbours give way where they overlap. The word is remembered for that video in `memory/said.json`, so transcribing the same video again, or running Auto Edit on it, puts it back if the recogniser drops it again. The pattern is remembered too ("between these two words this word was missing"): in any later video, when the Persian model drops that word between the same two words and Whisper hears it, it is added. A word is never added from memory alone; somebody has to have heard it.
- **Every style setting can be edited** (Subtitles → style → *Customize*): the editor used to offer nine of a style's settings; it now lists all of them in groups (text, highlighted word incl. its size, font and weight, outline / shadow / glow, animation, place and lines, box, plate, bar, emoji), with the limits the renderer accepts.
- **Tighten the video** (Studio → *Tighten the video*): cuts what makes a talking video drag. *Pauses and dead air* (a speech detector plus a loudness test that adapts to the room, in 20 ms steps; pick *Gentle*, *Normal* or *Tight*, or set the shortest pause and the breath that stays yourself; the breath is longer after a sentence and shorter in the middle of a phrase), *Umm, emm and drawn-out sounds* («امممم», «اوم», um, uh: an AI model listens for them frame by frame (`classla/wav2vecbert2-filledPause`, a Wav2Vec2-BERT 2.0 filled-pause detector, Apache-2.0, trained on Slovenian and tested across five Slavic languages; exported once to an 8-bit ONNX file by `scripts/export_filled_pause.py` and run without PyTorch, see `backend/manual/ear.py`), and the sound is also measured: held, loud, voiced stretches on one pitch and one shape. A held tone whose pitch is not in the speaker's range (a music bed, a hum) is ignored. Both work from the sound, so they go even when the subtitles do not show them; a long «خیلییییی» is shortened, not deleted), and *Hiccups* (a phrase started, stumbled on and said again after a pause: the first try is cut, the corrected one stays). Subtitle text is clean on purpose (Whisper leaves repeats and thinking sounds out), so the scan listens to the recording again word by word with the same Whisper and a prompt that keeps them (`backend/manual/verbatim.py`, saved in `cache/` so the next scan of the file is quick). Whisper also starts words early after a pause; words are fitted to the sound (`refine_words`), which puts every pause where it really is and makes new subtitles appear when the voice does. *Find them* lists every item with its time and words to look at, play from just before, and tick or untick; *Tighten it for me* cuts everything that is certain in one step. Cuts land at the quietest spot nearby and every join dips the sound for 8 ms, so nothing clicks (Studio export and Auto Edit export). Everything after a cut (subtitles, pictures, titles, sounds) moves with it, and one undo brings it all back. Auto Edit does the same by itself (option *Cut pauses, umm, emm and hiccups inside*): pauses over 0.6 s and only what is certain. The settings are remembered.
- **Speakers** (Studio → *Speakers*, for interviews, podcasts and conversations): *Find who is speaking* listens to the recording with NVIDIA's Nemotron 3 Diarization (99 M parameters, up to 8 people, commercial use allowed; `models/ai/ears/Nemotron-3-Diarization.q8_0.gguf`, 107 MB) run by NVIDIA's own native runtime NeMo-Speech.cpp (`engines/nemo-speech`, 7 MB, no Python, on the processor at about 4x real time, so it never competes with Whisper or Gemma for the graphics card). The people are numbered in the order they first speak; each gets a name and a colour you can change. *Split subtitles* breaks a subtitle where the speaker changes (a one-word blip inside someone's turn does not split it), *Colour subtitles by speaker* puts each person's colour in their subtitles' own look (so it shows in the preview and the export), the scissors on a person cut them out of the video but only where nobody else talks, and *Cut the picture* cuts the main track in the gap where the person talking changes, so each shot can be zoomed or framed on its own. Everything is one undo. The answer is kept in `cache/`, so asking again is quick.
- **Subtitle size**: every subtitle is drawn 40% larger than the size in its style (`SUBTITLE_SIZE_BOOST` in `backend/ass_engine.py` and the same number in the preview), so it reads easily on a phone; the sliders and saved styles keep their numbers.
- **Drafts** (header *Drafts* button, Studio → *Your progress*, `Ctrl+S`): save the whole project (subtitles, pictures, titles, sounds, clips, settings, applied clean-ups) under a name. Drafts live in `drafts/` on the computer, so they survive clearing the browser; the open draft updates itself a few seconds after every change, and the list opens, renames or deletes them. The browser still keeps its own automatic copy per video.
- **Voice from text**: Studio → *Voice from text*. Type a line (or use the picked subtitle), pick a voice, and it is spoken and added as a sound at the playhead (or where the picked subtitle starts). The voices are [Piper](https://github.com/OHF-Voice/piper1-gpl) voices (4 Persian, 2 English), small enough to run on the processor; each is downloaded once (about 64 MB) from the Piper voice collection with a button in the panel. Needs `pip install piper-tts` in the studio's Python environment (the package is GPL-3.0 licensed).
- **The look of the studio** (`frontend/src/index.css`): graphite and one pink signal, the same foundation as [makiamc.ir](https://makiamc.ir/). The page is `#101113`, panels `#151618`, raised blocks `#202225`, and everything is separated by a single hairline (`#303338`) instead of gradients or glows; corners are 4-8px, shadows are one deep drop, and the only colour is the signal: the section in use, the playhead, a primary button, a chosen option. Figtree draws the interface and Vazirmatn draws Persian (both bundled with the app, so it looks the same offline), with Geist Mono for numbers and timecodes. A toast is the one light surface, the way the site inverts a small message. Five accents are one click away from the palette button in the header (the phone menu has the same choice): **Makia** pink (the default), Aurora, Orchid, Moss and Graphite; an accent only replaces the `signal` scale, is kept in the browser (`vse:look`) and is applied before the first paint. New colours in code are written with the `ink` (surfaces and text) and `signal` (accent) scales, never as fixed hex values, so every accent follows them.

### 11. The editing assistant (a chat that really edits the video)
- **Where it is**: the *Assistant* button in the header opens a chat panel next to the player (`frontend/src/components/Agent/AgentChat.tsx`, `frontend/src/lib/agent.ts`). It talks to `backend/agent/` over `/api/agent/*`; the model is whatever the AI hub is set to (the local Inkling model works, and so does any OpenAI-compatible provider).
- **It edits, it does not describe**: 37 tools (`backend/agent/tools.py`) cover the whole edit — zooms, trim, cuts, pause trimming, speed and speed ramps, pictures, titles, subtitles (including making them from the video's speech), subtitle style, music, volume, colour grade and timed grades, clip motion (including 3D tilt), transitions, render a preview, look at a frame, remember a preference. Each edit goes through the same `ops` the Studio's own buttons use (`backend/agent/ops.py`), so it lands in the same project shape, in the same undo, in the same draft.
- **Pacing without hand-picked times**: «remove the dead air» or «فاصله‌ها رو کم کن» calls `trim_dead_air`, which finds the pauses itself — from the subtitle word times, or by listening to the sound when there are none — and cuts all but a short breath, so the talking keeps a tight pace and the timeline stays intact.
- **Real code for a new idea**: `run_code` runs a short Python script the model wrote for edits no fixed tool covers (a custom keyframe curve, the same change on every caption). It gets the project and the same `ops` functions, and runs inside bubblewrap with the network unshared, the filesystem read-only, only the studio's Python and `backend/` mounted, and a 20 s limit (`backend/agent/sandbox.py`). Its result goes through the same project check as every other edit, and the chat panel shows the script under *View the script*. Without bubblewrap (`sudo apt install bubblewrap`) the tool says so and the fixed tools keep working.
- **Vague requests get a real pass**: «edit this video with great visuals» or «این ویدیو رو قشنگ ادیت کن» carry no numbers, so a look is picked from the words (`backend/agent/looks.py`) and run as a whole-video pass — the dead air at both ends is cut, one zoom lands on each sentence (a stronger one on the opening for *punchy*, longer and off centre for *cinematic*), one colour grade covers every clip (*clean* a light punch, *punchy* a bold one, *cinematic* teal-and-orange), and music that is already there is set under the voice. The **intro** look follows the marketing-opening formula used by short-form editors — a pattern interrupt in the first three seconds, kinetic type, one hero 3D tilt, a colour accent — so it also adds a pop-in hook title from the first line, a tilt and slow scale on the first clip, and a warm switch after the hook. `plan_edit` shows the steps with their seconds first; `apply_look` runs them. Nothing is downloaded and no track is invented. A project without subtitles still gets the grade and the tilt, and the answer says plainly that the cut, the zooms and the hook title wait for a transcription.
- **Every claim is checked** (`backend/agent/verify.py`): after the tool loop the project is diffed, and a reply that mentions a zoom, a trim, a picture or a file that the project does not show is replaced by an honest account of what really moved — «What I did: …». A sentence that reports a rendered preview is dropped when no preview was written, because the person would go looking for a file that does not exist.
- **A preview you can watch**: *render a preview* writes a real mp4 of the current project into `cache/agent/previews/` (`backend/agent/preview.py`). It goes the way the Export button goes — the same editor call, so the trim, the zooms, the pictures, the titles, the music and the burnt-in subtitles all land as they will in the export.
- **Apply or undo**: the panel lists every op the turn ran with its seconds. *Apply* saves the result as a normal draft (`/api/agent/turn/{id}/apply`, the same file format the Drafts tab uses), so it opens in the Studio with everything editable; *Undo* throws the turn away. A turn is also kept on disk (`cache/agent/turns/`), so a reload does not lose the conversation.
- **It remembers the video**: what worked for this file (an accepted pass, a lesson the user asked for) is saved in `cache/agent/memory/` and read back at the start of the next turn, so the second request on the same video starts from what the first one learned.
- **Covers**: the same panel draws a 1600×1000 brand cover for the video with the studio's own Persian text engine (`backend/agent/thumb.py`) and can publish it through the site's code flow (`backend/agent/site.py`).

---

## Pairing a phone

![Pair with phone](screenshots/pair-with-phone.png)

Two phones can join, and neither one types a long secret. **Phone** in the header opens the same card in both cases.

### The Android app (Makia Auto Video Mobile)

The app renders on the studio and previews on the phone. For a normal home laptop, pressing **Pair with phone** opens
an HTTPS listener on the private network, creates a persistent token, and puts the token plus the self-signed
certificate pin into the QR code. In the app, press **Scan QR code**; do not use Google Lens and do not type the token.
The app pins that certificate for this pairing, so the local HTTPS connection is authenticated without a public domain.

For a public deployment, put the listener behind a real TLS proxy and set:

```bash
export VIDEOSTUDIO_REMOTE_PORT=8790
export VIDEOSTUDIO_REMOTE_TOKEN_FILE=~/.config/videostudio/remote.token
export VIDEOSTUDIO_REMOTE_PUBLIC_ORIGIN=https://studio.example.net
```

The public QR omits the local certificate pin and uses Android's normal public HTTPS trust. `VIDEOSTUDIO_REMOTE_FULL_UI=1`
also gives the app **Open the full studio**, with every editor tab in the WebView. The desktop card shows a clear reason
instead of drawing a code when a public deployment is incomplete; [android/README.md](../android/README.md) covers the
proxy and firewall details.

### Any phone's browser

The **Browser** tab is the zero-setup path: the code opens the studio itself, already signed in — no address, no PIN, no
app store. It carries `http://<this computer on the network>:<port>/pair/<token>`: 128 random bits, good for ten minutes,
shown only on the computer's own screen, replaced by the next one. Opening it sets the same cookie the family PIN login
sets, so from then on the phone is an ordinary guest — turning sharing off, changing the PIN, or pressing **Sign out every
phone** locks it out again.

![The phone page](screenshots/phone.png)

On that page a phone can:

- **Send to the studio** — the camera roll or the camera itself; photos and videos land in the editor's `uploads/`, ready
  to place on the timeline. The laptop says *"Pixel 8 sent sunset.mp4"* and offers to open it.
- **Finished videos** — watch and download what the studio rendered, without a laptop.
- **Disconnect this phone** — clears the phone's cookies and drops it from the laptop's list.

It is its own small page (`/phone/`, about 14 kB) built with the studio, and it can be added to the home screen like an app
(a web manifest and icons are included).

The installer starts the studio on `127.0.0.1`, reachable only from the computer it runs on. Pressing **Pair with phone**
opens the home-network side for that run (one small listener per private address, in front of the same gate), so the
browser path works without restarting anything or editing a flag — and nothing is reachable from another device until
someone presses it.

**If a code does not connect:**

- Both devices must be on the same network. The card shows the other addresses this computer has ("On another network?")
  when it is on more than one (Wi-Fi, a cable, a hotspot) — tap one to copy a link that works on that network.
- The laptop's firewall may block the port: `sudo ufw allow 8000/tcp`. The Android app never uses that port: it calls your
  HTTPS name, so TLS and the proxy must be right instead.
- A browser code lives ten minutes. **New code** replaces it; an old one answers with a polite "this code is no longer
  good" page instead of a dead end.

The paired browser phones are listed in `settings.json` under `phones` (name, address, first and last time seen), so the
list survives a restart.

---

## Family use on the home Wi-Fi

1. Start the studio for LAN sharing (`./run.sh --serve`). It listens on the whole network, but every
   other device is refused until you allow it.
2. Open **Share → Turn on sharing**. Scan the QR code with a phone, or type the
   address shown (e.g. `http://192.168.1.20:8000` or `http://<laptop-name>.local:8000`).
3. Optional: set a **family PIN**; each device asks for it once.
4. If phones cannot connect, the laptop firewall is blocking the port. Allow it once:
   ```bash
   sudo ufw allow 8000/tcp
   ```

Family members can use every editing tool, but only see files inside the
studio's `uploads/`, `output/` and `cache/` folders — never the rest of the
laptop. Watch links (`/watch/<token>`) open without the PIN while sharing is on.
Settings live in `settings.json` (PIN stored as a salted hash).

Microphone recording needs a secure page, so voice-overs record on the laptop
itself (`localhost`); browsers block the microphone on plain-http Wi-Fi addresses.

---

## Running it day to day

### 1. Launch the studio
```bash
./run.sh
```
Press Enter to start, then O to open the editor at **http://localhost:8000**.

### 2. Development Mode (Hot Reload)
```bash
./run.sh --dev
```
Runs the Rust server on `http://localhost:8000` and Vite HMR on `http://localhost:5173`.

---

## Auto-correct and the local proofreader

Transcription runs the rules stage automatically (`auto_normalize: true` is the default)
and reports what changed in the `normalize_report` payload. The **Auto-Correct** button in
the Subtitle Inspector re-runs it on the current captions — rules first, then the AI stage
if an LLM answers the capability probe.

### Enabling the AI stage

The rules stage needs nothing but Python. The AI stage activates itself as soon as an
OpenAI-compatible chat endpoint is reachable, in this order:

1. `SUBTITLE_LLM_URL` if set
2. `http://127.0.0.1:8080/v1` — llama.cpp `llama-server`
3. `OLLAMA_HOST` (default `http://127.0.0.1:11434`) — Ollama
4. `http://127.0.0.1:1234/v1` — LM Studio

Point the editor at an existing server:

```bash
SUBTITLE_LLM_URL=http://127.0.0.1:8080/v1 ./run.sh
```

Or let the studio boot `llama-server` by itself: drop any instruct GGUF (e.g.
`Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`, ~1 GB, far better at Persian proofreading than a
translation model) into `models/llm/` and opt in:

```bash
SUBTITLE_LLM_AUTOSTART=1 ./run.sh
```

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SUBTITLE_LLM_URL` | *(probe order above)* | OpenAI-compatible base URL, e.g. `http://127.0.0.1:8080/v1` |
| `SUBTITLE_LLM_MODEL` | first id from `/models` | Model name sent in the chat request |
| `SUBTITLE_LLM_GGUF` | `models/llm/*.gguf` | GGUF that `SUBTITLE_LLM_AUTOSTART=1` loads |
| `SUBTITLE_LLM_AUTOSTART` | `0` | Start `llama-server` when no endpoint answers |
| `SUBTITLE_LLM_PORT` | `8080` | Port used by the autostarted server (also probed) |
| `SUBTITLE_LLM_NGL` | `0` | Layers offloaded by `llama-server`; set `99` to run it on the GPU |
| `SUBTITLE_LLM_CTX` | `4096` | `llama-server` context size |
| `SUBTITLE_LLM_BOOT_TIMEOUT` | `90` | Seconds to wait for the autostarted server |
| `SUBTITLE_LLM_TIMEOUT` | `120` | Per-batch HTTP timeout |

The AI pass never deletes captions: a line is accepted only when it keeps at least 35%
sequence similarity with the original (the model may rewrite at most ~65% of the
characters), stays inside 0.4×–2× of the original length, and keeps `end > start` word
timings. Everything else is dropped, counted in `lines_rejected`, and left untouched.

### API

| Endpoint | Behaviour |
| :--- | :--- |
| `GET /api/normalize/capabilities` | Reports whether rules are on and which LLM (engine, model, endpoint) answered |
| `POST /api/normalize/captions` | Synchronous rules-only pass: `{captions, language, aggressive, drop_hallucinations}` → `{captions, report}` |
| `POST /api/normalize/ai` | Rules + LLM as a background task streaming `normalizing` / `ai_normalizing` progress over `/ws/progress/{task_id}` |
| `POST /api/transcribe` | Accepts `auto_normalize` (default `true`) and `ai_normalize` (default `false`) |

`aggressive: true` widens the rules pass (more ZWNJ splits and confusion-pair fixes);
`drop_hallucinations: true` removes captions flagged as repetition/boilerplate loops
instead of only reporting them in `suspect_hallucinations`.

### Tests

```bash
.venv/bin/python3 backend/test_text_normalizer.py
.venv/bin/python3 backend/test_audio_restore.py
.venv/bin/python3 backend/test_studio_tools.py
.venv/bin/python3 backend/test_ai_hub.py
.venv/bin/python3 backend/test_auto.py
.venv/bin/python3 backend/test_backdrop.py
.venv/bin/python3 backend/test_subtitle_notes.py
.venv/bin/python3 backend/test_manual.py
.venv/bin/python3 backend/test_timeline.py
.venv/bin/python3 backend/test_compose_features.py
.venv/bin/python3 backend/test_speech.py
.venv/bin/python3 backend/test_drafts.py
.venv/bin/python3 backend/test_memory.py
.venv/bin/python3 backend/test_tidy.py
cd frontend && node --test tests/
```

`test_framing.py` checks the framing schedule (weights, shot lengths on screen after the cuts, hidden switches, no overlapping zooms, emphasis zooms kept, face anchor, taste density, the export limit), draws real zooms and measures where the face lands, and checks chapters and the end fade. `test_director.py` checks the director with the model's answers scripted: picture length follows the subject, lengths after cuts, every gate (overlap, breath, coverage, repeats, prompts), the step loop and skipping ahead, failures and retries, continuity moves, the review pass, the learned taste (shrinkage, deletions, double-sent reviews) and the outcome endpoint. `test_voice_focus.py` checks removing other voices without the models (windows, finding the presenter among scripted voiceprints, the mask, carving a tone out of full-rate sound, the exact spectrum round trip). `test_said.py` checks hand-added words with the listener scripted (placing, neighbours giving way, per-video memory, taught patterns only when heard). `test_ctc.py` checks the Persian recogniser with tokens and the second listener scripted (tokens to words, Whisper's clock, punctuation copied only where both agree, Persian-only routing, the trusted-listener gates). `test_watch.py` checks watching the footage and YuE2 with the models scripted (reading the model's spans, movement as the second witness on a real clip, trim / cut / flag decisions that never cut speech, the YuE2 command, looping, the voice check with retries and the hand-over to ACE-Step). `test_auto.py` needs no model or GPU: the AI model is replaced by a scripted stand-in, so it checks the rules around it (picture cadence, word-vote gates, noise-removal judge, job state, a real single-pass render with burned subtitles, and the HTTP layer).

`test_manual.py` covers the Studio's backend the same way (look cleaning and repair, reading a description, the subtitle engine's per-caption looks, turned phone videos, a look drawn over a real frame, the picture loop, filters for part of a video, the filmstrip and the HTTP layer); `frontend/tests` covers the pure subtitle-editing and timeline rules.

`test_compose_features.py` renders small clips with ffmpeg and looks at real pixels and sound: tracks above the main one, blend modes, masks, keyframes, speed ramps and blending transitions (and checks the ramp arithmetic against the editor's own numbers). `test_memory.py` checks the learning memory (what counts as a wording fix, counting, context rules, reversing, the timing of replaced words, a damaged file, the HTTP layer and its use by the subtitle rules). `test_tidy.py` checks hiccup detection on Persian word lists (restarts, broken-off words, chains, and ordinary speech that must be left alone), dead air in real speech with silences and noise put between sentences, thinking sounds and drawn-out sounds (a synthetic voiced hum, written in the words or left out) between spoken words, Whisper's early word starts, clicks at cuts (a tone cut apart and joined must stay smooth), the word-by-word listen (cached, with a fallback) and Auto Edit's tighten step through a real render. `test_speakers.py` checks reading and tidying the speaker model's turns and, when two Persian voices are downloaded, a real recording of two voices taking turns. `test_drafts.py` checks the drafts API (save, update, list, open, delete, guests refused, a moved file reported) and that a sound-only or picture-only clean-up copies the other stream byte for byte. `test_speech.py` checks the voice rules, and speaks a real line when a voice has been downloaded.

`test_studio_tools.py` builds every look, effect, transition and voice preset as a
real ffmpeg graph, renders full exports (music + ducking, layers, canvas, freeze,
reverse, GIF, MP3) and checks their length, and covers the analyzer, the music
download allowlist and the home-network gate.

Covers character folding, ZWNJ repair, repeats, mishearings, timing preservation across
split/merge, flag preservation, hallucination flagging, AI-line validation, and a full
AI round-trip against a mock OpenAI-compatible server (accept + reject paths).

---

## AI models, providers and local engines

Open the **AI Models** tab. Every AI feature ("task") has its own setting, so song generation can use one
model and subtitle checking another:

| Task | Default local model | Engine |
|---|---|---|
| Speech to text | Shenava-Koochik (Persian) · Whisper large-v3-turbo (other languages, word timing) | sherpa-onnx · faster-whisper |
| Check & fix text | Gemma 4 E4B, LFM2.5-8B-A1B or Qwen3-4B | llama.cpp |
| Highlight words | LFM2.5-8B-A1B (mixture of experts) | llama.cpp |
| Translation | Hy-MT2 1.8B / 7B (33 languages incl. Persian) | llama.cpp |
| Video understanding | Qwen3-VL 4B or Gemma 4 E4B | llama.cpp |
| Ideas, effect creator | LFM2.5-8B-A1B | llama.cpp |
| Music | YuE2 3B Q4, then ACE-Step 1.5 turbo | audio.cpp, acestep.cpp |
| Watching the footage (Auto Edit) | TimeLens2 2B (Q6_K) | llama.cpp |
| Images | Z-Image Turbo / FLUX.2 klein / FLUX.3 Image Klein / Qwen-Image 2.1 | stable-diffusion.cpp |
| Picture improvement | Real-ESRGAN, RIFE, vid.stab | ncnn (Vulkan), ffmpeg |
| Auto Edit brain (Persian reading, fixing, writing, judging) | Gemma 4 E2B QAT (2.3B effective, sees and hears) | llama.cpp |
| Auto Edit planner (director decisions and review) | Gemma 4 E4B QAT (the same model as the Auto Edit brain); Qwen3.5 4B, then Gemma E2B, when it is not installed; change it in AI Models → *Auto Edit planner* | llama.cpp |
| Auto Edit pictures | Qwen-Image 2.1 Turbo Q4, 6 steps (non-commercial licence) | stable-diffusion.cpp |
| Auto Edit sound | DeepFilterNet3 | CPU |

**Auto** picks the best *installed* local model for the task, preferring one that supports the language of your
video (a model that never saw Persian is not chosen for Persian proofreading). Or choose a specific local
model, or a provider, and optionally a **fallback** provider used only if the first choice fails.

**Custom providers.** Add as many as you like, http or https:

| Kind | For | Examples |
|---|---|---|
| OpenAI-style | chat, vision, transcription, images | Ollama, LM Studio, llama.cpp server, vLLM, LocalAI, OpenRouter, Groq, OpenAI, a model on your phone |
| ACE-Step | music | an `ace-server` on another computer |
| SD WebUI | images | AUTOMATIC1111 / Forge started with `--api` |

Each has an address, optional API key, optional extra headers, a timeout and a "check certificate" switch
(turn it off for a home server with a self-signed certificate). **Test connection** reports whether it
answers and which models it offers. Addresses on your own network (`192.168.x.x`, `.local`, `localhost`) are
contacted directly even when the computer uses a system proxy. Keys are stored in `ai_settings.json` (mode
600) and are never sent back to the browser.

**A model on your phone**: run any OpenAI-compatible server on it (for example llama.cpp in Termux), add a
provider with `http://<phone-ip>:8080`, and point a task at it. **Your computer's models on your phone or
another computer**: turn on *Use my models on other devices*; it serves the installed chat models as an
OpenAI-compatible API at `http://<laptop-ip>:8000/ai/v1`, protected by a key you can regenerate.

**Models and memory.** The GPU is shared, so one heavy model is loaded at a time: starting the music engine
unloads the chat model and vice versa, and models unload after a few idle minutes (configurable).
llama.cpp is started with `--fit on`, so a model larger than the free video memory keeps the rest in RAM; for
mixture-of-experts models (LFM2.5-8B-A1B: 8.3B parameters, 1.5B active) that costs little speed. Downloads
resume after a dropped connection.

**Models from other programs.** The AI Models tab has a *Found on this computer* card. At start (and on *Search again*) the
studio looks for GGUF models that LM Studio, Ollama, llama.cpp, Jan, GPT4All, the Hugging Face cache, `~/models`, `~/Downloads`
and your home folder already keep, and for any folder you add. It reads each file's own header, so a chat model is told from a
projector, a voice, a music or a picture model, and a vision projector beside a model is attached when its output size matches
the model's. Nothing is copied or deleted: a model runs from where it is. The usual local servers (Ollama 11434, LM Studio 1234,
llama.cpp 8080, KoboldCpp 5001, Jan 1337) are noticed too, and one click saves one as a provider. Whatever its source, a chat
model can answer every text task (checking subtitles, highlights, ideas, effects, translation, planning) and, with a vision
projector, Auto Edit and video understanding; the *Use for* buttons on a model route a task to it in one click, and Auto Edit has
a *Thinks with* menu of its own. A model without an audio encoder is simply not asked questions about sound.

**Mixture-of-experts models and memory.** The studio reads each model's header to see whether it is a mixture of experts and how
big its experts are, and shows where its weights will go on this computer right now: the parts used for every word on the card,
as many experts as still fit beside them, the rest in RAM, and what does not fit RAM paged from the disk (slower the less RAM is
free). Every model card shows it, and what is already loaded counts as free for the others, because one model is loaded at a
time. llama.cpp's `--fit on` places the weights; the studio adds the RAM side: weights that stay on the processor are read into RAM
(`--load-mode none`, faster prompt reading) only when they fit with room to spare, otherwise the file is memory-mapped; a start
that runs out of memory is tried again with a wider margin and a smaller context. A model that fits the card keeps exactly the
command line it always had. With a llama.cpp build that has no `--fit`, the same plan is given as `-ngl` and `--n-cpu-moe`.

**Setting up the engines** (once). The chat engine is llama.cpp (a CUDA build is auto-detected). The music
and image engines are built from source:

```bash
./scripts/setup_ai_engines.sh            # music + images (CUDA if nvcc is present)
```

Then download models from the AI Models tab. Real-ESRGAN and RIFE install from there too.

**Auto-Correct** (Subtitles tab) uses the *Check & fix text* setting. The previously hard-wired hosted endpoint
is imported once as a provider ("Hosted subtitle model") and kept as that task's fallback, and
`SUBTITLE_LLM_URL` still overrides automatic routing.

### AI tests

```bash
.venv/bin/python3 backend/test_ai_hub.py
```

Uses a fake OpenAI-style server and runs the real app on loopback: provider validation and key masking,
routing, the proxy bypass, every subtitle feature, effect recipes and nodes in a real export, remote
transcription, guests being unable to change providers, and the device gateway key.

---

## Keyboard shortcuts
| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause Video |
| `Left Arrow` / `Right Arrow` | Step 1 frame backward / forward |
| `S` | Split active caption at current playhead |
| `M` | Merge active caption with next caption |
| `H` | Toggle word highlight / importance |
| `Tab` / `Shift+Tab` | Jump to next / previous caption |

---

## Architecture

One server, one port, and a page that is the studio:

```text
browser / phone / desktop window ──► :8000  rust/crates/server (axum)
                                           ├─ answered in Rust: the built page, media, export,
                                           │  sharing, pairing, presets, drafts, the AI hub
                                           └─ the rest ──► pipes ──► backend/worker.py
                                                                    (the Python half, no port)
```

The Python helper is a child process the server starts and talks to over pipes; it is not a second web server, and there
is no second port to open. Requests handed to it carry the caller's real address, so its own checks decide owner or guest
exactly as the front door did.

```text
Video-Editor/
├── rust/
│   ├── crates/server/          # videostudio: the server on :8000
│   │   ├── src/lib.rs          #   the routes, the front door, the built page
│   │   ├── src/main.rs         #   the `videostudio` command
│   │   ├── src/pairing.rs      #   the QR code a phone scans
│   │   ├── src/sharing.rs      #   owner/guest gate, family PIN, watch links
│   │   ├── src/editor.rs       #   one-pass export: timeline, layers, canvas, audio mix
│   │   ├── src/ass.rs          #   ASS subtitles (the 216 presets)
│   │   ├── src/quality.rs      #   picture and sound diagnostics
│   │   ├── src/enhancer.rs     #   adaptive filter graphs, A/B frames
│   │   ├── src/compressor.rs   #   NVENC rate control, target sizes
│   │   ├── src/ai/             #   the AI hub: catalog, providers, engines, downloads
│   │   ├── src/worker.rs       #   the Python helper, over pipes
│   │   └── data/               #   presets, effects, emoji tables (built in)
│   └── crates/desktop/         # the desktop window (Tauri)
├── backend/                    # the Python half
│   ├── worker.py               #   the helper the server runs (stdin/stdout)
│   ├── api.py                  #   the REST routes it still answers
│   ├── transcriber.py          #   Faster-Whisper + VAD + waveform
│   ├── text_normalizer.py      #   Auto-Correct: rules, then an optional local proofreader
│   ├── auto/                   #   Auto Edit: the one-press pipeline and its Review data
│   ├── ai/                     #   providers, routing, local engines
│   └── agent/                  #   the editing assistant
├── frontend/
│   ├── src/                    # the studio (React 19, Vite, Tailwind 4)
│   ├── src/phone/              # the phone app the QR code opens
│   ├── phone/index.html        # its own page, built together with the studio
│   └── dist/                   # the built page the server serves at /
├── engines/                    # local engines: llama.cpp, ACE-Step, DeepFilterNet, Real-ESRGAN
├── models/                     # model files (`models/ai/...`)
├── presets/                    # default_presets.json (216), user_presets.json
├── fonts/                      # Vazirmatn, Anton, Bebas Neue, Montserrat, Lalezar, ...
├── uploads/  output/  cache/   # your files: in, out, and the things made along the way
├── drafts/                     # saved projects
├── run.sh  setup.sh            # the launcher and the source installer
├── install.sh                  # the one-line installer
└── PRODUCTION.md               # Windows, hardware, offline installs
```

### Tests

```bash
cargo test --manifest-path rust/Cargo.toml -p videostudio   # the server, including pairing and the sharing rules
cd frontend && npm run lint && node --test tests/*.test.ts  # the page
./.venv/bin/python -m pytest backend -q                     # the Python half
```

## License

The original project code here is licensed under the [GNU General Public License, version 3 only](../LICENSE)
(SPDX: `GPL-3.0-only`). Third-party fonts, data, dependencies and separately downloaded models keep their own terms; see
[Third-party notices](../THIRD_PARTY_NOTICES.md).
