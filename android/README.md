# Makia Auto Video Mobile

A dependency-light native Android companion for Video-Editor. The phone plays the selected clip locally and the chosen Studio server renders the MP4. The editor includes an interactive local filmstrip, in/out handles and accessible trim sliders, source preview, mute, speed, rotation, real server progress, and Android’s file picker to save the result.

## Build

Use JDK 21, Android SDK 36 with Build Tools 36.0.0, and set `ANDROID_HOME` to that SDK. From this directory:

```sh
./gradlew :app:assembleDebug :app:lintDebug :app:testDebugUnitTest
./tests/check-endpoint.sh
# Optional local HTTPS transport test: JSON_JAR=/path/to/json.jar ./tests/check-transport.sh
```

A build is split by CPU type, so one APK carries only the native libraries a phone can run: the debug output is `app/build/outputs/apk/debug/app-arm64-v8a-debug.apk`, the same for `armeabi-v7a`, `x86` and `x86_64`, plus `app-universal-debug.apk` that runs on any of them. `./gradlew :app:installDebug` picks the right one for a connected phone by itself. The launcher label is **Makia Auto Video Mobile**. This debug preview installs as `com.makia.studio.motionpreview`, separately from the production ID `com.makia.studio`. Never distribute the debug APK as a production release. This app does not use the desktop editor WebView, does not send telemetry, and does not need broad storage permission.

## Pair by scanning the desktop's code

The desktop's **Share → Pair with phone** card draws a QR code of `makia://pair?o=<https origin>&t=<token>` (the
**Android app** tab). Turn on the three variables the desktop needs first — `VIDEOSTUDIO_REMOTE_PORT`,
`VIDEOSTUDIO_REMOTE_TOKEN_FILE` and `VIDEOSTUDIO_REMOTE_PUBLIC_ORIGIN` — and the card draws the code instead of telling
you which one is missing.

On the phone, point the camera at the code and open the link: Android hands it to this app (the `makia` scheme is declared
in `AndroidManifest.xml`), which fills the connect form with the origin and the token and opens it, ready for
**Connect**. The token is never logged. After a verified pairing it is remembered on the phone AES-GCM-encrypted
with an Android Keystore key (only ciphertext lives in preferences), so reopening the app reconnects without
re-typing it; **Forget computer** in the connect dialog erases the remembered pairing.

If the camera app will not hand a custom scheme over (some do not), type the same two values into the form; the card
shows the origin, and the token is in the file named by `VIDEOSTUDIO_REMOTE_TOKEN_FILE`.

## Choose a render node

You need a **Makia Studio server with authenticated remote editing API v1**, not an AI inference provider key or an arbitrary VPS address. Provider, VPS, and Home are three labeled address slots for that same compatible service. The existing Video-Editor owner/admin port is not a compatible public mobile endpoint. Do not expose it.

- **Provider:** Enter the HTTPS origin your provider gives you for a compatible Studio deployment, and the Studio pairing token.
- **VPS:** Run Studio’s separate remote editing listener behind your TLS reverse proxy and pair the proxy’s HTTPS origin and Studio token. Keep the owner/admin listener unreachable from the public network.
- **Home laptop:** Run the same separate ingress on your laptop. Use a DNS name you control (for example, `studio.example.net`), an HTTPS certificate that Android trusts, and local DNS mapping that hostname to the laptop’s LAN address. A DNS-01 certificate challenge can issue a publicly trusted certificate without opening HTTP, HTTPS, or Studio ports to the internet. Bind the reverse proxy to the laptop’s private interface and allow TCP 443 only from your LAN in its firewall; leave the origin services on loopback and do not add router port forwards. Verify the phone resolves the name to your laptop on that Wi-Fi. A private VPN with a trusted HTTPS name is an alternative. A raw LAN HTTP URL or untrusted self-signed certificate is not supported.

Enter **only the HTTPS origin**, with no URL path or prefix. The app remembers addresses by slot and, after a
verified pairing, the encrypted token described above. TLS verification is Android’s normal validation. Redirects are blocked so the token and media cannot be forwarded to a different origin. Source media is uploaded only when you tap **Render MP4**, not when you import or preview it.

## No pairing needed: shared links and the browser studio

The home screen starts with two buttons that need no pairing at all:

- **Watch a shared video** — paste a link someone sent you (a `/watch/…` share link or any studio address) and it
  opens in the phone's browser. This is the same link any browser can open without the app.
- **Open Makia in my browser** — paste the studio address shown on the computer's Share tab (for example
  `http://192.168.1.5:8000` on home Wi-Fi) and the full editor opens in the phone's browser, remembering the
  address for next time.

These browser paths accept plain http on the home network because they never carry the pairing token. The
native pairing/API path above is unchanged: HTTPS-only, token-authenticated, redirects blocked.

## Scope

Makia Auto Video Mobile edits one source clip at a time: trim, mute, speed, and rotation. Processing and export are server-side; preview uses Android’s hardware-supported codecs, so some valid server formats may not play on the phone. If duration can’t be read locally, the server can render the whole clip. The host can enforce a stricter upload limit than the app’s 1 GiB cap. Downloads on the phone are capped at 2 GiB; accessible filesystem space is checked for local destinations. Request cancellation stops the phone from waiting or transferring; a render already accepted by the server can continue. Phone process death ends the current session, not an accepted server job.

The client calls these authenticated routes: `GET /api/health`, `POST /api/upload` (multipart `file`), `POST /api/edit/export`, `GET /api/tasks/{task_id}`, and `GET /api/media/stream?path=…` for the completed file.

### Appearance

Tap **Appearance** for **Material You / System**, **Light** or **Dark**.
System follows Android's night setting and uses the system palette on Android 12
and newer. Switching modes recolors the current view rather than rebuilding the
Activity, so it does not reset the current clip, trim, server or export.
Glass-like gradients apply only to interface controls and panels; video frames
are not recolored or blurred. Motion is brief and follows Android's animator
setting. No account or server settings are changed by appearance controls.

### Local draft

Makia Auto Video Mobile keeps one draft on the phone when Android's document picker grants
lasting read access. It saves the source reference and trim, playhead, audio,
speed, and rotation settings. It doesn't duplicate your video or store server
credentials, active transfers, or rendered files. A temporary or revoked
document permission is shown in the editor. Use **Clear draft** to remove the
local edits and release the source grant; the original clip and saved MP4 files
are not changed. Imported video still needs a compatible host for rendering.

## Full studio on the phone

The native screen above is the quick cut (one clip, trim, mute, speed, rotation). For everything else the desktop
editor has, turn on the full studio on the server and press **Open the full studio** in the app:

```bash
HOST=127.0.0.1 PORT=8000 \
  VIDEOSTUDIO_REMOTE_PORT=8043 \
  VIDEOSTUDIO_REMOTE_TOKEN_FILE="$HOME/.config/makiaautovideo/mobile.token" \
  VIDEOSTUDIO_REMOTE_PUBLIC_ORIGIN=https://studio.example.net \
  VIDEOSTUDIO_REMOTE_FULL_UI=1 \
  ./run.sh --serve
```

With `VIDEOSTUDIO_REMOTE_FULL_UI=1`, the paired phone opens the same page the desktop shows, in the app (a WebView),
signed in with a twelve-hour session cookie: every tab (Studio, Auto Edit, Captions, Timeline, Audio, Effects, AI Models,
Share ...), every tool, the same project store. The cookie is made from the pairing token once (`POST /pair/session`),
is `HttpOnly; Secure; SameSite=Strict`, never touches the pairing code, and dies when the studio restarts. The token
itself is still never written to the phone's storage. The native quick editor stays as it is, for a fast trim on the go.

What still differs from a desktop browser is what the phone itself provides: the page's phone layout is used, file
picks go through Android's document picker, and the camera and microphone are only given to the page after Android's
own permission prompts. A phone has less memory than a laptop, so very large projects are happier on the desktop.
### Production Android release gate

Run `./gradlew :app:lintDebug :app:testDebugUnitTest :app:assembleRelease`.
The repository intentionally stores no signing key or passwords. The release
variant uses the production package and is non-debuggable, but without a key
Gradle writes unsigned split APKs
(`app/build/outputs/apk/release/app-<abi>-release-unsigned.apk` and
`app-universal-release-unsigned.apk`), and Android refuses to install those with
"problem parsing the package" until the Android release owner signs them.

To build an installable release APK on your own machine, copy
`keystore.properties.example` to the git-ignored `keystore.properties`, create
the key it names once with the `keytool` line in that file, and run
`assembleRelease` again: Gradle then signs every split, so
`app/build/outputs/apk/release/app-arm64-v8a-release.apk` installs on a modern
phone straight away. A phone only accepts an update signed by the same key, so
keep that keystore and its passwords and reuse them for every later build; the
debug keystore is never used for a release.

For a direct-download APK, align the unsigned output with the Android SDK
Build-Tools 36.0.0 `zipalign -P 16 -f 4`, then use `apksigner sign --ks` with
the preserved, owner-controlled production keystore. Let the tooling prompt for
passwords or use a protected secret injection mechanism; do not store passwords
or the keystore here. Do not use the debug keystore. Verify the resulting APK
against the independently pinned production certificate before attaching it:

```bash
android/tests/check-release-apk.sh /path/to/Makia-Auto-Video-Mobile.apk     "$ANDROID_RELEASE_CERT_SHA256" 0.1.5 6
```

The verifier rejects previews, debuggable packages, unsigned APKs, a debug or
unrecognized signer, and mismatched versions. When publishing, always use the
same controlled signer for future in-place updates. A build using a new
production package cannot upgrade a preview in place; it installs alongside it.
If publishing through Google Play rather than direct download, produce an
Android App Bundle with `./gradlew :app:bundleRelease` and follow the separate
Play App Signing and track verification process.

The desktop release workflow currently checks Linux installation and the
Windows WSL launcher, and publishes the Linux installer/checksum. It is not
an Android release gate. Run Android build/tests in the same release workflow
before promoting Android, verify the APK signing certificate, and on a physical
phone exercise install, local draft recovery, trusted pairing and an actual
render/download. Windows hosts must set up the backend within WSL and expose
only the dedicated HTTPS mobile ingress, not the desktop-owner service.

### Control room (0.2 previews)

**Studio host** is selected by default. Pair a compatible laptop or VPS (or
managed Studio host) over trusted HTTPS. Importing, previewing, connecting and
recovering a draft work before a model is ready. Editing controls unlock only
when the selected engine confirms a verified compatible model; older API-v1
hosts must enable or upgrade the versioned mobile control API.

Host model installation is explicit and uses only the server administrator’s
allowlisted catalog. The phone displays status (and percentage when available).
It does not download weights from arbitrary URLs or run desktop commands.
The assistant receives your question and the current edit timings/settings,
not the video or an Android file path. Each question is independent. Choose
**Apply edit** to accept a validated proposal, or **Keep original**. Nothing
renders or uploads automatically. The app rechecks readiness before submitting
a host render.

**On phone** is optional and requires Android 8.1 or later. Tap **Download
face model** to fetch a pinned, verified ~230 KB YuNet model. The offline
analyzer samples up to 24 video frames and suggests a short highlight where a
face is visible; it does not identify people or upload clips. This is not
offline chat and is not equivalent to the desktop editor. The app does not
enable wallpaper colors by default.

On-phone **Save local trim** is available for supported H.264/HEVC MP4 sources
with zero or one AAC audio track. It remuxes up to 60 seconds and 128 MiB,
does not re-encode, and does not preserve subtitles or timed metadata.
The review shows the requested and actual keyframe-aligned interval before
Android asks where to save. Speed, mute, and rotation edits require Studio.
Makia does not upload on-phone edits; choose local source and destination
providers if you want those files to stay entirely on-device. Android devices
and document providers differ, so test this workflow on your hardware.

When a Studio host advertises output presets, **Output quality** offers
Original size, Balanced (1920-pixel long edge), and Compact (1280-pixel long
edge). This only affects a deliberately submitted Studio render, and never
changes the local preview or on-phone trim.

### Studio Auto Edit (Android)

Choose **Auto Edit on Studio** and pair a compatible laptop, VPS, or managed
Studio host over the existing trusted HTTPS connection. The host must
advertise Auto Edit and report a ready, isolated worker and model. **On phone**
is still a separate, offline face-highlight and supported trim/remux workflow;
it does not run the Studio pipeline.

The Android flow separates clip upload/preparation from starting the job.
Open **Studio settings** for the controls and prerequisites advertised by that
host, including advanced grouped choices. A prior host with the basic options
API may offer a narrower setup. Start explicitly, then watch progress, cancel
a running job, or retry when the host permits it. Closing the panel stops phone
polling, not the server job. The app remembers one opaque job ID with its paired
host address. Pair to the same host again after relaunch; pairing credentials,
captions, media bytes and transcripts are not stored with the job ID.

Once a job is ready, review the bounded caption sample and the actual MP4
preview. Compatible hosts can also show actual cuts, overlays, and review flags.
Source-time timestamps describe the source, not locations in the edited
preview. There is no mobile multitrack or caption editor in this build. Preview download is capped at 48 MiB and
cached temporarily on the phone. Explicitly approve export, then choose an
Android destination to save the final MP4. Uploads are bounded to 512 MiB, ten
minutes, and up to 4K subject to host validation. No new background job runs
or clip upload begins just because the panel is opened. Forgetting a job only
removes the phone checkpoint. If the host advertises safe discard, a separate
confirmed action removes the job’s generated media, not the source upload or
any copy already saved on the phone.
