#!/usr/bin/env bash
# Makia-auto-video-editor — one-file installer for Linux (x86-64).
#
#   bash VideoStudio-Setup.run              install (asks one question), then open the studio in the browser
#   bash VideoStudio-Setup.run --yes        install without questions
#   bash VideoStudio-Setup.run --help       every option
#
# What it does, every step safe to run again (running a newer installer updates the studio and keeps your models,
# settings and what the studio learned):
#   1. unpacks the studio into ~/.local/share/videostudio (or --dir);
#   2. fetches uv, which brings its own Python 3.12, and installs the studio's Python packages into it
#      (plus the CUDA libraries for Whisper on an NVIDIA computer) — nothing is installed system-wide, no sudo;
#   3. fetches a complete ffmpeg when the system has none or one that cannot draw subtitles;
#   4. adds "Makia-auto-video-editor" to the applications menu and a `videostudio` command, and optionally starts it with the computer;
#   5. starts the studio and opens it. The AI engines and models are then picked and downloaded inside the studio
#      (a window offers what this computer needs, with one button).
# The compressed studio follows the line __VIDEOSTUDIO_PAYLOAD_BELOW__ at the end of this file.
set -euo pipefail

VERSION="@VERSION@"
PAYLOAD_SHA256="@PAYLOAD_SHA256@"
UV_VERSION="0.12.24"
FFMPEG_URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz"
PY_VERSION="3.12"

DEST="${XDG_DATA_HOME:-$HOME/.local/share}/videostudio"
BIN_DIR="$HOME/.local/bin"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
YES=0
START=1
AUTOSTART=""
UNINSTALL=0
WHEELHOUSE=""
PORT="${PORT:-8000}"
export HOST="${HOST:-127.0.0.1}"

say()  { printf '\033[1;35m==>\033[0m %s\n' "$*"; }
note() { printf '    %s\n' "$*"; }
die()  { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<EOF
Makia-auto-video-editor installer $VERSION

  --dir PATH        install into PATH (default: $DEST)
  --yes             do not ask anything (no autostart unless --autostart)
  --autostart       start the studio with the computer (a systemd user service)
  --no-autostart    do not start it with the computer
  --no-start        do not start the studio when the install is done
  --wheelhouse DIR  offline CPU setup with system Python 3.12, local wheels and system FFmpeg
  --port N          port of the studio (default 8000)
  --host IP         listen only on this IP (default 127.0.0.1; 0.0.0.0 exposes it to the LAN)
  --uninstall       remove the studio (asks before deleting your models and data)
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dir) DEST="$(realpath -m "${2:?--dir needs a folder}")"; shift ;;
        --yes|-y) YES=1 ;;
        --autostart) AUTOSTART=1 ;;
        --no-autostart) AUTOSTART=0 ;;
        --no-start) START=0 ;;
        --wheelhouse) WHEELHOUSE="$(realpath -e "${2:?--wheelhouse needs a folder}")" || die "wheelhouse does not exist"; shift ;;
        --port) PORT="${2:?--port needs a number}"; shift ;;
        --host) HOST="${2:?--host needs an IP address}"; shift ;;
        --uninstall) UNINSTALL=1 ;;
        --help|-h) usage; exit 0 ;;
        *) usage; die "unknown option $1" ;;
    esac
    shift
done

ask() {     # ask "question" default(y/n) -> 0 for yes
    local answer
    if [ "$YES" = 1 ] || [ ! -t 0 ]; then [ "$2" = y ]; return; fi
    read -r -p "    $1 [$( [ "$2" = y ] && echo Y/n || echo y/N )] " answer || answer=""
    answer="${answer:-$2}"
    [[ "$answer" =~ ^[Yy] ]]
}

fetch() {   # fetch URL FILE   (a progress bar only in a terminal; resumes after a dropped connection)
    if command -v curl >/dev/null 2>&1; then
        local bar=(-sS)
        [ -t 2 ] && bar=(--progress-bar)
        curl -fL --retry 8 --retry-delay 5 --retry-all-errors --connect-timeout 30 --speed-time 45 --speed-limit 1024 -C - "${bar[@]}" -o "$2" "$1"
    elif command -v wget >/dev/null 2>&1; then
        local bar=(-q)
        [ -t 2 ] && bar=(-q --show-progress)
        wget "${bar[@]}" --tries=8 --read-timeout=60 -c -O "$2" "$1"
    else
        die "neither curl nor wget is installed; install one of them (e.g. sudo apt install curl) and run this again"
    fi
}

retry() {   # retry CMD...: up to 4 tries with a pause, for steps that download (slow or unsteady connections)
    local n
    for n in 1 2 3 4; do
        "$@" && return 0
        [ "$n" = 4 ] && break
        note "that did not finish (try $n of 4); trying again in 10 s"
        sleep 10
    done
    die "could not finish: $* — check the internet connection and run the installer again (it continues where it stopped)"
}

stop_running() {
    if systemctl --user is-active --quiet videostudio.service 2>/dev/null \
        && [ "$(systemctl --user show -p WorkingDirectory --value videostudio.service 2>/dev/null)" = "$DEST" ]; then
        systemctl --user stop videostudio.service || true
    fi
    if [ -f "$DEST/logs/server.pid" ]; then
        kill -INT "$(cat "$DEST/logs/server.pid")" 2>/dev/null || true
        sleep 2
        rm -f "$DEST/logs/server.pid"
    fi
}

uninstall() {
    # A mistyped --dir can point anywhere. Only remove a directory previously registered by this installer.
    [ -f "$DEST/VERSION" ] && [ -x "$DEST/run.sh" ] && [ -f "$DEST/installer.run" ] \
        || die "no installed studio found in $DEST (use --dir to point to a studio installation)"
    say "Removing Makia-auto-video-editor from $DEST"
    stop_running
    if [ -f "$UNIT_DIR/videostudio.service" ] && grep -Fq -- "$DEST" "$UNIT_DIR/videostudio.service"; then
        systemctl --user disable videostudio.service >/dev/null 2>&1 || true
        rm -f "$UNIT_DIR/videostudio.service"
        systemctl --user daemon-reload 2>/dev/null || true
    fi
    grep -Fq -- "$DEST" "$BIN_DIR/videostudio" 2>/dev/null && rm -f "$BIN_DIR/videostudio"
    grep -Fq -- "$DEST" "$APPS_DIR/videostudio.desktop" 2>/dev/null && rm -f "$APPS_DIR/videostudio.desktop"
    local data_size
    data_size="$(du -sh "$DEST/models" 2>/dev/null | cut -f1 || echo 0)"
    if ask "Also delete the downloaded AI models (${data_size:-0}), your settings and what the studio learned about you?" n; then
        rm -rf "$DEST"
        note "Everything was deleted."
    else
        # Saved projects can point to generated files in cache and custom presets. Remove only the program and its tools.
        local program_path
        for program_path in backend bin fonts frontend scripts logs tools .venv run.sh setup.sh requirements.txt \
            requirements-nvidia.txt README.md PRODUCTION.md icon.svg installer.run VERSION; do
            rm -rf -- "$DEST/$program_path"
        done
        note "The program was removed. Your models and data stay in $DEST (install again to use them)."
    fi
    exit 0
}

[ "$UNINSTALL" = 1 ] && uninstall

valid_host() {
    case "$HOST" in ::|::1) return 0 ;; esac
    [[ "$HOST" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || return 1
    local octet
    IFS=. read -r -a octets <<< "$HOST"
    for octet in "${octets[@]}"; do
        ((10#$octet <= 255)) || return 1
    done
}


# ── checks ───────────────────────────────────────────────────────────────
[ "$(uname -s)" = Linux ] || die "this installer is for Linux"
[ "$(uname -m)" = x86_64 ] || die "this installer is for 64-bit Intel/AMD computers (x86-64); this one is $(uname -m)"
[ "$(id -u)" != 0 ] || die "run the installer as your normal user, not as root (it installs into your home folder, no sudo needed)"
for tool in tar gzip; do command -v "$tool" >/dev/null 2>&1 || die "$tool is missing"; done
valid_host || die "--host must be an IPv4 address or ::/::1"
if [ "$HOST" = 0.0.0.0 ] || [ "$HOST" = :: ]; then
    note "warning: this exposes the studio on every network interface; use only on a trusted network"
fi

SELF="$(realpath "${BASH_SOURCE[0]}")"
PAYLOAD_LINE="$(awk '/^__VIDEOSTUDIO_PAYLOAD_BELOW__$/ { print NR + 1; exit }' "$SELF")"
[ -n "$PAYLOAD_LINE" ] || die "this installer file is damaged (no payload); download it again"
if command -v sha256sum >/dev/null 2>&1; then
    got="$(tail -n +"$PAYLOAD_LINE" "$SELF" | sha256sum | cut -d' ' -f1)"
    [ "$got" = "$PAYLOAD_SHA256" ] || die "this installer file is damaged (checksum mismatch); download it again"
fi

system_ffmpeg_ok() {
    local filters encoders
    command -v ffprobe >/dev/null 2>&1 || return 1
    filters="$(ffmpeg -hide_banner -filters 2>/dev/null)" || return 1
    encoders="$(ffmpeg -hide_banner -encoders 2>/dev/null)" || return 1
    [[ "$filters" = *" subtitles "* && "$encoders" = *" libx264 "* ]]
}

if [ -n "$WHEELHOUSE" ]; then
    [ -d "$WHEELHOUSE" ] || die "wheelhouse is not a directory"
    system_ffmpeg_ok || die "offline setup needs system FFmpeg and ffprobe with libass and libx264"
    if [ ! -x "$DEST/.venv/bin/python3" ]; then
        command -v python3.12 >/dev/null || die "offline setup needs system Python 3.12 with venv support"
    fi
fi

UPDATE=0
[ -x "$DEST/run.sh" ] && UPDATE=1
echo
say "Makia-auto-video-editor $VERSION"
if [ "$UPDATE" = 1 ]; then
    note "Updating the studio in $DEST (your models, settings and data stay)."
else
    note "Installing into $DEST"
fi
note "Needs about 2 GB now; the AI models you pick later in the studio are extra (2-20 GB)."
GPU=""
if [ "${VIDEOSTUDIO_CPU_INFERENCE:-}" != 1 ]; then
    GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)" || GPU=""
    GPU="${GPU%%$'\n'*}"
fi
note "Graphics card: ${GPU:-no NVIDIA card found (the studio uses the processor, or Vulkan for AMD/Intel)}"
if [ -z "$AUTOSTART" ]; then
    if ask "Start the studio automatically when you log in?" n; then AUTOSTART=1; else AUTOSTART=0; fi
fi
echo

# ── 1. the studio ────────────────────────────────────────────────────────
say "1/5 Unpacking the studio"
mkdir -p "$DEST"
stop_running
tail -n +"$PAYLOAD_LINE" "$SELF" | tar -xzf - -C "$DEST"
mkdir -p "$DEST/logs" "$DEST/tools"
if ! VIDEOSTUDIO_ROOT="$DEST" "$DEST/bin/videostudio" --version; then
    die "the included server could not start. Install the matching OpenCV runtime libraries for this build or use the README source setup for your distribution."
fi
echo "$VERSION" > "$DEST/VERSION"

# ── 2. Python and its packages ───────────────────────────────────────────
say "2/5 Python and the studio's packages"
if [ -n "$WHEELHOUSE" ]; then
    if [ ! -x "$DEST/.venv/bin/python3" ]; then
        python3.12 -m venv "$DEST/.venv"
    fi
    if ! "$DEST/.venv/bin/python3" -m pip --version >/dev/null 2>&1; then
        "$DEST/.venv/bin/python3" -m ensurepip
    fi
    PIP_CONFIG_FILE=/dev/null "$DEST/.venv/bin/python3" -I -m pip --isolated --disable-pip-version-check install --no-index --only-binary=:all: \
        --find-links "$WHEELHOUSE" -r "$DEST/requirements.txt"
else
    UV="$DEST/tools/uv/uv"
    if [ ! -x "$UV" ] || [ "$("$UV" --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]; then
        note "fetching uv $UV_VERSION"
        tmp="$(mktemp -d)"
        retry fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" "$tmp/uv.tar.gz"
        tar -xzf "$tmp/uv.tar.gz" -C "$tmp"
        mkdir -p "$DEST/tools/uv"
        install -m 755 "$tmp"/uv-*/uv "$UV"
        rm -rf "$tmp"
    fi
    # Everything uv fetches stays inside the studio's folder, so removing the folder removes it all. A slow connection gets
    # five minutes per read instead of uv's 30 seconds.
    export UV_PYTHON_INSTALL_DIR="$DEST/tools/python" UV_CACHE_DIR="$DEST/tools/uv-cache" UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300
    [ -t 1 ] || export UV_NO_PROGRESS=1
    if [ ! -x "$DEST/.venv/bin/python3" ]; then
        note "fetching Python $PY_VERSION"
        retry "$UV" python install "$PY_VERSION"
        "$UV" venv --python "$PY_VERSION" "$DEST/.venv"
    fi
    note "installing the packages (about 600 MB the first time)"
    retry "$UV" pip install --python "$DEST/.venv/bin/python3" -r "$DEST/requirements.txt"
    if [ -n "$GPU" ] && [ "${VIDEOSTUDIO_CPU_INFERENCE:-}" != 1 ]; then
        note "adding the CUDA libraries for Whisper on $GPU (about 1 GB)"
        retry "$UV" pip install --python "$DEST/.venv/bin/python3" -r "$DEST/requirements-nvidia.txt"
    fi
    "$UV" cache prune >/dev/null 2>&1 || true
fi

# ── 3. ffmpeg ────────────────────────────────────────────────────────────
say "3/5 ffmpeg"
if ls "$DEST"/engines/ffmpeg/*/bin/ffmpeg >/dev/null 2>&1; then
    note "already downloaded"
elif system_ffmpeg_ok; then
    note "using the system's ffmpeg ($(command -v ffmpeg))"
elif [ -n "$WHEELHOUSE" ]; then
    die "offline setup needs system FFmpeg and ffprobe with libass and libx264"
else
    note "the system has no ffmpeg that can draw subtitles: fetching a complete one (150 MB)"
    command -v xz >/dev/null 2>&1 || die "xz is missing (needed to unpack ffmpeg); install it (e.g. sudo apt install xz-utils) and run this again"
    tmp="$(mktemp -d)"
    retry fetch "$FFMPEG_URL" "$tmp/ffmpeg.tar.xz"
    mkdir -p "$DEST/engines/ffmpeg"
    tar -xJf "$tmp/ffmpeg.tar.xz" -C "$DEST/engines/ffmpeg"
    echo ffmpeg-static > "$DEST/engines/ffmpeg/.unpacked-by-videostudio"
    rm -rf "$tmp"
fi

# ── 4. menu entry, command, autostart ────────────────────────────────────
say "4/5 Menu entry and the videostudio command"
mkdir -p "$BIN_DIR" "$APPS_DIR"
cat > "$BIN_DIR/videostudio" <<EOF
#!/usr/bin/env bash
# The command and desktop shortcut open the terminal console by default.
DEST="$DEST"
export PORT="\${PORT:-$PORT}"
export HOST="\${HOST:-$HOST}"
if [[ \$# -eq 0 ]]; then
    exec "\$DEST/run.sh"
fi
case "\${1:-}" in
    tui) exec "\$DEST/run.sh" ;;
    stop)
        if systemctl --user is-active --quiet videostudio.service 2>/dev/null; then systemctl --user stop videostudio.service; fi
        [ -f "\$DEST/logs/server.pid" ] && kill -INT "\$(cat "\$DEST/logs/server.pid")" 2>/dev/null; rm -f "\$DEST/logs/server.pid"; exit 0 ;;
    log) exec tail -n 100 -f "\$DEST/logs/server.log" ;;
    uninstall) exec bash "\$DEST/installer.run" --uninstall --dir "\$DEST" ;;
esac
if [ -f "$UNIT_DIR/videostudio.service" ] && grep -Fq -- "\$DEST" "$UNIT_DIR/videostudio.service"; then
    systemctl --user start videostudio.service
    exec "\$DEST/run.sh" --open-only
fi
if [ -f "\$DEST/logs/server.pid" ] && kill -0 "\$(cat "\$DEST/logs/server.pid")" 2>/dev/null; then
    exec "\$DEST/run.sh" --open-only
fi
nohup "\$DEST/run.sh" --open >"\$DEST/logs/server.log" 2>&1 &
echo \$! > "\$DEST/logs/server.pid"
echo "Makia-auto-video-editor is starting: http://localhost:\$PORT  (videostudio stop | videostudio log)"
EOF
chmod 755 "$BIN_DIR/videostudio"
cp "$DEST/frontend/dist/favicon.svg" "$DEST/icon.svg" 2>/dev/null || true
cat > "$APPS_DIR/videostudio.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Makia-auto-video-editor
GenericName=AI video editor
Comment=Edit videos, make subtitles and let AI do the first cut
Exec="$BIN_DIR/videostudio"
Icon=$DEST/icon.svg
Terminal=true
Categories=AudioVideo;Video;AudioVideoEditing;
EOF
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
cp "$SELF" "$DEST/installer.run" 2>/dev/null || true      # `videostudio uninstall` runs it

if [ "$AUTOSTART" = 1 ] && command -v systemctl >/dev/null 2>&1; then
    mkdir -p "$UNIT_DIR"
    if [ -f "$UNIT_DIR/videostudio.service" ] && ! grep -Fq -- "$DEST" "$UNIT_DIR/videostudio.service"; then
        note "a different videostudio.service already exists; autostart was left as it is"
    else
        cat > "$UNIT_DIR/videostudio.service" <<EOF
[Unit]
Description=Makia-auto-video-editor (video editor on port $PORT)
After=network.target

[Service]
Type=simple
WorkingDirectory=$DEST
Environment=PORT=$PORT
Environment=HOST=$HOST
ExecStart="$DEST/run.sh" --serve
KillSignal=SIGINT
TimeoutStopSec=20
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
        systemctl --user daemon-reload
        systemctl --user enable videostudio.service >/dev/null 2>&1
        note "it starts by itself when you log in"
    fi
fi
case ":$PATH:" in *":$BIN_DIR:"*) ;; *) note "(add $BIN_DIR to your PATH to type 'videostudio' in a terminal)";; esac

# ── 5. start ─────────────────────────────────────────────────────────────
say "5/5 Done"
note "Open it any time from your applications menu (Makia-auto-video-editor) or with: $BIN_DIR/videostudio"
note "Remove it with: $BIN_DIR/videostudio uninstall"
if [ "$START" = 1 ]; then
    if [ -t 0 ] && [ -t 1 ]; then
        exec "$BIN_DIR/videostudio"
    fi
    # --yes installs often run over SSH or from a package script with no terminal. The console refuses that by
    # design, so start the server directly and leave it running.
    mkdir -p "$DEST/logs"
    nohup "$DEST/run.sh" --serve >"$DEST/logs/server.log" 2>&1 &
    echo $! > "$DEST/logs/server.pid"
    note "The studio is starting at http://localhost:$PORT (log: $DEST/logs/server.log)"
fi
exit 0
__VIDEOSTUDIO_PAYLOAD_BELOW__
