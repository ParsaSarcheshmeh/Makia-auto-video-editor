#!/usr/bin/env bash
# make_installer.sh — build the one-file installer: dist/VideoStudio-Setup.run
#
#   ./scripts/make_installer.sh            version = today's date (2026.10.09)
#   ./scripts/make_installer.sh 1.2.0      a version of your choice
#
# The file is scripts/installer/header.sh (the installing script, with the version and the payload's checksum filled
# in) followed by a tar.gz of everything the studio needs to run: the server, the built web page (so the person installing
# needs no Node.js), fonts, presets, the starter backgrounds and the launch scripts. Left out on purpose: models, engines,
# your memory, settings, uploads, outputs, drafts, your own presets and every cache: those belong to each person.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-$(date +%Y.%m.%d)}"
OUT="$ROOT/dist/VideoStudio-Setup.run"
cd "$ROOT"
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || { echo "Build this installer on Linux x86-64." >&2; exit 1; }
[[ "$VERSION" =~ ^[0-9A-Za-z][0-9A-Za-z._+-]*$ ]] || { echo "Invalid installer version." >&2; exit 1; }

mkdir -p "$ROOT/dist"
STAGE="$(mktemp -d "$ROOT/dist/.installer.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

echo "Building the web page ..."
(cd frontend && npm ci && VITE_MAKIA_BUILD_TAG="$VERSION" VITE_MAKIA_PREVIEW_BASE="" npm run build >"$STAGE/build.log" 2>&1) || { cat "$STAGE/build.log"; echo "The web page did not build."; exit 1; }

echo "Building the studio server ..."
(cd rust && cargo build --locked --release -p videostudio --target-dir target)
install -Dm755 rust/target/release/videostudio "$STAGE/bin/videostudio"

echo "Packing the studio ..."
# Take source and starter assets from the Git file list so local videos and custom backdrops cannot enter a release.
git ls-files -z -- backend frontend/src frontend/public frontend/*.json frontend/index.html frontend/vite.config.ts \
    fonts presets backdrops scripts/setup_ai_engines.sh scripts/export_filled_pause.py scripts/studio_tui.py \
    run.sh setup.sh requirements.txt requirements-nvidia.txt README.md PRODUCTION.md LICENSE THIRD_PARTY_NOTICES.md > "$STAGE/files"
tar -czf "$STAGE/payload.tar.gz" \
    --exclude=backend/gloss.json --exclude=presets/user_presets.json \
    --owner=0 --group=0 --numeric-owner --null -T "$STAGE/files" \
    frontend/dist -C "$STAGE" bin/videostudio

SUM="$(sha256sum "$STAGE/payload.tar.gz" | cut -d' ' -f1)"
# Replace the completed installer atomically so a running installer can keep reading its own payload.
bundle="$STAGE/VideoStudio-Setup.run"
sed -e "s/@VERSION@/$VERSION/" -e "s/@PAYLOAD_SHA256@/$SUM/" scripts/installer/header.sh > "$bundle"
cat "$STAGE/payload.tar.gz" >> "$bundle"
chmod 755 "$bundle"
mv -f "$bundle" "$OUT"
echo "Made $OUT ($(du -h "$OUT" | cut -f1), version $VERSION)"
echo "Give people this one file; they run:  bash VideoStudio-Setup.run"
