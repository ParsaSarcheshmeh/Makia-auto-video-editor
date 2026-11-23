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

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "Building the web page ..."
(cd frontend && npm run build >"$STAGE/build.log" 2>&1) || { cat "$STAGE/build.log"; echo "The web page did not build."; exit 1; }

echo "Packing the studio ..."
tar -czf "$STAGE/payload.tar.gz" \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='backend/gloss.json' \
    --exclude='frontend/node_modules' --exclude='frontend/tests' \
    --exclude='presets/user_presets.json' \
    --owner=0 --group=0 --numeric-owner \
    backend \
    frontend/dist frontend/src frontend/public frontend/index.html frontend/package.json frontend/package-lock.json \
    frontend/vite.config.ts frontend/tsconfig.json frontend/tsconfig.app.json frontend/tsconfig.node.json \
    fonts presets \
    $(ls backdrops/*.png backdrops/*.json 2>/dev/null) \
    scripts/setup_ai_engines.sh scripts/export_filled_pause.py \
    run.sh setup.sh requirements.txt requirements-nvidia.txt README.md

SUM="$(sha256sum "$STAGE/payload.tar.gz" | cut -d' ' -f1)"
mkdir -p "$ROOT/dist"
sed -e "s/@VERSION@/$VERSION/" -e "s/@PAYLOAD_SHA256@/$SUM/" scripts/installer/header.sh > "$OUT"
cat "$STAGE/payload.tar.gz" >> "$OUT"
chmod 755 "$OUT"
echo "Made $OUT ($(du -h "$OUT" | cut -f1), version $VERSION)"
echo "Give people this one file; they run:  bash VideoStudio-Setup.run"
