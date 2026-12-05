#!/usr/bin/env bash
# prepare_desktop_runtime.sh - stage the studio's files where the desktop app's bundle picks them up.
#
# The desktop app (rust/crates/desktop) is a small native window; the studio itself (the page, the Python half, the
# fonts and presets) travels with it as Tauri "resources". This copies exactly what a release needs into
# rust/crates/desktop/runtime/, which tauri.conf.json maps into the bundle. The first start then downloads only what a
# person's computer decides (Python, packages, maybe ffmpeg) - see rust/crates/desktop/src/bootstrap.rs.
#
# Run from the repository root before `tauri build`:
#   ./scripts/prepare_desktop_runtime.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/rust/crates/desktop/runtime"
cd "$ROOT"

echo "Building the web page ..."
(cd frontend && npm ci && npm run build)

echo "Staging into $OUT ..."
rm -rf "$OUT"
mkdir -p "$OUT"

# Only tracked files, so local videos, uploads and a developer's own settings never enter a release.
git ls-files -z -- backend fonts presets backdrops requirements.txt requirements-nvidia.txt LICENSE THIRD_PARTY_NOTICES.md \
    | tar --null -T - -cf - | tar -xf - -C "$OUT"
cp -R frontend/dist "$OUT/frontend-dist"
mkdir -p "$OUT/frontend"
mv "$OUT/frontend-dist" "$OUT/frontend/dist"

# Python caches are not part of a release.
find "$OUT/backend" -name '__pycache__' -type d -prune -exec rm -rf {} +

echo "Done: $(du -sh "$OUT" | cut -f1) in $OUT"