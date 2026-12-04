#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="ParsaSarcheshmeh/Makia-auto-video-editor"
RELEASE="https://github.com/${REPOSITORY}/releases/latest/download"
INSTALLER="VideoStudio-Setup.run"
CHECKSUM="${INSTALLER}.sha256"

usage() {
    cat <<EOF
Makia-auto-video-editor quick installer

Usage:
  curl -fsSL https://raw.githubusercontent.com/${REPOSITORY}/main/install.sh | bash
  curl -fsSL https://raw.githubusercontent.com/${REPOSITORY}/main/install.sh | bash -s -- --no-start

Downloads the latest stable Linux x86-64 release, verifies its SHA-256, and
passes any remaining arguments to the full installer. The installer uses a
per-user directory and does not require sudo.
EOF
}

fail() {
    printf 'Makia-auto-video-editor installer: %s\n' "$*" >&2
    exit 1
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi

[[ "$(uname -s)" == "Linux" ]] || fail "the quick installer supports Linux x86-64; see the platform guide for Windows/WSL."
[[ "$(uname -m)" == "x86_64" ]] || fail "this release supports x86-64, not $(uname -m)."
[[ "$(id -u)" != "0" ]] || fail "run as your normal user; sudo is not needed."
command -v curl >/dev/null 2>&1 || fail "curl is required."
command -v sha256sum >/dev/null 2>&1 || fail "sha256sum is required."

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT

fetch() {
    curl --fail --location --silent --show-error --retry 4 --retry-all-errors \
        --connect-timeout 20 --max-time 900 --output "$2" "$1"
}

printf 'Downloading the latest Makia-auto-video-editor release…\n'
fetch "${RELEASE}/${INSTALLER}" "$work/$INSTALLER" || fail "could not download the latest release. Check that a public stable release exists and try again."
fetch "${RELEASE}/${CHECKSUM}" "$work/$CHECKSUM" || fail "could not download the release checksum."

expected="$(awk 'NF { if (++n == 1) hash = $1; else exit 2 } END { if (n != 1) exit 2; print hash }' "$work/$CHECKSUM")" \
    || fail "the published checksum file is malformed."
[[ "$expected" =~ ^[[:xdigit:]]{64}$ ]] || fail "the published checksum is malformed."
actual="$(sha256sum "$work/$INSTALLER" | awk '{print $1}')"
[[ "$actual" == "$expected" ]] || fail "the downloaded installer failed SHA-256 verification."

printf 'Checksum verified. Starting the full installer…\n'
bash "$work/$INSTALLER" "$@"
