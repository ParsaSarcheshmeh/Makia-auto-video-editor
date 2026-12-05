#!/usr/bin/env bash
# Validates an APK already signed with the pinned production certificate.
set -euo pipefail
export LC_ALL=C

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 RELEASE.apk EXPECTED_SIGNER_SHA256 VERSION_NAME [VERSION_CODE]" >&2
  exit 2
fi
apk=$1
expected_signer=${2,,}
version=$3
version_code=${4:-}
sdk=${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}
if [[ ! -s "$apk" || ! "$expected_signer" =~ ^[a-f0-9]{64}$ || ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ || ( -n "$version_code" && ! "$version_code" =~ ^[1-9][0-9]*$ ) ]]; then
  echo "Supply an APK, a SHA-256 certificate digest, a stable version name, and optionally the version code." >&2
  exit 2
fi
if [[ -z "$sdk" ]]; then echo "Set ANDROID_HOME to the Android SDK." >&2; exit 2; fi
tools="$sdk/build-tools/36.0.0"
[[ -x "$tools/aapt2" && -x "$tools/apksigner" ]] || { echo "Install Android Build-Tools 36.0.0." >&2; exit 2; }

badging=$("$tools/aapt2" dump badging "$apk")
package=${badging%%$'\n'*}
[[ "$package" == "package: name='com.makia.studio' "* ]]
[[ "$package" == *" versionName='$version' "* ]]
if [[ -n "$version_code" ]]; then [[ "$package" == *" versionCode='$version_code' "* ]]; fi
grep -Fx "application-label:'Makia Auto Video Mobile'" <<< "$badging" >/dev/null
grep -Fx "minSdkVersion:'26'" <<< "$badging" >/dev/null
if grep -Fxq "application-debuggable" <<< "$badging"; then
  echo "Rejecting a debuggable APK." >&2
  exit 1
fi

identity=$("$tools/apksigner" verify --print-certs "$apk")
if grep -Eiq '^Signer #[0-9]+ certificate DN:.*CN=Android Debug([, ]|$)' <<< "$identity"; then
  echo "Rejecting the Android debug signing certificate." >&2
  exit 1
fi
mapfile -t signers < <(sed -nE 's/^Signer #[0-9]+ certificate SHA-256 digest: ([0-9a-fA-F]{64})$/\1/p' <<< "$identity")
[[ ${#signers[@]} == 1 && ${signers[0],,} == "$expected_signer" ]]
printf 'Verified Makia Auto Video Mobile %s, non-debuggable, package com.makia.studio, pinned release signer.\n' "$version"
sha256sum "$apk"
