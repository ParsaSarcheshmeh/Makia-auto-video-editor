#!/usr/bin/env bash
# Invoked only from the independently approved production signing job.
set -euo pipefail
umask 077
export LC_ALL=C

if [ "$#" -ne 4 ]; then
  echo "Usage: $0 UNSIGNED.apk OUTPUT.apk VERSION_NAME VERSION_CODE" >&2
  exit 2
fi
unsigned=$1 out=$2 version=$3 code=$4
: "${ANDROID_HOME:?Android SDK is required}"
: "${MAKIA_ANDROID_KEYSTORE_B64:?missing production keystore secret}"
: "${MAKIA_ANDROID_KEYSTORE_PASSWORD:?missing production keystore password secret}"
[[ -s "$unsigned" && ! -e "$out" && "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ && "$code" =~ ^[1-9][0-9]*$ ]]
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pin=$(tr -d '\r\n' < "$scripts/../release-signer.sha256")
[[ "$pin" =~ ^[a-f0-9]{64}$ ]]
tools="$ANDROID_HOME/build-tools/36.0.0"
for app in aapt2 apksigner zipalign; do test -x "$tools/$app"; done
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
badging=$("$tools/aapt2" dump badging "$unsigned")
package=${badging%%$'\n'*}
[[ "$package" == "package: name='com.makia.studio' "* && "$package" == *" versionCode='$code' "* && "$package" == *" versionName='$version' "* ]]
grep -Fx "application-label:'Makia Auto Video Mobile'" <<< "$badging" >/dev/null
if grep -Fxq "application-debuggable" <<< "$badging" || "$tools/apksigner" verify "$unsigned" > /dev/null 2>&1; then
  echo "Only an unsigned, non-debuggable production APK can be signed." >&2
  exit 1
fi

printf '%s' "$MAKIA_ANDROID_KEYSTORE_B64" | base64 --decode > "$work/makia-production.p12"
printf '%s' "$MAKIA_ANDROID_KEYSTORE_PASSWORD" > "$work/keystore.pass"
unset MAKIA_ANDROID_KEYSTORE_B64 MAKIA_ANDROID_KEYSTORE_PASSWORD
keytool -exportcert -keystore "$work/makia-production.p12" -storetype PKCS12 \
  -storepass:file "$work/keystore.pass" -alias makia-mobile-production -file "$work/cert.der"
keyhash=$(sha256sum "$work/cert.der" | cut -d ' ' -f 1)
if [[ "$keyhash" != "$pin" ]]; then
  echo "The supplied keystore does not match the reviewed production signer." >&2
  exit 1
fi

"$tools/zipalign" -P 16 -f 4 "$unsigned" "$work/aligned.apk"
"$tools/apksigner" sign --ks "$work/makia-production.p12" \
  --ks-key-alias makia-mobile-production --ks-pass "file:$work/keystore.pass" \
  --out "$work/signed.apk" "$work/aligned.apk"
"$tools/zipalign" -P 16 -c 4 "$work/signed.apk"
bash "$scripts/check-release-apk.sh" "$work/signed.apk" "$pin" "$version" "$code"
cp -- "$work/signed.apk" "$out"
