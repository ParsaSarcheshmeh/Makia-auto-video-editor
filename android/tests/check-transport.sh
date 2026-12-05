#!/usr/bin/env bash
set -euo pipefail
: "${JSON_JAR:?Set JSON_JAR to an org.json jar, e.g. org.json:json:20260814}"
JSON_JAR="$(realpath "$JSON_JAR")"
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
keytool -genkeypair -storetype PKCS12 -keystore "$d/temporary-test.p12" \
  -storepass temporarytest -keypass temporarytest -alias test-only -keyalg RSA -keysize 2048 \
  -validity 2 -dname 'CN=localhost' -ext SAN=dns:localhost,ip:127.0.0.1 > /dev/null 2>&1
javac --add-modules jdk.httpserver -classpath "$JSON_JAR" -d "$d" \
  app/src/main/java/com/makia/studio/{Endpoint,StudioApi}.java tests/StudioApiTest.java
java -ea --add-modules jdk.httpserver -cp "$d:$JSON_JAR" com.makia.studio.StudioApiTest "$d/temporary-test.p12"
