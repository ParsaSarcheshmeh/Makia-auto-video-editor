#!/usr/bin/env bash
set -euo pipefail
: "${JSON_JAR:?Set JSON_JAR to org.json:json:20260814}"
: "${STUDIO_TEST_TOKEN:?Set STUDIO_TEST_TOKEN for the disposable HTTPS fixture}"
if [[ "$#" != 3 ]]; then
  echo 'Usage: check-real-server.sh https://fixture.example synthetic-input.mp4 output.mp4' >&2
  exit 2
fi
JSON_JAR="$(realpath "$JSON_JAR")"
input="$(realpath "$2")"
output="$(realpath -m "$3")"
cd "$(dirname "$0")/.."
classes=$(mktemp -d)
trap 'rm -rf -- "$classes"' EXIT
javac -classpath "$JSON_JAR" -d "$classes" app/src/main/java/com/makia/studio/{Endpoint,StudioApi}.java tests/RealStudioClientCheck.java
java -cp "$classes:$JSON_JAR" com.makia.studio.RealStudioClientCheck "$1" "$input" "$output"
