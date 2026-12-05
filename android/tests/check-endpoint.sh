#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
javac -d "$d" app/src/main/java/com/makia/studio/Endpoint.java tests/EndpointTest.java
java -ea -cp "$d" com.makia.studio.EndpointTest
