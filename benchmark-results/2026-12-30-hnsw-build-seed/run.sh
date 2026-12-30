#!/usr/bin/env bash
# Runs the #231 protocol: 5 fresh JVMs per arm per dataset, arms interleaved, appending raw lines
# to raw/runs.jsonl. Needs the published .fbin fixtures (see PROTOCOL.md) in $FIXTURES.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
: "${FIXTURES:?set FIXTURES to the directory holding the published .fbin files}"
runs="${RUNS:-5}"
n="${N:-20000}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

"$repo/gradlew" -p "$repo" --max-workers=2 -q :vectors-db:jar :vectors-db:classes
cp_line="$("$repo/gradlew" -p "$repo" --max-workers=2 -q \
  --init-script "$here/classpath.init.gradle.kts" :vectors-db:printRuntimeClasspath | tail -1)"

mkdir -p "$here/raw"
{
  echo "host_cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo)"
  echo "java=$(java -version 2>&1 | head -1)"
  echo "commit=$(git -C "$repo" rev-parse HEAD) dirty=$(git -C "$repo" status --porcelain | wc -l | tr -d ' ')"
  echo "started=$(date -u +%FT%TZ)"
} >> "$here/raw/host.txt"

run() { # dataset train test metric arm
  java --add-modules jdk.incubator.vector -Xmx6g -cp "$cp_line" "$here/BuildSeedRun.java" \
    "$1" "$FIXTURES/$2" "$FIXTURES/$3" "$4" "$n" "$5" 7 "$work" 2>/dev/null \
    | tee -a "$here/raw/runs.jsonl"
}

for i in $(seq 1 "$runs"); do
  for arm in seq par; do
    run glove-100 glove-100-angular-train.fbin glove-100-angular-test.fbin COSINE "$arm"
    run fashion-mnist-784 fashion-mnist-784-euclidean-train.fbin \
      fashion-mnist-784-euclidean-test.fbin EUCLIDEAN "$arm"
  done
done
echo "finished=$(date -u +%FT%TZ)" >> "$here/raw/host.txt"
