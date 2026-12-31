#!/usr/bin/env bash
# Runs the frozen #274 protocol on one box. Usage: run.sh <data dir> <out dir>
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
data="$1"; out="$2"; runs="${RUNS:-5}"; mkdir -p "$out"
"$repo/gradlew" -p "$repo" --no-daemon -q :vectors-hnsw:jar
cp_line="$("$repo/gradlew" -p "$repo" --no-daemon -q --init-script "$here/classpath.init.gradle.kts" :vectors-hnsw:printRuntimeClasspath | tail -1)"
T="$(nproc)"
{ lscpu; uname -a; java -version 2>&1; free -g; echo "commit=$(git -C "$repo" rev-parse HEAD)"; echo "started=$(date -u +%FT%TZ)"; } > "$out/host.txt"
one() { # dataset metric arm threads
  java --add-modules jdk.incubator.vector -Xms24g -Xmx24g -cp "$cp_line" "$here/DetParRun.java" \
    "$1" "$data/$1-train.fbin" "$data/$1-test.fbin" "$data/$1-neighbors.ibin" "$2" "$3" "$4" 7 \
    2>>"$out/stderr.log" | tee -a "$out/runs.jsonl"
}
for ds in "fashion-mnist-784-euclidean EUCLIDEAN" "glove-100-angular COSINE"; do
  set -- $ds
  for i in $(seq 1 "$runs"); do
    if (( i % 2 )); then order="lock det"; else order="det lock"; fi
    for arm in $order; do one "$1" "$2" "$arm" "$T"; done
  done
  one "$1" "$2" det 1
  one "$1" "$2" det 4
done
echo "finished=$(date -u +%FT%TZ)" >> "$out/host.txt"
