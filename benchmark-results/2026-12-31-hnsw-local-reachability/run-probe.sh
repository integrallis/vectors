#!/usr/bin/env bash
# Runs the append probe in two fresh JVMs. Usage: run-probe.sh <glove-100-angular.hdf5> <out dir>
# The out dir must not exist. Records host identity beside the raw rows.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
input="$1"; out="$2"; mkdir "$out"
{ (lscpu 2>/dev/null || sysctl -n machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu hw.memsize)
  uname -a; java -version 2>&1; uptime; echo "commit=$(git -C "$repo" rev-parse HEAD)"
  echo "dirty=$(git -C "$repo" status --porcelain -- vectors-hnsw | wc -l)"; echo "started=$(date -u +%FT%TZ)"; } > "$out/host.txt"
for fork in 1 2; do
  "$repo/gradlew" -p "$repo" --no-daemon -q -I "$here/harness.init.gradle" :vectors-bench:probe224Local \
    -PprobeInput="$input" -PprobeOutput="$out/append-fork$fork"
done
echo "finished=$(date -u +%FT%TZ)" >> "$out/host.txt"
