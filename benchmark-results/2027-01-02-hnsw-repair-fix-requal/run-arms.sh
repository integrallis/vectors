#!/usr/bin/env bash
# #282 runner (PROTOCOL.md). Builds arm01 (baseline A) and arm02 (candidate B) from the same clone in
# equal-length directories, then runs FORKS rounds of one fresh JVM per arm, in ABBA order per pair of
# rounds. Usage: run-arms.sh <repo clone> <A sha> <B sha> <data dir> <fresh out dir> [forks]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$1"; a="$2"; b="$3"; data="$4"; out="$5"; forks="${6:-5}"
mkdir "$out"
{ (lscpu 2>/dev/null || sysctl -n machdep.cpu.brand_string); uname -a; java -version 2>&1; uptime
  echo "A=$(git -C "$repo" rev-parse "$a")"; echo "B=$(git -C "$repo" rev-parse "$b")"
  echo "runner=$(git -C "$repo" rev-parse HEAD)"; echo "started=$(date -u +%FT%TZ)"; } > "$out/host.txt"
work="$(mktemp -d)"
trap 'for d in "$work"/arm*; do git -C "$repo" worktree remove --force "$d" 2>/dev/null || true; done' EXIT
for arm in 01 02; do
  ref=$([ "$arm" = 01 ] && echo "$a" || echo "$b")
  git -C "$repo" worktree add -q --detach "$work/arm$arm" "$ref"
  (cd "$work/arm$arm" && ./gradlew -q --no-daemon --max-workers=2 -I "$here/cost.init.gradle" \
      :vectors-bench:cost282Classpath -Pcost282Probe="$here/BuildCostProbe.java" -Pcost282Out="$work/cp$arm.txt")
done
JVM=(--add-modules jdk.incubator.vector -Xms6g -Xmx6g -XX:+AlwaysPreTouch -XX:+UseG1GC ${PROBE_OPTS:-})
run() { java "${JVM[@]}" -cp "$(cat "$work/cp$1.txt")" com.integrallis.vectors.hnsw.BuildCostProbe \
          "$data" "$out/$2-fork$3" > "$out/$2-fork$3.console" 2>&1; }
for fork in $(seq 1 "$forks"); do
  if [ $((fork % 2)) -eq 1 ]; then run 01 A "$fork"; run 02 B "$fork"
  else run 02 B "$fork"; run 01 A "$fork"; fi
  echo "fork $fork done $(date -u +%FT%TZ)" >> "$out/host.txt"
done
echo "finished=$(date -u +%FT%TZ)" >> "$out/host.txt"
touch "$out/COMPLETE"
