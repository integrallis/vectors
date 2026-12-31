#!/usr/bin/env bash
# N-arm form of run.sh (#237 candidate round): identical benchmarks, parameters, fork JVM options,
# warmup/measurement and fork counts; arms are interleaved per round in the order given.
#
# Usage: ARMS="main=<sha> pr=<sha> candB=<sha> candA=<sha>" ROUNDS=3 FORKS=5 ./run-arms.sh <output_dir>
# An arm may carry one extra fork JVM option after '@', e.g. det=<sha>@-Dvectors.deterministicScores=true
set -euo pipefail
ARMS="${ARMS:?}"; ROUNDS="${ROUNDS:-3}"; FORKS="${FORKS:-5}"
OUT="${1:?output dir}"; mkdir -p "$OUT"
REPO="$(git rev-parse --show-toplevel)"
{
  echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Java: $(java -version 2>&1 | head -1)"
  echo "OS: $(uname -a)"
  lscpu 2>/dev/null | grep 'Model name' || sysctl -n machdep.cpu.brand_string 2>/dev/null || true
  for arm in $ARMS; do
    spec=${arm#*=}; flag=""
    if [ "$spec" != "${spec#*@}" ]; then flag=" ${spec#*@}"; fi
    echo "Arm ${arm%%=*}: $(git -C "$REPO" rev-parse "${spec%%@*}")$flag"
  done
  echo "Rounds: $ROUNDS  Forks/round: $FORKS  Warmup: 3x1s  Measurement: 5x1s"
} > "$OUT/META.txt"
WT="$(mktemp -d)"
trap 'for arm in $ARMS; do git -C "$REPO" worktree remove --force "$WT/${arm%%=*}" 2>/dev/null || true; done' EXIT
for arm in $ARMS; do
  name=${arm%%=*}; spec=${arm#*=}; ref=${spec%%@*}
  git -C "$REPO" worktree add --detach "$WT/$name" "$ref" >/dev/null
  (cd "$WT/$name" && ./gradlew :vectors-bench:jmhJar --no-daemon -q --max-workers=2)
done
JVM="--add-modules jdk.incubator.vector -Xmx8g -Xms8g -XX:+AlwaysPreTouch -XX:+UseG1GC -XX:MaxGCPauseMillis=100"
run() { # name round bench include params...
  local name=$1 round=$2 bench=$3 include=$4; shift 4
  local jar extra=""; jar="$(ls "$WT/$name"/vectors-bench/build/libs/*-jmh.jar | head -1)"
  for arm in $ARMS; do
    spec=${arm#*=}
    if [ "${arm%%=*}" = "$name" ] && [ "$spec" != "${spec#*@}" ]; then extra=" ${spec#*@}"; fi
  done
  java --add-modules jdk.incubator.vector -jar "$jar" "$include" "$@" \
    -f "$FORKS" -wi 3 -w 1s -i 5 -r 1s -jvmArgs "$JVM$extra" -rf json -rff "$OUT/$name-$bench-r$round.json" \
    > "$OUT/$name-$bench-r$round.log" 2>&1
}
for round in $(seq 1 "$ROUNDS"); do
  for arm in $ARMS; do
    name=${arm%%=*}
    echo "round $round $name distance"; run "$name" "$round" distance 'DistanceKernelBenchmark\.simd(DotProduct|L2Distance|Cosine)$' -p dim=100,384,768,1536
    echo "round $round $name matvec"; run "$name" "$round" matvec 'MatVecBenchmark\.matVecDot_fused$' -p k=256 -p dim=128,768,1536
  done
done
echo done > "$OUT/COMPLETE"
