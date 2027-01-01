#!/usr/bin/env bash
# #237 reduction-order cost check: BASELINE vs CANDIDATE on the repository's JMH scorer benchmarks.
#
# Same benchmark classes and fork JVM options as `:vectors-bench:jmh` (vectors-bench/build.gradle.kts),
# run from each ref's jmhJar so the dimension axis can be narrowed with -p. Arms are interleaved per
# round so host drift hits both. Raw JMH JSON per arm/round is written to OUTPUT_DIR.
#
# Usage: BASELINE=<sha> CANDIDATE=<sha> ROUNDS=3 FORKS=5 ./run.sh [output_dir]
set -euo pipefail
BASELINE="${BASELINE:?}"; CANDIDATE="${CANDIDATE:?}"
ROUNDS="${ROUNDS:-3}"; FORKS="${FORKS:-5}"
OUT="${1:-$(cd "$(dirname "$0")" && pwd)/raw}"
mkdir -p "$OUT"
REPO="$(git rev-parse --show-toplevel)"
{
  echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Java: $(java -version 2>&1 | head -1)"
  echo "OS: $(uname -a)"
  sysctl -n machdep.cpu.brand_string 2>/dev/null || lscpu 2>/dev/null | grep 'Model name' || true
  echo "Baseline: $(git -C "$REPO" rev-parse "$BASELINE")"
  echo "Candidate: $(git -C "$REPO" rev-parse "$CANDIDATE")"
  echo "Rounds: $ROUNDS  Forks/round: $FORKS  Warmup: 3x1s  Measurement: 5x1s"
} > "$OUT/META.txt"
WT="$(mktemp -d)"
trap 'for r in baseline candidate; do git -C "$REPO" worktree remove --force "$WT/$r" 2>/dev/null || true; done' EXIT
for arm in baseline candidate; do
  ref=$([ "$arm" = baseline ] && echo "$BASELINE" || echo "$CANDIDATE")
  git -C "$REPO" worktree add --detach "$WT/$arm" "$ref" >/dev/null
  (cd "$WT/$arm" && ./gradlew :vectors-bench:jmhJar --no-daemon -q --max-workers=2)
  eval "JAR_$arm=\"$(ls "$WT/$arm"/vectors-bench/build/libs/*-jmh.jar | head -1)\""
done
JVM="--add-modules jdk.incubator.vector -Xmx8g -Xms8g -XX:+AlwaysPreTouch -XX:+UseG1GC -XX:MaxGCPauseMillis=100"
run() { # arm round name include params...
  local arm=$1 round=$2 name=$3 include=$4; shift 4
  local jar; eval "jar=\$JAR_$arm"
  java --add-modules jdk.incubator.vector -jar "$jar" "$include" "$@" \
    -f "$FORKS" -wi 3 -w 1s -i 5 -r 1s -jvmArgs "$JVM" -rf json -rff "$OUT/$arm-$name-r$round.json" \
    > "$OUT/$arm-$name-r$round.log" 2>&1
}
for round in $(seq 1 "$ROUNDS"); do
  for arm in baseline candidate; do
    echo "round $round $arm distance"; run $arm $round distance 'DistanceKernelBenchmark\.simd(DotProduct|L2Distance|Cosine)$' -p dim=100,384,768,1536
    echo "round $round $arm matvec"; run $arm $round matvec 'MatVecBenchmark\.matVecDot_fused$' -p k=256 -p dim=128,768,1536
  done
done
echo done > "$OUT/COMPLETE"
