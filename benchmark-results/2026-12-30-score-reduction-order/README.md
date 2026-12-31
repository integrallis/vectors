# #237 fixed-order float reductions: evidence

## tier-probe/

Raw output of `ScoreTierStabilityTest` (vectors-core). One fresh JVM per lane (preferred 256-bit,
`-Dvectors.maxBits=128`, `-Dvectors.forceScalar=true`), with 26 public scorers and 66 cases each.

- `red-main.txt`: origin/main 99ea9718. 18 float scorers UNSTABLE in each SIMD lane.
- `green.txt`: branch. Every scorer is STABLE in every lane. The vectors-db `ParallelFlatScanTest`
  allocation line is included.
- `hot-digest-comparison.txt`: `hot_digests.py red-main.log green.log`. The per-scorer digests of the
  compiled (hot) bits are identical before and after the change (78 of 78). This was measured only on
  the host below.
- `mutation.txt`: `reduceLanes(ADD)` put back at segment `cosineWithQueryNorm`. Both the guard and
  the probe fail.
- `glove-cosine-norm-probe.txt`: the issue's `CosineNormProbe` (#236), GloVe-100 query 17 / train 3899,
  3 runs per arm. On current main the pair no longer varies on this host. That is a null for this pair.

## raw/, summary.md: JMH cost check

`run.sh` runs the repository's `DistanceKernelBenchmark` (simd dot/L2/cosine, dim 100/384/768/1536)
and `MatVecBenchmark.matVecDot_fused` (k=256) from each ref's jmhJar. It uses the fork JVM options of
`:vectors-bench:jmh`, 3 interleaved rounds and 5 forks per round (15 forks per arm). `summarize.py`
derives `summary.md` from `raw/*.json`.

Host: the shared development laptop (i7-9750H, macOS, JDK 25.0.3). This is NOT a qualifying run. On
the same build, the fork-to-fork spread is 1.5x to 4x (for example, baseline `simdDotProduct` dim=384
spans 3.45 to 8.01 ops/us). Every cell's candidate range overlaps its baseline range. The cells
point both ways (`matVecDot_fused` 0.69x to 0.91x time, `simdDotProduct` 0.61x to 0.68x throughput).
`simdDotProduct` kept its reduction order unchanged in this PR; only the helper was split into
per-width methods. **Result: null. The laptop cannot resolve a difference in either direction, and
no speed claim is made.** A quiet-box run (`run.sh` on a bench VPS) is needed to settle cost. It has
not been run, because spend needs owner approval.
