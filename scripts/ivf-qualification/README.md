# IVF qualification protocol — frozen before the first run

Baseline: Vectors 0.1.49 source (`b53890c6746de052a8b4b187bbdbee4c49a9dbf8`,
release metadata branch; production code matches tag v0.1.49). Candidate: the commit
containing this protocol and the #249/#250 implementation. Runtime jars, Java,
scripts and inputs are hashed before execution and checked again at completion.

Inputs already retained in the workspace: SIFT-small's full 10,000 base vectors
and first 100 queries, and the first 10,000 Fashion-MNIST training vectors and
first 100 held-out test vectors from ANN Benchmarks. Fashion results describe this
subset, not the full dataset. No input selection follows observed results.

Fixed parameters: EUCLIDEAN, 64 centroids, 20 training iterations, seed 42,
top-10, nprobe 8 and 16 for pruning; keys dimension/8 and dimension/4. Identical
centroids and ranked neighbor IDs are required with pruning on/off. Record full
scores, pruned candidates, exact brute-force recall and build time. Three query
warmup passes precede diagnostics; per-query arm order alternates. Retain every
query's IDs and counts. No speed/default decision follows from count reduction.

Persistent open: baseline writes one fixture per corpus and IVF-flat/IVF-PQ.
PQ uses 16 subspaces, 16 centroids and rescore factor 4. Both runtimes open the
same encoded generation at nprobe 8 and over-query 1. Three alternating fresh-JVM
pairs; each JVM opens twice. Record first/repeated-open nanoseconds, retained heap
after requested GC, query median/p95 after three warmup passes, and macOS time -l
peak RSS/page faults. All 100 ranked neighbor lists must agree across both arms
and opens. JVM heap bounds: 128 MiB initial / 2 GiB maximum.

These are bounded diagnostics on a shared workstation. The first open is JVM-cold,
not OS-page-cache-cold. GC heap deltas and whole-process RSS are observations, not
allocation counts. No dedicated-host speed claim or enabled pruning default is
qualified here. Retain failures, stop at the first failure, do not overwrite an
attempt, and do not change the protocol or repeat until green. A code correction
requires a new named attempt with the reason recorded. Each subprocess has a
10-minute timeout; compilation has a 1-minute timeout.

Run after required correctness/build gates, with committed clean source trees:

```sh
python3 scripts/ivf-qualification/run.py --baseline /path/to/baseline \
  --candidate /path/to/candidate --workspace /path/to/java-ai \
  --java /path/to/jdk25/bin/java --output /path/to/new-attempt
```

The protocol does not download data or provision infrastructure. Dedicated-host
cold-cache/latency qualification remains separately identifiable; results must
retain null or negative findings, and must not be advertised as speedups from
this shared-host run.
