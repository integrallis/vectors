# IVF qualification results — 2026-12-26

Candidate: `b72c806425f5a4ff9c54bad8056b6a5453683b25`.
Baseline: `b53890c6746de052a8b4b187bbdbee4c49a9dbf8` (0.1.49 production code).
These measurements precede the scalar-only batch-tail correction found by portability
CI. The measured 256-bit Panama scorer is unchanged by that correction. Scalar
performance was not measured; its correctness is checked separately. The consistency
test now exercises scalar kernels directly even in a SIMD build, and portability CI
also runs IVF and its public database integration tests on all three runtime modes.
The [protocol](README.md) was committed before measurement. The complete attempt
passed all 800 pruning on/off comparisons and 4,800 persistent-open neighbor
observations (two corpora, two indexes, two runtimes, three forks, two opens,
100 queries). Centroids are identical with pruning on/off. No query budget,
recall threshold or input subset was changed after observation.

**Outcome:** the mapped path eliminates the duplicate full-precision heap matrix.
Pruning does not earn an enabled default: all eight local timing comparisons are
negative despite reducing full-distance work. Mapped IVF-flat also trades higher
observed query latency for lower retained heap; do not advertise this as a query
speedup. These timings are shared-workstation diagnostics, not dedicated-host
qualification. The first open is JVM-cold, not OS-page-cache-cold.

## Pruning, identical ranked neighbors

Each row uses 100 held-out queries, top-10 and the fixed protocol. Recall is against
an independent full scan of the selected corpus. The timing ratio is enabled /
disabled median query time in this diagnostic; values above one are slower.

| Corpus | Keys | nprobe | Full scores, off | Full scores, on | Pruned | Recall@10 | Time ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| siftsmall | 16 | 8 | 133,642 | 113,631 | 20,011 | 0.983 | 2.99x |
| siftsmall | 16 | 16 | 261,147 | 210,983 | 50,164 | 0.997 | 4.48x |
| siftsmall | 32 | 8 | 133,642 | 69,224 | 64,418 | 0.983 | 5.85x |
| siftsmall | 32 | 16 | 261,147 | 111,814 | 149,333 | 0.997 | 6.50x |
| fashion10k | 98 | 8 | 150,855 | 94,740 | 56,115 | 1.000 | 5.38x |
| fashion10k | 98 | 16 | 278,875 | 161,076 | 117,799 | 1.000 | 5.88x |
| fashion10k | 196 | 8 | 150,855 | 38,464 | 112,391 | 1.000 | 7.41x |
| fashion10k | 196 | 16 | 278,875 | 55,301 | 223,574 | 1.000 | 8.10x |

## Persistent open and query diagnostics

These rows report the median of the three **repeated-open** observations, after
three query warmup passes. Full first-open/repeated-open samples, median/p95 query
times, build times and every ranked list are retained in the evidence. Heap values
are used-heap deltas after requested GC, not allocation counts. Raw RSS is a whole
process maximum, not the mapped index's footprint; mappings still consume page cache.

| Corpus / index | Heap MiB, old → mapped | Open ms, old → mapped | Query median µs, old → mapped |
|---|---:|---:|---:|
| siftsmall / IVF_FLAT | 7.041 → 1.959 | 16.76 → 13.44 | 75.76 → 107.70 |
| siftsmall / IVF_PQ | 7.392 → 2.312 | 19.36 → 15.12 | 126.23 → 110.34 |
| fashion10k / IVF_FLAT | 32.596 → 2.440 | 39.17 → 20.69 | 425.61 → 497.57 |
| fashion10k / IVF_PQ | 32.990 → 2.832 | 40.93 → 24.87 | 193.45 → 187.04 |

## Retained evidence and limits

[Evidence](evidence/2026-12-26/) includes input/runtime SHA-256 hashes, source commits,
commands, every raw record (gzip), summaries and per-process stderr/resource counters.
The core logs identify a 256-bit Panama SIMD runtime. The first attempt's SIFT
records are retained in `evidence/2026-12-26/attempt-v1`; macOS
sandbox denial of `time -l`'s `kern.clockrate` read stopped that attempt after its
SIFT comparisons. The complete second attempt used unchanged code and parameters
with resource-counter permission. No failed result was discarded or tuned away.

The complete repository gate passed: `spotlessCheck build :vectors-bench:recallGate
complianceCheck -x :docs:build` (5,341 results, zero failures/errors, 61 declared
skips, including the separate functional/recall tasks). Regressions were reproduced
before fixing the raw partial bound, batch-tail reduction, both persistent heap
copies and mapped zero-vector cosine. Published-data results complement those
correctness and lifecycle tests; they do not replace them.

The current Hetzner project lists no servers. No infrastructure was provisioned.
Dedicated-host cold-page-cache, p95 and throughput qualification remains outstanding;
the existing performance issues #192/#193 remain open. The new source interface
allows further scoring work without reintroducing the full heap copy. Pruning stays
opt-in, and the mapped path is selected for persistent storage's memory scaling,
with the observed IVF-flat query cost explicitly disclosed.
