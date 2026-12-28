# HARMONY implementation experiment (#262)

Frozen before measurement. Runtime baseline is Vectors commit
`48ea5f53ba5f1c7b941adda3f40101831c89ccaa`, containing the #260 correction.
No production/default/persistence changes are part of this experiment.

## First implementation comparison

Use the production IVF search, conservative bound and full scorer. Compare:

1. Pruning off.
2. Existing scalar indexed bound.
3. Query keys packed once per partition (including packing in query timing).
4. 128-bit Vector API gathers/subtraction across four selected dimensions,
   followed by the identical ordered double accumulation and downward rounding.
5. A heap-only row-major selected-coordinate sidecar, plus packed query keys.
   This isolates removing scattered candidate reads; it is not the proposed
   across-candidate SIMD/transposed implementation. Report its construction cost
   and payload bytes separately. Do not change the persisted format.

Keep key order and key selection identical. No aggregate rounding approximation,
partial-score reuse, staged cutoff or candidate reordering. The gathered path
uses explicit 128-bit vectors only when the full scorer enables Panama; otherwise
it falls back to packed scalar. Report this distinction with the runtime settings.

## Inputs and fixed settings

Cached SIFT-small (10,000 base / first 100 queries), Fashion-MNIST (first 10,000
train / first 100 test), GIST (first 10,000 train / first 100 test), and #259's
frozen synthetic-dominant4 export (10,000 / 100). Hash original and exported
inputs; preserve #259's positive-control input exactly. No downloads, sampling
changes or selection after outcomes. Use 16 centroids, eight training iterations,
seed 42, Euclidean, no spill/PQ, k=10, nprobe=8; key counts 4,16,32,dimension/8
(deduplicated). Reuse one training/routing result within each JVM for all arms.

Three fresh JVM forks per corpus and full-scoring backend (scalar and SIMD),
three warmup passes and five measured passes over all queries. Rotate arm order
by query/pass/fork. Retain every query's ordered IDs and exact score bits,
full-score/pruned counts, wall time and thread allocations. Check cold and warmed
parity against the same production off search. Check exhaustive tie-aware recall.
Stop on the first parity or integrity failure; keep the failed attempt. A justified
code correction requires a separate named attempt, with its reason retained.

Measure attempted bounds/coordinates, survivor batch occupancy and separate bound
and scorer elapsed time only in an additional instrumented pass. Report that pass's
total elapsed time, and compare with uninstrumented query timing to expose timer
overhead. Its residual includes routing, collection, heap work and instrumentation;
do not label that residual as an isolated heap or compaction cost. Timed searches
contain no per-candidate timers/counters.

Retain source/JAR/input hashes, JVM, CPU, SIMD/FMA details, commands, load and child
resource counters. Ten-minute deadline per JVM. Output directories are append-only
attempts, never overwritten. Complete-matrix validation precedes summary generation.
Report per-fork median and p95 and throughput, regressions, build overhead and
sidecar payload (not total retained heap). Shared-host warm-page-cache results are
diagnostic, not dedicated-host speed qualification. No result enables pruning.

## Remaining #262 scope

The first comparison does not complete #262. Across-candidate SIMD/transposed
layout, staged rejection, early heap filling/candidate ordering, aggregate rounding
proofs, partial-score reuse, mapped/reopened storage/page faults and dedicated-host
qualification remain explicit follow-ups. Prefer retaining a negative result to
promoting an unqualified change. Feed measured costs and limitations back to #259.
