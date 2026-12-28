# Selected-column HARMONY costs — second #262 comparison

This heap-only experiment keeps production search, key order, routing, conservative
rounding and full scoring unchanged. It compares OFF, the current indexed bound,
a row-major selected sidecar, scalar columns and SIMD columns across candidates.

**Keep pruning off for the tested real corpora.** Across every declared key count,
no current-bound, row-sidecar or column configuration beats OFF at both median and
p95 in all three forks on SIFT-small, Fashion-MNIST or GIST. Columns substantially
reduce the current bound's overhead, but do not recover its total query cost here.
For example, four-key SIMD columns have median/current ratios of 0.603–0.620 on
SIFT and 0.756 on GIST, yet median/OFF ratios remain 1.566–1.577 and 1.084–1.098.
Only the deliberately skewed synthetic control consistently benefits from pruning.

Keep the column layout as an experimental option for further qualification, not
as a production replacement. The SIMD arm also has large allocation/latency
variation across some forks; neither its best fork nor its cheapest bound alone
establishes a reliable end-to-end gain.

## Identity and validation

- Measured source: `38ef1490e49465b052954ea1777f7fd500fcbcf9`, retained on `measure/262-harmony-columns-frozen-v1`.
- Protocol committed before timing as `be1fbb26` (original `893ab2ca`, rebased before measuring).
- Run: 2026-12-28T16:33:10Z through 2026-12-28T16:57:02Z.
- Host: Intel i7-9750H, MacBookPro16,1, 32 GiB, macOS 26.6.2; Temurin 25.0.3.
  Full scoring is scalar or SIMD256. Column SIMD uses Float128 differences and
  Double256 accumulation independently per candidate; forced-scalar runs use scalar
  for both column arms. Scalar/vector FMA capabilities and JVM flags are retained.
- Four cached corpora, 24 JVMs, three independent forks per corpus/full scorer.
  Each corpus has 10,000 indexed vectors and 100 fixed queries.
- Fixed parameters: 16 centroids, eight training iterations, seed 42, k=10, nprobe=8, no spill/PQ.
  Keys 4, 16, 32, dimension/8 (deduplicated); three warmups, five measured passes.
- 225,000 timed search observations and 36,000 separate instrumented searches.
  These repeat 100 queries per corpus; they are not independent query samples.
- Exact ranked IDs, score bits, tie-aware recall and rejection/candidate accounting
  are verified within every run and across independent forks. Runtime/input/source
  hashes are checked before and after the attempt. All declared settings are retained.

## Four-key comparison

Each cell lists the three fork ratios. Below 1 is faster. This is one predeclared
setting; [all settings](COLUMN-TABLE.md) retain every key count and losing result.

| Corpus | Full scorer | Arm | Median / current | p95 / current | Median / off | p95 / off |
|---|---|---|---|---|---|---|
| fashion10k | scalar | columns-scalar | 0.866, 0.866, 0.869 | 0.870, 0.864, 0.882 | 1.116, 1.116, 1.116 | 1.132, 1.103, 1.170 |
| fashion10k | scalar | columns-simd | 0.864, 0.862, 0.862 | 0.866, 0.856, 0.871 | 1.113, 1.111, 1.107 | 1.127, 1.093, 1.155 |
| fashion10k | simd | columns-scalar | 0.801, 0.789, 0.793 | 0.827, 0.792, 0.820 | 1.219, 1.211, 1.214 | 1.196, 1.151, 1.199 |
| fashion10k | simd | columns-simd | 0.885, 0.722, 0.725 | 0.907, 0.737, 0.740 | 1.347, 1.107, 1.110 | 1.313, 1.071, 1.082 |
| gist10k | scalar | columns-scalar | 0.885, 0.886, 0.886 | 0.894, 0.878, 0.896 | 1.087, 1.091, 1.085 | 1.118, 1.103, 1.098 |
| gist10k | scalar | columns-simd | 0.890, 0.886, 0.884 | 0.883, 0.872, 0.899 | 1.093, 1.091, 1.083 | 1.105, 1.096, 1.101 |
| gist10k | simd | columns-scalar | 0.828, 0.821, 0.812 | 0.808, 0.791, 0.854 | 1.192, 1.192, 1.164 | 1.153, 1.137, 1.194 |
| gist10k | simd | columns-simd | 0.756, 0.756, 0.756 | 0.763, 0.782, 0.795 | 1.088, 1.098, 1.084 | 1.090, 1.126, 1.111 |
| siftsmall | scalar | columns-scalar | 0.802, 0.843, 0.823 | 0.764, 0.759, 0.747 | 1.571, 1.563, 1.560 | 1.404, 1.426, 1.427 |
| siftsmall | scalar | columns-simd | 0.806, 0.837, 0.822 | 0.788, 0.754, 0.735 | 1.578, 1.551, 1.557 | 1.447, 1.417, 1.406 |
| siftsmall | simd | columns-scalar | 0.846, 0.849, 0.849 | 0.694, 0.697, 0.738 | 2.212, 2.146, 2.172 | 1.651, 1.689, 1.769 |
| siftsmall | simd | columns-simd | 0.603, 0.620, 0.612 | 0.578, 0.571, 0.582 | 1.577, 1.566, 1.567 | 1.373, 1.384, 1.395 |
| synthetic-dominant4 | scalar | columns-scalar | 0.479, 0.487, 0.486 | 0.457, 0.435, 0.436 | 0.133, 0.133, 0.134 | 0.130, 0.124, 0.125 |
| synthetic-dominant4 | scalar | columns-simd | 0.475, 0.484, 0.486 | 0.448, 0.431, 0.440 | 0.131, 0.133, 0.134 | 0.127, 0.124, 0.127 |
| synthetic-dominant4 | simd | columns-scalar | 0.432, 0.431, 0.411 | 0.365, 0.406, 0.396 | 0.200, 0.198, 0.180 | 0.184, 0.192, 0.183 |
| synthetic-dominant4 | simd | columns-simd | 0.619, 0.622, 0.266 | 0.526, 0.587, 0.281 | 0.286, 0.286, 0.116 | 0.265, 0.278, 0.130 |

## Storage, allocation and build costs

Columns are padded to four candidate rows per partition. Primitive ordinal maps
add 80,000 bytes for 10,000 vectors. Headers, references, partition arrays and
selected-key metadata are additional; payload totals are not retained heap or RSS.
The following four-key SIMD-full-scorer observations show all three forks.

| Corpus | Arm | Payload bytes | Map bytes | Build milliseconds | Median query allocated bytes |
|---|---|---|---|---|---|
| fashion10k | off | 0, 0, 0 | 0, 0, 0 | 12.000, 11.492, 11.669 | 178536.0, 178536.0, 178536.0 |
| fashion10k | current | 0, 0, 0 | 0, 0, 0 | 3.954, 4.087, 3.880 | 178536.0, 178536.0, 178536.0 |
| fashion10k | sidecar | 160000, 160000, 160000 | 0, 0, 0 | 7.069, 6.906, 7.085 | 178640.0, 178640.0, 178640.0 |
| fashion10k | columns-scalar | 160384, 160384, 160384 | 80000, 80000, 80000 | 7.311, 7.319, 7.342 | 179144.0, 179144.0, 179144.0 |
| fashion10k | columns-simd | 160384, 160384, 160384 | 80000, 80000, 80000 | 6.075, 5.846, 5.629 | 1232200.0, 179144.0, 179144.0 |
| gist10k | off | 0, 0, 0 | 0, 0, 0 | 10.867, 12.434, 11.489 | 79144.0, 79144.0, 79144.0 |
| gist10k | current | 0, 0, 0 | 0, 0, 0 | 3.801, 4.192, 4.081 | 94568.0, 94568.0, 94568.0 |
| gist10k | sidecar | 160000, 160000, 160000 | 0, 0, 0 | 5.887, 7.260, 7.429 | 94672.0, 94672.0, 94672.0 |
| gist10k | columns-scalar | 160320, 160320, 160320 | 80000, 80000, 80000 | 5.955, 7.389, 8.061 | 95176.0, 95176.0, 95176.0 |
| gist10k | columns-simd | 160320, 160320, 160320 | 80000, 80000, 80000 | 6.445, 6.843, 7.023 | 95176.0, 95176.0, 95176.0 |
| siftsmall | off | 0, 0, 0 | 0, 0, 0 | 8.662, 7.981, 9.033 | 23144.0, 23144.0, 23144.0 |
| siftsmall | current | 0, 0, 0 | 0, 0, 0 | 2.269, 2.108, 2.202 | 27368.0, 27368.0, 27368.0 |
| siftsmall | sidecar | 160000, 160000, 160000 | 0, 0, 0 | 5.808, 5.690, 5.421 | 27472.0, 27472.0, 27472.0 |
| siftsmall | columns-scalar | 160448, 160448, 160448 | 80000, 80000, 80000 | 5.666, 5.889, 5.358 | 27976.0, 27976.0, 27976.0 |
| siftsmall | columns-simd | 160448, 160448, 160448 | 80000, 80000, 80000 | 5.220, 5.891, 4.296 | 27976.0, 27976.0, 27976.0 |
| synthetic-dominant4 | off | 0, 0, 0 | 0, 0, 0 | 11.431, 23.426, 12.907 | 156264.0, 156264.0, 156264.0 |
| synthetic-dominant4 | current | 0, 0, 0 | 0, 0, 0 | 4.467, 6.957, 4.806 | 217960.0, 217960.0, 217960.0 |
| synthetic-dominant4 | sidecar | 160000, 160000, 160000 | 0, 0, 0 | 7.175, 7.707, 7.415 | 218064.0, 218064.0, 218064.0 |
| synthetic-dominant4 | columns-scalar | 160320, 160320, 160320 | 80000, 80000, 80000 | 7.000, 7.912, 7.227 | 218568.0, 218568.0, 218568.0 |
| synthetic-dominant4 | columns-simd | 160320, 160320, 160320 | 80000, 80000, 80000 | 7.088, 6.440, 6.503 | 954516.0, 954516.0, 218568.0 |

Build time includes source construction, metadata encode/decode and index wiring;
training and key selection are separate records. Query timing includes packed keys,
the 64-double bound cache and other ordinary query/result allocations. Thread allocation
is neither process RSS nor retained heap. Search-call throughput excludes harness
validation, JSON serialization and exhaustive-recall work.

The four-key SIMD column arm allocates a median 1,232,200 bytes/query on Fashion
fork 0, versus 179,144 on forks 1 and 2. On the synthetic control it allocates
954,516 on forks 0 and 1, versus 218,568 on fork 2; its median/OFF ratio ranges
from 0.116 to 0.286. These observations are retained unchanged. This run did not
collect compiler/GC/allocation traces, so it does not establish the cause. A
subsequent stability investigation must explain the difference before promotion;
additional warmup or cherry-picking the lowest-allocation fork is not a substitute.

OFF is constructed first at each key count, so its larger construction times may
include first-use costs. Construction order was not randomized. These build
observations account for cost but do not isolate the marginal cost of a layout.

## Interpretation limits

- Scalar columns and SIMD columns share the same layout and lookup/cache adapter.
  Their code difference is the bound kernel; JVM optimization effects remain part
  of the observed query behavior. Comparing
  columns to row-major includes both layout and adapter changes; it is not a pure
  transpose microbenchmark.
- Profiles separately time bound calls and full scoring. Their elapsed time includes
  per-call clock/counter overhead; ordinary query timing does not. The residual is
  not isolated heap maintenance or survivor collection.
- Logical coordinate counts are bound attempts times keys. Physical counts also
  include padded SIMD lanes. Per-query bound caching computes each ordinary scan
  block once; it does not perform staged rejection or vectorized survivor compaction.
- The exact per-coordinate rounding argument and exceptional-value checks are in
  [COLUMN-NUMERICS.md](COLUMN-NUMERICS.md). No approximate aggregate rounding or
  reuse of partial distances in final scores is introduced.
- This is one shared workstation with warm filesystem cache. Fork variability, JVM
  compilation, scheduling and GC limit causal/performance conclusions. ARM/x86-128
  CI establishes correctness, not latency. No tuning or rerun replaces a losing result.

## Remaining work and reproduction

Keep the production default off. Specialized small-key loops, progressive checkpoints,
smaller initial batches, candidate ordering, compaction, aggregate-rounding or partial-work
reuse proposals, mapped/reopened layout, mutation/rebuild costs and
dedicated-host qualification remain outstanding under #262. Feed these fixed-setting
costs into #259 without treating them as an automatic policy.

Follow [COLUMN-PROTOCOL.md](COLUMN-PROTOCOL.md) and the README commands.
The [archive](evidence/2026-12-28-harmony-columns/attempt-v1/summary.json) retains
all raw per-query observations (gzip), stderr, runtime receipts and input hashes.
The summary regenerates from the original decompressed bytes and their hashes.
Preflight receipts, including an ignored-property width check corrected before
measurement, are retained and explained in the evidence README.

After the complete matrix, the final review strengthened smoke-only subnormal and
overflow checks, including arithmetic before the conservative final allowance.
The measured kernel and query path were not changed or retimed. The original
measured source remains available on the frozen branch above.
