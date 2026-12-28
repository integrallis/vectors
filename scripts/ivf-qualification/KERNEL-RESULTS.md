# HARMONY implementation costs — first #262 comparison

This experiment compares bound implementations without changing production code,
routing, key selection, conservative rounding or the full distance scorer.
Results are shared-host, heap-backed, warm-page-cache diagnostics. No default
change or production optimization is qualified by this report.

**Keep pruning off for the tested real datasets.** Across all declared key counts,
none of the current, packed-query, gather or sidecar settings beat off at both
median and p95 in every independent fork on SIFT, Fashion-MNIST or GIST. The
sidecar sometimes improves the existing bound but does not repay pruning's total
cost on these datasets. Four-key SIMD gathers increase median time relative to
the current bound in every real-data fork. Only the deliberately skewed synthetic
control consistently benefits from pruning. Retain these prototypes for research;
do not promote them to production based on this experiment.

## Identity and validation

- Measured source: [40ba9c0a730c78fb64190017a857a0bc32a9e0e7](https://github.com/integrallis/vectors/tree/measure/262-harmony-frozen-v1); protocol committed before timing as `18831519`.
- Run: 2026-12-28T04:31:00Z through 2026-12-28T04:58:09Z.
- Host: Intel i7-9750H, MacBookPro16,1, 32 GiB, macOS 26.6.2; Temurin 25.0.3.
  Full scoring uses scalar or 256-bit SIMD with fast scalar/vector FMA reported.
  Gather width is separately fixed at 128 bits. JVM heap is 512 MiB–2 GiB;
  active processor count is six. Runtime flags and load/resource observations are retained.
- Four cached corpora, 24 independent JVMs, scalar/SIMD full scoring, three forks.
- Fixed parameters: 16 centroids, eight training iterations, seed 42, k=10, nprobe=8, no spill/PQ.
- Key counts 4, 16, 32, dimension/8 (deduplicated); three warmup passes, five measured passes, 100 queries.
- There are 225,000 timed search observations and 36,000 separate instrumented searches.
  These repeat 100 queries per corpus; they are not independent query samples.
- All arms use identical ordered key coordinates and the unchanged production search. Exact IDs, score bits,
  exhaustive tie-aware recall, rejection counts and candidate accounting are checked.
- Raw per-query times/allocations and separate profiles are retained, including every losing setting.

## Fixed four-key comparison

Each cell lists three independent-fork ratios. Below 1 is faster. Current is
the existing scalar indexed bound, not pruning off. This table is one declared
setting; the complete table below preserves every key count. Scalar-full-scoring
runs also use scalar fallback for the gather prototype.

| Corpus | Full scorer | Prototype | Median / current | p95 / current | Median / off | p95 / off |
|---|---|---|---|---|---|---|
| fashion10k | scalar | packed-query | 1.010, 1.010, 0.996 | 1.004, 1.012, 1.007 | 1.287, 1.281, 1.274 | 1.277, 1.264, 1.268 |
| fashion10k | scalar | gather128 | 0.999, 1.008, 0.993 | 0.998, 1.023, 1.002 | 1.274, 1.278, 1.270 | 1.270, 1.277, 1.263 |
| fashion10k | scalar | sidecar | 0.944, 0.942, 0.933 | 0.951, 0.964, 0.942 | 1.203, 1.194, 1.194 | 1.210, 1.204, 1.187 |
| fashion10k | simd | packed-query | 1.014, 1.023, 1.033 | 0.998, 1.035, 1.054 | 1.507, 1.533, 1.540 | 1.380, 1.457, 1.462 |
| fashion10k | simd | gather128 | 1.051, 1.052, 1.057 | 1.033, 1.061, 1.050 | 1.560, 1.576, 1.577 | 1.429, 1.495, 1.457 |
| fashion10k | simd | sidecar | 0.966, 0.969, 0.966 | 0.990, 1.005, 0.982 | 1.435, 1.452, 1.440 | 1.370, 1.415, 1.363 |
| gist10k | scalar | packed-query | 1.011, 1.018, 1.007 | 1.000, 1.028, 0.993 | 1.230, 1.248, 1.227 | 1.195, 1.239, 1.220 |
| gist10k | scalar | gather128 | 1.007, 1.011, 1.008 | 1.013, 1.029, 0.995 | 1.226, 1.240, 1.228 | 1.211, 1.240, 1.222 |
| gist10k | scalar | sidecar | 0.967, 0.958, 0.961 | 0.958, 0.987, 0.966 | 1.177, 1.175, 1.171 | 1.145, 1.189, 1.187 |
| gist10k | simd | packed-query | 1.021, 1.038, 1.016 | 1.033, 1.015, 1.017 | 1.450, 1.455, 1.467 | 1.430, 1.435, 1.415 |
| gist10k | simd | gather128 | 1.072, 1.092, 1.056 | 1.066, 1.056, 1.049 | 1.522, 1.531, 1.524 | 1.476, 1.493, 1.460 |
| gist10k | simd | sidecar | 0.909, 0.993, 0.958 | 0.947, 0.977, 0.974 | 1.291, 1.393, 1.383 | 1.311, 1.380, 1.355 |
| siftsmall | scalar | packed-query | 1.015, 1.003, 1.026 | 1.015, 1.053, 1.043 | 1.744, 1.755, 1.847 | 1.800, 1.903, 1.829 |
| siftsmall | scalar | gather128 | 1.032, 1.031, 1.038 | 0.997, 1.047, 1.067 | 1.772, 1.803, 1.869 | 1.767, 1.892, 1.870 |
| siftsmall | scalar | sidecar | 1.031, 1.019, 1.039 | 0.994, 1.019, 1.008 | 1.771, 1.782, 1.870 | 1.762, 1.842, 1.767 |
| siftsmall | simd | packed-query | 1.059, 1.053, 1.046 | 1.013, 0.994, 1.012 | 2.384, 2.354, 2.381 | 2.350, 2.326, 2.362 |
| siftsmall | simd | gather128 | 1.256, 1.238, 1.264 | 1.128, 1.077, 1.120 | 2.827, 2.767, 2.878 | 2.619, 2.521, 2.616 |
| siftsmall | simd | sidecar | 1.127, 1.146, 1.137 | 0.974, 0.915, 0.997 | 2.538, 2.560, 2.588 | 2.259, 2.142, 2.329 |
| synthetic-dominant4 | scalar | packed-query | 0.967, 0.963, 0.973 | 0.998, 0.998, 1.032 | 0.234, 0.236, 0.234 | 0.275, 0.271, 0.283 |
| synthetic-dominant4 | scalar | gather128 | 0.905, 0.900, 0.900 | 1.004, 0.990, 0.989 | 0.219, 0.220, 0.217 | 0.276, 0.269, 0.272 |
| synthetic-dominant4 | scalar | sidecar | 0.711, 0.716, 0.711 | 0.856, 0.824, 0.796 | 0.172, 0.175, 0.171 | 0.236, 0.224, 0.218 |
| synthetic-dominant4 | simd | packed-query | 1.003, 0.951, 0.951 | 1.042, 0.992, 1.060 | 0.395, 0.375, 0.373 | 0.483, 0.439, 0.466 |
| synthetic-dominant4 | simd | gather128 | 1.241, 1.068, 1.028 | 1.222, 1.137, 1.111 | 0.489, 0.421, 0.404 | 0.567, 0.503, 0.488 |
| synthetic-dominant4 | simd | sidecar | 0.934, 0.913, 0.907 | 0.944, 0.926, 0.961 | 0.368, 0.360, 0.356 | 0.438, 0.410, 0.422 |

See [every fixed setting](KERNEL-TABLE.md) and
[machine-readable per-fork results](evidence/2026-12-28-harmony-kernels/attempt-v1/summary.json).

## Cost interpretation

- Query-key packing, scratch allocation and first use in each partition are inside query timing.
- The sidecar stores selected coordinates row-major, one float array per original row. It is
  not a transposed/across-candidate SIMD implementation. Four keys add 160,000 payload bytes
  for 10,000 rows; Java array headers/references and metadata are additional, unmeasured retained heap.
- Build time includes source construction, metadata encoding/decoding and index wiring.
  It is not an isolated layout-build microbenchmark. Training and key-selection times are separate.
- Thread allocation counters cover the measured query, including normal result/scratch objects.
  They are not process RSS or retained heap. Unsupported allocation counters are explicitly null.
- Throughput is single-thread search-call throughput computed from the measured calls,
  excluding the harness's result validation, serialization and exhaustive-recall work.
- Profiles time bounds and full scoring with per-call clocks. Timer/counter overhead is excluded
  from ordinary timed searches but included in profile elapsed time. Do not subtract their residual
  and call it isolated heap maintenance or survivor collection. Occupancy/attempt counts are exact.
- 128-bit gathers preserve the current term order and double downward rounding. They do not
  vectorize the conservative accumulation across candidates. Full scorer width is recorded separately.
- Shared-host load and JVM compilation/GC effects limit latency conclusions. No tuning or rerun
  was used to replace a losing outcome.

## Remaining #262 work

Evaluate across-candidate SIMD/transposed keys, specialized small-key kernels, progressive
checkpoints, earlier heap filling/candidate ordering, and numerical rounding/reuse proposals
independently. Any new rounding rule needs a conservative derivation and exceptional-value
tests. Mapped/reopened storage, cold-page-cache/page-fault behavior, update/reopen costs and
dedicated-host end-to-end qualification remain open. Keep the default off.

The [PDX paper](https://arxiv.org/abs/2503.04422) motivates blockwise, dimension-major
scanning across candidates. Its reported gains do not validate this row-major sidecar or
establish a JVM speedup. The next layout experiment must implement that distinction explicitly.

## Reproduce

Use the [frozen protocol](KERNEL-PROTOCOL.md). Inputs are cached locally, not downloaded.
Retained manifests contain original/exported hashes; the measured-source branch preserves
the exact harness. Follow the commands in README. The archived summary regenerates from
compressed original records and their original-content hashes.

Initial preflight smoke-v1 omitted service resources and ran scalar fallback; its receipt and
stderr are retained and are not SIMD evidence. Corrected smoke-v2 explicitly verifies the
requested provider. The CI scalar, x86-128 and ARM checks passed during measurement.
