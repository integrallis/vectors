# HNSW build seed: reproducibility and the cost of a deterministic build (#231)

Written before any data was collected.

## Questions

1. With a fixed `hnswSeed`, is a single-threaded full build reproducible across fresh JVMs (one
   `graph.bin` SHA-256 for every run of a cell)?
2. Is a parallel build with the same seed reproducible? Expected: no, because its edges depend on
   thread scheduling. Recorded as observed, either way.
3. What does choosing the deterministic build cost? The deterministic option available today is
   single-threaded construction (`hnswBuildThreads(1)`); the current default for 10,000+ vectors is
   auto (`availableProcessors()` threads).

## Arms

- `seq`: `hnswBuildThreads(1)`, `hnswSeed(7)`.
- `par`: auto threads (the shipped default, `hnswBuildThreads` not called), `hnswSeed(7)`.

Both: persistent collection in a fresh temporary directory, `M=16`, `efConstruction=200`
(collection defaults), one commit after staging all rows, no quantization.

## Data

Published fixtures nobody here authored, first `N=20,000` rows in original order:

- GloVe-100 angular, train/test `.fbin` (SHA-256 `3f8ddba7…` train, `bdf73b26…` test; source
  `glove-100-angular.hdf5` `544af1d5…`), metric COSINE.
- Fashion-MNIST-784 euclidean, train/test `.fbin` (`90d9ed17…` train, `5a88808a…` test; source
  `7f24e512…`), metric EUCLIDEAN.

## Measurement

One fresh JVM per run (`run.sh`), arms interleaved `seq, par, seq, par, …`, 5 runs per arm per
dataset. Each run records: wall time of `commit()` (the graph build and generation write), the
SHA-256 of the committed `graph.bin`, recall@10 at `searchListSize=100` over the 256 test queries
against exact top-10 computed in the same run, `availableProcessors()`, and the one-minute load
average at the start of the run. Raw lines go to `raw/runs.jsonl` unedited.

## Decision rule

- Q1 holds iff every `seq` run of a dataset has the same `graph.bin` SHA-256.
- The default stays auto-parallel unless the `seq/par` ratio of median build times is at most 1.05
  on both datasets. Otherwise the default keeps parallel construction and the measured cost is
  reported.
- If the `seq` and `par` build-time ranges overlap on a dataset, that dataset's cost is reported as
  a null (no measurable difference on this machine), not as a ratio.

## Known limits

- Shared laptop (Intel i7-9750H, 6 cores / 12 threads, AVX2, no AVX-512, macOS, Temurin 25.0.3)
  with other jobs running. The load average is recorded with each run. This is a cost diagnostic,
  not an isolated-host performance claim.
- One build seed, one corpus size, one `efConstruction`. Recall is reported to show the two arms
  build comparable graphs, not as a recall claim.
