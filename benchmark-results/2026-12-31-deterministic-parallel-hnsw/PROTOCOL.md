# Deterministic parallel HNSW build vs the lock-based parallel build (#274)

Written and committed before any qualifying data. Development runs on a shared box validate the
pipeline only and are kept under `dev/`, out of every table.

## Question

Does batch-synchronous construction (`HnswIndex.Builder.deterministicParallel(true)`) cost build
time or recall against the shipped lock-based parallel builder at the same thread count? Is its
graph the same at different thread counts and across fresh JVMs under the default SIMD provider?

## Arms

All arms use `M=16`, `efConstruction=200`, seed 7, the full published train set in file order, and
`HnswIndex.builder` (no collection, no persistence):

- `lock`: `parallelism(T)`, the shipped lock-based `ConcurrentHnswGraphBuilder`.
- `det`: `parallelism(T).deterministicParallel(true)`.

Here T is the box's `nproc`. In addition, single `det` runs at T=1 and T=4 record graph hashes for
thread-count independence. They are not timed comparisons.

## Data (published, not authored here)

- GloVe-100 angular, `https://ann-benchmarks.com/glove-100-angular.hdf5` (SHA-256 `544af1d5…`).
  Train 1,183,514 x 100, test 10,000, COSINE.
- Fashion-MNIST-784 euclidean, `https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5`
  (`7f24e512…`). Train 60,000 x 784, test 10,000, EUCLIDEAN.

Ground truth is the hdf5 `neighbors` (top-10). Hashes are checked on the box before conversion.

## Measurement

- One fresh JVM per run, `-Xms24g -Xmx24g` (ccx33: 32 GB RAM).
- Per dataset the timed arms alternate `lock, det, det, lock, lock, det, …`, 5 runs per arm.
- Each run records:
  - build wall time (`build()` only);
  - SHA-256 of a canonical dump of the graph (levels, entry point, every layer's adjacency in
    stored order);
  - recall@10 and mean nodes expanded per query at `efSearch` in {10, 20, 40, 80, 160}, over all
    test queries;
  - `nproc`, the one-minute load average, and the JDK.
- Raw lines go to `raw/runs.jsonl` unedited. Host spec goes to `raw/host.txt` (`lscpu`, `uname -a`,
  `java -version`, `free -g`).

## Decision rule (per dataset, both datasets must pass)

- **Build time "no slower within noise":** the `det` and `lock` build-time ranges overlap, or `det`
  median ≤ 1.05 × `lock` median.
- **Recall "equal":** at every `efSearch`, the `det` mean recall@10 ≥ the `lock` minimum recall@10
  minus 0.002.
- If both hold on both datasets, propose making `det` the default. That is an owner decision; the
  default does not change in this PR. Otherwise report the measured cost.
- Thread-count independence (default SIMD) holds iff every `det` run of a dataset, at T, 1 and 4
  threads, has one graph hash. A violation is reported as observed, with a pointer to #237, and does
  not change the timing verdict.

## Limits

- One `M`, one `efConstruction`, one seed, two datasets, one machine type (Hetzner ccx33,
  dedicated vCPUs). No query-latency claim: nodes expanded per query is the work proxy.
