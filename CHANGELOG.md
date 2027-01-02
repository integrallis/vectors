# Changelog

All notable changes to java-vectors are documented here.

## [Unreleased]

### Fixed

- **Vectors Studio opens a server's collection with the request it was created with (#292).**
  `EmbeddedStudioBackend` reopened every collection from its manifest alone, so a collection
  created with non-default HNSW, Vamana or IVF settings came back with builder defaults in Studio,
  as it used to in the server. Studio now reads the recorded `create-request.json` the same way the
  server does: a request that disagrees with the manifest keeps the collection closed, and a
  collection without one opens from the manifest as before. `CreateCollectionRequest`, its strict
  JSON readers and `CreateRequestFile` moved from `vectors-server` (FSL) to the new unpublished,
  Apache-2.0 module `vectors-collection-config`, package `com.integrallis.vectors.collection.config`,
  which both the server and Studio use.
- **Rescoring a graph read from storage keeps the order of tied neighbours (#301).** `graph.bin`
  stores no scores, so the first append after a reopen rescores every carried list. It used to
  re-insert each entry, and an insertion lands before the entries it ties with, so every run of
  equal scores came back reversed and the next prune could keep a different edge than the same
  append on a graph that never left memory. The carried lists now keep their stored order with the
  recomputed scores; a list whose recomputed scores no longer fit that order is re-sorted as
  before. Builds, and appends to a graph kept in memory, are unchanged.
- **An append to a reopened HNSW collection builds the same graph as the same append to one that
  never closed (#294).** Each record's parent in the reachability tree (#224) decides which prunes
  orphan it and so which repairs add an edge. An in-memory graph kept the tree its build grew; a
  graph read from storage derived a different one by traversal, so the first append after a reopen
  repaired different records. Under the forced scalar provider, 7 of 8 configurations in
  `ReopenedAppendParityTest` wrote a different `graph.bin`. Every HNSW generation now also holds
  `graph-tree.bin` (the parent of every record, anchored to the `graph.bin` beside it by length and
  CRC32, with its own CRC32), written and published with the graph, and reused by a deletion-only
  commit. Opening a generation checks it against the decoded graph and installs it. A generation
  without it, or with one that fails a check, opens as before with a logged warning, derives the
  tree on its first append, and that append's generation writes the file. `HnswGraph` gains
  `reachabilityParents()` and `restoreReachabilityParents(int[])`. The file adds 4 bytes per record
  plus 44 per generation. Generation shipping uploads it with the other files, but a generation
  pulled from object storage or a peer does not restore it yet, so that replica derives the tree
  as before.
- `vectors-hnsw`: the HNSW reachability repair no longer rescans every unresolved orphan on every pass
  of its fixed-point loop (#282). An orphan that finds no parent now waits on the orphans blocking
  its candidates and is checked again only once one of them is settled, in the same pass order as
  before, so every graph is bit-identical to the previous release's. A one-thread lock-based build
  of 4096 identical vectors made 4,062 parent checks for 4,062 orphans, against 8,251,953 before.
- **A restarted `vectors-server` reopens each collection with the request it was created with
  (#292).** Discovery used to rebuild a collection from its manifest, which records only the
  dimension, metric, index type, quantizer and HNSW seed, so `hnswM`, `hnswEfConstruction`,
  `hnswBuildThreads`, the `vamana*` and `ivf*` fields and `autoCommitThreshold` came back as
  builder defaults. An HNSW collection created with `"hnswM":8` refused appends after a restart
  with `old graph was built with M=8 but this builder uses M=16`. The server now writes the
  accepted create request to `create-request.json` in the collection directory before the first
  generation, and discovery builds from it. A collection without the file, created by an earlier
  server, reopens as before and is logged. A file that is unreadable, names an unknown field or
  format version, or disagrees with the manifest keeps that collection closed. A create naming a
  directory that already holds a `CURRENT` pointer or a generation is refused with `409`, naming
  why the collection is closed, and never replaces that directory's request file. Studio's
  embedded backend still reopens from the manifest only.
- The float-reduction guard for `-Dvectors.deterministicScores=true`
  (`FloatReductionOrderStructureTest`) now also follows method references and lambdas captured in a
  constructor or static initializer and invoked later through a JDK functional interface. Before,
  a provider holding `defaults::sum` in a `Function` field passed the guard while calling the
  unordered default kernel. Calls through a JDK interface or superclass (`Function.apply` on a
  named implementation, `Number.floatValue`) now resolve to every vectors-core class that
  implements or extends it, and constructing a class makes its JDK-supertype overrides reachable.
  Reading a static field now runs its class's static initializer in the walk, as a call does.
  Reflection, reflective instantiation such as `ServiceLoader`, and string-named `MethodHandles`
  lookups remain outside what the guard can prove.
  Test-only; no runtime change (#283).
- The CI tracked-output check (`scripts/check_tracked_ignored.py`) now also refuses `.envrc` files
  and `*.dylib` libraries, and fails when a pull request's base commit is given but missing from the
  clone, where it used to fall back to checking only the final tree.
- **HNSW builds and appends no longer leave records unreachable (#224).** Diversity pruning could
  remove a record's last incoming layer-0 path. On 128 identical vectors, only 10–13 of 128 records
  were reachable from the entry, at one worker as well as four. The lock-based and deterministic
  parallel builders, copying and in-place appends, and the sequential builder now keep every
  record reachable. This includes records carried over from a graph read back from storage, and
  graphs whose entry point moves. Pruning itself is unchanged. A record whose last path was pruned
  is re-parented through an existing edge after each insertion pass, and an edge is added only
  when none exists. On the first 4,096 rows of GloVe-100 and Fashion-MNIST, recall@10 was identical
  to the previous builder in all 30 paired comparisons. `HnswGraphMerger.merge`, which compaction
  uses, now also reconnects survivors that deletions cut off.

  Graphs are no longer identical to 0.1.52's for the same seed, data, `M`, `efConstruction` and
  metric in four cases. An entry point moved. A record lost its parent edge to a prune, and none of
  its out-neighbours held an edge back. A new record got no backlink, and none of its out-neighbours
  held an edge back. Or an append or merge reconnected records of a graph without a tree; that also
  trims any layer-0 list filled to the overflow slot. In each case an edge is added even if the
  record was still reachable by some other path, and later insertions see a different graph. The #224
  review measured 3,496 differing edges with 0 stranded records on a deterministic GloVe-60k
  build. Seeded builds remain
  reproducible within this release. A graph without this bookkeeping, one read from storage or
  built by an earlier release, gets one traversal of the whole graph on its first append in a
  process. That traversal visits every record's layer-0 list once, and later appends to the same
  in-memory graph do not repeat it. On a shared laptop, a one-row in-place append to a 65,536-record
  graph took 10–11x the baseline when it included the traversal, and 1.02–1.04x without it.
  Measured on a dedicated 8-vCPU host in three JVMs, append cost without the traversal was
  1.00–1.05x the baseline for 1, 32 and 1,024 rows appended to 65,536 records. It was no higher on
  8,192 records. With the traversal, a 1-row append to 65,536 records took 10–12x.

### Changed (on-disk format)

- **`VERSION_MANIFEST` 6 → 7.** Version 7 adds an 8-byte HNSW build seed at offset 196, flagged by
  `flags` bit 2, which moves the self CRC to 204 and the header from 200 to 208 bytes. No payload
  file changes (#231).
- **Collections written by 0.1.52 open without a migration step.** A version 6 manifest is read
  directly as recording no HNSW seed, nothing is rewritten on open, and the next commit writes a
  version 7 generation. Tested on a collection written by the released 0.1.52 jars: documents,
  `graph.bin` and the 0.1.52 search answers are unchanged. Versions 4 and 5 still need
  `ManifestMigration` (or `migrateOlderFormats(true)`), which now also upgrades version 6 ahead of
  time for anyone who wants every generation in the current format; an upgraded generation records
  no seed and keeps the old header as `manifest.bin.v<n>.bak`. Studio opens version 6 collections
  and still offers the migration.
- **Rolling back to 0.1.52 after committing with this release is refused, not silent.** 0.1.52
  cannot read a version 7 CURRENT; it used to walk back to the newest version 6 generation, serve
  it without error and lose every commit since (reproduced: 100 of 880 documents), then fail its
  own next commit with "generation directory already exists". This release therefore rewrites every
  retained older manifest of a collection to version 7 (keeping `manifest.bin.v<n>.bak`) before it
  publishes any version 7 generation: a commit, a generation a follower pulls with
  `GenerationSync.pull`, or a pull that only moves CURRENT to a generation already on disk. 0.1.52 then refuses to open the collection ("written with manifest
  format version 7"), and nothing is lost; tested against the released 0.1.52 jars. Opening without
  committing rewrites nothing, so 0.1.52 can still open such a collection. To go back after a
  commit, restore from backup; the `.bak` headers describe only the generations that existed at the
  upgrade.
- **Recovery no longer falls back past a generation a newer build wrote.** If CURRENT, or any
  generation directory, holds a manifest newer than this build reads, opening fails with an error
  naming the version instead of serving an older generation. This protects the next format bump.
- **Rolling upgrades: upgrade followers before the leader.** A follower on this release pulls
  generations an older leader shipped (manifest versions 4 to 6), reads them as recording no HNSW
  seed and stores them in the current format (`Manifest.fromBytesAcceptingOlder`); tested against
  object storage written by the released 0.1.52 jars. The reverse does not work: a 0.1.52 follower
  refuses a version 7 generation with `Manifest version mismatch: expected 6, got 7` (observed with
  the released jars). This release refuses a manifest from a newer build with a message naming
  both versions.

### Added

- `vectors-hnsw`: two package-private tuning knobs for the deterministic parallel build, for the #277
  qualification: `ConcurrentHnswGraphBuilder.batchCapFraction(double)` (the batch cap θ as a fraction
  of n, default 0.02) and `intraBatchCandidates(int)` (up to k batch mates that selected one of the
  same snapshot neighbours join a node's candidates before diversity selection, default 0 = off).
  The defaults leave the graph unchanged (the golden digest is untouched); both settings are
  thread-count independent under the scalar provider. Not measured yet, and not public API.
- The HNSW seed and the deterministic parallel build are reachable from vectors-server and the
  Spring Boot starter: `CreateCollectionRequest` accepts `hnswSeed` (integer) and
  `hnswDeterministicParallelBuild` (boolean), and the starter reads `java-vectors.hnsw.seed` and
  `java-vectors.hnsw.deterministic-parallel-build`. Both are off (unset, `false`) by default. The
  API reference, server and Spring AI pages document them and what each guarantees (#278). The
  server refuses both fields on any index type other than `HNSW`, and accepts only a JSON integer
  seed and a JSON boolean flag: `1.5`, `"42"`, `1` and `"true"` are refused with `400` instead of
  being converted. Both are recorded with the create request, so a restarted server rebuilds with
  them (#292).
- Opt-in tier-deterministic float scores: `-Dvectors.deterministicScores=true` selects a Panama
  provider whose dot, squared-L2, cosine, prepared-norm cosine, segment, batch and `sum` kernels
  return the same bits on a method's first, interpreted calls as after JIT compilation. The default
  kernels can differ by one ULP between those tiers, because `reduceLanes(ADD)` leaves the lane order
  to the compiler. The opt-in provider sums lanes in a fixed split-half order instead. Its bits are
  stable across JIT tiers, but they still depend on the vector width (`-Dvectors.maxBits`) and the
  CPU, exactly as the default's do.
- It costs speed. On a dedicated ccx33, against two builds of main with 15 JMH forks per arm:
  - the fused `batchDotProduct` took 1.24x main's time at dim=128 (1.225x the default's) and 1.04x
    at dim=768. That was before the batch kernels moved to row-by-row scoring (#275, below); their
    cost has not been re-measured since;
  - cosine was slower only at dims 384 and 768, by up to 6.8%;
  - dot was 3.5–6.6% slower at dims 100–768;
  - L2 was slower only at dim=100.
  The opt-in forks' extra `-D` option lengthens their command line. That is the confound the
  equal-length benchmark directories removed between the other arms, and it was not equalized here,
  so part of the smaller cells may be that bias. The default kernels are unchanged, pinned to main's
  code by a test, and measured no slower than main. Integer, packed int4, binary and GGUF kernels
  are unaffected (#237).
- Under `-Dvectors.deterministicScores=true` a pair now scores the same bits through a batch kernel
  as through its single-pair kernel. This covers `batchDotProduct` (arrays, row-major, segments),
  `batchSquaredL2`, `batchCosine`, and `batchCosineWithQueryNorm` with `batchCosineQueryNorm`, so a
  flat scan and a rescore of the same candidate agree when both use the same array or segment
  form. The array and segment single-pair forms of one pair can still differ from each other.
  Each batch row is computed by the single-pair kernel, which gives up the batch kernels' shared
  query loads; the speed cost is not yet measured. The opt-in provider's batch bits change
  accordingly. The default kernels are unchanged: their batch and single-pair bits still differ
  (#275).
- Deterministic parallel HNSW construction (#274): `HnswIndex.Builder.deterministicParallel(boolean)`,
  `ConcurrentHnswGraphBuilder.deterministic(boolean)` and
  `VectorCollectionBuilder.hnswDeterministicParallelBuild(boolean)` (`HnswParams.deterministicParallel`),
  default off. Nodes are inserted in prefix-doubling batches after ParlayANN (Manohar et al., PPoPP 2024)
  that search the graph as of the batch start; reverse edges are applied per target in source order.
  The graph depends on the seed and the data but not on the thread count: tested byte-identical at 1,
  2, 3 and 8 threads for builds and appends, under the forced-scalar provider because default-SIMD
  scores can differ by one ULP within a JVM (#237) on EUCLIDEAN as well as COSINE, so bit identity
  is guaranteed only under the scalar provider. It is a different graph from the sequential
  builder's.
- `VectorCollectionBuilder.hnswSeed(long)` sets the seed that draws HNSW node levels in full builds
  and appends (#231), exposed as `VectorCollectionConfig.HnswParams.seed()`. Every generation of a
  persistent HNSW collection records the seed in its manifest, inside the self CRC, from the
  bootstrap manifest onward, and it ships with the generation. A seed that is not set explicitly
  is inherited: a collection adopts the seed of the generation it opens or refreshes to, so a
  follower carries its leader's seed into its own commits. An explicit seed is kept and recorded by
  the next commit. A
  single-threaded build (`hnswBuildThreads(1)`, or the auto default below 10,000 vectors) with the
  same seed, data order, `M`, `efConstruction` and metric produces the same graph and the same
  answers on the same release; a parallel build keeps levels and the entry point but not edges. A
  release that changes construction builds a different graph from the same seed; this one does
  (#224, under Fixed).

### Changed

- **`POST /v1/collections` refuses coerced numbers and misplaced index fields (breaking for
  lenient clients).** Every integer field (`dimension`, `autoCommitThreshold`, `hnsw*`, `vamana*`,
  `ivf*`) now takes only a JSON integer, and `vamanaAlpha` only a JSON number. `1.5`, `4.0`,
  `4e0` and `"16"` used to be converted (`1.5` stored as `1`) and now return `400`. An
  index-family field is now accepted only for the index types that use it: `hnsw*` for `HNSW`,
  `vamana*` for `VAMANA`, `ivfK`/`ivfNprobe`/`ivfMaxIter` for `IVF_FLAT` and `IVF_PQ`, and
  `ivfPqSubspaces`/`ivfPqClusters`/`ivfRescoreFactor` for `IVF_PQ`. Before, the builder silently
  ignored such a field (for example `hnswM` on `FLAT`); now it returns `400` naming the field and
  its index types. A client that sends one request shape for every index type, or numbers as
  strings, has to change. `null` still means unset. Collections that already exist, including
  ones whose recorded create request holds a field their index type ignores, reopen unchanged.

- No graph build is seeded from `System.nanoTime()` by default any more. `HnswIndex.Builder` and
  `HnswGraphBuilder.create` without a seed use `HnswIndex.DEFAULT_SEED`, and a collection without an
  explicit or recorded seed uses `DEFAULT_HNSW_SEED`; both are `0x5DEECE66D`, the constant appends
  already used, so appends draw the same levels as before. `VamanaIndex.Builder` without a seed
  uses `VamanaIndex.DEFAULT_SEED` (`42`, the collection-level `DEFAULT_VAMANA_SEED`).

## [0.1.52] - 2026-12-30

### Fixed

- Finite zero-norm vectors now have raw cosine similarity zero (normalized score 0.5), including
  two zero vectors, consistently across scalar/SIMD, prepared norms, batches and mapped segments.
  This deliberately replaces the previous raw-kernel NaN convention and lets admitted zero rows
  survive HNSW build, append and reopen. Nonfinite inputs/arithmetic are not converted to finite
  scores. Collections reject nonfinite vector components before add, batch add or upsert can mutate
  the store. Nonzero float arithmetic and byte integer accumulation retain their previous rounding
  (#269).
- Collections configured with `objectStore(...)` now honor `retainGenerations(...)` remotely
  after each successful full-generation publication. Cleanup verifies deletion by listing;
  failures remain observable and are retried on the next upload. Standalone shippers can use
  `fullWithRetention(...)`; custom application-controlled shippers retain their explicit cleanup
  responsibility so separately committed descriptors remain safe (#228).
- The local object-storage Compose stack uses version-and-digest-pinned SeaweedFS instead of
  unavailable MinIO images. CI boots the actual stack, verifies authenticated S3 publication and
  cold-restores the same documents/search results into an empty server cache (#229). Existing
  MinIO volumes are not migrated automatically.

## [0.1.51] - 2026-12-27

### Changed

- Persistent unquantized FLAT/HNSW append and replacement commits with generation subscribers
  reuse immutable vector and metadata parts. Each generation is self-contained; a fixed 32-part
  limit triggers consolidation. Full and incremental shipping validate and restore every part
  before publishing the follower's CURRENT pointer (#232).
- Manifest format 6 records segmented payloads. Upgrade all readers before publishing this format.
  Explicit `ManifestMigration` supports contiguous version 4/5 stores, preserving version 5 recipes
  and normalization flags. Ordinary open still refuses older formats; migration is not implicit.
  Already-published remote generations must not be overwritten during an application upgrade.

### Fixed

- Compaction notifies generation subscribers and retains snapshot ownership through the normal
  publication path, so a quiet producer ships its compacted generation (#253).
- Reopened collections preserve the normalization flag actually restored from the manifest when
  committing or compacting, including after automatic segment consolidation (#254).

### Validation

- Recovery tests cover missing, corrupt and truncated parts; delayed shipping; pinned readers;
  pruning; copy fallback; consolidation; and cold writers. All defined manifest flag combinations
  round-trip, and each reserved bit is rejected.
- The committed 96-commit qualification includes consolidation and all generation files. It records
  94.793%–95.549% fewer newly written local payload bytes than the full-rewrite baseline. These are
  application byte counts, not latency or physical I/O measurements. Full snapshot shipping still
  uploads complete logical payloads.
- Published GloVe/Fashion fixtures preserve files, documents and ranked IDs across all eight states;
  15,360 scalar ranking/score rows match the historical baseline exactly. Known default-SIMD
  low-score-bit variability remains recorded under #237. Raw results and recomputation live in
  `benchmark-results/2026-12-27-local-mutation-segments/`.

## [0.1.50] - 2026-12-26

### Fixed

- Persistent IVF-flat and IVF-PQ read full-precision vectors directly from generation-owned
  mappings, including PQ reranking, instead of allocating and copying a full heap matrix on open
  (#250). Training retains its array path; graph and PQ metadata remain on heap.
- IVF partial-distance pruning uses a conservative floating-point bound and batched survivor
  scoring. Euclidean batch tail rows now use the same reduction order as four-row groups, so
  compacting candidates does not select a different reduction algorithm (#249).

### Added

- `VectorCollectionBuilder.ivfHarmonyKeyDims` enables EUCLIDEAN IVF-flat partial-distance
  pruning through both database build paths. Zero disables it; unsupported metrics, PQ, and
  dimensions are rejected. No new enabled default or speed claim is made.
- IVF search results expose full-distance and partial-pruning candidate counts. Regression tests
  cover same-route neighbors, ties, numerical bounds, persistence, concurrent mapped reads,
  zero-vector cosine, PQ reranking and pinned-generation retirement.

## [0.1.49] - 2026-12-26

### Fixed

- Generation shipping publishes CURRENT conditionally, so a timed-out conditional request cannot
  replace a newer publication. Full shipping also rejects older events and conflicting retries;
  generation payloads and incremental recipes are written immutably (#246).
- An identical incremental retry repairs a CURRENT pointer whose recipe hash disagrees with the
  verified recipe. Fault tests cover delayed requests, conflicting content and exact follower parity.

### Added

- `GenerationShippingSubscriber.lastSuccessfullyShippedGeneration()` reports this subscriber's
  highest confirmed complete upload, including successful identical retries. Failed or ambiguous
  attempts and publications by another subscriber do not advance it. This is an observation, not
  a distributed writer lease; the single-publisher requirement remains.

## [0.1.48] - 2026-12-22

### Changed

- Deletion-only persistent FLAT and HNSW commits reuse durable unquantized vector, ID,
  metadata and graph payloads, writing fresh tombstones and a manifest (#244). Filesystems
  without hard links copy and fsync the payloads. Recovered append tails are copied only
  through the manifest extent; predecessor files are never truncated. Compaction still
  writes fresh payloads to remove deleted rows. Append and replacement commits retain
  their existing rewrite behavior.
- Reuse preserves the predecessor's normalization flag and excludes quantized or
  reconfigured predecessors. Public persistence, replication, pinned-reader, pruning,
  copy-fallback and publication-failure tests cover these boundaries.

### Tests

- Add the original downstream filtered-search workload: 20,000 records, 18,000 replacements,
  and 38,000 physical ordinals, with narrow and broad metadata filters against a fresh exact
  index (#230). Cover persistent and in-memory FLAT and the separately reported HNSW shape.
  This records coverage of the earlier tombstone refill fix; it is not a new query algorithm.

## [0.1.47] - 2026-12-20

Adds opt-in incremental object-store replication, verified snapshot restore and application-controlled
retention, with fixes for mutation persistence and recovery. Existing full-generation shipping stays
the default. Incremental shipping requires a new empty remote prefix and compatible readers; it
does not migrate an existing prefix or change local generation rewriting.

### Added

- `VectorCollection.advanceGenerationPast` lets a restored producer allocate new generation
  numbers beyond uploads that were not part of its application's last committed snapshot (#232).
  It preserves the restored data and current generation, and applies to the next mutation commit
  or compaction. Reapply the external observation after reopening; it is not a distributed lease.
  Local retention counts actual snapshots across allocation gaps, preserving the configured
  recovery predecessors even when generation numbers are not consecutive.
- Application-controlled incremental retention through
  `GenerationShippingSubscriber.incrementalWithExternalRetention` and `pruneBefore` (#232).
  Applications can preserve vector generations referenced by older committed descriptors.
  Cleanup is serialized with uploads, validates retained recipes before deleting, and can retry
  partial deletion. This mode requires explicit cleanup; it never prunes automatically.
- Verified restore of a specific retained generation through `GenerationSync.pull(..., generation)`
  and format-aware remote generation lookup through `GenerationSync.currentGeneration` (#232).
  Pinned restore refuses missing, corrupt or unpublished generations and local rollback; callers
  still coordinate retention for their committed snapshots.
- Opt-in immutable chunk generation shipping reuses unchanged remote payloads (#232). Complete
  versioned recipes retain at least two generations; followers validate chunks and reconstruct
  the existing local format. Requires an empty dedicated prefix, one publisher and strongly
  consistent listing. Legacy full-file shipping remains the default; local rewrite cost is unchanged.

### Fixed

- Generation replication retains queued source snapshots until uploads finish or are cancelled
  (#232). Local pruning can no longer remove files from a delayed upload. Asynchronous custom
  subscribers can override the lease-aware callback; existing synchronous subscribers retain
  their original callback contract.
- Follower pulls validate manifest-declared lengths and checksums before publishing a generation.
  Missing or corrupt downloads preserve the current snapshot, repeated pulls do not overwrite
  mapped files, and a stale remote pointer cannot roll the follower back. Downloads use the
  manifest directly rather than depending on object-store listings.
- Persistent quantized collections preserve physical code ordinals after delete and upsert (#234).
  Training still uses live vectors, while encoding retains tombstoned slots until compaction.
  Mutation commits can reopen without a quantized-code/manifest shape mismatch.
- Deleted and replaced rows no longer consume unfiltered top-k result slots (#238). Single and
  shared flat-batch searches account for tombstones before selecting live hits; metadata filters
  and minimum scores still apply. Collections with many tombstones may scan more candidates until
  compaction removes those physical rows.

### Testing

- Add pinned-FAISS parity coverage for e-means (#225) and make the HNSW append reachability
  regression deterministic (#226).
- Transport checks compare exact generation bytes, documents and ordered IDs under SIMD, plus
  exact score bits in a mandatory scalar JVM task. SIMD numerical variability remains tracked
  separately in #237; this release does not claim to fix it.

## [0.1.46] - 2026-11-29

Fixes the Q5_0 by Q8_0 kernels on hosts with 128-bit vectors, such as Apple Silicon and other ARM
NEON hosts. Hosts with 256-bit or wider vectors are unchanged.

### Fixed

- **Q5_0 by Q8_0 kernels no longer run through the Vector API's Java fallback on 128-bit hosts.**
  `ggufQ5_0Q8_0BatchDotProduct` and `ggufQ5_0Q8_0BatchedMatmul` accumulated in
  `IntVector.SPECIES_256` regardless of the host. On ARM NEON and other hosts with 128-bit vectors,
  that species cannot be intrinsified, so every lane operation was emulated: 4,702,248 bytes
  allocated per warmed 64x896 GEMV call, and in a GitHub Actions screen on Neoverse-N2 about 16-19x
  slower than integer block sums. Hosts narrower than 256 bits now use exact scalar integer block
  sums, with the same quantizer, the same float scale and FMA order, and the same parallel row
  split. Outputs are bit-identical to the scalar reference. Hosts at 256 bits or wider keep the
  vector kernel unchanged. `Q5_0NarrowHostTest` reproduces a 128-bit host with
  `-XX:MaxVectorSize=16`; it fails on the previous code and passes with 40 and 0 bytes per call.

## [0.1.45] - 2026-11-20

Corrects the Spring AI 2.1 support published in 0.1.44, and makes a supplied content hash survive
the collection, which adds a second `metadata.bin` format version. Upgrade from 0.1.44 if you use
`vectors-spring-ai`. Read the Changed entry before upgrading a deployment that mixes releases.

### Fixed

- **A supplied content hash survives the collection (#216).** `VectorCollection` rebuilt documents
  through the constructor that derives the hash from text, and `metadata.bin` had no field for it,
  so a hash that was not the SHA-256 of the stored text was replaced on read-back, and a document
  stored without its source (`Document.withHash`) came back with no hash at all: in memory, on
  disk, and after a reopen. The hash is now kept on every read path, including a search projection
  that leaves the text out, and persisted when it cannot be derived.

- **`vectors-spring-ai` on Spring AI 2.1: `upsert` and query-vector search now go through the
  framework's template methods.** 0.1.44 overrode the public `upsert(List)` and
  `similaritySearch(float[], SearchRequest)` instead of the `doUpsert` /
  `doSimilaritySearch(float[], SearchRequest)` hooks. Measured on 2.1.0 with an observation
  registry attached: `add` and text search each produced an observation, `upsert` and
  query-vector search produced none; `supportsUpsert()` and `supportsQueryEmbeddingSearch()`
  returned `false`; and the framework's text-only validation never ran. The store now implements
  the hooks and reports both capabilities. A batch containing a vector of the wrong dimension is
  rejected before anything is written.
- **Live object-store contract tests cannot delete keys they did not write.** With
  `VECTORS_LIVE_S3_PREFIX` / `VECTORS_LIVE_AZURE_PREFIX` set, the cleanup added in 0.1.44 deleted
  everything under the configured prefix. The run UUID is now always appended beneath it.

### Changed

- **`metadata.bin` format version 2, written only when needed.** A collection keeps writing
  version 1, byte for byte, until it holds a hash that cannot be derived from stored text; from
  its next commit it writes version 2, which stores each document's hash (32 bytes per document).
  Both versions are read. Checked against the published 0.1.44 jars: a collection holding only
  derivable hashes, written by this release, opens in 0.1.44; a collection that has moved to
  version 2 is refused by 0.1.44 with `metadata version mismatch: expected 1, got 2`, including
  when an earlier generation of it is version 1, so **a collection that stores supplied hashes
  cannot be opened by an older release**. Documents written before this release keep the hash
  they were read back with; nothing is rewritten.

### Removed

- **`JavaVectorsVectorStore.upsert(List)` and the public `similaritySearch(float[], SearchRequest)`
  override, both added in 0.1.44.** On Spring AI 2.1 the same calls keep working through the
  `VectorStore` interface. On lines before 2.1 they are no longer callable; the operations are 2.1
  API. `upsert` no longer accepts arbitrary objects with `document()`/`embedding()` accessors,
  which only worked for classes the adapter's package could reach.

### Build

- `-PspringAiCompileVersion` compiles the adapter against one Spring AI line and tests it on
  another; the framework-compatibility matrix gains a cell that runs baseline-compiled (1.1.4)
  classes on 2.1.0, which is what the published jar is.
- The release workflow refuses to publish a version with no `CHANGELOG.md` entry.

## [0.1.44] - 2026-11-20

Released without a changelog entry; this one was written afterwards. **If you use
`vectors-spring-ai` on Spring AI 2.1, use 0.1.45 instead**: see its Fixed entries for what is wrong
with this one.

### Added

- `vectors-spring-ai`: Spring AI 2.1.0 in the framework-compatibility matrix, with `upsert` and
  query-vector `similaritySearch` implemented (by overriding the public methods, which bypasses
  the framework's observation and validation on 2.1).

### Changed

- `S3LiveStorageBackendIT` and `AzureBlobLiveStorageBackendIT` write under a per-run prefix and
  delete it afterwards (#195).

### Removed

- The `closeIsIdempotent` test of `JavaVectorsVectorStore` was deleted by mistake; restored in
  0.1.45.

## [0.1.43] - 2026-11-17

### Added

- **`LocalFileStorageBackend.SyncPolicy`.** `EVERY_WRITE` (the default, unchanged) forces the object
  file and its directory on every put and delete; `REPLICATED` forces nothing and leaves durability
  to a caller that replicates the object to other machines. The atomic rename still rules out a torn
  object. Measured on DartVault's HC4 gate: the per-object fsync is the whole cost of a replicated
  write on a laptop SSD.

### Fixed

- **`LocalFileStorageBackend.list` during concurrent writes.** The listing walked the directory
  with `Files.walk` and threw `UncheckedIOException(NoSuchFileException)` when an entry it had
  listed was gone before its attributes were read (a temporary file renamed away, an object
  deleted by another thread). It now walks with a visitor that leaves such entries out. Found by
  DartVault's cluster store, where a backup is listed while replica writes are in flight.

## [0.1.42] - 2026-11-17

### Added

- **`ServerConfig.Provider.PROVIDED`.** An embedding application can hand the server an open
  `StorageBackend` of its own (`ServerConfig.ObjectStore.provided(backend, prefix)`); the server uses
  that one instance wherever it would otherwise open the object store, and never closes it. Not
  selectable by name: the provider exists for applications that compose the server (DartVault's
  replicated cluster store is the first). The seven-field `ObjectStore` constructor still works and
  carries no backend.

## [0.1.41] - 2026-11-17

### Added

- **`vectors-storage-testkit`.** The 26-check `StorageBackend` contract (`StorageBackendContract`, now
  `com.integrallis.vectors.storage.testkit`) as a published Apache module, so a backend implemented
  outside this repository is held to the same checks as the ones inside it: a test class implements the
  interface and supplies the backend. The in-repository backend tests now use it from there.

## [0.1.40] - 2026-11-16

### Added

- **`MetricsContributor` for embedders of `vectors-server`.** `ApiRouting(registry, config,
  contributors)` / `AdminRoutes(registry, contributors)` append each contributor's Prometheus lines
  after the engine's own on every `GET /v1/metrics`; a contributor that throws is skipped for that
  scrape and the engine's metrics still serve. The two-argument constructors are unchanged.

## [0.1.39] - 2026-11-16

### Added

- **`vectors-server` `file` object-store provider.** `--object-store-provider file` /
  `VECTORS_OBJECT_STORE_PROVIDER=file` backs collections with `LocalFileStorageBackend` rooted at the
  absolute directory given as `--s3-bucket`, for development and single-machine deployments; endpoint,
  region and credentials are rejected for this provider. `ServerConfig.Provider.FILE`.

### Changed

- **`LocalFileStorageBackend` is a filesystem sandbox.** Every key is validated before the filesystem
  is touched: non-empty, no NUL, relative, no empty / `.` / `..` segments, and not ending in the
  backend's reserved `.tmp` / `.etag` suffixes (such keys previously collided with the backend's own
  files or vanished from `list`). The resolved path must lie under the root's *real* directory, so a
  symbolic link planted inside the root can no longer redirect a read or write outside it; an object
  that is itself a symbolic link is refused. Malformed keys now fail with `IOException` instead of
  leaking `InvalidPathException`. A symlinked root is resolved once at construction. `list` no longer
  reports legacy `.etag` sidecar files as objects.

## [0.1.38] - 2026-11-15

### Added

- **`vectors-server` can back collections with Azure Blob Storage.** `ServerConfig.ObjectStore`
  gains a `Provider` (`S3`, the default, or `AZURE`); the six-argument constructor keeps meaning S3.
  `ObjectStoreSupport.open` dispatches on it, opening `AzureBlobStorageBackend` for `AZURE` with the
  container in `bucket`, the storage account name in `accessKey`, the account key in `secretKey`
  and an optional blob-endpoint override in `endpoint` (Azurite, sovereign clouds). The CLI exposes
  it as `--object-store-provider azure` / `VECTORS_OBJECT_STORE_PROVIDER`, reusing the `--s3-*`
  flags for the values; the server distribution now carries `vectors-storage-azure` next to
  `vectors-storage-s3`.

## [0.1.37] - 2026-11-15

### Added

- **Azure Blob Storage as a durable tier.** `AzureBlobStorageBackend` (`vectors-storage`) implements
  `StorageBackend` on the Azure SDK with the same semantics as `S3StorageBackend`, including the
  compare-and-swap the object-storage manifest commit relies on (`If-None-Match: *` for create,
  `If-Match: "<etag>"` for update; 412/409/404 map to a failed conditional put). Azure Blob is not
  S3-compatible, so an endpoint override was never an option for it. The Azure SDK is opt-in: add
  `vectors-storage-azure` (azure-sdk-bom 1.3.10, azure-storage-blob 12.37.2) at runtime; the base
  `vectors-storage` artifact still carries neither the AWS nor the Azure SDK. Clients built by the
  backend use the JDK `HttpClient` transport (`azure-core-http-jdk-httpclient`), and the runtime
  module excludes the SDK's default Netty transport: no native libraries, and the Netty client
  hung indefinitely before sending its first request on macOS with JDK 25 during development. The full storage
  contract runs against a real container or Azurite through `AzureBlobLiveStorageBackendIT`
  (`VECTORS_LIVE_AZURE_CONNECTION_STRING`, `VECTORS_LIVE_AZURE_CONTAINER`).

## [0.1.36] - 2026-11-14

### Changed

- **IVF centroid training defaults to k-means again; e-means is opt-in.** 0.1.35 switched
  `BuoyIndex.train` — the routing layer of every `IvfIndex`, `SubBuoyTree` and
  `DistributedVectorCollection` — from 50-iteration Lloyd k-means to the FAISS e-means port with
  no measurement. Measured afterwards on one host with both tags over an identical corpus
  (`benchmark-results/2026-11-14-0.1.35-release-audit`, "IVF recall versus latency"): at any fixed
  `nprobe` up to 16, e-means partitions reach lower recall (−0.012 to −0.033 at 200k×128, −0.016 to
  −0.058 at 100k×768) while scanning faster, and **at matched recall are 2–6% (128-d) and 2–16%
  (768-d) slower**; the full tiered build was 583 → 591 s and 370 → 327 s. The method's own authors
  fitted its scaling laws for n ≥ 10⁵, k ≥ 256 and high intrinsic dimension and call it "not optimal
  on very low-dimensional and tiny datasets"; FAISS keeps it in `contrib/` and does not train its own
  IVF indexes with it; the one independent adopter found (infino) made it opt-in. `BuoyIndex.train`
  therefore runs Lloyd's algorithm for `IvfBuildParams.maxIter()` iterations by default, exactly as
  through 0.1.34 (`BuoyIndexTest.defaultTrainerIsFiftyIterationKMeans` pins the centroids to
  `KMeans.train`'s output), and e-means is selected explicitly:
  `IvfBuildParams.defaults(n).withTrainer(CentroidTrainer.E_MEANS)`. The record gains a `trainer`
  component; the 6- and 9-argument constructors keep their meaning. The `EMeans` port, its notice and
  `KMeansEMeansBenchmark` remain.

### Fixed

- **`IvfBuildParams.maxIter` and `VectorCollectionBuilder.ivfMaxIter` take effect.** Through 0.1.35
  `BuoyIndex.train` ran a fixed 50 Lloyd iterations and ignored the value every caller passed, so
  the db layer's documented default of 30 never applied. The parameter is honoured now, and the db
  default moves from the never-applied 30 to the 50 every collection was actually built with:
  default behaviour is unchanged (the recall gate records the committed k-means rows exactly) and
  an explicit `ivfMaxIter` finally does what it says.

- **A persistent recipe collection can be built at a storage path that does not exist yet.**
  0.1.34 began writing `recipe.json` at build time so that an empty collection reopens
  (`f38e2547`), but wrote it before anything had created the storage root — the only
  `Files.createDirectories(storageRoot)` ran at the first commit — so `VectorCollection.builder()
  …storagePath(fresh).embeddingRecipe(r).build()` failed with `UncheckedIOException: failed to
  write recipe.json` (`NoSuchFileException: …/recipe.json.tmp`). Surfaced by
  `integrallis/memory`'s `RecipeAnchorTrapTest` on its first build against 0.1.34. The builder now
  creates the root before the sidecar write; `EmbeddingRecipeLifecycleTest
  .recipeCollectionCanBeBuiltAtAFreshPath` reproduces the failure on the unfixed code and passes
  on the fix.

- **Upstream notice for the FAISS e-means port.** `com.integrallis.vectors.core.cluster.EMeans` is a
  Java port of the FAISS `contrib/e_means` CPU reference (MIT). 0.1.35 shipped it under the project's
  Apache header alone. The MIT notice is now reproduced in the class, `META-INF/NOTICE` records the
  upstream revision (`2b648f0605f2ef3d14c4705350f8a0b214463878`), files and modifications, and the
  license text ships as `META-INF/licenses/faiss.txt`.

- **`recallGate` always executes.** The task is no longer cacheable or up-to-date
  (`outputs.cacheIf { false }`, `outputs.upToDateWhen { false }`). Both 0.1.35 release runs and the
  push CI of the release commit restored it `FROM-CACHE`; a gate that can be satisfied from the build
  cache gates nothing.

- **`experiments/benchmark-comparison.sh` produces results.** It passed `-Pjmh.includes="^Class.method$"`
  (JMH matches includes against fully-qualified names with `find()`, so this never matched) and
  `-Pjmh.output=json` / `build/reports/jmh` (not what `vectors-bench/build.gradle.kts` reads or
  writes), so it had never produced a number. It now uses `-Pjmh.resultFormat=JSON` and
  `build/results/jmh/results.json`, checks both refs out as detached worktrees instead of
  `git stash`/`git checkout` in the caller's tree, interleaves baseline and candidate per benchmark
  and round, and takes `BASELINE`/`CANDIDATE`/`ROUNDS`/`JMH_*` from the environment.

### Changed

- **CHANGELOG.** The 0.1.35 entries, which were published under `[Unreleased]`, now sit under their
  own heading together with the two changes that heading was missing (the IVF training default and
  the performance commits), with the measurements taken after the release.

## [0.1.35] - 2026-11-13

### Added

- **`SimilarityFunction.rawScoreOf(float)`**: reconstructs the raw similarity/distance value from a
  transformed score. Every metric (COSINE, DOT_PRODUCT, EUCLIDEAN, MAXIMUM_INNER_PRODUCT) has a
  well-defined inverse formula documented on the method. Completes the raw-score API requested in
  #117. `SearchResult` now carries an optional `SimilarityFunction metric` component and exposes
  `rawScoreOf(Hit)` for callers that need the untransformed value.

- **Runtime-queryable GGUF dispatch counters and latency histograms.** `GgufBatchedMatmulKernel` now
  tracks per-format per-route (INTEGER vs BAND_F32) wall-clock latency via `LongAdder`-backed
  nanosecond totals and call counts. Query at runtime with `latencySummary(int)`; the existing
  `routingReport()` includes mean latency in microseconds. A new property
  `vectors.gguf.batchedMatmulKernel.reportIntervalMs` prints rolling reports to stderr at a fixed
  interval. This gives Models the observability it needs to attribute embedding time to specific
  kernel routes without waiting for JVM exit (#184).

- **`GgufCrossShapeParityTest`** (#119 deliverable): verifies that Q6_K and Q8_0 batched grouped
  projection produces the same results as N independent single-row projections, for batch sizes
  1/2/4/8 and non-power-of-two tails 3/5/7/9.

- **`GgufBatchedMatmulKernel` grouped call counters.** `recordGrouped(format, batch)` and
  `groupedCounts(format)` distinguish grouped (dual/triple) batched matmul calls from independent
  single-matrix calls. Source-code audit of the Models embedding backend (documented in
  `experiments/grouped-projection-audit/README.md`) shows: encoder-only models never reach grouped
  projection; decoder-based embedding models reach it inside the generative forward pass. Closes
  #186.

- **`EmbedKernelShapesBenchmark`** (#185 deliverable): JMH benchmark measuring the Vectors kernel
  portion of embedding model forward passes with conditional batching (single-document vs
  LAST_TOKEN batched). Shapes cover MiniLM (384-dim) and standard (768-dim) encoder transformer
  roles (FFN up/down, QKV) at token counts 1/4/8/16/32.

### Fixed

- **`PanamaVectorUtilSupportProvider.isAvailable()`** now probes `jdk.incubator.vector` module
  availability with `Class.forName("jdk.incubator.vector.FloatVector")` before touching
  `PanamaConstants`, producing an actionable `IllegalStateException` that names
  `--add-modules=jdk.incubator.vector` instead of a cryptic `NoClassDefFoundError` (#116).

### Changed

- **`SimilarityFunction` Javadoc** corrected the incorrect class-level claim that byte vectors
  return raw scores. Every enum member now documents float formula, byte formula, and range
  explicitly. `SearchResult.Hit#score` documents the transform semantics and references
  `SimilarityFunction` (#117).

- **IVF centroid training defaults to e-means** *(reverted in 0.1.36; e-means is opt-in there)*. `BuoyIndex.train` calls
  `EMeans.train(dataset, k, 5.0f, seed)` where it called `KMeans.train(dataset, k, 50, seed)`
  (`vectors-ivf/.../BuoyIndex.java:73`; e-means after Bessa et al. 2026, ported from FAISS
  `contrib/e_means`). This changes every IVF index built from 0.1.35 on. It was not measured before
  publication. Measured afterwards against 0.1.34 on one host, same seeds
  (`benchmark-results/2026-11-14-0.1.35-release-audit`): recall@10 on the gate's 10k×128 corpus
  IVF_FLAT nprobe=8 0.3615 → 0.3650, IVF_PQ nprobe=8 0.3050 → 0.3070 (over-query 1.0) and
  0.7160 → 0.7335 (over-query 4.0); `IndexBuildBenchmark.buildIvfFlat` n=5000 76.5 → 34.7 ms
  (0.454×), n=1000 unchanged; training alone (`KMeansEMeansBenchmark`, 18 shapes from 10k×64×64 to
  100k×128×1024) takes 0.19–0.71× of the 50-iteration k-means time, median 0.32×. Search latency at a *fixed* nprobe moves both ways (−9% to +24% at
  10k–100k×128) because the partitions differ; the audit's recall-versus-latency curves are the
  comparison that holds.

### Performance

- **Twenty-five `perf(...)` commits** across the HNSW and Vamana searchers and builders, the commit
  pipeline, the caches and the db ingest/search path (`871dafcc`..`b500e86e`; each has an
  `experiments/perf-*/README.md` stating its hypothesis). None was measured against the released
  0.1.34 before publication. Measured afterwards on an EPYC 7R13 (Temurin 25), both tags as
  detached worktrees, interleaved per benchmark, JMH `fork=2 × 5 iterations × 2 rounds` (n = 20 per
  arm; `benchmark-results/2026-11-14-0.1.35-release-audit/derived/phase1.md`): Vamana search
  1.128× throughput; HNSW build 0.935× / 0.958× time (n = 1000 / 5000); commit `copyOfAndStage`
  0.969–1.011×; GGUF batched matmul 0.986–1.045× across 16 shapes, so the unconditional per-call
  latency counters added in this release cost nothing measurable. **HNSW search**: the first reads (0.971× throughput on a 2000-node graph at four forks per arm;
  1.080× latency raw at 100k with one fork per round) suggested a dim = 128 regression; a 15-fork
  attribution run at 10k×128 (`derived/revert.md`) measures 0.1.35 at **0.917× the latency of 0.1.34**
  (8% faster, P(0.1.34 fork faster) = 0.07) with no single commit moving it, and the same build's forks
  spread ±6% — the earlier readings were fork noise. dim = 768 is faster (0.853× latency at 10k raw,
  0.823× at 100k through the facade). No HNSW code changes in 0.1.36.

## [0.1.34] - 2026-11-09

### Fixed

- **An explicit `vectors.gguf.threads` override is capped at the compute-thread count instead of
  the processor count.** The default pool size already came from `CpuTopology.computeThreads()`,
  which reduces to performance or physical cores, but the override was clamped at
  `availableProcessors()`. So the default protected against an SMT-oversubscribed,
  barrier-synchronised pool and an explicit request did not: a caller pinning a thread count for
  reproducibility bought the oversubscription silently.

  Measured on an AMD EPYC-Milan box with **8 logical / 4 physical** cores
  (`Thread(s) per core: 2`, `Core(s) per socket: 4`), LLaVA 1.5 7B Q4_K_S decode through the
  native kernel: **10.13 tok/s at four threads, 7.20 tok/s at eight — a 29% loss** from honouring
  the request literally. That is the second independent measurement of the effect; the 0.1.33 entry
  above records the first, on a 16-core/32-thread EPYC where sixteen threads beat thirty-two.

  The clamp is now the same quantity as the default, so `computeThreads()` keeps its existing
  fallback: on a platform that reports neither performance nor physical cores it is the processor
  count, and the cap lands exactly where it did before. A single-core container now builds a
  one-thread pool rather than an eight-thread one.

  `parallelism()` reports the effective count, which is the value a receipt should record — the
  requested property is a request, not what ran.

  One measurement note worth keeping, because it cost real time: the same thread change on the
  **pure-Java** Panama path moves decode only 2.23 to 2.03 tok/s, a 9% difference. The 29% appears
  only on the route the product runs, so any thread-count conclusion drawn without the native
  kernel understates it threefold.

## [0.1.33] - 2026-11-04

### Changed

- **GGUF worker pools are sized from the machine's performance cores instead of
  `Runtime.availableProcessors()`.** One typed decision on Qwen2.5-1.5B Q4_K_M cost 2530 ms on an
  i9-14900HX (8 performance cores with 2 threads each plus 16 efficiency cores, 32 logical) and
  877 ms on the same machine at eight threads: **2.88x**, reproducible to within 1% over three
  repeats, with identical accuracy in every arm. The optimum is exactly that CPU's
  performance-core count, and four threads is worse again, so the figure that mattered was the
  number rather than the direction.

  `availableProcessors()` counts efficiency cores as equals and counts two hardware threads of one
  core as two cores. A pool that divides work evenly and meets at a barrier then costs whatever its
  slowest member costs, so one efficiency-core thread held up all thirty-two. `CpuTopology` now
  resolves performance physical cores, **clamped to `availableProcessors()`** so a CPU-limited
  container is not handed its host's core count, reading Linux typed cpulists, then
  maximum-frequency clustering, then ARM `cpu_capacity`, then `hw.perflevel0.physicalcpu` on macOS.
  `VectorUtil.computeThreads()` exposes the same number so a caller running its own compute pool
  beside this one can size it from the same figure.

  Two details were wrong on the first attempt and are now tested against a synthetic tree shaped
  like the real CPU: `/sys/devices/system/cpu/types` does not exist on the i9-14900HX's own kernel,
  so the typed read answered -1 on exactly the hardware it was written for; and frequencies must be
  clustered rather than maximised, because that part reports three groups and taking the top one
  answers two cores where the right answer is eight.

- **The persistent GGUF executor publishes a job with a generation counter and a completion
  countdown on separate cache lines, in place of a `Phaser`.** A Phaser keeps the arrival count and
  the release signal in one word that every party both CASes and polls, so the handshake grew with
  thread count: publishing a stage plan to eight threads cost 3.09x what publishing to one cost,
  against 1.28x for the new path, and 2.59x faster in absolute terms at eight threads. On the
  row-matmul path, which refuses to go parallel below a mebibyte of weights, the two are
  indistinguishable — published as a null, since a 2 us handshake cannot show beside 450 us of
  arithmetic.

  Both executors are held to one parameterized contract suite, so the comparison is between two
  implementations of a single contract rather than two sets of tests.


## [0.1.32] - 2026-10-27

### Fixed

- **Activations are now reproducible on every platform, not only aarch64 at a 128-bit float
  species.** `lanewise(VectorOperators.EXP)` changes its rounding once HotSpot intrinsifies the
  call, so a model's first forward pass produced different floats from every later one: the same
  input could yield a different answer depending on where in a run it was evaluated. That affected
  all of x86-64 and aarch64 above 128 bits — in other words, most deployments.

  The routine that aarch64 already used contains no `EXP` or `LOG` intrinsic at all. It evaluates
  exp with fused multiply-adds and integer exponent shifts, every one of which the JVM specifies
  exactly, so it is tier-stable by construction. Nothing in that arithmetic was ever
  ARM-specific — only the predicate that gated it and a hardcoded 128-bit species. Both are gone:
  all three activation sites (`swiGlu`, `sigmoidAndScaledSoftplus`, `causalDepthwiseConv1dSilu`)
  now take it unconditionally, at the machine's preferred vector width, and the non-deterministic
  branches are deleted rather than kept as a fallback.

  **Measured cost on x86-64 AVX2**, HuatuoGPT-o1-7B-Q4_K_M, eight alternating pairs on an isolated
  dedicated-vCPU host: decode throughput ratio **1.0026** on the median and **1.0039** against the
  mode the previous build selects in six runs of eight — that is, at parity or slightly faster for
  most runs. The mean-to-mean ratio is 0.9660; the entire 3.4% difference comes from two runs in
  eight where the previous build reached a faster compilation mode.

  **Measured task impact**, 120 JevBench decision cases decoded with the model's own vocabulary:
  the previous build answers 85/120 correctly, this one 84/120 — a one-case difference that is
  0.20 of one standard error at this sample size, with McNemar exact p = 1.000. Two cases change
  for the worse and one for the better. Resolving an effect that size would need roughly 24,000
  cases, so this is reported as "no measurable change", not as a gain or a loss.

  Two byte-identical builds of the previous release score identically on the same cohort, which is
  what makes those comparisons attributable rather than noise.

  Output values on x86-64 do change, because the previous values came from an implementation that
  was not reproducible; making them reproducible means settling on one set. aarch64 at 128 bits is
  unaffected. The two Qwen3.5-only sites are now deterministic on x86 as well, and their output
  impact is **not** separately measured — the cohort above exercises `swiGlu` on a qwen2 model.

## [0.1.31] - 2026-10-26

### Fixed

- Give the F32 reductions on the GGUF model-inference paths an order the compiler cannot choose, so
  a projection produces the same bits before and after HotSpot compiles the method. `reduceLanes`
  leaves the association order to the JIT, and float addition is not associative, so the first
  forward pass through a model could disagree with every later one.

  Scope is deliberately narrow: ten call sites in `ggufF32MatVecDot` and the Q8-to-F32 matrix, all
  of which inline. Cosine similarity is **not** changed -- the arithmetic oracle in
  `CosineAllocationTest` caught a one-ULP difference there, so that path keeps its previous
  reduction. Integer, short and long reductions are untouched throughout, because integer addition
  is already associative and therefore already exact.

  Activation arithmetic is **unchanged** in this release. The platform vector exponential is still
  used everywhere except aarch64 at a 128-bit float species, exactly as in 0.1.30.

### Changed

- Hold every document to the current release version and check that it is held, so the landing
  page, the Antora descriptor and the published coordinate cannot drift apart silently.

## [0.1.30] - 2026-10-12

### Fixed

- Preserve recipe metadata and identity when reading compact JSON; reject malformed or ambiguous
  documents with a bounded structural parser, without adding a runtime dependency.
- Reject overlapping input/output ranges before matrix multiplication can corrupt activations.
  Q8-to-F32, F32, BF16 and direct MXFP4 projections retain support for valid separate buffers;
  batch APIs continue to support disjoint ranges within one array.
- Keep SwiGLU, recurrent sigmoid/softplus gates and convolution/SiLU numerically stable before
  and after JIT compilation **on aarch64 with a 128-bit float species**, correcting Bonsai 2
  native sequential/batched prefill divergence there while preserving existing float intermediates
  and convolution history.

  On every other configuration -- all x86, and aarch64 at other vector widths -- activation
  arithmetic is **unchanged from 0.1.29** and continues to use the platform vector exponential.
  Output is therefore identical to the previous release on those targets, and the cold/hot
  activation guarantee does not extend to them. A deterministic substitute was implemented and
  measured, and it cost task quality on x86 (JEVBench 76/120 against 75/120 on a fixed
  148-case comparison), so it was not adopted. The quantized and F32 matrix paths keep their
  existing cold/hot guarantees on all targets.
- Preserve BF16 projection reduction order across compilation states and batch shapes so
  fresh native Bonsai sessions retain identical full-vocabulary logits, not just selected tokens.
- Guard nested projection executor callbacks and maximum integer ranges used by BF16 row dispatch.
- Avoid allocating a captured row callback for BF16 batches that execute on the calling thread.
- Remove unread quantization builder state and an unused RAG demo tab constant.
- Exercise 48-head recurrent gates, persistent four-tap history, offsets, tails, aliases,
  concurrent callers, vector-width settings and disabled-FMA operation in regression checks.

## [0.1.29] - 2026-10-10

### Fixed

- Async ingestion completion callbacks can close the ingestor without joining their own worker.
- Scatter/gather returns after its deadline even when a client ignores interruption. Clients remain
  responsible for transport deadlines; cancellation cannot forcibly terminate an uncooperative client.
- Remove an unused demo helper and accidentally tracked Python bytecode.

### Build and dependencies

- Verify resolved internal release versions, dependency direction, and shared external policy in
  every published module. Embed the dependency contract in released jars for downstream validation.
- Align Jackson through BOM 2.22.3 (annotations 2.22) and SLF4J 2.0.20. Update the optional S3 runtime
  to AWS SDK 2.55.14, Netty 4.1.139.Final and HttpClient 5.6.5 / HttpCore 5.4.4.
  Update Commons Codec to 1.22.1, Caffeine to 3.3.0, and Avaje JSON to 3.15.
- Check published dependency graphs using separate Maven and Gradle consumers.

## [0.1.28] - 2026-10-06

### Fixed

- The GGUF quantized batched GEMV required the activation vector's length to equal `cols` exactly,
  while `out` was already allowed to be oversized and the q8 scratch arrays are documented as
  holding "at least `cols`" entries. The kernels quantize and read exactly `cols` values and never
  consult `query.length`, so the activation is now accepted as a prefix too. A model whose
  feed-forward width varies per layer reuses one buffer sized for its widest layer; requiring exact
  equality made its narrower layers fail on the quantized path while the float path, which takes
  `cols` the same way, worked. A buffer shorter than `cols` is still rejected.

- `ScalarQuantizer.decode` on an int8 quantizer sized its result by the encoded buffer's length
  rather than by the quantizer's dimension. One int8 byte holds one dimension, so a correctly sized
  buffer was always decoded correctly; a longer buffer — a pooled or reused array, or one sized for
  a wider quantizer — returned a longer vector whose tail was decoded padding. The int4 path already
  stopped at the declared dimension, and `encode` already rejects a vector that is not that long, so
  both sides of the codec now hold the same contract.

## [0.1.27] - 2026-10-04

### Performance

- Persisted full-precision HNSW COSINE queries avoid per-neighbor segment-view allocations
  and prepare the batch query norm once. On the recorded 8-vCPU AMD EPYC VPS, public queries
  at ef=100 took 10.71% less time on GLOVE and 18.21% less on DBpedia versus the preceding
  merged main. Graphs, search budgets and precision were unchanged, and all measured result-ID
  and raw score-bit digests matched. See the [query results](scripts/query-performance/RESULTS.md)
  for every workload, control, baseline and reproduction command.
- Large isolated in-memory COSINE flat queries automatically use available CPU workers, with
  a shared expansion limit and coordination for batches and concurrent bursts. The same VPS
  comparison measured 87.91% and 68.70% less single-query time on GLOVE and DBpedia respectively.
  This uses more cores and a temporary score buffer; it is not a claim of reduced CPU work.
  Euclidean and DOT scans retain their original serial scoring.
- Compatible exact COSINE batches reuse stored-vector norms and coordinate parallel scans.
  Concurrent HNSW construction and serial construction avoid additional allocation and scoring
  work. The [batch/construction results](scripts/exact-reuse/RESULTS.md) and
  [default-construction results](scripts/default-construction/RESULTS.md) retain the separate
  baselines, raw evidence and unchanged recall gates; their percentages are not additive.
- Persistent commits append eligible vector payloads instead of materializing collection-sized
  vector arrays, combine prefix checksums, stream metadata, and reuse writer graph resources.
  Prefix-aware verification and recovery handle interrupted appends. Generation subscribers,
  including object-store shipping, retain independent payload files.
- Includes the merged model-kernel work for banded GEMM and SIMD K-quant dequantization.

### Fixed

- Studio projection requests and event streams retain ownership of the latest request, so stale
  responses cannot replace its result or change a completed status to `stream closed`.
- Projection SSE endpoints replay completion, failure and cancellation to late subscribers,
  including jobs that finish while the connection is subscribing.
- Studio t-SNE honors the requested seed and allows normalized embeddings to finish the requested
  optimization budget instead of stopping at a collapsed early-exaggeration state. Non-finite or
  collapsed output produces an explicit error. Completing that budget can take longer than the
  previous premature exit; this is a correctness fix.

### Validation and compatibility

- Regression coverage includes exact score bits, filtered/tied/deleted results, query mutation,
  concurrent scan scheduling, commit recovery, projection races and t-SNE reproducibility.
  CI exercises ARM64, x86 128-bit vectors and scalar fallback, plus the unchanged recall gate.
- These optimizations apply automatically. No new runtime switch or on-disk format migration is
  required. Measured performance is specific to the retained workloads and hardware; it does not
  establish a ranking against other libraries or cold-start performance.

## [0.1.26] - 2026-10-02

Committing often no longer costs more than committing once. Every commit rebuilt the HNSW graph from
every live vector, so an ingest split into K batches paid K full builds of growing size — quadratic in
the number of commits. Measured on 8 dedicated cores, 50,000 vectors at 512 dimensions, build
throughput fell from 2,060 vec/s at a single commit to 107 vec/s when committing every 1,250, halving
each time the commit count doubled. A commit now extends the previous generation's graph and inserts
only the new vectors, which holds throughput at 1,199 vec/s at that cadence — 11.2x — with recall
unchanged.

Two correctness defects were found while validating that, both of which degraded results silently
rather than failing:

- An appended node that drew a level above the existing entry became the graph's entry point without
  being inserted, leaving it with no edges and stranding every search that started there. recall@10 on
  a persistent collection committed in six batches was 0.170.
- `graph.bin` stores neighbour ids without scores and synthesises them on decode, which is sound while
  a committed graph is read-only. Extending a decoded graph ordered its neighbours by those synthetic
  values: 568 of 1,000 vectors failed to retrieve themselves as their own nearest neighbour. Carried
  edges are now rescored from the vectors. **`HnswGraphMerger` had the same defect**, so persistent
  compaction degraded graphs in every release that shipped it.

Collections written by earlier releases are unaffected on disk and need no migration; the format is
unchanged.

## [0.1.25] - 2026-09-27

Fixes the upgrade path 0.1.24 shipped without. 0.1.24 made the manifest version an exact match, so a
0.1.23 collection stops the build — that part was intended. What went out with it was an error message
blaming the filesystem and the advice to rebuild the collection, meaning re-run an embedding model
over the whole corpus. **That advice was wrong**, and this release replaces it.

### Added

- `ManifestMigration` upgrades a collection's manifests in place, without re-embedding anything.
  Version 5 added a recipe flag at offset 160 and a 32-byte hash after it, moving the self CRC to 196
  and the header from 164 to 200 bytes. Every field version 4 carried keeps its offset, **no payload
  file changed format** — `VERSION_METADATA`, `_IDMAP`, `_QUANTIZED`, `_GRAPH` and `_TOMBSTONES` are
  all still 1 — and the content hash version 5 introduced is derived from stored text on read rather
  than persisted. So the upgrade is a few hundred bytes per generation.

  Measured on the bundled 1,929-prompt router index, a real version 4 collection: after a
  manifest-only rewrite its held-out evaluation returned **per-item results identical to a full
  rebuild** across all 481 prompts, 0.9044 either way.

  `inspect` reports, `migrate` writes, `migrationAvailable` answers the one question a caller usually
  has. The batch `main` reports by default and needs `--apply` to write, and exits 1 when a dry run
  finds work so a deployment can gate on it.

- `VectorCollectionBuilder.migrateOlderFormats(boolean)`, **off by default**. Rewriting a file inside
  somebody's collection because they happened to open it is not a default. The previous manifest is
  kept as `manifest.bin.v<n>.bak`, the rewrite is tmp/fsync/`ATOMIC_MOVE`/dir-fsync, and re-running is
  a no-op.

- `java-vectors.migrate-on-startup` in the Spring Boot starter, **off by default** — the idiom Flyway
  established, for the common case of one application owning one collection. Only applied alongside
  `storage-path`: an in-memory collection has no manifest.

- `vectors-spring-batch` (**new published module**) — `CollectionRootItemReader`,
  `ManifestMigrationItemProcessor`, `MigrationReport` and `ManifestMigrationTasklet`. Chunk-oriented
  so a bad collection can be skipped and the rest carry on; `IOException` propagates rather than being
  swallowed, because Spring Batch already owns that decision and a caught one would report a clean job
  over a collection that never migrated.

- `vectors-jakarta-batch` (**new published module**) — a JSR-352 batchlet for containers that are not
  Spring: JBeret under WildFly or Quarkus, and Open Liberty. Exit status is `MIGRATED`, `PENDING`,
  `CLEAN` or `ATTENTION`, kept apart so a JSL can branch on them; an unrecognised `apply` property is
  refused rather than read as false, since silently dry-running an operator who typed `apply="yes"`
  leaves them believing the collections were upgraded.

- Studio shows each collection's on-disk manifest format and how it relates to what this build reads,
  as `CollectionFormat` with `CURRENT`, `OLDER`, `NEWER` or `UNKNOWN`. `OLDER` is styled as a warning
  rather than an error: the collection is intact and one migration away, but every action on it fails
  until then, so it must not look ordinary.

### Fixed

- **An older collection did not appear in Studio at all.** The scan called `Manifest.readFrom`, which
  validates the version before returning, so a version 4 collection threw, was caught, and left one
  line in a log. From the UI it was indistinguishable from a collection that did not exist — the worst
  available reading, since the data is intact.

- A collection from an older format now says so instead of blaming the filesystem. Recovery used to
  bootstrap over the unreadable generation and fail with `generation directory already exists`, which
  points at directory state rather than at the format. Merged before this release but **after the
  0.1.24 tag**, so 0.1.24 shipped without it.

- The manifest header specification in `Manifest`'s javadoc still said version 4 and a 164-byte
  header. Its rows were correct; the two summary values were a version behind, in the one document
  someone reads to write a reader or migrate a collection.

### Changed

- The error for an older collection now names the migration instead of telling the reader to rebuild.
  The 0.1.24 notes below say "there is no in-place migration" and that the error "names both
  versions"; neither was true of what shipped, and both are corrected here.

## [0.1.24] - 2026-09-27

### Changed — BREAKING (on-disk format)

- **`VERSION_MANIFEST` 4 → 5. Collections persisted by 0.1.23 or earlier will not open.** The manifest
  header grows from 164 to 200 bytes to carry an embedding-recipe anchor, and the version check is
  exact rather than a floor. The error names both versions and says to rebuild. Accepted because the
  library is newly released with no known production deployments; there is no in-place migration.

### Added

- **Embedding provenance.** A collection can record *how* its vectors were produced and therefore tell
  which of them are stale. Previously a collection's only tie to the model that filled it was the
  dimension — and dimension is not identity: two unrelated 768-dimension models produce mutually
  meaningless vectors, and the store mixed them silently, so a query embedded with one and searched
  against the other returned confidently ranked nonsense with no error.
  - `EmbeddingRecipe` records model id, version and optional content digest, **separate document and
    query prefixes** (instruction-tuned embedders are asymmetric), pooling, normalisation, truncation
    policy and `maxInputTokens`, with a stable `recipeHash()` over a canonical field rendering.
  - `attestation()` distinguishes `ATTESTED` (a weights digest is recorded, so a vector can be
    re-derived and compared) from `DECLARED` (a name only, so a model swapped behind it is
    undetectable). The two are never conflated.
  - `ContentHash` — SHA-256 of the input a vector was produced from, hashed **after** chunking, prefix
    and truncation, so it answers "would re-embedding change this vector".
  - `Document.contentHash` is derived from `text` when present. It is required only where a collection
    declares a recipe: declaring *how* vectors are made creates the duty to record *what* each was made
    from. Plain vector storage is unaffected, and `Document.of(id, vector)` still works.
  - `VectorCollectionConfig.withRecipe(...)` refuses a recipe whose dimension or metric contradicts the
    collection, because a recipe that could not have produced these vectors is worse than none.
  - Recipes are **immutable once a collection holds vectors**: changing one invalidates every stored
    vector, so it is a migration rather than an update. Reopening without restating the recipe keeps it.
- **`RecipeCodec` SPI** with a dependency-free default, so the core library carries no JSON dependency.
  Discovery order: explicit argument, then `-Dvectors.recipeCodec`, then a single `ServiceLoader`
  provider, then the built-in. Two providers and no property set is an error rather than a coin toss.
  Swapping codecs is safe: `recipeHash()` comes from the canonical rendering, not the serialised text,
  so a collection written by one codec verifies under another.
- **New published module `vectors-db-jackson`** — an opt-in Jackson `RecipeCodec`.
- **Studio surfaces provenance** on the collection page and in the collections list: attested, declared
  and unknown are visually distinct, tooltips state consequences rather than states, and a collection
  with no recipe carries a written note that its rankings cannot be audited. `UNKNOWN` is deliberately
  not styled as an error — plain vector storage is a legitimate choice.

### Fixed

- **Spring AI adapter applied no instruction prefixes.** Documents and queries were both embedded bare,
  so for an instruction-tuned model such as Nomic (`search_document:` / `search_query:`) every ingest
  and every search was subtly wrong — a silent retrieval-quality loss rather than an error. The adapter
  now applies the collection recipe's document prefix at ingest and query prefix at search, hashes the
  prefixed text, and stores the original text so re-embedding does not double-apply.
- **LangChain4j adapter** now verifies an incoming embedding's dimension against the collection's
  recipe, naming that recipe's model. It cannot apply prefixes — LangChain4j embeds before calling the
  store, so no model is in scope — and that limitation is documented rather than left implied.

### Notes

- ARM **correctness** for the pinned reductions is evidenced by the aarch64 CI job. ARM **throughput**
  is unmeasured.


## [0.1.23] - 2026-09-25

### Fixed

- Make the desktop multimodal RAG distribution launch with its bundled JavaFX dependencies
  and restrict macOS Dock JVM options to macOS.
- Qualify Studio with the native ARPACK dependency needed by connected-graph UMAP projections,
  and preserve hidden UI controls when layout styles apply.
- Update Jackson and Netty in the published optional runtime dependencies to patched versions.
- Ensure Maven consumers resolve those patched runtime versions as well as Gradle consumers;
  validate each optional runtime's staged POM independently in CI and release validation.
- Run S3 and Studio integration tests in CI and release validation. Pin the S3 test emulator
  to LocalStack 4.1.0, which implements the `If-Match` conditional-write contract under test;
  the former 3.8 image silently accepted stale ETags.
- Corrected the security policy to describe the published release line and the optional S3
  runtime inside the CPU publication scope.

- Q6_K's scalar and Vector API routes now produce bit-identical results. The scalar route kept
  eight float lane accumulators, documented as existing so its reduction order would match the
  eight-lane order of the Vector API route. That was true of an older SIMD implementation; the
  current one reduces each super-block to a single integer and applies one fused multiply per
  block. The two therefore folded in different orders and disagreed by one to two units in the last
  place at every width, including a single super-block.

  **The Vector API route is unchanged, so nothing computed on a host with 256-bit vectors or wider
  moves.** The scalar route, which serves narrower hosts and the explicit scalar provider, now
  agrees with it instead of differing in the low bits. Results that previously depended on which
  route ran are now the same either way.

  The existing scalar-versus-Vector-API comparison for Q6_K asserted `offset(1e-3f)`, wide enough
  to hide the defect for as long as it existed; it now asserts bit-equality, and a Q4_K control
  runs beside it so a future failure cannot be blamed on the harness.

## [0.1.22] - 2026-09-16

### Changed

- The persistent GGUF row executor polls at every stage barrier before it parks
  (`vectors.gguf.pollMillis`, default 5 ms). The Models pure-Java backend, which issues ~200
  barriers per decode token, measured +45% decode on dedicated cores (6.4 to 9.4 tok/s) and up to
  +80% on shared vCPUs; prefill is unchanged.

### Added

- `VectorUtil.ggufPollMillis()` / `setGgufPollMillis(long)` set the barrier budget at run time for
  every persistent executor in the JVM. A caller that runs its own compute pool beside the
  executor should set 0: with both polling, prefill on the Models native backend fell from 126 to
  40 tok/s.

## [0.1.21] - 2026-09-14

### Added

- Added a little-endian `MemorySegment` factory for owned F32 execution matrices, allowing
  in-process runtimes to copy validated serialized weights into a stable Java execution layout.

### Fixed

- Made owned F32 execution matrices bit-identical before and after JIT compilation by using a
  fixed SIMD reduction tree.
- Optimized single-input F32 projections with four-row execution, improving the combined low-rank
  adapter projection shapes by 25.49% in the controlled benchmark while retaining determinism.

## [0.1.20] - 2026-09-05

### Added

- Added owned F32 execution matrices for inference runtimes that deliberately widen compact
  serialized weights once to avoid decoding them on every projection.
- Added a GGUF Q8_0-to-F32 prepared matrix with batched multiplication and explicit serialized
  versus execution-memory accounting.

### Fixed

- Added a regression gate proving Q8_0 batched matrix multiplication cannot overflow a signed
  16-bit lane reduction at the maximum block dot product.

## [0.1.19] - 2026-09-02

### Added

- Added scalar and Panama Vector API matrix-vector kernels for signed packed INT4 weights with
  FP16 group scales, including row-major and input-major layouts, batched execution, and reusable
  signed-INT8 activations.
- Added deterministic correctness tests and a retained MobileMoE-shaped JMH experiment comparing
  direct packed INT4 with rejected BF16 expansion and the selected prepared-Q8 runtime layout.

## [0.1.18] - 2026-08-30

### Added

- Added scalar and Panama Vector API kernels for SwiGLU, Qwen 3.5 gate transforms, and fused
  causal depthwise convolution with SiLU. The fused convolution preserves exact recurrent history
  semantics while removing the scalar channel loop from Qwen 3.5 inference.

## [0.1.17] - 2026-08-30

### Changed

- Reduced MXFP4 hot-loop scale access overhead without expanding mapped weights. Three-fork EPYC
  measurements improved the official GPT-OSS gate/up and down projection shapes by 5.66% and
  5.59%, while exact scalar/SIMD parity and the official-checkpoint oracle gate remained green.

## [0.1.16] - 2026-08-30

### Added

- `Mxfp4Matrix` provides zero-copy standard E2M1/E8M0 matrix views, exact F32-activation
  multiplication, and a Java Vector API W4A8 kernel with reusable prepared Q8_0 activations.
- Added deterministic encoding, approximation, activation-reuse, SIMD, and scalar coverage plus a
  reproducible JMH gate derived from the pinned FreeToken implementation.

## [0.1.15] - 2026-08-30

### Changed

- Q5_K batched matrix multiplication now reuses each unpacked weight row across a two-query
  remainder. The controlled batch-2 kernel gate improved by 40.6% with exact outputs; full groups
  of four and unsupported platform envelopes retain their established paths.

## [0.1.14] - 2026-08-29

### Changed

- Parallelized large CQ2, CQ3, CQ4, and ternary rotated-codebook row projections while retaining
  the serial path for small routing matrices. Needle-sized CQ2 and CQ4 projections improved by
  roughly `4.9x` and `5.7x`, respectively, in the targeted Java benchmark.

## [0.1.13] - 2026-08-27

### Added

- `RotatedCodebookMatrix.accepts(...)` lets Java inference runtimes safely reuse one
  prepared activation across compatible compact matrices without relying on exceptions.

## [0.1.12] - 2026-08-25

### Added

- `BFloat16Matrix` executes mapped little-endian BF16 matrix/vector and batched
  multiplication without expanding the stored weights to F32.
- `RotatedCodebookMatrix` executes CQ2, CQ3, CQ4, and ternary Hadamard-rotated
  codebook matrices, including reusable prepared activations and row slices.

### Changed

- Avaje and Jackson VCR serializers now share one canonical cassette-tree codec in
  `vectors-vcr-core`. Their JSON remains cross-compatible while new structured and streaming
  fields have a single mapping implementation.
- Mapped BF16 batches parallelize across independent rows at the provider boundary while
  preserving deterministic per-row accumulation.

## [0.1.11] - 2026-08-23

### Added

- Spring AI and LangChain4j streaming chat interfaces now record and replay ordered
  response chunks, thinking updates, and tool-call events. Dual-mode LangChain4j
  models retain both their blocking and streaming interfaces when wrapped.
- Cassettes now carry canonical SHA-256 request signatures covering model inputs,
  generation settings, tools, response formats, and framework-exposed defaults.

### Fixed

- `PLAYBACK_OR_RECORD` now replays only matching signed requests and automatically
  replaces missing, unsigned legacy, or stale interactions. Strict `PLAYBACK`
  rejects stale cassettes instead of returning a response recorded for different
  inputs or settings.
- Spring AI chat playback now reconstructs structured assistant messages, tool calls,
  all generations, generation metadata, response attributes, token usage, rate
  limits, and prompt-filter metadata rather than returning assistant text alone.
- Avaje and Jackson cassette serializers now preserve the expanded structured and
  streaming payloads while remaining interoperable with each other.

## [0.1.10] - 2026-08-23

### Fixed

- VCR model wrappers now register every successfully written cassette with the active
  JUnit 5 or TestNG test lifecycle. If a recording test fails after a model call, the
  framework deletes the cassettes written by that test instead of leaving partial
  fixtures behind.

## [0.1.9] - 2026-08-20

### Fixed

- Spring AI semantic-cache hits now preserve the response model and expose
  `vectors.semantic-cache.hit` plus the matching similarity in response metadata.
  `SemanticCachingChatModel.isCacheHit(...)` and `cacheSimilarity(...)` provide
  typed access so applications can report avoided model calls accurately.
- RAG applications can mark the user intent with
  `vectors.semantic-cache.key` instead of embedding repeated instructions and
  retrieved context as the cache key.

## [0.1.8] - 2026-08-20

### Fixed

- The Spring Boot starter now supplies the application's `ObservationRegistry`
  to `JavaVectorsVectorStore`, enabling the standard
  `db.vector.client.operation` metrics and traces when Actuator is present.

## [0.1.7] - 2026-08-07

### Added

- **Quantized-only persistent collections.** A persistent `FLAT` collection can now
  store only its compressed codes by setting `.quantizedOnly(true)`. This removes the
  full-precision `vectors.bin` payload for substantially smaller distributable indexes;
  search scores are approximate and the collection is sealed after its first commit.
  Existing collections reopen from their manifest without repeating the quantizer or
  quantized-only builder settings, and compressed payload dimensions are validated on
  open.

### Changed

- **Faster Q4 batched dot products.** The Panama kernel accumulates four Q4 blocks per
  scratch write, reducing intermediate traffic. Controlled benchmarks improved batch
  sizes 4 through 32 by roughly 4–7 percent.

## [0.1.6] - 2026-08-07

### Added

- **`vectors-router`** — semantic routing. Classifies a query into named routes by
  embedding similarity: each route carries reference phrases, and a query takes the
  route of its nearest reference when that reference is within the route's distance
  threshold. References are L2-normalized once at construction so routing is a dot
  product per candidate.

- **`vectors-cache-semantic-spring-ai`** and **`vectors-cache-semantic-langchain4j`** —
  chat-model decorators that answer from a *semantically* similar earlier prompt.
  The existing `vectors-cache-spring-ai` / `vectors-cache-langchain4j` decorators key
  on an exact request string, so "how do I reset my password" and "I forgot my
  password" are separate entries; these embed the request and serve a hit when an
  earlier one is within the cache's threshold. Responses carrying tool calls are
  returned but never stored, since replaying one would skip the tool.

- **Entry attributes and `CacheFilter` on `SemanticCache`.** Similarity alone cannot
  decide that a cached answer may be served: a completion generated at temperature
  0.9, for another tenant, or by another model can be an excellent semantic match and
  still be the wrong thing to return. Entries now carry attributes describing the
  conditions they were produced under, and `lookup(float[], CacheFilter)` scopes a
  search to the conditions the caller accepts.

  Filtering runs inside the search rather than over the nearest result. The nearest
  entry overall is frequently not the nearest *usable* one — a verbatim repeat of the
  prompt at the wrong temperature sits closer than a paraphrase at the right one — so
  testing a top-1 result after the fact reports a miss where a usable entry exists.

- `SemanticCache.lookupTopK(float[], int)` exposing the same ranking directly.

- `SemanticCache.supportsAttributes()` reporting whether an implementation stores
  attributes. An implementation that does not rejects a non-empty attribute map from
  `put` rather than dropping it, because a filtered lookup over entries with missing
  attributes serves exactly the answers the filter was added to prevent. The framework
  decorators require attribute support and check it at construction.

### Fixed

- **A Spring AI chat prompt carrying options never hit the semantic cache.** The
  decorator derived its options signature from `ChatOptions.toString()`, and
  `DefaultChatOptions` inherits the identity `toString()`, so two separately built but
  identical option sets produced different signatures and every such request missed.
  The signature is now built from the option values.

### Changed

- `SemanticCache.Hit` and `SemanticCache.Entry` gained an `attributes` component.
  Both keep their previous constructors, which default to no attributes.

## [0.1.5] - 2026-07-31

### Added

- MFCQI quality watermarks enforced in CI.

### Changed

- **Register-tiled prefill kernels for Q4_K, Q5_K and Q6_K.** Prefill now tiles across
  four queries at a time, reusing each dequantized weight block across the tile instead
  of re-reading it per query.
- Simplified MMR candidate selection in `vectors-hybrid`.

### Fixed

- Spring AI 1.0 embedding options are accepted again.

## [0.1.4] - 2026-07-29

### Fixed

- **Spring Boot starter now wires the `VectorStore` regardless of auto-configuration
  order.** The auto-config resolved the Spring AI `EmbeddingModel` through
  bean-presence conditions (`@ConditionalOnBean` / `@ConditionalOnMissingBean`),
  which are evaluated while our auto-configuration is processed — before a Spring
  AI provider auto-configuration (OpenAI, etc.) had registered the model. In a
  real app this left "no VectorStore bean" and a spurious "java-vectors.dimension
  must be set" error even though an `EmbeddingModel` was present. The model is now
  resolved through an `ObjectProvider` at bean-instantiation time and the plain vs.
  Spring-AI collection beans are separated on a classpath condition, so wiring and
  dimension inference no longer depend on auto-configuration ordering. Verified
  against a real Spring Boot 4.1.0 / Spring AI 2.0.0 application.

## [0.1.3] - 2026-07-29

### Changed

- **Spring AI `JavaVectorsVectorStore` now embeds documents in batches.** `add()`
  routes the whole document list through the embedding model's batching API
  (`embed(List, EmbeddingOptions, BatchingStrategy)`) instead of one call per
  document, so ingesting N chunks costs a handful of token-limited provider
  round-trips rather than N. This also composes with the batch de-duplication in
  `CachingEmbeddingModel` and honors the model's token limit.

### Added

- `JavaVectorsVectorStore.Builder.batchingStrategy(...)` to override the batching
  strategy (defaults to `TokenCountBatchingStrategy`). The Spring Boot starter
  reuses the application's `BatchingStrategy` bean when one is present.

## [0.1.2] - 2026-07-29

### Added

- Spring Boot starter zero-config path: `java-vectors.metric` now defaults to
  `COSINE`, and the collection `dimension` is inferred from the Spring AI
  `EmbeddingModel` when unset — adding the starter with an `EmbeddingModel` bean
  is enough to get an indexed `VectorStore`. A missing dimension with no
  `EmbeddingModel` now fails at startup with an actionable message.
- `java-vectors.commit-after-add` starter property to control whether the
  auto-configured `JavaVectorsVectorStore` commits after each `add(...)`.

### Fixed

- **WAL recovery no longer bricks on a torn trailing frame.** A crash mid-append
  could leave a truncated final frame that made the segmented write-ahead log
  un-reopenable; recovery now treats an incomplete trailing frame as end-of-log
  while still surfacing a CRC mismatch on a *complete* frame as corruption.
- **Query cache is invalidated on auto-commit and compaction**, not only on the
  explicit `commit()`. Collections configured with both `autoCommitThreshold`
  and `cacheSize` no longer return stale results that omit newly added documents.
- **Query-cache keys now include the score cutoff and field projection.** Two
  otherwise-identical searches differing only in `minScore`, `includeText`, or
  `includeMetadata` no longer collide on one cache entry.
- **Spring AI embedding cache no longer aliases cached arrays.** The batched
  cache-miss path now returns a clone, so a caller mutating a returned embedding
  cannot corrupt the cached value.
- `SearchRequest` now rejects a non-positive `searchListSize` and non-positive
  `overQueryFactor`/`filterExpansion` instead of passing them through silently.

### Changed

- Product-quantizer training logs a warning when the training set has fewer
  vectors than the requested cluster count (a silent recall-collapse footgun).
- Documentation: the Spring AI guide now leads with the Spring Boot starter as
  the quick start; clarified IVF `nprobe` clamping and `VectorUtil.cosine`
  zero-norm (`NaN`) behavior.

## [0.1.1] - 2026-07-27

### Added

- `vectors-storage-s3`, an explicit opt-in artifact for the AWS SDK-backed
  `S3StorageBackend`.
- `vectors-db-arrow`, an explicit opt-in artifact for Arrow IPC import and
  export.
- The complete VCR family as Maven Central artifacts: `vectors-vcr-core`,
  `vectors-vcr-semantic-db`, `vectors-vcr-serde-avaje`,
  `vectors-vcr-serde-jackson`, `vectors-vcr-junit5`, `vectors-vcr-testng`,
  `vectors-vcr-spring-ai`, and `vectors-vcr-langchain4j`.
- A release gate that permits only Vectors modules and SLF4J in the
  `com.integrallis:vectors` runtime graph and caps the complete graph at 2 MiB.

### Fixed

- Removed unconditional AWS, Netty, Apache HTTP, Arrow, Jackson, and
  FlatBuffers transitives from the `vectors` facade. Its runtime graph is now
  9 JARs totaling 922,356 bytes, down from 63 JARs and 19,074,004 bytes.
- Release-mode notebook verification now executes all six notebooks, including
  the VCR record/replay harness, from the staged Maven artifacts.
- Empty `VECTORS_NOTEBOOK_REPOSITORY` values no longer fail source-mode
  notebook startup with an invalid URI.

## [0.1.0] - 2026-07-26

### Added

- `com.integrallis:vectors` — a single umbrella dependency that re-exports `vectors-db` (core,
  storage, quantization, and the HNSW/Vamana/IVF index backends), so applications can depend on just
  `vectors` instead of `vectors-db`.
- `Documents` — a fluent, `List<Document>` batch builder (`Documents.of("a", vec, "hello").add("b",
  vec2)`) that collapses the verbose `List.of(Document.of(...), Document.of(...))` form and drops
  straight into `VectorCollection.addAll(...)`.
- Fluent `VectorCollection.add(String id, float[] vector)` / `add(id, vector, text)` overloads that
  return the collection, so inserts chain: `collection.add("a", e1, "hello").add("b", e2).commit()`.
  Added as `default` interface methods delegating to `add(Document)` — additive and backward-compatible
  across every implementor.
- MFCQI-styled documentation site: the Antora docs get the `integrallis/mfcqi-java` look and feel
  (Space Grotesk / Inter / JetBrains Mono, monochrome palette) with a dark/light theme switch, and a
  hand-crafted marketing landing page fronts the docs on GitHub Pages (`/` landing, `/docs` Antora).
- Maven Central staging and JReleaser release automation based on the proven
  `integrallis/mfcqi-java` pipeline.
- Explicit 0.1.x publication allowlist, strict staged-artifact validation,
  CycloneDX SBOM validation, dependency locks, and an enforced 80% instruction
  coverage gate for every published module.
- Regression coverage for scalar kernels, fused similarity, core value types,
  HNSW compaction/merge, and every LangChain4j cache-store mutation overload.
- A claims-controlled JVM community launch brief and release-day demonstration
  contract.
- COSINE search performance: by default vectors are stored verbatim (a retrieved
  vector equals the original input) and scored with a fused cosine kernel. Opt into
  `VectorCollectionBuilder.normalizeCosineVectors(true)` to unit-normalize vectors at
  ingest and score them via dot product (cosine of unit vectors equals their dot
  product), collapsing the hot kernel from three reductions plus a sqrt/divide to a
  single fused dot product for a ~1-6% QPS edge on the HNSW cosine path — at the cost
  of returning normalized (not verbatim) vectors on retrieval.
- Zero-copy `MemorySegment` scoring on the persistent/mmap search path, a 4x-unrolled
  `MemorySegment` cosine kernel (parity with the `float[]` kernel), and HNSW searcher
  allocation hygiene (batched greedy descent, per-searcher reuse of scorer scratch).
- HNSW search hot-path: batch-scoring argument validation now builds its failure messages
  lazily instead of eagerly constructing `"matrix[" + i + "]"` on every row of every batch
  (which ran on the success path — ~18% of search time in a JFR profile), for a measured
  1.2-1.4x QPS speedup with recall and results bit-identical.
- HNSW search: the per-searcher visited set is now a version-stamped `int[]` tag array with an
  O(1) generation-bump reset, replacing a `java.util.BitSet` whose per-query `clear()` zeroed
  all `graph.size()` bits every search (an O(N) cost that scales with corpus size). Mirrors
  hnswlib's `visited_list_pool`; recall/results bit-identical.
- Zero-copy `MemorySegment` scoring on the **Vamana** disk/mmap search path (parity with the
  existing HNSW segment path): scores directly off the stored vector's segment slice instead of
  copying each candidate mmap→`float[]`. Adds `supportsSegments()`/`vectorSegment()` to the Vamana
  `RandomAccessVectors` interface.
- `SemanticCache.Hit` now exposes the matched entry's `key`, so callers can tell *which* cached
  entry answered a near-duplicate lookup, not just its payload.
- A configurable per-file size cap on `DirectorySource` (`maxFileBytes`, default 64 MiB — matching
  TurboPuffer's max-document limit) that fails fast on an oversized file instead of OOMing the heap.
- `PartialResultException` (carrying the partial total plus the unreachable-node set), thrown by the
  now fault-tolerant, timeout-bounded distributed `size()`/`physicalSize()`.
- Object-storage manifest primitives (`StorageManifest` + `ManifestStore`): a versioned, CAS-published
  pointer (monotonic `generation`, content hash, shard→generation map) advanced via the object-storage
  conditional-put — the object-storage-native commit-point pattern used by Iceberg/Delta/Lance/
  TurboPuffer, with an optimistic read→rebase→CAS commit loop.
- The object-storage `DistributedVectorCollection` now publishes a **durable,
  CAS-protected generation manifest** on `commit()` (and resolves it on `open()`): the committed
  generation — previously in-memory only — is now discoverable by remote/replica readers and monotonic
  across concurrent writers, with an optional gossip announce bridge (`setGenerationAnnouncer`) into
  `announceVersion`. The WAL remains the authority for local crash recovery; the manifest is the
  discoverable, race-safe object-storage pointer.
- `DistributedVectorCollection` now writes cluster payloads under **generation-scoped keys**
  (`gen-<N>/cluster-<id>`)
  and the manifest records a per-cluster generation map. A commit rewrites only the clusters it
  dirtied — advancing just those to the new generation (no write amplification) — and the manifest
  CAS is the atomic commit point that switches the live per-cluster generation set. A crash after the
  new-generation objects are written but before the manifest CAS therefore leaves the prior
  generation's objects intact and merely orphans the unreferenced new ones (content-addressed-payload
  commit, as in Iceberg/Delta/Lance); `open()` resolves each cluster's payload key from the manifest.

### Fixed

- Removed the optional FSL-licensed GPU module from `vectors-db`'s transitive
  runtime dependency graph.
- Corrected CI paths for the standalone repository layout.
- Corrected the `vectors-cluster` license inventory.
- Removed stale Sigstore dependencies and regenerated every module lockfile
  without swallowing resolution failures.
- Aligned SLF4J on 2.0.17 so uncached SpotBugs analysis resolves logging
  classes instead of silently reporting an incomplete auxiliary classpath.
- Replaced native page-size discovery during class initialization with a
  portable logical format alignment.
- Corrected stale API documentation and made Javadoc errors fail the build.
- Stabilized the persistent-reader concurrency regression under the full suite.
- Changed the VCR end-to-end demo to strict playback, migrated its cassettes to
  the current framed local-storage format, and proved default tests do not
  rewrite tracked source fixtures.
- **Ingest durability/correctness** (module audit): retry no longer duplicates a partially-staged
  batch (`DistributedVectorSink.addAll` is idempotent); the persisted resume cursor is now loaded on
  start, so a restart resumes instead of re-ingesting from offset 0; `R2KeyCursor` advances its
  in-memory offset only *after* the durable write succeeds; `JsonlSource` closes its reader on early
  abort (FD leak) and the ingest producer closes the source iterator in a `finally`; `DirectorySource`
  walks the tree once (memoized) instead of once per `estimatedSize()`/`iterator()` call.
- **Distributed/cluster availability & consistency**: `size()`/`physicalSize()` are now
  timeout-bounded and fault-tolerant (parallel fan-out, partial-with-signal on node failure) instead
  of a hang-prone sequential loop; BuoyIndex version gossip applies a monotonic max-wins guard so a
  stale/reordered announce can no longer clobber a newer index or trigger a stale reload.
- **Search-quality guards**: hybrid fusion rejects NaN scores at the source (`ScoredId`), preventing
  top-k poisoning; IVF COSINE search guards a zero stored/query norm (no NaN into the heap, no crash
  on a zero query); `SemanticRouter` rejects duplicate route names instead of silently overwriting
  exemplars.
- **Optimizer**: `GridSampler` log-scale `IntRange` enumerates distinct grid points (no duplicate
  trials / over-reported `total()`); the router/cache threshold studies now fold accuracy and
  measured latency/cost through the configured `ObjectiveWeights` instead of hardcoding the objective
  to accuracy, and `CacheThresholdStudy` scores the correct matched key against the expected label
  rather than "any hit".

### Changed

- Rewrote release-facing documentation around the implemented single-process
  CPU scope and removed unsupported performance, scale, distributed, and GPU
  claims.
- `GossipClusterMembership.announceVersion(String)` → `announceVersion(long generation, String hash)`
  to carry the monotonic generation the version guard compares on.
- The router/cache threshold optimizer studies take an `ObjectiveWeights`; the prior constructors
  delegate with a recall-only default, preserving the previous accuracy-only behaviour.
- `ClusterVectorCollection.commit()`'s javadoc now documents that it is **not** cross-shard atomic (a
  mid-fan-out failure can leave shards on different generations) — reconciling the overridden
  `VectorCollection.commit()` "atomically installs a new generation" contract.
