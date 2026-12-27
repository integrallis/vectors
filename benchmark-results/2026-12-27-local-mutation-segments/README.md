# Shipped mutation payload qualification (#232)

The registered 96-commit FLAT workload writes **94.793%–95.549% fewer local payload
bytes** than released 0.1.50 on this hard-link-capable filesystem, including every
consolidation. Full and incremental shipping produce the same local counts.

| Initial records | Baseline bytes | Candidate bytes | Reduction |
| --- | ---: | ---: | ---: |
| 128 | 26,825,988 | 1,396,932 | 94.793% |
| 512 | 85,218,564 | 3,793,092 | 95.549% |

These are application payload bytes identified by file identity, including manifests,
descriptors, ordinal maps, tombstones and graphs. They exclude filesystem metadata and
physical device traffic. A filesystem without hard links uses verified copying; the
reduction claim does not apply there. No latency, throughput or provider-cost claim is made.
The host also ran a separate full build during final qualification, so test elapsed times
are especially unsuitable as performance observations.

The cap of 32 parts, workload, sizes and thresholds were frozen in `PROTOCOL.md` at
5fae07e7 before implementation. Baseline production code is released
3b7dc09e9ace9a50097f61d2aae64c7a2578f012 (0.1.50); only the instrumentation was added.
The final structural qualification used d1102c8b, whose production code is identical
to 18d481b3. `candidate-receipt.json` records the complete source identity, command, host,
JDK and raw-file hashes. Its 171 test executions passed with zero failures, errors or skips:
68 mutation/publication/recovery cases and103 mandatory scalar transport cases.

## Transport and retrieval

Full snapshot shipping still uploads the full logical payload. Its local write savings
must not be described as remote bandwidth savings. The existing incremental mode reuses
content-addressed remote chunks. `summary.json` retains all 12 remote byte/PUT observations,
including append, replacement and deletion at 1,024/4,096 records. For example, at 4,096
records append uploads 20,001 bytes in incremental mode versus 6,498,977 in full mode.
These are backend-observed payload counts, not provider bills or wire-level measurements.

The published-fixture gate uses the unchanged dataset pins, 4096-record initial corpus,
64 queries/top10, mutation sequence and two transport arms from
`../2026-12-19-incremental-shipping/PUBLISHED-PROTOCOL.md`. The run on frozen
d0805d8d109ecf83c2e1cd449212b0c0652be9bb passed exact transported files, documents and
ranked IDs across both datasets and all four states. All 15,360 scalar ranking/score rows
equal the previously committed baseline. Later production changes only add explicit
version 5 migration, which this fresh-format experiment does not exercise.

Default SIMD retained exact ranked IDs but one follower score row differed from its
producer (GloVe initial state, query 26), consistent with open #237. Both raw rankings are
retained; scalar score identity must not be generalized to default SIMD.

## Reproduce and inspect

Recompute the retained summary without running a benchmark:

```sh
python3 benchmark-results/2026-12-27-local-mutation-segments/summarize.py
```

The script verifies every 96-step sum, the 75% reduction threshold, all candidate test
outcomes, complete scalar ranking parity and default-SIMD ranked-ID parity. It preserves
the low-bit score difference as an observation. Baseline raw XML intentionally has failing
reduction assertions; those failures establish the original behavior.

The candidate command is in `candidate-receipt.json`. To reproduce the baseline, use
5fae07e7 (protocol and first regression on unmodified 0.1.50) and copy
`MutationGenerationAmortizedTest.java` from d1102c8b into that checkout. Run the two mutation
test classes; expect 16 single-mutation and 4 amortized reduction assertions to fail while
producer/follower parity holds. No baseline implementation changes are needed.

For published fixtures, run the existing `published.init.gradle`/`shippingParity` harness
with `-Pshipping.forceScalar=true`, then separately with `-Pshipping.recordScoreDrift=true`.
Use the frozen dataset paths/hashes and retain all output. This record's compressed TSVs
and environment receipts are the observations, not a re-scored or selected subset.

## Retained failures and limits

`raw/early-candidate-*` came from the uncommitted implementation before final corrections;
they are historical observations, not evidence assigned a later commit identity. Four
recovery cases exposed pre-existing compaction-notification failure #253. Eight baseline
publication cases separately reproduced that defect and normalization loss #254. The final
candidate includes 20 publication invariants and 28 recovery cases. They also cover delayed
shipping/pruning, missing/corrupt parts, failed-open retries, explicit content hashes,
padded vectors, the 32-part consolidation boundary and a cold follower becoming a writer.

`raw/migration-red.xml.gz` records the version 5 migration regression found during release
review. Explicit migration now preserves its recipe, normalization and payloads. Local
test-harness setup failures and Antora's worktree rejection are retained in the workspace
audit directory; neither is counted as a successful full build. Full build, recall,
compliance, PR portability CI and released-chain integration remain separate gates.

HNSW graph construction is not claimed deterministic across independent builds (#231).
Quantized, IVF and Vamana mutation writers are outside this payload optimization. Logical
deletion does not physically erase shared payload rows; explicit compaction creates fresh
contiguous files, and retained snapshots still own their older bytes. Closing #232 and
Memory #339 requires the qualified release chain and downstream acceptance.
