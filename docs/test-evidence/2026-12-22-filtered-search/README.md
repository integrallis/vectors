# Downstream filtered-search regression (#230)

The original Memory reproduction uses default **FLAT**, with invalidation replacing a
record. Its 20,000 logical documents occupy 38,000 physical ordinals after 18,000
replacements. Closed records crowd the query direction. This differs from the issue's
initial attribution to ACORN: the reproduced failure below is on FLAT.

`FilteredSearchCompletenessTest` preserves that workload upstream, with Random(7),
32-dimensional cosine vectors and k=18,011. The independent comparison collection
contains only the 20,000 current documents, without replacement tombstones. A narrow
metadata filter matches 2,000 documents; the broad filter matches all 20,000. The test
requires the exact top-k ID set, descending scores, and score agreement within the
existing cosine tolerance of 1e-6 (`WriterGraphLifecycleTest`).

| Production version | Mode | Narrow: expected / observed | Broad: expected / observed |
|---|---|---|---|
| 0.1.36, `ff61aca57e68b41a398703612fa64df17590af7a` | in memory | 2,000 / 0 (FAIL) | not reached after narrow assertion |
| 0.1.36, same source | persistent | 2,000 / 0 (FAIL) | not reached after narrow assertion |
| released 0.1.47, `52835208ce20ead5e6028fe09355370c2ee16494` | in memory | 2,000 / 2,000 | 18,011 / 18,011 |
| released 0.1.47, same source | persistent | 2,000 / 2,000 | 18,011 / 18,011 |
| 0.1.48 candidate, production source `6208c1d2274d38cd2f308b1755c5928255a1dcb8` | in memory | 2,000 / 2,000 | 18,011 / 18,011 |
| 0.1.48 candidate, same source | persistent | 2,000 / 2,000 | 18,011 / 18,011 |

The candidate adds this test and release metadata to the named production source.
Its separate fresh-HNSW cases also pass the reported 38,000-document shape, with
2,000 and 20,000 matching documents and k=18,011, in memory and persistently. Those
are completeness checks, not a claim of exact HNSW ranking for an approximate subset.

The original test's first draft required identical ID order across physically different
indexes. It found matching sets but different tie ordering. A subsequent exact-score
comparison found float-rounding differences (for example 0.7270193 vs 0.72701937).
The final contract preserves exact membership and checks numerical agreement using
the repository's existing cosine tolerance. The historical release still fails with
zero results, so the corrected numerical comparison cannot hide the underfill defect.

This establishes that the reproduced search failure was already corrected in **0.1.47**
by the tombstone refill work (#239). The new 0.1.48 production change is deletion-only
payload reuse (#244); no new search algorithm is claimed. The regression is included
in the normal test suite and the ARM64, x86-128 and x86-scalar CI jobs.

Raw JUnit outcomes: [0.1.36 control](control-0.1.36.xml),
[released 0.1.47](released-0.1.47.xml), [0.1.48 candidate](candidate-0.1.48.xml).
Local account paths are scrubbed when present. Tests ran on macOS x86-64 with
Temurin 25.0.3+9-LTS; no timing or hardware-performance claim is made.

Run the replacement workload on the named historical source after copying the test:

```sh
./gradlew :vectors-db:test \
  --tests '*FilteredSearchCompletenessTest.replacedClosedRecordsDoNotConsumeFilteredResultSlots' \
  --max-workers=2 --console=plain
```

Run the full candidate coverage and documentation gate:

```sh
./gradlew :vectors-db:test --tests '*FilteredSearchCompletenessTest' \
  verifyDocumentation --max-workers=2 --console=plain
```
