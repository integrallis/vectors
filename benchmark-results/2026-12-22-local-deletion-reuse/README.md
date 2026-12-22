# Deletion-only persistent generation reuse (#232)

Unquantized FLAT and HNSW deletion-only commits now reuse durable vector, ID,
metadata and graph files. Manifest and tombstone payloads are freshly written.
No format changes or shipping-contract relaxation are involved. Unsupported hard
links fall back to a bounded, fsynced copy. Recovered vector tails are copied only
to the manifest extent; predecessor files are never truncated by this path.

The frozen scope and structural accounting are in [PROTOCOL.md](PROTOCOL.md).
The eight baseline cases failed the reuse assertion on main
`52835208ce20ead5e6028fe09355370c2ee16494`; see `baseline-red.xml` and log.
Candidate cases all write **224 bytes of new file payload** for the registered
one-record deletion, against baseline totals of 202,678–883,206 bytes (128/512
records, FLAT/HNSW, legacy/incremental shipping). HNSW full builds are unseeded
(#231), so graph file sizes vary slightly between independent builds. The gate
checks file identity within each run, not equality of independent graph builds.

These are newly materialized file payload bytes, not filesystem block traffic,
commit latency, network latency or provider cost. The tombstone payload can grow
with the highest deleted ordinal. Copy-fallback filesystems receive no byte-
reduction claim. Appends, replacements and quantized commits retain their prior
construction paths. Compaction still creates fresh files without deleted rows.
**The remaining local append/replacement work is tracked in #232 and Memory #339.**

## Qualification

Full local command passed:

```sh
./gradlew spotlessCheck build :vectors-bench:recallGate complianceCheck -x :docs:build --max-workers=2 --console=plain
```

`full-test-counts.json` records 5,058 default test executions (56 skips), 99
functional-fork coverage executions (4 skips), one recall gate and 39 scalar
shipping executions. All have zero failures/errors. The new 16 public deletion
cases and six source/fallback cases pass with no skips. Quantized-only sealing,
normalization flags on reopen, and index reconfiguration are covered too.

An audit caught an eligibility error before submission: a quantized-only store
reopened with ordinary defaults entered the fast path, and normalized stores
could lose the persisted normalization flag. Both failures are retained in
`eligibility-red-*` and fixed. The first full build was interrupted after that
finding; it is not qualification evidence. The complete command above passed
only after the fixes. No warning, test or gate was disabled.

Coverage includes each delayed generation restored independently, lease-aware
pruning, cumulative/all-record deletion, subsequent replacement/append, reopen,
compaction, missing/invalid source lengths with publication failure and retry,
copy fallback on a ZIP filesystem, and abandoned append tails. The new public
cases are part of the mandatory scalar shipping gate; CI also runs both new
classes in the ARM64, x86-128 and x86-scalar portability jobs.

Raw new-test reports and focused logs are retained here. Exact-head PR CI remains
the merge gate; this local record is not a claim that remote CI has already run.
