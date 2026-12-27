# Immutable local mutation payloads — protocol frozen before implementation

Baseline: Vectors 3b7dc09e9ace9a50097f61d2aae64c7a2578f012 (released 0.1.50).
Scope: persistent unquantized FLAT/HNSW producer collections with full or incremental
shipping, append and replacement. Preserve finalized generation files byte for byte;
shared writable append tails are not the proposed format.

Structural gate: seed 128 and 512 deterministic 256-dimensional documents using the
existing #232 fixture. Commit one append or replacement. Count bytes in successor
files that do not share file identity with any predecessor payload. Require fewer
than half the baseline generation bytes written on a hard-link-capable filesystem.
Count manifests, ordinal maps, graphs and tombstones too. This is application payload
writing, not physical block I/O, filesystem metadata traffic, latency or provider cost.

Use bounded immutable vector/metadata segments, retain ordinal order and checksummed
self-contained generation directories. Bound segment fan-out and test automatic
consolidation, including its full-copy cost. Record the total payload bytes across
96 single-document commits at both sizes; require at least 75% reduction versus
full rewriting for FLAT. Do not hide consolidation events or tune the cap after data.
Initial cap: 32 segments. HNSW graph and id-map rewrites remain counted.

Correctness: every transported file byte, document, ordered top-k result, scalar
score bit, retained snapshot, delayed shipment, reopen, deletion, compaction and
recovery must agree. Missing/corrupt segment files must refuse publication. Exercise
both transport formats, full snapshots without ancestors, pruning while shipping is
queued, retries and new commits after restore. Unsupported hard links must fall back
to correct copies; no write-reduction claim applies to that fallback.

Published-fixture gate: use the previously frozen GloVe/Fashion-MNIST pins, workload
and query subsets from 2026-12-19-incremental-shipping/PUBLISHED-PROTOCOL.md. Preserve
all observations, including regressions. No new timing claim; dedicated-host latency
requires its own frozen protocol and existing-budget verification.

Capture failing baseline tests before implementation. Run affected tests, full
build/recall/compliance gates and independent PR CI. Closure of Vectors #232 and
Memory #339 additionally requires released-chain integration and acceptance audit.
