# Local deletion payload reuse — frozen before implementation

Baseline: Vectors `52835208ce20ead5e6028fe09355370c2ee16494`.
Scope: persistent, unquantized FLAT and HNSW, deletion-only commits. Appends,
replacements, compaction, quantized indexes and latency are outside this claim.

Use the public producer/shipper/follower API. Populate 128 and 512 deterministic
256-dimensional documents, commit, delete one document, commit again. Exercise
legacy and incremental shipping. Record total generation file lengths and the
sum of lengths of successor files that do not share the predecessor's file
identity. Require reuse of vectors, IDs, metadata and (for HNSW) graph payloads;
only manifest and tombstone payloads should be newly written on a filesystem
supporting hard links. This is a structural payload-write metric, **not** block
I/O, filesystem metadata traffic, wall time or provider cost.

Correctness gates: exact producer/follower file bytes and document values,
ranked IDs, existing mandatory scalar score-bit gate, reopen, cumulative and
all-record deletions, append and replacement after deletion, compaction, local
retention, delayed shipping across later producer commits. Retained predecessor
bytes must remain unchanged with subscribers. A source with a trailing vector
tail must produce exactly the manifest prefix. A filesystem without hard links
must copy and fsync payloads correctly; it gets no payload-reduction claim.

Capture the regression failure on the baseline before implementation. Preserve
baseline and candidate outputs, run affected suites followed by the repository's
full build/recall/compliance gates, then require green PR CI. Do not close #232
or Memory #339 on this bounded improvement: append/replacement local rewriting
remains outstanding.
