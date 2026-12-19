# Remote generation write amplification (#232; Memory #339)

Registered before observations. This experiment measures bytes, not latency, using a real
persistent FLAT collection, the shipped asynchronous subscriber, a counting heap transport,
and a real follower. No provider, model, or timing qualification is required.

Baseline: upstream main 475f3634d4f9ff6f133ca3103b258b2f929aa35e, with only the observation tests
and this protocol added. Freeze their commit before running. Preserve raw JUnit output and
machine-readable SHIPPING_BYTES rows for N=1,024 and 4,096, dimension 256, seed
232000 + 31 * recordId + revision. Each record has the test-declared text and no extra metadata.
After initial publication, commit one append, one replacement, and one deletion, in that order.
For each operation record uploaded payload bytes, PUT count, and total file length in the new
local generation. The last quantity is a generation footprint, not measured filesystem I/O.

Correctness gate: after every publication, follower IDs, vectors, text, metadata, and five
top-10 query results equal the producer. An incomplete or corrupt download must leave the
follower CURRENT and served snapshot intact, and a subsequent complete pull must recover.
A delayed upload must retain its immutable source generation across producer commits and
pruning, then release it for reclamation. Fault tests are expected to expose pre-existing
failures; preserve them rather than hiding them with retries.

Candidate goal: reduce remote bytes per single-document mutation by at least 90% against
the same-size baseline, for each operation, without loosening the correctness gates. Record
PUT count alongside bytes; increased object count is a tradeoff, not a free improvement.
Keep legacy transport readable. Bound retained immutable remote payloads and never publish
CURRENT until all referenced bytes exist and validate. No mutable hard-link upload shortcut.

This deterministic structural workload is not published-data retrieval qualification. Before
claiming the full #232 acceptance criteria, compare the candidate and full-generation path on
two pinned published fixtures, retain exact rankings, and test retries, cold followers, delayed
shipping, snapshot reads and retention. Local full-generation writes remain a separate measured
quantity. Any latency claim requires a separate dedicated-host protocol.
