# Immutable chunk candidate (registered before candidate observations)

The first candidate changes remote transport only. Local generation construction stays unchanged.
Use immutable SHA-256-addressed chunks, maximum 16 KiB, with a complete ordered file recipe per
generation. Split metadata/id-map headers, offset tables and heaps into separate ranges before
chunking, so a growing offset table does not shift unchanged heap chunks. Other files use fixed
boundaries. SHA-256 uses the JDK implementation for content addressing; no custom security primitive.

The original binary manifest and its CRC/length checks remain authoritative for reconstructed
files. A versioned remote CURRENT starts with a negative sentinel (legacy readers reject that
generation number) and names/checksums the complete recipe. Every referenced chunk and the recipe
must be present before publication. There are no chains of predecessor deltas. Legacy shipping
remains the default; incremental shipping requires explicit opt-in and an empty remote prefix.
New readers also read the legacy layout. Do not silently migrate or downgrade an existing prefix.

Single publisher per prefix; backend listing must be strongly consistent. Retain a configurable
number of complete recipes (minimum two), then remove chunks unreferenced by all retained recipes.
Publish first, remove retired recipes before their chunks. A follower delayed beyond retention may
fail its pull and retry the latest pointer; it must retain its previous local CURRENT on failure.
Already materialized/mapped snapshots are independent of remote retention. Failed unpublished
uploads are reclaimed by a later successful publication. Restart must discover existing chunks.

Apply the frozen PROTOCOL.md sizes/mutations/ranking oracle and 90% reduction gate, recording PUT
counts (including recipe and pointer), payload bytes and unchanged local generation footprints.
Also exercise cold and warm followers, missing/corrupt chunks, upload/pointer failure then retry,
publisher restart, bounded retention, delayed upload/pruning and legacy-format reads/rejection.
Do not infer latency or published-data retrieval quality from this structural test. Published
fixture parity and downstream release/integration remain required for issue closure.
