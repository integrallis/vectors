# Immutable mutation payloads

Persistent unquantized FLAT and HNSW collections with generation subscribers store an
append or replacement as a new immutable vector/metadata part. A generation contains
hard links to its predecessor parts, its new part, and its own descriptors, ID map,
tombstones and graph. Every directory is self-contained; removing an ancestor does not
remove payloads that a retained generation still owns. Unsupported hard links fall back
to copying the exact declared extent and fsyncing it.

The manifest format is version 6. Flag bit 1 identifies vector and metadata segment
descriptors. Both descriptors have a fixed header and at most 32 entries containing row
count, byte length and CRC32. Filenames are generated from the part ordinal, never read
as paths from a descriptor. The enclosing manifest checksums the descriptors. Recovery
and both replication formats validate each referenced part, including its exact extent,
before accepting a generation. Vector rows retain their physical ordinals; tombstones
remain separate. An older manifest format is not silently accepted as version 6.
The existing explicit `migrateOlderFormats(true)` option or `ManifestMigration.migrate`
upgrades contiguous version 4/5 generations. Version 5 recipe hashes and normalization
flags are preserved, payload files are untouched, and the original manifest is backed up.
Producers and followers must use readers supporting version 6 before exchanging new
generations; migration of local files does not upgrade an older remote reader.

The 33rd part is avoided by writing a consolidated contiguous generation. That full copy
is included in the registered 96-commit byte workload. Explicit compaction also produces
a contiguous generation and removes tombstoned payload rows. It uses the same publication
and subscriber-lease path as an ordinary commit. Retained generations continue to expose
their earlier immutable bytes. Logical deletion alone is not physical erasure.

Mapped vector access spans the immutable parts without copying the vector matrix. A
single-base-address scoring optimization applies only to contiguous mappings; segment
scoring remains available per vector. Metadata parts use the existing document encoding,
including explicit content hashes. Both payload kinds retain the owning generation's
arena lifetime. Ordinary non-shipped contiguous collections retain their existing path;
a reopened segmented collection can continue writing immutable parts without a subscriber.
Quantized, IVF and Vamana mutations keep their existing rebuild behavior.

Full shipping publishes all generation files. Incremental shipping embeds the bounded
segment descriptors in its recipe, validates their manifest checksums, and uploads the
referenced parts through its content-addressed chunks. A cold follower requires no parent
generation. CURRENT remains publish-last, with the existing publication fencing, retry and
retention contracts. No support for arbitrary concurrent publishers is introduced.

The benchmark protocol is in
`benchmark-results/2026-12-27-local-mutation-segments/PROTOCOL.md`. Its observations measure
application payload bytes on a filesystem supporting hard links. They do not measure
physical disk traffic, network latency, provider charges or retrieval quality. ID-map and
HNSW graph rewrites, descriptor overhead and periodic consolidation are all counted.
