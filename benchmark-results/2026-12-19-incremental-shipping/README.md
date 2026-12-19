# Shipped-generation baseline, durability checks and chunk candidate

The frozen baseline confirms the remote-write amplification in #232 (Memory #339). A single
record change still uploads the complete generation. The source is `699c9641` (production code
from `475f3634`, observation tests and protocol only). No timing or published-data retrieval
quality claim is made.

| Initial records | Operation | Remote payload bytes | PUTs | New local generation bytes |
|---:|---|---:|---:|---:|
| 1,024 | append | 1,623,585 | 5 | 1,623,577 |
| 1,024 | replace | 1,625,257 | 6 | 1,625,249 |
| 1,024 | delete | 1,625,257 | 6 | 1,625,249 |
| 4,096 | append | 6,498,849 | 5 | 6,498,841 |
| 4,096 | replace | 6,500,716 | 6 | 6,500,708 |
| 4,096 | delete | 6,500,716 | 6 | 6,500,708 |

`baseline/tests.xml` retains the raw observations and failing durability assertions;
`baseline/bytes.json` contains the six extracted `SHIPPING_BYTES` rows. `baseline/environment.json`
identifies the source, command and runtime. The workload and candidate gate are in `PROTOCOL.md`.
The local column measures generation file lengths, not filesystem write traffic. The transport
counts payload bytes, not HTTP headers, retries, provider billing or compression.

Both baseline byte-count cases pass exact document-value and ranked-ID/score parity between
the producer and follower after each mutation. Three separate assertions fail on the baseline:
pruning deletes a generation still needed by a delayed uploader, and missing/corrupt metadata
downloads do not fail before publishing the follower pointer.

The first implementation change addresses those durability failures: uploads hold a generation
lease, and pulls stage, checksum and atomically publish complete generations. It does **not**
reduce uploaded bytes. The incremental candidate below adds transfer reuse and retention;
published-fixture comparison, complete qualification and downstream integration remain outstanding.
#232 and Memory #339 must remain open.

An initial test-oracle mistake compared record equality containing vector arrays, hence compared
array identities across independently loaded documents. It was corrected before the retained
baseline run: document values are checked field by field and ranking scores by their exact bits.

Reproduce the byte workload and durability checks:

```sh
./gradlew :vectors-db:test --tests '*IncrementalShippingContractTest' --max-workers=2 --console=plain
```

The current implementation should pass the durability tests. To reproduce the retained failures
and original byte observations, run that command at the frozen baseline commit above.

## First immutable-chunk candidate

`CANDIDATE.md` was frozen at `892246f1`, before candidate observations. Source `f6d89de2`
passed all 22 focused tests and the six registered byte-reduction gates. Its contemporaneous
legacy control exactly reproduced every original baseline byte/PUT count and local file footprint.

| Initial records | Operation | Candidate bytes | Reduction | PUTs (baseline → candidate) |
|---:|---|---:|---:|---:|
| 1,024 | append | 38,251 | 97.644% | 5 → 9 |
| 1,024 | replace | 39,987 | 97.540% | 6 → 10 |
| 1,024 | delete | 4,274 | 99.737% | 6 → 3 |
| 4,096 | append | 25,463 | 99.608% | 5 → 9 |
| 4,096 | replace | 27,394 | 99.579% | 6 → 10 |
| 4,096 | delete | 15,230 | 99.766% | 6 → 3 |

Raw JUnit observations, extracted rows, command/runtime and the failed static-analysis report are
in `candidate-initial/`. The overall first build failed on two nullable filename warnings, despite
all tests passing; those warnings were fixed subsequently. Static analysis and Javadoc then passed.
Do not interpret the retained first run as a green full build.

Regenerate the table independently with:

```sh
python3 benchmark-results/2026-12-19-incremental-shipping/summarize.py
```

The candidate reuses immutable 16 KiB chunks. Metadata and ID headers/tables/heaps have separate
boundaries; favorable tail alignment explains why the larger append can upload fewer bytes.
Recipes are complete, rather than predecessor chains. Tests cover warm and cold follower parity,
missing/corrupt chunks and retries, failed pointer publication, publisher restart, bounded retention,
mapped snapshots after remote pruning, and explicit rejection of format migration/downgrade.

Tradeoffs: append/replacement PUT counts increase; each commit still reads/hashes its local files,
lists remote chunks and reads retained recipes for cleanup. Local generation writes are unchanged.
These counts exclude GET/LIST traffic, HTTP overhead, CPU time and provider charges. No latency,
cost, scalability, published-data retrieval quality or physical-erasure claim follows from them.
The current 16 MiB recipe limit is enforced with an error before pointer publication.

Additional graph/quantized qualification exposed a pre-existing producer failure: after delete +
upsert, quantization encoded only live rows while the generation manifest retained physical rows.
That fails before transport runs and is fixed separately by #235 (issue #234). With that fix
integrated at `355938b0`, all 27 combined transport/mutation tests pass, including FLAT, HNSW,
VAMANA, SQ4, SQ8 and tombstones; formatting, SpotBugs and Javadoc also pass. The candidate remains
under qualification pending published fixtures and the broader release checks.
