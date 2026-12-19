# Shipped-generation baseline and durability checks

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
reduce uploaded bytes. Incremental transfer, retention and the published-fixture comparison
remain outstanding; #232 and Memory #339 must remain open.

An initial test-oracle mistake compared record equality containing vector arrays, hence compared
array identities across independently loaded documents. It was corrected before the retained
baseline run: document values are checked field by field and ranking scores by their exact bits.

Reproduce the byte workload and durability checks:

```sh
./gradlew :vectors-db:test --tests '*IncrementalShippingContractTest' --max-workers=2 --console=plain
```

The current implementation should pass the durability tests. To reproduce the retained failures
and original byte observations, run that command at the frozen baseline commit above.
