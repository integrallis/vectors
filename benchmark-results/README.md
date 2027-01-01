# Experiment index

Recent records are indexed here. Older experiments remain in their existing dated directories.

| Date | Record | Scope |
|---|---|---|
| 2026-12-31 | [HNSW local reachability repair](2026-12-31-hnsw-local-reachability/README.md) | #224: every record reachable on all 90 gated graphs; recall identical on the 30 paired cells; v1 rejected for recall; warm append cost qualified on a ccx33 (B/A 1.00–1.05 at 65,536 records) |
| 2026-12-31 | [Deterministic parallel HNSW](2026-12-31-deterministic-parallel-hnsw/README.md) | Same graph at 1/4/8 threads; not proposed as default: +14.6% build time on Fashion-MNIST, recall@10 up to 0.0041 below the lock-based minimum on GloVe (ccx33) |
| 2026-12-30 | [HNSW build seed](2026-12-30-hnsw-build-seed/README.md) | Seeded sequential builds reproducible across JVMs; parallel not; sequential costs 3.8-7.4x on a loaded laptop |
| 2026-12-19 | [Generation shipping](2026-12-19-incremental-shipping/README.md) | Remote byte-count baseline and reproduced replication durability failures; no latency claim |
