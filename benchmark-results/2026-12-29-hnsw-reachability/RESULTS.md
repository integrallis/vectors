# Reachability candidate: correctness and retrieval only

Production candidate and frozen paired harness: `ecc38e540d6ac09abb80f637acc2bf4d413f5ee6`.
Baseline: `6f6b296139797a0086fcab0f347cf65c24adfe43`.

The six 128-identical-vector regressions failed on baseline: only 10–12 records
were reachable. Candidate HNSW checks pass all 167 cases, including these six,
disconnected cycles, bounded-degree bridges and borrowed vector buffers.

All 30 frozen same-graph comparisons passed on the cached published datasets.
GloVe baseline graphs had 1–5 unreachable records; Fashion-MNIST had 5–8.
All became fully reachable. Recall@10 was unchanged in every pair: GloVe
631 or 632 hits out of 640, Fashion-MNIST 640 out of 640. These are first-4096-row
corpus results against exact truncated-corpus truth, not full-dataset recall.
Added edges equalled bridge count, removed edges never exceeded it, and each
bridge required two vector reads. No quality or structural failures were dropped.

Raw paired observations and all 38,400 ranking rows are under `paired-results/`.
`published-audit.json` hashes the original outputs, including all 60 graph snapshots.
Graph snapshots (48 MiB) remain in the workspace evidence directory
`audit-artifacts/issues-2026-12-27/vectors-224/published-paired/`; they are not committed.
`published-invocation.json` records source, invocation and platform. Parallel
construction is not deterministic: a rerun must satisfy the registered gates,
not reproduce an independently scheduled graph byte for byte.

## Decision

**Do not ship yet.** The candidate performs a graph traversal on every append.
Construction and append overhead have not been qualified on an isolated host.
The separately frozen APPEND-PROBE.md is a local rejection diagnostic only.
The live Hetzner/Vultr inventory found no servers; no resource was provisioned.
This record does not resolve deterministic builds (#231) or SIMD rounding (#237).
