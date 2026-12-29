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

**Rejected for shipping.** The candidate performs a graph traversal on every append.
The predeclared APPEND-PROBE.md rejection gate triggered in both fresh JVMs:

| Existing records | Append size | Candidate/baseline median, fork 1 | Fork 2 |
|---|---:|---:|---:|
| 65,536 | 1 | 8.73 | 8.10 |
| 65,536 | 32 | 2.16 | 2.11 |

These are shared-workstation diagnostics, not isolated-host or portable performance
claims. All six size/batch cells, including those that did not trigger rejection,
are retained under `append-results/`; run `python3 summarize-append.py` to regenerate
the summary. No observation was excluded. The baseline and candidate each start
from an exact clone of the same connected graph within each fork. Lock tables and
workers are reused, as on the persistent writer's in-place path.

The full `check javadoc` validation passed after fixing an unrelated unresolved
LangChain4j demo link: 5,516 cases, zero failures/errors, 61 skips (eight aarch64-only,
52 external-storage, one R2 demo). All 1,159 DB, 167 HNSW and 103 scalar-shipping
cases ran without skips. The first documentation failure is retained in workspace
evidence; `full-check.json` records the resumed result. Green correctness checks
are insufficient to approve the measured append regression.

Next design work must avoid a whole-graph traversal on every warm append while
preserving reachability of carried nodes when backlinks are pruned. Checking only
new nodes is insufficient: pruning can isolate old components. A maintained
connectivity structure also needs explicit entry-point changes and loaded-graph
initialization contracts. Any replacement needs new frozen correctness, recall
and isolated construction/append qualification.
The live Hetzner/Vultr inventory found no servers; no resource was provisioned.
This record does not resolve deterministic builds (#231) or SIMD rounding (#237).
