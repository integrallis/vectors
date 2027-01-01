# Local HNSW reachability repair (#224): protocol

Written before any data for this candidate. Baseline production source: `3dd5b659` (origin/main
when the branch was cut). The candidate is the branch head that adds `HnswReachabilityTree`.
The rejected full-traversal candidate and its evidence stay on
`experiment/224-reachability-rejected` (13ce3262); this record reuses its six tied-vector
regressions, its 30-cell recall design and its append-probe design.

## Hypothesis

A parent-edge tree kept during insertion keeps every record reachable. It protects one incoming
layer-0 edge per record from pruning, re-roots on entry changes, and is derived once for a graph
that has none. It adds no per-append work proportional to the graph, and recall@10 is no worse than
the baseline on the 30 frozen comparisons.

## Correctness (tests, not this harness)

- `HnswReachabilityTest`: the six tied-vector cases from the rejected branch (build, copying append
  and in-place append at 1 and 4 workers), the same six under `deterministic(true)`, and the
  sequential builder. Also entry promotion for both modes, appends onto a loaded graph holding a
  disconnected cycle and an orphan (copying and in-place), and 5 repeats of the original #224
  distinct-vector append at 4 workers.
- `HnswReachabilityTreeTest`: tree unit cases.
- Every test must fail or error on the baseline, except cases the baseline passes by chance (the
  distinct-vector repeats), which are reported as such. Each repair component is then disabled
  one at a time, and at least one test must fail for each mutation.

## Retrieval and structure (`Qualification.java`)

Inputs are the cached ANN-Benchmarks files with the same hashes as the rejected record:
GloVe-100-angular `544af1d5…a953c4` (cosine) and Fashion-MNIST-784-euclidean `7f24e512…6a07`
(Euclidean). Use the first 4,096 training vectors and the first 64 test queries, with M=16,
efConstruction=100, efSearch=100 and top 10. Ground truth is an exact scan of the truncated corpus.
Appends start from 3,072 rows. Each arm builds its own base graph with its own builder.

Cells: 2 datasets × {build, copying append, in-place append} × 5 trials = 30. Trial t uses seed
7+t. In-place append copies the base graph into a 4,096-capacity graph without a tree, so the
candidate takes the loaded-graph derivation path there. Three arms per cell:

1. **paired**: lock-based builder, 1 worker. One worker makes the schedule the same in both
   builds, so the two graphs differ only by the repair. **This is the gating arm: the 30
   comparisons.**
2. **deterministic**: `deterministic(true)`, 4 workers. Also exactly paired. Gated the same way.
3. **concurrent**: lock-based builder, 4 workers. The schedule differs between builds, so these
   pairs are not matched. Reported as a diagnostic, with no per-cell gate.

Record for every arm, cell and builder: unreachable records (layer 0, from the entry), unreachable
across layers, zero-indegree count, maximum out-degree, health, the tree's added-edge count
(candidate only), the symmetric difference of the two layer-0 edge sets (paired arms), recall hits
out of 640, and every ranked result.

**Pass (per gated arm):**

- the candidate has zero unreachable records and a healthy graph with out-degree ≤ 32 in all 30
  cells;
- no cell loses more than 0.005 recall@10 (3 hits of 640), which is the rejected record's rule;
- summed over the 30 cells, the candidate has at least as many hits as the baseline.

Otherwise the candidate is rejected. Every failure is kept. The run stops after 30 minutes or on
any input-hash mismatch.

## Append cost (`AppendProbe.java`): local diagnostic only

This laptop is a shared workstation (i7-9750H), so its timings cannot qualify or approve
anything. They can only reject, using the rejected record's rule. The final append-cost
qualification needs the dedicated host, under the host protocol in the record README.

Inputs: GloVe as above, base sizes 8,192 and 65,536, appends of 1, 32 and 1,024 rows, cosine, M=16,
efConstruction=100, seed 7, 4 workers, 2 GiB heap, default Vector API, two fresh JVMs. Each JVM
builds one base graph per size with the candidate builder, outside timing. It is fully reachable
and carries a tree. Every timed append starts from an exact copy of that graph with capacity for
the new rows. Lock tables and the executor are allocated outside timing and reused, as on the
persistent writer's path (`VectorCollectionImpl`). Arms:

- **A**: baseline builder, appendInPlace, on a copy without a tree.
- **B (warm)**: candidate, appendInPlace, on a copy that carries the base graph's tree. This is the
  persistent writer: its graph object keeps its tree across commits.
- **C (cold)**: candidate, appendInPlace, on a copy without a tree. This is the first append after
  a graph is read back, and it includes the one-time derivation.

Order per cycle: A B C C B A. One warmup cycle, then three recorded cycles per cell. Only
`appendInPlace` is timed. Reachability is checked outside timing, and a structural failure in B or
C stops the probe. The probe also stops at 15 minutes per JVM or on an input mismatch. No row is
dropped.

**Diagnostic rejection (the same rule as the rejected record):** if B's median is at least 2× A's
in the same cell in both JVMs, the candidate is rejected and the design goes back for rework. C is
reported beside B but is not gated: it is a one-time cost per graph object, and production reads
a graph back through the copying `append`, which is already O(N). Passing this rule does not
qualify the candidate.

## Not tested here

- Isolated-host timing (see the README's host protocol).
- Full-dataset recall, other M/efConstruction values, or datasets beyond these two.
- `HnswGraphMerger.merge` output. It is a fresh graph with no tree, so a later append derives one,
  but a merged graph that is only searched is not repaired.
- Deterministic builds across JVMs (#231) and SIMD rounding (#237).

## Amendment v2 (registered after v1 was rejected, before any v2 data)

v1 (afd9fe49) failed the retrieval gate; its raw data is under `raw/v1/`, reproduced by
`python3 summarize.py v1`. Reachability held in every cell, but keeping parent edges through every
prune changed about 7,000 layer-0 edges per GloVe graph. It lost 15 hits of 19,200 in the paired
arm (14 cells lower, none higher), and one deterministic cell lost 4 hits.

v2 changes the mechanism, not the gates. Pruning is left exactly as Algorithm 4 makes it. A prune
that drops a parent edge records the orphaned record. After each insertion pass (each batch in
deterministic mode, each insert in the sequential builder), every orphan is re-parented to an
out-neighbour that already has an edge back to it and whose ancestor chain is intact and avoids
the orphan. An edge is re-added (at the old parent, or the first node below it with room) only
when no such neighbour exists. Adoption, entry re-rooting and loaded-graph derivation are
unchanged.

v2 runs the same harness, arms, inputs, gates and stop rules into `raw/v2/`
(`python3 summarize.py v2`). The append probe runs on v2 only, into `raw/v2/append-laptop/`. If v2
fails a gate, it is reported as failed. No further variant will be measured under this record.

## Note after review of #279 (appended; no earlier text or data changed)

- **Correction.** The v2 amendment above says v1's deterministic arm had "one deterministic cell
  [that] lost 4 hits". The full v1 result (`python3 summarize.py v1`) is 19,112 → 19,075 hits with
  15 of 30 cells lower and none higher. The worst cell was −4, which is the one that failed the
  per-cell rule.
- **Scope added: `HnswGraphMerger.merge`.** Compaction serves its output, and the review measured
  it stranding records after deletions. v2 now ends `merge` with `HnswReachabilityTree.of(...)`:
  one traversal of the merged graph, plus a parent edge for each record it misses. Correctness is
  tested in `HnswReachabilityTest`; this record adds no recall claim for merged graphs.
- **Merge-cost diagnostic (laptop only, cannot qualify).** `MergeProbe.java` uses the first 20,000
  Fashion-MNIST-784 training rows (Euclidean, M=16, efConstruction=100, seed 7, 4 workers) and
  builds one graph with the v2 builder. For deletion fractions 10%, 30% and 50% (deleted rows
  chosen by `SplittableRandom(11)`), it times `merge` with the baseline merger (3dd5b659, renamed)
  as A and the v2 merger as B. Order is ABBA, with one warmup cycle and three measured cycles, in
  two fresh JVMs. It also records unreachable records for both arms. No rejection rule is attached;
  the ratio is reported as a diagnostic.
