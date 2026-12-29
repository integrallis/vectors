# HNSW reachability qualification (#224)

Registered before execution or implementation. Baseline production source is
`6f6b296139797a0086fcab0f347cf65c24adfe43`.

## Correctness

Reachability means a directed traversal from the final entry point visits every
layer-0 node. An outgoing edge or nonzero incoming degree alone is insufficient.
Check full build, copying append and in-place append with 1 and 4 workers. A
128-row identical-vector fixture (dimension 8, M=4, efConstruction=32, seed 7)
tests pruning under ties deterministically; copying/in-place append start with
64 rows. Seeded distinct-vector fixtures additionally exercise ordinary inserts.
All returned graphs must respect 2*M at layer 0, contain valid distinct neighbor
IDs and no self loops, and retain existing node levels. A connected graph must
remain unchanged by any proposed repair. Tests must cover disconnected cycles,
full neighbor lists and borrowed vector buffers, not only zero-indegree leaves.

## Retrieval and work

Use the existing cached ANN-Benchmarks inputs, with the unchanged source hashes:
GloVe-100-angular `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4`;
Fashion-MNIST-784-euclidean `7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07`.
No download or provider provisioning is part of this phase. Use the first 4096
training vectors and first 64 queries, cosine/Euclidean respectively, M=16,
efConstruction=100, efSearch=100, top 10, seed 7. Ground truth is an exact scan
of the truncated corpus, not the dataset's full-corpus neighbor table.

For each dataset and each build/copy-append/in-place-append path (append begins
with 3072 rows), retain five independently constructed baseline graphs at four
workers. Compare retrieval on each exact same graph before and after the repair;
do not compare two independently scheduled builds as if their only difference
were the repair. Record entry reachability, zero-indegree count, changed edges,
vector-read count, complete ranked results and recall@10 for every arm/trial.
Reject if any node remains unreachable, any graph invariant breaks, or recall@10
falls by more than 0.005 absolute in any paired cell. Keep all failed outcomes.

The local phase qualifies structural work and retrieval only. Record elapsed
times as diagnostics, not performance claims, because this workstation is shared.
Reject an unbounded or repeated whole-graph traversal per orphan. Before choosing
the shipping implementation, assess construction/append overhead separately on
an isolated host with a frozen ABBA protocol, resource inventory and explicit
cost/deletion limits. Do not borrow a previous experiment's spend authorization.

Freeze the harness before execution, retain exact source/input/command/runtime
identities, and stop the local qualification after 30 minutes or any input-hash
mismatch. This experiment does not establish deterministic parallel graph builds
(#231) or bit-identical SIMD scoring (#237).
