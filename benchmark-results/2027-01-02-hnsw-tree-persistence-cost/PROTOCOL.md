# #294: cost of persisting the HNSW reachability tree (protocol, frozen before data)

**Question.** Does writing `graph-tree.bin` at every HNSW commit, and reading it back at open, make
appends or reopen materially slower than on main? Main derives the tree by traversal on the first
append after a reopen, and persists nothing.

**Arms.**
- **A:** 865348d2 (origin/main at freeze).
- **B:** the #294 persistence branch at the commit that freezes this protocol (`HEAD` of
  `feat/294-persist-reachability-tree` when this file was committed; recorded in `host.txt`).

Both arms compile the same `AppendCostProbe.java` against their own classes, using only the public
`VectorCollection` API that both share. `run-arms.sh` builds each arm in an equal-length worktree
directory (`arm01`, `arm02`), then runs one fresh JVM per arm per fork, in ABBA order across pairs
of forks. 5 forks per arm. Fork JVM: `-Xms4g -Xmx4g -XX:+AlwaysPreTouch -XX:+UseG1GC`.

**Collections.** Persistent HNSW, M=16, efConstruction=100, seed 7, `hnswBuildThreads(4)`,
`autoCommitThreshold(Integer.MAX_VALUE)`. Two datasets:
- gaussian-65536: 65,536 + 2,048 seeded Gaussian 64-d rows, L2.
- glove-65536: the first 67,584 GloVe-100 train rows, cosine (SHA-256 544af1d5…, the file #282 used).

Per fork and dataset, a template collection holding the first 65,536 rows in one commit is built
once and not timed.

**Measured sequence.** For each append size b ∈ {1, 32, 1024}, 1 warm-up and 5 measured repetitions.
Each repetition first copies the template directory to a fresh directory (not timed), then:
1. **reopen:** `VectorCollection.builder()…build()` on the copy. B reads and checks
   `graph-tree.bin` here; A does not.
2. **copying append:** add b new rows, then `commit()`. This is the first append after a reopen, so
   the graph read from disk is copied. A derives the tree here; B installs the persisted one.
3. **in-place append:** add b further new rows, then `commit()`. The writer now owns the graph, with
   headroom, so it is extended in place. B also encodes and writes `graph-tree.bin`.
4. close.

Each phase is timed with `System.nanoTime()` around exactly that call sequence. The fork value of a
cell is the median of its 5 measured repetitions. A reopen cell pools the three b values, giving 15
measured reopens per fork.

Recorded per repetition: phase, b, nanos, whether the newest generation holds `graph-tree.bin`, and
that file's size. The last two are the observable check that B's persistence ran and A's did not.

**Cells.** 2 datasets × (reopen + 3 b × 2 append modes) = 14 cells.

**Decision rule (per cell, over 5 fork values per arm)**, the same as #282:
- **Material cost:** median(B)/median(A) > 1.10, **and** either P(B fork slower than A fork) ≥ 0.90 or
  every B fork is slower than every A fork.
- **Faster:** P ≤ 0.10, or every B fork is faster than every A fork.
- **Otherwise:** no material cost.

A material cell is reported as a cost, with attribution (a JFR fork on the same host type) before
any fix is proposed. It is not hidden by changing cells or sizes after the data.

**Host.** The dedicated Hetzner ccx33 slot, following the full VPS routine in `vps-log.md`. Laptop
runs exist only as a harness smoke test (`-Dcost294.smoke=true`, sizes divided by 16) and are never
reported.

**Outputs.** `raw/<run>/{A,B}-fork<n>/observations.tsv`, plus `runtime.txt`, `host.txt` and the
console logs. `python3 summarize.py raw/<run>` prints the table.
