# #282: HNSW full-build and merge cost with the reachability repair (protocol, frozen before data)

**Question.** Does the #224/#279 reachability repair make full builds or merges materially slower on
a dedicated host? The only evidence so far is two laptop diagnostics, each a single run with the
candidate timed first:
- lock-based build, tied-4096: 776 ms with the repair vs 36 ms without;
- deterministic build, GloVe-60k: 18.3 s vs 13.3 s.
Neither is qualified.

**Arms.**
- **A:** 3dd5b659, the parent of #279, without the repair.
- **B:** 0baad974 (origin/main at freeze), with the repair.

Both arms compile the same `BuildCostProbe.java` against their own classes. It uses only API that
both share. `run-arms.sh` builds each arm in an equal-length worktree directory (`arm01`,
`arm02`), which removes the classpath-length bias found in #237 round 8. It then runs one fresh JVM
per arm per fork, in ABBA order across pairs of forks. 5 forks per arm. Fork JVM: `-Xms6g -Xmx6g
-XX:+AlwaysPreTouch -XX:+UseG1GC`.

**Cells.** 4 datasets × 4 builders = 16 cells, with M=16, efConstruction=100, seed 7 and 4 worker
threads for the parallel builders.

Datasets:
- tied-4096: 4,096 identical 64-d vectors, L2.
- clustered-20000: 16 Gaussian clusters, sigma 0.01, 64-d, L2, seeded.
- fashion-20000: the first 20,000 Fashion-MNIST train rows, L2 (SHA-256 7f24e512…).
- glove-60000: the first 60,000 GloVe-100 train rows, cosine (SHA-256 544af1d5…).

Builders:
- `HnswGraphBuilder` (sequential).
- `ConcurrentHnswGraphBuilder` (lock-based).
- `ConcurrentHnswGraphBuilder.deterministic(true)`.
- `HnswGraphMerger.merge`, on a lock-based graph of the same rows with 30% deleted (seeded). The
  merge input is built once per dataset and not timed.

Per cell per fork: 1 warm-up and 3 measured builds. The cell's fork value is the median of the 3.
Unreachable-from-entry counts and graph hashes are recorded, but not for the lock-based builder,
whose graph depends on scheduling.

**Decision rule (per cell, over 5 fork values per arm).**
- **Material cost:** median(B)/median(A) > 1.10, **and** either P(B fork slower than A fork) ≥ 0.90 or
  every B fork is slower than every A fork.
- **Faster:** P ≤ 0.10, or every B fork is faster than every A fork.
- **Otherwise:** no material cost.

If any cell is material, the next step is attribution, before any fix is proposed. That means a JFR
execution profile of the candidate on that cell (same host, one extra fork), which reports where the
added time goes. One example would be repair-chain walks on deep trees.

**Host.** The dedicated Hetzner ccx33 slot, following the full VPS routine in `vps-log.md`.
Laptop runs exist only as a harness smoke test (`-Dcost282.smoke=true`, sizes divided by 20) and
are never reported.

**Outputs.** `raw/<run>/{A,B}-fork<n>/observations.tsv`, plus `runtime.txt`, `host.txt` and
the console logs. `python3 summarize.py raw/<run>` prints the table.
