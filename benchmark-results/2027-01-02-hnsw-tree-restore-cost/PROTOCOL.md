# #294: restoring the reachability tree with one sequential edge pass (protocol, frozen before data)

**Question.** The #294 attribution (`../2027-01-02-hnsw-tree-persistence-cost/attribution/`) put
97.5% of the open cost that `graph-tree.bin` added in the structural check, mostly the per-record
`NeighborArray.contains` scan. Does replacing that scan with one pass over the layer-0 lists in
node order make reopen faster, without making anything else slower?

**Arms.**
- **A:** e89cecc8 (head of #299, the persisted tree with the per-record scan).
- **B:** the commit that freezes this protocol on `perf/294-restore-sequential-check` (the single
  pass; recorded in `host.txt`).

The harness is the #294 persistence-cost harness, copied unchanged: `AppendCostProbe.java`,
`run-arms.sh`, `summarize.py`, `cost.init.gradle`. It uses equal-length arm directories, one fresh
JVM per arm per fork in ABBA order, 5 forks per arm, and the fork JVM flags
`-Xms4g -Xmx4g -XX:+AlwaysPreTouch -XX:+UseG1GC`. Its collections, datasets (gaussian-65536,
glove-65536), measured sequence (reopen, copying append, in-place append for b ∈ {1, 32, 1024}),
repetitions (1 warm-up and 5 measured per cell and fork) and 14 cells are as in that harness's
PROTOCOL.md.

**Primary cell.** reopen, on both datasets.
- **Improvement:** median(B)/median(A) < 0.95, **and** either P(B fork slower than A fork) <= 0.10
  or every B fork is faster than every A fork.
- Otherwise the change is not an improvement, and is reported as such.

**Guard cells.** All 12 append cells. Any cell that is material by the #282 rule (median B/A > 1.10
and P >= 0.90, or every B fork slower) is reported as a regression. The result is not reframed, and
cells are not added or dropped after the data.

**Observable check.** Every measured B and A row must show `graph-tree.bin` present, since both
arms persist the tree. The `summarize.py` footer prints it.

**Host.** The dedicated Hetzner ccx33 slot, following the full VPS routine in `vps-log.md`. No
laptop numbers are reported.

**Outputs.** `raw/<run>/{A,B}-fork<n>/observations.tsv`, plus `runtime.txt`, `host.txt` and the
console logs. `python3 summarize.py raw/<run>` prints the table.
