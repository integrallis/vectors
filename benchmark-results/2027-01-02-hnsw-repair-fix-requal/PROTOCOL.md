# Re-qualification of the repair-cost fix (#282)

This protocol is written and committed before any data. The harness is #282's frozen harness, copied byte for byte: `BuildCostProbe.java`, `cost.init.gradle`, `run-arms.sh` and `summarize.py`. Their SHA-256 sums are in `harness.sha256`, taken from `benchmark-results/2027-01-01-hnsw-build-merge-cost/` at 03043945. Cells, sizes, parameters (M=16, efC=100, 4 threads, 1 warm-up and 3 measured builds), JVM options, ABBA order and equal-length arm directories are all unchanged.

## Arms

- **Run 1, the verdict:** A = 3dd5b659, the pre-#279 baseline of the #282 record. B = the candidate, the commit that freezes this protocol (the worklist repair of 9ea8f532, with this directory). 5 forks per arm.
- **Run 2, the record:** A = 0baad974, the current main that #282 measured. B = the same candidate. 5 forks per arm. This run shows what the fix recovers against main. It does not decide materiality.

Both runs execute on one dedicated Hetzner ccx33, Run 1 first, under the full VPS routine (`vps-log.md`).

## Decision rule (unchanged from #282)

A cell is material when the median of the per-fork medians gives B/A > 1.10, and either P(B slower) ≥ 0.90 or every B fork is slower than every A fork. The outcome of Run 1 is reported as measured, cell by cell:
- no material cell: the repair cost is non-material on this harness;
- otherwise: the remaining material cells, each followed by an attribution (a JFR fork on the same host type) before any further fix is proposed.

B must also leave 0 unreachable nodes in every cell. A non-zero count is a correctness failure, whatever the timing.

## Diagnostic evidence before the run (laptop, not timing)

`diagnostic/` holds the parent-check counts of one build per cell. They come from `CheckCountProbe.java`, a copy of the probe that prints `HnswReachabilityTree.repairChecks()` / `repairOrphans()`. The two inputs were main with the counters patched in, and the fix. These counts are deterministic work counts, not times. Laptop wall times from a 1-fork run under a load average of 47 were discarded, except as a smoke test of the pipeline.
