# Attribution of the material cells (#282)

This is the PROTOCOL.md attribution step. It ran one extra fork per arm (A = 3dd5b659, then B = 0baad974) on a second Hetzner ccx33, with the same probe and harness as the qualifying run, plus `-XX:StartFlightRecording=settings=profile`. The box record is box 2 in `../vps-log.md`; the box was deleted in the pull command and the re-audit was empty. The timings in `raw/out/` come from a JFR-instrumented fork and are not used for the verdict; `../results.md` holds the verdict.

## Files

- `raw/out/`: the probe output of the profiled forks.
- `raw/jfr.sha256`: hashes of the two recordings. The `.jfr` files are not committed, because `scripts/check_tracked_ignored.py` forbids `*.jfr` in the tree. Local archive (not public, on the operator's machine only): `/Users/briansam-bodden/Code/java-ai/projects/audit-artifacts/vectors-282-jfr/`; the copies there were verified against `raw/jfr.sha256` on 2027-01-01.
  - `hotspot-pid-3005-…jfr` is arm01 = A. `hotspot-pid-3751-…jfr` is arm02 = B. The arm was identified from `java.class.path` in `jdk.InitialSystemProperty`.
- `Attribute.java`: `java Attribute.java <recording> 6` produces `A-arm01.attribution.txt` and `B-arm02.attribution.txt`. It classifies each `jdk.ExecutionSample` by builder frame and assigns it to the probe's fixed cell order (merge input, sequential, lockBased, deterministic, merge, per dataset). A change of cell must be confirmed by 3 consecutive samples; 2 stray samples per recording were dropped, and no stacks were truncated. For each cell it prints the inclusive `HnswReachabilityTree` methods, the same restricted to the `main` thread, and the leaf methods.

## Where the added time goes

All figures below are read from the two `.attribution.txt` files.

- **The cost is the serial `HnswReachabilityTree.repair` on the calling thread, and inside it `intactInNeighbour`.** The pool threads' profile is unchanged.
  - `prune` is inclusive in about 65–70% of samples in every B cell. It is not the new cost: it wraps the same `NeighborSelector.selectDiverseWithScratch` diversity selection that A runs directly. The leaf-method tables of A and B agree to within a few percent in the realistic cells.
- **tied-4096, lockBased (28.6x):** 1073 of 1161 B samples (92.4%) are in `repair`, all of them on `main`, and 947 (81.6%) have `NeighborArray.contains` as the leaf. The lock-based builder calls `repair` once, after the whole build (`ConcurrentHnswGraphBuilder.java:250`), over every orphan the build recorded. On identical vectors nearly every prune orphans a record. The repair loop then iterates to a fixed point: each pass rescans every unresolved orphan's out-list, and for each candidate checks `contains` on the candidate's own list. The cost therefore grows with passes × orphans × degree², and on this data it dominates.
- **glove-60000, deterministic (1.296x):** 555 B samples on `main` against 15 in A. Of them, 535 are in `repair` and 523 in `intactInNeighbour`. The batched path runs `repair` once per batch (`ConcurrentHnswGraphBuilder.java:690`), on the calling thread, while the 4 pool threads wait. That is only 5% of B's CPU samples, but it is serial wall time. The lock-based builder on the same data has 13 such samples (1.008x).
- **clustered-20000, lockBased and deterministic (1.13x):** the same pattern. There are 43 and 35 B samples on `main`, almost all in `repair` / `intactInNeighbour`, against 1 and 10 in A.
- **tied-4096, sequential (1.77x) and deterministic (1.61x):** these are small cells (72 and 178 B samples). In sequential the extra samples are spread over `prune`, `repair`, `link` and `pruneKeeping`. In deterministic they are mostly in `attachRemaining` / `adoptOrLink` on `main`. There are too few samples to rank these further.
- **tied-4096, merge (2.73x):** 3 B samples. This cell is not attributable from this recording (the build takes about 6 ms).

Sample counts approximate CPU time and are not converted to milliseconds. The claim is where the added time goes, not how much of it each method costs.

## Fix directions (proposals only, not implemented or measured)

1. Make `intactInNeighbour`'s backlink test cheaper than a linear `contains` on each candidate's list. For example, test once per (orphan, candidate) pair and cache the result across fixed-point passes, because a list changes only when the no-progress branch adds an edge through `link`, and only the lists that edge touches need a fresh test.
2. Replace the fixed-point rescan with a worklist. When an orphan is re-parented, only orphans that list it as an out-neighbour need to be re-tested. Processing in ordinal order keeps the result deterministic and thread-count independent. It must give the same parents as today, or the golden digests change.
3. For the batched and lock-based paths, run the read-only first test in parallel and resolve serially in ordinal order. This only helps once 1 and 2 have made the serial part small.

Whichever fix is chosen, it must keep the 0-unreachable result in every cell and be re-qualified with this harness on the ccx33.
