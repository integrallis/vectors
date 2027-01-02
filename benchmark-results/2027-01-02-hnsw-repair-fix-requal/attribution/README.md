# Attribution of the five cells still material in Run 1 (#282)

This is the PROTOCOL.md attribution step. It ran one JFR fork per arm (A = 3dd5b659, then B = 16dd240d) on a dedicated ccx33, with the frozen harness and `-XX:StartFlightRecording=settings=profile`. The box record is box 2 in `../vps-log.md`; the box was deleted in the pull command and the re-audit was empty. Timings from these profiled forks are not used for any verdict.

## Files

- `raw/out/`: probe output of the profiled forks.
- `raw/jfr.sha256`: recording hashes. The `.jfr` files are not committed (`*.jfr` is an ARTIFACT). They are kept in the operator's local `audit-artifacts/vectors-282-requal-jfr/` archive (not public), verified against `raw/jfr.sha256`. pid 3055 is arm01 = A and pid 3894 is arm02 = B, identified from `java.class.path`.
- `Attribute.java`: #282's script, with one addition. An optional third argument charges the leaf samples that match it to their first caller outside `NeighborArray`, `NodeQueue` and vectors-core.
  - `armNN.attribution.txt` is the output of `java Attribute.java <jfr> 8`.
  - `armNN.callers-squareDistance.txt` is the output of `java Attribute.java <jfr> 6 squareDistance`.
  - 2 stray samples were dropped from the arm01 recording and 3 from the arm02 recording, and no stacks were truncated.
- `diagnostic/`: `SelProbe.java` and its output, `selector-calls.txt`. These are laptop call counts of the diversity selector in both arms, not times.

## Findings (sample counts from the files above; one fork per arm)

The tied cells are small: 54 to 176 samples per cell. That is enough to say where the time goes, but not to rank minor entries.

- **tied-4096, deterministic (1.876x).** The pool's total samples do not rise (A 176, B 171). The `main`-thread samples rise from 1 to 21, in `attachRemaining` and `adoptOrLink` (12 each, inclusive), plus `link`, `pruneKeeping` and `withRoom`. Each batch ends with a serial attach of the batch's records that no neighbour kept, and on identical vectors that is most of the batch. The pool threads wait during it. The cost is serial wall time, not extra CPU.
- **tied-4096, lock-based (1.295x).** Samples rise from 54 to 80. 12 of them are on `main`: the end-of-build `repair` (4 in `intactInNeighbour`), with `link`, `pruneKeeping`, `score` and `withRoom` in its no-progress branch. On tied data most orphans need a new edge, not just a new parent. The rest of the increase is in the pool's prune and selector work, inside `HnswReachabilityTree.prune`, which wraps the same selector.
- **tied-4096, sequential (1.758x).** Samples rise from 54 to 91. Distance samples under `HnswGraphBuilder.searchLayer` go from 1 to 16 (`armNN.callers-squareDistance.txt`). B's insertion searches walk a graph that is connected. A's searches walk a graph in which 4061 of 4096 records are unreachable from the entry, so they touch almost nothing. The remaining B samples are in the tree's `prune` (48 inclusive, wrapping the selector), `repair` (7) and `withRoom` (3). Most of this cell's cost is therefore the search work of a graph that can be searched. It is not repair overhead.
- **tied-4096, merge (3.733x; 10.2 ms against 2.7 ms).** There are 6 samples. 3 are in `HnswReachabilityTree.of` → `derive`, through `adoptOrLink`, `attachedOutNeighbour` and `link`. The merger reconnects the 2826 records that A's merge leaves unreachable, and the #295 worklist does not touch this path.
- **clustered-20000, deterministic (1.108x).** Samples rise from 1332 to 1482 (+150). 22 of the extra samples are on `main`, in `repair` / `intactInNeighbour`. The rest of the increase is in the pool's selector work: distance samples under `selectDiverseWithScratch` go from 512 to 577. The selector's call count is the same in both arms (679,967 against 680,528, `diagnostic/selector-calls.txt`), so this is not more prunes. The remaining +65 is not attributed; with one fork per arm it is within what run-to-run variation could produce.

## Fix proposals (not implemented or measured; for review)

1. **Deterministic batches: remove the serial attach from the critical path (tied deterministic).**
   - Today `attachRemaining` runs once per batch on the calling thread, in passes over the detached records, like the old repair loop.
   - Proposal part 1: compute each detached record's read-only `attachedOutNeighbour` in parallel over the pool.
   - Proposal part 2: apply adoptions serially in ordinal order, and re-check only the records whose answer can have changed (the #295 worklist pattern).
   - This keeps the result deterministic and thread-count independent. It must give bit-identical graphs, or it needs new digests and a reason.
2. **Lock-based end-of-build repair (tied lock-based).**
   - The check count is already linear (#295). What remains is `link` + `pruneKeeping` for orphans that need a new edge.
   - A cheaper backlink test would help little here.
   - The lever would be running the repair, or its read-only first test, in parallel. That is #282 attribution direction 3.
3. **Tied sequential and tied merge: no repair-overhead fix is indicated.**
   - The sequential cost is mostly insertion search over a connected graph.
   - The merge cost is `derive` reconnecting records that A leaves unreachable.
   - On these cells, A's time is the time of a graph that cannot be searched from its entry point.
   - Under the frozen rule the cells remain material. Accepting or reframing that is an owner decision, not something to do after the fact.
   - Any `derive` change must wait for the #294 persisted-tree work, which rewrites `derive` / `of`.
4. **Clustered deterministic (at the threshold).** The serial `repair` part would shrink with proposal 2's parallel read-only first test. The pool-side difference needs a second fork before anyone acts on it.
