# Attribution of the material reopen cell (#294)

This is the PROTOCOL.md attribution step. It ran one extra fork per arm (A = 865348d2, then B =
106893d4) on a second Hetzner ccx33, with the same probe and harness as the qualifying run, plus
`-XX:StartFlightRecording=settings=profile,jdk.ExecutionSample#period=1ms`. The box record is box 2
in `../vps-log.md`. The box was deleted in the pull command, and the re-audit was empty. The timings
in `raw/out/` come from JFR-instrumented forks and are not used for the verdict; `../results.md`
holds the verdict.

## Files

- `raw/out/`, `raw/run.console`: the probe output of the profiled forks.
- `raw/jfr.sha256`: hashes of the two recordings. The `.jfr` files are not committed, because
  `scripts/check_tracked_ignored.py` forbids `*.jfr`. Local archive, on the operator's machine only:
  `/Users/briansam-bodden/Code/java-ai/projects/audit-artifacts/vectors-294-jfr/`, verified against
  `raw/jfr.sha256` when copied.
- `AttributeReopen.java`: `java AttributeReopen.java <recording>` produces `attribution.txt`. It
  names the arm from `java.class.path` (arm01 = A, arm02 = B). It counts the execution samples whose
  stack holds `VectorCollectionImpl.openHnswAdapter`, and splits those inside
  `VectorCollectionImpl.restoreReachabilityTree` by sub-step.

## Where the added time goes (from attribution.txt)

- Outside the tree, open costs the same in both arms: 2,210 samples in A and 2,184 in B decode
  graph.bin and build the adapter.
- B adds 591 samples inside `restoreReachabilityTree`, split as:
  - 576 (97.5%) in the structural check, `HnswReachabilityTree.restore`. Of those, 453 have
    `NeighborArray.contains` as the leaf method: the linear scan that confirms each record's parent
    lists it in its layer-0 list.
  - 12 decoding the file (header, self-CRC, parents).
  - 3 reading the 262 KB file.

Sample counts approximate CPU time and are not converted to milliseconds. The claim is where the
added time goes, not how much of it each method costs.

## Fix directions (proposals only, not implemented or measured)

1. Check the parent edges in one pass over the layer-0 lists in node order, instead of a
   `contains` scan of the parent's list per record: walk each node's list once, mark each listed
   child whose recorded parent is that node, then require every non-root record to be marked. The
   work is the same O(edges) as today's scans. The hypothesis, untested, is that reading the lists
   sequentially instead of jumping to each record's parent list is cheaper.
2. Keep the cycle check as it is; it is not visible in the profile.

Either change has to keep every refusal case in `HnswReachabilityTreeTest` and
`ReopenedAppendParityTest`, and be re-qualified with this harness on the ccx33.
