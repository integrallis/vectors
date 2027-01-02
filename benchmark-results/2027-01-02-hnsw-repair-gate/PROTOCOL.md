# The #282 correct-baseline gate: the repair cost against pre-#279 and main

This protocol is written and committed before any data. The gate is the owner's decision of 2027-01-02, made after the Run 1 record (`benchmark-results/2027-01-02-hnsw-repair-fix-requal/`). Applying it to that record's existing data would already pass. That is recorded here as a fact, not as a result. This protocol decides only on the fresh runs below.

## Harness

#282's frozen harness, byte for byte: `BuildCostProbe.java`, `cost.init.gradle`, `run-arms.sh` and `summarize.py`, checked against `harness.sha256`. The cells, sizes, parameters, JVM options, ABBA order and equal-length arm directories are unchanged. `gate.py` is new: it applies the gate below to the same `observations.tsv` files, and `summarize.py` still prints the old table for comparison.

## Arms

- **Run P:** A = 3dd5b659 (pre-#279), B = the candidate. The candidate is the commit that freezes this protocol: main with #295 plus the parallel first pass, the deduplicated waits, the slot membership and the `withRoom` de-duplication. 5 forks per arm.
- **Run M:** A = 0e20822d7dc34bba6de406891a717d830eb36fc5 (origin/main at the freeze, with #295 and without this change). B = the same candidate. 5 forks per arm.

Both runs execute on one dedicated Hetzner ccx33, Run P first, under the full VPS routine (`vps-log.md`).

## Gate (gate.py)

- **Classes.** Cells on `fashion-20000` and `glove-60000` are **realistic** and gated strictly. Cells on `tied-4096` and `clustered-20000` are **diagnostic**: they are reported through the same computations and never decide the verdict.
- **Baseline fully reachable** (A leaves 0 records unreachable in every measured build). The cell fails if its median B/A > 1.10 and either P(B slower) ≥ 0.90 or every B fork is slower than every A fork. This is #282's rule.
- **Millisecond-scale cells.** When the A median is below 1000 ms, a cell fails only if the ratio rule fails **and** the median B − A is greater than 10 ms.
- **Baseline not fully reachable.** B's median must not exceed a budget frozen here. The budget is 1.10 × the pre-#279 A median from the Run 1 record, scaled by the host factor. The host factor is this run's A median of `glove-60000 / sequential` divided by that record's A median for the same cell, 34713.3 ms. That cell is untouched by the repair and reachable in every arm. The frozen A medians, in ms:

| cell | frozen A median (ms) |
|---|---|
| fashion / sequential | 16395.6 |
| fashion / lockBased | 5901.3 |
| fashion / deterministic | 6024.7 |
| fashion / merge | 139.5 |
| glove / lockBased | 7110.7 |

  A realistic cell whose baseline is not reachable and that has no frozen budget fails.
- **Correctness.** B must leave 0 unreachable records in every cell, realistic or diagnostic. Any other count fails the protocol.
- **Verdict.** The candidate qualifies iff every realistic cell passes in both Run P and Run M, and the correctness condition holds. If it qualifies, #282 closes. Otherwise the failing cells are reported as measured.

## Limits

One host type, one seed, one size per dataset, and two realistic datasets. Both the budgets and the host factor rest on one earlier box. The gate is more lenient than #282's original rule on cells whose baseline graph is broken, by the owner's decision.
