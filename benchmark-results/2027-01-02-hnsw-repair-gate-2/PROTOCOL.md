# The #282 correct-baseline gate, rerun with the withRoom de-duplication reverted

This protocol is written and committed before any data. It reruns `benchmark-results/2027-01-02-hnsw-repair-gate/PROTOCOL.md` unchanged, with one exception: the candidate is new. There is also one added condition for closing #282, stated below.

## Why a rerun

In the first gate run (candidate 2689b734), the frozen gate said QUALIFIES. The same data showed the candidate slower than main on the tied diagnostic cells:

| tied-4096 cell | B/A vs main | P(B slower) |
|---|---|---|
| deterministic | 1.656 | 1.00 |
| lockBased | 1.706 | 1.00 |
| sequential | 1.257 | 1.00 |

A laptop diagnostic attributed the slowdown to the `withRoom` de-duplication. That change has been reverted, restoring main's walk. The candidate is now the commit that freezes this protocol.

## Harness

The harness is byte-identical to the first gate run: `BuildCostProbe.java`, `cost.init.gradle`, `run-arms.sh`, `summarize.py` and `gate.py`, with SHA-256 sums in `harness.sha256`, checked on the box. The gate's classes, rules, frozen budgets and host factor are all unchanged; see the first run's PROTOCOL.md.

## Arms

- **Run P:** A = 3dd5b659 (pre-#279), B = the candidate. 5 forks per arm.
- **Run M:** A = 0e20822d7dc34bba6de406891a717d830eb36fc5 (origin/main at the freeze), B = the candidate. 5 forks per arm.

Both runs execute on one dedicated Hetzner ccx33, Run P first, under the full VPS routine (`vps-log.md`).

## Verdict and the added condition

- The gate verdict is `gate.py`'s, exactly as before.
- Added by the coordinator's instruction of 2027-01-02, before this data: #282 closes only if the verdict is QUALIFIES **and** no tied-4096 cell of Run M fails the gate's main-baseline rule.
  - In Run M every tied cell has a fully reachable baseline, so the rule is the #282 ratio rule: B/A > 1.10 and (P ≥ 0.90 or the forks are disjoint). When A is under 1000 ms, the cell fails only if B − A also exceeds 10 ms.
  - The Run M tied cells are reported next to the verdict whatever it is. The other diagnostic cells are reported too, but do not decide anything.
