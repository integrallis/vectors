# Local HNSW reachability repair (#224): results

Protocol: [PROTOCOL.md](PROTOCOL.md), frozen at ab5a9c16 before any data. The v2 amendment was
registered at 186cd099, after v1 was rejected and before any v2 data. The baseline is 3dd5b659
(origin/main). Every table below is printed by `python3 summarize.py v1|v2` from `raw/`, which also
writes `summary-v1.json` / `summary-v2.json` with the SHA-256 of every raw file.

Recall and structure are machine-independent. **Append cost qualified on the dedicated host**
(2027-01-01, see "v2: append cost, dedicated host" below). The laptop timings remain a rejection
diagnostic only.

## v1: rejected

v1 (afd9fe49) kept every parent edge through pruning. It kept every record reachable, but the
frozen recall gate failed on GloVe:

| arm | cells | baseline hits | v1 hits | cells lower / higher | worst cell |
|---|---|---|---|---|---|
| paired (1 worker) | 30 | 19,082 | 19,067 | 14 / 0 | -2 |
| deterministic (4 workers) | 30 | 19,112 | 19,075 | 15 / 0 | -4 (fails the 3-hit rule) |

Keeping the edges changed about 7,000 layer-0 edges per GloVe graph (`raw/v1/`).

## v2: retrieval and structure pass

v2 (186cd099) prunes exactly as Algorithm 4 does. It records any record whose parent edge a prune
dropped, and after the pass re-parents that record through an existing edge. It adds an edge only
when no such edge exists (see `HnswReachabilityTree`).

| arm | gated | cells | baseline cells with unreachable (records) | v2 unreachable | hits baseline / v2 (of 19,200) | cells lower / higher |
|---|---|---|---|---|---|---|
| paired | yes | 30 | 15 (45) | 0 | 19,082 / 19,082 | 0 / 0 |
| deterministic | yes | 30 | 15 (55) | 0 | 19,112 / 19,112 | 0 / 0 |
| concurrent (unpaired) | no | 30 | 25 (105) | 0 | 19,074 / 19,073 | 2 / 3 |

- **Paired arm, GloVe:** all 15 baseline graphs were already reachable, and the v2 graphs have
  identical layer-0 edge sets (0 differing edges).
- **Paired arm, Fashion-MNIST:** every baseline graph left 3 records unreachable. v2 added 3 edges
  per graph, and 6–8 layer-0 edges differ in total. Recall was 640/640 in both builders in every
  cell.
- **Deterministic arm:** up to 577 tree edges added and up to 258 differing edges per graph. Hits
  were identical in every cell.
- **Concurrent arm:** unpaired because scheduling differs between builds. It is reported, not
  gated.
- **Scope:** these are first-4,096-row corpora scored against exact truncated-corpus truth, not
  full-dataset recall.

Per-cell rows: `python3 summarize.py v2`. Rankings: `raw/v2/qualification/rankings.tsv.gz`.

## v2: append cost, dedicated host: qualifies

Hetzner ccx33 (8 dedicated vCPU, AMD EPYC-Milan, 32 GB), Ubuntu 24.04, kernel 6.8.0-163, Temurin
25.0.3. Measured at 375e4357 (the merge of #279), clean, 2027-01-01 15:08–15:11Z, with nothing else
running on the box. Host identity: `raw/v2/append-host/host.txt`. Box record: [vps-log.md](vps-log.md).

Three fresh JVMs: two from `run-probe.sh`, plus the third fork the protocol requires where ranges
overlap and medians differ by more than 5%. Warm B/A medians:

| base size | append | fork 1 | fork 2 | fork 3 | A and B ranges overlap |
|---|---|---|---|---|---|
| 8,192 | 1 | 0.66 | 0.70 | 0.76 | yes |
| 8,192 | 32 | 0.86 | 0.71 | 0.72 | yes |
| 8,192 | 1,024 | 1.00 | 1.00 | 1.00 | yes |
| 65,536 | 1 | 1.04 | 1.05 | 1.04 | yes |
| 65,536 | 32 | 1.00 | 1.01 | 1.02 | yes |
| 65,536 | 1,024 | 1.01 | 1.00 | 1.02 | yes |

**Under the frozen rule (median B/A ≤ 1.10 per cell, or overlapping ranges), every cell
qualifies.**

- **Cold first append (C/A, one traversal per graph object, not gated):** 10.3–11.8 at
  65,536 × 1, 2.8–3.0 at 65,536 × 32, and 1.08–1.10 at 65,536 × 1,024.
- **8,192 × 1 and × 32 below 1.0:** the quiet host reproduces the laptop's effect (0.66–0.86). B
  does strictly more work than A on an identical graph, so this is not a speed-up. It remains
  unexplained: an ordering or JIT effect of ABCCBA is possible, but it was not tested.
- **Regenerate:** every figure comes from `python3 summarize.py v2` (`append_probe.append-host`
  in `summary-v2.json`).
- **Boot state:** `host.txt` shows 0 minutes of uptime when the run started (load average 0.18),
  so boot-time jobs (for example cloud-init or unattended upgrades) may still have been running
  during fork 1. Forks 2 and 3 agree with fork 1 in every cell.
- **Active provider:** the only record of the active vector provider is
  `raw/v2/append-host/gradle-output.log` (`PanamaVectorUtilSupport`, maxBits=256).
- **Deletion:** the claim that the box was deleted in the same call as the artifact pull rests on
  [vps-log.md](vps-log.md) and the clean re-audit written there. No provider audit log is
  committed.

## v2: append cost, laptop diagnostic (cannot qualify)

Arm A is the baseline. B is v2 warm: the graph keeps its tree, as the persistent writer's graph
does. C is v2 cold: the first append after a read-back, which includes the one-time derivation.
Medians of 6 timed `appendInPlace` calls per arm, in each of two fresh JVMs:

| base size | append | B/A fork 1 | B/A fork 2 | C/A fork 1 | C/A fork 2 |
|---|---|---|---|---|---|
| 8,192 | 1 | 0.62 | 0.58 | 1.28 | 1.42 |
| 8,192 | 32 | 0.60 | 0.63 | 0.81 | 0.82 |
| 8,192 | 1,024 | 1.04 | 0.98 | 1.06 | 0.99 |
| 65,536 | 1 | 1.02 | 1.04 | 10.27 | 11.37 |
| 65,536 | 32 | 1.01 | 1.00 | 2.23 | 2.85 |
| 65,536 | 1,024 | 0.98 | 0.96 | 1.06 | 1.02 |

- **Rejection rule:** the predeclared rule (B at least 2× A in both forks) did not trigger. For
  comparison, the rejected full-traversal candidate measured 8.73× and 8.10× at 65,536 × 1.
- **B below 1.0 at 8,192 (0.58–0.63 for 1 and 32 rows):** unexplained. B does strictly more work
  than A on the same graph, so this is not a speed-up. The cause (ordering, JIT, or laptop load)
  was not investigated.
- **C at 65,536 × 1 (10–11×):** the one-time derivation traversal of a tree-less graph. Production
  reads a graph back through the copying `append`, which already visits every carried node.
- **Host:** `raw/v2/append-laptop/host.txt` (load average 12.8 at the start).

## v2: merged graphs (added after review of #279)

`HnswGraphMerger.merge` (compaction) now ends with the same one-time derivation. Correctness is
covered by `HnswReachabilityTest.mergedGraphsStayReachableAfterDeletions`: clustered, tied and
uniform data at 10–50% deleted, all failing without the repair. Laptop diagnostic
(`raw/v2/merge-laptop/`) on the first 20,000 Fashion-MNIST rows, 6 timed merges per arm per cell,
two JVMs, load average 159 at the start:

| deleted | A (3dd5b659) unreachable | v2 unreachable | B/A median, fork 1 | fork 2 |
|---|---|---|---|---|
| 10% | 7 / 9 | 0 | 1.124 | 0.915 |
| 30% | 45 / 45 | 0 | 0.953 | 1.077 |
| 50% | 113 / 115 | 0 | 0.968 | 1.139 |

The added traversal is within the noise of this loaded host. That is not a qualified cost figure.

## Repair depth (measured by the #279 reviewer, not reproduced here)

`repair` walks each orphan candidate's ancestor chain. The review reported chain depths of 29–285
on realistic data.

- **Collinear points inserted in order along their line** (20,000 points): depth reached about n
  only with the sequential and 1-worker builders (19,674). It was 11,102 with 4 lock-based
  workers and 112 with the deterministic builder.
- **GloVe inserted in similarity-sorted order:** depth 50 with the sequential builder, and 43–53
  across builders.

So a single repair can cost O(n) in the collinear single-threaded case, although it touches only
orphans. This record has no measurement of its own.

## What this does not test

- Isolated-host timing of full builds and of merges (only appends were qualified).
- Full-dataset recall, other M or efConstruction values, or other datasets.
- Deterministic builds across JVMs (#231) and SIMD rounding (#237).

## Host protocol: dedicated-host append qualification (run 2027-01-01; result above)

The laptop probe (`raw/v2/append-laptop/`) can only reject; shipping needed this run. As run, the
box cloned the public repository (which has history), so it generated the baseline itself with
`git show 3dd5b659` rather than receiving a shipped file.

### Host and controls

- One Hetzner **ccx33** (8 dedicated vCPU, 32 GB), Ubuntu 24.04, Temurin 25. Nothing else runs on
  the box.
- Follow the bench-box routine: inventory audit, a control record (`vps-log.md` in this directory)
  written **before** creation, a firewall allowing TCP/22 from the operator /32 only, a
  `delete-by=` label, and extraction into a subdirectory with `--no-same-owner`, never `/root`.
  The command that pulls the last artifact also deletes the box, and the inventory is re-audited
  afterwards.
- Ship only what the run needs: the repository at the measured commit (no `.git`, `build`,
  `.gradle`, `.env` or results) and `glove-100-angular.hdf5`. Verify SHA-256
  `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` on the box before the run.
- The probe's generated baseline is `git show 3dd5b659:…/ConcurrentHnswGraphBuilder.java`. The
  box has no `.git`, so generate it locally first
  (`./gradlew -I harness.init.gradle :vectors-bench:generate224LocalBaseline`) and ship the
  generated file. Compare its SHA-256 on the box against the local one.

### Run

```
benchmark-results/2026-12-31-hnsw-local-reachability/run-probe.sh \
  <data>/glove-100-angular.hdf5 benchmark-results/2026-12-31-hnsw-local-reachability/raw/v2/append-host
```

`run-probe.sh` records `lscpu`, the kernel, the JDK, load, commit and start/end times. It then runs
two fresh JVMs of `AppendProbe`. Each JVM covers base sizes 8,192 and 65,536, appends of 1, 32 and
1,024 rows, and ABCCBA order: one warmup cycle plus three measured cycles, 6 samples per arm per
cell. Arms:

- A: baseline 3dd5b659.
- B: candidate, warm. The graph carries its tree, as the persistent writer's graph does.
- C: candidate, cold. First append after a read-back, including the one-time derivation.

Add a third fork if any cell's A range overlaps B's and the medians differ by more than 5%.

### Qualification rule (frozen here, before the run)

- **Warm append (B vs A), every cell:** median B/A ≤ 1.10 in both forks, or the two arms' ranges
  overlap. Otherwise the repair is not qualified for the default append path, and the measured
  ratio is reported.
- **Cold first append (C vs A):** reported with its ranges; not gated. It is one traversal per
  graph object. Production reads a graph back through the copying `append`, which already copies
  every carried node.
- **Structure:** B and C leave zero unreachable records in every row (the probe stops otherwise).
- Build time of a full graph is not part of this rule. The recall arms in `raw/v2/qualification`
  are machine-independent and need no rerun.

Commit the raw directory, `host.txt` and `vps-log.md`, then regenerate with
`python3 summarize.py v2`, which reads `raw/v2/append-host/` when it exists.

### Home-path redaction (2027-01-01)

On 2027-01-01 the operator's home directory in `raw/v1/qualification-host.txt` was replaced with
`~` (`scripts/check_home_paths.py scrub`); nothing else in the file changed. Its bytes therefore
differ from what the run wrote, and its SHA-256 in `summary-v1.json` is the redacted file's, as
`python3 summarize.py v1` regenerates it.
