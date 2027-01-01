# Dedicated-host append-cost qualification (#224): protocol, not yet run

The laptop probe (`raw/v2/append-laptop/`) can only reject. Shipping the repair as the default
append path needs this run. It has not been done; no box was created for this record.

## Host and controls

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

## Run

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

## Qualification rule (frozen here, before the run)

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
