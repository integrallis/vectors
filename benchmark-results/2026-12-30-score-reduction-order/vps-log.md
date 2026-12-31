# #237 reduction-order JMH on a ccx33: control record

Written before provisioning (`hetzner-bench-boxes` routine: audit → record → create → run → delete).

```
Purpose:                    Settle the cost of PR #272 (fixed-order float reductions) on a quiet host.
Protocol:                   run.sh in this directory, unchanged from the laptop run. DistanceKernelBenchmark
                            simd dot/L2/cosine at dims 100/384/768/1536 and MatVecBenchmark.matVecDot_fused
                            at k=256 with dims 128/768/1536. 3 interleaved rounds x 5 forks = 15 forks per arm.
                            Warmup 3x1s, measurement 5x1s. summarize.py derives the table.
Arms:                       baseline 99ea97187aa28a00f677501408d589715f518071 (origin/main);
                            candidate 4e110c32b4db5af98cc38a0aac346fa2cdcb9dbc (last code commit of #272).
Code:                       public clone of integrallis/vectors made on the box, checked out at 4fdbc8fd
                            (run.sh). run.sh builds each arm's jmhJar from a git worktree of that clone.
                            Nothing is copied from the laptop.
Box:                        one ccx33 (8 dedicated vCPU, 32 GB), fsn1, ubuntu-24.04. JDK from the Ubuntu
                            openjdk-25 package, the same for both arms.
Price:                      EUR 0.2612/h gross (hcloud server-type describe, 2026-12-31). Expected ~1.5 h;
                            max 6 h (delete-by label).
Decision rule:              With 15 forks per arm, report the c/b ratio of per-fork medians, the min/max of
                            per-fork means and P(candidate fork better). A cell counts as a difference only
                            if the fork ranges do not overlap or P <= 0.10 / >= 0.90. Otherwise it is a null.
Secrets on the box:         none.
Identity guard:             delete only the server id and firewall id recorded below. Never 183887309 /
                            12541555 (#656) or 183909862 / 12542481 (#573).
Local evidence destination: this directory, vps-ccx33/.
```

## Log
