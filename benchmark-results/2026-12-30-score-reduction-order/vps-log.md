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
- 2026-12-31T05:30:06Z inventory before creation: 1 server (183927047 memory-390-reader, another session's, untouched), 1 firewall (12543133, theirs), 0 volumes, 0 floating IPs, 0 snapshots. Dedicated slot claimed 05:29:25Z.
- 2026-12-31T05:30:15Z server `vectors-237-jmh` created: id 183943329, ccx33, fsn1, IPv4 138.199.149.116, firewall `vectors-237-ssh` id 12543911 (TCP/22 from the operator /32), labels purpose=vectors-237-reduction-jmh delete-by=2026-12-31-0930Z. Identity guard: delete only 183943329 and 12543911.
- 2026-12-31T05:33:42Z JDK openjdk 25.0.5.1 (Ubuntu openjdk-25-jdk-headless 25.0.5.1+2-1-24.04.1); public clone checked out at 86248d69, both arm shas present. run.sh started (nohup) with ROUNDS=3 FORKS=5, output /root/work/out.
- 2026-12-31T06:46:49Z artifacts (out/, host/, run.console) copied back to vps-ccx33/; server 183943329 deleted in the same command.
- 2026-12-31T06:46:54Z firewall 12543911 deleted. Re-audit: neither remains (other sessions' resources untouched). Slot released.

## Round 2: faster fixed-order candidate (owner decision 2026-12-31)

```
Purpose:                    Owner asked for a faster fixed-order sum before shipping #272. This compares
                            main, the current PR, and candidate B on the frozen protocol.
Lowering read first:        openjdk/jdk src/hotspot/cpu/x86/c2_MacroAssembler_x86.cpp, unorderedReduce8F:
                            vextractf128_high + add, then pshufd 0xE + add, then pshufd 0x1 + add. This
                            is split-half with three shuffles. The PR's tree spends one extract per lane.
                            (aarch64_vector.ad reduce_non_strict_order_add4F_neon uses adjacent-pair
                            faddp, so on arm64 the PR's split-half bits differ from main's hot bits.
                            That is read from the source, not measured.)
Candidate B:                73a339cf (bench/237-cand-halfrot). One whole-vector rotate-and-add per
                            halving down to 4 lanes, then lane sums. Same split-half bits: hot digests
                            are 78/78 equal to the PR, and cold/hot plus the JaCoCo allocation gate pass.
Candidate A (not run):      bdaebf67 (bench/237-cand-rotate) is a full rotate tree with the same bits.
                            Rejected before measurement: under JaCoCo, ParallelFlatScanTest allocates
                            2,560,312 B (gate < 80,002 B). Without coverage it allocates 248 B.
Arms:                       main=99ea97187aa28a00f677501408d589715f518071
                            pr=4e110c32b4db5af98cc38a0aac346fa2cdcb9dbc
                            candB=73a339cf65c5d9533e977fe7992907e91b4da8ca
                            run-arms.sh: run.sh's benchmarks, params, JVM options and 15 forks per arm,
                            with 3 arms interleaved per round.
Pass rule (written before creation):
                            Per cell, use the same test as round 1: a difference only if the fork ranges
                            are disjoint or P <= 0.10 / >= 0.90.
                            Ship candB if it is no worse than pr in every cell and better in at least one.
                            Otherwise ship pr.
                            The shipped arm is "at parity with main" only if no cell differs from main
                            under the rule. Any cell slower than main is reported to the owner with the table.
Box:                        one ccx33, fsn1, ubuntu-24.04, EUR 0.2612/h, expected ~1h45m, delete-by +4 h.
Identity guard:             delete only the ids recorded below.
Local evidence destination: vps-ccx33-round2/.
```
- 2026-12-31T08:37:49Z inventory before creation: 0 servers, 0 firewalls, 0 volumes, 0 floating IPs, 0 snapshots. Dedicated slot claimed 08:37Z.
- 2026-12-31T08:37:59Z server `vectors-237-r2` created: id 183969733, ccx33, fsn1, IPv4 138.199.149.116, firewall `vectors-237-r2-ssh` id 12545137 (TCP/22 from the operator /32), labels purpose=vectors-237-round2-jmh delete-by=2026-12-31-1245Z. Identity guard: delete only 183969733 and 12545137.
- 2026-12-31T08:41:41Z Ubuntu openjdk-25 25.0.5.1 installed; public clone checked out at 444fd732, all three arm shas present. run-arms.sh running (nohup), 3 rounds x 5 forks, output /root/work/out.
- 2026-12-31T10:29:14Z artifacts (out/, host/, run.console) copied back to vps-ccx33-round2/; server 183969733 deleted in the same command.
- 2026-12-31T10:29:18Z firewall 12545137 deleted. Re-audit: neither remains. Slot released.
- 2026-12-31T15:58:12Z artifacts copied back to vps-cpx62-dev/; server 184029827 deleted in the same command.
- 2026-12-31T15:58:14Z firewall 12548623 deleted. Re-audit: neither remains. Shared slot released.

## Round 3b: second dev screening on the shared slot (not a qualifying run)

```
Round 3a direction (3 forks, shared vCPU): E and F beat the PR on most cells. F brought matVecDot dim=128
to 1.06x main. Cosine dim=100/384 and L2 dim=100 were still behind main for every candidate.
Candidates:  G 4f85661c: F's four-row sum in every four-row matVecDot and batch cosine kernel.
             H 5a0e122e: G plus three-way cosine sums, with per-width four-row helpers. The single
             441-byte helper failed to inline under JaCoCo (10.2 MB flat scan), so it was split.
             G and H are bit-equal to the PR (78/78), pass cold/hot and the JaCoCo flat-scan check.
             T 0ebda44b, DEV ONLY: H plus scalar tails summed independently of the vector body in
             squareDistance(float[]) and cosine(float[]). This changes the bits of dims with a tail and
             is not consistent with the prepared-cosine contract. It only tests whether the dim=100 gap
             is the reduction-to-tail dependency.
Arms:        main 99ea9718, G, H, T. run-arms.sh with ROUNDS=1 FORKS=3, on one cpx62, EUR 0.2452/h.
```
- 2026-12-31T16:05:30Z inventory: 1 server (184029141 memory-842-beam, another session's), its firewall; nothing of ours. Shared slot claimed.
- 2026-12-31T16:05:48Z server vectors-237-dev2 created: id 184035551, cpx62, IPv4 2.31.245.151, firewall 12548920, delete-by=2026-12-31-2100Z. Identity guard: delete only 184035551 and 12548920.
- 2026-12-31T16:06:53Z run-arms.sh started (main/G/H/T, ROUNDS=1 FORKS=3).
- 2026-12-31T16:43:18Z artifacts copied back to vps-cpx62-dev2/; server 184035551 deleted in the same command.
- 2026-12-31T16:43:21Z firewall 12548920 deleted. Re-audit: neither remains. Shared slot released.

## Round 4: qualifying run on the dedicated ccx33 (written before creation)

```
Round 3b direction (3 forks, shared vCPU):
  - G was the best candidate: dot, L2 and matVecDot at or near main. Gaps: cosine dim=100 0.906 and
    dim=384 0.964, L2 dim=100 0.973, matVecDot dim=128 1.043x.
  - H (three-way cosine sums) was worse on cosine.
  - T (independent tails) did not close L2 dim=100 (0.899). Both were dropped.
Candidate:   G2 d05bd9ea (bench/237-cand-g2), which is G with per-width four-row helpers so they inline
             under JaCoCo. Bit-equal to the PR (78/78 hot digests), cold/hot passes in all three lanes,
             and the JaCoCo flat-scan check passes at 256 and 128 bits (248 B).
Arms:        main 99ea9718, pr 0923363a, G2 d05bd9ea. run-arms.sh, ROUNDS=3, FORKS=5, 15 forks per arm.
Pass rule:   Per cell, as in rounds 1 and 2: a difference only if the fork ranges are disjoint or
             P <= 0.10 / >= 0.90.
             G2 replaces pr on the PR branch if it is no worse than pr in every cell and better in at
             least one.
             The shipped arm "costs nothing measurable" only if no cell is slower than main under the
             rule. Otherwise the table goes to the owner.
Box:         one ccx33, fsn1, EUR 0.2612/h, expected ~1h45m, delete-by +4 h. Delete only the ids
             recorded below.
```
- 2026-12-31T18:54:51Z inventory before creation: 1 server (184042341 memory-390-quota0, another session's shared box), its firewall 12549326, 0 volumes, 0 floating IPs, 0 snapshots. Dedicated slot claimed at 18:54:17Z.
- 2026-12-31T18:55:09Z server vectors-237-r4 created: id 184059052, ccx33, fsn1, IPv4 138.199.149.116, firewall 12550245 (TCP/22 from the operator /32), delete-by=2026-12-31-2300Z. Identity guard: delete only 184059052 and 12550245.
- 2026-12-31T18:55:49Z OpenJDK 25 installed, public clone at c4577a81 (runner), run-arms.sh started (main/pr/G2, ROUNDS=3 FORKS=5).
- 2026-12-31T20:48:25Z artifacts copied back to vps-ccx33-round4/; server 184059052 deleted in the same command.
- 2026-12-31T20:48:27Z firewall 12550245 deleted. Re-audit: neither remains. Dedicated slot released.

## Round 5: final table for both paths (owner decision: deterministic sums are opt-in; written before creation)

```
Decision:    The deterministic sums go into the default path only if no cell is slower than main on
             the ccx33. Rounds 2 and 4 both measured fused matVecDot dim=128 at 1.21x main's time, so
             the default stays main's kernels and the sums ship opt-in (845567a9 and its evidence commit).
Arms:        main=99ea9718; default=<head> (no property); det=<head>@-Dvectors.deterministicScores=true.
             run-arms.sh, ROUNDS=3, FORKS=5, 15 forks per arm, same benchmarks and JVM options.
Pass rule:   Per cell, as before: a difference only if the fork ranges are disjoint or P <= 0.10 / >= 0.90.
             default vs main is expected to be null everywhere. Its kernels are main's by
             DefaultScoreKernelsMatchMainTest, so any non-null cell is reported as host noise or a
             harness defect, never as a kernel effect.
             det vs main is reported as the documented cost of the opt-in mode.
Box:         one ccx33, fsn1, EUR 0.2612/h, expected ~1h45m, delete-by +4 h. Delete only the ids
             recorded below.
```
- 2026-12-31T22:25:11Z inventory before creation: 0 servers, 0 firewalls, 0 volumes, 0 floating IPs, 0 snapshots. Dedicated slot claimed 22:24:22Z.
- 2026-12-31T22:25:20Z server vectors-237-r5 created: id 184088596, ccx33, fsn1, IPv4 138.199.149.116, firewall 12551638 (TCP/22 from the operator /32), delete-by=2027-01-01-0230Z. Identity guard: delete only 184088596 and 12551638.
- 2026-12-31T22:26:22Z OpenJDK 25 installed, public clone at 1ff25aa9, run-arms.sh started (main/default/det, ROUNDS=3 FORKS=5).
- 2027-01-01T00:20:47Z artifacts copied back to vps-ccx33-round5/; server 184088596 deleted in the same command.
- 2027-01-01T00:21:44Z firewall 12551638 deleted. Re-audit: neither remains. Dedicated slot released.

## Round 6: final table for both paths, composition design (written before creation)

```
Change since round 5: the opt-in provider wraps the default kernels (57c0ce7e). PanamaVectorUtilSupport.class
             is byte-identical to main's compiled class.
Arms:        main=99ea9718; default=<head>; det=<head>@-Dvectors.deterministicScores=true.
             run-arms.sh, ROUNDS=3, FORKS=5 (15 forks per arm).
Pass rule:   Same per-cell rule. Default vs main must be null in every cell. Any non-null cell is reported
             as host or harness noise (the class files are identical), and I would then rerun the
             A/A cell question rather than claim it. Det vs main is the documented cost of the opt-in.
Box:         one ccx33, fsn1, EUR 0.2612/h, ~1h45m, delete-by +4 h.
```
- 2027-01-01T01:08:41Z inventory before creation: 0 servers, 0 firewalls, 0 volumes. Dedicated slot claimed. Runner: rebased head 957a8e8c (pushed as bench/237-round6).
- 2027-01-01T01:08:51Z server vectors-237-r6 created: id 184111377, ccx33, fsn1, IPv4 138.199.149.116, firewall 12552626 (TCP/22 from the operator /32), delete-by=2027-01-01-1100Z. Identity guard: delete only 184111377 and 12552626.
- 2027-01-01T01:09:35Z OpenJDK 25 installed, public clone at 957a8e8c, run-arms.sh started (main/default/det, ROUNDS=3 FORKS=5).
- 2027-01-01T03:00:24Z artifacts copied back to vps-ccx33-round6/; server 184111377 deleted in the same command.
- 2027-01-01T03:00:27Z firewall 12552626 deleted. Re-audit: neither remains. Dedicated slot released.

## Round 7: bisect on the dedicated ccx33 (protocol in README, round 7)

```
Arms:   mainA=3dd5b659 mainB=3dd5b659 det=fc1464f2 prov=1c98c8fb tests=a4cc79c5. ROUNDS=3 FORKS=5.
Box:    one ccx33, fsn1, EUR 0.2612/h, expected ~2h45m, delete-by +5 h. Delete only the ids below.
```
- 2027-01-01T03:56:29Z inventory before creation: 0 servers, 0 firewalls, 0 volumes. Dedicated slot claimed.
- 2027-01-01T03:56:39Z server vectors-237-r7 created: id 184137326, ccx33, fsn1, IPv4 138.199.149.116, firewall 12553463 (TCP/22 from the operator /32), delete-by=2027-01-02-0500Z. Identity guard: delete only 184137326 and 12553463.
- 2027-01-01T03:57:19Z OpenJDK 25 installed, public clone at bc72cda8, run-arms.sh started (mainA/mainB/det/prov/tests, ROUNDS=3 FORKS=5).
- 2027-01-01T07:05:42Z artifacts copied back to vps-ccx33-round7/; server 184137326 deleted in the same command.
- 2027-01-01T07:05:56Z firewall 12553463 deleted. Re-audit: neither remains. Dedicated slot released.

## Round 8: hypothesis test (old harness) plus final table (fixed harness), one ccx33 (protocol in README)

```
Part A: run-arms.sh@bc72cda8, ARMS main=M det=M default=M (M = 3dd5b659), ROUNDS=3 FORKS=5.
Part B: run-arms.sh@<head> (fixed-width dirs), ARMS mainA=M mainB=M default=<head> det=<head>@-Dvectors.deterministicScores=true.
Box:    one ccx33, EUR 0.2612/h, expected ~4h30m, delete-by +7 h.
```
- 2027-01-01T07:11:07Z inventory before creation: 0 servers, 0 firewalls. Dedicated slot claimed.
- 2027-01-01T07:11:17Z server vectors-237-r8 created: id 184162866, ccx33, fsn1, IPv4 138.199.149.116, firewall 12554384 (TCP/22 from the operator /32), delete-by=2027-01-01-1800Z. Identity guard: delete only 184162866 and 12554384.
- 2027-01-01T07:12:06Z OpenJDK 25 installed, public clone at 7eb8b82d; driver started (part A old harness main/det/default all=M; part B fixed harness mainA/mainB/default/det).
- 2027-01-01T11:36:33Z artifacts (outA/, outB/, host/, run.console, driver.sh) copied back to vps-ccx33-round8/; server 184162866 deleted in the same command.
- 2027-01-01T11:36:37Z firewall 12554384 deleted. Re-audit: neither remains. Dedicated slot released.
