# #237 fixed-order float reductions: evidence

## tier-probe/

Raw output of `ScoreTierStabilityTest` (vectors-core). One fresh JVM per lane (preferred 256-bit,
`-Dvectors.maxBits=128`, `-Dvectors.forceScalar=true`), with 26 public scorers and 66 cases each.

- `red-main.txt`: origin/main 99ea9718. 18 float scorers UNSTABLE in each SIMD lane.
- `green.txt`: branch. Every scorer is STABLE in every lane. The vectors-db `ParallelFlatScanTest`
  allocation line is included.
- `hot-digest-comparison.txt`: `hot_digests.py red-main.log green.log`. The per-scorer digests of the
  compiled (hot) bits are identical before and after the change (78 of 78). This was measured only on
  the host below.
- `mutation.txt`: `reduceLanes(ADD)` put back at segment `cosineWithQueryNorm`. Both the guard and
  the probe fail.
- `glove-cosine-norm-probe.txt`: the issue's `CosineNormProbe` (#236), GloVe-100 query 17 / train 3899,
  3 runs per arm. On current main the pair no longer varies on this host. That is a null for this pair.

## vps-ccx33/: JMH cost check on a quiet box (the result)

`run.sh`, unchanged, was run on a dedicated Hetzner ccx33 (AMD EPYC-Milan, 8 dedicated vCPU, Linux 6.8, OpenJDK 25.0.5.1).
It used a public clone at 86248d69, 3 interleaved rounds and 15 forks per arm, baseline 99ea9718 vs candidate 4e110c32.
Raw JMH JSON and logs are in `vps-ccx33/out/`, the host spec is `vps-ccx33/host/host.txt`, `summarize.py vps-ccx33/out` produces `vps-ccx33/summary.md`,
and the box lifecycle is in `vps-log.md`. The decision rule was written before creation: a cell is a difference only
if the fork ranges are disjoint, or P(candidate fork better) is <= 0.10 or >= 0.90.

**Verdict: a measured regression, not a null.**

| cell | candidate/baseline | P(c better) |
|---|---|---|
| `matVecDot_fused` dim=128 k=256 (time) | 1.603x slower | 0.00, disjoint ranges |
| `matVecDot_fused` dim=768 (time) | 1.323x slower | 0.00, disjoint ranges |
| `matVecDot_fused` dim=1536 (time) | 1.125x slower | 0.01 |
| `simdCosine` dim=100 (throughput) | 0.738 | 0.00, disjoint ranges |
| `simdCosine` dim=768 | 0.941 | 0.00 |
| `simdL2Distance` dim=100 | 0.878 | 0.00, disjoint ranges |
| `simdL2Distance` dim=1536 | 0.917 | 0.05 |

All other cells are nulls under the rule, including cosine at 384 and 1536 and L2 at 384 and 768.
`simdDotProduct`, whose reduction order this PR did not change, is null in all four dims (0.89 to 1.00, P 0.23 to 0.49).
That serves as an internal check that the box was not drifting between arms. The cost is largest where the reduction is a
large share of the work: short rows, and one reduction per row in the fused GEMV.

## raw/, summary.md: laptop run (development only, not qualifying)

`run.sh` runs the repository's `DistanceKernelBenchmark` (simd dot/L2/cosine, dim 100/384/768/1536)
and `MatVecBenchmark.matVecDot_fused` (k=256) from each ref's jmhJar. It uses the fork JVM options of
`:vectors-bench:jmh`, 3 interleaved rounds and 5 forks per round (15 forks per arm). `summarize.py`
derives `summary.md` from `raw/*.json`.

Host: the shared development laptop (i7-9750H, macOS, JDK 25.0.3). This is NOT a qualifying run. On
the same build, the fork-to-fork spread is 1.5x to 4x (for example, baseline `simdDotProduct` dim=384
spans 3.45 to 8.01 ops/us). Every cell's candidate range overlaps its baseline range. The cells
point both ways (`matVecDot_fused` 0.69x to 0.91x time, `simdDotProduct` 0.61x to 0.68x throughput).
`simdDotProduct` kept its reduction order unchanged in this PR; only the helper was split into
per-width methods. **Result: null. The laptop cannot resolve a difference in either direction, and
no speed claim is made.** A quiet-box run (`run.sh` on a bench VPS) is needed to settle cost. It has
not been run, because spend needs owner approval.

## vps-ccx33-round2/: faster fixed-order sum (shipped)

Same frozen protocol, run by `run-arms.sh` with 3 arms interleaved and 15 forks per arm, on a fresh
dedicated ccx33 (same CPU model). The arms were main 99ea9718, pr 4e110c32 and candB 73a339cf. The pass
rule and the rejection of candidate A before measurement are in `vps-log.md`. The full tables are in
`vps-ccx33-round2/summary.md`.

- **candB vs pr:** candB is never worse and is better in 10 of 15 cells. The largest gains are cosine
  dim=100 at 1.35x throughput and matVecDot dim=128 at 0.87x time. Under the rule, **candB ships**, as
  commit 0923363a on the PR branch, with the same split-half bits.
- **candB vs main (still slower in 7 cells, all P = 0.00 or 0.01):**

| cell | candB / main |
|---|---|
| `matVecDot_fused` dim=128 (time) | 1.210x slower |
| `matVecDot_fused` dim=768 (time) | 1.016x slower |
| `matVecDot_fused` dim=1536 (time) | 1.011x slower |
| `simdCosine` dim=384 | 0.944 |
| `simdL2Distance` dim=100 | 0.944 |
| `simdL2Distance` dim=384 | 0.966 |
| `simdL2Distance` dim=768 | 0.980 |

  candB is faster than main in 4 cells: cosine dim=100 at 1.032, and dot at dims 100, 384 and 768 at
  1.006 to 1.035 (P >= 0.90). The other 4 cells are nulls. In this round the PR arm reproduced round
  1's direction against main: matVecDot dim=128 at 1.40x and cosine dim=100 at 0.77.

## Rounds 3-4: closing the remaining gap (owner: keep #272 open until it costs nothing measurable)

- **Dev screening on a shared cpx62** (`vps-cpx62-dev/`, `vps-cpx62-dev2/`; 3 forks, direction only):
  - E (in-lane XOR partners) and the four-row transposed sum (F, G) moved dot, L2 and matVecDot to main or
    better.
  - Three-way cosine sums (H) and independent tails (T) did not help and were dropped.
  - reinterpretShape halving (C, D) was rejected on the laptop: about 0.55x throughput.
- **Round 4 qualifying run on a dedicated ccx33** (`vps-ccx33-round4/`; main vs pr 0923363a vs G2 d05bd9ea,
  15 forks per arm):
  - **G2 is disqualified.** `matVecDot_fused` dim=1536 is bimodal: 11 of 15 forks ran at about
    122 us/op against about 19.5 us for main and pr (6.2x).
    - This reproduced deterministically on the laptop, with G2 about 5x slower than main at dim=1536.
    - PrintInlining shows the second-level per-width helper (`reduceAdd4Rows8`) failing to inline
      ("callee is too large") in the OSR compile of `matVecDot`.
  - **pr (candB) against main:** `matVecDot_fused` dim=128 is 1.211x slower (P = 0.00), the same as
    round 2's 1.210x. Every other cell is null in this round.
  - The round-4 host was noisier than round 2: same-arm fork ranges reached about 10%, against about
    1% in round 2. Round 2's small short-row deficits (cosine dim=384 0.944, L2 dim=100/384/768
    0.944–0.980) were therefore neither confirmed nor refuted.
- **Shipped state is unchanged:** candB, 0923363a. Under the pre-registered rule it is not "free"
  against main: it still loses at `matVecDot_fused` dim=128 (1.21x).

## Round 5: opt-in design, subclass version (superseded)

In 1ff25aa9 the opt-in provider extended `PanamaVectorUtilSupport`, and `final` was dropped to allow
that. The pin test showed the default methods' code identical to main. Even so, on the ccx33
(`vps-ccx33-round5/`) the **default arm was not null against main**:

- cosine dim=100: 0.851 (P = 0.00)
- dot dim=768/1536: 1.14 / 1.21 (P = 1.00)
- L2 dim=384/768/1536: 1.16–1.18 (P >= 0.97)

So the same kernel source ran at a different speed once the class was non-final and had a subclass in
the build. As the pre-registered rule requires, this is reported as a defect of that design, not a
kernel effect. The design was changed to composition: the opt-in provider *wraps* the default class,
which is now main's class file byte for byte (`cmp` against main's compiled class gives
`PanamaVectorUtilSupport.class` identical). Round 6 re-measures it.

## Round 6: final table, composition design (`vps-ccx33-round6/`)

The host was a dedicated ccx33 (EPYC-Milan, OpenJDK 25.0.5.1) with 15 interleaved forks per arm. The arms
were main 99ea9718, default (957a8e8c, no property) and det (957a8e8c with
`-Dvectors.deterministicScores=true`, checked in every det fork log). The full tables are in
`vps-ccx33-round6/summary.md`.

**Default vs main is not null, although the default kernel class is byte-identical to main's.** This
is the same pattern as round 5, now on a different box:

- `simdCosine` dim=100: 0.874 (slower). dim=768: 0.981 (slower).
- dot dim=384/768/1536: 1.05 / 1.12 / 1.16 (faster).
- L2 dim=384/768/1536: 1.07 / 1.13 / 1.16 (faster).
- L2 dim=100: 0.986 (P = 0.03).
- matVecDot: null in all three cells.

`PanamaVectorUtilSupport.class` is identical to main's (`cmp`), so these differences cannot come
from the kernel bytecode. They come from the build as a whole: the new provider class and the other
classes on the same classpath change how C2 compiles the same kernel. I have not yet located the
cause. Under the pre-registered rule they are reported, not claimed as kernel effects.

**Det vs main (the opt-in cost):**

- slower: matVecDot dim=128 1.211x (P = 0.00), matVecDot dim=768 1.038x (P = 0.00), L2 dim=100
  0.963 (P = 0.00).
- faster, by the same build effect as default (det delegates dot): dot dim=384/768/1536, L2
  dim=384/768, cosine dim=768/1536.
- null: the rest.

## Round 7 protocol: bisect of the default-vs-main shift (written before data)

The owner approved the name `-Dvectors.deterministicScores=true`. #272 does not merge until the
round-5/6 default-vs-main shift is found and fixed or explained. The default path must cost users
nothing.

- **Host:** the dedicated ccx33 only (shared cpx62 numbers are not used for the verdict).
- **Base:** M = origin/main 3dd5b659, which is what #272 is rebased on.
- **Arms:** all built separately by `run-arms.sh` (one worktree and one jmhJar per arm), interleaved per round in this order:
  - `mainA` = M
  - `mainB` = M, built a second time (A/A)
  - `det` = `bench/237-bisect-det-only` fc1464f2: M plus only the unreferenced
    `DeterministicPanamaVectorUtilSupport` class
  - `prov` = `bench/237-bisect-provider` 1c98c8fb: M plus the class and the provider-selection change.
    This is the PR's full main-code delta, identical to #272's `vectors-core/src/main`.
  - `tests` = `bench/237-bisect-tests` a4cc79c5: M plus the PR's test-only changes. Tests are not
    in the jmh jar, so this is a third build of main's jar and a further A/A sample.
- **Benchmarks, fork count and JVM options:** unchanged. 3 rounds × 5 forks = 15 forks per arm.
- **Decision rule.** For each cell:
  - **Noise floor:** the A/A ratio mainB/mainA and its P. If A/A is non-null in a cell, that cell
    cannot attribute anything, and arm effects there are reported as within the box's build-to-build
    noise.
  - **Attribution:** an arm differs from main in a cell only if it differs from **both** mainA and
    mainB under the usual rule (disjoint fork ranges, or P <= 0.10 / >= 0.90), and by more than the
    A/A ratio's distance from 1.
  - The first arm in the chain det → prov that shows the round-6 pattern (cosine dim=100 slower,
    large-dim dot/L2 faster) names the cause.
- **After a fix:** rerun `main` vs fixed `default` vs `det` (the opt-in) on the same protocol, with the
  A/A arm again.

## Round 7 result (`vps-ccx33-round7/`)

- **A/A noise floor (mainB/mainA, two builds of main):**
  - the ratio is within 0.979–1.006 in all 15 cells;
  - it is non-null only at cosine dim=1536 (0.979, P 0.07);
  - cosine dim=100 is 0.986 (P 0.24).
- **prov** (the PR's full main-code delta) against both main builds: **null in every cell**. It differs from mainA only at cosine dim=768 (0.986, P 0.10, inside A/A), and from mainB in no cell. **tests** (main's jar bytes): null except cosine dim=384 against mainA (0.989, P 0.08) and L2 dim=1536 against mainB (1.013, P 0.90), both within the A/A spread.
- **det** (main plus one never-referenced class) against both: **dot and L2 at dim 384–1536 are 5–17% faster** (P 1.00, disjoint from both main builds). This is the round-5/6 "default" pattern. Cosine dim=100 is null.
- **The jars prove the layout is not the cause.** Rebuilt locally, round 6's `default` jar and round 7's `prov` jar have identical entries, CRCs, sizes and order (`jar-manifests/`). Yet round 6 measured that jar 12–16% faster than main at large dims, and round 7 measured it null. The same bytes gave different results, so the shift is not in the jar.
- **Hypothesis:** the arms differ in the **length of their worktree path**. `run-arms.sh` used the arm name as the directory, so the path appears in every fork's classpath. The fast arms were named `det` and `default`; the slow or null ones `main`, `mainA`, `mainB`, `prov` and `tests`. Changing the size of a process's command line or environment is a known source of measurement bias, because it moves stack and heap alignment (Mytkowicz et al., "Producing wrong data without doing anything obviously wrong", ASPLOS 2009; read, not measured here). The hypothesis is consistent with every round so far, but is untested.

## Round 8 protocol (written before data)

- **Part A: test the hypothesis** with the *old* harness (`run-arms.sh` at bc72cda8, arm name = directory).
  - Arms: `main`, `det` and `default`, **all three = M** (the same commit, built three times).
  - Prediction if the hypothesis holds: `det` and `default` differ from `main` at large-dim dot/L2,
    as in rounds 5–7, despite identical code.
  - If they are null, the hypothesis is rejected, and the round-7 `det` effect stands unexplained.
- **Part B: final table** with the *fixed* harness (`run-arms.sh` now uses equal-length
  directories `arm01`… for every arm).
  - Arms: `mainA` = M, `mainB` = M, `default` = #272 head, `det` = #272 head with
    `-Dvectors.deterministicScores=true`.
  - Rule: default "costs nothing" if, in every cell, it is not worse than **both** main builds
    beyond the A/A ratio. Det vs main is the documented opt-in cost.
- Both parts: 3 rounds × 5 forks, same benchmarks and JVM options, one dedicated ccx33, run
  sequentially.

## Round 8 result (`vps-ccx33-round8/`, `table.py`): cause found, harness fixed

**Part A confirms the hypothesis.**
- Setup: old harness, and all three arms are the *same commit* (main 3dd5b659), built three times.
- Against the arm named `main`, the arms named `det` and `default` show dot and L2 at dim 384–1536
  **4.8–16.9% faster** (P 1.00). The arm named `default` also shows cosine dim=100 at **0.867**
  (P 0.00).
- That is exactly the round-5/6 "default vs main" pattern, with no code difference at all.

**Cause:** harness measurement bias.
- `run-arms.sh` named each arm's worktree after the arm, so the JMH fork command lines (classpath)
  differed in length between arms.
- That alone moved these kernels by up to 17% on the ccx33.
- The #272 default path was never the cause. The evidence: the byte-identical-jar disagreement in
  round 7, and this A/A.

**Fix:** the harness, not the product. `run-arms.sh` now builds and runs every arm from an
equal-length directory (`arm01`…). No product change was needed. The default jar's classes already
matched main's, and the deterministic class is never loaded on the default path (`-Xlog:class+load`
shows no `DeterministicPanamaVectorUtilSupport`).

**Part B: final table with the fixed harness.**
- A/A noise, mainB/mainA: 0.951–1.012. Non-null only at L2 dim=768 (0.964, P 0.06) and matVec
  dim=128 (1.012, P 0.07).
- **Default vs main: never worse than both main builds in any cell.** The only non-null cell is
  cosine dim=768 against mainA (0.979, P 0.09), which is null against mainB and inside the A/A
  spread. **The default path costs nothing measurable.**
- **Det (opt-in) vs main**, cells worse than *both* main builds:

  | cell | det / mainA | det / mainB |
  |---|---|---|
  | matVecDot dim=128 (time) | 1.250x | 1.235x |
  | matVecDot dim=768 (time) | 1.045x | 1.036x |
  | cosine dim=384 / 768 | 0.959 / 0.932 | 0.961 / 0.938 |
  | dot dim=100 / 384 / 768 | 0.947 / 0.934 / 0.947 | 0.956 / 0.952 / 0.965 |
  | L2 dim=100 | 0.903 | 0.949 |

  The other cells are null or worse against one main build only.
- The det arm's fork command line is longer by its `-Dvectors.deterministicScores=true` option.
  After part A, that alone may account for some of the ~5% cells. This applies most to dot, which
  det delegates to the default kernel unchanged. The 1.24x at matVec dim=128 is well outside that
  range.

## Candidate and bisect branches

The `bench/237-*` branches are **kept**. This record cites their SHAs:
- bdaebf67 (A, rotate tree)
- 73a339cf (B, rotate-and-add)
- ee8bf098 (E)
- b802e142 (F)
- 4f85661c (G)
- 5a0e122e (H)
- 0ebda44b (T)
- d05bd9ea (G2)
- fc1464f2, 1c98c8fb and a4cc79c5 (round-7 bisect arms)
- 957a8e8c (`bench/237-round6`, the round-6 runner)

Deleting them would let GitHub garbage-collect commits that the evidence names.
