# HARMONY selected-column experiment (#262, second slice)

Freeze this protocol before collecting second-slice timings. The first slice and
its negative results remain in PR264 and on measure/262-harmony-frozen-v1.
No production API, default or persisted-format change is proposed here.

## Hypothesis and controls

Dimension gathers did not repay pruning overhead on the tested real datasets.
Test selected-coordinate columns in partition scan order, evaluating several
candidates at once, while preserving the original full vectors/scorer.

Compare five arms within each fresh JVM: OFF, current indexed scalar bound,
first-slice row-major sidecar, column sidecar with scalar bounds, and the same
column sidecar with SIMD across candidates. The column source caches one ordinary
64-candidate production scan batch. Its lowerBound adapter computes that batch on
first use, then returns each candidate's cached bound. No candidate order, cutoff,
cluster-radius rule, key order or survivor/full-scoring behavior changes. No spill
is allowed in this prototype; each ordinal must have a unique partition position.

Each column is padded to a four-candidate boundary. Record selected payload bytes,
primitive ordinal-to-partition/position map bytes, padding, and construction time;
array headers/references remain additional unless separately measured. Compute
float differences in four lanes, convert those rounded differences to four double
lanes, and accumulate each candidate independently in the original key order.
There is no cross-lane reduction or aggregate rounding approximation. Apply the
same downward rounding after every double addition and the existing final bound.
Document and test the exact IEEE-754 operation used to implement downward rounding
for nonnegative sums, including zero, subnormals, infinity and NaN. Require exact
double bound bits against the existing bound before running timing experiments.

Use FloatVector128 and DoubleVector256 for the SIMD prototype; report these widths
separately from the full scorer's width. Forced-scalar runs use the scalar column
kernel for both column arms. Validate scalar, x86-128 and ARM execution in CI.
Masked/padded lanes must never change a real candidate. Check final partial batches,
repeated queries, independent query scorers and partition changes.

## Frozen workload and evidence

Reuse the first slice's exact four exported corpora and hashes, all100 queries,
training/routing parameters, fixed key counts, three warmups/five measured passes,
rotated arm order and three independent forks per scalar/SIMD scorer (24 JVMs).
Keep ordinary timed searches free of per-candidate profiling. Profiles may count
logical bound attempts; identify extra padded-lane work separately and do not
claim logical coordinate counts equal executed SIMD-lane arithmetic.

Retain every setting, raw result, allocation observation, build cost, runtime/input
identity and failure. Stop at a parity/integrity failure. Any correction requires
a new named attempt and explicit reason, never replacement of an unfavorable run.
Report matched-result median/p95 against both current and OFF. Shared-host results
remain diagnostic. No automatic enable policy or production promotion follows.
Progressive rejection, early heap filling, mapped/reopened storage, update costs
and dedicated-host qualification remain separate, explicitly unfinished #262 work.
