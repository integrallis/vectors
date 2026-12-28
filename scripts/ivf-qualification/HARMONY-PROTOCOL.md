# HARMONY payoff qualification — issue #259

Protocol version 1, frozen before new timing observations. Production source starts
at `61a340b56fe274b7a5377524574d5656204af7de`. The disabled default is unchanged.
This extends, rather than replaces, the December 26 negative results.

## First slice: fixed settings and an index-level decision

Use the production `IvfIndex.search` and scorer, with the same trained centroids,
posting order, whole-cluster radius pruning, top-k and nprobe within each pair.
Train once per corpus/fork with 16 centroids, 8 iterations, seed 42, Euclidean
distance and no spill. Derive key metadata from those same partitions. Sweep
distinct key counts 0, 1, 2, 4, 8, 16, 32 and dimension/8, clamped to the width.
This isolates metadata preparation from trainer and cluster-count work (#192/193).

Inputs, selected before outcomes:

- GIST: first 10,000 train rows and first 100 test rows from the cached ANN
  Benchmarks `gist-960-euclidean.hdf5`; retain source and exported-file hashes.
- Synthetic control: 10,000 rows then 100 queries, Java `Random(42)` after
  consuming 256 × 960 `nextFloat()` calls. Value = `nextFloat() * (d < 4 ? 100 :
  0.05)`. This deliberately favorable distribution is never a real-data claim.
- HotpotQA application embeddings: first 100 questions in the pinned cached
  HippoRAG export, and the unique candidate passages in those records in first
  encounter order. Passage text is title + `.` + each stripped sentence prefixed
  by a space, matching Memory's `SupportingFactsEvalSet`. Reuse the explicitly
  supplied no-prefix EmbeddingGemma-300M cache; fail on any missing/conflicting
  entry instead of selecting other questions. Preserve raw embedding values.
  This is a global passage-index diagnostic, not the original per-question
  distractor benchmark and not an end-to-end RAG answer score.

For each corpus, queries 0–49 are calibration; 50–99 are held out. Report exact
full-scan neighbor recall, not HotpotQA supporting-fact recall. Exact ties at the
kth score use a tie-aware recall denominator; require off/on ranked ordinals and
float score bits to match exactly, including ties. Record routing identity.

Run three fresh JVM forks per scorer (forced scalar and normal SIMD), three
warmup passes and five timed passes. Alternate off/on order by query and pass.
Time only the production search; verify hits outside the timed region. Retain
every query/pass latency and returned IDs/scores, counts, build/metadata cost,
runtime and input hashes, JVM command, backend and process resource evidence.
Collect attempted bounds and survivor batch sizes in a separate instrumented
diagnostic pass around the existing scorer, never in the timed indexes.

Select an index-wide key count using calibration only: the smallest nonzero
count whose median and p95 improve by at least 5% in **each** independent fork.
If none qualify, choose off. Freeze that choice before reporting held-out
results. Report every fixed setting as well as the selected policy, including
the fractions of queries helped/hurt. This 5% pilot margin is predeclared, not
a general cost threshold or an automatically enabled production policy.

## Evidence discipline

The runner requires committed clean source and never overwrites an attempt.
Hash artifacts and inputs before and after, stop on errors or parity failure,
retain partial output and failure reason, and create a new named attempt only
for a documented correction. No downloading inputs, changing sample selection,
or tuning thresholds after results. Tiny smoke fixtures validate the harness
but cannot qualify an opt-in rule. Inputs and runtime must fit a confirmed host;
record local contention and classify shared-workstation timings as diagnostics.

## Outstanding issue scope after this slice

The first slice does **not** complete #259. Rotation/permutation and dominant-
coordinate/noise sweeps, independent k/nprobe sweeps, mapped warm/cold page-cache
runs with page faults, cost profiling, variance-based/per-cluster selection and
query-time bounded trials/reassessment remain separate experiments. No query
adaptation is implemented or qualified here. No production default, cold-cache,
mobile, or dedicated-host speed claim follows from these diagnostics. Any future
policy must retain explicit off/manual settings and missing-metadata fallback.
