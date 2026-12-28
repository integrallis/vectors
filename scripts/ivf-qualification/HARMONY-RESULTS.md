# HARMONY payoff diagnostics — protocol of December 27, 2026

**Keep pruning off for the two real datasets in this experiment.** The frozen
calibration rule chose zero keys for GIST and HotpotQA on both scalar and SIMD.
Only the deliberately skewed synthetic control qualified a nonzero setting on
calibration and then improved both held-out median and p95 in every fork. These
shared-workstation observations do not qualify a general default or a real-data
opt-in regime. The production default remains zero.

The complete corrected attempt passed **63,000 paired search observations** and
**12,600 separate diagnostic searches** across 18 fresh JVMs: three corpora × two
scorers × three forks. These are repetitions of 100 queries per corpus, not 63,000
independent queries. Every pair retained identical ordered IDs and exact float
score bits; exhaustive, tie-aware recall was checked independently of routing.

## Reproduction identity

- Frozen [protocol](HARMONY-PROTOCOL.md), committed before timing observations.
- Measured source:
  [`b7d1a0fe9c494c4d6cecbe4812ea922dff479b3a`](https://github.com/integrallis/vectors/tree/b7d1a0fe9c494c4d6cecbe4812ea922dff479b3a),
  preserved on `measure/259-harmony-frozen-v3`. It includes the #260 fixed-order
  L2 correction from PR #261. The later rebase onto merged main had an identical
  source tree (`18138b2a043736e0e98b23b280fee95e1020ea91`). Subsequent archival
  support changes only how compressed evidence is read, not metric calculation.
- Run: **2026-12-28 00:24:50–00:32:41 UTC** (December 27 in Phoenix).
- Intel i7-9750H, MacBookPro16,1, 32 GiB; Temurin 25.0.3; forced scalar or
  256-bit Panama SIMD; fast scalar/vector FMA reported. JVM heap 512 MiB–2 GiB,
  active processor count 6. Initial load averages 1.894, 1.870, 1.966: not an
  isolated host. Input/runtime hashes, commands, per-process resource deltas and
  active capabilities are in the [receipt](evidence/2026-12-27-harmony-payoff/attempt-v3/run.json).
- GIST: first 10,000 training rows and first 100 test rows. HotpotQA: first 100
  cached questions, 994 unique candidate passages and existing no-prefix
  EmbeddingGemma-300M vectors, 768 dimensions. This is a global passage-index
  diagnostic, not the original distractor task or an answer-quality score.
  Synthetic: 10,000 training rows and 100 queries, 960 dimensions with four
  deliberately dominant coordinates. No model inference or data download.

Queries 0–49 select a policy; queries 50–99 evaluate it. The rule chooses the
smallest key count with at least 5% median **and** p95 improvement in every
calibration fork, otherwise off. All fixed settings are retained, including
losses. Ratios below are on/off; below one is faster. Reported recall is against
the exhaustive Euclidean top ten, accounting for ties, not relevance labels.

| Corpus | Scorer | Selected keys | Held-out recall@10 | Held-out median ratio range | Held-out p95 ratio range |
|---|---|---:|---:|---:|---:|
| HotpotQA / Gemma | scalar | 0 | 0.988 | 1.000 (off) | 1.000 (off) |
| GIST | scalar | 0 | 0.994 | 1.000 (off) | 1.000 (off) |
| Synthetic dominant4 | scalar | 1 | 1.000 | 0.592–0.669 | 0.669–0.729 |
| HotpotQA / Gemma | SIMD | 0 | 0.988 | 1.000 (off) | 1.000 (off) |
| GIST | SIMD | 0 | 0.994 | 1.000 (off) | 1.000 (off) |
| Synthetic dominant4 | SIMD | 1 | 1.000 | 0.738–0.808 | 0.767–0.875 |

## Fixed four-key comparison

Four keys are a predeclared sweep setting, not a setting selected after observing
the held-out results. These whole-query ratios include ordinary survivor
collection, scoring and heap work. They do not isolate the cost of the bound.

| Corpus | Scorer | Held-out median on/off ratios, three forks | Held-out p95 on/off ratios, three forks |
|---|---|---|---|
| HotpotQA / Gemma | scalar | 1.141, 1.159, 1.152 | 1.069, 1.156, 1.116 |
| GIST | scalar | 1.208, 1.221, 1.222 | 1.216, 1.215, 1.239 |
| Synthetic dominant4 | scalar | 0.217, 0.250, 0.242 | 0.220, 0.240, 0.254 |
| HotpotQA / Gemma | SIMD | 1.531, 1.532, 1.413 | 1.519, 1.523, 1.436 |
| GIST | SIMD | 1.474, 1.470, 1.434 | 1.483, 1.411, 1.473 |
| Synthetic dominant4 | SIMD | 0.443, 0.433, 0.387 | 0.440, 0.446, 0.393 |

Untimed four-key counters for held-out queries in fork 0 match between scalar and
SIMD. Attempts count only actual lower-bound calls after the heap fills. Fully
rejected batches do not call the full scorer, so batch occupancy below describes
nonempty scored batches, not all input batches.

| Corpus | Bounds attempted | Rejected | Full scores | Mean nonempty batch size |
|---|---:|---:|---:|---:|
| HotpotQA / Gemma | 24,151 | 0 | 27,141 | 43.64 |
| GIST | 320,327 | 8 | 323,519 | 62.24 |
| Synthetic dominant4 | 174,184 | 172,722 | 4,662 | 9.05 |

The synthetic control rejects 99.16% of attempted bounds and avoids 97.37% of
baseline full scores. GIST rejects only 0.0025% of attempted bounds in this
held-out half. Neither percentage is a hardware-independent break-even rule.

## Failures retained

The first export's manifest reused `queries` for a count and file descriptor;
preflight refused it before any JVM measurement. The corrected export has
identical vector-file and selection hashes. The first measured attempt then
stopped at GIST/SIMD, 32 keys, query 11: ordinal 9363's score differed by one ULP
between off/on while its rank stayed unchanged. A standalone diagnostic also
changed distance bits between cold and hot tiers. No completed summary was
produced from that partial run.

[Issue #260](https://github.com/integrallis/vectors/issues/260) and
[PR #261](https://github.com/integrallis/vectors/pull/261) repair the unordered
batch-L2 reduction. Four array/segment regressions failed before and passed after.
The corrected matrix restarts all forks with unchanged inputs, budgets, selection
rule and strict parity checks. Original partial records, stderr and failed test
logs remain in the [evidence directory](evidence/2026-12-27-harmony-payoff/).
The two attempts are not a controlled performance comparison of the reduction fix.

## Inspect and regenerate

[Evidence](evidence/2026-12-27-harmony-payoff/) retains the exact input selection,
source/runtime fingerprints, raw per-query latency/count/ID/score records, routing
and trained-metadata fingerprints, build/metadata preparation time and bytes,
survivor-batch histograms, JVM stderr and resource observations. Raw JSONL is
losslessly gzip-compressed; the verifier checks the original uncompressed digest.
Input vectors and dependency jars are not vendored. No raw source text is copied.

```sh
python3 scripts/ivf-qualification/summarize_harmony.py \
  scripts/ivf-qualification/evidence/2026-12-27-harmony-payoff/attempt-v3
```

The regenerated JSON is byte-identical to the retained `summary.json`. Failed,
incomplete, duplicate, corrupted, mismatched-backend and parity-changing evidence
is rejected. CI checks the verifier and runs the actual Java harness on tiny
scalar/SIMD fixtures; those fixtures do not count as performance qualification.

## What remains for #259

This is a completed first slice, **not closure of #259**. Query-adaptive policies,
variance-based/per-cluster selection, query shifts, rotation/permutation and
dominant-coordinate/noise sweeps, independent k/nprobe budgets, mapped storage
and cold-page-cache runs, and dedicated-host qualification remain. Implementation
cost profiling and optimizations belong to [#262](https://github.com/integrallis/vectors/issues/262).
The results above preserve the existing disabled default and do not claim that
no real workload could ever benefit.
