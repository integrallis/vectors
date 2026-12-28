# Selected-column experiment provenance

The selected-column protocol was committed as893ab2ca before any second-experiment
timings. Before measurement, that commit and the implementation were rebased onto
merged main0e1654d8, producing protocolbe1fbb26 and measured source38ef1490.
The exact source is retained remotely on measure/262-harmony-columns-frozen-v1.

All preflight directories are retained. They are correctness checks on development
source, not independently frozen performance measurements:

- columns-smoke-v1 and columns-smoke-scalar-v1: initial exact-bound/search smoke.
- columns-smoke-v2: adds logical versus padded physical-work accounting.
- columns-smoke-v3 and columns-smoke-scalar-v3: add invalid-layout/metric/query/key
  checks; runtime full-scorer widths256 and0 respectively.
- columns-smoke-128-v3: mistakenly supplied the ignored vectors.maxVectorBits
  property. Runtime records show256, so this is NOT128-bit evidence. It is retained.
- columns-smoke-128-v4: correct vectors.maxBits=128; asserts and records128 for
  full scoring. The separate column SIMD still intentionally uses Float128 and
  Double256 as declared before timings. Do not conflate these widths.
- kernels-after-columns-v1: the original experiment's smoke after shared harness
  generalization. The original retained complete summary also reproduced byte-for-byte.

27Python checks passed. Runtime JAR/Spotless/workflow checks passed. PR265 at
measured38ef1490 passed all7CIchecks; the column smoke steps ran successfully on
ARM, x86-128 and forced scalar. CI correctness establishes no ARM latency claim.

columns-attempt-v1 reuses the exact first-experiment inputs-v1 exports and hashes.
No dataset download, input reselection or performance-driven retry occurred.
The measured checkout remained clean and unmodified throughout the matrix.
Every fixed setting is retained; shared-workstation observations do not qualify a
default change or general production speed claim.

The complete matrix ran2026-12-28T16:33:10Z–16:57:02Z:24JVMs,225,000 timed
queries and36,000 separate profiles. All exact IDs/score bits, candidate/rejection
accounting, source/runtime/input hashes and cross-fork signatures passed. Compressed
JSONL files retain original decompressed bytes and their recorded hashes. Regenerate
the summary with summarize_kernels.py; CI compares it byte-for-byte.

After measurement, review added smoke-only checks for actual subnormal differences,
float subtraction overflow and exact converted squares BEFORE the final conservative
allowance. Extreme bound cases now also use zero/negative-maximum queries.
columns-numerics-v5, columns-numerics-scalar-v5 and columns-numerics-128-v5 all passed.
No measured kernel or search path changed; no performance rerun occurred. Later
review and CI commits need not equal the explicitly retained measured commit.
