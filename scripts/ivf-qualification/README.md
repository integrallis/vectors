# IVF qualification protocol — frozen before the first run

The separate [HARMONY payoff protocol](HARMONY-PROTOCOL.md) and
[retained results](HARMONY-RESULTS.md) track issue #259.
It retains this report's negative results and the disabled default. Its first
slice tests fixed key counts and calibration-only index selection; query-time
adaptation and mapped/cold-cache qualification remain outstanding.

Run its bounded harness checks after building the core/storage/quantization/IVF jars:

```sh
python3 -m unittest discover -s scripts/ivf-qualification -p 'test_*.py'
python3 scripts/ivf-qualification/check_harmony_java.py --java /path/to/jdk25/bin/java
```

Prepare cached inputs (requires `h5py` only for the local HDF5 export), then run
from a committed clean checkout. Neither command downloads inputs. Existing output
directories are refused. The full run uses three forks per scorer and corpus.

```sh
python3 scripts/ivf-qualification/prepare_harmony.py \
  --gist /cache/gist-960-euclidean.hdf5 --hotpot /cache/hotpotqa.json \
  --embeddings /cache/8abc2805873cd76c6771768874f08411.vec --output /new/inputs
python3 scripts/ivf-qualification/run_harmony.py --repo "$PWD" \
  --inputs /new/inputs --java /path/to/jdk25/bin/java \
  --slf4j /cache/slf4j-api-2.0.20.jar --output /new/attempt
python3 scripts/ivf-qualification/summarize_harmony.py /new/attempt
```

## Historical #249/#250 protocol

Baseline: Vectors 0.1.49 source (`b53890c6746de052a8b4b187bbdbee4c49a9dbf8`,
release metadata branch; production code matches tag v0.1.49). Candidate: the commit
containing this protocol and the #249/#250 implementation. Runtime jars, Java,
scripts and inputs are hashed before execution and checked again at completion.

Inputs already retained in the workspace: SIFT-small's full 10,000 base vectors
and first 100 queries, and the first 10,000 Fashion-MNIST training vectors and
first 100 held-out test vectors from ANN Benchmarks. Fashion results describe this
subset, not the full dataset. No input selection follows observed results.

Fixed parameters: EUCLIDEAN, 64 centroids, 20 training iterations, seed 42,
top-10, nprobe 8 and 16 for pruning; keys dimension/8 and dimension/4. Identical
centroids and ranked neighbor IDs are required with pruning on/off. Record full
scores, pruned candidates, exact brute-force recall and build time. Three query
warmup passes precede diagnostics; per-query arm order alternates. Retain every
query's IDs and counts. No speed/default decision follows from count reduction.

Persistent open: baseline writes one fixture per corpus and IVF-flat/IVF-PQ.
PQ uses 16 subspaces, 16 centroids and rescore factor 4. Both runtimes open the
same encoded generation at nprobe 8 and over-query 1. Three alternating fresh-JVM
pairs; each JVM opens twice. Record first/repeated-open nanoseconds, retained heap
after requested GC, query median/p95 after three warmup passes, and macOS time -l
peak RSS/page faults. All 100 ranked neighbor lists must agree across both arms
and opens. JVM heap bounds: 128 MiB initial / 2 GiB maximum.

These are bounded diagnostics on a shared workstation. The first open is JVM-cold,
not OS-page-cache-cold. GC heap deltas and whole-process RSS are observations, not
allocation counts. No dedicated-host speed claim or enabled pruning default is
qualified here. Retain failures, stop at the first failure, do not overwrite an
attempt, and do not change the protocol or repeat until green. A code correction
requires a new named attempt with the reason recorded. Each subprocess has a
10-minute timeout; compilation has a 1-minute timeout.

Run after required correctness/build gates, with committed clean source trees:

```sh
python3 scripts/ivf-qualification/run.py --baseline /path/to/baseline \
  --candidate /path/to/candidate --workspace /path/to/java-ai \
  --java /path/to/jdk25/bin/java --output /path/to/new-attempt
```

The protocol does not download data or provision infrastructure. Dedicated-host
cold-cache/latency qualification remains separately identifiable; results must
retain null or negative findings, and must not be advertised as speedups from
this shared-host run.

## Bound implementation experiment (#262)

[Protocol](KERNEL-PROTOCOL.md), [results and limits](KERNEL-RESULTS.md), and
[all fixed-setting ratios](KERNEL-TABLE.md). This is an experimental heap-only
comparison around the unchanged production search. It changes no default.

After building core/storage/quantization/IVF classes, run the bounded correctness
checks without datasets. The smoke command also checks that the requested scorer
really loaded; CI exercises ARM, x86-128 and forced scalar.

```sh
python3 -m unittest discover -s scripts/ivf-qualification -p 'test_*.py'
python3 scripts/ivf-qualification/run_kernels.py smoke --output /path/to/new-smoke
```

The input exporter uses the existing cached SIFT/Fashion inputs and #259's frozen
GIST/synthetic exports. Paths are explicit in the runner; no downloads occur.
Commit source before measuring, build the four runtime JARs, and run one new
attempt. Do not run another build or edit that checkout during measurement.

```sh
python3 scripts/ivf-qualification/run_kernels.py prepare \
  --workspace /path/to/java-ai --output /path/to/new-inputs
python3 scripts/ivf-qualification/run_kernels.py measure \
  --java /path/to/jdk25/bin/java --inputs /path/to/new-inputs \
  --output /path/to/new-attempt
```

Regenerate the retained summary without running inference or timing again:

```sh
python3 scripts/ivf-qualification/summarize_kernels.py \
  scripts/ivf-qualification/evidence/2026-12-28-harmony-kernels/attempt-v1 \
  > /path/to/regenerated-summary.json
cmp /path/to/regenerated-summary.json \
  scripts/ivf-qualification/evidence/2026-12-28-harmony-kernels/attempt-v1/summary.json
```

The exact measured source is retained on `measure/262-harmony-frozen-v1`. Later
validation hardening adds archive integrity and cross-fork checks; the original
summary regenerates byte-for-byte. This slice leaves the remaining #262 experiments
open, including transposed candidate SIMD, progressive rejection and mapped storage.

## Selected columns across candidates (#262, second experiment)

[Frozen protocol](COLUMN-PROTOCOL.md), [numerical argument](COLUMN-NUMERICS.md),
[results and limitations](COLUMN-RESULTS.md), and [all fixed settings](COLUMN-TABLE.md).
Five arms reuse the same ordinary IVF scan: OFF, current bound, row-major selected
sidecar, scalar columns, and SIMD columns. The last arm uses Float128 subtraction
followed by Double256 accumulation across four candidates, independently of the
full scorer's active width. Forced-scalar mode runs both column arms as scalar.
Column payload includes padding; ordinal maps are reported separately. Object
headers and array references are additional. Untimed profiles distinguish logical
coordinates from padded SIMD-lane work; timed queries contain neither counter.

```sh
python3 scripts/ivf-qualification/run_kernels.py smoke --experiment columns \
  --output /path/to/new-column-smoke
python3 scripts/ivf-qualification/run_kernels.py measure --experiment columns \
  --java /path/to/jdk25/bin/java --inputs /path/to/first-slice-inputs \
  --output /path/to/new-column-attempt
```

The same clean-checkout, no-concurrent-build and evidence-retention rules apply.
This heap-only prototype requires unique complete partition membership and does
not support spill, persistence, updates or concurrent profiling. Production APIs,
defaults and full scoring are unchanged. Progressive rejection, candidate ordering
and mapped storage remain separate experiments.

All 24 measured JVMs passed exact parity. Columns reduced current-bound overhead,
but no real-data configuration beat OFF at median and p95 in every fork. Keep the
default off; retain the synthetic benefit and SIMD allocation variability as
separate findings. Regenerate the column archive with `summarize_kernels.py` using
`evidence/2026-12-28-harmony-columns/attempt-v1`; it identifies the experiment from
its receipt. The measured source is on `measure/262-harmony-columns-frozen-v1`.

## Home-path redaction (2027-01-01)

On 2027-01-01 the operator's home directory was replaced with `~` in the retained evidence
(`scripts/check_home_paths.py scrub`); nothing else in any file changed. The affected files'
bytes therefore differ from what the runs originally wrote, and the committed hashes that cover
them were updated to the redacted bytes:

- `evidence/2026-12-27-harmony-payoff/ARCHIVE.json`: `archive_sha256` and `uncompressed_sha256`
  of the five `tier-*.log.gz` logs (recompressed after the redaction).
- `evidence/2026-12-28-harmony-kernels/ARCHIVE.json`: `sha256` and `bytes` of
  `attempt-v1/run.json`, `smoke-v1/run.json`, `smoke-v2/run.json` and `smoke-scalar-v2/run.json`.

The `source_runtime_inputs_sha256` maps inside each `run.json` were left as recorded. They hash
files as they were on the run host, outside this repository, so the redacted copies committed here
(`evidence/2026-12-27-harmony-payoff/manifest.json`,
`evidence/2026-12-28-harmony-kernels/inputs-manifest.json`,
`evidence/2026-12-28-harmony-columns/inputs-manifest.json`) no longer hash to the value recorded
for their original. Every summary above still regenerates byte-for-byte.
