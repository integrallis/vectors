# Corrected attempt after the numerical gate stopped v2

Attempt-v2 used source 7dc759401478be040f3296cab0e1bfd3f089a2e7 with production
code from 61a340b5. It stopped at GIST SIMD, 32 keys, query 11, pass 0, rank 8:
ordinal 9363 had score bits -1097857928 off and -1097857929 on. Five direct
reproduction searches retained the same one-ULP mismatch with unchanged IDs.
A scorer-only experiment changed positive distance bits 1049625719 cold to
1049625720 hot. Raw partial records, stderr and FAILED remain in attempt-v2.

Issue #260 / PR #261 replace ten unordered batch-L2 lane reductions with the
existing fixed-order helper, for both arrays and MemorySegments. Four independent
regression cases failed before and passed after; complete core/IVF and selected
database checks passed. The harness branch merges that exact prerequisite.

Attempt-v3 starts the entire matrix again, with identical input files in inputs-v2,
unchanged sampling, query split, key counts, budgets, warmups/passes, fork count
and policy threshold. It adds runtime-width/metadata hashes and clearer failure
messages outside timed regions. It does not relax parity or discard v2.
The correction can change rounding and training details; v2/v3 timings are not
a controlled performance comparison of the reduction fix.
