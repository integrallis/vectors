# Preflight failure before any timing

Source c800e8dd. Input export completed, but the manifest's `queries` key was
used for both a row count and a file descriptor. The runner refused the manifest
with `ValueError: 100 frozen queries required` before creating an attempt
directory, compiling Java or launching any search. No timing observation exists
for this preflight. `inputs-v1` is retained unchanged.

Correction: store count as `query_count`, keep the query artifact under `queries`,
and test both the count/file distinction and digest rejection. Re-export the
same frozen inputs to `inputs-v2`; no selection, parameters or thresholds change.
