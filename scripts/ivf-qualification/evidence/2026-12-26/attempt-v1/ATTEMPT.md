The first attempt used candidate b72c806425f5a4ff9c54bad8056b6a5453683b25.
All 400 SIFT-small on/off pruning neighbor comparisons completed, with raw counts
and timings retained. The process returned status 1 because macOS time -l could
not read kern.clockrate inside the sandbox. This is an instrumentation restriction,
not a correctness failure. Nothing was overwritten or tuned. Attempt v2 repeats
the unchanged frozen protocol with the resource-counter permission granted.
Do not treat this partial attempt as completed persistent-open qualification.
