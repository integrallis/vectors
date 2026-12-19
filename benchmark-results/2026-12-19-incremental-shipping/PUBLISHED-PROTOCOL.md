# Published-vector transport parity (registered before execution)

Use the cached ANN-Benchmarks GloVe-100-angular and Fashion-MNIST-784-euclidean HDF5 files.
Their source hashes are already pinned in scripts/search-performance/evidence/vps-20261003/
published-inputs.json: GloVe 544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4;
Fashion 7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07.
Refuse mismatches; do not silently update pins. Source URLs are https://ann-benchmarks.com/
glove-100-angular.hdf5 and https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5.

For each fixture use the first 4,098 train vectors and first 64 test vectors in original order.
Populate one persistent FLAT producer with rows 0..4095, IDs doc-<row>, text recording the row ID,
no extra metadata; use COSINE for GloVe and EUCLIDEAN for Fashion. Ship the same committed
generation through both legacy and incremental transports backed by separate HeapStorageBackends.
Run initial publication, append row 4096, replace doc-2048 with row 4097, then delete doc-1365.
After every state reconstruct both followers in fresh roots. Compare every document field/vector,
and record all 64 top-10 ranked IDs and exact float score bits for producer and both followers.
Every row must match; no tolerance, query selection, or aggregate-only parity check.

This qualifies exact transport reconstruction on two published vector subsets, not retrieval
quality, model quality, full-dataset recall or latency. Do not use the published neighbors table
as ground truth for the truncated corpus. Synthetic byte reductions remain separately reported.
No extra provider resources or network download are needed. Use existing JDK/bench dependencies,
maximum 2 GiB heap. Record full source SHA, input hashes, command/runtime/hardware and raw rankings.
Freeze the instrument before execution; preserve all failures. Abort on input mismatch, incomplete
rankings, any content/score mismatch or execution beyond 15 minutes.
