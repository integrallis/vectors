# Local append-cost rejection probe

This is a shared-workstation diagnostic, not the isolated-host qualification
required by PROTOCOL.md. It can reject a candidate for further design work; it
cannot approve one for shipping or establish a portable performance claim.

Hypothesis: the full reachability traversal after every in-place append may undo
the benefit of keeping a mutable graph and reusable locks/executor. Measure the
actual overload used for this case, not the convenience overload that allocates
all locks afresh. No other local build or experiment may run during the probe.

Frozen inputs: existing GloVe-100-angular cache and SHA-256 from PROTOCOL.md;
first 8,192 and 65,536 training rows as base graphs, followed by 1, 32 or 1,024
new rows. Cosine, M=16, efConstruction=100, seed=7, four workers. Baseline builder
is generated unchanged from 6f6b2961, apart from its class name. Candidate
production code is ecc38e54. No provider resource or download is needed.

Two fresh JVMs, 2 GiB heap, default Vector API. Within each JVM/size, construct
one baseline graph, repair it outside timing, and record its graph hash. Every
arm starts from an exact clone of this same connected graph with capacity for
the appended rows. Allocate shared locks/executor outside timing for both arms.
Run one ABBA warmup cycle, then three recorded ABBA cycles per append size.
A is the baseline builder; B is the candidate. Time only appendInPlace, including
its normal scratch allocation, insertion and final graph maintenance. Keep setup,
warmup and measurement rows separately. Inspect resulting reachability outside
timing. The whole probe stops at 15 minutes per JVM or on any input mismatch or
candidate structural failure. No failed or noisy rows may be dropped.

Predeclared diagnostic rejection: if the candidate median is at least twice the
baseline median for the same size/append cell in both forks, stop advancing this
candidate and redesign the append path. This coarse local rejection does not
waive the original isolated construction/append gate if it is not triggered.
Preserve raw timings and graph-health data; report the shared-host limitation.
