# Exact bound arithmetic for the selected-column prototype

The reference is `DimensionAnalysis.partialSquaredDistanceLowerBound`. This
experiment preserves its arithmetic rather than deriving a looser replacement.

For each candidate, visit the selected dimensions in the original order. Subtract
query and candidate in binary32, then convert the rounded difference to binary64.
Conversion is exact for every finite binary32 value. Its square is also exactly
representable in binary64: a binary32 significand has at most 24 bits, so the
product needs at most 48 bits; the binary32 exponent range, including subnormals,
fits the binary64 product exponent range. The vector code uses separate multiply
and add operations, with no FMA or cross-lane reduction. After each addition it
applies precisely the reference `max(0, nextDown(sum))`.

Each sum is nonnegative or NaN. Positive binary64 encodings increase in numerical
order, so subtracting one from the bit representation returns the previous
representable value. This includes positive infinity to `Double.MAX_VALUE` and
`Double.MIN_VALUE` to positive zero. The vector implementation applies this only
where the sum is positive, explicitly returns positive zero for either signed
zero, and leaves NaNs as NaNs. Negative sums are outside this helper's precondition.
Canonical double-bit comparisons in the smoke test match `Math.max(0,
Math.nextDown(sum))`, including exceptional values. No NaN payload equality is
claimed or needed for pruning.

Therefore each lane has the same accumulated value as the reference after every
selected dimension, by induction. The unchanged
`conservativeSquaredDistanceBound` then receives the same value and dimension.
If float subtraction overflows or an input is nonfinite, the same infinity/NaN
operations and final bound handling apply. Smoke checks cover these cases as well
as normal/subnormal differences. The production strict rejection comparison and
reference full scorer are unchanged, preserving tie handling and final score bits.

Lanes represent independent candidates, never dimensions being reduced together.
Partition columns have four-row padding. Extra lanes are computed but never used
as candidates; valid lanes are unaffected. The cache covers one ordinary 64-row
partition batch, with independent query-local packed keys and bound storage.
The production heap is updated only after a complete batch, so either every row
in that batch receives a bound call or none do. Thus scalar physical coordinate
counts equal logical counts; SIMD adds at most three padded rows per scanned
partition tail. Instrumented counts are collected in a separate pass.

The correctness checks include 40,000 independent downward-operation lanes;
32/33/960/961 dimensions; 65/66-row partition tails; 1/2/3/4/5/8/16/32 keys;
sequential and permuted calls; independent queries; and actual IVF searches with
ties. Direct vector differences and binary64 products are checked against scalar
arithmetic for subnormal differences and float subtraction overflow, before the
final conservative allowance can hide tiny differences. Extreme bound cases use
random, zero and negative-maximum queries. These extra smoke assertions were
added after the measurement; the measured kernel was unchanged.
Invalid spill, missing membership/keys, different keys, metric and query
dimension are rejected. CI exercises ARM, x86-128 full scoring and forced scalar;
the column kernel's explicit Float128/Double256 widths are reported separately.
