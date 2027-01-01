/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.integrallis.vectors.core;

import static com.integrallis.vectors.core.PanamaVectorUtilSupport.FLOAT_SPECIES;
import static com.integrallis.vectors.core.PanamaVectorUtilSupport.fma;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorShuffle;

/**
 * Opt-in Panama provider whose float scores are bit-identical in every JIT tier (#237), selected
 * with {@code -Dvectors.deterministicScores=true}.
 *
 * <p>The default {@link PanamaVectorUtilSupport} reduces float accumulators with {@code
 * reduceLanes(ADD)}, whose lane order is the JIT tier's choice: the interpreter and C1 sum lanes in
 * sequence, C2 uses a tree, so one unchanged vector pair can score one ULP apart on its first and
 * later calls. This provider replaces every default method that reaches such a reduction and sums
 * lanes in a fixed split-half order instead (lane {@code i} with lane {@code i + length/2},
 * recursively), written as whole-vector rotate-and-add steps down to four lanes and then constant
 * lane reads. Everything else, including the integer, packed int4, binary and GGUF kernels, is
 * delegated to the default provider unchanged.
 *
 * <p>The bits are stable across JIT tiers. They still depend on the vector width ({@code
 * -Dvectors.maxBits}) and the CPU, as the default's do.
 *
 * <p>It costs speed. On a dedicated Hetzner ccx33 (AMD EPYC-Milan), against two builds of main with
 * 15 JMH forks per arm:
 *
 * <ul>
 *   <li>the fused {@code batchDotProduct} took 1.24x main's time at dim=128 and 1.04x at dim=768;
 *   <li>cosine was slower only at dims 384 and 768, by up to 6.8%;
 *   <li>dot was 3.5-6.6% slower at dims 100-768;
 *   <li>L2 was slower only at dim=100.
 * </ul>
 *
 * <p>The extra {@code -D} option on the opt-in forks was not equalized. It is the same
 * command-line-length confound the benchmark otherwise removes, so part of the smaller figures may
 * be that bias. See {@code benchmark-results/2026-12-30-score-reduction-order/}. Use this provider
 * where cold and warm calls must return the same bits, such as score-parity qualification and
 * reproducible ranking tests.
 *
 * <p>{@code FloatReductionOrderStructureTest} refuses any path from this class's public surface to
 * a float {@code reduceLanes}, and {@code ScoreTierStabilityTest} checks the cold and hot bits.
 */
final class DeterministicPanamaVectorUtilSupport implements VectorUtilSupport {

  /**
   * The default kernels, used unchanged for every method this class does not replace. Composition
   * rather than inheritance keeps {@link PanamaVectorUtilSupport} final and byte-for-byte main's
   * class, so the default path compiles exactly as before.
   */
  private final PanamaVectorUtilSupport defaults = new PanamaVectorUtilSupport();

  DeterministicPanamaVectorUtilSupport() {}

  // Not delegated: the default's two-array form calls its own unordered offset kernel.
  @Override
  public float squareDistance(float[] a, float[] b) {
    return squareDistance(a, 0, b, 0, a.length);
  }

  @Override
  public float squareDistance(float[] a, int aOffset, float[] b, int bOffset, int length) {
    int i = 0;
    float res = 0f;

    if (length > 2 * FLOAT_SPECIES.length()) {
      int limit = FLOAT_SPECIES.loopBound(length);
      res += squareDistanceBody(a, aOffset, b, bOffset, limit);
      i += limit;
    }

    // Scalar tail
    for (; i < length; i++) {
      float diff = a[aOffset + i] - b[bOffset + i];
      res += diff * diff;
    }
    return res;
  }

  private float squareDistanceBody(float[] a, int aOffset, float[] b, int bOffset, int limit) {
    FloatVector acc1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector acc2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector acc3 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector acc4 = FloatVector.zero(FLOAT_SPECIES);
    int unrolledLimit = limit - 3 * FLOAT_SPECIES.length();
    int i = 0;

    for (; i < unrolledLimit; i += 4 * FLOAT_SPECIES.length()) {
      FloatVector diff1 =
          FloatVector.fromArray(FLOAT_SPECIES, a, aOffset + i)
              .sub(FloatVector.fromArray(FLOAT_SPECIES, b, bOffset + i));
      acc1 = fma(diff1, diff1, acc1);

      FloatVector diff2 =
          FloatVector.fromArray(FLOAT_SPECIES, a, aOffset + i + FLOAT_SPECIES.length())
              .sub(FloatVector.fromArray(FLOAT_SPECIES, b, bOffset + i + FLOAT_SPECIES.length()));
      acc2 = fma(diff2, diff2, acc2);

      FloatVector diff3 =
          FloatVector.fromArray(FLOAT_SPECIES, a, aOffset + i + 2 * FLOAT_SPECIES.length())
              .sub(
                  FloatVector.fromArray(
                      FLOAT_SPECIES, b, bOffset + i + 2 * FLOAT_SPECIES.length()));
      acc3 = fma(diff3, diff3, acc3);

      FloatVector diff4 =
          FloatVector.fromArray(FLOAT_SPECIES, a, aOffset + i + 3 * FLOAT_SPECIES.length())
              .sub(
                  FloatVector.fromArray(
                      FLOAT_SPECIES, b, bOffset + i + 3 * FLOAT_SPECIES.length()));
      acc4 = fma(diff4, diff4, acc4);
    }

    for (; i < limit; i += FLOAT_SPECIES.length()) {
      FloatVector diff =
          FloatVector.fromArray(FLOAT_SPECIES, a, aOffset + i)
              .sub(FloatVector.fromArray(FLOAT_SPECIES, b, bOffset + i));
      acc1 = fma(diff, diff, acc1);
    }

    FloatVector res1 = acc1.add(acc2);
    FloatVector res2 = acc3.add(acc4);
    return fixedSum(res1.add(res2));
  }

  @Override
  public float cosine(float[] a, float[] b) {
    int i = 0;
    float sum = 0f;
    float norm1 = 0f;
    float norm2 = 0f;

    if (a.length >= 4 * FLOAT_SPECIES.length()) {
      // 4x unrolled main body: 12 independent FMA accumulators hide FMA latency on NEON/AVX.
      int limit = FLOAT_SPECIES.loopBound(a.length);
      return cosineBody4x(a, b, limit);
    } else if (a.length >= FLOAT_SPECIES.length()) {
      // Short vectors: single-accumulator vector body (no unroll), avoids unroll-prologue cost.
      int limit = FLOAT_SPECIES.loopBound(a.length);
      return cosineBody1x(a, b, limit);
    }

    // Scalar tail
    for (; i < a.length; i++) {
      sum = MathUtil.fma(a[i], b[i], sum);
      norm1 = MathUtil.fma(a[i], a[i], norm1);
      norm2 = MathUtil.fma(b[i], b[i], norm2);
    }

    return MathUtil.cosineFromNorms(sum, norm1, norm2);
  }

  @Override
  public float cosineQueryNorm(float[] a) {
    if (a.length < 4 * FLOAT_SPECIES.length()) {
      int i = 0;
      float norm = 0f;
      if (a.length >= FLOAT_SPECIES.length()) {
        FloatVector acc = FloatVector.zero(FLOAT_SPECIES);
        int limit = FLOAT_SPECIES.loopBound(a.length);
        for (; i < limit; i += FLOAT_SPECIES.length()) {
          FloatVector va = FloatVector.fromArray(FLOAT_SPECIES, a, i);
          acc = fma(va, va, acc);
        }
        norm = fixedSum(acc);
      }
      for (; i < a.length; i++) norm = MathUtil.fma(a[i], a[i], norm);
      return norm;
    }
    FloatVector n1_0 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1_1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1_2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1_3 = FloatVector.zero(FLOAT_SPECIES);
    int limit = FLOAT_SPECIES.loopBound(a.length);
    int i = 0;
    int lanes = FLOAT_SPECIES.length();
    int unrolledLimit = limit - 3 * lanes;

    for (; i < unrolledLimit; i += 4 * lanes) {
      FloatVector va0 = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector va1 = FloatVector.fromArray(FLOAT_SPECIES, a, i + lanes);
      FloatVector va2 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 2 * lanes);
      FloatVector va3 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 3 * lanes);

      n1_0 = fma(va0, va0, n1_0);
      n1_1 = fma(va1, va1, n1_1);
      n1_2 = fma(va2, va2, n1_2);
      n1_3 = fma(va3, va3, n1_3);
    }

    // Vector tail (1 lane-width at a time)
    for (; i < limit; i += lanes) {
      FloatVector va = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      n1_0 = fma(va, va, n1_0);
    }

    // Preparation runs once per query and may remain interpreted while the per-row cosine
    // kernel is compiled. Pin the reduction tree so cached norms do not depend on JIT tier.
    float norm = fixedSum(n1_0.add(n1_1).add(n1_2.add(n1_3)));
    for (; i < a.length; i++) norm = MathUtil.fma(a[i], a[i], norm);
    return norm;
  }

  @Override
  public float cosineWithNorms(float[] a, float[] b, float norm1, float norm2) {
    if (!supportsCosineNormReuse(a.length)) return cosine(a, b);
    // Match the long cosine loop and reduction tree, omitting the prepared norms.
    int limit = FLOAT_SPECIES.loopBound(a.length);
    FloatVector s0 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s3 = FloatVector.zero(FLOAT_SPECIES);
    int i = 0;
    int lanes = FLOAT_SPECIES.length();
    int unrolledLimit = limit - 3 * lanes;

    for (; i < unrolledLimit; i += 4 * lanes) {
      FloatVector va0 = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector vb0 = FloatVector.fromArray(FLOAT_SPECIES, b, i);
      FloatVector va1 = FloatVector.fromArray(FLOAT_SPECIES, a, i + lanes);
      FloatVector vb1 = FloatVector.fromArray(FLOAT_SPECIES, b, i + lanes);
      FloatVector va2 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 2 * lanes);
      FloatVector vb2 = FloatVector.fromArray(FLOAT_SPECIES, b, i + 2 * lanes);
      FloatVector va3 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 3 * lanes);
      FloatVector vb3 = FloatVector.fromArray(FLOAT_SPECIES, b, i + 3 * lanes);

      s0 = fma(va0, vb0, s0);
      s1 = fma(va1, vb1, s1);
      s2 = fma(va2, vb2, s2);
      s3 = fma(va3, vb3, s3);
    }

    // Vector tail (1 lane-width at a time)
    for (; i < limit; i += lanes) {
      FloatVector va = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector vb = FloatVector.fromArray(FLOAT_SPECIES, b, i);
      s0 = fma(va, vb, s0);
    }

    float sum = fixedSum(s0.add(s1).add(s2.add(s3)));
    for (; i < a.length; i++) {
      sum = MathUtil.fma(a[i], b[i], sum);
    }
    return MathUtil.cosineFromNorms(sum, norm1, norm2);
  }

  @Override
  public float cosineWithQueryNorm(float[] a, float[] b, float norm1) {
    if (a.length < 4 * FLOAT_SPECIES.length()) return cosine(a, b);
    int limit = FLOAT_SPECIES.loopBound(a.length);
    FloatVector s0 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s3 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_0 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_3 = FloatVector.zero(FLOAT_SPECIES);
    int i = 0;
    int lanes = FLOAT_SPECIES.length();
    int unrolledLimit = limit - 3 * lanes;

    for (; i < unrolledLimit; i += 4 * lanes) {
      FloatVector va0 = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector vb0 = FloatVector.fromArray(FLOAT_SPECIES, b, i);
      FloatVector va1 = FloatVector.fromArray(FLOAT_SPECIES, a, i + lanes);
      FloatVector vb1 = FloatVector.fromArray(FLOAT_SPECIES, b, i + lanes);
      FloatVector va2 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 2 * lanes);
      FloatVector vb2 = FloatVector.fromArray(FLOAT_SPECIES, b, i + 2 * lanes);
      FloatVector va3 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 3 * lanes);
      FloatVector vb3 = FloatVector.fromArray(FLOAT_SPECIES, b, i + 3 * lanes);

      s0 = fma(va0, vb0, s0);
      s1 = fma(va1, vb1, s1);
      s2 = fma(va2, vb2, s2);
      s3 = fma(va3, vb3, s3);
      n2_0 = fma(vb0, vb0, n2_0);
      n2_1 = fma(vb1, vb1, n2_1);
      n2_2 = fma(vb2, vb2, n2_2);
      n2_3 = fma(vb3, vb3, n2_3);
    }

    // Vector tail (1 lane-width at a time)
    for (; i < limit; i += lanes) {
      FloatVector va = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector vb = FloatVector.fromArray(FLOAT_SPECIES, b, i);
      s0 = fma(va, vb, s0);
      n2_0 = fma(vb, vb, n2_0);
    }

    float sum = fixedSum(s0.add(s1).add(s2.add(s3)));
    float norm2 = fixedSum(n2_0.add(n2_1).add(n2_2.add(n2_3)));
    for (; i < a.length; i++) {
      sum = MathUtil.fma(a[i], b[i], sum);
      norm2 = MathUtil.fma(b[i], b[i], norm2);
    }
    return MathUtil.cosineFromNorms(sum, norm1, norm2);
  }

  private float cosineBody4x(float[] a, float[] b, int limit) {
    FloatVector s0 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector s3 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1_0 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1_1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1_2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1_3 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_0 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_2 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2_3 = FloatVector.zero(FLOAT_SPECIES);
    int i = 0;
    int lanes = FLOAT_SPECIES.length();
    int unrolledLimit = limit - 3 * lanes;

    for (; i < unrolledLimit; i += 4 * lanes) {
      FloatVector va0 = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector vb0 = FloatVector.fromArray(FLOAT_SPECIES, b, i);
      FloatVector va1 = FloatVector.fromArray(FLOAT_SPECIES, a, i + lanes);
      FloatVector vb1 = FloatVector.fromArray(FLOAT_SPECIES, b, i + lanes);
      FloatVector va2 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 2 * lanes);
      FloatVector vb2 = FloatVector.fromArray(FLOAT_SPECIES, b, i + 2 * lanes);
      FloatVector va3 = FloatVector.fromArray(FLOAT_SPECIES, a, i + 3 * lanes);
      FloatVector vb3 = FloatVector.fromArray(FLOAT_SPECIES, b, i + 3 * lanes);

      s0 = fma(va0, vb0, s0);
      s1 = fma(va1, vb1, s1);
      s2 = fma(va2, vb2, s2);
      s3 = fma(va3, vb3, s3);
      n1_0 = fma(va0, va0, n1_0);
      n1_1 = fma(va1, va1, n1_1);
      n1_2 = fma(va2, va2, n1_2);
      n1_3 = fma(va3, va3, n1_3);
      n2_0 = fma(vb0, vb0, n2_0);
      n2_1 = fma(vb1, vb1, n2_1);
      n2_2 = fma(vb2, vb2, n2_2);
      n2_3 = fma(vb3, vb3, n2_3);
    }

    // Vector tail (1 lane-width at a time)
    for (; i < limit; i += lanes) {
      FloatVector va = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector vb = FloatVector.fromArray(FLOAT_SPECIES, b, i);
      s0 = fma(va, vb, s0);
      n1_0 = fma(va, va, n1_0);
      n2_0 = fma(vb, vb, n2_0);
    }

    return finishCosine(
        a,
        b,
        limit,
        fixedSum(s0.add(s1).add(s2.add(s3))),
        fixedSum(n1_0.add(n1_1).add(n1_2.add(n1_3))),
        fixedSum(n2_0.add(n2_1).add(n2_2.add(n2_3))));
  }

  /**
   * Single-accumulator body for short vectors, finished here rather than returned as an array: with
   * the fixed-order reductions inlined, a returned {@code float[3]} was no longer scalar-replaced
   * and {@code CosineAllocationTest} measured 32 bytes per call.
   */
  private float cosineBody1x(float[] a, float[] b, int limit) {
    FloatVector s = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n1 = FloatVector.zero(FLOAT_SPECIES);
    FloatVector n2 = FloatVector.zero(FLOAT_SPECIES);
    int lanes = FLOAT_SPECIES.length();
    for (int i = 0; i < limit; i += lanes) {
      FloatVector va = FloatVector.fromArray(FLOAT_SPECIES, a, i);
      FloatVector vb = FloatVector.fromArray(FLOAT_SPECIES, b, i);
      s = fma(va, vb, s);
      n1 = fma(va, va, n1);
      n2 = fma(vb, vb, n2);
    }
    return finishCosine(a, b, limit, fixedSum(s), fixedSum(n1), fixedSum(n2));
  }

  private static float finishCosine(
      float[] a, float[] b, int start, float sum, float norm1, float norm2) {
    for (int i = start; i < a.length; i++) {
      sum = MathUtil.fma(a[i], b[i], sum);
      norm1 = MathUtil.fma(a[i], a[i], norm1);
      norm2 = MathUtil.fma(b[i], b[i], norm2);
    }
    return MathUtil.cosineFromNorms(sum, norm1, norm2);
  }

  @Override
  public float dotProduct(MemorySegment a, MemorySegment b, int dimensions) {
    int i = 0;
    float res = 0f;

    if (dimensions > 2 * FLOAT_SPECIES.length()) {
      int limit = FLOAT_SPECIES.loopBound(dimensions);
      FloatVector acc1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc2 = FloatVector.zero(FLOAT_SPECIES);
      int unrolledLimit = limit - FLOAT_SPECIES.length();

      for (; i < unrolledLimit; i += 2 * FLOAT_SPECIES.length()) {
        long off1 = (long) i * Float.BYTES;
        long off2 = (long) (i + FLOAT_SPECIES.length()) * Float.BYTES;
        FloatVector va1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off1, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off1, ByteOrder.LITTLE_ENDIAN);
        acc1 = fma(va1, vb1, acc1);
        FloatVector va2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off2, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off2, ByteOrder.LITTLE_ENDIAN);
        acc2 = fma(va2, vb2, acc2);
      }

      for (; i < limit; i += FLOAT_SPECIES.length()) {
        long off = (long) i * Float.BYTES;
        FloatVector va =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off, ByteOrder.LITTLE_ENDIAN);
        acc1 = fma(va, vb, acc1);
      }
      res = fixedSum(acc1.add(acc2));
    }

    // Scalar tail
    for (; i < dimensions; i++) {
      float ai = a.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      float bi = b.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      res = MathUtil.fma(ai, bi, res);
    }
    return res;
  }

  @Override
  public float squareDistance(MemorySegment a, MemorySegment b, int dimensions) {
    int i = 0;
    float res = 0f;

    if (dimensions > 2 * FLOAT_SPECIES.length()) {
      int limit = FLOAT_SPECIES.loopBound(dimensions);
      FloatVector acc1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc4 = FloatVector.zero(FLOAT_SPECIES);
      int unrolledLimit = limit - 3 * FLOAT_SPECIES.length();

      // 4x unrolled for ILP (matches array squareDistance body)
      for (; i < unrolledLimit; i += 4 * FLOAT_SPECIES.length()) {
        long off1 = (long) i * Float.BYTES;
        long off2 = (long) (i + FLOAT_SPECIES.length()) * Float.BYTES;
        long off3 = (long) (i + 2 * FLOAT_SPECIES.length()) * Float.BYTES;
        long off4 = (long) (i + 3 * FLOAT_SPECIES.length()) * Float.BYTES;

        FloatVector diff1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off1, ByteOrder.LITTLE_ENDIAN)
                .sub(
                    FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off1, ByteOrder.LITTLE_ENDIAN));
        acc1 = fma(diff1, diff1, acc1);

        FloatVector diff2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off2, ByteOrder.LITTLE_ENDIAN)
                .sub(
                    FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off2, ByteOrder.LITTLE_ENDIAN));
        acc2 = fma(diff2, diff2, acc2);

        FloatVector diff3 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off3, ByteOrder.LITTLE_ENDIAN)
                .sub(
                    FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off3, ByteOrder.LITTLE_ENDIAN));
        acc3 = fma(diff3, diff3, acc3);

        FloatVector diff4 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off4, ByteOrder.LITTLE_ENDIAN)
                .sub(
                    FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off4, ByteOrder.LITTLE_ENDIAN));
        acc4 = fma(diff4, diff4, acc4);
      }

      // Vector tail: remaining full vectors
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        long off = (long) i * Float.BYTES;
        FloatVector diff =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off, ByteOrder.LITTLE_ENDIAN)
                .sub(FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off, ByteOrder.LITTLE_ENDIAN));
        acc1 = fma(diff, diff, acc1);
      }

      FloatVector r1 = acc1.add(acc2);
      FloatVector r2 = acc3.add(acc4);
      res = fixedSum(r1.add(r2));
    }

    // Scalar tail
    for (; i < dimensions; i++) {
      float ai = a.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      float bi = b.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      float diff = ai - bi;
      res += diff * diff;
    }
    return res;
  }

  @Override
  public float cosine(MemorySegment a, MemorySegment b, int dimensions) {
    int i = 0;
    float sum = 0f;
    float norm1 = 0f;
    float norm2 = 0f;

    int lanes = FLOAT_SPECIES.length();
    if (dimensions >= 4 * lanes) {
      // 4x unrolled: 12 independent FMA accumulators hide FMA latency — parity with the float[]
      // cosine path (cosineBody4x). 3 FMAs per lane-group (dot, ‖a‖², ‖b‖²).
      int limit = FLOAT_SPECIES.loopBound(dimensions);
      FloatVector s0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector s1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector s2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector s3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n1_0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n1_1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n1_2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n1_3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_3 = FloatVector.zero(FLOAT_SPECIES);
      int unrolledLimit = limit - 3 * lanes;

      for (; i < unrolledLimit; i += 4 * lanes) {
        long o0 = (long) i * Float.BYTES;
        long o1 = (long) (i + lanes) * Float.BYTES;
        long o2 = (long) (i + 2 * lanes) * Float.BYTES;
        long o3 = (long) (i + 3 * lanes) * Float.BYTES;
        FloatVector va0 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o0, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb0 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o0, ByteOrder.LITTLE_ENDIAN);
        FloatVector va1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o1, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o1, ByteOrder.LITTLE_ENDIAN);
        FloatVector va2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o2, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o2, ByteOrder.LITTLE_ENDIAN);
        FloatVector va3 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o3, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb3 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o3, ByteOrder.LITTLE_ENDIAN);
        s0 = fma(va0, vb0, s0);
        s1 = fma(va1, vb1, s1);
        s2 = fma(va2, vb2, s2);
        s3 = fma(va3, vb3, s3);
        n1_0 = fma(va0, va0, n1_0);
        n1_1 = fma(va1, va1, n1_1);
        n1_2 = fma(va2, va2, n1_2);
        n1_3 = fma(va3, va3, n1_3);
        n2_0 = fma(vb0, vb0, n2_0);
        n2_1 = fma(vb1, vb1, n2_1);
        n2_2 = fma(vb2, vb2, n2_2);
        n2_3 = fma(vb3, vb3, n2_3);
      }

      // Vector tail (1 lane-width at a time)
      for (; i < limit; i += lanes) {
        long off = (long) i * Float.BYTES;
        FloatVector va =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off, ByteOrder.LITTLE_ENDIAN);
        s0 = fma(va, vb, s0);
        n1_0 = fma(va, va, n1_0);
        n2_0 = fma(vb, vb, n2_0);
      }

      sum = fixedSum(s0.add(s1).add(s2.add(s3)));
      norm1 = fixedSum(n1_0.add(n1_1).add(n1_2.add(n1_3)));
      norm2 = fixedSum(n2_0.add(n2_1).add(n2_2.add(n2_3)));
    } else if (dimensions >= lanes) {
      // Short vectors: single-accumulator vector body (no unroll prologue cost).
      int limit = FLOAT_SPECIES.loopBound(dimensions);
      FloatVector vs = FloatVector.zero(FLOAT_SPECIES);
      FloatVector vn1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector vn2 = FloatVector.zero(FLOAT_SPECIES);
      for (; i < limit; i += lanes) {
        long off = (long) i * Float.BYTES;
        FloatVector va =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off, ByteOrder.LITTLE_ENDIAN);
        vs = fma(va, vb, vs);
        vn1 = fma(va, va, vn1);
        vn2 = fma(vb, vb, vn2);
      }
      sum = fixedSum(vs);
      norm1 = fixedSum(vn1);
      norm2 = fixedSum(vn2);
    }

    // Scalar tail
    for (; i < dimensions; i++) {
      float ai = a.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      float bi = b.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      sum = MathUtil.fma(ai, bi, sum);
      norm1 = MathUtil.fma(ai, ai, norm1);
      norm2 = MathUtil.fma(bi, bi, norm2);
    }

    return MathUtil.cosineFromNorms(sum, norm1, norm2);
  }

  @Override
  public float cosineWithQueryNorm(MemorySegment a, MemorySegment b, int dimensions, float norm1) {
    if (dimensions < 4 * FLOAT_SPECIES.length()) return cosine(a, b, dimensions);
    int i = 0;
    float sum = 0f;
    float norm2 = 0f;

    int lanes = FLOAT_SPECIES.length();
    if (dimensions >= 4 * lanes) {
      int limit = FLOAT_SPECIES.loopBound(dimensions);
      FloatVector s0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector s1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector s2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector s3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2_3 = FloatVector.zero(FLOAT_SPECIES);
      int unrolledLimit = limit - 3 * lanes;

      for (; i < unrolledLimit; i += 4 * lanes) {
        long o0 = (long) i * Float.BYTES;
        long o1 = (long) (i + lanes) * Float.BYTES;
        long o2 = (long) (i + 2 * lanes) * Float.BYTES;
        long o3 = (long) (i + 3 * lanes) * Float.BYTES;
        FloatVector va0 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o0, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb0 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o0, ByteOrder.LITTLE_ENDIAN);
        FloatVector va1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o1, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o1, ByteOrder.LITTLE_ENDIAN);
        FloatVector va2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o2, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o2, ByteOrder.LITTLE_ENDIAN);
        FloatVector va3 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, o3, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb3 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, o3, ByteOrder.LITTLE_ENDIAN);
        s0 = fma(va0, vb0, s0);
        s1 = fma(va1, vb1, s1);
        s2 = fma(va2, vb2, s2);
        s3 = fma(va3, vb3, s3);
        n2_0 = fma(vb0, vb0, n2_0);
        n2_1 = fma(vb1, vb1, n2_1);
        n2_2 = fma(vb2, vb2, n2_2);
        n2_3 = fma(vb3, vb3, n2_3);
      }

      // Vector tail (1 lane-width at a time)
      for (; i < limit; i += lanes) {
        long off = (long) i * Float.BYTES;
        FloatVector va =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, a, off, ByteOrder.LITTLE_ENDIAN);
        FloatVector vb =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, b, off, ByteOrder.LITTLE_ENDIAN);
        s0 = fma(va, vb, s0);
        n2_0 = fma(vb, vb, n2_0);
      }

      sum = fixedSum(s0.add(s1).add(s2.add(s3)));
      norm2 = fixedSum(n2_0.add(n2_1).add(n2_2.add(n2_3)));
    }

    // Scalar tail
    for (; i < dimensions; i++) {
      float ai = a.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      float bi = b.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      sum = MathUtil.fma(ai, bi, sum);
      norm2 = MathUtil.fma(bi, bi, norm2);
    }

    return MathUtil.cosineFromNorms(sum, norm1, norm2);
  }

  @Override
  public float sum(float[] vector) {
    int i = 0;
    float res = 0f;
    int limit = FLOAT_SPECIES.loopBound(vector.length);
    if (limit > 0) {
      FloatVector acc = FloatVector.zero(FLOAT_SPECIES);
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        acc = acc.add(FloatVector.fromArray(FLOAT_SPECIES, vector, i));
      }
      res = fixedSum(acc);
    }
    for (; i < vector.length; i++) {
      res += vector[i];
    }
    return res;
  }

  /**
   * SIMD 4-row-unrolled fused GEMV for dot product.
   *
   * <p>For each group of 4 rows the inner dimension loop loads one SIMD chunk of {@code query}
   * <em>once</em> and multiplies it with the corresponding chunk of all 4 rows simultaneously. This
   * cuts query memory traffic by 4× vs calling {@link #dotProduct} per row and saturates 4 FMA
   * execution ports with independent chains.
   *
   * <p>Rows that do not form a full group of 4 fall back to {@link #dotProduct}.
   */
  @Override
  public void matVecDot(float[] query, float[][] matrix, float[] out, int numRows) {
    int dim = query.length;
    int rowGroup = numRows & ~3;
    int limit = FLOAT_SPECIES.loopBound(dim);

    for (int r = 0; r < rowGroup; r += 4) {
      float[] r0 = matrix[r], r1 = matrix[r + 1], r2 = matrix[r + 2], r3 = matrix[r + 3];
      FloatVector acc0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc3 = FloatVector.zero(FLOAT_SPECIES);

      for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
        FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i);
        acc0 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, r0, i), acc0);
        acc1 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, r1, i), acc1);
        acc2 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, r2, i), acc2);
        acc3 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, r3, i), acc3);
      }

      float s0 = fixedSum(acc0);
      float s1 = fixedSum(acc1);
      float s2 = fixedSum(acc2);
      float s3 = fixedSum(acc3);

      // Scalar tail (remaining elements after SIMD loop bound)
      for (int i = limit; i < dim; i++) {
        float q = query[i];
        s0 = MathUtil.fma(q, r0[i], s0);
        s1 = MathUtil.fma(q, r1[i], s1);
        s2 = MathUtil.fma(q, r2[i], s2);
        s3 = MathUtil.fma(q, r3[i], s3);
      }

      out[r] = s0;
      out[r + 1] = s1;
      out[r + 2] = s2;
      out[r + 3] = s3;
    }

    // Tail rows (0–3 remaining)
    for (int r = rowGroup; r < numRows; r++) {
      out[r] = dotProduct(query, 0, matrix[r], 0, dim);
    }
  }

  /**
   * SIMD 4-row-unrolled fused GEMV for a flat row-major matrix. This is the dense-tensor variant of
   * {@link #matVecDot(float[], float[][], float[], int)} and avoids allocating per-row arrays when
   * the caller already stores rows contiguously.
   */
  @Override
  public void matVecDot(float[] query, float[] rowMajorMatrix, int rows, int cols, float[] out) {
    int rowGroup = rows & ~3;
    int limit = FLOAT_SPECIES.loopBound(cols);

    for (int r = 0; r < rowGroup; r += 4) {
      int base0 = r * cols;
      int base1 = base0 + cols;
      int base2 = base1 + cols;
      int base3 = base2 + cols;
      FloatVector acc0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc3 = FloatVector.zero(FLOAT_SPECIES);

      for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
        FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i);
        acc0 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, rowMajorMatrix, base0 + i), acc0);
        acc1 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, rowMajorMatrix, base1 + i), acc1);
        acc2 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, rowMajorMatrix, base2 + i), acc2);
        acc3 = fma(qv, FloatVector.fromArray(FLOAT_SPECIES, rowMajorMatrix, base3 + i), acc3);
      }

      float s0 = fixedSum(acc0);
      float s1 = fixedSum(acc1);
      float s2 = fixedSum(acc2);
      float s3 = fixedSum(acc3);

      for (int i = limit; i < cols; i++) {
        float q = query[i];
        s0 = MathUtil.fma(q, rowMajorMatrix[base0 + i], s0);
        s1 = MathUtil.fma(q, rowMajorMatrix[base1 + i], s1);
        s2 = MathUtil.fma(q, rowMajorMatrix[base2 + i], s2);
        s3 = MathUtil.fma(q, rowMajorMatrix[base3 + i], s3);
      }

      out[r] = s0;
      out[r + 1] = s1;
      out[r + 2] = s2;
      out[r + 3] = s3;
    }

    for (int r = rowGroup; r < rows; r++) {
      out[r] = dotProduct(query, 0, rowMajorMatrix, r * cols, cols);
    }
  }

  /**
   * Off-heap SIMD 4-row-unrolled fused GEMV for dot product. Mirrors {@link #matVecDot(float[],
   * float[][], float[], int)} exactly, but reads each of the 4 rows from a {@link MemorySegment}
   * (zero-copy mmap/off-heap slice) via {@code FloatVector.fromMemorySegment} instead of {@code
   * fromArray}. The query is still loaded once per 4-row group from the on-heap {@code float[]}, so
   * the segment-scoring path gets the same 4× query-load amortization as the {@code float[][]}
   * path.
   */
  @Override
  public void matVecDot(float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    int rowGroup = count & ~3;
    int limit = FLOAT_SPECIES.loopBound(dim);

    for (int r = 0; r < rowGroup; r += 4) {
      MemorySegment r0 = rows[r], r1 = rows[r + 1], r2 = rows[r + 2], r3 = rows[r + 3];
      FloatVector acc0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector acc3 = FloatVector.zero(FLOAT_SPECIES);

      for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
        long byteOff = (long) i * Float.BYTES;
        FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i);
        acc0 =
            fma(
                qv,
                FloatVector.fromMemorySegment(FLOAT_SPECIES, r0, byteOff, ByteOrder.LITTLE_ENDIAN),
                acc0);
        acc1 =
            fma(
                qv,
                FloatVector.fromMemorySegment(FLOAT_SPECIES, r1, byteOff, ByteOrder.LITTLE_ENDIAN),
                acc1);
        acc2 =
            fma(
                qv,
                FloatVector.fromMemorySegment(FLOAT_SPECIES, r2, byteOff, ByteOrder.LITTLE_ENDIAN),
                acc2);
        acc3 =
            fma(
                qv,
                FloatVector.fromMemorySegment(FLOAT_SPECIES, r3, byteOff, ByteOrder.LITTLE_ENDIAN),
                acc3);
      }

      float s0 = fixedSum(acc0);
      float s1 = fixedSum(acc1);
      float s2 = fixedSum(acc2);
      float s3 = fixedSum(acc3);

      // Scalar tail (remaining elements after SIMD loop bound)
      for (int i = limit; i < dim; i++) {
        float q = query[i];
        s0 = MathUtil.fma(q, r0.getAtIndex(ValueLayout.JAVA_FLOAT, i), s0);
        s1 = MathUtil.fma(q, r1.getAtIndex(ValueLayout.JAVA_FLOAT, i), s1);
        s2 = MathUtil.fma(q, r2.getAtIndex(ValueLayout.JAVA_FLOAT, i), s2);
        s3 = MathUtil.fma(q, r3.getAtIndex(ValueLayout.JAVA_FLOAT, i), s3);
      }

      out[r] = s0;
      out[r + 1] = s1;
      out[r + 2] = s2;
      out[r + 3] = s3;
    }

    // Tail rows (0-3 remaining)
    for (int r = rowGroup; r < count; r++) {
      out[r] = dotArraySeg(query, rows[r], dim, limit);
    }
  }

  private float dotArraySeg(float[] query, MemorySegment row, int dim, int limit) {
    FloatVector acc = FloatVector.zero(FLOAT_SPECIES);
    for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
      acc =
          fma(
              FloatVector.fromArray(FLOAT_SPECIES, query, i),
              FloatVector.fromMemorySegment(
                  FLOAT_SPECIES, row, (long) i * Float.BYTES, ByteOrder.LITTLE_ENDIAN),
              acc);
    }
    float s = fixedSum(acc);
    for (int i = limit; i < dim; i++) {
      s = MathUtil.fma(query[i], row.getAtIndex(ValueLayout.JAVA_FLOAT, i), s);
    }
    return s;
  }

  /**
   * Combines a per-row dot product and row norm with the shared query norm into a raw cosine value,
   * exactly matching the arithmetic of the per-row {@code cosine(float[], float[])} reference
   * ({@code (float)(dot / sqrt(qNorm2 * rowNorm2))}). A finite zero row or zero query has
   * similarity zero, identical to the per-row kernel.
   */
  private static float cosineValue(float dot, float qNorm2, float rowNorm2) {
    return MathUtil.cosineFromNorms(dot, qNorm2, rowNorm2);
  }

  /**
   * SIMD 4-row-unrolled fused cosine GEMV. The squared query norm {@code ‖query‖²} is computed ONCE
   * (single reduction over {@code query}); then each group of 4 rows loads one SIMD chunk of {@code
   * query} <em>once</em> and accumulates, for all 4 rows simultaneously, the dot product {@code
   * fma(qv, rowv, dot[r])} and the row norm {@code fma(rowv, rowv, rn[r])}. This mirrors {@link
   * #matVecDot(float[], float[][], float[], int)} but carries a second (row-norm) accumulator set
   * plus the single shared query norm, so non-normalized cosine collections get the same 4×
   * query-load amortization DOT/EUCLIDEAN already have.
   *
   * <p>Rows that do not form a full group of 4 fall back to a single-row fused pass sharing the
   * same {@code qNorm2}.
   */
  @Override
  public void batchCosine(float[] query, float[][] rows, float[] out, int count) {
    int dim = query.length;
    float qNorm2 = dotProduct(query, 0, query, 0, dim); // ‖query‖² — computed once for the batch
    int rowGroup = count & ~3;
    int limit = FLOAT_SPECIES.loopBound(dim);

    for (int r = 0; r < rowGroup; r += 4) {
      float[] r0 = rows[r], r1 = rows[r + 1], r2 = rows[r + 2], r3 = rows[r + 3];
      FloatVector d0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n3 = FloatVector.zero(FLOAT_SPECIES);

      for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
        FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i); // query chunk loaded ONCE
        FloatVector v0 = FloatVector.fromArray(FLOAT_SPECIES, r0, i);
        FloatVector v1 = FloatVector.fromArray(FLOAT_SPECIES, r1, i);
        FloatVector v2 = FloatVector.fromArray(FLOAT_SPECIES, r2, i);
        FloatVector v3 = FloatVector.fromArray(FLOAT_SPECIES, r3, i);
        d0 = fma(qv, v0, d0);
        d1 = fma(qv, v1, d1);
        d2 = fma(qv, v2, d2);
        d3 = fma(qv, v3, d3);
        n0 = fma(v0, v0, n0);
        n1 = fma(v1, v1, n1);
        n2 = fma(v2, v2, n2);
        n3 = fma(v3, v3, n3);
      }

      float dot0 = fixedSum(d0);
      float dot1 = fixedSum(d1);
      float dot2 = fixedSum(d2);
      float dot3 = fixedSum(d3);
      float rn0 = fixedSum(n0);
      float rn1 = fixedSum(n1);
      float rn2 = fixedSum(n2);
      float rn3 = fixedSum(n3);

      // Scalar tail (remaining elements after SIMD loop bound)
      for (int i = limit; i < dim; i++) {
        float q = query[i];
        float e0 = r0[i];
        dot0 = MathUtil.fma(q, e0, dot0);
        rn0 = MathUtil.fma(e0, e0, rn0);
        float e1 = r1[i];
        dot1 = MathUtil.fma(q, e1, dot1);
        rn1 = MathUtil.fma(e1, e1, rn1);
        float e2 = r2[i];
        dot2 = MathUtil.fma(q, e2, dot2);
        rn2 = MathUtil.fma(e2, e2, rn2);
        float e3 = r3[i];
        dot3 = MathUtil.fma(q, e3, dot3);
        rn3 = MathUtil.fma(e3, e3, rn3);
      }

      out[r] = cosineValue(dot0, qNorm2, rn0);
      out[r + 1] = cosineValue(dot1, qNorm2, rn1);
      out[r + 2] = cosineValue(dot2, qNorm2, rn2);
      out[r + 3] = cosineValue(dot3, qNorm2, rn3);
    }

    // Tail rows (0-3 remaining)
    for (int r = rowGroup; r < count; r++) {
      out[r] = cosineArrayRow(query, rows[r], qNorm2, limit, dim);
    }
  }

  private float cosineArrayRow(float[] query, float[] row, float qNorm2, int limit, int dim) {
    FloatVector dot = FloatVector.zero(FLOAT_SPECIES);
    FloatVector rn = FloatVector.zero(FLOAT_SPECIES);
    for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
      FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i);
      FloatVector rv = FloatVector.fromArray(FLOAT_SPECIES, row, i);
      dot = fma(qv, rv, dot);
      rn = fma(rv, rv, rn);
    }
    float d = fixedSum(dot);
    float n = fixedSum(rn);
    for (int i = limit; i < dim; i++) {
      float rv = row[i];
      d = MathUtil.fma(query[i], rv, d);
      n = MathUtil.fma(rv, rv, n);
    }
    return cosineValue(d, qNorm2, n);
  }

  /**
   * Off-heap SIMD 4-row-unrolled fused cosine GEMV. Mirrors {@link #batchCosine(float[], float[][],
   * float[], int)}, reading the 4 rows from {@link MemorySegment}s (zero-copy mmap/off-heap slices)
   * via {@code FloatVector.fromMemorySegment} instead of {@code fromArray}. The query is still an
   * on-heap {@code float[]} whose norm is computed once and whose SIMD chunk is loaded once per
   * 4-row group.
   */
  @Override
  public void batchCosine(float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    float qNorm2 = dotProduct(query, 0, query, 0, dim); // ‖query‖² — computed once for the batch
    int rowGroup = count & ~3;
    int limit = FLOAT_SPECIES.loopBound(dim);

    for (int r = 0; r < rowGroup; r += 4) {
      MemorySegment r0 = rows[r], r1 = rows[r + 1], r2 = rows[r + 2], r3 = rows[r + 3];
      FloatVector d0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n3 = FloatVector.zero(FLOAT_SPECIES);

      for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
        long byteOff = (long) i * Float.BYTES;
        FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i); // query chunk loaded ONCE
        FloatVector v0 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, r0, byteOff, ByteOrder.LITTLE_ENDIAN);
        FloatVector v1 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, r1, byteOff, ByteOrder.LITTLE_ENDIAN);
        FloatVector v2 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, r2, byteOff, ByteOrder.LITTLE_ENDIAN);
        FloatVector v3 =
            FloatVector.fromMemorySegment(FLOAT_SPECIES, r3, byteOff, ByteOrder.LITTLE_ENDIAN);
        d0 = fma(qv, v0, d0);
        d1 = fma(qv, v1, d1);
        d2 = fma(qv, v2, d2);
        d3 = fma(qv, v3, d3);
        n0 = fma(v0, v0, n0);
        n1 = fma(v1, v1, n1);
        n2 = fma(v2, v2, n2);
        n3 = fma(v3, v3, n3);
      }

      float dot0 = fixedSum(d0);
      float dot1 = fixedSum(d1);
      float dot2 = fixedSum(d2);
      float dot3 = fixedSum(d3);
      float rn0 = fixedSum(n0);
      float rn1 = fixedSum(n1);
      float rn2 = fixedSum(n2);
      float rn3 = fixedSum(n3);

      for (int i = limit; i < dim; i++) {
        float q = query[i];
        float e0 = r0.getAtIndex(ValueLayout.JAVA_FLOAT, i);
        dot0 = MathUtil.fma(q, e0, dot0);
        rn0 = MathUtil.fma(e0, e0, rn0);
        float e1 = r1.getAtIndex(ValueLayout.JAVA_FLOAT, i);
        dot1 = MathUtil.fma(q, e1, dot1);
        rn1 = MathUtil.fma(e1, e1, rn1);
        float e2 = r2.getAtIndex(ValueLayout.JAVA_FLOAT, i);
        dot2 = MathUtil.fma(q, e2, dot2);
        rn2 = MathUtil.fma(e2, e2, rn2);
        float e3 = r3.getAtIndex(ValueLayout.JAVA_FLOAT, i);
        dot3 = MathUtil.fma(q, e3, dot3);
        rn3 = MathUtil.fma(e3, e3, rn3);
      }

      out[r] = cosineValue(dot0, qNorm2, rn0);
      out[r + 1] = cosineValue(dot1, qNorm2, rn1);
      out[r + 2] = cosineValue(dot2, qNorm2, rn2);
      out[r + 3] = cosineValue(dot3, qNorm2, rn3);
    }

    // Tail rows (0-3 remaining)
    for (int r = rowGroup; r < count; r++) {
      out[r] = cosineSegRow(query, rows[r], qNorm2, limit, dim);
    }
  }

  private float cosineSegRow(float[] query, MemorySegment row, float qNorm2, int limit, int dim) {
    FloatVector dot = FloatVector.zero(FLOAT_SPECIES);
    FloatVector rn = FloatVector.zero(FLOAT_SPECIES);
    for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
      FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i);
      FloatVector rv =
          FloatVector.fromMemorySegment(
              FLOAT_SPECIES, row, (long) i * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
      dot = fma(qv, rv, dot);
      rn = fma(rv, rv, rn);
    }
    float d = fixedSum(dot);
    float n = fixedSum(rn);
    for (int i = limit; i < dim; i++) {
      float rv = row.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      d = MathUtil.fma(query[i], rv, d);
      n = MathUtil.fma(rv, rv, n);
    }
    return cosineValue(d, qNorm2, n);
  }

  // Same reduction and row grouping as the view-based kernel; only addressing differs.
  @Override
  public void batchCosineWithQueryNorm(
      float[] query,
      MemorySegment matrix,
      long[] offsets,
      int dim,
      float qNorm2,
      float[] out,
      int count) {
    int rowGroup = count & ~3;
    int limit = FLOAT_SPECIES.loopBound(dim);

    for (int r = 0; r < rowGroup; r += 4) {
      long o0 = offsets[r], o1 = offsets[r + 1], o2 = offsets[r + 2], o3 = offsets[r + 3];
      FloatVector d0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector d3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n0 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector n3 = FloatVector.zero(FLOAT_SPECIES);

      for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
        long byteOff = (long) i * Float.BYTES;
        FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i); // query chunk loaded ONCE
        FloatVector v0 =
            FloatVector.fromMemorySegment(
                FLOAT_SPECIES, matrix, o0 + byteOff, ByteOrder.LITTLE_ENDIAN);
        FloatVector v1 =
            FloatVector.fromMemorySegment(
                FLOAT_SPECIES, matrix, o1 + byteOff, ByteOrder.LITTLE_ENDIAN);
        FloatVector v2 =
            FloatVector.fromMemorySegment(
                FLOAT_SPECIES, matrix, o2 + byteOff, ByteOrder.LITTLE_ENDIAN);
        FloatVector v3 =
            FloatVector.fromMemorySegment(
                FLOAT_SPECIES, matrix, o3 + byteOff, ByteOrder.LITTLE_ENDIAN);
        d0 = fma(qv, v0, d0);
        d1 = fma(qv, v1, d1);
        d2 = fma(qv, v2, d2);
        d3 = fma(qv, v3, d3);
        n0 = fma(v0, v0, n0);
        n1 = fma(v1, v1, n1);
        n2 = fma(v2, v2, n2);
        n3 = fma(v3, v3, n3);
      }

      float dot0 = fixedSum(d0);
      float dot1 = fixedSum(d1);
      float dot2 = fixedSum(d2);
      float dot3 = fixedSum(d3);
      float rn0 = fixedSum(n0);
      float rn1 = fixedSum(n1);
      float rn2 = fixedSum(n2);
      float rn3 = fixedSum(n3);

      for (int i = limit; i < dim; i++) {
        float q = query[i];
        float e0 = matrix.get(ValueLayout.JAVA_FLOAT, o0 + (long) i * Float.BYTES);
        dot0 = MathUtil.fma(q, e0, dot0);
        rn0 = MathUtil.fma(e0, e0, rn0);
        float e1 = matrix.get(ValueLayout.JAVA_FLOAT, o1 + (long) i * Float.BYTES);
        dot1 = MathUtil.fma(q, e1, dot1);
        rn1 = MathUtil.fma(e1, e1, rn1);
        float e2 = matrix.get(ValueLayout.JAVA_FLOAT, o2 + (long) i * Float.BYTES);
        dot2 = MathUtil.fma(q, e2, dot2);
        rn2 = MathUtil.fma(e2, e2, rn2);
        float e3 = matrix.get(ValueLayout.JAVA_FLOAT, o3 + (long) i * Float.BYTES);
        dot3 = MathUtil.fma(q, e3, dot3);
        rn3 = MathUtil.fma(e3, e3, rn3);
      }

      out[r] = cosineValue(dot0, qNorm2, rn0);
      out[r + 1] = cosineValue(dot1, qNorm2, rn1);
      out[r + 2] = cosineValue(dot2, qNorm2, rn2);
      out[r + 3] = cosineValue(dot3, qNorm2, rn3);
    }

    // Tail rows (0-3 remaining)
    for (int r = rowGroup; r < count; r++) {
      out[r] = cosineSegRowAtOffset(query, matrix, offsets[r], qNorm2, limit, dim);
    }
  }

  private float cosineSegRowAtOffset(
      float[] query, MemorySegment row, long offset, float qNorm2, int limit, int dim) {
    FloatVector dot = FloatVector.zero(FLOAT_SPECIES);
    FloatVector rn = FloatVector.zero(FLOAT_SPECIES);
    for (int i = 0; i < limit; i += FLOAT_SPECIES.length()) {
      FloatVector qv = FloatVector.fromArray(FLOAT_SPECIES, query, i);
      FloatVector rv =
          FloatVector.fromMemorySegment(
              FLOAT_SPECIES, row, offset + (long) i * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
      dot = fma(qv, rv, dot);
      rn = fma(rv, rv, rn);
    }
    float d = fixedSum(dot);
    float n = fixedSum(rn);
    for (int i = limit; i < dim; i++) {
      float rv = row.get(ValueLayout.JAVA_FLOAT, offset + (long) i * Float.BYTES);
      d = MathUtil.fma(query[i], rv, d);
      n = MathUtil.fma(rv, rv, n);
    }
    return cosineValue(d, qNorm2, n);
  }

  private static float fixedSum(FloatVector vector) {
    // Each width is its own small method. One 320-byte switch sat at C2's FreqInlineSize, so
    // under coverage instrumentation it stopped inlining and every caller boxed its accumulator
    // (ParallelFlatScanTest measured 7.7 MB for a 40,001-row cosine scan). The order is unchanged.
    return switch (vector.length()) {
      case 8 -> fixedSum8(vector);
      case 4 -> fixedSum4(vector);
      case 16 -> fixedSum16(vector);
      case 2 -> vector.lane(1) + vector.lane(0);
      case 1 -> vector.lane(0);
      default -> throw unsupportedReduction(vector);
    };
  }

  private static AssertionError unsupportedReduction(FloatVector vector) {
    return new AssertionError("unsupported float vector length: " + vector.length());
  }

  // Rotations for the split-half sum: lane i is paired with lane i + distance, wrapping. One set
  // per float shape, because fixedSum is called with 128-, 256- and 512-bit vectors.
  private static final VectorShuffle<Float> SUM_128_ROTATE_2 =
      VectorShuffle.iota(FloatVector.SPECIES_128, 2, 1, true);
  private static final VectorShuffle<Float> SUM_128_ROTATE_1 =
      VectorShuffle.iota(FloatVector.SPECIES_128, 1, 1, true);
  private static final VectorShuffle<Float> SUM_256_ROTATE_4 =
      VectorShuffle.iota(FloatVector.SPECIES_256, 4, 1, true);
  private static final VectorShuffle<Float> SUM_256_ROTATE_2 =
      VectorShuffle.iota(FloatVector.SPECIES_256, 2, 1, true);
  private static final VectorShuffle<Float> SUM_256_ROTATE_1 =
      VectorShuffle.iota(FloatVector.SPECIES_256, 1, 1, true);
  private static final VectorShuffle<Float> SUM_512_ROTATE_8 =
      VectorShuffle.iota(FloatVector.SPECIES_512, 8, 1, true);
  private static final VectorShuffle<Float> SUM_512_ROTATE_4 =
      VectorShuffle.iota(FloatVector.SPECIES_512, 4, 1, true);
  private static final VectorShuffle<Float> SUM_512_ROTATE_2 =
      VectorShuffle.iota(FloatVector.SPECIES_512, 2, 1, true);
  private static final VectorShuffle<Float> SUM_512_ROTATE_1 =
      VectorShuffle.iota(FloatVector.SPECIES_512, 1, 1, true);

  // One whole-vector rotate-and-add per halving down to four lanes, then the last two levels from
  // lanes 0..3: lane i + 4 meets lane i first, so the order stays split-half.
  private static float fixedSum4(FloatVector vector) {
    vector = vector.add(vector.rearrange(SUM_128_ROTATE_2));
    return vector.lane(0) + vector.lane(1);
  }

  private static float fixedSum8(FloatVector vector) {
    vector = vector.add(vector.rearrange(SUM_256_ROTATE_4));
    return (vector.lane(0) + vector.lane(2)) + (vector.lane(1) + vector.lane(3));
  }

  private static float fixedSum16(FloatVector vector) {
    vector = vector.add(vector.rearrange(SUM_512_ROTATE_8));
    vector = vector.add(vector.rearrange(SUM_512_ROTATE_4));
    return (vector.lane(0) + vector.lane(2)) + (vector.lane(1) + vector.lane(3));
  }

  // --- delegated unchanged to the default kernels ---

  @Override
  public void addInPlace(float[] v1, float[] v2) {
    defaults.addInPlace(v1, v2);
  }

  @Override
  public void addScaledInPlace(
      float[] out, int outOffset, float[] vector, int vectorOffset, int length, float scale) {
    defaults.addScaledInPlace(out, outOffset, vector, vectorOffset, length, scale);
  }

  @Override
  public void addWeightedRowsInPlace(
      float[] target, float[] a, float scaleA, float[] b, float scaleB) {
    defaults.addWeightedRowsInPlace(target, a, scaleA, b, scaleB);
  }

  @Override
  public void addWeightedRowsInPlace(
      float[] out,
      int outOffset,
      float[] matrix,
      int matrixOffset,
      int rowStride,
      float[] weights,
      int weightsOffset,
      int rows,
      int columns) {
    defaults.addWeightedRowsInPlace(
        out, outOffset, matrix, matrixOffset, rowStride, weights, weightsOffset, rows, columns);
  }

  @Override
  public float assembleAndSum(float[][] table, byte[] codes, int codesOffset, int numSubspaces) {
    return defaults.assembleAndSum(table, codes, codesOffset, numSubspaces);
  }

  @Override
  public void batchAssembleAndSum(
      float[][] table,
      byte[] packedCodes,
      int codesOffset,
      float[] out,
      int count,
      int numSubspaces) {
    defaults.batchAssembleAndSum(table, packedCodes, codesOffset, out, count, numSubspaces);
  }

  @Override
  public float batchCosineQueryNorm(float[] query) {
    return defaults.batchCosineQueryNorm(query);
  }

  @Override
  public void bfloat16BatchedMatmul(
      float[] query,
      int queryOffset,
      MemorySegment weight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      int outOffset) {
    defaults.bfloat16BatchedMatmul(
        query, queryOffset, weight, batchSize, rows, cols, out, outOffset);
  }

  @Override
  public void bfloat16MatVecDot(
      float[] query, MemorySegment weight, int rows, int cols, float[] out) {
    defaults.bfloat16MatVecDot(query, weight, rows, cols, out);
  }

  @Override
  public void bfloat16MatVecDot(
      float[] query,
      int queryOffset,
      MemorySegment weight,
      int rows,
      int cols,
      float[] out,
      int outOffset) {
    defaults.bfloat16MatVecDot(query, queryOffset, weight, rows, cols, out, outOffset);
  }

  @Override
  public void causalDepthwiseConv1dSilu(
      float[] out, float[] input, float[] kernel, int width, int groups) {
    defaults.causalDepthwiseConv1dSilu(out, input, kernel, width, groups);
  }

  @Override
  public void causalDepthwiseConv1dSilu(
      float[] values,
      int valuesOffset,
      float[] history,
      int historyOffset,
      float[] weights,
      int weightsOffset,
      int channels,
      int kernelSize) {
    defaults.causalDepthwiseConv1dSilu(
        values, valuesOffset, history, historyOffset, weights, weightsOffset, channels, kernelSize);
  }

  @Override
  public float cosine(byte[] a, byte[] b) {
    return defaults.cosine(a, b);
  }

  @Override
  public int dotProduct(byte[] a, byte[] b) {
    return defaults.dotProduct(a, b);
  }

  @Override
  public float dotProduct(float[] a, float[] b) {
    return defaults.dotProduct(a, b);
  }

  @Override
  public float dotProduct(float[] a, int aOffset, float[] b, int bOffset, int length) {
    return defaults.dotProduct(a, aOffset, b, bOffset, length);
  }

  @Override
  public void ggufF32MatVecDot(
      float[] query, MemorySegment weight, int rows, int cols, float[] out) {
    defaults.ggufF32MatVecDot(query, weight, rows, cols, out);
  }

  @Override
  public float ggufQ4_0DotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    return defaults.ggufQ4_0DotProduct(query, qWeight, byteOffset, dimensions);
  }

  @Override
  public void ggufQ4_0MatVecDot(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    defaults.ggufQ4_0MatVecDot(query, qWeight, rows, cols, out);
  }

  @Override
  public void ggufQ4_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    defaults.ggufQ4_0Q8_0BatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        kernel);
  }

  @Override
  public void ggufQ4_0Q8_0BatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    defaults.ggufQ4_0Q8_0BatchedMatmulRows(
        qWeight, batchSize, rows, cols, fromRow, toRow, out, activation, laneScratch, kernel);
  }

  @Override
  public void ggufQ4_0Q8_0DualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    defaults.ggufQ4_0Q8_0DualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        kernel);
  }

  @Override
  public void ggufQ4_0Q8_0DualMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      GgufQ4Kernel kernel) {
    defaults.ggufQ4_0Q8_0DualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        kernel);
  }

  @Override
  public void ggufQ4_0Q8_0MatVecDot(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      GgufQ4Kernel kernel) {
    defaults.ggufQ4_0Q8_0MatVecDot(
        query, qWeight, rows, cols, out, q8Quants, q8Scales, q8ZeroPointCorrections, kernel);
  }

  @Override
  public void ggufQ4_0Q8_0TripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    defaults.ggufQ4_0Q8_0TripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        kernel);
  }

  @Override
  public void ggufQ4_0Q8_0TripleMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      GgufQ4Kernel kernel) {
    defaults.ggufQ4_0Q8_0TripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        kernel);
  }

  @Override
  public void ggufQ4_KDequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    defaults.ggufQ4_KDequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  @Override
  public float ggufQ4_KDotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    return defaults.ggufQ4_KDotProduct(query, qWeight, byteOffset, dimensions);
  }

  @Override
  public void ggufQ4_KMatVecDot(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    defaults.ggufQ4_KMatVecDot(query, qWeight, rows, cols, out);
  }

  @Override
  public void ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  @Override
  public void ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums,
      GgufQ6BatchedKernel q6Kernel) {
    defaults.ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums,
        q6Kernel);
  }

  @Override
  public void ggufQ4_KQ4_KQ6_KQ8_KTripleMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ4_KQ4_KQ6_KQ8_KTripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  @Override
  public void ggufQ4_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ4_KQ8_KBatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales, q8Sums);
  }

  @Override
  public void ggufQ4_KQ8_KDualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ4_KQ8_KDualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  @Override
  public void ggufQ4_KQ8_KDualMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ4_KQ8_KDualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  @Override
  public void ggufQ4_KQ8_KMatVecDot(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ4_KQ8_KMatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales, q8Sums);
  }

  @Override
  public void ggufQ4_KQ8_KTripleMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ4_KQ8_KTripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  @Override
  public void ggufQ5_0Dequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    defaults.ggufQ5_0Dequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  @Override
  public float ggufQ5_0DotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    return defaults.ggufQ5_0DotProduct(query, qWeight, byteOffset, dimensions);
  }

  @Override
  public void ggufQ5_0MatVecDot(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    defaults.ggufQ5_0MatVecDot(query, qWeight, rows, cols, out);
  }

  @Override
  public void ggufQ5_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ5_0Q8_0BatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales);
  }

  @Override
  public void ggufQ5_0Q8_0MatVecDot(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ5_0Q8_0MatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales);
  }

  @Override
  public void ggufQ5_KDequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    defaults.ggufQ5_KDequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  @Override
  public float ggufQ5_KDotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    return defaults.ggufQ5_KDotProduct(query, qWeight, byteOffset, dimensions);
  }

  @Override
  public void ggufQ5_KMatVecDot(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    defaults.ggufQ5_KMatVecDot(query, qWeight, rows, cols, out);
  }

  @Override
  public void ggufQ5_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ5_KQ8_KBatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales, q8Sums);
  }

  @Override
  public void ggufQ5_KQ8_KDualMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ5_KQ8_KDualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  @Override
  public void ggufQ5_KQ8_KMatVecDot(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ5_KQ8_KMatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales, q8Sums);
  }

  @Override
  public void ggufQ5_KQ8_KTripleMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    defaults.ggufQ5_KQ8_KTripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  @Override
  public void ggufQ6_KDequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    defaults.ggufQ6_KDequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  @Override
  public float ggufQ6_KDotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    return defaults.ggufQ6_KDotProduct(query, qWeight, byteOffset, dimensions);
  }

  @Override
  public void ggufQ6_KMatVecDot(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    defaults.ggufQ6_KMatVecDot(query, qWeight, rows, cols, out);
  }

  @Override
  public void ggufQ6_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ6_KQ8_KBatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales);
  }

  @Override
  public void ggufQ6_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      GgufQ6BatchedKernel kernel) {
    defaults.ggufQ6_KQ8_KBatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales, kernel);
  }

  @Override
  public void ggufQ6_KQ8_KMatVecDot(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ6_KQ8_KMatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales);
  }

  @Override
  public float ggufQ8_0DotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    return defaults.ggufQ8_0DotProduct(query, qWeight, byteOffset, dimensions);
  }

  @Override
  public void ggufQ8_0MatVecDot(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    defaults.ggufQ8_0MatVecDot(query, qWeight, rows, cols, out);
  }

  @Override
  public void ggufQ8_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ8_0Q8_0BatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales);
  }

  @Override
  public void ggufQ8_0Q8_0BatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation) {
    defaults.ggufQ8_0Q8_0BatchedMatmulRows(
        qWeight, batchSize, rows, cols, fromRow, toRow, out, activation);
  }

  @Override
  public void ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation) {
    defaults.ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
        qWeight, batchSize, rows, cols, fromRow, toRow, out, activation);
  }

  @Override
  public void ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation,
      GgufQ8BlockMajorKernel kernel) {
    defaults.ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
        qWeight, batchSize, rows, cols, fromRow, toRow, out, activation, kernel);
  }

  @Override
  public void ggufQ8_0Q8_0DualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ8_0Q8_0DualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales);
  }

  @Override
  public void ggufQ8_0Q8_0DualMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ8_0Q8_0DualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales);
  }

  @Override
  public void ggufQ8_0Q8_0MatVecDot(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ8_0Q8_0MatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales);
  }

  @Override
  public void ggufQ8_0Q8_0TripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ8_0Q8_0TripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales);
  }

  @Override
  public void ggufQ8_0Q8_0TripleMatVecDot(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    defaults.ggufQ8_0Q8_0TripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales);
  }

  @Override
  public int hammingDistance(long[] a, long[] b) {
    return defaults.hammingDistance(a, b);
  }

  @Override
  public float[] l2normalize(float[] v, boolean throwOnZero) {
    return defaults.l2normalize(v, throwOnZero);
  }

  @Override
  public void matVecDotExact(
      float[] query,
      int queryOffset,
      float[] matrix,
      int matrixOffset,
      int rowStride,
      int rows,
      int columns,
      float[] out,
      int outOffset) {
    defaults.matVecDotExact(
        query, queryOffset, matrix, matrixOffset, rowStride, rows, columns, out, outOffset);
  }

  @Override
  public void matVecSquaredL2(
      float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    defaults.matVecSquaredL2(query, rows, dim, out, count);
  }

  @Override
  public void matVecSquaredL2(float[] query, float[][] matrix, float[] out, int numRows) {
    defaults.matVecSquaredL2(query, matrix, out, numRows);
  }

  @Override
  public void packedInt4GroupMatVec(
      float[] input,
      MemorySegment packed,
      MemorySegment scales,
      int rows,
      int columns,
      int groupSize,
      float[] output) {
    defaults.packedInt4GroupMatVec(input, packed, scales, rows, columns, groupSize, output);
  }

  @Override
  public void packedInt4GroupMatVecBatch(
      float[] input,
      int batchSize,
      MemorySegment packed,
      MemorySegment scales,
      int rows,
      int columns,
      int groupSize,
      float[] output) {
    defaults.packedInt4GroupMatVecBatch(
        input, batchSize, packed, scales, rows, columns, groupSize, output);
  }

  @Override
  public void packedInt4GroupMatVecBatchPreparedInt8(
      byte[] quantizedInput,
      float[] inputScales,
      int batchSize,
      MemorySegment packed,
      MemorySegment weightScales,
      int rows,
      int columns,
      int groupSize,
      float[] output) {
    defaults.packedInt4GroupMatVecBatchPreparedInt8(
        quantizedInput,
        inputScales,
        batchSize,
        packed,
        weightScales,
        rows,
        columns,
        groupSize,
        output);
  }

  @Override
  public void packedInt4GroupRightMatVec(
      float[] input,
      MemorySegment packed,
      MemorySegment scales,
      int inputs,
      int outputs,
      int groupSize,
      float[] output) {
    defaults.packedInt4GroupRightMatVec(input, packed, scales, inputs, outputs, groupSize, output);
  }

  @Override
  public void packedInt4GroupRightMatVecBatch(
      float[] input,
      int batchSize,
      MemorySegment packed,
      MemorySegment scales,
      int inputs,
      int outputs,
      int groupSize,
      float[] output) {
    defaults.packedInt4GroupRightMatVecBatch(
        input, batchSize, packed, scales, inputs, outputs, groupSize, output);
  }

  @Override
  public void quantizeSignedInt8GroupsForPackedInt4(
      float[] input,
      int batchSize,
      int columns,
      int groupSize,
      byte[] quantized,
      float[] inputScales) {
    defaults.quantizeSignedInt8GroupsForPackedInt4(
        input, batchSize, columns, groupSize, quantized, inputScales);
  }

  @Override
  public void scale(float[] vector, float multiplier) {
    defaults.scale(vector, multiplier);
  }

  @Override
  public void sigmoidAndScaledSoftplus(float[] out, float[] x, float[] y, float scale) {
    defaults.sigmoidAndScaledSoftplus(out, x, y, scale);
  }

  @Override
  public void sigmoidAndScaledSoftplus(
      float[] sigmoidValues,
      int sigmoidOffset,
      float[] softplusValues,
      int softplusOffset,
      float[] bias,
      int biasOffset,
      float[] scale,
      int scaleOffset,
      float[] scaledSoftplus,
      int scaledSoftplusOffset,
      int length) {
    defaults.sigmoidAndScaledSoftplus(
        sigmoidValues,
        sigmoidOffset,
        softplusValues,
        softplusOffset,
        bias,
        biasOffset,
        scale,
        scaleOffset,
        scaledSoftplus,
        scaledSoftplusOffset,
        length);
  }

  @Override
  public int squareDistance(byte[] a, byte[] b) {
    return defaults.squareDistance(a, b);
  }

  @Override
  public void subInPlace(float[] v1, float[] v2) {
    defaults.subInPlace(v1, v2);
  }

  @Override
  public boolean supportsCosineNormReuse(int dimensions) {
    return defaults.supportsCosineNormReuse(dimensions);
  }

  @Override
  public void swiGlu(float[] silu, float[] gate) {
    defaults.swiGlu(silu, gate);
  }

  @Override
  public void swiGlu(
      float[] out,
      int outOffset,
      float[] gate,
      int gateOffset,
      float[] up,
      int upOffset,
      int length) {
    defaults.swiGlu(out, outOffset, gate, gateOffset, up, upOffset, length);
  }
}
