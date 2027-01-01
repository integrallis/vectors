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
 * <p>Every batch kernel scores each row with the matching single-pair kernel, so a pair scores the
 * same bits through {@code batchDotProduct}, {@code batchSquaredL2}, {@code batchCosine} or {@code
 * batchCosineWithQueryNorm} as through its single-pair form (#275).
 *
 * <p>The bits are stable across JIT tiers. They still depend on the vector width ({@code
 * -Dvectors.maxBits}) and the CPU, as the default's do.
 *
 * <p>It costs speed. On a dedicated Hetzner ccx33 (AMD EPYC-Milan), against two builds of main with
 * 15 JMH forks per arm:
 *
 * <ul>
 *   <li>the fused {@code batchDotProduct} took 1.24x main's time at dim=128 and 1.04x at dim=768,
 *       measured before the batch kernels moved to row-by-row scoring (#275), which has not been
 *       re-measured;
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
 * <p>{@code FloatReductionOrderStructureTest} refuses every path its bytecode analysis can see from
 * this class's public surface, constructors and static initializer to a float {@code reduceLanes}:
 * calls (including calls through JDK interfaces and superclasses to vectors-core implementations),
 * method references and lambdas. Reflection, reflective instantiation (such as {@code
 * ServiceLoader}) and {@code MethodHandles} lookups by string name are outside what bytecode
 * analysis can prove, so the guard does not cover them, and this class must not use them. {@code
 * ScoreTierStabilityTest} checks the cold and hot bits.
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

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void matVecDot(float[] query, float[][] matrix, float[] out, int numRows) {
    for (int r = 0; r < numRows; r++) out[r] = dotProduct(query, matrix[r]);
  }

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void matVecDot(float[] query, float[] rowMajorMatrix, int rows, int cols, float[] out) {
    for (int r = 0; r < rows; r++) out[r] = dotProduct(query, 0, rowMajorMatrix, r * cols, cols);
  }

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void matVecDot(float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    MemorySegment q = MemorySegment.ofArray(query);
    for (int r = 0; r < count; r++) out[r] = dotProduct(q, rows[r], dim);
  }

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void batchCosine(float[] query, float[][] rows, float[] out, int count) {
    for (int r = 0; r < count; r++) out[r] = cosine(query, rows[r]);
  }

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void batchCosine(float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    MemorySegment q = MemorySegment.ofArray(query);
    for (int r = 0; r < count; r++) out[r] = cosine(q, rows[r], dim);
  }

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void batchCosineWithQueryNorm(
      float[] query,
      MemorySegment matrix,
      long[] offsets,
      int dim,
      float qNorm2,
      float[] out,
      int count) {
    MemorySegment q = MemorySegment.ofArray(query);
    long rowBytes = (long) dim * Float.BYTES;
    for (int r = 0; r < count; r++) {
      out[r] = cosineWithQueryNorm(q, matrix.asSlice(offsets[r], rowBytes), dim, qNorm2);
    }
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

  // #275: the batch prepared norm is the single-pair prepared norm.
  @Override
  public float batchCosineQueryNorm(float[] query) {
    return cosineQueryNorm(query);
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

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void matVecSquaredL2(
      float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    MemorySegment q = MemorySegment.ofArray(query);
    for (int r = 0; r < count; r++) out[r] = squareDistance(q, rows[r], dim);
  }

  // #275: each row is scored by the single-pair kernel, so batch and single-pair bits agree.
  @Override
  public void matVecSquaredL2(float[] query, float[][] matrix, float[] out, int numRows) {
    for (int r = 0; r < numRows; r++) out[r] = squareDistance(query, matrix[r]);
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
