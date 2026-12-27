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

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.lang.foreign.MemorySegment;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** A compacted survivor must keep its score when its row position or JIT tier changes. */
@Tag("unit")
class BatchSquaredL2TierStabilityTest {
  @ParameterizedTest
  @ValueSource(ints = {960, 961})
  void packedArrayAndSegmentRowsKeepTheirFixedReductionBits(int dimension) {
    var rng = new Random(260);
    float[] query = new float[dimension];
    float[][] rows = new float[7][dimension];
    for (int d = 0; d < dimension; d++) query[d] = rng.nextFloat();
    for (float[] row : rows) for (int d = 0; d < dimension; d++) row[d] = rng.nextFloat();
    int[] expected = new int[rows.length];
    for (int r = 0; r < rows.length; r++) {
      if (VectorizationProvider.isPanamaEnabled()) {
        expected[r] = Float.floatToIntBits(fixedOrderDistance(query, rows[r]));
      } else {
        float[] one = new float[1];
        VectorUtil.batchSquaredL2(query, new float[][] {rows[r]}, one, 1);
        expected[r] = Float.floatToIntBits(one[0]);
      }
    }
    float[][] packed = new float[7][];
    MemorySegment[] segments = new MemorySegment[7];
    float[] actual = new float[7], mapped = new float[7];
    // Cross compilation thresholds and move each row between group and tail positions.
    for (int iteration = 0; iteration < 2000; iteration++) {
      for (int r = 0; r < rows.length; r++) {
        packed[r] = rows[(r + iteration) % rows.length];
        segments[r] = MemorySegment.ofArray(packed[r]);
      }
      for (int count : new int[] {1, 2, 3, 4, 5, 7}) {
        VectorUtil.batchSquaredL2(query, packed, actual, count);
        VectorUtil.batchSquaredL2(query, segments, dimension, mapped, count);
        for (int r = 0; r < count; r++) {
          int bits = expected[(r + iteration) % rows.length];
          assertEquals(bits, Float.floatToIntBits(actual[r]), "array packed/tier parity");
          assertEquals(bits, Float.floatToIntBits(mapped[r]), "segment packed/tier parity");
        }
      }
    }
  }

  /** Independent scalar evaluation of the SIMD lane FMA and adjacent-pair sum contract. */
  private static float fixedOrderDistance(float[] query, float[] row) {
    int lanes = PanamaVectorUtilSupport.FLOAT_SPECIES.length();
    int limit = query.length - query.length % lanes;
    float[] sums = new float[lanes];
    for (int d = 0; d < limit; d++) {
      float difference = query[d] - row[d];
      int lane = d % lanes;
      sums[lane] =
          PanamaConstants.HAS_FAST_VECTOR_FMA
              ? Math.fma(difference, difference, sums[lane])
              : difference * difference + sums[lane];
    }
    for (int step = 1; step < lanes; step *= 2) {
      for (int lane = 0; lane < lanes; lane += step * 2) sums[lane] += sums[lane + step];
    }
    float result = sums[0];
    for (int d = limit; d < query.length; d++) {
      float difference = query[d] - row[d];
      result = MathUtil.fma(difference, difference, result);
    }
    return result;
  }
}
