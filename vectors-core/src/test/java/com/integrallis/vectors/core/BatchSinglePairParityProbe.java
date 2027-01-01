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

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;

/**
 * Fresh-JVM probe for {@link BatchSinglePairParityTest}: under {@code
 * -Dvectors.deterministicScores=true}, every batch scorer returns, for each row, the same bits as
 * its single-pair counterpart, on the first (interpreted) calls and after C2 (#275).
 */
final class BatchSinglePairParityProbe {
  private static final int[] DIMENSIONS = {7, 16, 33, 65, 100, 128, 384, 768, 960, 961};
  private static final int ROWS = 7;
  private static final int WARM_CALLS = 12_000;

  private BatchSinglePairParityProbe() {}

  public static void main(String[] args) {
    if (!(VectorizationProvider.getInstance() instanceof DeterministicPanamaVectorUtilSupport)) {
      throw new AssertionError(
          "probe must run the opt-in provider, ran "
              + VectorizationProvider.getInstance().getClass().getSimpleName());
    }
    SplittableRandom random = new SplittableRandom(275);
    List<String> cold = new ArrayList<>();
    for (int dim : DIMENSIONS) cold.addAll(mismatches(dim, random.split()));
    for (int call = 0; call < WARM_CALLS; call++) {
      mismatches(DIMENSIONS[call % DIMENSIONS.length], new SplittableRandom(call));
    }
    random = new SplittableRandom(275);
    List<String> hot = new ArrayList<>();
    for (int dim : DIMENSIONS) hot.addAll(mismatches(dim, random.split()));
    System.out.println("cold mismatches=" + cold.size() + " hot mismatches=" + hot.size());
    if (!cold.isEmpty() || !hot.isEmpty()) {
      throw new AssertionError(
          "batch and single-pair scores differ; cold "
              + cold.subList(0, Math.min(5, cold.size()))
              + " hot "
              + hot.subList(0, Math.min(5, hot.size())));
    }
    System.out.println("batch and single-pair scores bit-identical, cold and hot");
  }

  private static List<String> mismatches(int dim, SplittableRandom random) {
    float[] query = floats(random, dim);
    float[][] rows = new float[ROWS][];
    float[] rowMajor = new float[ROWS * dim];
    MemorySegment[] segments = new MemorySegment[ROWS];
    float[] padded = new float[ROWS * (dim + 1)];
    long[] offsets = new long[ROWS];
    for (int r = 0; r < ROWS; r++) {
      rows[r] = floats(random, dim);
      System.arraycopy(rows[r], 0, rowMajor, r * dim, dim);
      segments[r] = MemorySegment.ofArray(rows[r]);
      System.arraycopy(rows[r], 0, padded, r * (dim + 1) + 1, dim);
      offsets[r] = (long) (r * (dim + 1) + 1) * Float.BYTES;
    }
    MemorySegment querySegment = MemorySegment.ofArray(query.clone());
    MemorySegment packed = MemorySegment.ofArray(padded);
    List<String> found = new ArrayList<>();
    float[] out = new float[ROWS];

    VectorUtil.batchDotProduct(query, rows, out, ROWS);
    for (int r = 0; r < ROWS; r++) {
      check(
          found,
          "batchDotProduct(float[][])",
          dim,
          r,
          out[r],
          VectorUtil.dotProduct(query, rows[r]));
    }
    VectorUtil.batchDotProduct(query, rowMajor, ROWS, dim, out);
    for (int r = 0; r < ROWS; r++) {
      check(
          found,
          "batchDotProduct(rowMajor)",
          dim,
          r,
          out[r],
          VectorUtil.dotProduct(query, 0, rowMajor, r * dim, dim));
    }
    VectorUtil.batchDotProduct(query, segments, dim, out, ROWS);
    for (int r = 0; r < ROWS; r++) {
      check(
          found,
          "batchDotProduct(MemorySegment[])",
          dim,
          r,
          out[r],
          VectorUtil.dotProduct(querySegment, segments[r], dim));
    }
    VectorUtil.batchSquaredL2(query, rows, out, ROWS);
    for (int r = 0; r < ROWS; r++) {
      check(
          found,
          "batchSquaredL2(float[][])",
          dim,
          r,
          out[r],
          VectorUtil.squareDistance(query, rows[r]));
    }
    VectorUtil.batchSquaredL2(query, segments, dim, out, ROWS);
    for (int r = 0; r < ROWS; r++) {
      check(
          found,
          "batchSquaredL2(MemorySegment[])",
          dim,
          r,
          out[r],
          VectorUtil.squareDistance(querySegment, segments[r], dim));
    }
    VectorUtil.batchCosine(query, rows, out, ROWS);
    for (int r = 0; r < ROWS; r++) {
      check(found, "batchCosine(float[][])", dim, r, out[r], VectorUtil.cosine(query, rows[r]));
    }
    VectorUtil.batchCosine(query, segments, dim, out, ROWS);
    for (int r = 0; r < ROWS; r++) {
      check(
          found,
          "batchCosine(MemorySegment[])",
          dim,
          r,
          out[r],
          VectorUtil.cosine(querySegment, segments[r], dim));
    }
    float batchNorm = VectorUtil.batchCosineQueryNorm(query);
    float pairNorm = VectorUtil.cosineQueryNorm(query);
    check(found, "batchCosineQueryNorm", dim, -1, batchNorm, pairNorm);
    VectorUtil.batchCosineWithQueryNorm(query, packed, offsets, dim, batchNorm, out, ROWS);
    for (int r = 0; r < ROWS; r++) {
      MemorySegment row = packed.asSlice(offsets[r], (long) dim * Float.BYTES);
      check(
          found,
          "batchCosineWithQueryNorm(offsets)",
          dim,
          r,
          out[r],
          VectorUtil.cosineWithQueryNorm(querySegment, row, dim, pairNorm));
    }
    return found;
  }

  private static void check(
      List<String> found, String kernel, int dim, int row, float batch, float single) {
    if (Float.floatToRawIntBits(batch) != Float.floatToRawIntBits(single)) {
      found.add(kernel + " dim=" + dim + " row=" + row + " batch=" + batch + " single=" + single);
    }
  }

  private static float[] floats(SplittableRandom random, int dim) {
    float[] values = new float[dim];
    for (int i = 0; i < dim; i++) values[i] = (float) random.nextDouble(-1, 1);
    return values;
  }
}
