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
package com.integrallis.vectors.ivf;

import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.core.VectorUtil;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;
import java.util.function.IntFunction;

/**
 * Zero-copy IVF source over little-endian float32 segments. The segment supplier must return
 * immutable, stable slices valid throughout each search and be safe for concurrent reads. This
 * source never owns or closes the backing arena and never materializes a float matrix or scans the
 * corpus at construction. Scratch space is bounded by the query's batch size.
 */
public final class SegmentIvfVectors implements IvfVectors {
  private static final ValueLayout.OfFloat FLOAT_LE =
      ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN);
  private final int size;
  private final int dimension;
  private final IntFunction<MemorySegment> vectors;

  public SegmentIvfVectors(int size, int dimension, IntFunction<MemorySegment> vectors) {
    if (size < 0 || dimension <= 0) throw new IllegalArgumentException("invalid vector shape");
    this.size = size;
    this.dimension = dimension;
    this.vectors = Objects.requireNonNull(vectors);
  }

  @Override
  public int size() {
    return size;
  }

  @Override
  public int dimension() {
    return dimension;
  }

  @Override
  public Scorer scorer(float[] query, SimilarityFunction metric) {
    if (query.length != dimension) throw new IllegalArgumentException("query dimension mismatch");
    return new Scorer() {
      private MemorySegment[] rows = new MemorySegment[64];

      @Override
      public void score(int[] ordinals, int count, float[] output) {
        if (rows.length < count) rows = new MemorySegment[count];
        for (int i = 0; i < count; i++) rows[i] = vectors.apply(ordinals[i]);
        switch (metric) {
          case EUCLIDEAN -> {
            VectorUtil.batchSquaredL2(query, rows, dimension, output, count);
            for (int i = 0; i < count; i++) output[i] = -output[i];
          }
          case DOT_PRODUCT, MAXIMUM_INNER_PRODUCT ->
              VectorUtil.batchDotProduct(query, rows, dimension, output, count);
          case COSINE -> {
            VectorUtil.batchCosine(query, rows, dimension, output, count);
            // Preserve IVF's zero-vector convention; the raw kernel returns NaN for 0/0.
            for (int i = 0; i < count; i++) {
              if (Float.isNaN(output[i])
                  && (VectorUtil.dotProduct(query, query) == 0
                      || VectorUtil.dotProduct(rows[i], rows[i], dimension) == 0)) output[i] = 0;
            }
          }
        }
      }

      @Override
      public double lowerBound(int ordinal, int[] keys) {
        MemorySegment row = vectors.apply(ordinal);
        double sum = 0;
        for (int d : keys) {
          float diff = query[d] - row.getAtIndex(FLOAT_LE, d);
          sum = Math.max(0, Math.nextDown(sum + (double) diff * diff));
        }
        return DimensionAnalysis.conservativeSquaredDistanceBound(sum, dimension);
      }
    };
  }
}
