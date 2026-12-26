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

/** Heap source used by training and in-memory collections. Does not copy the caller's vectors. */
final class ArrayIvfVectors implements IvfVectors {
  private final float[][] vectors;
  private final float[] norms;

  ArrayIvfVectors(float[][] vectors, SimilarityFunction metric) {
    this.vectors = vectors;
    norms = metric == SimilarityFunction.COSINE ? new float[vectors.length] : null;
    if (norms != null)
      for (int i = 0; i < vectors.length; i++)
        norms[i] = VectorUtil.dotProduct(vectors[i], vectors[i]);
  }

  @Override
  public int size() {
    return vectors.length;
  }

  @Override
  public int dimension() {
    return vectors.length == 0 ? 0 : vectors[0].length;
  }

  @Override
  public Scorer scorer(float[] query, SimilarityFunction metric) {
    return new Scorer() {
      private float[][] rows = new float[64][];
      private final float queryNorm =
          metric == SimilarityFunction.COSINE ? VectorUtil.dotProduct(query, query) : 0;

      @Override
      public void score(int[] ordinals, int count, float[] output) {
        if (rows.length < count) rows = new float[count][];
        for (int i = 0; i < count; i++) rows[i] = vectors[ordinals[i]];
        if (metric == SimilarityFunction.EUCLIDEAN) {
          VectorUtil.batchSquaredL2(query, rows, output, count);
          for (int i = 0; i < count; i++) output[i] = -output[i];
        } else {
          VectorUtil.batchDotProduct(query, rows, output, count);
          if (metric == SimilarityFunction.COSINE)
            for (int i = 0; i < count; i++) {
              double denom = Math.sqrt((double) queryNorm * norms[ordinals[i]]);
              output[i] = denom > 0 ? (float) (output[i] / denom) : 0;
            }
        }
      }

      @Override
      public double lowerBound(int ordinal, int[] keyDimensions) {
        return DimensionAnalysis.partialSquaredDistanceLowerBound(
            query, vectors[ordinal], keyDimensions);
      }
    };
  }
}
