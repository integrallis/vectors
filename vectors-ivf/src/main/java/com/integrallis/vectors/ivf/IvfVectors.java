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

/**
 * Read-only full-precision scoring source for IVF search and PQ reranking. Training still uses
 * arrays. A source may borrow mapped storage; its owner must keep that storage alive through every
 * search. Creating an index from a source does not read or copy its vector payload.
 */
public interface IvfVectors {
  int size();

  int dimension();

  /** Creates query-local scratch state. Independent scorers must support concurrent searches. */
  Scorer scorer(float[] query, SimilarityFunction metric);

  /**
   * Query-local scorer; ordinals and output buffers are borrowed only for the duration of a call.
   */
  interface Scorer {
    /**
     * Scores the first count ordinals; higher scores are better, EUCLIDEAN is negative squared L2.
     */
    void score(int[] ordinals, int count, float[] output);

    /** Conservative squared-L2 bound over distinct key dimensions, for EUCLIDEAN pruning only. */
    double lowerBound(int ordinal, int[] keyDimensions);
  }
}
