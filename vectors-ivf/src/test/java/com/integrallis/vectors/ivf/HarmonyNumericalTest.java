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

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.core.VectorUtil;
import java.util.Random;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

@Tag("unit")
class HarmonyNumericalTest {
  @ParameterizedTest
  @ValueSource(ints = {17, 33, 128, 129, 768})
  void boundNeverExceedsTheScorerAtNearTies(int dim) {
    var rng = new Random(249);
    int[] keys = IntStream.range(0, dim).map(i -> dim - 1 - i).toArray();
    float[] query = new float[dim];
    float[][] rows = new float[4][dim];
    float[] scores = new float[4];
    for (int trial = 0; trial < 200; trial++) {
      for (int d = 0; d < dim; d++) {
        query[d] = rng.nextFloat();
        for (var row : rows) row[d] = rng.nextFloat();
      }
      VectorUtil.batchSquaredL2(query, rows, scores, rows.length);
      for (int i = 0; i < rows.length; i++)
        assertThat(DimensionAnalysis.partialSquaredDistanceLowerBound(query, rows[i], keys))
            .as("dimension=%d trial=%d row=%d", dim, trial, i)
            .isLessThanOrEqualTo(scores[i]);
    }
  }

  @ParameterizedTest
  @ValueSource(ints = {17, 33, 129})
  void sameRouteParityIncludesTiesZeroVectorsAndPartialHeaps(int dim) {
    float[][] data = new float[200][dim];
    var rng = new Random(250);
    for (int i = 2; i < data.length; i++) {
      for (int d = 0; d < dim; d++) data[i][d] = (float) rng.nextGaussian();
      if (i % 7 == 0) data[i] = data[i - 1].clone();
    }
    var params = new IvfBuildParams(8, 20, 0f, true, 42, 0);
    try (var base = IvfIndex.build(data, null, SimilarityFunction.EUCLIDEAN, params);
        var pruned =
            IvfIndex.build(data, null, SimilarityFunction.EUCLIDEAN, params.withHarmony(dim))) {
      for (int q = 0; q < 12; q++)
        for (int k : new int[] {1, 10, 250})
          for (int probe : new int[] {1, 4, 8})
            for (float gamma : new float[] {0f, 0.3f}) {
              var request = new IvfSearchRequest(data[q], k, probe, gamma, -Float.MAX_VALUE);
              var expected = base.search(request).hits();
              var actual = pruned.search(request).hits();
              assertThat(actual.stream().map(IvfHit::ordinal).toList())
                  .containsExactlyElementsOf(expected.stream().map(IvfHit::ordinal).toList());
            }
    }
  }

  @org.junit.jupiter.api.Test
  void saturatedHeapPrunesWithinASinglePartitionAndCountsActualScoring() {
    float[][] data = new float[256][17];
    for (int i = 0; i < data.length; i++) data[i][0] = i;
    var params = new IvfBuildParams(1, 10, 0, false, 42, 0);
    try (var baseline = IvfIndex.build(data, null, SimilarityFunction.EUCLIDEAN, params);
        var pruned =
            IvfIndex.build(data, null, SimilarityFunction.EUCLIDEAN, params.withHarmony(1))) {
      var req = IvfSearchRequest.of(new float[17], 10, 1);
      var result = pruned.search(req);
      assertThat(result.hits()).containsExactlyElementsOf(baseline.search(req).hits());
      assertThat(result.partialDistancePruned()).isPositive();
      assertThat(result.fullDistanceEvaluations() + result.partialDistancePruned())
          .isEqualTo(data.length);
      assertThat(result.fullDistanceEvaluations())
          .isLessThan(baseline.search(req).fullDistanceEvaluations());
    }
  }

  @org.junit.jupiter.api.Test
  void subnormalAndOverflowBoundsCannotDiscardACandidate() {
    for (float scale : new float[] {Float.MIN_VALUE, 0x1.0p-70f, 0x1.0p60f, Float.MAX_VALUE}) {
      float[] q = new float[33];
      float[] v = new float[33];
      java.util.Arrays.fill(v, scale);
      int[] keys = IntStream.range(0, 33).toArray();
      float[] score = new float[1];
      VectorUtil.batchSquaredL2(q, new float[][] {v}, score, 1);
      assertThat(DimensionAnalysis.partialSquaredDistanceLowerBound(q, v, keys))
          .isLessThanOrEqualTo(score[0]);
    }
  }
}
