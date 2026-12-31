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
package com.integrallis.vectors.hnsw;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.SimilarityFunction;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * No HNSW build is randomly seeded by default (#231). Levels and the entry point depend only on the
 * seed and the node count, not on floating point, so comparing them is exact under any provider.
 */
class DefaultSeedTest {

  private static final float[][] ROWS = rows();

  @Test
  void unseededHnswIndexBuildsDrawTheSameLevels() {
    HnswGraph a = HnswIndex.builder(ROWS, SimilarityFunction.EUCLIDEAN).build().graph();
    HnswGraph b = HnswIndex.builder(ROWS, SimilarityFunction.EUCLIDEAN).build().graph();
    HnswGraph seeded =
        HnswIndex.builder(ROWS, SimilarityFunction.EUCLIDEAN)
            .seed(HnswIndex.DEFAULT_SEED)
            .build()
            .graph();
    assertSameLevels(a, b);
    assertSameLevels(a, seeded);
  }

  @Test
  void unseededGraphBuilderDrawsTheSameLevelsAsTheDefaultSeed() {
    var vectors = new InMemoryVectors(ROWS);
    HnswGraph unseeded =
        HnswGraphBuilder.create(8, 40, vectors, SimilarityFunction.EUCLIDEAN).build();
    HnswGraph again = HnswGraphBuilder.create(8, 40, vectors, SimilarityFunction.EUCLIDEAN).build();
    HnswGraph seeded =
        HnswGraphBuilder.create(
                8, 40, vectors, SimilarityFunction.EUCLIDEAN, HnswIndex.DEFAULT_SEED)
            .build();
    assertSameLevels(unseeded, again);
    assertSameLevels(unseeded, seeded);
  }

  private static void assertSameLevels(HnswGraph a, HnswGraph b) {
    assertThat(b.size()).isEqualTo(a.size());
    for (int i = 0; i < a.size(); i++) {
      assertThat(b.nodeLevel(i)).as("level of node %d", i).isEqualTo(a.nodeLevel(i));
    }
    assertThat(b.entryNode()).isEqualTo(a.entryNode());
    assertThat(b.maxLevel()).isEqualTo(a.maxLevel());
  }

  private static float[][] rows() {
    Random random = new Random(1L);
    float[][] rows = new float[2_000][8];
    for (float[] row : rows) for (int d = 0; d < 8; d++) row[d] = (float) random.nextGaussian();
    return rows;
  }
}
