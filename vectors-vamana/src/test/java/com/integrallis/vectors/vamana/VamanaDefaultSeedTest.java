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
package com.integrallis.vectors.vamana;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.SimilarityFunction;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

/** {@code VamanaIndex.Builder} is not randomly seeded by default (#231). */
class VamanaDefaultSeedTest {

  @Test
  void unseededBuildsAreTheSameGraphAsTheDefaultSeed() {
    Random random = new Random(1L);
    float[][] rows = new float[1_500][8];
    for (float[] row : rows) for (int d = 0; d < 8; d++) row[d] = (float) random.nextGaussian();

    String a = dump(VamanaIndex.builder(rows, SimilarityFunction.EUCLIDEAN).maxDegree(16).build());
    String b = dump(VamanaIndex.builder(rows, SimilarityFunction.EUCLIDEAN).maxDegree(16).build());
    String seeded =
        dump(
            VamanaIndex.builder(rows, SimilarityFunction.EUCLIDEAN)
                .maxDegree(16)
                .seed(VamanaIndex.DEFAULT_SEED)
                .build());
    assertThat(b).isEqualTo(a);
    assertThat(seeded).isEqualTo(a);
  }

  private static String dump(VamanaIndex index) {
    VamanaGraph g = index.graph();
    StringBuilder sb = new StringBuilder().append(g.medoid()).append('\n');
    int[] out = new int[g.maxDegree() + 1];
    for (int u = 0; u < g.size(); u++) {
      int n = g.neighbors(u, out);
      sb.append(Arrays.toString(Arrays.copyOf(out, n))).append('\n');
    }
    return sb.toString();
  }
}
