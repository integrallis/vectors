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

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

@Tag("unit")
class BatchSquaredL2ConsistencyTest {
  @ParameterizedTest
  @ValueSource(ints = {17, 33, 128, 129, 768})
  void scoringDoesNotDependOnTheNumberOfOtherCandidates(int dim) {
    var rng = new Random(249);
    float[][] rows = new float[64][dim];
    float[] query = new float[dim];
    for (int d = 0; d < dim; d++) query[d] = rng.nextFloat();
    for (var row : rows) for (int d = 0; d < dim; d++) row[d] = rng.nextFloat();
    float[] full = new float[64];
    VectorUtil.batchSquaredL2(query, rows, full, 64);
    for (int count : new int[] {1, 2, 3, 4, 5, 17, 63}) {
      float[] actual = new float[count];
      VectorUtil.batchSquaredL2(query, rows, actual, count);
      for (int i = 0; i < count; i++)
        assertThat(actual[i]).as("count=%d row=%d", count, i).isEqualTo(full[i]);
    }
  }
}
