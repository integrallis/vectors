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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.core.SimilarityFunction;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

@Tag("unit")
class SegmentIvfVectorsTest {
  @ParameterizedTest
  @EnumSource(SimilarityFunction.class)
  void decodeIsLazyAndConcurrentSearchAndPqRerankingUseBorrowedSegments(SimilarityFunction metric)
      throws Exception {
    int dim = 33;
    float[][] data = new float[192][dim];
    var rng = new Random(250);
    for (int i = 1; i < data.length; i++)
      for (int d = 0; d < dim; d++) data[i][d] = rng.nextFloat() * 2 - 1;
    for (boolean pq : new boolean[] {false, true}) {
      var params = new IvfBuildParams(8, 20, 0f, false, 42, 0);
      if (pq) params = params.withPq(3, 8, -1);
      else if (metric == SimilarityFunction.EUCLIDEAN) params = params.withHarmony(8);
      try (var heap = IvfIndex.build(data, null, metric, params)) {
        IvfIndex mapped;
        try (var arena = Arena.ofShared()) {
          long stride = 192; // padded rows, not dimension * Float.BYTES
          MemorySegment storage = arena.allocate(stride * data.length, 64);
          for (int i = 0; i < data.length; i++)
            for (int d = 0; d < dim; d++)
              storage.set(
                  ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN),
                  stride * i + d * 4L,
                  data[i][d]);
          var reads = new AtomicInteger();
          var source =
              new SegmentIvfVectors(
                  data.length,
                  dim,
                  ordinal -> {
                    reads.incrementAndGet();
                    return storage.asSlice(stride * ordinal, dim * 4L);
                  });
          mapped = IvfIndex.decode(heap.encode(), source, metric);
          assertThat(reads).hasValue(0); // includes COSINE: no eager corpus norm scan
          var jobs = new ArrayList<Callable<Void>>();
          for (int i = 0; i < 24; i++) {
            final int q = i;
            jobs.add(
                () -> {
                  var req = new IvfSearchRequest(data[q], 10, 8, 0, -Float.MAX_VALUE, pq ? 4 : 1);
                  var expected = heap.search(req).hits();
                  var actual = mapped.search(req).hits();
                  assertThat(actual.stream().map(IvfHit::ordinal).toList())
                      .containsExactlyElementsOf(expected.stream().map(IvfHit::ordinal).toList());
                  for (int j = 0; j < actual.size(); j++)
                    assertThat(actual.get(j).score())
                        .isCloseTo(
                            expected.get(j).score(),
                            org.assertj.core.data.Offset.offset(
                                Math.max(1e-6f, 8 * Math.ulp(expected.get(j).score()))));
                  return null;
                });
          }
          try (var pool = Executors.newFixedThreadPool(4)) {
            for (var result : pool.invokeAll(jobs)) result.get(30, TimeUnit.SECONDS);
          }
          assertThat(reads.get()).isPositive();
          mapped.close();
          assertThat(storage.scope().isAlive()).isTrue(); // index does not own its arena
          if (pq) {
            reads.set(0);
            mapped.search(new IvfSearchRequest(data[1], 10, 8, 0, -Float.MAX_VALUE, 1));
            assertThat(reads).hasValue(0); // ADC-only search doesn't fetch full vectors
          }
        }
        // A heap copy would keep working and conceal a lifetime bug.
        assertThatThrownBy(
                () -> mapped.search(new IvfSearchRequest(data[1], 10, 8, 0, -Float.MAX_VALUE, 4)))
            .isInstanceOf(IllegalStateException.class);
      }
    }
  }
}
