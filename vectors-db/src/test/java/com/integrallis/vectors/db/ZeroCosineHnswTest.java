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
package com.integrallis.vectors.db;

import static org.assertj.core.api.Assertions.*;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

@Tag("unit")
class ZeroCosineHnswTest {
  @Test
  void zeroRowsSurviveBuildAppendAndReopen(@TempDir Path dir) {
    for (int dim : new int[] {4, 65}) {
      for (boolean normalized : new boolean[] {false, true}) {
        for (boolean persistent : new boolean[] {false, true}) {
          var builder =
              VectorCollection.builder()
                  .dimension(dim)
                  .metric(SimilarityFunction.COSINE)
                  .indexType(IndexType.HNSW)
                  .hnswM(16)
                  .hnswEfConstruction(200)
                  .hnswBuildThreads(1)
                  .normalizeCosineVectors(normalized);
          if (persistent) builder.storagePath(dir.resolve(dim + "-" + normalized));
          var config = builder;
          List<Document> docs = new ArrayList<>();
          Random random = new Random(186);
          for (int i = 0; i < 64; i++) {
            float[] v = new float[dim];
            if (i != 11 && i != 63) for (int d = 0; d < dim; d++) v[d] = random.nextFloat() * 2 - 1;
            docs.add(Document.of("row-" + i, v));
          }
          try (var collection = config.build()) {
            collection.addAll(docs);
            collection.commit();
            check(collection, dim, 64);
            collection.add(Document.of("zero-appended", new float[dim]));
            collection.commit();
            check(collection, dim, 65);
          }
          if (persistent)
            try (var collection = config.build()) {
              check(collection, dim, 65);
            }
        }
      }
    }
  }

  @Test
  void allZeroRowsAreRetainedAndUnrelatedNonfiniteRowsAreRefused() {
    try (var collection =
        VectorCollection.builder()
            .dimension(4)
            .metric(SimilarityFunction.COSINE)
            .indexType(IndexType.HNSW)
            .hnswBuildThreads(1)
            .build()) {
      for (int i = 0; i < 32; i++) collection.add(Document.of("zero-" + i, new float[4]));
      collection.commit();
      var hits = collection.search(SearchRequest.builder(new float[4], 32).build()).hits();
      assertThat(hits).hasSize(32);
      assertThat(hits).extracting(SearchResult.Hit::id).doesNotHaveDuplicates();
      for (var hit : hits) assertThat(hit.score()).isEqualTo(.5f);
      for (float invalid :
          new float[] {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}) {
        var bad = Document.of("invalid", new float[] {invalid, 0, 0, 0});
        assertThatThrownBy(() -> collection.add(bad)).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(
                () ->
                    collection.addAll(
                        List.of(Document.of("valid-before-invalid", new float[4]), bad)))
            .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> collection.upsert(Document.of("zero-0", bad.vector())))
            .isInstanceOf(IllegalArgumentException.class);
        collection.commit();
        assertThat(collection.search(SearchRequest.builder(new float[4], 40).build()).hits())
            .extracting(SearchResult.Hit::id)
            .containsExactlyInAnyOrderElementsOf(
                java.util.stream.IntStream.range(0, 32).mapToObj(i -> "zero-" + i).toList());
      }
    }
  }

  private static void check(VectorCollection c, int dim, int size) {
    var zeros = c.search(SearchRequest.builder(new float[dim], size).build());
    assertThat(zeros.hits()).hasSize(size);
    for (var hit : zeros.hits()) assertThat(hit.score()).isEqualTo(.5f);
    float[] q = new float[dim];
    q[0] = 1;
    var hits = c.search(SearchRequest.builder(q, size).build()).hits();
    assertThat(hits).hasSize(size);
    for (var hit : hits) {
      assertThat(Float.isFinite(hit.score())).isTrue();
      if (hit.id().equals("row-11")
          || hit.id().equals("row-63")
          || hit.id().equals("zero-appended")) assertThat(hit.score()).isEqualTo(.5f);
    }
  }
}
