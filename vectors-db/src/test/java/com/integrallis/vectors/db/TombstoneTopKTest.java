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

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import java.nio.file.Path;
import java.util.Collections;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

class TombstoneTopKTest {
  @TempDir Path root;

  @ParameterizedTest
  @CsvSource({
    "FLAT,false,false",
    "FLAT,false,true",
    "FLAT,true,false",
    "FLAT,true,true",
    "HNSW,false,false",
    "HNSW,false,true",
    "HNSW,true,false",
    "HNSW,true,true"
  })
  void deadNearestRowDoesNotConsumeALiveResult(
      IndexType index, boolean persistent, boolean replace) {
    var builder =
        VectorCollection.builder()
            .dimension(2)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(index);
    if (persistent) builder.storagePath(root);
    try (var collection = builder.build()) {
      collection.add(Document.of("dead", new float[] {0, 0}));
      collection.add(Document.of("near", new float[] {1, 0}));
      collection.add(Document.of("far", new float[] {2, 0}));
      collection.commit();
      if (replace) collection.upsert(Document.of("dead", new float[] {100, 0}));
      else collection.delete("dead");
      collection.commit();
      assertThat(collection.search(SearchRequest.builder(new float[] {0, 0}, 2).build()).hits())
          .extracting(SearchResult.Hit::id)
          .containsExactly("near", "far");
    }
  }

  @Test
  void sharedCosineBatchRefillsAfterTombstoneFiltering() {
    try (var collection =
        VectorCollection.builder()
            .dimension(128)
            .metric(SimilarityFunction.COSINE)
            .indexType(IndexType.FLAT)
            .build()) {
      collection.add(Document.of("dead", vector(1, 0)));
      collection.add(Document.of("near", vector(0.9f, 0.1f)));
      collection.add(Document.of("far", vector(0.8f, 0.2f)));
      collection.commit();
      collection.delete("dead");
      collection.commit();
      var request = SearchRequest.builder(vector(1, 0), 2).build();
      int queries = Math.max(64, 4 * Runtime.getRuntime().availableProcessors());
      var results = collection.searchBatch(Collections.nCopies(queries, request));
      assertThat(results).hasSize(queries);
      for (var result : results) {
        assertThat(result.hits()).extracting(SearchResult.Hit::id).containsExactly("near", "far");
      }
    }
  }

  private static float[] vector(float a, float b) {
    var vector = new float[128];
    vector[0] = a;
    vector[1] = b;
    return vector;
  }
}
