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
import static org.assertj.core.api.Assertions.within;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.MetadataValue;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.core.filter.Filters;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Regression for #230: excluded nearest neighbours must not consume matching result slots. */
@Tag("unit")
class FilteredSearchCompletenessTest {
  @TempDir Path directory;

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void replacedClosedRecordsDoNotConsumeFilteredResultSlots(boolean persistent) {
    int count = 20_000;
    int k = 18_011;
    var random = new Random(7);
    List<Document> originals = new ArrayList<>(count);
    List<Document> current = new ArrayList<>(count);
    List<Document> replacements = new ArrayList<>();
    for (int i = 0; i < count; i++) {
      float[] vector = new float[32];
      for (int d = 0; d < vector.length; d++) {
        vector[d] = (float) random.nextGaussian();
      }
      boolean closed = i % 10 != 0;
      if (closed) vector[0] += 6;
      var original =
          new Document(
              "doc-" + i,
              vector,
              null,
              Map.of("open", MetadataValue.of(true), "ordinal", MetadataValue.of((long) i)));
      originals.add(original);
      var latest =
          closed
              ? new Document(
                  original.id(),
                  vector,
                  null,
                  Map.of("open", MetadataValue.of(false), "ordinal", MetadataValue.of((long) i)))
              : original;
      current.add(latest);
      if (closed) replacements.add(latest);
    }
    // Memory's original workload used default FLAT, and invalidation replaced each closed row.
    // The engine has 38,000 physical ordinals but only 20,000 current documents, 2,000 open.
    var builder =
        VectorCollection.builder()
            .dimension(32)
            .metric(SimilarityFunction.COSINE)
            .indexType(IndexType.FLAT);
    if (persistent) builder.storagePath(directory.resolve("replaced"));
    try (var collection = builder.build();
        var oracle =
            VectorCollection.builder()
                .dimension(32)
                .metric(SimilarityFunction.COSINE)
                .indexType(IndexType.FLAT)
                .build()) {
      collection.addAll(originals);
      collection.commit();
      for (var replacement : replacements) collection.upsert(replacement);
      collection.commit();
      oracle.addAll(current);
      oracle.commit();
      assertThat(collection.size()).isEqualTo(count);
      assertThat(collection.physicalSize()).isEqualTo(count + replacements.size());
      float[] query = new float[32];
      query[0] = 1;
      for (boolean openOnly : new boolean[] {true, false}) {
        var filter = openOnly ? Filters.eq("open", true) : Filters.gte("ordinal", 0);
        var request = SearchRequest.builder(query, k).filter(filter).build();
        var expected = oracle.search(request).hits();
        var actual = collection.search(request).hits();
        int matching = openOnly ? count - replacements.size() : count;
        System.out.printf(
            "REPLACED_FILTER persistent=%s physical=%d matching=%d k=%d oracle=%d actual=%d%n",
            persistent, collection.physicalSize(), matching, k, expected.size(), actual.size());
        assertThat(expected).hasSize(Math.min(k, matching));
        assertThat(actual)
            .extracting(SearchResult.Hit::id)
            .containsExactlyInAnyOrderElementsOf(
                expected.stream().map(SearchResult.Hit::id).toList());
        // Replacement changes ordinal tie-breaking; mapped and heap cosine kernels may differ
        // by a float rounding step. Keep exact top-k membership and the existing cosine tolerance
        // used by WriterGraphLifecycleTest, rather than requiring identical tie ordering.
        for (int rank = 0; rank < actual.size(); rank++) {
          assertThat(actual.get(rank).score()).isCloseTo(expected.get(rank).score(), within(1e-6f));
          if (rank > 0) {
            assertThat(actual.get(rank).score()).isLessThanOrEqualTo(actual.get(rank - 1).score());
          }
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void crowdedQueryReturnsMinKMatchingAgainstAnExactOracle(boolean persistent) {
    int count = 38_000;
    int k = 18_011;
    var random = new Random(230);
    List<Document> documents = new ArrayList<>(count);
    for (int i = 0; i < count; i++) {
      float[] vector = new float[8];
      for (int d = 0; d < vector.length; d++) {
        vector[d] = random.nextFloat();
      }
      vector[0] += i < 18_000 ? 0 : i < 36_000 ? 100 : 200;
      documents.add(
          new Document("doc-" + i, vector, null, Map.of("ordinal", MetadataValue.of((long) i))));
    }
    var builder =
        VectorCollection.builder()
            .dimension(8)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.HNSW)
            .hnswBuildThreads(1);
    if (persistent) {
      builder.storagePath(directory.resolve("hnsw"));
    }
    try (var collection = builder.build();
        var oracle =
            VectorCollection.builder()
                .dimension(8)
                .metric(SimilarityFunction.EUCLIDEAN)
                .indexType(IndexType.FLAT)
                .build()) {
      collection.addAll(documents);
      collection.commit();
      oracle.addAll(documents);
      oracle.commit();
      for (int threshold : new int[] {36_000, 18_000}) {
        var request =
            SearchRequest.builder(new float[8], k)
                .filter(Filters.gte("ordinal", threshold))
                .build();
        var expected = oracle.search(request);
        var actual = collection.search(request);
        int matching = count - threshold;
        System.out.printf(
            "FILTER_COMPLETENESS persistent=%s records=%d matching=%d k=%d oracle=%d actual=%d%n",
            persistent, count, matching, k, expected.hits().size(), actual.hits().size());
        assertThat(expected.hits()).hasSize(Math.min(k, matching));
        assertThat(actual.hits()).hasSameSizeAs(expected.hits());
        assertThat(actual.hits().stream().map(SearchResult.Hit::id).distinct().count())
            .isEqualTo(actual.hits().size());
        for (var hit : actual.hits()) {
          assertThat(Integer.parseInt(hit.id().substring(4))).isGreaterThanOrEqualTo(threshold);
        }
        if (matching < k) {
          assertThat(actual.hits().stream().map(SearchResult.Hit::id).toList())
              .containsExactlyInAnyOrderElementsOf(
                  expected.hits().stream().map(SearchResult.Hit::id).toList());
        }
      }
    }
  }
}
