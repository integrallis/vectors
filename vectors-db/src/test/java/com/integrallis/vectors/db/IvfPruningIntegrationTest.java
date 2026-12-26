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
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.MetadataValue;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.core.filter.Filters;
import com.integrallis.vectors.ivf.IvfIndex;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

@Tag("unit")
class IvfPruningIntegrationTest {
  private static final int DIM = 33;

  private VectorCollectionBuilder builder(int keyDims) {
    return VectorCollection.builder()
        .dimension(DIM)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.IVF_FLAT)
        .ivfK(8)
        .ivfNprobe(4)
        .ivfSeed(42)
        .ivfHarmonyKeyDims(keyDims);
  }

  @ParameterizedTest
  @ValueSource(ints = {1, 8, DIM})
  void sameRoutesReturnSameNeighborsBeforeAndAfterReopen(int keyDims, @TempDir Path dir)
      throws Exception {
    var rng = new Random(249);
    float[][] data = new float[320][DIM];
    for (var row : data) for (int d = 0; d < DIM; d++) row[d] = rng.nextFloat() * (d + 1);
    try (var baseline = builder(0).build();
        var pruned = builder(keyDims).build();
        var persistent = builder(keyDims).storagePath(dir).build()) {
      for (int i = 0; i < data.length; i++) {
        var doc =
            new Document(
                "doc-" + i,
                data[i],
                null,
                Map.of("group", MetadataValue.of(i % 2 == 0 ? "a" : "b")));
        baseline.add(doc);
        pruned.add(doc);
        persistent.add(doc);
      }
      baseline.commit();
      pruned.commit();
      persistent.commit();
      compareQueries(baseline, pruned, data);
      compareQueries(baseline, persistent, data);
      try (var files = Files.walk(dir)) {
        var graphs = files.filter(p -> p.getFileName().toString().equals("graph.bin")).toList();
        assertThat(graphs).isNotEmpty();
        for (var graph : graphs) {
          try (var decoded =
              IvfIndex.decode(Files.readAllBytes(graph), data, SimilarityFunction.EUCLIDEAN)) {
            for (int c = 0; c < decoded.k(); c++) {
              if (decoded.partition(c).size() > 0)
                assertThat(decoded.partition(c).keyDimensions()).hasSize(keyDims);
            }
          }
        }
      }
    }
    try (var baseline = builder(0).build();
        var reopened = builder(keyDims).storagePath(dir).build()) {
      for (int i = 0; i < data.length; i++)
        baseline.add(
            new Document(
                "doc-" + i,
                data[i],
                null,
                Map.of("group", MetadataValue.of(i % 2 == 0 ? "a" : "b"))));
      baseline.commit();
      compareQueries(baseline, reopened, data);
    }
  }

  private void compareQueries(VectorCollection baseline, VectorCollection actual, float[][] data) {
    for (int q = 0; q < 12; q++) {
      for (float factor : new float[] {1f, 2f}) {
        for (boolean filtered : new boolean[] {false, true}) {
          var request =
              SearchRequest.builder(data[q], 10).searchListSize(4).overQueryFactor(factor);
          if (filtered) request.filter(Filters.eq("group", "a"));
          var expected = baseline.search(request.build()).hits();
          var found = actual.search(request.build()).hits();
          assertThat(found.stream().map(SearchResult.Hit::id).toList())
              .containsExactlyElementsOf(expected.stream().map(SearchResult.Hit::id).toList());
          for (int i = 0; i < found.size(); i++)
            assertThat(found.get(i).score())
                .isCloseTo(
                    expected.get(i).score(),
                    org.assertj.core.data.Offset.offset(8 * Math.ulp(expected.get(i).score())));
        }
      }
    }
  }

  @Test
  void unsupportedOptionsAreRejectedInsteadOfSilentlyIgnored() {
    assertThatIllegalArgumentException().isThrownBy(() -> builder(-1));
    assertThatIllegalArgumentException().isThrownBy(() -> builder(DIM + 1).build());
    assertThatIllegalArgumentException()
        .isThrownBy(() -> builder(8).metric(SimilarityFunction.COSINE).build());
    assertThatIllegalArgumentException()
        .isThrownBy(() -> builder(8).indexType(IndexType.IVF_PQ).build());
    assertThatIllegalArgumentException()
        .isThrownBy(() -> builder(8).indexType(IndexType.HNSW).build());
  }
}
