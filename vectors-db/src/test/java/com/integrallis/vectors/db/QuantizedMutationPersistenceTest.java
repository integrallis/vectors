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
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.Manifest;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

class QuantizedMutationPersistenceTest {
  @TempDir Path root;

  @ParameterizedTest
  @CsvSource({"FLAT,SQ4", "FLAT,SQ8", "HNSW,SQ4", "HNSW,SQ8"})
  void deleteAndReplaceKeepCodesAlignedWithPhysicalOrdinals(
      IndexType index, QuantizerKind quantizer) throws Exception {
    var builder =
        VectorCollection.builder()
            .dimension(16)
            .metric(SimilarityFunction.EUCLIDEAN)
            .storagePath(root)
            .indexType(index)
            .quantizer(quantizer);
    List<String> ranking;
    try (var collection = builder.build()) {
      for (int i = 0; i < 128; i++) {
        collection.add(document(i, 0));
      }
      collection.commit();
      assertThat(collection.delete("doc-20")).isTrue();
      collection.upsert(document(10, 1));
      collection.commit();
      assertThat(collection.size()).isEqualTo(127);
      var manifest =
          Manifest.readFrom(
              root.resolve(FileFormat.generationDirName(collection.generationNumber()))
                  .resolve(FileFormat.MANIFEST_FILE));
      assertThat(manifest.liveCount() + manifest.tombstoneCount()).isEqualTo(129);
      assertThat(collection.documents()).extracting(Document::id).doesNotContain("doc-20");
      assertThat(
              collection.documents().stream()
                  .filter(d -> d.id().equals("doc-10"))
                  .findFirst()
                  .orElseThrow()
                  .vector())
          .containsExactly(document(10, 1).vector());
      ranking = ranking(collection);
      assertThat(ranking).hasSize(10);
      assertThat(ranking.getFirst()).startsWith("doc-10:");
    }
    try (var reopened = builder.build()) {
      assertThat(reopened.size()).isEqualTo(127);
      assertThat(ranking(reopened)).isEqualTo(ranking);
      reopened.compact();
      var manifest =
          Manifest.readFrom(
              root.resolve(FileFormat.generationDirName(reopened.generationNumber()))
                  .resolve(FileFormat.MANIFEST_FILE));
      assertThat(manifest.liveCount() + manifest.tombstoneCount()).isEqualTo(127);
      assertThat(reopened.documents()).extracting(Document::id).doesNotContain("doc-20");
      assertThat(ranking(reopened).getFirst()).startsWith("doc-10:");
    }
  }

  private static Document document(int id, int revision) {
    var random = new Random(234000L + id * 31L + revision);
    var vector = new float[16];
    for (int i = 0; i < vector.length; i++) {
      vector[i] = random.nextFloat();
    }
    return Document.of("doc-" + id, vector);
  }

  private static List<String> ranking(VectorCollection collection) {
    return collection
        .search(SearchRequest.builder(document(10, 1).vector(), 10).build())
        .hits()
        .stream()
        .map(hit -> hit.id() + ":" + Float.floatToIntBits(hit.score()))
        .toList();
  }
}
