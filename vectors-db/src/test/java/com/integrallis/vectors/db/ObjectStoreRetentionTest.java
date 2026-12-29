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
import com.integrallis.vectors.storage.backend.HeapStorageBackend;
import java.nio.file.Path;
import java.util.Set;
import java.util.stream.Collectors;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class ObjectStoreRetentionTest {
  @ParameterizedTest
  @ValueSource(ints = {1, 2, 4})
  void collectionRetentionBoundsRemoteGenerationsAndPreservesColdRestore(
      int retained, @TempDir Path root) throws Exception {
    var backend = new HeapStorageBackend();
    byte[] unrelated = {1, 2, 3};
    backend.put("docs-other/gen-0000000000000001/manifest.json", unrelated);
    backend.put("docs/notes", unrelated);
    try (var collection =
        VectorCollection.builder()
            .dimension(2)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.FLAT)
            .storagePath(root.resolve("producer"))
            .objectStore(backend, "docs")
            .retainGenerations(retained)
            .build()) {
      for (int generation = 1; generation <= 7; generation++) {
        collection.add(Document.of("doc-" + generation, new float[] {generation, 1}));
        collection.commit();
      }
    }
    Set<String> generations =
        backend.list("docs/gen-").stream()
            .map(key -> key.substring(0, key.lastIndexOf('/')))
            .collect(Collectors.toSet());
    assertThat(generations).hasSize(retained);
    assertThat(backend.get("docs/notes")).isEqualTo(unrelated);
    assertThat(backend.get("docs-other/gen-0000000000000001/manifest.json")).isEqualTo(unrelated);
    try (var restored =
        VectorCollection.builder()
            .dimension(2)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.FLAT)
            .storagePath(root.resolve("empty-cache"))
            .objectStore(backend, "docs")
            .retainGenerations(retained)
            .build()) {
      assertThat(restored.size()).isEqualTo(7);
      assertThat(restored.get("doc-7").vector()).containsExactly(7, 1);
    }
  }
}
