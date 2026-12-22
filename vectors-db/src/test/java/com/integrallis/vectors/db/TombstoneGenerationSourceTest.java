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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.db.storage.Manifest;
import java.io.IOException;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;

@Tag("unit")
class TombstoneGenerationSourceTest {
  @TempDir Path directory;

  @ParameterizedTest
  @EnumSource(
      value = IndexType.class,
      names = {"FLAT", "HNSW"})
  void copiesDurablePayloadsWhenTheDestinationHasNoHardLinkSupport(IndexType index)
      throws Exception {
    Path predecessor = fixture(index);
    Manifest manifest = Manifest.readFrom(predecessor.resolve(FileFormat.MANIFEST_FILE));
    var source = new TombstoneGenerationSource(predecessor, manifest, new byte[] {1, 2, 3});
    try (var zip =
        FileSystems.newFileSystem(directory.resolve("copy.zip"), Map.of("create", "true"))) {
      Path target = zip.getPath("/");
      source.writeVectors(target.resolve("vectors.bin"));
      source.writeIdmap(target.resolve("idmap.bin"));
      source.writeMetadata(target.resolve("metadata.bin"));
      if (index == IndexType.HNSW) {
        source.writeGraph(target.resolve("graph.bin"));
      }
      source.writeTombstones(target.resolve("tombstones.bin"));
      for (String name : List.of("vectors.bin", "idmap.bin", "metadata.bin")) {
        assertThat(Files.readAllBytes(target.resolve(name)))
            .isEqualTo(Files.readAllBytes(predecessor.resolve(name)));
      }
      if (index == IndexType.HNSW) {
        assertThat(Files.readAllBytes(target.resolve("graph.bin")))
            .isEqualTo(Files.readAllBytes(predecessor.resolve("graph.bin")));
      }
      assertThat(Files.readAllBytes(target.resolve("tombstones.bin")))
          .containsExactly((byte) 1, (byte) 2, (byte) 3);
    }
  }

  @ParameterizedTest
  @CsvSource({"vectors.bin,-1", "metadata.bin,1", "idmap.bin,1", "graph.bin,-1"})
  void incompleteReuseDoesNotPublishAndCanBeRetried(String name, int sizeChange) throws Exception {
    Path predecessor = fixture(IndexType.HNSW);
    Path root = predecessor.getParent();
    Manifest manifest = Manifest.readFrom(predecessor.resolve(FileFormat.MANIFEST_FILE));
    Path payload = predecessor.resolve(name);
    byte[] original = Files.readAllBytes(payload);
    Files.write(payload, Arrays.copyOf(original, original.length + sizeChange));
    long next = manifest.generationNumber() + 1;
    // Exercise failure after other payload links may have been created, then retry the same slot.
    var source = new TombstoneGenerationSource(predecessor, manifest, new byte[0]);
    Manifest nextManifest =
        new Manifest(
            manifest.dimension(),
            manifest.metric(),
            manifest.indexType(),
            manifest.quantizerKind(),
            next,
            manifest.createdEpochMillis(),
            manifest.liveCount(),
            manifest.vectorsBinLength(),
            manifest.vectorsBinCrc32(),
            manifest.metadataBinLength(),
            manifest.metadataBinCrc32(),
            manifest.idmapBinLength(),
            manifest.idmapBinCrc32(),
            manifest.graphBinLength(),
            manifest.graphBinCrc32(),
            0,
            0,
            0,
            0,
            0,
            manifest.vectorsNormalized(),
            manifest.recipeHash());
    assertThatThrownBy(() -> GenerationDirectory.writeGeneration(root, next, source, nextManifest))
        .isInstanceOf(IOException.class)
        .hasMessageContaining("length differs from manifest");
    assertThat(GenerationDirectory.readCurrent(root)).isEqualTo(manifest.generationNumber());
    assertThat(root.resolve(FileFormat.generationDirName(next))).doesNotExist();
    assertThat(root.resolve(FileFormat.generationTmpDirName(next))).doesNotExist();
    Files.write(payload, original);
    GenerationDirectory.writeGeneration(root, next, source, nextManifest);
    try (var reopened = DeletionGenerationReuseTest.builder(root, IndexType.HNSW).build()) {
      assertThat(reopened.generationNumber()).isEqualTo(next);
      assertThat(reopened.size()).isEqualTo(128);
      assertThat(reopened.get("doc-1").vector())
          .containsExactly(IncrementalShippingContractTest.document(1, 0).vector());
    }
  }

  private Path fixture(IndexType index) {
    Path root = directory.resolve("producer");
    try (var producer = DeletionGenerationReuseTest.builder(root, index).build()) {
      for (int i = 0; i < 128; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      return DeletionGenerationReuseTest.generation(root, producer);
    }
  }
}
