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
package com.integrallis.vectors.studio.core.connection;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.storage.FileFormat;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.stream.Stream;
import java.util.zip.CRC32;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Studio opens a collection whose manifests are version 6 (#231) instead of listing it as needing a
 * migration first. The fixture is a collection this build wrote, with its manifests rewritten as
 * the version 6 header they extend.
 */
class StudioVersion6CollectionTest {

  @TempDir Path dataDir;

  @Test
  void version6CollectionIsOpenedAndStillOfferedAMigration() throws Exception {
    Path root = dataDir.resolve("legacy");
    try (VectorCollection c =
        VectorCollection.builder()
            .dimension(4)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.FLAT)
            .storagePath(root)
            .build()) {
      for (int i = 0; i < 25; i++) c.add(Document.of("d" + i, new float[] {i, 1, 2, 3}));
      c.commit();
    }
    try (Stream<Path> gens = Files.list(root)) {
      for (Path gen : gens.filter(p -> p.getFileName().toString().startsWith("gen-")).toList()) {
        downgradeToVersion6(gen.resolve(FileFormat.MANIFEST_FILE));
      }
    }

    try (EmbeddedStudioBackend backend = EmbeddedStudioBackend.open(dataDir)) {
      CollectionSummary summary = backend.describe("legacy");
      assertThat(summary.size()).as("opened, not just listed").isEqualTo(25);
      assertThat(summary.format().version()).isEqualTo(6);
      assertThat(summary.format().migratable()).isTrue();
    }
  }

  private static void downgradeToVersion6(Path manifest) throws Exception {
    byte[] v6 = Arrays.copyOf(Files.readAllBytes(manifest), 200);
    ByteBuffer buf = ByteBuffer.wrap(v6).order(ByteOrder.LITTLE_ENDIAN);
    buf.putInt(4, 6).putInt(8, 200).putInt(12, buf.getInt(12) & 0x3);
    CRC32 crc = new CRC32();
    crc.update(v6, 0, 196);
    buf.putInt(196, (int) crc.getValue());
    Files.write(manifest, v6);
  }
}
