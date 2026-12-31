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
package com.integrallis.vectors.db.storage;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.SearchRequest;
import com.integrallis.vectors.db.SearchResult;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.VectorCollectionBuilder;
import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Opens a collection written by the released vectors 0.1.52 (manifest version 6), which records no
 * HNSW seed: directly, and after an optional {@link ManifestMigration}. The fixture's bytes come
 * from the Maven Central jars, through {@code GenerateManifestV6Fixture}, not from this build.
 */
@Tag("unit")
class ManifestV6UpgradeTest {

  @TempDir Path dir;

  private Path fixtureCopy() throws IOException, URISyntaxException {
    Path source =
        Path.of(
                ManifestV6UpgradeTest.class
                    .getResource("/fixtures/manifest-v6-hnsw-0.1.52/CURRENT")
                    .toURI())
            .getParent();
    Path target = dir.resolve("collection");
    try (Stream<Path> files = Files.walk(source)) {
      for (Path p : files.toList()) {
        Path out = target.resolve(source.relativize(p).toString());
        if (Files.isDirectory(p)) {
          Files.createDirectories(out);
        } else {
          Files.copy(p, out);
        }
      }
    }
    return target;
  }

  private static VectorCollection open(Path root, boolean migrate, Long seed) {
    VectorCollectionBuilder b =
        VectorCollection.builder()
            .dimension(8)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.HNSW)
            .hnswM(8)
            .hnswEfConstruction(40)
            .hnswBuildThreads(1)
            .storagePath(root)
            .migrateOlderFormats(migrate);
    if (seed != null) b.hnswSeed(seed);
    return b.build();
  }

  @Test
  void fixtureIsVersion6() throws Exception {
    Path root = fixtureCopy();
    assertThat(ManifestMigration.inspect(root))
        .isNotEmpty()
        .allSatisfy(r -> assertThat(r.fromVersion()).isEqualTo(6));
  }

  @Test
  void version6CollectionOpensAndSearchesUnchangedThenWritesVersion7() throws Exception {
    Path root = fixtureCopy();
    Path newest = newestGeneration(root);
    byte[] manifestBefore = Files.readAllBytes(newest.resolve(FileFormat.MANIFEST_FILE));
    byte[] graphBefore = Files.readAllBytes(newest.resolve(FileFormat.GRAPH_FILE));
    List<String> expected = Files.readAllLines(root.resolve("expected-answers.txt"));

    try (VectorCollection c = open(root, false, null)) {
      assertThat(c.size()).isEqualTo(300);
      assertThat(c.get("v123").text()).isEqualTo("text-123");
      assertThat(answers(c)).as("the 0.1.52 answers").isEqualTo(expected);
      assertThat(c.config().hnswParams().seed())
          .as("a version 6 generation records no seed")
          .isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
    }
    // Opening rewrote nothing.
    assertThat(Files.readAllBytes(newest.resolve(FileFormat.MANIFEST_FILE)))
        .isEqualTo(manifestBefore);
    assertThat(Files.readAllBytes(newest.resolve(FileFormat.GRAPH_FILE))).isEqualTo(graphBefore);
    assertThat(newest.resolve(FileFormat.MANIFEST_FILE + ".v6.bak")).doesNotExist();

    try (VectorCollection c = open(root, false, 7L)) {
      c.add(Document.of("extra", new float[] {1, 2, 3, 4, 5, 6, 7, 8}));
      c.commit();
    }
    Path next = newestGeneration(root);
    assertThat(next).isNotEqualTo(newest);
    assertThat(GenerationDirectory.peekManifestVersion(next))
        .isEqualTo(FileFormat.VERSION_MANIFEST);
    assertThat(Manifest.readFrom(next.resolve(FileFormat.MANIFEST_FILE)).hnswSeed()).hasValue(7L);
    try (VectorCollection c = open(root, false, null)) {
      assertThat(c.size()).isEqualTo(301);
      assertThat(c.config().hnswParams().seed()).isEqualTo(7L);
    }
  }

  @Test
  void migratedVersion6CollectionKeepsDocumentsGraphAndAnswers() throws Exception {
    Path root = fixtureCopy();
    Path newest = newestGeneration(root);
    byte[] graphBefore = Files.readAllBytes(newest.resolve(FileFormat.GRAPH_FILE));
    List<String> expected = Files.readAllLines(root.resolve("expected-answers.txt"));

    try (VectorCollection c = open(root, true, null)) {
      assertThat(c.size()).isEqualTo(300);
      assertThat(c.get("v123").text()).isEqualTo("text-123");
      assertThat(answers(c)).isEqualTo(expected);
      // No seed was recorded by 0.1.52, so the default applies until a commit records one.
      assertThat(c.config().hnswParams().seed())
          .isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
    }
    Manifest migrated = Manifest.readFrom(newest.resolve(FileFormat.MANIFEST_FILE));
    assertThat(migrated.hnswSeed()).isEmpty();
    assertThat(migrated.liveCount()).isEqualTo(300);
    assertThat(Files.readAllBytes(newest.resolve(FileFormat.GRAPH_FILE))).isEqualTo(graphBefore);
    assertThat(newest.resolve(FileFormat.MANIFEST_FILE + ".v6.bak")).exists();
  }

  @Test
  void firstCommitAfterMigrationRecordsTheSeed() throws Exception {
    Path root = fixtureCopy();
    try (VectorCollection c = open(root, true, 7L)) {
      c.add(Document.of("extra", new float[] {1, 2, 3, 4, 5, 6, 7, 8}));
      c.commit();
    }
    assertThat(
            Manifest.readFrom(newestGeneration(root).resolve(FileFormat.MANIFEST_FILE)).hnswSeed())
        .hasValue(7L);
    try (VectorCollection c = open(root, false, null)) {
      assertThat(c.config().hnswParams().seed()).isEqualTo(7L);
      assertThat(c.size()).isEqualTo(301);
    }
  }

  private static List<String> answers(VectorCollection c) {
    Random random = new Random(20261230L);
    float[][] rows = new float[300][8];
    for (float[] row : rows) for (int d = 0; d < 8; d++) row[d] = (float) random.nextGaussian();
    List<String> out = new ArrayList<>();
    for (int q = 0; q < 10; q++) {
      StringBuilder line = new StringBuilder();
      for (SearchResult.Hit h : c.search(SearchRequest.builder(rows[q * 29], 5).build()).hits()) {
        if (line.length() > 0) line.append(',');
        line.append(h.id());
      }
      out.add(line.toString());
    }
    return out;
  }

  private static Path newestGeneration(Path root) throws IOException {
    try (Stream<Path> gens = Files.list(root)) {
      return gens.filter(p -> p.getFileName().toString().startsWith("gen-"))
          .sorted()
          .reduce((a, b) -> b)
          .orElseThrow();
    }
  }
}
