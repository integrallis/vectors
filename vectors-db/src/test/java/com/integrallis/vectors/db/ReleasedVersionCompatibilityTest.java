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
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.storage.backend.LocalFileStorageBackend;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * This build against the RELEASED vectors 0.1.52 (manifest version 6), run in a forked JVM from the
 * published jars ({@code -Dvectors.released0152.classpath}, set by the vectors-db build).
 *
 * <p>The rollback case is the one that loses data: 0.1.52 cannot read a version 7 CURRENT, so it
 * used to walk back to the newest version 6 generation and serve it without error, dropping every
 * commit since. This build therefore rewrites the retained older manifests before its first commit,
 * and 0.1.52 has to refuse the collection instead.
 */
@Tag("unit")
class ReleasedVersionCompatibilityTest {

  @TempDir Path dir;

  @Test
  void afterTheFirstCommitHereTheOlderReleaseRefusesInsteadOfRollingBack() throws Exception {
    Path root = dir.resolve("collection");
    assertThat(released("write", root)).isEqualTo("size=780");

    try (VectorCollection c = builder(root).build()) {
      assertThat(c.size()).isEqualTo(780);
      float[][] rows = rows();
      for (int i = 800; i < 900; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
      c.commit();
      assertThat(c.size()).isEqualTo(880);
    }
    try (Stream<Path> gens = Files.list(root)) {
      for (Path gen : gens.filter(p -> p.getFileName().toString().startsWith("gen-")).toList()) {
        assertThat(version(gen)).as("manifest of %s", gen.getFileName()).isEqualTo(7);
      }
    }

    String older = released("open", root);
    assertThat(older)
        .as("0.1.52 must refuse, not roll back")
        .startsWith("ERROR")
        .contains("manifest format version 7");

    try (VectorCollection c = builder(root).build()) {
      assertThat(c.size()).as("nothing lost").isEqualTo(880);
      assertThat(c.get("v850").text()).isEqualTo("t850");
      assertThat(c.get("v301").text()).isEqualTo("t301");
    }
  }

  @Test
  void openingWithoutCommittingLeavesTheCollectionReadableByTheOlderRelease() throws Exception {
    Path root = dir.resolve("collection");
    released("write", root);
    try (VectorCollection c = builder(root).build()) {
      assertThat(c.size()).isEqualTo(780);
    }
    assertThat(released("open", root)).isEqualTo("size=780");
  }

  @Test
  void followerPullsChunkedGenerationsTheOlderReleaseShipped() throws Exception {
    Path remote = dir.resolve("remote");
    assertThat(released("shipChunked", remote, dir.resolve("leader"))).isEqualTo("size=500");
    assertThat(remote.resolve("replication-v1")).exists();
    try (VectorCollection c =
        builder(dir.resolve("follower"))
            .objectStore(new LocalFileStorageBackend(remote), "")
            .build()) {
      assertThat(c.size()).isEqualTo(500);
      assertThat(c.get("v450").text()).isEqualTo("t450");
    }
  }

  @Test
  void pullOverAGenerationTheOlderReleaseAlreadyPulledIsANoOp() throws Exception {
    // The older follower stores the version 6 manifest as shipped; this build must accept it as the
    // same generation rather than report that it differs.
    Path remote = dir.resolve("remote");
    released("shipChunked", remote, dir.resolve("leader"));
    Path follower = dir.resolve("follower");
    assertThat(released("follow", remote, follower)).isEqualTo("size=500");
    long current = GenerationDirectory.readCurrent(follower);
    assertThat(version(follower.resolve(FileFormat.generationDirName(current)))).isEqualTo(6);

    assertThat(GenerationSync.pull(new LocalFileStorageBackend(remote), "", follower))
        .isEqualTo(current);
  }

  @Test
  void aFollowerThatPullsANewerGenerationIsRefusedByTheOlderRelease() throws Exception {
    // The follower holds version 6 generations its 0.1.52 self pulled; this build then pulls a
    // version 7 generation into it. 0.1.52 must refuse the follower, not walk CURRENT back.
    Path remote = dir.resolve("remote");
    Path leader = dir.resolve("leader");
    Path follower = dir.resolve("follower");
    assertThat(released("shipLegacy", remote, leader)).isEqualTo("size=780");
    assertThat(released("follow", remote, follower)).isEqualTo("size=780");

    var backend = new LocalFileStorageBackend(remote);
    GenerationShippingSubscriber shipper = new GenerationShippingSubscriber(backend, "");
    try (VectorCollection c = builder(leader).replicateTo(shipper).build()) {
      float[][] rows = rows();
      for (int i = 800; i < 850; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
      c.commit();
    } finally {
      shipper.close();
    }
    long shipped = GenerationSync.currentGeneration(backend, "");
    assertThat(GenerationSync.pull(backend, "", follower)).isEqualTo(shipped);

    assertThat(released("open", follower))
        .as("0.1.52 must refuse the follower, not roll it back")
        .startsWith("ERROR")
        .contains("manifest format version 7");
    try (VectorCollection c = builder(follower).build()) {
      assertThat(c.size()).isEqualTo(830);
    }
  }

  @Test
  void advancingCurrentToAnAlreadyPulledGenerationAlsoUpgradesOlderManifests() throws Exception {
    // The other publishing branch of pull: the generation directory is already local but CURRENT
    // still points at an older generation.
    Path remote = dir.resolve("remote");
    Path leader = dir.resolve("leader");
    Path follower = dir.resolve("follower");
    released("shipLegacy", remote, leader);
    released("follow", remote, follower);
    long olderCurrent = GenerationDirectory.readCurrent(follower);
    var backend = new LocalFileStorageBackend(remote);
    GenerationShippingSubscriber shipper = new GenerationShippingSubscriber(backend, "");
    try (VectorCollection c = builder(leader).replicateTo(shipper).build()) {
      float[][] rows = rows();
      for (int i = 800; i < 850; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
      c.commit();
    } finally {
      shipper.close();
    }
    long shipped = GenerationSync.pull(backend, "", follower);
    // Put the follower back in the half-published state: older manifests at version 6 (from their
    // .bak copies) and CURRENT at the older generation, with the new directory already present.
    try (Stream<Path> gens = Files.list(follower)) {
      for (Path gen : gens.filter(p -> p.getFileName().toString().startsWith("gen-")).toList()) {
        Path bak = gen.resolve(FileFormat.MANIFEST_FILE + ".v6.bak");
        if (Files.exists(bak)) {
          Files.copy(
              bak,
              gen.resolve(FileFormat.MANIFEST_FILE),
              java.nio.file.StandardCopyOption.REPLACE_EXISTING);
          Files.delete(bak);
        }
      }
    }
    GenerationDirectory.writeCurrentAtomic(follower, olderCurrent);
    assertThat(version(follower.resolve(FileFormat.generationDirName(olderCurrent)))).isEqualTo(6);

    assertThat(GenerationSync.pull(backend, "", follower)).isEqualTo(shipped);
    assertThat(version(follower.resolve(FileFormat.generationDirName(olderCurrent)))).isEqualTo(7);
    assertThat(released("open", follower)).startsWith("ERROR");
  }

  @Test
  void recoveryDoesNotFallBackPastAGenerationANewerBuildWrote() throws Exception {
    // Protects the next format bump the way 0.1.52 was not protected against this one.
    Path root = dir.resolve("collection");
    float[][] rows = rows();
    try (VectorCollection c = builder(root).build()) {
      for (int i = 0; i < 100; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
      c.commit();
      for (int i = 100; i < 200; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
      c.commit();
    }
    Path current =
        root.resolve(FileFormat.generationDirName(GenerationDirectory.readCurrent(root)));
    Path manifest = current.resolve(FileFormat.MANIFEST_FILE);
    byte[] bytes = Files.readAllBytes(manifest);
    ByteBuffer.wrap(bytes)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putInt(4, FileFormat.VERSION_MANIFEST + 1);
    Files.write(manifest, bytes);

    org.assertj.core.api.Assertions.assertThatThrownBy(() -> builder(root).build().close())
        .rootCause()
        .hasMessageContaining("newer build")
        .hasMessageContaining("does not fall back");
  }

  @Test
  void aVersion6CollectionWithNoIntactGenerationIsNotReportedAsNeedingMigration() throws Exception {
    // Version 6 is readable here, so it is not a "foreign" format: advising a migration for a
    // collection whose payloads are all corrupt would send the user down the wrong path.
    Path root = dir.resolve("collection");
    released("write", root);
    try (Stream<Path> gens = Files.list(root)) {
      for (Path gen : gens.filter(p -> p.getFileName().toString().startsWith("gen-")).toList()) {
        Path idmap = gen.resolve(FileFormat.IDMAP_FILE);
        byte[] b = Files.readAllBytes(idmap);
        b[b.length - 1] ^= 1;
        Files.write(idmap, b);
      }
    }
    Throwable failure =
        org.assertj.core.api.Assertions.catchThrowable(() -> builder(root).build().close());
    assertThat(failure).isNotNull();
    Throwable root0 = failure;
    while (root0.getCause() != null) root0 = root0.getCause();
    assertThat(root0.getMessage()).doesNotContain("ManifestMigration");
  }

  // ---------------------------------------------------------------------------

  private static VectorCollectionBuilder builder(Path root) {
    return VectorCollection.builder()
        .dimension(12)
        .metric(SimilarityFunction.COSINE)
        .indexType(IndexType.HNSW)
        .hnswM(8)
        .hnswEfConstruction(40)
        .hnswBuildThreads(1)
        .storagePath(root.toAbsolutePath());
  }

  /** The same rows {@code ReleasedCollectionTool} writes. */
  private static float[][] rows() {
    Random random = new Random(424242L);
    float[][] rows = new float[1_000][12];
    for (float[] row : rows) for (int d = 0; d < 12; d++) row[d] = (float) random.nextGaussian();
    return rows;
  }

  private static int version(Path genDir) throws IOException {
    byte[] head = Files.readAllBytes(genDir.resolve(FileFormat.MANIFEST_FILE));
    return ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN).getInt(4);
  }

  /** Runs the released-build tool and returns its last stdout line. */
  private static String released(String mode, Path... paths) throws Exception {
    String classpath = System.getProperty("vectors.released0152.classpath");
    assertThat(classpath).as("released 0.1.52 classpath from the build").isNotBlank();
    Path tool =
        Path.of(
            ReleasedVersionCompatibilityTest.class
                .getResource("/fixtures/ReleasedCollectionTool.java")
                .toURI());
    List<String> command =
        new java.util.ArrayList<>(
            List.of(
                Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                "--add-modules",
                "jdk.incubator.vector",
                "-cp",
                classpath,
                tool.toString(),
                mode));
    for (Path p : paths) command.add(p.toAbsolutePath().toString());
    Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
    String output;
    try (InputStream in = process.getInputStream()) {
      // Read to the end before waiting, or a full pipe deadlocks the child.
      output = new String(in.readAllBytes(), StandardCharsets.UTF_8);
    }
    assertThat(process.waitFor(5, TimeUnit.MINUTES)).isTrue();
    String last =
        output
            .lines()
            .filter(l -> l.startsWith("size=") || l.startsWith("ERROR"))
            .reduce((x, y) -> y)
            .orElse("NO RESULT: " + output);
    return last;
  }
}
