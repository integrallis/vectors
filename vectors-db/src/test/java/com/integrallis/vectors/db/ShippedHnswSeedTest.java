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

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.storage.backend.HeapStorageBackend;
import com.integrallis.vectors.storage.backend.LocalFileStorageBackend;
import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;
import java.util.zip.CRC32;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The HNSW seed across shipping (#231): a follower keeps the seed its leader shipped, a follower of
 * a not-yet-upgraded (manifest v6) leader can still pull, and a manifest from a newer build is
 * refused with a message that says so.
 */
@Tag("unit")
class ShippedHnswSeedTest {

  private static final int DIM = 8;

  @TempDir Path dir;

  private static VectorCollectionBuilder hnsw(Path root) {
    return VectorCollection.builder()
        .dimension(DIM)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.HNSW)
        .hnswM(8)
        .hnswEfConstruction(40)
        .hnswBuildThreads(1)
        .storagePath(root);
  }

  private static float[] vec(int i) {
    float[] v = new float[DIM];
    for (int d = 0; d < DIM; d++) v[d] = (float) Math.sin(i * 7.0 + d);
    return v;
  }

  @Test
  void followerOpenedBeforeItsFirstPullKeepsTheShippedSeed() throws Exception {
    HeapStorageBackend backend = new HeapStorageBackend();
    GenerationShippingSubscriber shipper = new GenerationShippingSubscriber(backend, "repl/");
    try (VectorCollection leader =
            hnsw(dir.resolve("leader")).hnswSeed(7L).replicateTo(shipper).build();
        VectorCollection follower = hnsw(dir.resolve("follower")).build()) {
      assertThat(follower.config().hnswParams().seed())
          .isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
      for (int i = 0; i < 50; i++) leader.add(Document.of("v" + i, vec(i)));
      leader.commit();
      waitForRemote(backend);

      GenerationSync.pull(backend, "repl/", dir.resolve("follower"));
      assertThat(follower.refresh()).isTrue();
      assertThat(follower.config().hnswParams().seed()).isEqualTo(7L);

      follower.add(Document.of("local", vec(99)));
      follower.commit();
      assertThat(newestManifest(dir.resolve("follower")).hnswSeed())
          .as("the follower's own next generation carries the shipped seed forward")
          .hasValue(7L);
    } finally {
      shipper.close();
    }
  }

  @Test
  void explicitSeedOnTheFollowerIsNotReplacedByTheShippedOne() throws Exception {
    HeapStorageBackend backend = new HeapStorageBackend();
    GenerationShippingSubscriber shipper = new GenerationShippingSubscriber(backend, "repl/");
    try (VectorCollection leader =
            hnsw(dir.resolve("leader")).hnswSeed(7L).replicateTo(shipper).build();
        VectorCollection follower = hnsw(dir.resolve("follower")).hnswSeed(11L).build()) {
      for (int i = 0; i < 50; i++) leader.add(Document.of("v" + i, vec(i)));
      leader.commit();
      waitForRemote(backend);
      GenerationSync.pull(backend, "repl/", dir.resolve("follower"));
      assertThat(follower.refresh()).isTrue();
      assertThat(follower.config().hnswParams().seed()).isEqualTo(11L);
      follower.add(Document.of("local", vec(99)));
      follower.commit();
      assertThat(newestManifest(dir.resolve("follower")).hnswSeed()).hasValue(11L);
    } finally {
      shipper.close();
    }
  }

  @Test
  void followerHydratesFromGenerationsAVersion6LeaderShipped() throws Exception {
    Path remote = copyFixture("shipped-v6-0.1.52");
    try (VectorCollection follower =
        hnsw(dir.resolve("follower"))
            .objectStore(new LocalFileStorageBackend(remote), "")
            .build()) {
      assertThat(follower.size()).isEqualTo(300);
      assertThat(follower.get("v123").text()).isEqualTo("text-123");
      assertThat(follower.search(SearchRequest.builder(vec(1), 5).build()).hits()).hasSize(5);
      assertThat(follower.config().hnswParams().seed())
          .isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
    }
    Manifest local = newestManifest(dir.resolve("follower"));
    assertThat(local.hnswSeed()).as("a v6 generation records no seed").isEmpty();
    assertThat(local.segmentedPayloads()).isTrue();
    assertThat(Files.size(newestManifestPath(dir.resolve("follower"))))
        .as("the pulled generation is stored in the current format")
        .isEqualTo(Manifest.HEADER_SIZE);
  }

  @Test
  void followerPullsAVersion5GenerationThatTheLocalReaderWouldRefuse() throws Exception {
    // Versions 4 and 5 are not read locally without a migration, but a follower must still pull
    // them from a leader that old. Built from a generation this build shipped, rewritten as the
    // version 5 header it extends.
    Path transport = dir.resolve("remote");
    var backend = new LocalFileStorageBackend(transport);
    GenerationShippingSubscriber shipper = new GenerationShippingSubscriber(backend, "");
    try (VectorCollection leader =
        VectorCollection.builder()
            .dimension(DIM)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.FLAT)
            .storagePath(dir.resolve("leader"))
            .replicateTo(shipper)
            .build()) {
      for (int i = 0; i < 20; i++) leader.add(Document.of("v" + i, vec(i)));
      leader.commit();
    } finally {
      shipper.close();
    }
    long generation = GenerationSync.currentGeneration(backend, "");
    String key = FileFormat.generationDirName(generation) + "/" + FileFormat.MANIFEST_FILE;
    byte[] v5 = java.util.Arrays.copyOf(backend.get(key), 200);
    ByteBuffer buf = ByteBuffer.wrap(v5).order(ByteOrder.LITTLE_ENDIAN);
    buf.putInt(4, 5).putInt(8, 200).putInt(12, buf.getInt(12) & 0x1);
    CRC32 crc = new CRC32();
    crc.update(v5, 0, 196);
    buf.putInt(196, (int) crc.getValue());
    backend.put(key, v5);

    Path follower = dir.resolve("follower");
    assertThat(GenerationSync.pull(backend, "", follower)).isEqualTo(generation);
    Manifest local =
        Manifest.readFrom(
            follower
                .resolve(FileFormat.generationDirName(generation))
                .resolve(FileFormat.MANIFEST_FILE));
    assertThat(local.liveCount()).isEqualTo(20);
    assertThat(local.hnswSeed()).isEmpty();
  }

  @Test
  void aSecondPullOfTheSameVersion6GenerationIsANoOp() throws Exception {
    Path remote = copyFixture("shipped-v6-0.1.52");
    var backend = new LocalFileStorageBackend(remote);
    Path follower = dir.resolve("follower");
    long first = GenerationSync.pull(backend, "", follower);
    assertThat(GenerationSync.pull(backend, "", follower)).isEqualTo(first);
  }

  @Test
  void aManifestFromANewerBuildIsRefusedWithAClearMessage() throws Exception {
    Path remote = copyFixture("shipped-v6-0.1.52");
    // The backend frames what it stores, so edit the object through it.
    var backend = new LocalFileStorageBackend(remote);
    String key = "gen-0000000000000002/" + FileFormat.MANIFEST_FILE;
    byte[] bytes = backend.get(key);
    ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    buf.putInt(4, FileFormat.VERSION_MANIFEST + 1);
    CRC32 crc = new CRC32();
    crc.update(bytes, 0, 196);
    buf.putInt(196, (int) crc.getValue());
    backend.put(key, bytes);

    assertThatThrownBy(
            () -> GenerationSync.pull(new LocalFileStorageBackend(remote), "", dir.resolve("f")))
        .isInstanceOf(IOException.class)
        .hasMessageContaining("newer vectors build")
        .hasMessageContaining("version " + (FileFormat.VERSION_MANIFEST + 1));
  }

  private Path copyFixture(String name) throws IOException, URISyntaxException {
    Path source =
        Path.of(ShippedHnswSeedTest.class.getResource("/fixtures/" + name + "/CURRENT").toURI())
            .getParent();
    Path target = dir.resolve("remote");
    try (Stream<Path> files = Files.walk(source)) {
      for (Path p : files.toList()) {
        Path out = target.resolve(source.relativize(p).toString());
        if (Files.isDirectory(p)) Files.createDirectories(out);
        else Files.copy(p, out);
      }
    }
    return target;
  }

  private static void waitForRemote(HeapStorageBackend backend) throws Exception {
    long deadline = System.nanoTime() + 10_000_000_000L;
    while (backend.get("repl/CURRENT") == null) {
      if (System.nanoTime() > deadline) throw new AssertionError("no remote CURRENT");
      Thread.sleep(20);
    }
  }

  private static Path newestManifestPath(Path root) throws IOException {
    try (Stream<Path> gens = Files.list(root)) {
      return gens.filter(p -> p.getFileName().toString().startsWith("gen-"))
          .sorted()
          .reduce((a, b) -> b)
          .orElseThrow()
          .resolve(FileFormat.MANIFEST_FILE);
    }
  }

  private static Manifest newestManifest(Path root) throws IOException {
    return Manifest.readFrom(newestManifestPath(root));
  }
}
