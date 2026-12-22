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
import com.integrallis.vectors.db.storage.FileFormat;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** Public persistence contract and structural payload counts, not a latency benchmark. */
@Tag("unit")
class DeletionGenerationReuseTest {
  @TempDir Path directory;

  @ParameterizedTest
  @CsvSource({
    "FLAT,128,false", "FLAT,512,false", "FLAT,128,true", "FLAT,512,true",
    "HNSW,128,false", "HNSW,512,false", "HNSW,128,true", "HNSW,512,true"
  })
  void deletionReusesPayloadsAndPreservesShippedSnapshots(
      IndexType index, int count, boolean incremental) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("producer");
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incremental(backend, "repl", 2)
                : new GenerationShippingSubscriber(backend, "repl");
        var producer = builder(root, index).replicateTo(shipper).build();
        var follower = builder(directory.resolve("follower"), index).build()) {
      for (int i = 0; i < count; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      Path previous = generation(root, producer);
      var originalVectors = Files.readAllBytes(previous.resolve("vectors.bin"));
      var originalMetadata = Files.readAllBytes(previous.resolve("metadata.bin"));
      assertThat(producer.delete("doc-1")).isTrue();
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      Path current = generation(root, producer);
      long total = 0;
      long written = 0;
      try (var files = Files.list(current)) {
        for (Path file : files.toList()) {
          long bytes = Files.size(file);
          total += bytes;
          Path predecessor = previous.resolve(file.getFileName());
          if (!Files.exists(predecessor) || !Files.isSameFile(file, predecessor)) {
            written += bytes;
          }
        }
      }
      System.out.printf(
          "DELETE_REUSE index=%s records=%d incremental=%s generationBytes=%d newPayloadBytes=%d%n",
          index, count, incremental, total, written);
      for (String file : payloads(index)) {
        assertThat(Files.isSameFile(previous.resolve(file), current.resolve(file)))
            .as("unchanged %s must be reused", file)
            .isTrue();
      }
      assertThat(written)
          .isEqualTo(
              Files.size(current.resolve("manifest.bin"))
                  + Files.size(current.resolve("tombstones.bin")));
      assertThat(producer.contains("doc-1")).isFalse();
      assertThat(producer.size()).isEqualTo(count - 1);
      assertThat(producer.physicalSize()).isEqualTo(count);
      GenerationSync.pull(backend, "repl", directory.resolve("follower"));
      assertThat(follower.refresh()).isTrue();
      IncrementalShippingContractTest.assertEquivalent(producer, follower);

      // Later commits must not mutate the retained files seen by a delayed subscriber.
      producer.add(IncrementalShippingContractTest.document(count, 0));
      producer.upsert(IncrementalShippingContractTest.document(2, 1));
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      assertThat(Files.readAllBytes(previous.resolve("vectors.bin"))).isEqualTo(originalVectors);
      assertThat(Files.readAllBytes(previous.resolve("metadata.bin"))).isEqualTo(originalMetadata);
      GenerationSync.pull(backend, "repl", directory.resolve("follower"));
      assertThat(follower.refresh()).isTrue();
      IncrementalShippingContractTest.assertEquivalent(producer, follower);
      assertThat(shipper.shipFailureCount()).isZero();
    }
    try (var reopened = builder(root, index).build()) {
      assertThat(reopened.contains("doc-1")).isFalse();
      assertThat(reopened.get("doc-2").text())
          .isEqualTo(IncrementalShippingContractTest.document(2, 1).text());
      assertThat(reopened.size()).isEqualTo(count);
      reopened.compact();
      assertThat(reopened.physicalSize()).isEqualTo(count);
      assertThat(reopened.contains("doc-1")).isFalse();
      for (Document doc : List.copyOf(reopened.documents())) {
        assertThat(reopened.delete(doc.id())).isTrue();
      }
      reopened.commit();
      assertThat(reopened.size()).isZero();
    }
    try (var empty = builder(root, index).build()) {
      assertThat(empty.size()).isZero();
      empty.compact();
      assertThat(empty.physicalSize()).isZero();
    }
  }

  private static List<String> payloads(IndexType index) {
    return index == IndexType.HNSW
        ? List.of("vectors.bin", "idmap.bin", "metadata.bin", "graph.bin")
        : List.of("vectors.bin", "idmap.bin", "metadata.bin");
  }

  @ParameterizedTest
  @CsvSource({"FLAT,false", "FLAT,true", "HNSW,false", "HNSW,true"})
  void queuedDeletionGenerationsSurvivePruningAndRemainIndividuallyRestorable(
      IndexType index, boolean incremental) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    backend.block = true;
    Path root = directory.resolve("producer");
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl")
                : new GenerationShippingSubscriber(backend, "repl");
        var producer =
            builder(root, index)
                .replicateTo(shipper)
                .backgroundCompaction(Duration.ofDays(1))
                .retainGenerations(1)
                .build()) {
      for (int i = 0; i < 12; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      long first = producer.generationNumber();
      assertThat(backend.started.await(10, TimeUnit.SECONDS)).isTrue();
      try {
        assertThat(producer.delete("doc-0")).isTrue();
        producer.commit();
        assertThat(producer.delete("doc-1")).isTrue();
        producer.commit();
        producer.add(IncrementalShippingContractTest.document(12, 0));
        producer.commit();
        ((VectorCollectionImpl) producer).pruneRetiredGenerations();
        for (long generation = first; generation <= producer.generationNumber(); generation++) {
          assertThat(root.resolve(FileFormat.generationDirName(generation))).exists();
        }
      } finally {
        backend.resume.countDown();
      }
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      assertThat(shipper.shipFailureCount()).isZero();
      int[] sizes = {12, 11, 10, 11};
      for (int i = 0; i < sizes.length; i++) {
        Path restored = directory.resolve("snapshot-" + i);
        GenerationSync.pull(backend, "repl", restored, first + i);
        try (var snapshot = builder(restored, index).build()) {
          assertThat(snapshot.size()).isEqualTo(sizes[i]);
          assertThat(snapshot.contains("doc-0")).isEqualTo(i == 0);
          assertThat(snapshot.contains("doc-1")).isEqualTo(i < 2);
          assertThat(snapshot.contains("doc-12")).isEqualTo(i == 3);
          assertThat(snapshot.get("doc-2").vector())
              .containsExactly(IncrementalShippingContractTest.document(2, 0).vector());
        }
      }
      // Publication precedes lease release; wait for reclamation rather than racing that release.
      Path retired = root.resolve(FileFormat.generationDirName(first));
      long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
      while (Files.exists(retired) && System.nanoTime() < deadline) {
        ((VectorCollectionImpl) producer).pruneRetiredGenerations();
        Thread.sleep(10);
      }
      assertThat(retired).doesNotExist();
      assertThat(producer.get("doc-2").vector())
          .containsExactly(IncrementalShippingContractTest.document(2, 0).vector());
    } finally {
      backend.resume.countDown();
    }
    try (var reopened = builder(root, index).build()) {
      assertThat(reopened.size()).isEqualTo(11);
      assertThat(reopened.contains("doc-0")).isFalse();
      assertThat(reopened.contains("doc-1")).isFalse();
    }
  }

  @Test
  void deletionAfterRecoveryCopiesOnlyTheManifestVectorExtent() throws Exception {
    Path root = directory.resolve("producer");
    Path previous;
    try (var producer = builder(root, IndexType.HNSW).build()) {
      for (int i = 0; i < 3; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      previous = generation(root, producer).resolve("vectors.bin");
    }
    byte[] committed = Files.readAllBytes(previous);
    Files.write(previous, new byte[128], StandardOpenOption.APPEND);
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    try (var shipper = GenerationShippingSubscriber.incremental(backend, "repl", 2);
        var producer = builder(root, IndexType.HNSW).replicateTo(shipper).build()) {
      assertThat(producer.delete("doc-0")).isTrue();
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      Path current = generation(root, producer).resolve("vectors.bin");
      assertThat(Files.isSameFile(previous, current)).isFalse();
      assertThat(Files.readAllBytes(current)).isEqualTo(committed);
      assertThat(Files.size(previous)).isEqualTo(committed.length + 128);
      GenerationSync.pull(backend, "repl", directory.resolve("follower"));
      try (var follower = builder(directory.resolve("follower"), IndexType.HNSW).build()) {
        IncrementalShippingContractTest.assertEquivalent(producer, follower);
      }
      assertThat(shipper.shipFailureCount()).isZero();
    }
  }

  @Test
  void deletionPreservesNormalizationWhenReopenedWithDefaultSettings() throws Exception {
    Path root = directory.resolve("producer");
    try (var producer =
        VectorCollection.builder()
            .dimension(2)
            .metric(com.integrallis.vectors.core.SimilarityFunction.COSINE)
            .normalizeCosineVectors(true)
            .storagePath(root)
            .build()) {
      producer.add(Document.of("keep", new float[] {3, 4}));
      producer.add(Document.of("delete", new float[] {4, 3}));
      producer.commit();
    }
    try (var producer =
        VectorCollection.builder()
            .dimension(2)
            .metric(com.integrallis.vectors.core.SimilarityFunction.COSINE)
            .storagePath(root)
            .build()) {
      assertThat(producer.delete("delete")).isTrue();
      producer.commit();
      var manifest =
          com.integrallis.vectors.db.storage.Manifest.readFrom(
              generation(root, producer).resolve(FileFormat.MANIFEST_FILE));
      assertThat(manifest.vectorsNormalized()).isTrue();
    }
    try (var reopened =
        VectorCollection.builder()
            .dimension(2)
            .metric(com.integrallis.vectors.core.SimilarityFunction.COSINE)
            .storagePath(root)
            .build()) {
      assertThat(reopened.get("keep").vector()).containsExactly(0.6f, 0.8f);
      assertThat(reopened.contains("delete")).isFalse();
    }
  }

  static VectorCollectionBuilder builder(Path root, IndexType index) {
    return IncrementalShippingContractTest.builder(root).indexType(index);
  }

  @ParameterizedTest
  @CsvSource({"FLAT,HNSW", "HNSW,FLAT"})
  void changingTheIndexOnReopenStillRebuildsOnDeletion(IndexType before, IndexType after)
      throws Exception {
    Path root = directory.resolve("producer");
    try (var producer = builder(root, before).build()) {
      for (int i = 0; i < 8; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
    }
    try (var producer = builder(root, after).build()) {
      assertThat(producer.delete("doc-0")).isTrue();
      producer.commit();
      Path current = generation(root, producer);
      var manifest =
          com.integrallis.vectors.db.storage.Manifest.readFrom(
              current.resolve(FileFormat.MANIFEST_FILE));
      assertThat(manifest.indexType()).isEqualTo(after);
      assertThat(Files.exists(current.resolve("graph.bin"))).isEqualTo(after == IndexType.HNSW);
      assertThat(producer.size()).isEqualTo(7);
    }
    try (var reopened = builder(root, after).build()) {
      assertThat(reopened.size()).isEqualTo(7);
      assertThat(reopened.contains("doc-0")).isFalse();
    }
  }

  static Path generation(Path root, VectorCollection collection) {
    return root.resolve(FileFormat.generationDirName(collection.generationNumber()));
  }
}
