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
import com.integrallis.vectors.db.storage.SegmentedPayload;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.HexFormat;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** Recovery gates specific to referenced immutable payloads. */
class SegmentedGenerationRecoveryTest {
  @TempDir Path directory;

  @ParameterizedTest
  @CsvSource({
    "false,VECTORS,false", "false,VECTORS,true", "true,VECTORS,false", "true,VECTORS,true",
    "false,METADATA,false", "false,METADATA,true", "true,METADATA,false", "true,METADATA,true"
  })
  void missingOrCorruptPartCannotAdvanceFollower(
      boolean incremental, SegmentedPayload.Kind kind, boolean corrupt) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("producer");
    Path target = directory.resolve("follower");
    try (var shipper = shipper(backend, incremental);
        var producer = IncrementalShippingContractTest.builder(root).replicateTo(shipper).build()) {
      producer.add(IncrementalShippingContractTest.document(0, 0));
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      long first = GenerationSync.pull(backend, "repl", target);
      producer.add(IncrementalShippingContractTest.document(1, 0));
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      String gen = FileFormat.generationDirName(producer.generationNumber());
      Path payload = root.resolve(gen).resolve(kind.partName(1));
      byte[] bytes = Files.readAllBytes(payload);
      // A vector tail is one chunk. A metadata tail starts with its 16-byte indexed header.
      byte[] chunk =
          kind == SegmentedPayload.Kind.VECTORS ? bytes : java.util.Arrays.copyOf(bytes, 16);
      backend.failedGet =
          incremental
              ? "repl/replication-v1/objects/"
                  + HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(chunk))
              : "repl/" + gen + "/" + kind.partName(1);
      backend.corrupt = corrupt;
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", target))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(target)).isEqualTo(first);
      backend.failedGet = null;
      GenerationSync.pull(backend, "repl", target);
      try (var follower = IncrementalShippingContractTest.builder(target).build()) {
        IncrementalShippingContractTest.assertEquivalent(producer, follower);
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"FLAT,false", "FLAT,true", "HNSW,false", "HNSW,true"})
  void delayedSegmentsStayImmutableThroughPruningReopenAndCompaction(
      IndexType index, boolean incremental) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("producer");
    try (var shipper = shipper(backend, incremental);
        var producer =
            IncrementalShippingContractTest.builder(root)
                .indexType(index)
                .replicateTo(shipper)
                .backgroundCompaction(Duration.ofDays(1))
                .retainGenerations(1)
                .build()) {
      for (int i = 0; i < 12; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      backend.block = true;
      producer.add(IncrementalShippingContractTest.document(12, 0));
      producer.commit();
      long retained = producer.generationNumber();
      assertThat(backend.started.await(10, TimeUnit.SECONDS)).isTrue();
      Path snapshot = root.resolve(FileFormat.generationDirName(retained));
      Map<Path, byte[]> original = new java.util.LinkedHashMap<>();
      try (var files = Files.list(snapshot)) {
        for (Path file : files.toList()) {
          original.put(file, Files.readAllBytes(file));
        }
      }
      try {
        producer.upsert(IncrementalShippingContractTest.document(2, 1));
        producer.commit();
        producer.delete("doc-3");
        producer.commit();
        ((VectorCollectionImpl) producer).pruneRetiredGenerations();
        for (var entry : original.entrySet()) {
          assertThat(Files.readAllBytes(entry.getKey())).isEqualTo(entry.getValue());
        }
      } finally {
        backend.block = false;
        backend.resume.countDown();
      }
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      Path historical = directory.resolve("historical");
      GenerationSync.pull(backend, "repl", historical, retained);
      try (var reader =
          IncrementalShippingContractTest.builder(historical).indexType(index).build()) {
        assertThat(reader.size()).isEqualTo(13);
        assertThat(reader.get("doc-2").text())
            .isEqualTo(IncrementalShippingContractTest.document(2, 0).text());
        assertThat(reader.contains("doc-3")).isTrue();
      }
      Path latest = directory.resolve("latest");
      GenerationSync.pull(backend, "repl", latest);
      try (var follower =
          IncrementalShippingContractTest.builder(latest).indexType(index).build()) {
        IncrementalShippingContractTest.assertEquivalent(producer, follower);
      }
      producer.compact();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      assertThat(producer.physicalSize()).isEqualTo(producer.size());
      GenerationSync.pull(backend, "repl", latest);
      try (var follower =
          IncrementalShippingContractTest.builder(latest).indexType(index).build()) {
        IncrementalShippingContractTest.assertEquivalent(producer, follower);
        follower.add(IncrementalShippingContractTest.document(20, 0));
        follower.commit();
      }
      assertThat(shipper.shipFailureCount()).isZero();
    } finally {
      backend.resume.countDown();
    }
    try (var reopened = IncrementalShippingContractTest.builder(root).indexType(index).build()) {
      assertThat(reopened.contains("doc-3")).isFalse();
      assertThat(reopened.get("doc-2").text())
          .isEqualTo(IncrementalShippingContractTest.document(2, 1).text());
    }
  }

  @ParameterizedTest
  @CsvSource({"FLAT,false", "FLAT,true", "HNSW,false", "HNSW,true"})
  void failedOpenRetryDoesNotModifyDurableSegmentFiles(IndexType index, boolean incremental)
      throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("producer");
    try (var shipper = shipper(backend, incremental);
        var producer =
            IncrementalShippingContractTest.builder(root)
                .indexType(index)
                .replicateTo(shipper)
                .build()) {
      for (int i = 0; i < 8; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      producer.add(IncrementalShippingContractTest.document(8, 0));
      var impl = (VectorCollectionImpl) producer;
      impl.openGenerationFailureHook = new IOException("injected open failure");
      try {
        assertThatThrownBy(producer::commit).isInstanceOf(java.io.UncheckedIOException.class);
      } finally {
        impl.openGenerationFailureHook = null;
      }
      long failed = GenerationDirectory.readCurrent(root);
      Path snapshot = root.resolve(FileFormat.generationDirName(failed));
      assertThat(Manifest.readFrom(snapshot.resolve(FileFormat.MANIFEST_FILE)).segmentedPayloads())
          .isTrue();
      Map<Path, byte[]> original = new java.util.LinkedHashMap<>();
      try (var files = Files.list(snapshot)) {
        for (Path file : files.toList()) {
          original.put(file, Files.readAllBytes(file));
        }
      }
      producer.upsert(IncrementalShippingContractTest.document(8, 1));
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      for (var entry : original.entrySet()) {
        assertThat(Files.readAllBytes(entry.getKey())).isEqualTo(entry.getValue());
      }
      try (var old =
          IncrementalShippingContractTest.builder(copySnapshot(snapshot))
              .indexType(index)
              .build()) {
        assertThat(old.get("doc-8").text())
            .isEqualTo(IncrementalShippingContractTest.document(8, 0).text());
      }
      assertThat(producer.get("doc-8").text())
          .isEqualTo(IncrementalShippingContractTest.document(8, 1).text());
    }
  }

  @ParameterizedTest
  @CsvSource({"VECTORS,false", "VECTORS,true", "METADATA,false", "METADATA,true"})
  void reopenRejectsMissingOrCorruptPartsAndRecoversThePredecessor(
      SegmentedPayload.Kind kind, boolean corrupt) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("recovery");
    long predecessor;
    Path damaged;
    try (var shipper = shipper(backend, false);
        var producer = IncrementalShippingContractTest.builder(root).replicateTo(shipper).build()) {
      producer.add(IncrementalShippingContractTest.document(0, 0));
      producer.commit();
      predecessor = producer.generationNumber();
      producer.add(IncrementalShippingContractTest.document(1, 0));
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      damaged =
          root.resolve(FileFormat.generationDirName(producer.generationNumber()))
              .resolve(kind.partName(1));
    }
    if (corrupt) {
      byte[] bytes = Files.readAllBytes(damaged);
      bytes[bytes.length - 1] ^= 1;
      Files.write(damaged, bytes);
    } else {
      Files.delete(damaged);
    }
    try (var recovered = IncrementalShippingContractTest.builder(root).build()) {
      assertThat(recovered.generationNumber()).isEqualTo(predecessor);
      assertThat(recovered.contains("doc-0")).isTrue();
      assertThat(recovered.contains("doc-1")).isFalse();
    }
  }

  @ParameterizedTest
  @CsvSource({"FLAT,false", "FLAT,true", "HNSW,false", "HNSW,true"})
  void paddedVectorsAndExplicitContentHashesSurviveAllParts(IndexType index, boolean incremental)
      throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("metadata-parts");
    String supplied = com.integrallis.vectors.core.ContentHash.of("original omitted text");
    var attributes =
        Map.<String, com.integrallis.vectors.core.MetadataValue>of(
            "source", new com.integrallis.vectors.core.MetadataValue.Str("test"));
    try (var shipper = shipper(backend, incremental);
        var producer =
            VectorCollection.builder()
                .dimension(3)
                .metric(com.integrallis.vectors.core.SimilarityFunction.EUCLIDEAN)
                .indexType(index)
                .storagePath(root)
                .replicateTo(shipper)
                .build()) {
      producer.add(
          com.integrallis.vectors.core.Document.of("first", new float[] {1, 2, 3}, "first"));
      producer.commit();
      producer.add(
          com.integrallis.vectors.core.Document.withHash(
              "second", new float[] {3, 2, 1}, supplied, attributes));
      producer.commit();
      producer.add(
          com.integrallis.vectors.core.Document.of("third", new float[] {2, 3, 1}, "third"));
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      Path replica = directory.resolve("metadata-replica");
      GenerationSync.pull(backend, "repl", replica);
      try (var reader =
          VectorCollection.builder()
              .dimension(3)
              .metric(com.integrallis.vectors.core.SimilarityFunction.EUCLIDEAN)
              .indexType(index)
              .storagePath(replica)
              .build()) {
        assertThat(reader.get("first").vector()).containsExactly(1, 2, 3);
        assertThat(reader.get("second").vector()).containsExactly(3, 2, 1);
        assertThat(reader.get("third").vector()).containsExactly(2, 3, 1);
        assertThat(reader.get("second").contentHash()).isEqualTo(supplied);
        assertThat(reader.get("second").text()).isNull();
        assertThat(reader.get("second").metadata()).isEqualTo(attributes);
        reader.delete("first");
        reader.commit();
        reader.compact();
      }
      try (var reader =
          VectorCollection.builder()
              .dimension(3)
              .metric(com.integrallis.vectors.core.SimilarityFunction.EUCLIDEAN)
              .indexType(index)
              .storagePath(replica)
              .build()) {
        assertThat(reader.get("second").contentHash()).isEqualTo(supplied);
        assertThat(reader.get("second").vector()).containsExactly(3, 2, 1);
        assertThat(reader.contains("first")).isFalse();
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"FLAT,false", "FLAT,true", "HNSW,false", "HNSW,true"})
  void consolidationBoundaryAndRestoredSegmentedWritesPreserveSnapshots(
      IndexType index, boolean incremental) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("consolidation");
    Map<Path, byte[]> retained = new java.util.LinkedHashMap<>();
    try (var shipper = shipper(backend, incremental);
        var producer =
            IncrementalShippingContractTest.builder(root)
                .indexType(index)
                .replicateTo(shipper)
                .build()) {
      for (int i = 0; i < 12; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      for (int step = 1; step <= SegmentedPayload.MAX_PARTS + 1; step++) {
        producer.upsert(IncrementalShippingContractTest.document(step % 12, step));
        producer.commit();
        IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
        Path snapshot = root.resolve(FileFormat.generationDirName(producer.generationNumber()));
        if (step == SegmentedPayload.MAX_PARTS - 1) {
          var parts =
              SegmentedPayload.read(
                  snapshot.resolve(FileFormat.VECTORS_FILE), SegmentedPayload.Kind.VECTORS);
          assertThat(parts.parts()).hasSize(SegmentedPayload.MAX_PARTS);
          try (var files = Files.list(snapshot)) {
            for (Path file : files.toList()) retained.put(file, Files.readAllBytes(file));
          }
        }
        if (step >= SegmentedPayload.MAX_PARTS - 1) {
          assertThat(
                  Manifest.readFrom(snapshot.resolve(FileFormat.MANIFEST_FILE)).segmentedPayloads())
              .isEqualTo(step != SegmentedPayload.MAX_PARTS);
          Path replica = directory.resolve("boundary-" + step);
          GenerationSync.pull(backend, "repl", replica);
          try (var reader =
              IncrementalShippingContractTest.builder(replica).indexType(index).build()) {
            IncrementalShippingContractTest.assertEquivalent(producer, reader);
            if (step == SegmentedPayload.MAX_PARTS + 1) {
              // A cold segmented follower can become a local writer without a subscriber.
              reader.add(IncrementalShippingContractTest.document(99, 0));
              reader.commit();
              assertThat(reader.get("doc-99").vector())
                  .containsExactly(IncrementalShippingContractTest.document(99, 0).vector());
            }
          }
          if (step == SegmentedPayload.MAX_PARTS + 1) {
            try (var reopened =
                IncrementalShippingContractTest.builder(replica).indexType(index).build()) {
              assertThat(reopened.contains("doc-99")).isTrue();
              assertThat(reopened.size()).isEqualTo(13);
            }
          }
        }
      }
      for (var entry : retained.entrySet()) {
        assertThat(Files.readAllBytes(entry.getKey())).isEqualTo(entry.getValue());
      }
      assertThat(shipper.shipFailureCount()).isZero();
    }
  }

  private Path copySnapshot(Path snapshot) throws IOException {
    Path root = directory.resolve("failed-snapshot");
    Path target = root.resolve(snapshot.getFileName());
    Files.createDirectories(target);
    try (var files = Files.list(snapshot)) {
      for (Path file : files.toList()) {
        Files.copy(file, target.resolve(file.getFileName()));
      }
    }
    return root;
  }

  private static GenerationShippingSubscriber shipper(
      IncrementalShippingContractTest.ObservedBackend backend, boolean incremental) {
    return incremental
        ? GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl")
        : new GenerationShippingSubscriber(backend, "repl");
  }
}
