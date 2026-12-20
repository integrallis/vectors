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

import static com.integrallis.vectors.db.IncrementalShippingContractTest.assertEquivalent;
import static com.integrallis.vectors.db.IncrementalShippingContractTest.awaitGeneration;
import static com.integrallis.vectors.db.IncrementalShippingContractTest.builder;
import static com.integrallis.vectors.db.IncrementalShippingContractTest.document;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.db.IncrementalShippingContractTest.ObservedBackend;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import java.io.IOException;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

class ChunkedGenerationTransportTest {
  @TempDir Path directory;

  @ParameterizedTest
  @CsvSource({"FLAT,NONE", "HNSW,NONE", "HNSW,SQ8", "FLAT,SQ4", "VAMANA,NONE"})
  void graphQuantizedAndTombstonePayloadsReconstructExactly(
      IndexType index, QuantizerKind quantizer) throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).indexType(index).quantizer(quantizer).build()) {
      for (int i = 0; i < 128; i++) {
        producer.add(document(i, 0));
      }
      producer.commit();
      producer.delete("doc-20");
      producer.upsert(document(10, 1));
      producer.commit();
      shipAndWait(backend, event(producer, root));
      var followerRoot = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", followerRoot);
      try (var follower = builder(followerRoot).indexType(index).quantizer(quantizer).build()) {
        assertEquivalent(producer, follower);
        Path original = event(producer, root).generationDir();
        Path copy = followerRoot.resolve(original.getFileName());
        try (var files = java.nio.file.Files.list(original)) {
          for (Path path : files.toList()) {
            assertThat(java.nio.file.Files.readAllBytes(copy.resolve(path.getFileName())))
                .isEqualTo(java.nio.file.Files.readAllBytes(path));
          }
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void badChunksPreserveThePreviousSnapshotAndRetry(boolean corrupt) throws Exception {
    var backend = new ObservedBackend();
    Path root = directory.resolve("follower");
    try (var shipper = GenerationShippingSubscriber.incremental(backend, "repl", 2);
        var producer = builder(directory.resolve("producer")).replicateTo(shipper).build()) {
      producer.add(document(0, 0));
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      long first = GenerationSync.pull(backend, "repl", root);
      var oldChunks = new HashSet<>(backend.list("repl/replication-v1/objects/"));
      try (var follower = builder(root).build()) {
        producer.add(document(1, 0));
        producer.commit();
        awaitGeneration(backend, producer.generationNumber());
        backend.failedGet =
            backend.list("repl/replication-v1/objects/").stream()
                .filter(key -> !oldChunks.contains(key))
                .findFirst()
                .orElseThrow();
        backend.corrupt = corrupt;
        assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", root))
            .isInstanceOf(IOException.class);
        assertThat(GenerationDirectory.readCurrent(root)).isEqualTo(first);
        assertThat(follower.size()).isEqualTo(1);
        backend.failedGet = null;
        GenerationSync.pull(backend, "repl", root);
        assertThat(follower.refresh()).isTrue();
        assertEquivalent(producer, follower);
      }
    }
  }

  @Test
  void failedPointerPublicationIsRetryableAndRestartReusesObjects() throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      var event = event(producer, root);
      backend.failedPut = "repl/CURRENT";
      try (var failed = GenerationShippingSubscriber.incremental(backend, "repl", 2)) {
        failed.onGenerationCommitted(event);
      }
      assertThat(backend.get("repl/CURRENT")).isNull();
      long before = backend.bytes.get();
      backend.failedPut = null;
      try (var retry = GenerationShippingSubscriber.incremental(backend, "repl", 2)) {
        retry.onGenerationCommitted(event);
      }
      long recipeBytes =
          backend.get(
                  "repl/replication-v1/generations/"
                      + FileFormat.generationDirName(event.generationNumber()))
              .length;
      assertThat(backend.bytes.get() - before).isEqualTo(recipeBytes + 56);
      Path followerRoot = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", followerRoot);
      try (var follower = builder(followerRoot).build()) {
        assertEquivalent(producer, follower);
      }
    }
  }

  @Test
  void retentionBoundsRecipesAndChunksWithoutBreakingMappedSnapshots() throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      shipAndWait(backend, event(producer, root));
      var followerRoot = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", followerRoot);
      try (var follower = builder(followerRoot).build()) {
        int retainedObjects = 0;
        for (int revision = 1; revision <= 8; revision++) {
          producer.upsert(document(0, revision));
          producer.commit();
          producer.compact();
          shipAndWait(backend, event(producer, root));
          assertThat(backend.list("repl/replication-v1/generations/")).hasSize(2);
          int objects = backend.list("repl/replication-v1/objects/").size();
          if (revision == 2) {
            retainedObjects = objects;
          } else if (revision > 2) {
            assertThat(objects).isEqualTo(retainedObjects);
          }
          // Its first generation has been pruned remotely but its mapped local files still work.
          assertThat(follower.documents().getFirst().text()).isEqualTo(document(0, 0).text());
        }
        GenerationSync.pull(backend, "repl", followerRoot);
        assertThat(follower.refresh()).isTrue();
        assertEquivalent(producer, follower);
      }
    }
  }

  @Test
  void legacyAndIncrementalWritersCannotSilentlyChangeEachOthersFormat() throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      try (var legacy = new GenerationShippingSubscriber(backend, "legacy")) {
        legacy.onGenerationCommitted(event(producer, root));
      }
      byte[] legacyPointer = backend.get("legacy/CURRENT");
      try (var incompatible = GenerationShippingSubscriber.incremental(backend, "legacy", 2)) {
        incompatible.onGenerationCommitted(event(producer, root));
        awaitFailure(incompatible);
      }
      assertThat(backend.get("legacy/CURRENT")).isEqualTo(legacyPointer);
      shipAndWait(backend, event(producer, root));
      byte[] incrementalPointer = backend.get("repl/CURRENT");
      // The original reader decodes this negative first long, then FileFormat rejects it.
      assertThatThrownBy(
              () ->
                  FileFormat.generationDirName(
                      java.nio.ByteBuffer.wrap(incrementalPointer)
                          .order(java.nio.ByteOrder.LITTLE_ENDIAN)
                          .getLong()))
          .isInstanceOf(IllegalArgumentException.class);
      try (var incompatible = new GenerationShippingSubscriber(backend, "repl")) {
        incompatible.onGenerationCommitted(event(producer, root));
        awaitFailure(incompatible);
      }
      assertThat(backend.get("repl/CURRENT")).isEqualTo(incrementalPointer);
      assertThat(GenerationSync.pull(backend, "legacy", directory.resolve("legacy")))
          .isEqualTo(producer.generationNumber());
    }
  }

  @Test
  void corruptRecipePreventsPublicationAndRetentionCleanup() throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      shipAndWait(backend, event(producer, root));
      String key = backend.list("repl/replication-v1/generations/").getFirst();
      byte[] valid = backend.get(key);
      byte[] invalid = valid.clone();
      invalid[invalid.length - 1] ^= 1;
      backend.delegate.put(key, invalid);
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", directory.resolve("follower")))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(directory.resolve("follower"))).isEqualTo(-1);
      var oldObjects = new HashSet<>(backend.list("repl/replication-v1/objects/"));
      producer.upsert(document(0, 1));
      producer.commit();
      try (var shipper = GenerationShippingSubscriber.incremental(backend, "repl", 2)) {
        shipper.onGenerationCommitted(event(producer, root));
        awaitFailure(shipper); // The new generation publishes, then retention fails closed.
      }
      assertThat(backend.list("repl/replication-v1/objects/")).containsAll(oldObjects);
      backend.delegate.put(key, valid);
      shipAndWait(backend, event(producer, root));
    }
  }

  private static GenerationCommitEvent event(VectorCollection producer, Path root) {
    long number = producer.generationNumber();
    return new GenerationCommitEvent(
        number, root.resolve(FileFormat.generationDirName(number)), root);
  }

  private static void shipAndWait(ObservedBackend backend, GenerationCommitEvent event)
      throws Exception {
    var shipper = GenerationShippingSubscriber.incremental(backend, "repl", 2);
    try (shipper) {
      shipper.onGenerationCommitted(event);
    }
    assertThat(shipper.shipFailureCount()).isZero();
    awaitGeneration(backend, event.generationNumber());
  }

  private static void awaitFailure(GenerationShippingSubscriber shipper) throws Exception {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
    while (shipper.shipFailureCount() == 0 && System.nanoTime() < deadline) {
      Thread.sleep(10);
    }
    assertThat(shipper.shipFailureCount()).isPositive();
  }
}
