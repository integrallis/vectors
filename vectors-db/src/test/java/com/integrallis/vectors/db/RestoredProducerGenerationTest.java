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

import static com.integrallis.vectors.db.IncrementalShippingContractTest.builder;
import static com.integrallis.vectors.db.IncrementalShippingContractTest.document;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.db.IncrementalShippingContractTest.ObservedBackend;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

class RestoredProducerGenerationTest {
  @TempDir Path directory;

  @ParameterizedTest
  @EnumSource(
      value = IndexType.class,
      names = {"FLAT", "HNSW"})
  void producerRestoredAtCommittedDescriptorDoesNotReuseUploadedGenerationNumbers(IndexType type)
      throws Exception {
    var backend = new ObservedBackend();
    Path original = directory.resolve("original");
    long committed;
    long uploaded;
    try (var source = builder(original).indexType(type).build()) {
      source.add(document(0, 0));
      source.commit();
      committed = ship(backend, source, original);
      source.add(document(1, 0));
      source.commit();
      uploaded = ship(backend, source, original);
    }
    Path restored = directory.resolve("restored");
    GenerationSync.pull(backend, "repl", restored, committed);
    byte[] previousRecipe =
        backend.get("repl/replication-v1/generations/" + FileFormat.generationDirName(uploaded));
    try (var source = builder(restored).indexType(type).build()) {
      assertThat(source.contains("doc-1")).isFalse();
      source.advanceGenerationPast(GenerationSync.currentGeneration(backend, "repl"));
      assertThat(source.generationNumber()).isEqualTo(committed);
      source.add(document(2, 0));
      source.commit();
      ship(backend, source, restored);
      assertThat(source.generationNumber()).isGreaterThan(uploaded);
      assertThat(
              backend.get(
                  "repl/replication-v1/generations/" + FileFormat.generationDirName(uploaded)))
          .isEqualTo(previousRecipe);
      Path followerRoot = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", followerRoot);
      try (var follower = builder(followerRoot).indexType(type).build()) {
        assertThat(follower.documents())
            .extracting(d -> d.id())
            .containsExactlyInAnyOrder("doc-0", "doc-2");
      }
    }
  }

  @Test
  void allocationBoundIsMonotonicAndAppliesToCompactionWithoutChangingTheSnapshot()
      throws Exception {
    Path root = directory.resolve("producer");
    try (var source = builder(root).build()) {
      source.add(document(0, 0));
      source.add(document(1, 0));
      source.commit();
      source.delete("doc-1");
      source.commit();
      long before = source.generationNumber();
      source.advanceGenerationPast(100);
      source.advanceGenerationPast(2);
      source.commit(); // No staged mutation: no synthetic publication just to reserve a number.
      assertThat(source.generationNumber()).isEqualTo(before);
      assertThat(source.size()).isEqualTo(1);
      source.compact();
      assertThat(source.generationNumber()).isEqualTo(101);
    }
    try (var reopened = builder(root).build()) {
      assertThat(reopened.generationNumber()).isEqualTo(101);
      reopened.add(document(1, 0));
      reopened.commit();
      assertThat(reopened.generationNumber()).isEqualTo(102);
    }
  }

  @Test
  void retentionCountsSnapshotsAcrossAllocationGapsAndKeepsRecoveryFallback() throws Exception {
    Path root = directory.resolve("gapped");
    long fallback;
    try (var source = builder(root).retainGenerations(2).build()) {
      source.add(document(0, 0));
      source.commit();
      long first = source.generationNumber();
      source.advanceGenerationPast(100);
      source.add(document(1, 0));
      source.commit();
      fallback = source.generationNumber();
      ((VectorCollectionImpl) source).pruneRetiredGenerations();
      assertThat(GenerationDirectory.listGenerationDirectories(root))
          .containsExactlyInAnyOrder(first, 101L);
      source.advanceGenerationPast(200);
      source.add(document(2, 0));
      source.commit();
      ((VectorCollectionImpl) source).pruneRetiredGenerations();
      assertThat(GenerationDirectory.listGenerationDirectories(root))
          .containsExactlyInAnyOrder(101L, 201L);
    }
    Files.write(
        root.resolve(FileFormat.generationDirName(201)).resolve(FileFormat.MANIFEST_FILE),
        new byte[] {0});
    try (var recovered = builder(root).retainGenerations(2).build()) {
      assertThat(recovered.generationNumber()).isEqualTo(fallback);
      assertThat(recovered.documents())
          .extracting(d -> d.id())
          .containsExactlyInAnyOrder("doc-0", "doc-1");
    }
  }

  @Test
  void rejectsInvalidBoundsInMemoryAndClosedCollections() throws Exception {
    try (var memory =
        VectorCollection.builder()
            .dimension(256)
            .metric(com.integrallis.vectors.core.SimilarityFunction.EUCLIDEAN)
            .build()) {
      assertThatThrownBy(() -> memory.advanceGenerationPast(1))
          .isInstanceOf(IllegalStateException.class);
    }
    var persistent = builder(directory.resolve("producer")).build();
    try (persistent) {
      assertThatThrownBy(() -> persistent.advanceGenerationPast(-2))
          .isInstanceOf(IllegalArgumentException.class);
      assertThatThrownBy(() -> persistent.advanceGenerationPast(FileFormat.MAX_GENERATION_NUMBER))
          .isInstanceOf(IllegalArgumentException.class);
      persistent.advanceGenerationPast(-1);
    }
    assertThatThrownBy(() -> persistent.advanceGenerationPast(1))
        .isInstanceOf(IllegalStateException.class);
  }

  private static long ship(ObservedBackend backend, VectorCollection source, Path root)
      throws Exception {
    var shipper = GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
    try (shipper) {
      shipper.onGenerationCommitted(
          new GenerationCommitEvent(
              source.generationNumber(),
              root.resolve(FileFormat.generationDirName(source.generationNumber())),
              root));
    }
    assertThat(shipper.shipFailureCount()).as("%s", shipper.lastShipFailure()).isZero();
    return source.generationNumber();
  }
}
