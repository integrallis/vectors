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
import com.integrallis.vectors.storage.backend.HeapStorageBackend;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

class FullShippingRetentionTest {
  enum Fault {
    NOOP_DELETE,
    THROW_DELETE,
    PARTIAL_DELETE,
    MISSING_LIST_CURRENT,
    THROW_LIST,
    POINTER_FAILURE
  }

  @ParameterizedTest
  @EnumSource(Fault.class)
  void failuresRemainObservableAndIdenticalRetryFinishesCleanup(Fault fault, @TempDir Path root)
      throws Exception {
    var backend = new FaultBackend();
    var producerRoot = root.resolve("producer");
    try (var producer = builder(producerRoot).build()) {
      producer.add(Document.of("a", new float[] {1, 0}));
      producer.commit();
      assertThat(ship(backend, producer, producerRoot).shipFailureCount()).isZero();
      long first = producer.generationNumber();
      producer.add(Document.of("b", new float[] {0, 1}));
      producer.commit();
      backend.fault = fault;
      var failed = ship(backend, producer, producerRoot);
      assertThat(failed.shipFailureCount()).isEqualTo(1);
      assertThat(failed.lastShipFailure()).isInstanceOf(IOException.class);
      assertThat(failed.lastSuccessfullyShippedGeneration()).isEqualTo(-1);
      assertThat(GenerationSync.currentGeneration(backend, "docs"))
          .isEqualTo(fault == Fault.POINTER_FAILURE ? first : producer.generationNumber());
      // Failed cleanup leaves old objects behind, including after a partially completed deletion.
      assertThat(backend.delegate.list("docs/" + FileFormat.generationDirName(first) + "/"))
          .isNotEmpty();
      backend.fault = null;
      var retried = ship(backend, producer, producerRoot);
      assertThat(retried.shipFailureCount()).isZero();
      assertThat(retried.lastSuccessfullyShippedGeneration())
          .isEqualTo(producer.generationNumber());
      assertThat(backend.list("docs/" + FileFormat.generationDirName(first) + "/")).isEmpty();
      var restoredRoot = root.resolve("follower");
      GenerationSync.pull(backend, "docs", restoredRoot);
      try (var restored = builder(restoredRoot).build()) {
        assertThat(restored.size()).isEqualTo(2);
        assertThat(restored.get("a").vector()).containsExactly(1, 0);
        assertThat(restored.get("b").vector()).containsExactly(0, 1);
      }
    }
  }

  @Test
  void countsExistingGenerationsAcrossGapsAndPreservesFutureAndUnrelatedKeys() throws Exception {
    var backend = new HeapStorageBackend();
    for (long generation : new long[] {2, 5, 9, 20}) {
      backend.put(
          "docs/" + FileFormat.generationDirName(generation) + "/" + FileFormat.MANIFEST_FILE,
          new byte[] {1});
    }
    backend.put("docs/gen-not-a-generation/data", new byte[] {2});
    backend.put("docs-sibling/gen-0000000000000001/data", new byte[] {3});
    FullGenerationRetention.prune(backend, "docs/", 9, 2);
    assertThat(backend.list("docs/" + FileFormat.generationDirName(2) + "/")).isEmpty();
    for (long generation : new long[] {5, 9, 20}) {
      assertThat(backend.list("docs/" + FileFormat.generationDirName(generation) + "/")).hasSize(1);
    }
    assertThat(backend.get("docs/gen-not-a-generation/data")).containsExactly(2);
    assertThat(backend.get("docs-sibling/gen-0000000000000001/data")).containsExactly(3);
  }

  private static VectorCollectionBuilder builder(Path root) {
    return VectorCollection.builder()
        .dimension(2)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.FLAT)
        .storagePath(root);
  }

  private static GenerationShippingSubscriber ship(
      StorageBackend backend, VectorCollection producer, Path root) {
    var shipper = GenerationShippingSubscriber.fullWithRetention(backend, "docs", 1);
    try (shipper) {
      long number = producer.generationNumber();
      shipper.onGenerationCommitted(
          new GenerationCommitEvent(
              number, root.resolve(FileFormat.generationDirName(number)), root));
    }
    return shipper;
  }

  private static final class FaultBackend implements StorageBackend {
    final HeapStorageBackend delegate = new HeapStorageBackend();
    volatile Fault fault;
    private int deleteAttempts;

    @Override
    public void put(String key, byte[] value) {
      delegate.put(key, value);
    }

    @Override
    public byte[] get(String key) {
      return delegate.get(key);
    }

    @Override
    public StoredValue getWithEtag(String key) {
      return delegate.getWithEtag(key);
    }

    @Override
    public byte[] getRange(String key, long offset, int length) {
      return delegate.getRange(key, offset, length);
    }

    @Override
    public List<String> list(String prefix) throws IOException {
      if (fault == Fault.THROW_LIST) throw new IOException("injected list failure");
      var keys = delegate.list(prefix);
      return fault == Fault.MISSING_LIST_CURRENT
          ? keys.stream().filter(key -> !key.endsWith("/" + FileFormat.MANIFEST_FILE)).toList()
          : keys;
    }

    @Override
    public void delete(String key) throws IOException {
      if (fault == Fault.THROW_DELETE) throw new IOException("injected delete failure");
      if (fault == Fault.PARTIAL_DELETE && deleteAttempts++ > 0) {
        throw new IOException("injected failure after the first deletion");
      }
      if (fault != Fault.NOOP_DELETE) delegate.delete(key);
    }

    @Override
    public ConditionalPutResult conditionalPut(String key, byte[] value, String expected)
        throws IOException {
      if (fault == Fault.POINTER_FAILURE && key.equals("docs/CURRENT")) {
        throw new IOException("injected pointer failure");
      }
      return delegate.conditionalPut(key, value, expected);
    }
  }
}
