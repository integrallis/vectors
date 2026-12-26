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
import static com.integrallis.vectors.db.IncrementalShippingContractTest.builder;
import static com.integrallis.vectors.db.IncrementalShippingContractTest.document;
import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.storage.backend.HeapStorageBackend;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

@Tag("unit")
class GenerationPublicationRecoveryTest {
  @TempDir Path directory;

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void timedOutPointerCannotReplaceANewerPublication(boolean incremental) throws Exception {
    var backend = new DelayedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      backend.delayPointer = true;
      var failed = ship(backend, incremental, event(producer, root));
      assertThat(failed.shipFailureCount()).isEqualTo(1);
      assertThat(backend.get("repl/CURRENT")).isNull();
      producer.add(document(1, 0));
      producer.commit();
      assertThat(ship(backend, incremental, event(producer, root)).shipFailureCount()).isZero();
      long committed = producer.generationNumber();
      assertThat(GenerationSync.currentGeneration(backend, "repl")).isEqualTo(committed);
      backend.finishLate();
      assertThat(GenerationSync.currentGeneration(backend, "repl"))
          .as("a timed-out request must not roll CURRENT back")
          .isEqualTo(committed);
      var copy = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", copy);
      try (var follower = builder(copy).build()) {
        assertEquivalent(producer, follower);
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void anOldEventCannotRollBackCurrent(boolean incremental) throws Exception {
    var backend = new DelayedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      var old = event(producer, root);
      assertThat(ship(backend, incremental, old).shipFailureCount()).isZero();
      producer.add(document(1, 0));
      producer.commit();
      assertThat(ship(backend, incremental, event(producer, root)).shipFailureCount()).isZero();
      assertThat(ship(backend, incremental, old).shipFailureCount()).isEqualTo(1);
      assertThat(GenerationSync.currentGeneration(backend, "repl"))
          .isEqualTo(producer.generationNumber());
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void aConflictingRetryCannotRewriteACommittedSnapshot(boolean incremental) throws Exception {
    var backend = new DelayedBackend();
    var root = directory.resolve("producer");
    var wrongRoot = directory.resolve("conflicting-recovery");
    try (var producer = builder(root).build();
        var wrong = builder(wrongRoot).build()) {
      producer.add(document(0, 0));
      producer.commit();
      assertThat(ship(backend, incremental, event(producer, root)).shipFailureCount()).isZero();
      wrong.add(document(9, 9));
      wrong.commit();
      assertThat(wrong.generationNumber()).isEqualTo(producer.generationNumber());
      assertThat(ship(backend, incremental, event(wrong, wrongRoot)).shipFailureCount())
          .as("an already-published generation cannot change its content")
          .isEqualTo(1);
      var copy = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", copy);
      try (var follower = builder(copy).build()) {
        assertEquivalent(producer, follower);
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void watermarkOnlyTracksThisSubscribersConfirmedUploads(boolean incremental) throws Exception {
    var backend = new DelayedBackend();
    var root = directory.resolve("producer");
    var observer =
        incremental
            ? GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl")
            : new GenerationShippingSubscriber(backend, "repl");
    try (observer;
        var producer = builder(root).build()) {
      assertThat(observer.lastSuccessfullyShippedGeneration()).isEqualTo(-1);
      producer.add(document(0, 0));
      producer.commit();
      assertThat(ship(backend, incremental, event(producer, root)).shipFailureCount()).isZero();
      assertThat(observer.lastSuccessfullyShippedGeneration())
          .as("another subscriber's CURRENT is not a success for this one")
          .isEqualTo(-1);
      submitAndAwait(observer, event(producer, root));
      long first = producer.generationNumber();
      assertThat(observer.lastSuccessfullyShippedGeneration()).isEqualTo(first);
      producer.add(document(1, 0));
      producer.commit();
      backend.delayPointer = true;
      submitAndAwait(observer, event(producer, root));
      assertThat(observer.shipFailureCount()).isEqualTo(1);
      assertThat(observer.lastSuccessfullyShippedGeneration()).isEqualTo(first);
      backend.finishLate();
      assertThat(GenerationSync.currentGeneration(backend, "repl"))
          .isEqualTo(producer.generationNumber());
      assertThat(observer.lastSuccessfullyShippedGeneration())
          .as("a late ambiguous request remains unconfirmed")
          .isEqualTo(first);
      submitAndAwait(observer, event(producer, root));
      assertThat(observer.lastSuccessfullyShippedGeneration())
          .isEqualTo(producer.generationNumber());
      assertThat(observer.shipFailureCount()).isEqualTo(1);
    }
    assertThat(observer.lastSuccessfullyShippedGeneration()).isGreaterThan(0);
  }

  @Test
  void retryRepairsAnIncrementalPointerWithAMismatchedRecipeHash() throws Exception {
    var backend = new DelayedBackend();
    var root = directory.resolve("producer");
    try (var producer = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      var event = event(producer, root);
      assertThat(ship(backend, true, event).shipFailureCount()).isZero();
      byte[] valid = backend.get("repl/CURRENT");
      byte[] damaged = valid.clone();
      damaged[damaged.length - 1] ^= 1;
      backend.put("repl/CURRENT", damaged);
      var retry = ship(backend, true, event);
      assertThat(retry.shipFailureCount()).isZero();
      assertThat(backend.get("repl/CURRENT"))
          .as("success requires a pointer to the verified recipe")
          .isEqualTo(valid);
      var copy = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", copy);
      try (var follower = builder(copy).build()) {
        assertEquivalent(producer, follower);
      }
    }
  }

  private static void submitAndAwait(
      GenerationShippingSubscriber shipper, GenerationCommitEvent event)
      throws InterruptedException {
    var finished = new java.util.concurrent.CountDownLatch(1);
    shipper.onGenerationCommitted(event, finished::countDown);
    assertThat(finished.await(10, java.util.concurrent.TimeUnit.SECONDS)).isTrue();
  }

  private static GenerationCommitEvent event(VectorCollection producer, Path root) {
    long generation = producer.generationNumber();
    return new GenerationCommitEvent(
        generation, root.resolve(FileFormat.generationDirName(generation)), root);
  }

  private static GenerationShippingSubscriber ship(
      StorageBackend backend, boolean incremental, GenerationCommitEvent event) {
    var shipper =
        incremental
            ? GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl")
            : new GenerationShippingSubscriber(backend, "repl");
    try (shipper) {
      shipper.onGenerationCommitted(event);
    }
    return shipper;
  }

  private static final class DelayedBackend implements StorageBackend {
    private final HeapStorageBackend delegate = new HeapStorageBackend();
    volatile boolean delayPointer;
    private String lateKey;
    private byte[] lateValue;
    private String lateEtag;
    private boolean lateConditional;

    private void delay(String key, byte[] value, String etag, boolean conditional)
        throws IOException {
      delayPointer = false;
      lateKey = key;
      lateValue = value.clone();
      lateEtag = etag;
      lateConditional = conditional;
      throw new IOException("request timed out; server may apply it later");
    }

    void finishLate() throws IOException {
      assertThat(lateKey).isNotNull();
      if (lateConditional) delegate.conditionalPut(lateKey, lateValue, lateEtag);
      else delegate.put(lateKey, lateValue);
    }

    @Override
    public void put(String key, byte[] value) throws IOException {
      if (delayPointer && key.equals("repl/CURRENT")) delay(key, value, null, false);
      delegate.put(key, value);
    }

    @Override
    public ConditionalPutResult conditionalPut(String key, byte[] value, String expected)
        throws IOException {
      if (delayPointer && key.equals("repl/CURRENT")) delay(key, value, expected, true);
      return delegate.conditionalPut(key, value, expected);
    }

    @Override
    public byte[] get(String key) throws IOException {
      return delegate.get(key);
    }

    @Override
    public StoredValue getWithEtag(String key) throws IOException {
      return delegate.getWithEtag(key);
    }

    @Override
    public byte[] getRange(String key, long offset, int length) throws IOException {
      return delegate.getRange(key, offset, length);
    }

    @Override
    public List<String> list(String prefix) throws IOException {
      return delegate.list(prefix);
    }

    @Override
    public void delete(String key) throws IOException {
      delegate.delete(key);
    }
  }
}
