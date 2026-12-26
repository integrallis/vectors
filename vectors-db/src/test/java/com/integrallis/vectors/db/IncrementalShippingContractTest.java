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
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.storage.backend.HeapStorageBackend;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

/** Structural byte counts and recovery checks; no latency or retrieval-quality claim. */
class IncrementalShippingContractTest {
  private static final int DIM = 256;
  @TempDir Path directory;

  @ParameterizedTest
  @CsvSource({"1024,false", "4096,false", "1024,true", "4096,true"})
  void recordsBytesForAppendReplacementAndDeletion(int count, boolean incremental)
      throws Exception {
    var backend = new ObservedBackend();
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incremental(backend, "repl", 2)
                : new GenerationShippingSubscriber(backend, "repl");
        var producer = builder(directory.resolve("producer")).replicateTo(shipper).build();
        var follower = builder(directory.resolve("follower")).build()) {
      for (int i = 0; i < count; i++) {
        producer.add(document(i, 0));
      }
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      long previousBytes = backend.bytes.get();
      long previousPuts = backend.puts.get();
      for (var operation : List.of("append", "replace", "delete")) {
        switch (operation) {
          case "append" -> producer.add(document(count, 0));
          case "replace" -> producer.upsert(document(count / 2, 1));
          case "delete" -> assertThat(producer.delete("doc-" + count / 3)).isTrue();
          default -> throw new AssertionError(operation);
        }
        producer.commit();
        awaitGeneration(backend, producer.generationNumber());
        long bytes = backend.bytes.get() - previousBytes;
        long puts = backend.puts.get() - previousPuts;
        previousBytes = backend.bytes.get();
        previousPuts = backend.puts.get();
        GenerationSync.pull(backend, "repl", directory.resolve("follower"));
        assertThat(follower.refresh()).isTrue();
        assertEquivalent(producer, follower);
        Path generation =
            directory
                .resolve("producer")
                .resolve(FileFormat.generationDirName(producer.generationNumber()));
        long localBytes;
        try (var files = Files.list(generation)) {
          localBytes =
              files
                  .mapToLong(
                      p -> {
                        try {
                          return Files.size(p);
                        } catch (IOException e) {
                          throw new java.io.UncheckedIOException(e);
                        }
                      })
                  .sum();
        }
        System.out.printf(
            "SHIPPING_BYTES {\"records\":%d,\"operation\":\"%s\",\"incremental\":%s,\"remoteBytes\":%d,\"puts\":%d,\"localGenerationBytes\":%d}%n",
            count, operation, incremental, bytes, puts, localBytes);
        if (incremental) {
          long baseline =
              count == 1024
                  ? (operation.equals("append") ? 1_623_585 : 1_625_257)
                  : (operation.equals("append") ? 6_498_849 : 6_500_716);
          assertThat(bytes)
              .as("registered 90%% reduction gate for %s at N=%d", operation, count)
              .isLessThanOrEqualTo(baseline / 10);
          // A cold follower reconstructs the full snapshot without any predecessor generation.
          var cold = directory.resolve("cold-" + operation);
          GenerationSync.pull(backend, "repl", cold);
          try (var replica = builder(cold).build()) {
            assertEquivalent(producer, replica);
          }
        }
      }
      assertThat(shipper.shipFailureCount()).isZero();
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"missing", "corrupt"})
  void incompleteDownloadDoesNotAdvanceTheFollowersCurrent(String failure) throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("follower");
    try (var shipper = new GenerationShippingSubscriber(backend, "repl");
        var producer = builder(directory.resolve("producer")).replicateTo(shipper).build();
        var follower = builder(root).build()) {
      producer.add(document(0, 0));
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      long old = GenerationSync.pull(backend, "repl", root);
      assertThat(follower.refresh()).isTrue();
      producer.add(document(1, 0));
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      backend.failedGet =
          "repl/" + FileFormat.generationDirName(producer.generationNumber()) + "/metadata.bin";
      backend.corrupt = failure.equals("corrupt");
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", root))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(root)).isEqualTo(old);
      assertThat(follower.size()).isEqualTo(1);
      backend.failedGet = null;
      GenerationSync.pull(backend, "repl", root);
      assertThat(follower.refresh()).isTrue();
      assertEquivalent(producer, follower);
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void delayedShippingKeepsItsGenerationAliveAcrossLocalPruning(boolean incremental)
      throws Exception {
    var backend = new ObservedBackend();
    backend.block = true;
    var root = directory.resolve("producer");
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incremental(backend, "repl", 2)
                : new GenerationShippingSubscriber(backend, "repl");
        var producer =
            builder(root)
                .replicateTo(shipper)
                .backgroundCompaction(Duration.ofDays(1))
                .retainGenerations(1)
                .build()) {
      producer.add(document(0, 0));
      producer.commit();
      assertThat(backend.started.await(10, TimeUnit.SECONDS)).isTrue();
      long first = producer.generationNumber();
      try {
        for (int i = 1; i < 4; i++) {
          producer.add(document(i, 0));
          producer.commit();
        }
        ((VectorCollectionImpl) producer).pruneRetiredGenerations();
        assertThat(root.resolve(FileFormat.generationDirName(first)))
            .as("the queued shipper owns a live generation until its upload finishes")
            .exists();
      } finally {
        backend.resume.countDown();
      }
      awaitGeneration(backend, producer.generationNumber());
      assertThat(shipper.shipFailureCount()).isZero();
      // CURRENT publication precedes the upload's finally/release; wait for actual reclamation.
      long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
      Path retired = root.resolve(FileFormat.generationDirName(first));
      while (Files.exists(retired) && System.nanoTime() < deadline) {
        ((VectorCollectionImpl) producer).pruneRetiredGenerations();
        Thread.sleep(10);
      }
      assertThat(retired).doesNotExist();
      GenerationSync.pull(backend, "repl", directory.resolve("follower"));
      try (var follower = builder(directory.resolve("follower")).build()) {
        assertEquivalent(producer, follower);
      }
    } finally {
      backend.resume.countDown();
    }
  }

  static VectorCollectionBuilder builder(Path root) {
    return VectorCollection.builder()
        .dimension(DIM)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.FLAT)
        .storagePath(root);
  }

  @Test
  void repeatedPullNeverRewritesAFileHeldByTheFollower() throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("follower");
    try (var shipper = new GenerationShippingSubscriber(backend, "repl");
        var producer = builder(directory.resolve("producer")).replicateTo(shipper).build()) {
      producer.add(document(0, 0));
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      long number = GenerationSync.pull(backend, "repl", root);
      var metadata = root.resolve(FileFormat.generationDirName(number)).resolve("metadata.bin");
      var sentinel = java.nio.file.attribute.FileTime.fromMillis(123_000);
      Files.setLastModifiedTime(metadata, sentinel);
      try (var follower = builder(root).build()) {
        assertThat(GenerationSync.pull(backend, "repl", root)).isEqualTo(number);
        assertThat(Files.getLastModifiedTime(metadata)).isEqualTo(sentinel);
        assertEquivalent(producer, follower);
        var bytes = Files.readAllBytes(metadata);
        bytes[bytes.length - 1] ^= 1;
        backend.delegate.put(
            "repl/" + FileFormat.generationDirName(number) + "/metadata.bin", bytes);
        // The already-verified local snapshot is authoritative for an idempotent pull. Remote
        // corruption cannot overwrite its mapped files.
        GenerationSync.pull(backend, "repl", root);
        assertThat(Files.getLastModifiedTime(metadata)).isEqualTo(sentinel);
        assertEquivalent(producer, follower);
      }
    }
  }

  @Test
  void staleRemotePointerCannotRollBackAnUpdatedFollower() throws Exception {
    var backend = new ObservedBackend();
    var root = directory.resolve("follower");
    try (var shipper = new GenerationShippingSubscriber(backend, "repl");
        var producer = builder(directory.resolve("producer")).replicateTo(shipper).build()) {
      producer.add(document(0, 0));
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      byte[] first = backend.get("repl/CURRENT");
      producer.add(document(1, 0));
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      long latest = GenerationSync.pull(backend, "repl", root);
      backend.delegate.put("repl/CURRENT", first);
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", root))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(root)).isEqualTo(latest);
    }
  }

  @Test
  void manifestDrivesTheDownloadEvenWhenObjectListingIsUnavailable() throws Exception {
    var backend = new ObservedBackend();
    backend.rejectList = true;
    try (var shipper = new GenerationShippingSubscriber(backend, "repl");
        var producer = builder(directory.resolve("producer")).replicateTo(shipper).build()) {
      producer.add(document(0, 0));
      producer.commit();
      awaitGeneration(backend, producer.generationNumber());
      var root = directory.resolve("follower");
      GenerationSync.pull(backend, "repl", root);
      try (var follower = builder(root).build()) {
        assertEquivalent(producer, follower);
      }
    }
  }

  @Test
  void aRejectedUploadReleasesItsLease() {
    var backend = new ObservedBackend();
    var shipper = new GenerationShippingSubscriber(backend, "repl");
    shipper.close();
    var closed = new AtomicLong();
    var event = new GenerationCommitEvent(1, directory.resolve("generation"), directory);
    assertThatThrownBy(() -> shipper.onGenerationCommitted(event, closed::incrementAndGet))
        .isInstanceOf(java.util.concurrent.RejectedExecutionException.class);
    assertThat(closed.get()).isEqualTo(1);
  }

  static Document document(int id, int revision) {
    var random = new Random(232_000L + id * 31L + revision);
    var vector = new float[DIM];
    for (int i = 0; i < DIM; i++) {
      vector[i] = random.nextFloat();
    }
    return Document.of(
        "doc-" + id,
        vector,
        "document " + id + " revision " + revision + " " + "text ".repeat(100));
  }

  static void assertEquivalent(VectorCollection producer, VectorCollection follower)
      throws IOException {
    Path source =
        producer
            .config()
            .storageRoot()
            .resolve(FileFormat.generationDirName(producer.generationNumber()));
    Path target =
        follower
            .config()
            .storageRoot()
            .resolve(FileFormat.generationDirName(follower.generationNumber()));
    try (var files = Files.list(source)) {
      for (Path path : files.toList()) {
        assertThat(Files.mismatch(path, target.resolve(path.getFileName())))
            .as("exact transported file %s", path.getFileName())
            .isEqualTo(-1);
      }
    }
    assertThat(follower.size()).isEqualTo(producer.size());
    var expected =
        producer.documents().stream()
            .collect(java.util.stream.Collectors.toMap(Document::id, d -> d));
    for (var document : follower.documents()) {
      var original = expected.remove(document.id());
      assertThat(original).isNotNull();
      assertThat(document.vector()).containsExactly(original.vector());
      assertThat(document.text()).isEqualTo(original.text());
      assertThat(document.metadata()).isEqualTo(original.metadata());
    }
    assertThat(expected).isEmpty();
    for (int i = 0; i < 5; i++) {
      var query = SearchRequest.builder(document(i, 0).vector(), 10).build();
      var actualHits = follower.search(query).hits();
      var expectedHits = producer.search(query).hits();
      assertThat(actualHits.stream().map(hit -> hit.id()).toList())
          .isEqualTo(expectedHits.stream().map(hit -> hit.id()).toList());
      for (var hit : actualHits) {
        assertThat(hit.score()).isFinite();
      }
      // Default SIMD can vary low score bits for unchanged input (#237). File bytes and IDs
      // above remain exact. check also runs shippingScalarTest, where score bits must match.
      if (Boolean.getBoolean("vectors.forceScalar")) {
        assertThat(
                com.integrallis.vectors.core.VectorizationProvider.getInstance()
                    .getClass()
                    .getSimpleName())
            .isEqualTo("ScalarVectorUtilSupport");
        assertThat(actualHits.stream().map(hit -> Float.floatToIntBits(hit.score())).toList())
            .isEqualTo(
                expectedHits.stream().map(hit -> Float.floatToIntBits(hit.score())).toList());
      }
    }
  }

  static void awaitGeneration(ObservedBackend backend, long generation) throws Exception {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
    while (System.nanoTime() < deadline) {
      var current = backend.delegate.get("repl/CURRENT");
      if (current != null
          && ByteBuffer.wrap(current)
                  .order(ByteOrder.LITTLE_ENDIAN)
                  .getLong(current.length == 8 ? 0 : 16)
              == generation) {
        return;
      }
      Thread.sleep(10);
    }
    throw new AssertionError("generation " + generation + " was not shipped");
  }

  static final class ObservedBackend implements StorageBackend {
    final HeapStorageBackend delegate = new HeapStorageBackend();
    final AtomicLong bytes = new AtomicLong();
    final AtomicLong puts = new AtomicLong();
    final CountDownLatch started = new CountDownLatch(1);
    final CountDownLatch resume = new CountDownLatch(1);
    volatile boolean block;
    volatile boolean corrupt;
    volatile String failedGet;
    volatile boolean rejectList;
    volatile String failedPut;
    volatile String failedDelete;
    volatile String ignoredDelete;

    @Override
    public void put(String key, byte[] value) throws IOException {
      beforePut(key, value);
      delegate.put(key, value);
    }

    private void beforePut(String key, byte[] value) throws IOException {
      if (key.equals(failedPut)) {
        throw new IOException("injected upload failure");
      }
      if (block) {
        started.countDown();
        try {
          if (!resume.await(20, TimeUnit.SECONDS)) {
            throw new IOException("test upload was not released");
          }
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
          throw new IOException(e);
        }
      }
      bytes.addAndGet(value.length);
      puts.incrementAndGet();
    }

    @Override
    public byte[] get(String key) throws IOException {
      if (key.equals(failedGet)) {
        return corrupt ? new byte[] {1, 2, 3} : null;
      }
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
      if (rejectList) {
        throw new IOException("listing unavailable");
      }
      return delegate.list(prefix);
    }

    @Override
    public void delete(String key) throws IOException {
      if (key.equals(ignoredDelete)) {
        return;
      }
      if (key.equals(failedDelete)) {
        throw new IOException("injected deletion failure");
      }
      delegate.delete(key);
    }

    @Override
    public ConditionalPutResult conditionalPut(String key, byte[] value, String expected)
        throws IOException {
      beforePut(key, value);
      return delegate.conditionalPut(key, value, expected);
    }
  }
}
