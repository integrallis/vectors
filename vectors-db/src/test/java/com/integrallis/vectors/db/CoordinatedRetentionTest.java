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

import static com.integrallis.vectors.db.IncrementalShippingContractTest.awaitGeneration;
import static com.integrallis.vectors.db.IncrementalShippingContractTest.builder;
import static com.integrallis.vectors.db.IncrementalShippingContractTest.document;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.db.IncrementalShippingContractTest.ObservedBackend;
import com.integrallis.vectors.db.storage.FileFormat;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class CoordinatedRetentionTest {
  private static final String RECIPES = "repl/replication-v1/generations/";
  @TempDir Path directory;

  @Test
  void preservesLaggingDescriptorsUntilTheCallerAdvancesItsBoundary() throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    var generations = new ArrayList<Long>();
    try (var shipper =
            GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
        var producer = builder(source).build()) {
      for (int revision = 0; revision < 5; revision++) {
        producer.upsert(document(0, revision));
        producer.commit();
        producer.compact();
        generations.add(ship(backend, shipper, producer, source));
      }
      assertThat(backend.list(RECIPES)).hasSize(5);
      assertRevision(backend, generations.getFirst(), 0);
      String orphan = "repl/replication-v1/objects/orphan";
      backend.put(orphan, new byte[] {1});
      byte[] pointer = backend.get("repl/CURRENT");
      int beforeChunks = backend.list("repl/replication-v1/objects/").size();
      shipper.pruneBefore(generations.get(2));
      assertThat(backend.list(RECIPES)).hasSize(3);
      assertThat(backend.get(orphan)).isNull();
      assertThat(backend.list("repl/replication-v1/objects/").size()).isLessThan(beforeChunks - 1);
      assertThat(backend.get("repl/CURRENT")).isEqualTo(pointer);
      for (int i = 2; i < 5; i++) {
        assertRevision(backend, generations.get(i), i);
      }
      assertThatThrownBy(
              () ->
                  GenerationSync.pull(
                      backend, "repl", directory.resolve("pruned"), generations.getFirst()))
          .isInstanceOf(IOException.class);
      shipper.pruneBefore(generations.getLast());
      assertThat(backend.list(RECIPES)).hasSize(1);
      assertRevision(backend, generations.getLast(), 4);
    }
  }

  @Test
  void validatesEveryRetainedRecipeBeforeDeletingAnything() throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    try (var shipper =
            GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
        var producer = builder(source).build()) {
      var generations = publishThree(backend, shipper, producer, source);
      var before = backend.list("repl/");
      backend.failedGet = RECIPES + FileFormat.generationDirName(generations.get(1));
      backend.corrupt = true;
      assertThatThrownBy(() -> shipper.pruneBefore(generations.get(1)))
          .isInstanceOf(IOException.class);
      assertThat(backend.list("repl/")).containsExactlyElementsOf(before);
      backend.failedGet = null;
      shipper.pruneBefore(generations.get(1));
      assertThat(backend.list(RECIPES)).hasSize(2);
    }
  }

  @Test
  void interruptedDeletionRetriesWithoutChangingThePublishedSnapshot() throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    try (var shipper =
            GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
        var producer = builder(source).build()) {
      var generations = publishThree(backend, shipper, producer, source);
      byte[] pointer = backend.get("repl/CURRENT");
      backend.failedDelete = RECIPES + FileFormat.generationDirName(generations.get(1));
      assertThatThrownBy(() -> shipper.pruneBefore(generations.getLast()))
          .isInstanceOf(IOException.class);
      assertThat(backend.get(RECIPES + FileFormat.generationDirName(generations.getFirst())))
          .isNull();
      assertThat(backend.get("repl/CURRENT")).isEqualTo(pointer);
      assertRevision(backend, generations.getLast(), 2);
      backend.failedDelete = null;
      shipper.pruneBefore(generations.getLast());
      assertThat(backend.list(RECIPES)).hasSize(1);
      assertRevision(backend, generations.getLast(), 2);
    }
  }

  @Test
  void refusesToReportCleanupCompleteWhenDeletionSilentlyLeavesAnObject() throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    try (var shipper =
            GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
        var producer = builder(source).build()) {
      var generations = publishThree(backend, shipper, producer, source);
      backend.ignoredDelete = RECIPES + FileFormat.generationDirName(generations.getFirst());
      assertThatThrownBy(() -> shipper.pruneBefore(generations.getLast()))
          .isInstanceOf(IOException.class)
          .hasMessageContaining("remain after cleanup");
      assertRevision(backend, generations.getLast(), 2);
      backend.ignoredDelete = null;
      shipper.pruneBefore(generations.getLast());
      assertThat(backend.list(RECIPES)).hasSize(1);
    }
  }

  @Test
  void cleanupCannotRaceAnUploadAndRemoveItsUnpublishedChunks() throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    try (var shipper =
            GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
        var producer = builder(source).build()) {
      producer.add(document(0, 0));
      producer.commit();
      long first = ship(backend, shipper, producer, source);
      producer.upsert(document(0, 1));
      producer.commit();
      backend.block = true;
      shipper.onGenerationCommitted(event(producer, source));
      assertThat(backend.started.await(5, TimeUnit.SECONDS)).isTrue();
      try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
        var started = new CountDownLatch(1);
        var cleanup =
            executor.submit(
                () -> {
                  started.countDown();
                  shipper.pruneBefore(first);
                  return null;
                });
        try {
          assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();
          assertThatThrownBy(() -> cleanup.get(100, TimeUnit.MILLISECONDS))
              .isInstanceOf(TimeoutException.class);
        } finally {
          backend.resume.countDown();
        }
        cleanup.get(5, TimeUnit.SECONDS);
        awaitGeneration(backend, producer.generationNumber());
        assertRevision(backend, first, 0);
        assertRevision(backend, producer.generationNumber(), 1);
      } finally {
        backend.resume.countDown();
      }
    }
  }

  @Test
  void refusesWrongModeAndUnpublishedBoundaries() throws Exception {
    var backend = new ObservedBackend();
    try (var legacy = new GenerationShippingSubscriber(backend, "legacy");
        var automatic = GenerationShippingSubscriber.incremental(backend, "auto", 2)) {
      assertThatThrownBy(() -> legacy.pruneBefore(0)).isInstanceOf(IllegalStateException.class);
      assertThatThrownBy(() -> automatic.pruneBefore(0)).isInstanceOf(IllegalStateException.class);
    }
    var controlled = GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
    try (controlled;
        var producer = builder(directory.resolve("producer")).build()) {
      assertThatThrownBy(() -> controlled.pruneBefore(-1))
          .isInstanceOf(IllegalArgumentException.class);
      assertThatThrownBy(() -> controlled.pruneBefore(0)).isInstanceOf(IOException.class);
      producer.add(document(0, 0));
      producer.commit();
      long generation = ship(backend, controlled, producer, directory.resolve("producer"));
      var before = backend.list("repl/");
      assertThatThrownBy(() -> controlled.pruneBefore(generation + 1))
          .isInstanceOf(IOException.class);
      assertThat(backend.list("repl/")).containsExactlyElementsOf(before);
    }
  }

  @Test
  void canPruneAfterShippingClosesForTheApplicationsFinalCommit() throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    var shipper = GenerationShippingSubscriber.incrementalWithExternalRetention(backend, "repl");
    long latest;
    try (shipper;
        var producer = builder(source).build()) {
      latest = publishThree(backend, shipper, producer, source).getLast();
    }
    assertThat(backend.list(RECIPES)).hasSize(3);
    shipper.pruneBefore(latest);
    assertThat(backend.list(RECIPES)).hasSize(1);
    assertRevision(backend, latest, 2);
  }

  private ArrayList<Long> publishThree(
      ObservedBackend backend,
      GenerationShippingSubscriber shipper,
      VectorCollection producer,
      Path source)
      throws Exception {
    var generations = new ArrayList<Long>();
    for (int revision = 0; revision < 3; revision++) {
      producer.upsert(document(0, revision));
      producer.commit();
      generations.add(ship(backend, shipper, producer, source));
    }
    return generations;
  }

  private void assertRevision(ObservedBackend backend, long generation, int revision)
      throws Exception {
    Path target = directory.resolve("restored-" + generation);
    GenerationSync.pull(backend, "repl", target, generation);
    try (var follower = builder(target).build()) {
      assertThat(follower.documents()).hasSize(1);
      assertThat(follower.documents().getFirst().text()).isEqualTo(document(0, revision).text());
      assertThat(follower.documents().getFirst().vector())
          .containsExactly(document(0, revision).vector());
    }
  }

  private static long ship(
      ObservedBackend backend,
      GenerationShippingSubscriber shipper,
      VectorCollection producer,
      Path source)
      throws Exception {
    shipper.onGenerationCommitted(event(producer, source));
    awaitGeneration(backend, producer.generationNumber());
    assertThat(shipper.shipFailureCount()).isZero();
    return producer.generationNumber();
  }

  private static GenerationCommitEvent event(VectorCollection producer, Path source) {
    return new GenerationCommitEvent(
        producer.generationNumber(),
        source.resolve(FileFormat.generationDirName(producer.generationNumber())),
        source);
  }
}
