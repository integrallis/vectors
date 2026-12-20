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
import java.io.IOException;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class PinnedGenerationSyncTest {
  @TempDir Path directory;

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void restoresThePinnedSnapshotThenAdvancesWithoutRollingBack(boolean incremental)
      throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    Path target = directory.resolve("follower");
    try (var producer = builder(source).build()) {
      producer.add(document(0, 0));
      producer.commit();
      long first = ship(backend, producer, source, incremental);
      producer.add(document(1, 0));
      producer.commit();
      long latest = ship(backend, producer, source, incremental);

      assertThat(GenerationSync.currentGeneration(backend, "/repl")).isEqualTo(latest);
      assertThat(GenerationSync.pull(backend, "repl", target, first)).isEqualTo(first);
      try (var follower = builder(target).build()) {
        assertThat(follower.documents())
            .extracting(document -> document.id())
            .containsExactly("doc-0");
        assertThat(GenerationSync.pull(backend, "repl", target)).isEqualTo(latest);
        assertThat(follower.refresh()).isTrue();
        assertThat(follower.size()).isEqualTo(2);
        assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", target, first))
            .isInstanceOf(IOException.class);
        assertThat(GenerationDirectory.readCurrent(target)).isEqualTo(latest);
        assertThat(follower.size()).isEqualTo(2);
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void corruptPinnedPayloadPreservesThePreviousLocalSnapshotAndCanRetry(boolean incremental)
      throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    Path target = directory.resolve("follower");
    try (var producer = builder(source).build()) {
      producer.add(document(0, 0));
      producer.commit();
      long first = ship(backend, producer, source, incremental);
      GenerationSync.pull(backend, "repl", target, first);
      producer.add(document(1, 0));
      producer.commit();
      long second = ship(backend, producer, source, incremental);
      producer.add(document(2, 0));
      producer.commit();
      long latest = ship(backend, producer, source, incremental);
      String name = FileFormat.generationDirName(second);
      backend.failedGet =
          incremental
              ? "repl/replication-v1/generations/" + name
              : "repl/" + name + "/metadata.bin";
      backend.corrupt = true;
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", target, second))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(target)).isEqualTo(first);
      backend.failedGet = null;
      assertThat(GenerationSync.pull(backend, "repl", target, second)).isEqualTo(second);
      try (var follower = builder(target).build()) {
        assertThat(follower.size()).isEqualTo(2);
      }
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", target, latest + 1))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(target)).isEqualTo(second);
    }
  }

  @Test
  void refusesPrunedGenerationInsteadOfSilentlyRestoringTheLatest() throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    Path target = directory.resolve("follower");
    try (var producer = builder(source).build()) {
      producer.add(document(0, 0));
      producer.commit();
      long first = ship(backend, producer, source, true);
      for (int id = 1; id <= 3; id++) {
        producer.add(document(id, 0));
        producer.commit();
        ship(backend, producer, source, true);
      }
      assertThat(
              backend.get("repl/replication-v1/generations/" + FileFormat.generationDirName(first)))
          .isNull();
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", target, first))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(target)).isEqualTo(-1);
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void refusesAValidManifestOrRecipeStoredUnderTheWrongGeneration(boolean incremental)
      throws Exception {
    var backend = new ObservedBackend();
    Path source = directory.resolve("producer");
    Path target = directory.resolve("follower");
    try (var producer = builder(source).build()) {
      producer.add(document(0, 0));
      producer.commit();
      long first = ship(backend, producer, source, incremental);
      producer.add(document(1, 0));
      producer.commit();
      long second = ship(backend, producer, source, incremental);
      String prefix = incremental ? "repl/replication-v1/generations/" : "repl/";
      String suffix = incremental ? "" : "/manifest.bin";
      byte[] newer = backend.get(prefix + FileFormat.generationDirName(second) + suffix);
      assertThat(newer).isNotNull();
      backend.put(prefix + FileFormat.generationDirName(first) + suffix, newer);
      assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", target, first))
          .isInstanceOf(IOException.class);
      assertThat(GenerationDirectory.readCurrent(target)).isEqualTo(-1);
    }
  }

  @Test
  void validatesPointersAndExplicitGenerationBeforeRestoring() throws Exception {
    var backend = new ObservedBackend();
    assertThat(GenerationSync.currentGeneration(backend, "repl")).isEqualTo(-1);
    assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", directory, 0))
        .isInstanceOf(IOException.class);
    assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", directory, -1))
        .isInstanceOf(IllegalArgumentException.class);
    backend.put("repl/CURRENT", new byte[9]);
    assertThatThrownBy(() -> GenerationSync.currentGeneration(backend, "repl"))
        .isInstanceOf(IOException.class);
    assertThatThrownBy(() -> GenerationSync.pull(backend, "repl", directory, 0))
        .isInstanceOf(IOException.class);
    assertThat(GenerationDirectory.readCurrent(directory)).isEqualTo(-1);
  }

  private static long ship(
      ObservedBackend backend, VectorCollection producer, Path source, boolean incremental)
      throws Exception {
    long generation = producer.generationNumber();
    try (var shipper =
        incremental
            ? GenerationShippingSubscriber.incremental(backend, "repl", 3)
            : new GenerationShippingSubscriber(backend, "repl")) {
      shipper.onGenerationCommitted(
          new GenerationCommitEvent(
              generation, source.resolve(FileFormat.generationDirName(generation)), source));
    }
    return generation;
  }
}
