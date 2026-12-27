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

import com.integrallis.vectors.db.storage.FileFormat;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** Immutable successor payloads through the public producer/shipper/follower path. */
class MutationGenerationReuseTest {
  @TempDir Path directory;

  @ParameterizedTest
  @CsvSource({
    "FLAT,128,false,append", "FLAT,512,false,append",
    "FLAT,128,true,append", "FLAT,512,true,append",
    "HNSW,128,false,append", "HNSW,512,false,append",
    "HNSW,128,true,append", "HNSW,512,true,append",
    "FLAT,128,false,replace", "FLAT,512,false,replace",
    "FLAT,128,true,replace", "FLAT,512,true,replace",
    "HNSW,128,false,replace", "HNSW,512,false,replace",
    "HNSW,128,true,replace", "HNSW,512,true,replace"
  })
  void smallMutationReusesImmutablePayloads(
      IndexType index, int count, boolean incremental, String operation) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("producer");
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incremental(backend, "repl", 2)
                : new GenerationShippingSubscriber(backend, "repl");
        var producer =
            IncrementalShippingContractTest.builder(root)
                .indexType(index)
                .replicateTo(shipper)
                .build()) {
      for (int i = 0; i < count; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      Path previous = root.resolve(FileFormat.generationDirName(producer.generationNumber()));
      List<Path> previousFiles;
      try (var files = Files.list(previous)) {
        previousFiles = files.toList();
      }
      var original = new java.util.LinkedHashMap<Path, byte[]>();
      long baseline = 0;
      for (Path file : previousFiles) {
        original.put(file, Files.readAllBytes(file));
        baseline += Files.size(file);
      }
      if (operation.equals("append")) {
        producer.add(IncrementalShippingContractTest.document(count, 0));
      } else {
        producer.upsert(IncrementalShippingContractTest.document(count / 2, 1));
      }
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      Path current = root.resolve(FileFormat.generationDirName(producer.generationNumber()));
      long written = 0;
      try (var files = Files.list(current)) {
        for (Path file : files.toList()) {
          boolean reused = false;
          for (Path predecessor : previousFiles) {
            reused |= Files.isSameFile(file, predecessor);
          }
          if (!reused) {
            written += Files.size(file);
          }
        }
      }
      for (var entry : original.entrySet()) {
        assertThat(Files.readAllBytes(entry.getKey())).isEqualTo(entry.getValue());
      }
      Path replica = directory.resolve("replica");
      GenerationSync.pull(backend, "repl", replica);
      try (var follower =
          IncrementalShippingContractTest.builder(replica).indexType(index).build()) {
        IncrementalShippingContractTest.assertEquivalent(producer, follower);
      }
      assertThat(shipper.shipFailureCount()).isZero();
      System.out.printf(
          "MUTATION_REUSE index=%s count=%d incremental=%s operation=%s baseline=%d written=%d%n",
          index, count, incremental, operation, baseline, written);
      assertThat(written)
          .as("small mutation must not rewrite the collection payload")
          .isLessThan(baseline / 2);
    }
  }
}
