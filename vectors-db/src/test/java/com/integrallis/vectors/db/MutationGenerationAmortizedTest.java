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

/** Frozen 96-commit payload accounting, including every automatic consolidation. */
class MutationGenerationAmortizedTest {
  @TempDir Path directory;

  @ParameterizedTest
  @CsvSource({"128,false", "512,false", "128,true", "512,true"})
  void amortizedBytesIncludeEveryConsolidation(int count, boolean incremental) throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path root = directory.resolve("producer");
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incremental(backend, "repl", 2)
                : new GenerationShippingSubscriber(backend, "repl");
        var producer = IncrementalShippingContractTest.builder(root).replicateTo(shipper).build()) {
      for (int i = 0; i < count; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      long totalWritten = 0;
      long totalLogical = 0;
      for (int step = 0; step < 96; step++) {
        Path previous = root.resolve(FileFormat.generationDirName(producer.generationNumber()));
        List<Path> previousFiles;
        try (var files = Files.list(previous)) {
          previousFiles = files.toList();
        }
        if (step % 2 == 0) {
          producer.add(IncrementalShippingContractTest.document(count + step, 0));
        } else {
          producer.upsert(IncrementalShippingContractTest.document(step % count, step));
        }
        producer.commit();
        IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
        Path current = root.resolve(FileFormat.generationDirName(producer.generationNumber()));
        long written = 0;
        long logical = 0;
        try (var files = Files.list(current)) {
          for (Path file : files.toList()) {
            long length = Files.size(file);
            logical += length;
            boolean reused = false;
            for (Path old : previousFiles) {
              reused |= Files.isSameFile(file, old);
            }
            if (!reused) {
              written += length;
            }
          }
        }
        totalWritten += written;
        totalLogical += logical;
        System.out.printf(
            "MUTATION_STEP count=%d incremental=%s step=%d written=%d logical=%d%n",
            count, incremental, step, written, logical);
        if (step % 32 == 31) {
          Path replica = directory.resolve("replica-" + step);
          GenerationSync.pull(backend, "repl", replica);
          try (var follower = IncrementalShippingContractTest.builder(replica).build()) {
            IncrementalShippingContractTest.assertEquivalent(producer, follower);
          }
        }
      }
      assertThat(shipper.shipFailureCount()).isZero();
      System.out.printf(
          "MUTATION_AMORTIZED count=%d incremental=%s written=%d logical=%d%n",
          count, incremental, totalWritten, totalLogical);
      assertThat(totalWritten).isLessThan(totalLogical / 4);
    }
  }
}
