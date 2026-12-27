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
import com.integrallis.vectors.db.storage.Manifest;
import java.nio.file.Path;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

class GenerationPublicationInvariantsTest {
  @TempDir Path directory;

  @ParameterizedTest
  @CsvSource({"FLAT,false", "FLAT,true", "HNSW,false", "HNSW,true"})
  void compactionPublishesItsCommittedGeneration(IndexType index, boolean incremental)
      throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incremental(backend, "repl", 2)
                : new GenerationShippingSubscriber(backend, "repl");
        var producer =
            IncrementalShippingContractTest.builder(directory.resolve("producer"))
                .indexType(index)
                .replicateTo(shipper)
                .build()) {
      for (int i = 0; i < 4; i++) {
        producer.add(IncrementalShippingContractTest.document(i, 0));
      }
      producer.commit();
      producer.delete("doc-1");
      producer.commit();
      IncrementalShippingContractTest.awaitGeneration(backend, producer.generationNumber());
      long previous = producer.generationNumber();
      producer.compact();
      assertThat(producer.generationNumber()).isGreaterThan(previous);
      long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
      while (shipper.lastSuccessfullyShippedGeneration() < producer.generationNumber()
          && System.nanoTime() < deadline) {
        Thread.sleep(10);
      }
      assertThat(shipper.lastSuccessfullyShippedGeneration())
          .isEqualTo(producer.generationNumber());
      Path replica = directory.resolve("replica");
      GenerationSync.pull(backend, "repl", replica);
      try (var follower =
          IncrementalShippingContractTest.builder(replica).indexType(index).build()) {
        IncrementalShippingContractTest.assertEquivalent(producer, follower);
        assertThat(follower.physicalSize()).isEqualTo(3);
      }
    }
  }

  @ParameterizedTest
  @CsvSource({
    "FLAT,append,true,false", "HNSW,append,true,false", "FLAT,compact,true,false",
        "HNSW,compact,true,false",
    "FLAT,append,false,false", "HNSW,append,false,false", "FLAT,compact,false,false",
        "HNSW,compact,false,false",
    "FLAT,append,true,true", "HNSW,append,true,true", "FLAT,compact,true,true",
        "HNSW,compact,true,true",
    "FLAT,append,false,true", "HNSW,append,false,true", "FLAT,compact,false,true",
        "HNSW,compact,false,true"
  })
  void reopenedMutationsPreserveTheStoredNormalizationFlag(
      IndexType index, String operation, boolean normalized, boolean shipping) throws Exception {
    Path root = directory.resolve("normalized");
    float[] originalVector;
    try (var collection =
        VectorCollection.builder()
            .dimension(2)
            .metric(SimilarityFunction.COSINE)
            .indexType(index)
            .normalizeCosineVectors(normalized)
            .storagePath(root)
            .build()) {
      collection.add(Document.of("one", new float[] {3, 4}, "one"));
      collection.add(Document.of("two", new float[] {4, 3}, "two"));
      collection.commit();
      originalVector = collection.get("one").vector().clone();
    }
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    try (var shipper = new GenerationShippingSubscriber(backend, "repl")) {
      var builder =
          VectorCollection.builder()
              .dimension(2)
              .metric(SimilarityFunction.COSINE)
              .indexType(index)
              .normalizeCosineVectors(!normalized)
              .storagePath(root);
      if (shipping) {
        builder.replicateTo(shipper);
      }
      try (var collection = builder.build()) {
        if (operation.equals("append")) {
          collection.add(Document.of("three", new float[] {1, 2}, "three"));
          collection.commit();
        } else {
          collection.delete("two");
          collection.commit();
          collection.compact();
        }
        var manifest =
            Manifest.readFrom(
                root.resolve(FileFormat.generationDirName(collection.generationNumber()))
                    .resolve(FileFormat.MANIFEST_FILE));
        assertThat(manifest.vectorsNormalized()).isEqualTo(normalized);
        assertThat(collection.get("one").vector()).containsExactly(originalVector);
      }
    }
  }
}
