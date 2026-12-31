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
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@code hnswDeterministicParallelBuild(true)} (#274) reaches every HNSW build path of a
 * collection: the persistent full build and append, and the in-memory build and append. The same
 * seed gives the same {@code graph.bin} and the same answers at 1, 2 and 8 threads.
 *
 * <p>Runs in {@code shippingScalarTest} (forced scalar provider) because bit identity under the
 * default SIMD provider is subject to #237.
 */
@Tag("scalar-determinism")
class DeterministicParallelCollectionTest {

  private static final int DIM = 16;
  private static final int N = 2_400;

  @TempDir Path dir;

  @Test
  void persistentGraphsAreTheSameAtEveryThreadCount() throws IOException {
    float[][] rows = rows();
    List<byte[]> graphs = new ArrayList<>();
    List<List<String>> answers = new ArrayList<>();
    for (int threads : new int[] {1, 2, 8}) {
      Path root = dir.resolve("t" + threads);
      answers.add(twoCommitIngest(root, threads, true, rows));
      graphs.add(Files.readAllBytes(newestGraph(root)));
    }
    assertThat(graphs.get(1)).isEqualTo(graphs.get(0));
    assertThat(graphs.get(2)).isEqualTo(graphs.get(0));
    assertThat(answers.get(1)).isEqualTo(answers.get(0));
    assertThat(answers.get(2)).isEqualTo(answers.get(0));
  }

  @Test
  void inMemoryAnswersAreTheSameAtEveryThreadCount() {
    float[][] rows = rows();
    List<String> one = twoCommitIngest(null, 1, true, rows);
    assertThat(twoCommitIngest(null, 2, true, rows)).isEqualTo(one);
    assertThat(twoCommitIngest(null, 8, true, rows)).isEqualTo(one);
  }

  @Test
  void theSwitchIsOffByDefault() throws IOException {
    float[][] rows = rows();
    Path root = dir.resolve("default");
    try (VectorCollection c = baseBuilder(root, 1, QuantizerKind.NONE).build()) {
      assertThat(c.config().hnswParams().deterministicParallel()).isFalse();
      ingest(c, rows);
    }
    twoCommitIngest(dir.resolve("off"), 1, false, rows);
    assertThat(Files.readAllBytes(newestGraph(root)))
        .isEqualTo(Files.readAllBytes(newestGraph(dir.resolve("off"))));
  }

  @Test
  void quantizedPersistentAppendsAreTheSameAtEveryThreadCount() throws IOException {
    // A quantized collection appends from the materialized matrix, a separate code path.
    float[][] rows = rows();
    List<byte[]> graphs = new ArrayList<>();
    for (int threads : new int[] {1, 2, 8}) {
      Path root = dir.resolve("sq8-t" + threads);
      try (VectorCollection c =
          baseBuilder(root, threads, QuantizerKind.SQ8)
              .hnswDeterministicParallelBuild(true)
              .build()) {
        ingest(c, rows);
      }
      graphs.add(Files.readAllBytes(newestGraph(root)));
    }
    assertThat(graphs.get(1)).isEqualTo(graphs.get(0));
    assertThat(graphs.get(2)).isEqualTo(graphs.get(0));
  }

  private static VectorCollectionBuilder baseBuilder(Path root, int threads, QuantizerKind q) {
    return VectorCollection.builder()
        .dimension(DIM)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.HNSW)
        .quantizer(q)
        .hnswM(8)
        .hnswEfConstruction(40)
        .hnswBuildThreads(threads)
        .hnswSeed(7L)
        .autoCommitThreshold(Integer.MAX_VALUE)
        .storagePath(root);
  }

  private static void ingest(VectorCollection c, float[][] rows) {
    int half = rows.length / 2;
    for (int i = 0; i < half; i++) c.add(Document.of("v" + i, rows[i]));
    c.commit();
    for (int i = half; i < rows.length; i++) c.add(Document.of("v" + i, rows[i]));
    c.commit();
  }

  @Test
  void theSwitchChangesTheGraph() throws IOException {
    // Observable: with the switch off at one thread the build is the ordinary sequential one.
    float[][] rows = rows();
    twoCommitIngest(dir.resolve("on"), 1, true, rows);
    twoCommitIngest(dir.resolve("off"), 1, false, rows);
    assertThat(Files.readAllBytes(newestGraph(dir.resolve("on"))))
        .isNotEqualTo(Files.readAllBytes(newestGraph(dir.resolve("off"))));
  }

  private static List<String> twoCommitIngest(
      Path root, int threads, boolean deterministic, float[][] rows) {
    VectorCollectionBuilder b =
        VectorCollection.builder()
            .dimension(DIM)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.HNSW)
            .hnswM(8)
            .hnswEfConstruction(40)
            .hnswBuildThreads(threads)
            .hnswSeed(7L)
            .hnswDeterministicParallelBuild(deterministic)
            .autoCommitThreshold(Integer.MAX_VALUE);
    if (root != null) b.storagePath(root);
    List<String> out = new ArrayList<>();
    try (VectorCollection c = b.build()) {
      assertThat(c.config().hnswParams().deterministicParallel()).isEqualTo(deterministic);
      int half = rows.length / 2;
      for (int i = 0; i < half; i++) c.add(Document.of("v" + i, rows[i]));
      c.commit();
      for (int i = half; i < rows.length; i++) c.add(Document.of("v" + i, rows[i]));
      c.commit();
      Random q = new Random(99L);
      for (int i = 0; i < 30; i++) {
        float[] query = new float[DIM];
        for (int d = 0; d < DIM; d++) query[d] = (float) q.nextGaussian();
        for (SearchResult.Hit h :
            c.search(SearchRequest.builder(query, 10).searchListSize(10).build()).hits()) {
          out.add(h.id() + ':' + Float.floatToRawIntBits(h.score()));
        }
        out.add("|");
      }
    }
    return out;
  }

  private static Path newestGraph(Path root) throws IOException {
    try (Stream<Path> files = Files.walk(root)) {
      return files
          .filter(p -> p.getFileName().toString().equals(FileFormat.GRAPH_FILE))
          .filter(p -> p.getParent().getFileName().toString().startsWith("gen-"))
          .sorted()
          .reduce((a, b) -> b)
          .orElseThrow();
    }
  }

  private static float[][] rows() {
    Random random = new Random(3L);
    float[][] rows = new float[N][DIM];
    for (float[] row : rows) for (int d = 0; d < DIM; d++) row[d] = (float) random.nextGaussian();
    return rows;
  }
}
