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
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * A persistent HNSW collection that is closed, reopened and appended to holds the same graph as one
 * that was appended to without closing.
 *
 * <p>Runs in {@code shippingScalarTest} (forced scalar provider) so score bits cannot differ for
 * reasons unrelated to construction (#237).
 */
@Tag("scalar-determinism")
class ReopenedAppendParityTest {

  private static final int DIM = 24;

  @TempDir Path dir;

  @ParameterizedTest(name = "M={0} ef={1} seed={2} threads={3} det={4} n={5}+{6}")
  @CsvSource({
    "8, 40, 42, 1, false, 3000, 500",
    "8, 40, 42, 1, true, 3000, 500",
    "8, 40, 42, 4, true, 1500, 300",
    "8, 40, 7, 4, true, 3000, 500",
    "16, 200, 42, 4, true, 3000, 500",
    "16, 200, 42, 1, false, 1000, 3000",
    "12, 60, 3, 2, true, 2000, 2000",
    "4, 20, 42, 1, false, 800, 200",
  })
  void reopenedAppendMatchesAnAppendThatNeverClosed(
      int m, int ef, long seed, int threads, boolean det, int first, int second)
      throws IOException {
    float[][] a = rows(1, first);
    float[][] b = rows(2, second);
    Path reopened = dir.resolve("reopened");
    try (VectorCollection c = builder(reopened, m, ef, seed, threads, det).build()) {
      add(c, a, 0);
    }
    List<String> reopenedAnswers;
    try (VectorCollection c = builder(reopened, m, ef, seed, threads, det).build()) {
      add(c, b, first);
      reopenedAnswers = answers(c);
    }
    Path twin = dir.resolve("twin");
    List<String> twinAnswers;
    try (VectorCollection c = builder(twin, m, ef, seed, threads, det).build()) {
      add(c, a, 0);
      add(c, b, first);
      twinAnswers = answers(c);
    }
    assertThat(Files.readAllBytes(newestGraph(reopened)))
        .as("graph.bin after the append")
        .isEqualTo(Files.readAllBytes(newestGraph(twin)));
    assertThat(reopenedAnswers).isEqualTo(twinAnswers);
  }

  private static VectorCollectionBuilder builder(
      Path root, int m, int ef, long seed, int threads, boolean det) {
    return VectorCollection.builder()
        .dimension(DIM)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.HNSW)
        .hnswM(m)
        .hnswEfConstruction(ef)
        .hnswBuildThreads(threads)
        .hnswSeed(seed)
        .hnswDeterministicParallelBuild(det)
        .autoCommitThreshold(Integer.MAX_VALUE)
        .storagePath(root);
  }

  private static void add(VectorCollection c, float[][] rows, int firstId) {
    for (int i = 0; i < rows.length; i++) {
      c.add(Document.of("d" + (firstId + i), rows[i]));
    }
    c.commit();
  }

  private static List<String> answers(VectorCollection c) {
    List<String> out = new ArrayList<>();
    for (float[] q : rows(999, 200)) {
      StringBuilder line = new StringBuilder();
      for (SearchResult.Hit h :
          c.search(SearchRequest.builder(q, 10).searchListSize(10).build()).hits()) {
        line.append(h.id()).append(':').append(Float.floatToRawIntBits(h.score())).append(',');
      }
      out.add(line.toString());
    }
    return out;
  }

  private static Path newestGraph(Path root) throws IOException {
    try (Stream<Path> files = Files.walk(root)) {
      return files
          .filter(p -> p.getFileName().toString().equals(FileFormat.GRAPH_FILE))
          .filter(p -> p.getParent().getFileName().toString().startsWith("gen-"))
          .sorted()
          .reduce((x, y) -> y)
          .orElseThrow();
    }
  }

  private static float[][] rows(long seed, int n) {
    Random random = new Random(seed);
    float[][] rows = new float[n][DIM];
    for (float[] row : rows) {
      for (int d = 0; d < DIM; d++) {
        row[d] = (float) random.nextGaussian();
      }
    }
    return rows;
  }
}
