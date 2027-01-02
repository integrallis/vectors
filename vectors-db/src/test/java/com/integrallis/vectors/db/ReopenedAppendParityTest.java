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
import java.util.function.Consumer;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A persistent HNSW collection that is closed, reopened and appended to holds the same graph as one
 * that was appended to without closing (#294): the reachability tree is persisted beside {@code
 * graph.bin}, so the reopened append starts from the tree the never-closed one carries.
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
    "6, 30, 11, 1, false, 500, 1",
    "6, 30, 11, 1, false, 500, 32",
    "8, 40, 5, 2, true, 2500, 1024",
    "24, 100, 9, 1, false, 1200, 600",
    "16, 40, 42, 1, false, 2000, 1",
    "16, 40, 42, 1, false, 2000, 32",
  })
  void reopenedAppendMatchesAnAppendThatNeverClosed(
      int m, int ef, long seed, int threads, boolean det, int first, int second)
      throws IOException {
    float[][] a = rows(1, first);
    float[][] b = rows(2, second);
    Params p = new Params(m, ef, seed, threads, det);
    Path reopened = dir.resolve("reopened");
    try (VectorCollection c = p.builder(reopened).build()) {
      add(c, a, 0);
    }
    List<String> reopenedAnswers;
    try (VectorCollection c = p.builder(reopened).build()) {
      add(c, b, first);
      reopenedAnswers = answers(c);
    }
    Path twin = dir.resolve("twin");
    List<String> twinAnswers;
    try (VectorCollection c = p.builder(twin).build()) {
      add(c, a, 0);
      add(c, b, first);
      twinAnswers = answers(c);
    }
    assertSameGraph(reopened, twin);
    assertThat(reopenedAnswers).isEqualTo(twinAnswers);
  }

  /**
   * Tie-heavy data: identical vectors score every pair the same, and a few tight clusters make many
   * near-ties, so the order of equal scores in a neighbour list decides the next prune (#301).
   */
  @ParameterizedTest(name = "{0} M={1} ef={2} n={3}+{4}")
  @CsvSource({
    "tied, 8, 40, 600, 50",
    "tied, 16, 40, 1000, 1",
    "clustered, 8, 40, 2000, 300",
    "clustered, 16, 40, 2000, 32",
    "clustered, 16, 200, 1500, 1",
    "duplicated, 8, 40, 1500, 300",
  })
  void tieHeavyReopenedAppendMatchesOneThatNeverClosed(
      String data, int m, int ef, int first, int second) throws IOException {
    float[][] a = tieHeavy(data, 1, first);
    float[][] b = tieHeavy(data, 2, second);
    Params p = new Params(m, ef, 42, 1, false);
    Path reopened = dir.resolve("reopened");
    try (VectorCollection c = p.builder(reopened).build()) {
      add(c, a, 0);
    }
    List<String> reopenedAnswers;
    try (VectorCollection c = p.builder(reopened).build()) {
      add(c, b, first);
      reopenedAnswers = answers(c);
    }
    Path twin = dir.resolve("twin");
    List<String> twinAnswers;
    try (VectorCollection c = p.builder(twin).build()) {
      add(c, a, 0);
      add(c, b, first);
      twinAnswers = answers(c);
    }
    assertSameGraph(reopened, twin);
    assertThat(reopenedAnswers).isEqualTo(twinAnswers);
  }

  /**
   * tied: one vector repeated; clustered: 8 tight clusters; duplicated: every row appears twice.
   */
  private static float[][] tieHeavy(String kind, long seed, int n) {
    Random random = new Random(seed);
    float[][] out = new float[n][DIM];
    switch (kind) {
      case "tied" -> {
        float[] row = new float[DIM];
        Random fixed = new Random(7);
        for (int d = 0; d < DIM; d++) row[d] = (float) fixed.nextGaussian();
        for (int i = 0; i < n; i++) out[i] = row.clone();
      }
      case "clustered" -> {
        Random fixed = new Random(7);
        float[][] centers = new float[8][DIM];
        for (float[] c : centers) for (int d = 0; d < DIM; d++) c[d] = (float) fixed.nextGaussian();
        for (int i = 0; i < n; i++) {
          float[] c = centers[random.nextInt(8)];
          for (int d = 0; d < DIM; d++) out[i][d] = c[d] + (float) (random.nextGaussian() * 0.001);
        }
      }
      case "duplicated" -> {
        float[][] half = rows(seed, (n + 1) / 2);
        for (int i = 0; i < n; i++) out[i] = half[i / 2].clone();
      }
      default -> throw new IllegalArgumentException(kind);
    }
    return out;
  }

  /**
   * Several commits on each side of the reopen: the never-closed arm extends its own graph in place
   * once its headroom allows, the reopened arm copies the graph it read back and then extends that
   * copy in place.
   */
  @ParameterizedTest(name = "reopen after commit {0}")
  @ValueSource(ints = {1, 2, 3})
  void reopenInTheMiddleOfAnIngestMatchesOneThatNeverClosed(int reopenAfter) throws IOException {
    Params p = new Params(8, 40, 42, 1, false);
    int[] sizes = {600, 1, 32, 400, 1024};
    Path reopened = dir.resolve("reopened");
    VectorCollection c = p.builder(reopened).build();
    int next = 0;
    for (int i = 0; i < sizes.length; i++) {
      add(c, rows(10 + i, sizes[i]), next);
      next += sizes[i];
      if (i + 1 == reopenAfter) {
        c.close();
        c = p.builder(reopened).build();
      }
    }
    List<String> reopenedAnswers = answers(c);
    c.close();
    Path twin = dir.resolve("twin");
    List<String> twinAnswers;
    try (VectorCollection t = p.builder(twin).build()) {
      next = 0;
      for (int i = 0; i < sizes.length; i++) {
        add(t, rows(10 + i, sizes[i]), next);
        next += sizes[i];
      }
      twinAnswers = answers(t);
    }
    assertSameGraph(reopened, twin);
    assertThat(reopenedAnswers).isEqualTo(twinAnswers);
  }

  /** Compaction's merged graph, and a deletion-only commit that reuses graph.bin, reopen alike. */
  @ParameterizedTest(name = "{0}")
  @ValueSource(strings = {"compact", "delete-only"})
  void reopenAfterCompactionOrDeletionMatchesOneThatNeverClosed(String step) throws IOException {
    Params p = new Params(8, 40, 42, 1, false);
    Consumer<VectorCollection> mutate =
        c -> {
          for (int i = 0; i < 300; i += 3) {
            c.delete("d" + i);
          }
          c.commit();
          if (step.equals("compact")) {
            c.compact();
          }
        };
    Path reopened = dir.resolve("reopened");
    try (VectorCollection c = p.builder(reopened).build()) {
      add(c, rows(1, 2000), 0);
      mutate.accept(c);
    }
    List<String> reopenedAnswers;
    try (VectorCollection c = p.builder(reopened).build()) {
      add(c, rows(2, 500), 2000);
      reopenedAnswers = answers(c);
    }
    Path twin = dir.resolve("twin");
    List<String> twinAnswers;
    try (VectorCollection c = p.builder(twin).build()) {
      add(c, rows(1, 2000), 0);
      mutate.accept(c);
      add(c, rows(2, 500), 2000);
      twinAnswers = answers(c);
    }
    assertSameGraph(reopened, twin);
    assertThat(reopenedAnswers).isEqualTo(twinAnswers);
  }

  /** Every HNSW generation a commit, deletion or compaction publishes carries the tree file. */
  @Test
  void everyCommitWritesTheTreeBesideTheGraph() throws IOException {
    Params p = new Params(8, 40, 42, 1, false);
    Path root = dir.resolve("c");
    try (VectorCollection c = p.builder(root).build()) {
      add(c, rows(1, 300), 0);
      add(c, rows(2, 10), 300);
      c.delete("d1");
      c.commit();
      c.compact();
    }
    try (Stream<Path> gens = Files.list(root)) {
      List<Path> dirs =
          gens.filter(g -> g.getFileName().toString().startsWith("gen-"))
              .filter(g -> Files.exists(g.resolve(FileFormat.GRAPH_FILE)))
              .toList();
      assertThat(dirs).isNotEmpty();
      for (Path g : dirs) {
        assertThat(g.resolve(FileFormat.GRAPH_TREE_FILE)).exists();
      }
    }
  }

  /**
   * A generation written before the tree was persisted has no tree file: it opens, its append
   * derives the tree as before, and that append's generation carries the file from then on.
   */
  @Test
  void aGenerationWithoutTheTreeFileOpensAndTheNextCommitWritesIt() throws IOException {
    Params p = new Params(8, 40, 42, 1, false);
    Path root = dir.resolve("c");
    try (VectorCollection c = p.builder(root).build()) {
      add(c, rows(1, 1000), 0);
    }
    Path newest = newestGraph(root).getParent();
    Files.delete(newest.resolve(FileFormat.GRAPH_TREE_FILE));
    try (VectorCollection c = p.builder(root).build()) {
      assertThat(c.size()).isEqualTo(1000);
      add(c, rows(2, 100), 1000);
      assertThat(c.size()).isEqualTo(1100);
    }
    assertThat(newestGraph(root).resolveSibling(FileFormat.GRAPH_TREE_FILE)).exists();
  }

  /**
   * A tree file that cannot be trusted is ignored: the collection opens, the append derives the
   * tree exactly as for a generation without the file, and the result equals that of a reopen with
   * the file deleted.
   */
  @ParameterizedTest(name = "{0}")
  @ValueSource(
      strings = {
        "flip-parent",
        "flip-crc",
        "truncate",
        "bad-magic",
        "bad-version",
        "other-graph",
        "self-consistent-wrong-parent",
        "resealed-other-graph-crc",
        "empty"
      })
  void anUntrustworthyTreeFileIsIgnoredAndTheTreeDerived(String damage) throws IOException {
    Params p = new Params(8, 40, 42, 1, false);
    Path damaged = dir.resolve("damaged");
    Path missing = dir.resolve("missing");
    for (Path root : List.of(damaged, missing)) {
      try (VectorCollection c = p.builder(root).build()) {
        add(c, rows(1, 1500), 0);
      }
    }
    Path treeFile = newestGraph(damaged).resolveSibling(FileFormat.GRAPH_TREE_FILE);
    byte[] bytes = Files.readAllBytes(treeFile);
    Files.write(treeFile, TreeDamage.apply(damage, bytes, dir.resolve("other")));
    Files.delete(newestGraph(missing).resolveSibling(FileFormat.GRAPH_TREE_FILE));
    for (Path root : List.of(damaged, missing)) {
      try (VectorCollection c = p.builder(root).build()) {
        assertThat(c.size()).isEqualTo(1500);
        add(c, rows(2, 300), 1500);
      }
    }
    assertSameGraph(damaged, missing);
  }

  /** Byte edits for the corruption cases; the sizes follow the proposed layout. */
  static final class TreeDamage {
    static byte[] apply(String damage, byte[] bytes, Path scratch) throws IOException {
      byte[] out = bytes.clone();
      switch (damage) {
        case "flip-parent" -> out[48] ^= 0x01;
        case "flip-crc" -> out[out.length - 1] ^= 0x01;
        case "truncate" -> out = java.util.Arrays.copyOf(out, out.length - 7);
        case "bad-magic" -> out[0] ^= 0x01;
        case "bad-version" -> out[4] = 99;
        case "empty" -> out = new byte[0];
        case "other-graph" -> {
          // A valid tree file, but for a different graph.bin.
          Params p = new Params(8, 40, 43, 1, false);
          try (VectorCollection c = p.builder(scratch).build()) {
            add(c, rows(1, 1500), 0);
          }
          out = Files.readAllBytes(newestGraph(scratch).resolveSibling(FileFormat.GRAPH_TREE_FILE));
        }
        case "self-consistent-wrong-parent" -> {
          // Point one record's parent at a node with no edge to it, then re-seal the self-CRC, so
          // only the structural check can notice.
          java.nio.ByteBuffer buf =
              java.nio.ByteBuffer.wrap(out).order(java.nio.ByteOrder.LITTLE_ENDIAN);
          int headerLength = buf.getInt(8);
          int n = buf.getInt(16);
          int root = buf.getInt(20);
          int victim = root == n - 1 ? n - 2 : n - 1;
          buf.putInt(headerLength + 4 * victim, victim);
          java.util.zip.CRC32 crc = new java.util.zip.CRC32();
          crc.update(out, 0, out.length - 4);
          buf.putInt(out.length - 4, (int) crc.getValue());
        }
        case "resealed-other-graph-crc" -> {
          // A structurally valid tree for this very graph that claims another graph.bin CRC, so
          // only the anchor can refuse it.
          java.nio.ByteBuffer buf =
              java.nio.ByteBuffer.wrap(out).order(java.nio.ByteOrder.LITTLE_ENDIAN);
          buf.putLong(32, buf.getLong(32) ^ 0x1L);
          java.util.zip.CRC32 crc = new java.util.zip.CRC32();
          crc.update(out, 0, out.length - 4);
          buf.putInt(out.length - 4, (int) crc.getValue());
        }
        default -> throw new IllegalArgumentException(damage);
      }
      return out;
    }
  }

  record Params(int m, int ef, long seed, int threads, boolean det) {
    VectorCollectionBuilder builder(Path root) {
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
  }

  private static void assertSameGraph(Path a, Path b) throws IOException {
    assertThat(Files.readAllBytes(newestGraph(a)))
        .as("graph.bin after the append")
        .isEqualTo(Files.readAllBytes(newestGraph(b)));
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
