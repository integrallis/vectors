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
package com.integrallis.vectors.hnsw;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.SimilarityFunction;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * The deterministic parallel build (#274): the same seed gives the same graph whatever the thread
 * count, for full builds and for appends.
 *
 * <p>Bit-identity tests carry the {@code scalar-determinism} tag and run in the {@code
 * deterministicScalarTest} JVM with {@code -Dvectors.forceScalar=true}: under the default SIMD
 * provider a score for the same pair can change by one ULP within one JVM (#237), on EUCLIDEAN as
 * well as COSINE, and that alone changes the graph. Observed here between the first and second
 * COSINE build at one thread, and by review on EUCLIDEAN repeats.
 */
class DeterministicParallelBuildTest {

  private static final int DIM = 24;
  private static final int N = 3_000;
  private static final int[] THREADS = {1, 2, 3, 8};

  @Tag("scalar-determinism")
  @ParameterizedTest
  @EnumSource(
      value = SimilarityFunction.class,
      names = {"EUCLIDEAN", "COSINE"})
  void sameSeedGivesTheSameGraphAtEveryThreadCount(SimilarityFunction metric) {
    float[][] rows = rows(N, 5L);
    String reference = null;
    for (int threads : THREADS) {
      for (int repeat = 0; repeat < 2; repeat++) {
        String graph = dump(build(rows, metric, threads, 7L).graph());
        if (reference == null) {
          reference = graph;
        }
        assertThat(graph)
            .as("graph at %d threads, repeat %d", threads, repeat)
            .isEqualTo(reference);
      }
    }
  }

  @Test
  void differentSeedsGiveDifferentGraphs() {
    float[][] rows = rows(N, 5L);
    assertThat(dump(build(rows, SimilarityFunction.EUCLIDEAN, 4, 8L).graph()))
        .isNotEqualTo(dump(build(rows, SimilarityFunction.EUCLIDEAN, 4, 7L).graph()));
  }

  @Tag("scalar-determinism")
  @Test
  void appendsAreIndependentOfThreadCount() {
    float[][] rows = rows(N, 5L);
    int half = N / 2;
    String reference = null;
    for (int threads : THREADS) {
      InMemoryVectors first = new InMemoryVectors(Arrays.copyOf(rows, half));
      HnswGraph base =
          ConcurrentHnswGraphBuilder.create(16, 100, first, SimilarityFunction.EUCLIDEAN, 7L)
              .deterministic(true)
              .build(threads);
      HnswGraph appended =
          ConcurrentHnswGraphBuilder.create(
                  16, 100, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, 7L ^ half)
              .deterministic(true)
              .append(base, half, threads, true);
      String graph = dump(appended);
      if (reference == null) {
        reference = graph;
      }
      assertThat(graph).as("appended graph at %d threads", threads).isEqualTo(reference);
    }
  }

  @Test
  void levelsAndEntryPointMatchTheSequentialBuild() {
    float[][] rows = rows(N, 5L);
    HnswGraph batched = build(rows, SimilarityFunction.EUCLIDEAN, 4, 7L).graph();
    HnswGraph sequential =
        HnswIndex.builder(rows, SimilarityFunction.EUCLIDEAN)
            .maxConnections(16)
            .efConstruction(100)
            .seed(7L)
            .build()
            .graph();
    for (int i = 0; i < N; i++) {
      assertThat(batched.nodeLevel(i)).isEqualTo(sequential.nodeLevel(i));
    }
    assertThat(batched.entryNode()).isEqualTo(sequential.entryNode());
    assertThat(batched.maxLevel()).isEqualTo(sequential.maxLevel());
  }

  @Test
  void everyNodeKeepsItsDegreeBoundAndHasNoSelfLoop() {
    HnswGraph g = build(rows(N, 5L), SimilarityFunction.EUCLIDEAN, 8, 7L).graph();
    for (int u = 0; u < g.size(); u++) {
      for (int layer = 0; layer <= g.nodeLevel(u); layer++) {
        NeighborArray na = g.getNeighbors(u, layer);
        int bound = layer == 0 ? g.maxConnections0() : g.maxConnections();
        assertThat(na.size()).isLessThanOrEqualTo(bound);
        for (int k = 0; k < na.size(); k++) {
          assertThat(na.node(k)).isNotEqualTo(u);
        }
      }
    }
  }

  @Test
  void recallIsCloseToTheLockBasedBuilder() {
    // A guard, not the qualification: the frozen protocol in benchmark-results measures recall.
    float[][] rows = rows(N, 5L);
    float[][] queries = rows(100, 99L);
    double batched = recall(build(rows, SimilarityFunction.EUCLIDEAN, 4, 7L), rows, queries);
    double locked =
        recall(
            HnswIndex.builder(rows, SimilarityFunction.EUCLIDEAN)
                .maxConnections(16)
                .efConstruction(100)
                .seed(7L)
                .parallelism(4)
                .build(),
            rows,
            queries);
    assertThat(batched).isGreaterThan(locked - 0.02);
  }

  @Tag("scalar-determinism")
  @Test
  void appendInPlaceOntoAnEmptyGraphTerminatesAndEqualsAFullBuild() {
    // begin = 0 used to make the batch schedule stand still.
    float[][] rows = rows(500, 5L);
    InMemoryVectors vectors = new InMemoryVectors(rows);
    HnswGraph built =
        ConcurrentHnswGraphBuilder.create(16, 100, vectors, SimilarityFunction.EUCLIDEAN, 7L)
            .deterministic(true)
            .build(3);
    HnswGraph appended =
        org.junit.jupiter.api.Assertions.assertTimeoutPreemptively(
            java.time.Duration.ofSeconds(60),
            () ->
                ConcurrentHnswGraphBuilder.create(
                        16, 100, vectors, SimilarityFunction.EUCLIDEAN, 7L)
                    .deterministic(true)
                    .appendInPlace(new HnswGraph(rows.length, 16), 0, 3));
    assertThat(dump(appended)).isEqualTo(dump(built));
  }

  @Tag("scalar-determinism")
  @Test
  void deterministicConstructionIsOffByDefault() {
    float[][] rows = rows(1_000, 5L);
    InMemoryVectors vectors = new InMemoryVectors(rows);
    // HnswIndex.Builder: the default single-threaded build is the sequential builder's graph.
    String index =
        dump(
            HnswIndex.builder(rows, SimilarityFunction.EUCLIDEAN)
                .maxConnections(16)
                .efConstruction(100)
                .seed(7L)
                .build()
                .graph());
    String sequential =
        dump(HnswGraphBuilder.create(16, 100, vectors, SimilarityFunction.EUCLIDEAN, 7L).build());
    assertThat(index).isEqualTo(sequential);
    assertThat(index).isNotEqualTo(dump(build(rows, SimilarityFunction.EUCLIDEAN, 1, 7L).graph()));
    // ConcurrentHnswGraphBuilder: without deterministic(true) it is the lock-based insertion.
    String concurrentDefault =
        dump(
            ConcurrentHnswGraphBuilder.create(16, 100, vectors, SimilarityFunction.EUCLIDEAN, 7L)
                .build(1));
    String concurrentDeterministic =
        dump(
            ConcurrentHnswGraphBuilder.create(16, 100, vectors, SimilarityFunction.EUCLIDEAN, 7L)
                .deterministic(true)
                .build(1));
    assertThat(concurrentDefault).isNotEqualTo(concurrentDeterministic);
  }

  @Tag("scalar-determinism")
  @Test
  void goldenGraphPinsTheReverseEdgeOrder() throws Exception {
    // Any change to how batches, reverse edges or prunes are ordered changes this digest. If a
    // change is intended, re-derive it and say why in the commit.
    HnswGraph g =
        HnswIndex.builder(rows(400, 11L), SimilarityFunction.EUCLIDEAN)
            .maxConnections(8)
            .efConstruction(32)
            .seed(7L)
            .parallelism(3)
            .deterministicParallel(true)
            .build()
            .graph();
    String digest =
        java.util.HexFormat.of()
            .formatHex(
                java.security.MessageDigest.getInstance("SHA-256")
                    .digest(dump(g).getBytes(java.nio.charset.StandardCharsets.UTF_8)));
    assertThat(digest).isEqualTo(GOLDEN_DIGEST);
  }

  /**
   * SHA-256 of {@link #dump} for {@link #goldenGraphPinsTheReverseEdgeOrder}, scalar provider.
   * Re-derived for #224: after each batch, a record whose last path from the entry was pruned gets
   * an edge back, and a promoted entry gains an edge to the previous one when it lacks one.
   */
  private static final String GOLDEN_DIGEST =
      "6cd4b31f0c654ec5c408bc4027b22f50a1d069e877ef68e42f865e4dad5d6883";

  @Test
  void entryPointIsTheFirstNodeOfTheGreatestLevel() {
    float[][] rows = rows(N, 5L);
    HnswGraph g = build(rows, SimilarityFunction.EUCLIDEAN, 4, 7L).graph();
    assertThat(g.entryNode()).isEqualTo(firstOfMaxLevel(g, 0, g.size()));
    assertThat(g.maxLevel()).isEqualTo(g.nodeLevel(g.entryNode()));

    // Appends promote the first strictly taller appended node, and only if one is taller.
    int half = N / 2;
    HnswGraph base =
        ConcurrentHnswGraphBuilder.create(
                16,
                100,
                new InMemoryVectors(Arrays.copyOf(rows, half)),
                SimilarityFunction.EUCLIDEAN,
                7L)
            .deterministic(true)
            .build(4);
    int baseEntry = base.entryNode();
    int baseLevel = base.maxLevel();
    HnswGraph appended =
        ConcurrentHnswGraphBuilder.create(
                16, 100, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, 99L)
            .deterministic(true)
            .append(base, half, 4, true);
    int tallestNew = firstOfMaxLevel(appended, half, N);
    int expected = appended.nodeLevel(tallestNew) > baseLevel ? tallestNew : baseEntry;
    assertThat(appended.entryNode()).isEqualTo(expected);
  }

  private static int firstOfMaxLevel(HnswGraph g, int from, int to) {
    int best = from;
    for (int u = from; u < to; u++) if (g.nodeLevel(u) > g.nodeLevel(best)) best = u;
    return best;
  }

  private static HnswIndex build(
      float[][] rows, SimilarityFunction metric, int threads, long seed) {
    return HnswIndex.builder(rows, metric)
        .maxConnections(16)
        .efConstruction(100)
        .seed(seed)
        .parallelism(threads)
        .deterministicParallel(true)
        .build();
  }

  /** Levels, entry point, and every layer's adjacency in stored order, with score bits. */
  private static String dump(HnswGraph g) {
    StringBuilder sb = new StringBuilder();
    sb.append(g.entryNode()).append('/').append(g.maxLevel()).append('\n');
    for (int u = 0; u < g.size(); u++) {
      sb.append(u).append('@').append(g.nodeLevel(u)).append(':');
      for (int layer = 0; layer <= g.nodeLevel(u); layer++) {
        NeighborArray na = g.getNeighbors(u, layer);
        sb.append('[');
        for (int k = 0; k < na.size(); k++) {
          sb.append(na.node(k))
              .append('=')
              .append(Float.floatToRawIntBits(na.score(k)))
              .append(',');
        }
        sb.append(']');
      }
      sb.append('\n');
    }
    return sb.toString();
  }

  private static double recall(HnswIndex index, float[][] rows, float[][] queries) {
    int hits = 0;
    for (float[] q : queries) {
      Integer[] order = new Integer[rows.length];
      float[] s = new float[rows.length];
      for (int i = 0; i < rows.length; i++) {
        order[i] = i;
        s[i] = SimilarityFunction.EUCLIDEAN.compare(q, rows[i]);
      }
      Arrays.sort(order, Comparator.comparingDouble((Integer i) -> -s[i]));
      Set<Integer> exact = new HashSet<>(List.of(Arrays.copyOf(order, 10)));
      for (int id : index.search(q, 10, 40).nodeIds()) {
        if (exact.contains(id)) hits++;
      }
    }
    return hits / (10.0 * queries.length);
  }

  private static float[][] rows(int n, long seed) {
    Random random = new Random(seed);
    float[][] rows = new float[n][DIM];
    for (float[] row : rows) for (int d = 0; d < DIM; d++) row[d] = (float) random.nextGaussian();
    return rows;
  }
}
