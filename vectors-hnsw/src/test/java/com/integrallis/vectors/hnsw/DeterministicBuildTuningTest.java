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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.core.SimilarityFunction;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Tuning knobs of the deterministic parallel build (#277): the batch cap fraction and intra-batch
 * neighbour candidates. Both are package-private, for the qualification probe, until a frozen
 * protocol decides whether either becomes a default or a public option.
 *
 * <p>Bit-identity tests carry the {@code scalar-determinism} tag (see {@link
 * DeterministicParallelBuildTest}).
 */
class DeterministicBuildTuningTest {

  private static final int DIM = 24;
  private static final int N = 3_000;
  private static final int[] THREADS = {1, 2, 3, 8};
  private static final double SMALL_CAP = 0.005;
  private static final int INTRA = 8;

  @Tag("scalar-determinism")
  @Test
  void everyTuningIsIndependentOfThreadCount() {
    float[][] rows = rows(N, 5L);
    double[][] settings = {{SMALL_CAP, 0}, {ConcurrentHnswGraphBuilder.BATCH_CAP_FRACTION, INTRA}};
    for (double[] s : settings) {
      String reference = null;
      for (int threads : THREADS) {
        for (int repeat = 0; repeat < 2; repeat++) {
          String graph = dump(build(rows, threads, s[0], (int) s[1]));
          if (reference == null) reference = graph;
          assertThat(graph)
              .as("cap %s, intra %s, %d threads, repeat %d", s[0], s[1], threads, repeat)
              .isEqualTo(reference);
        }
      }
    }
  }

  @Tag("scalar-determinism")
  @Test
  void appendsWithIntraBatchCandidatesAreIndependentOfThreadCount() {
    float[][] rows = rows(N, 5L);
    int half = N / 2;
    String reference = null;
    for (int threads : THREADS) {
      HnswGraph base =
          builder(new InMemoryVectors(Arrays.copyOf(rows, half)), 7L, SMALL_CAP, INTRA)
              .build(threads);
      String graph =
          dump(
              builder(new InMemoryVectors(rows), 7L ^ half, SMALL_CAP, INTRA)
                  .append(base, half, threads, true));
      if (reference == null) reference = graph;
      assertThat(graph).as("appended graph at %d threads", threads).isEqualTo(reference);
    }
  }

  @Tag("scalar-determinism")
  @Test
  void explicitDefaultsGiveTheUntunedGraph() {
    float[][] rows = rows(1_000, 5L);
    String untuned =
        dump(
            ConcurrentHnswGraphBuilder.create(
                    16, 100, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, 7L)
                .deterministic(true)
                .build(3));
    assertThat(dump(build(rows, 3, ConcurrentHnswGraphBuilder.BATCH_CAP_FRACTION, 0)))
        .isEqualTo(untuned);
  }

  @Test
  void aSmallerCapChangesTheGraph() {
    float[][] rows = rows(N, 5L);
    assertThat(dump(build(rows, 4, SMALL_CAP, 0)))
        .isNotEqualTo(dump(build(rows, 4, ConcurrentHnswGraphBuilder.BATCH_CAP_FRACTION, 0)));
  }

  @Test
  void withoutIntraBatchCandidatesNoNodeSelectsABatchMate() {
    float[][] rows = rows(N, 5L);
    HnswGraph g = build(rows, 4, ConcurrentHnswGraphBuilder.BATCH_CAP_FRACTION, 0);
    assertThat(batchMateForwardEdges(g, ConcurrentHnswGraphBuilder.BATCH_CAP_FRACTION)).isZero();
  }

  @Test
  void intraBatchCandidatesLetNodesSelectBatchMates() {
    float[][] rows = rows(N, 5L);
    HnswGraph g = build(rows, 4, ConcurrentHnswGraphBuilder.BATCH_CAP_FRACTION, INTRA);
    // Forward edges of the last (largest) batches: a node links to a later batch mate only through
    // a batch-mate candidate, never through insertion order or repair.
    assertThat(batchMateForwardEdges(g, ConcurrentHnswGraphBuilder.BATCH_CAP_FRACTION))
        .isGreaterThan(N / 10);
  }

  @Test
  void intraBatchCandidatesKeepDegreeBoundsAndNoSelfLoops() {
    HnswGraph g = build(rows(N, 5L), 8, SMALL_CAP, INTRA);
    for (int u = 0; u < g.size(); u++) {
      for (int layer = 0; layer <= g.nodeLevel(u); layer++) {
        NeighborArray na = g.getNeighbors(u, layer);
        int bound = layer == 0 ? g.maxConnections0() : g.maxConnections();
        assertThat(na.size()).isLessThanOrEqualTo(bound);
        for (int k = 0; k < na.size(); k++) assertThat(na.node(k)).isNotEqualTo(u);
      }
    }
  }

  @Test
  void invalidTuningIsRejected() {
    ConcurrentHnswGraphBuilder b =
        ConcurrentHnswGraphBuilder.create(
            16, 100, new InMemoryVectors(rows(10, 1L)), SimilarityFunction.EUCLIDEAN, 7L);
    for (double bad : new double[] {0.0, -0.1, 1.5, Double.NaN, Double.POSITIVE_INFINITY}) {
      assertThatThrownBy(() -> b.batchCapFraction(bad))
          .as("fraction %s", bad)
          .isInstanceOf(IllegalArgumentException.class);
    }
    assertThatThrownBy(() -> b.intraBatchCandidates(-1))
        .isInstanceOf(IllegalArgumentException.class);
  }

  /**
   * Layer-0 edges {@code u -> v} with {@code u < v} in the same batch. Reverse edges, the tree
   * repair and attachment only ever point a node at one inserted before its batch or adopted before
   * it in ordinal order, so a node pointing at a LATER batch mate can only come from a selected
   * batch-mate candidate.
   */
  private static int batchMateForwardEdges(HnswGraph g, double fraction) {
    int n = g.size();
    int[] batchOf = new int[n];
    int theta = (int) Math.max(1L, (long) Math.floor(fraction * n));
    int begin = 1;
    int batch = 1;
    while (begin < n) {
      int end = (int) Math.min(n, (long) begin + Math.min(begin, theta));
      for (int u = begin; u < end; u++) batchOf[u] = batch;
      begin = end;
      batch++;
    }
    int count = 0;
    for (int u = 1; u < n; u++) {
      NeighborArray na = g.getNeighbors(u, 0);
      for (int k = 0; k < na.size(); k++) {
        int v = na.node(k);
        if (v > u && batchOf[v] == batchOf[u]) count++;
      }
    }
    return count;
  }

  private static ConcurrentHnswGraphBuilder builder(
      InMemoryVectors vectors, long seed, double fraction, int intra) {
    return ConcurrentHnswGraphBuilder.create(16, 100, vectors, SimilarityFunction.EUCLIDEAN, seed)
        .deterministic(true)
        .batchCapFraction(fraction)
        .intraBatchCandidates(intra);
  }

  private static HnswGraph build(float[][] rows, int threads, double fraction, int intra) {
    return builder(new InMemoryVectors(rows), 7L, fraction, intra).build(threads);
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

  private static float[][] rows(int n, long seed) {
    Random random = new Random(seed);
    float[][] rows = new float[n][DIM];
    for (float[] row : rows) for (int d = 0; d < DIM; d++) row[d] = (float) random.nextGaussian();
    return rows;
  }
}
