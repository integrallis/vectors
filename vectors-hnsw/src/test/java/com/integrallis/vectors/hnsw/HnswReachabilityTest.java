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
import java.util.BitSet;
import java.util.SplittableRandom;
import org.junit.jupiter.api.RepeatedTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Every record must stay reachable from the entry point by a directed layer-0 traversal (#224). A
 * neighbour list or a nonzero in-degree is not proof of that: diversity pruning can remove every
 * path to a record, including a record that was carried over from an earlier graph.
 *
 * <p>The 128-identical-vector fixture (dimension 8, M=4, efConstruction=32, seed 7) makes pruning
 * under ties deterministic enough to fail on the baseline at one worker, so it is the primary
 * regression. Only public API is used, so the same tests run unchanged against the baseline.
 */
class HnswReachabilityTest {

  private static final SimilarityFunction TIED_METRIC = SimilarityFunction.COSINE;

  @ParameterizedTest(name = "{0}, {1} worker(s), deterministic={2}")
  @CsvSource({
    "build,1,false",
    "build,4,false",
    "append,1,false",
    "append,4,false",
    "in-place,1,false",
    "in-place,4,false",
    "build,1,true",
    "build,4,true",
    "append,1,true",
    "append,4,true",
    "in-place,1,true",
    "in-place,4,true"
  })
  void everyRecordRemainsReachableWhenPruningTiedNeighbors(
      String mode, int workers, boolean deterministic) {
    float[][] rows = tiedRows(128);
    HnswGraph graph;
    if (mode.equals("build")) {
      graph = tiedBuilder(rows, deterministic).build(workers);
    } else {
      HnswGraph old = tiedBuilder(Arrays.copyOf(rows, 64), deterministic).build(workers);
      if (mode.equals("append")) {
        graph = tiedBuilder(rows, deterministic).append(old, 64, workers, true);
      } else {
        graph = copyWithCapacity(old, rows.length);
        assertThat(tiedBuilder(rows, deterministic).appendInPlace(graph, 64, workers))
            .isSameAs(graph);
      }
      for (int i = 0; i < old.size(); i++) {
        assertThat(graph.nodeLevel(i)).isEqualTo(old.nodeLevel(i));
      }
    }
    assertReachable(graph);
  }

  /** The single-threaded builder {@link HnswIndex} uses at parallelism 1 prunes the same way. */
  @Test
  void sequentialBuilderKeepsEveryTiedRecordReachable() {
    HnswGraph graph =
        HnswGraphBuilder.create(4, 32, new InMemoryVectors(tiedRows(128)), TIED_METRIC, 7).build();
    assertReachable(graph);
  }

  /**
   * An appended node taller than the carried entry becomes the entry point. Search then starts
   * there, so everything carried must be reachable from the new entry, not only from the old one.
   */
  @ParameterizedTest(name = "deterministic={0}")
  @CsvSource({"false", "true"})
  void promotedEntryPointReachesTheCarriedGraph(boolean deterministic) {
    float[][] rows = tiedRows(129);
    var graph = new HnswGraph(rows.length, 4);
    graph.initNode(0, 0);
    graph.setEntryNode(0, 0);
    tiedBuilder(rows, deterministic).appendInPlace(graph, 1, 4);
    assertThat(graph.entryNode()).as("an appended node was promoted").isNotZero();
    assertReachable(graph);
  }

  /**
   * A graph read back from storage, or built by an earlier release, may already hold unreachable
   * records. Appending to it must leave every record reachable, carried ones included: checking
   * only the appended nodes is not enough.
   */
  @ParameterizedTest(name = "{0}")
  @CsvSource({"append", "in-place"})
  void appendingToALoadedDisconnectedGraphReconnectsCarriedRecords(String mode) {
    float[][] rows = spreadRows(9, 11L);
    // 0 <-> 1 is the entry component; 2 -> 3 -> 4 -> 2 is a disconnected cycle whose members all
    // have incoming edges, so a zero-indegree check would not find it; 5 has no incoming edge.
    int[][] carried = {{1}, {0}, {3}, {4}, {2}, {0}};
    HnswGraph loaded = loadedGraph(carried, rows.length, 2);
    assertThat(HnswGraphDiagnostics.inspect(loaded).unreachableFromEntry()).isEqualTo(4);

    var builder =
        ConcurrentHnswGraphBuilder.create(
            2, 16, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, 3);
    HnswGraph result =
        mode.equals("append")
            ? builder.append(loaded, carried.length, 2)
            : builder.appendInPlace(loaded, carried.length, 2);
    assertReachable(result);
  }

  /** The original #224 symptom: distinct vectors, concurrent appends at four workers. */
  @RepeatedTest(5)
  void concurrentAppendOfDistinctVectorsLeavesNoUnreachableRecord() {
    float[][] rows = unitRows(1_500, 64, 7L);
    var old =
        ConcurrentHnswGraphBuilder.create(
                16, 100, new InMemoryVectors(Arrays.copyOf(rows, 500)), TIED_METRIC, 7)
            .build(4);
    HnswGraph appended =
        ConcurrentHnswGraphBuilder.create(16, 100, new InMemoryVectors(rows), TIED_METRIC, 7)
            .append(old, 500, 4);
    assertReachable(appended);
  }

  // ---------------------------------------------------------------------------

  private static ConcurrentHnswGraphBuilder tiedBuilder(float[][] rows, boolean deterministic) {
    return ConcurrentHnswGraphBuilder.create(4, 32, new InMemoryVectors(rows), TIED_METRIC, 7)
        .deterministic(deterministic);
  }

  static float[][] tiedRows(int count) {
    float[][] rows = new float[count][8];
    for (float[] row : rows) row[0] = 1;
    return rows;
  }

  private static float[][] spreadRows(int count, long seed) {
    var random = new SplittableRandom(seed);
    float[][] rows = new float[count][4];
    for (float[] row : rows)
      for (int d = 0; d < row.length; d++) row[d] = (float) random.nextDouble();
    return rows;
  }

  static float[][] unitRows(int count, int dimension, long seed) {
    var random = new SplittableRandom(seed);
    float[][] rows = new float[count][dimension];
    for (float[] row : rows) {
      double norm = 0;
      for (int d = 0; d < dimension; d++) {
        row[d] = (float) random.nextGaussian();
        norm += row[d] * row[d];
      }
      float inverse = (float) (1 / Math.sqrt(norm));
      for (int d = 0; d < dimension; d++) row[d] *= inverse;
    }
    return rows;
  }

  /** A level-0 graph with fabricated scores, as a storage decode produces (ids only). */
  private static HnswGraph loadedGraph(int[][] neighbors, int capacity, int maxConnections) {
    var graph = new HnswGraph(capacity, maxConnections);
    for (int i = 0; i < neighbors.length; i++) graph.initNode(i, 0);
    for (int i = 0; i < neighbors.length; i++) {
      for (int j = 0; j < neighbors[i].length; j++) {
        graph.getNeighbors(i, 0).insert(neighbors[i][j], 1.0f / (j + 1));
      }
    }
    graph.setEntryNode(0, 0);
    return graph;
  }

  static HnswGraph copyWithCapacity(HnswGraph source, int capacity) {
    var copy = new HnswGraph(capacity, source.maxConnections());
    for (int i = 0; i < source.size(); i++) {
      copy.initNode(i, source.nodeLevel(i));
      for (int level = 0; level <= source.nodeLevel(i); level++) {
        copy.getNeighbors(i, level).copyFrom(source.getNeighbors(i, level));
      }
    }
    copy.setEntryNode(source.entryNode(), source.maxLevel());
    return copy;
  }

  /** Directed layer-0 traversal from the entry reaches every record; lists are well formed. */
  static void assertReachable(HnswGraph graph) {
    var visited = new BitSet(graph.size());
    int[] queue = new int[graph.size()];
    int head = 0;
    int tail = 1;
    queue[0] = graph.entryNode();
    visited.set(queue[0]);
    while (head < tail) {
      int from = queue[head++];
      NeighborArray neighbors = graph.getNeighbors(from, 0);
      assertThat(neighbors.size()).isLessThanOrEqualTo(graph.maxConnections0());
      var distinct = new BitSet(graph.size());
      for (int i = 0; i < neighbors.size(); i++) {
        int to = neighbors.node(i);
        assertThat(to).isBetween(0, graph.size() - 1).isNotEqualTo(from);
        assertThat(distinct.get(to)).as("duplicate edge %d -> %d", from, to).isFalse();
        distinct.set(to);
        if (!visited.get(to)) {
          visited.set(to);
          queue[tail++] = to;
        }
      }
    }
    assertThat(visited.cardinality())
        .as("records reachable by directed layer-0 traversal from entry %d", graph.entryNode())
        .isEqualTo(graph.size());
  }
}
