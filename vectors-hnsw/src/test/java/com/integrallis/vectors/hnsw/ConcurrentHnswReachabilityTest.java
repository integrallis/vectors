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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** A neighbor list is not proof that search can reach a node (#224). */
class ConcurrentHnswReachabilityTest {
  @ParameterizedTest
  @CsvSource({"build,1", "build,4", "append,1", "append,4", "in-place,1", "in-place,4"})
  void everyRecordRemainsReachableWhenPruningTiedNeighbors(String mode, int workers) {
    float[][] rows = new float[128][8];
    for (float[] row : rows) row[0] = 1;
    HnswGraph graph;
    if (mode.equals("build")) {
      graph = builder(rows).build(workers);
    } else {
      HnswGraph old = builder(Arrays.copyOf(rows, 64)).build(workers);
      if (mode.equals("append")) {
        graph = builder(rows).append(old, 64, workers, true);
      } else {
        graph = copyWithCapacity(old, rows.length);
        assertThat(builder(rows).appendInPlace(graph, 64, workers)).isSameAs(graph);
      }
      for (int i = 0; i < old.size(); i++) {
        assertThat(graph.nodeLevel(i)).isEqualTo(old.nodeLevel(i));
      }
    }
    assertReachable(graph);
  }

  private static ConcurrentHnswGraphBuilder builder(float[][] rows) {
    return ConcurrentHnswGraphBuilder.create(
        4, 32, new InMemoryVectors(rows), SimilarityFunction.COSINE, 7);
  }

  private static HnswGraph copyWithCapacity(HnswGraph source, int capacity) {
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
