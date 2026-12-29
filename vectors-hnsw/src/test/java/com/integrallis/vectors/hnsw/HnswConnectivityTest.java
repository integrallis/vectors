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
import org.junit.jupiter.api.Test;

class HnswConnectivityTest {
  private static final SimilarityFunction METRIC = SimilarityFunction.EUCLIDEAN;

  @Test
  void connectedGraphIsUnchangedAndNeedsNoVectorReads() {
    HnswGraph graph = graph(new int[][] {{1, 2}, {0, 2}, {1}});
    float[][] scores = snapshotScores(graph);
    int[][] edges = snapshotEdges(graph);
    assertThat(HnswConnectivity.repair(graph, null, METRIC)).isZero();
    assertThat(snapshotEdges(graph)).isDeepEqualTo(edges);
    assertThat(snapshotScores(graph)).isDeepEqualTo(scores);
  }

  @Test
  void joinsADisconnectedCycleEvenThoughEveryNodeHasIncomingEdges() {
    HnswGraph graph = graph(new int[][] {{1}, {0}, {3}, {2}});
    assertThat(HnswConnectivity.repair(graph, rows(4), METRIC)).isEqualTo(1);
    ConcurrentHnswReachabilityTest.assertReachable(graph);
    assertThat(HnswConnectivity.repair(graph, null, METRIC)).isZero();
  }

  @Test
  void fullListsNeverEvictTheOnlyPathToAnAlreadyReachableNode() {
    HnswGraph graph = graph(new int[][] {{1, 2}, {0, 2}, {0, 1}, {0}, {3}});
    assertThat(HnswConnectivity.repair(graph, rows(5), METRIC)).isEqualTo(2);
    ConcurrentHnswReachabilityTest.assertReachable(graph);
    assertThat(graph.getNeighbors(0, 0).contains(1)).isTrue();
    assertThat(graph.getNeighbors(0, 0).contains(2)).isTrue();
  }

  @Test
  void borrowedVectorBuffersDoNotTurnBridgeScoresIntoSelfSimilarity() {
    HnswGraph graph = graph(new int[][] {{1}, {0}, {3}, {2}});
    RandomAccessVectors stable = rows(4);
    var borrowed =
        new RandomAccessVectors() {
          final float[] scratch = new float[2];

          public int size() {
            return 4;
          }

          public int dimension() {
            return 2;
          }

          public boolean sharesReturnBuffer() {
            return true;
          }

          public float[] getVector(int node) {
            System.arraycopy(stable.getVector(node), 0, scratch, 0, 2);
            return scratch;
          }
        };
    assertThat(HnswConnectivity.repair(graph, borrowed, METRIC)).isEqualTo(1);
    ConcurrentHnswReachabilityTest.assertReachable(graph);
    NeighborArray bridge = graph.getNeighbors(0, 0);
    for (int i = 0; i < bridge.size(); i++) {
      if (bridge.node(i) == 2) {
        assertThat(bridge.score(i))
            .isEqualTo(METRIC.compare(stable.getVector(0), stable.getVector(2)));
      }
    }
    assertThat(bridge.contains(2)).isTrue();
  }

  @Test
  void emptyAndSingletonGraphsNeedNoRepair() {
    var graph = new HnswGraph(1, 1);
    assertThat(HnswConnectivity.repair(graph, null, METRIC)).isZero();
    graph.initNode(0, 0);
    graph.setEntryNode(0, 0);
    assertThat(HnswConnectivity.repair(graph, null, METRIC)).isZero();
  }

  private static HnswGraph graph(int[][] neighbors) {
    var graph = new HnswGraph(neighbors.length, 1);
    for (int i = 0; i < neighbors.length; i++) graph.initNode(i, 0);
    for (int i = 0; i < neighbors.length; i++) {
      for (int j = 0; j < neighbors[i].length; j++) {
        graph.getNeighbors(i, 0).insert(neighbors[i][j], 1.0f / (j + 1));
      }
    }
    graph.setEntryNode(0, 0);
    return graph;
  }

  private static RandomAccessVectors rows(int size) {
    float[][] rows = new float[size][2];
    for (int i = 0; i < size; i++) rows[i] = new float[] {i, 1};
    return new InMemoryVectors(rows);
  }

  private static int[][] snapshotEdges(HnswGraph graph) {
    int[][] result = new int[graph.size()][];
    for (int i = 0; i < result.length; i++) {
      NeighborArray neighbors = graph.getNeighbors(i, 0);
      result[i] = new int[neighbors.size()];
      for (int j = 0; j < result[i].length; j++) result[i][j] = neighbors.node(j);
    }
    return result;
  }

  private static float[][] snapshotScores(HnswGraph graph) {
    float[][] result = new float[graph.size()][];
    for (int i = 0; i < result.length; i++) {
      NeighborArray neighbors = graph.getNeighbors(i, 0);
      result[i] = new float[neighbors.size()];
      for (int j = 0; j < result[i].length; j++) result[i][j] = neighbors.score(j);
    }
    return result;
  }
}
