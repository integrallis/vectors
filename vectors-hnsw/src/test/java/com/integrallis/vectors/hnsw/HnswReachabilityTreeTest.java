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

import static com.integrallis.vectors.hnsw.HnswReachabilityTest.assertReachable;
import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.SimilarityFunction;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

/** The parent-edge invariant behind #224, exercised on hand-built graphs. */
class HnswReachabilityTreeTest {

  private static final SimilarityFunction METRIC = SimilarityFunction.EUCLIDEAN;

  @Test
  void derivingATreeForAConnectedGraphChangesNothingAndReadsNoVector() {
    HnswGraph graph = graph(1, new int[][] {{1, 2}, {0, 2}, {1}});
    int[][] edges = edges(graph);
    // Null vectors: any vector read would throw.
    HnswReachabilityTree.of(graph, null, METRIC);
    assertThat(edges(graph)).isDeepEqualTo(edges);
  }

  @Test
  void derivationReconnectsADisconnectedCycleAndAnOrphan() {
    // 2 <-> 3 is a cycle: every member has an incoming edge, yet neither is reachable from 0.
    HnswGraph graph = graph(1, new int[][] {{1}, {0}, {3}, {2}, {}});
    HnswReachabilityTree.of(graph, rows(5), METRIC);
    assertReachable(graph);
  }

  @Test
  void derivationNeverEvictsTheOnlyPathToAReachableNode() {
    // M=1: lists hold two entries. 0's list is full and is the only path to 1 and 2.
    HnswGraph graph = graph(1, new int[][] {{1, 2}, {0, 2}, {0, 1}, {0}, {3}});
    HnswReachabilityTree.of(graph, rows(5), METRIC);
    assertReachable(graph);
    assertThat(graph.getNeighbors(0, 0).contains(1)).isTrue();
    assertThat(graph.getNeighbors(0, 0).contains(2)).isTrue();
  }

  @Test
  void pruningKeepsTheSelectorsChoiceAndRepairRestoresTheDroppedParentEdge() {
    // Rows on a line: 3 sits next to 0, so diversity selection from 0's list {1, 2, 3} keeps 3 and
    // drops 1. Both 1 and 2 are only reachable through 0, and 1 has no other in-edge.
    float[][] rows = {{0, 0}, {10, 0}, {-10, 0}, {0.5f, 0}};
    var vectors = new InMemoryVectors(rows);
    HnswGraph graph = graph(1, new int[][] {{1, 2}, {}, {}, {}}, rows);
    HnswReachabilityTree tree = HnswReachabilityTree.of(graph, vectors, METRIC);
    NeighborArray list = graph.getNeighbors(0, 0);
    list.insert(3, METRIC.compare(rows[0], rows[3]));
    NeighborArray unguarded = new NeighborArray(3);
    unguarded.copyFrom(NeighborSelector.selectDiverse(list, 2, vectors, METRIC, null));
    assertThat(unguarded.contains(1) && unguarded.contains(2))
        .as("the plain selector drops a parent edge here, or this test proves nothing")
        .isFalse();

    tree.prune(0, list, 2, vectors, METRIC, null, new NeighborArray(3));
    assertThat(edges(graph)[0]).containsExactly(unguarded.node(0), unguarded.node(1));
    assertThat(tree.repair(graph, vectors, METRIC)).isEqualTo(1);
    assertReachable(graph);
  }

  @Test
  void repairReparentsThroughAnExistingEdgeBeforeAddingOne() {
    // 0 -> {1, 2}, 2 -> {1}, 1 -> {2}: 1's parent is 0. Dropping 0 -> 1 leaves 2 -> 1 intact.
    float[][] rows = {{0, 0}, {10, 0}, {-10, 0}, {0.5f, 0}};
    var vectors = new InMemoryVectors(rows);
    HnswGraph graph = graph(1, new int[][] {{1, 2}, {2}, {1}, {}}, rows);
    HnswReachabilityTree tree = HnswReachabilityTree.of(graph, vectors, METRIC);
    long before = tree.edgesAdded();
    NeighborArray list = graph.getNeighbors(0, 0);
    list.insert(3, METRIC.compare(rows[0], rows[3]));
    tree.prune(0, list, 2, vectors, METRIC, null, new NeighborArray(3));
    assertThat(list.contains(1)).isFalse();
    assertThat(tree.repair(graph, vectors, METRIC)).isZero();
    assertThat(tree.edgesAdded()).isEqualTo(before);
    assertReachable(graph);
  }

  @Test
  void rerootingOntoANodeWhoseListIsAllChildrenMakesRoomInASiblingSubtree() {
    // M=1. Tree: 0 -> 1 -> {2, 3}. Node 1's list is full of its own children and lacks 0.
    HnswGraph graph = graph(1, new int[][] {{1}, {2, 3}, {}, {}});
    RandomAccessVectors vectors = rows(4);
    HnswReachabilityTree tree = HnswReachabilityTree.of(graph, vectors, METRIC);
    assertThat(tree.reroot(graph, 1, vectors, METRIC)).isTrue();
    graph.setEntryNode(1, 0);
    assertThat(graph.reachability()).as("the rerooted tree describes the new entry").isSameAs(tree);
    assertReachable(graph);
  }

  @Test
  void warmAppendsReuseTheTreeInsteadOfTraversingTheGraph() {
    float[][] rows = HnswReachabilityTest.tiedRows(96);
    HnswGraph graph =
        HnswReachabilityTest.copyWithCapacity(builder(Arrays.copyOf(rows, 32)).build(2), 96);
    builder(Arrays.copyOf(rows, 64)).appendInPlace(graph, 32, 2);
    HnswReachabilityTree tree = graph.reachability();
    assertThat(tree).isNotNull();

    builder(rows).appendInPlace(graph, 64, 2);
    assertThat(graph.reachability()).isSameAs(tree);
    assertReachable(graph);
  }

  /**
   * A graph copied without its tree, then given the original's parents back, appends exactly as the
   * original does (#294); without them it derives a tree and may not.
   */
  @Test
  void restoredParentsMakeACopyAppendLikeTheOriginal() {
    float[][] rows = HnswReachabilityTest.tiedRows(96);
    HnswGraph original =
        HnswReachabilityTest.copyWithCapacity(builder(Arrays.copyOf(rows, 32)).build(1), 96);
    builder(Arrays.copyOf(rows, 64)).appendInPlace(original, 32, 1);
    int[] parents = original.reachabilityParents();
    assertThat(parents).hasSize(64);
    HnswGraph restored = HnswReachabilityTest.copyWithCapacity(original, 96);
    assertThat(restored.reachabilityParents()).as("a copy carries no tree").isNull();
    assertThat(restored.restoreReachabilityParents(parents)).isTrue();
    assertThat(restored.reachabilityParents()).containsExactly(parents);

    builder(rows).appendInPlace(original, 64, 1);
    builder(rows).appendInPlace(restored, 64, 1);
    for (int node = 0; node < original.size(); node++) {
      for (int level = 0; level <= original.nodeLevel(node); level++) {
        assertThat(nodes(restored.getNeighbors(node, level)))
            .as("node %d level %d", node, level)
            .containsExactly(nodes(original.getNeighbors(node, level)));
      }
    }
  }

  /**
   * The installed check agrees with the per-record definition (the entry is its own parent; every
   * other parent holds a layer-0 edge to its child, is in range and is not the child; every chain
   * ends at the entry) on the valid tree and on thousands of seeded corruptions of it.
   */
  @Test
  void restoreAgreesWithThePerRecordDefinitionOnCorruptedParents() {
    java.util.Random random = new java.util.Random(294);
    float[][] gaussian = new float[400][8];
    for (float[] row : gaussian) for (int d = 0; d < 8; d++) row[d] = (float) random.nextGaussian();
    int accepted = 0;
    int refused = 0;
    for (float[][] rows : new float[][][] {HnswReachabilityTest.tiedRows(200), gaussian}) {
      HnswGraph graph = builder(rows).build(1);
      int[] good = graph.reachabilityParents();
      int n = good.length;
      for (int trial = 0; trial < 2_000; trial++) {
        int[] candidate = good.clone();
        int edits = trial == 0 ? 0 : 1 + random.nextInt(3);
        for (int e = 0; e < edits; e++) {
          int node = random.nextInt(n);
          candidate[node] =
              switch (random.nextInt(4)) {
                case 0 -> random.nextInt(n); // any record
                case 1 -> {
                  // an out-neighbour of the node, which may or may not hold the edge back
                  var list = graph.getNeighbors(node, 0);
                  yield list.size() == 0 ? node : list.node(random.nextInt(list.size()));
                }
                case 2 -> random.nextInt(n + 2) - 1; // including -1 and n
                default ->
                    candidate[candidate[node] >= 0 && candidate[node] < n ? candidate[node] : 0];
              };
        }
        boolean expected = definition(graph, candidate);
        HnswGraph copy = HnswReachabilityTest.copyWithCapacity(graph, graph.size());
        assertThat(copy.restoreReachabilityParents(candidate))
            .as("trial %d", trial)
            .isEqualTo(expected);
        if (expected) {
          assertThat(copy.reachabilityParents()).containsExactly(candidate);
          accepted++;
        } else {
          assertThat(copy.reachabilityParents()).isNull();
          refused++;
        }
      }
    }
    assertThat(accepted).as("accepted trials").isGreaterThan(50);
    assertThat(refused).as("refused trials").isGreaterThan(1_000);
  }

  /** The tree contract, written per record (the check the installed one must agree with). */
  private static boolean definition(HnswGraph graph, int[] parents) {
    int n = graph.size();
    int root = graph.entryNode();
    if (parents.length != n || parents[root] != root) return false;
    for (int node = 0; node < n; node++) {
      if (node == root) continue;
      int p = parents[node];
      if (p < 0 || p >= n || p == node || !graph.getNeighbors(p, 0).contains(node)) return false;
    }
    for (int node = 0; node < n; node++) {
      int at = node;
      for (int steps = 0; at != root; steps++) {
        if (steps > n) return false;
        at = parents[at];
      }
    }
    return true;
  }

  /** Parents that do not describe the graph are refused, and the graph keeps no tree. */
  @Test
  void parentsThatDoNotDescribeTheGraphAreRefused() {
    float[][] rows = HnswReachabilityTest.tiedRows(64);
    HnswGraph graph = builder(rows).build(1);
    int[] good = graph.reachabilityParents();
    int root = graph.entryNode();
    int other = root == 0 ? 1 : 0;

    int[] wrongLength = Arrays.copyOf(good, good.length - 1);
    int[] rootNotSelf = good.clone();
    rootNotSelf[root] = other;
    int[] selfParent = good.clone();
    selfParent[other] = other;
    int[] outOfRange = good.clone();
    outOfRange[other] = good.length;
    // A parent without an edge to its child, but one whose own chain still reaches the root, so
    // only the edge check can refuse it.
    int[] noEdge = null;
    for (int child = 0; child < good.length && noEdge == null; child++) {
      if (child == root) continue;
      for (int candidate = 0; candidate < good.length; candidate++) {
        if (candidate != child
            && !graph.getNeighbors(candidate, 0).contains(child)
            && !descendsFrom(good, candidate, child)) {
          noEdge = good.clone();
          noEdge[child] = candidate;
          break;
        }
      }
    }
    assertThat(noEdge).as("a record with a non-neighbour outside its subtree").isNotNull();
    // A two-record cycle along real edges, detached from the root, so only the cycle check can
    // refuse it: x's child c also holds an edge back to x, and x is re-parented onto c.
    int[] cycle = null;
    for (int c = 0; c < good.length && cycle == null; c++) {
      int x = good[c];
      if (c != root && x != root && graph.getNeighbors(c, 0).contains(x)) {
        cycle = good.clone();
        cycle[x] = c;
      }
    }
    assertThat(cycle).as("a parent and child holding edges both ways").isNotNull();
    for (int[] bad :
        new int[][] {null, wrongLength, rootNotSelf, selfParent, outOfRange, noEdge, cycle}) {
      HnswGraph copy = HnswReachabilityTest.copyWithCapacity(graph, graph.size());
      assertThat(copy.restoreReachabilityParents(bad)).isFalse();
      assertThat(copy.reachabilityParents()).isNull();
    }
    HnswGraph copy = HnswReachabilityTest.copyWithCapacity(graph, graph.size());
    assertThat(copy.restoreReachabilityParents(good)).isTrue();
  }

  /** Whether following {@code parents} from {@code node} reaches {@code ancestor}. */
  private static boolean descendsFrom(int[] parents, int node, int ancestor) {
    for (int steps = 0; steps <= parents.length; steps++) {
      if (node == ancestor) return true;
      if (parents[node] == node) return false;
      node = parents[node];
    }
    return false;
  }

  private static int[] nodes(NeighborArray list) {
    int[] out = new int[list.size()];
    for (int i = 0; i < out.length; i++) {
      out[i] = list.node(i);
    }
    return out;
  }

  @Test
  void movingTheEntryOutsideABuilderDiscardsTheTreeAndTheNextAppendDerivesANewOne() {
    float[][] rows = HnswReachabilityTest.tiedRows(96);
    HnswGraph graph =
        HnswReachabilityTest.copyWithCapacity(builder(Arrays.copyOf(rows, 64)).build(2), 96);
    builder(Arrays.copyOf(rows, 65)).appendInPlace(graph, 64, 2);
    int other = graph.entryNode() == 3 ? 4 : 3;
    graph.setEntryNode(other, graph.maxLevel());
    assertThat(graph.reachability()).isNull();

    builder(rows).appendInPlace(graph, 65, 2);
    assertReachable(graph);
  }

  @Test
  void copyingAppendCarriesTheTreeOfAGraphThisBuilderKept() {
    float[][] rows = HnswReachabilityTest.tiedRows(96);
    HnswGraph old = builder(Arrays.copyOf(rows, 64)).build(2);
    assertThat(old.reachability()).isNotNull();
    HnswGraph appended = builder(rows).append(old, 64, 2, true);
    assertThat(appended.reachability()).isNotNull().isNotSameAs(old.reachability());
    assertReachable(appended);
  }

  /**
   * A concurrently inserted record adopts the neighbour that kept its backlink while it is being
   * inserted, under that neighbour's lock. Left to the end of the pass, later prunes would have
   * removed many of those backlinks, and each would cost a new edge.
   */
  @Test
  void concurrentInsertionAdoptsDuringInsertionSoFewEdgesAreAdded() {
    float[][] rows = HnswReachabilityTest.unitRows(2_000, 32, 5L);
    HnswGraph graph =
        ConcurrentHnswGraphBuilder.create(
                8, 64, new InMemoryVectors(rows), SimilarityFunction.COSINE, 7)
            .build(4);
    assertReachable(graph);
    assertThat(graph.reachability().edgesAdded()).isLessThan(rows.length / 100);
  }

  // ---------------------------------------------------------------------------

  private static ConcurrentHnswGraphBuilder builder(float[][] rows) {
    return ConcurrentHnswGraphBuilder.create(
        4, 32, new InMemoryVectors(rows), SimilarityFunction.COSINE, 7);
  }

  private static HnswGraph graph(int maxConnections, int[][] neighbors) {
    return graph(maxConnections, neighbors, null);
  }

  /** Layer-0 graph with entry 0; scores are real when rows are given, else descending fakes. */
  private static HnswGraph graph(int maxConnections, int[][] neighbors, float[][] rows) {
    var graph = new HnswGraph(neighbors.length, maxConnections);
    for (int i = 0; i < neighbors.length; i++) graph.initNode(i, 0);
    for (int i = 0; i < neighbors.length; i++) {
      for (int j = 0; j < neighbors[i].length; j++) {
        int to = neighbors[i][j];
        float score = rows == null ? 1.0f / (j + 1) : METRIC.compare(rows[i], rows[to]);
        graph.getNeighbors(i, 0).insert(to, score);
      }
    }
    graph.setEntryNode(0, 0);
    return graph;
  }

  private static RandomAccessVectors rows(int size) {
    float[][] rows = new float[size][];
    for (int i = 0; i < size; i++) rows[i] = new float[] {i, 1};
    return new InMemoryVectors(rows);
  }

  private static int[][] edges(HnswGraph graph) {
    int[][] result = new int[graph.size()][];
    for (int i = 0; i < result.length; i++) {
      NeighborArray neighbors = graph.getNeighbors(i, 0);
      result[i] = new int[neighbors.size()];
      for (int j = 0; j < result[i].length; j++) result[i][j] = neighbors.node(j);
    }
    return result;
  }
}
