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

import com.integrallis.vectors.core.SimilarityFunction;
import java.util.Arrays;

/** Restores directed layer-0 reachability after insertion has stopped mutating the graph. */
final class HnswConnectivity {
  private HnswConnectivity() {}

  /**
   * Adds a bridge to each unreachable component without removing a traversal-tree edge. Every
   * previously reachable node therefore stays reachable, and the ordinary connection limit holds. A
   * graph that is already connected is left byte-for-byte unchanged, without reading vectors.
   *
   * <p>The traversal visits each node once. Bridge selection inspects bounded neighbor lists; the
   * fallback cursor advances monotonically through the reached nodes instead of restarting a
   * whole-graph search for each orphan. Scratch is two integer arrays of graph size plus one
   * neighbor list. The caller must own the graph exclusively.
   *
   * @return the number of bridges added
   */
  static int repair(HnswGraph graph, RandomAccessVectors vectors, SimilarityFunction metric) {
    int size = graph.size();
    if (size <= 1) return 0;
    int[] parent = new int[size];
    Arrays.fill(parent, -1);
    int[] reached = new int[size];
    int entry = graph.entryNode();
    reached[0] = entry;
    parent[entry] = entry;
    int count = traverse(graph, parent, reached, 0, 1);
    if (count == size) return 0;

    int limit = graph.maxConnections0();
    var replacement = new NeighborArray(limit);
    int fallback = 0;
    int bridges = 0;
    for (int root = 0; root < size; root++) {
      if (parent[root] != -1) continue;
      // Prefer an existing, nearby outgoing neighbor that is already reachable. It need not
      // have kept the reciprocal edge after diversity pruning.
      int anchor = -1;
      NeighborArray outgoing = graph.getNeighbors(root, 0);
      for (int i = 0; i < outgoing.size(); i++) {
        int neighbor = outgoing.node(i);
        if (parent[neighbor] != -1 && removable(graph, parent, neighbor) != -2) {
          anchor = neighbor;
          break;
        }
      }
      if (anchor == -1) {
        // A reached tree has count-1 protected edges and count*limit available slots, so
        // at least one reached node has either spare capacity or a non-tree edge to replace.
        while (fallback < count && removable(graph, parent, reached[fallback]) == -2) {
          fallback++;
        }
        if (fallback == count) throw new IllegalStateException("No HNSW bridge slot available");
        anchor = reached[fallback];
      }
      int remove = removable(graph, parent, anchor);
      NeighborArray neighbors = graph.getNeighbors(anchor, 0);
      replacement.clear();
      // Reverse insertion preserves the relative order of retained equal-score neighbors.
      for (int i = neighbors.size() - 1; i >= 0; i--) {
        if (i != remove) replacement.insertDistinct(neighbors.node(i), neighbors.score(i));
      }
      replacement.insertDistinct(root, score(anchor, root, vectors, metric));
      neighbors.copyFrom(replacement);
      parent[root] = anchor;
      reached[count] = root;
      count = traverse(graph, parent, reached, count, count + 1);
      bridges++;
    }
    return bridges;
  }

  /** -1: spare capacity; -2: all slots protect children; otherwise the worst non-tree edge. */
  private static int removable(HnswGraph graph, int[] parent, int node) {
    NeighborArray neighbors = graph.getNeighbors(node, 0);
    if (neighbors.size() < graph.maxConnections0()) return -1;
    for (int i = neighbors.size() - 1; i >= 0; i--) {
      if (parent[neighbors.node(i)] != node) return i;
    }
    return -2;
  }

  private static int traverse(HnswGraph graph, int[] parent, int[] reached, int head, int tail) {
    while (head < tail) {
      int node = reached[head++];
      NeighborArray neighbors = graph.getNeighbors(node, 0);
      for (int i = 0; i < neighbors.size(); i++) {
        int neighbor = neighbors.node(i);
        if (parent[neighbor] == -1) {
          parent[neighbor] = node;
          reached[tail++] = neighbor;
        }
      }
    }
    return tail;
  }

  private static float score(
      int from, int to, RandomAccessVectors vectors, SimilarityFunction metric) {
    if (vectors.supportsSegments()) {
      return metric.compare(
          vectors.vectorSegment(from), vectors.vectorSegment(to), vectors.dimension());
    }
    float[] first = vectors.getVector(from);
    if (vectors.sharesReturnBuffer(from)) first = first.clone();
    return metric.compare(first, vectors.getVector(to));
  }
}
