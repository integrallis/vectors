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

import java.util.ArrayList;
import java.util.List;

/**
 * Multi-layer graph structure for HNSW indexing. Each node has a neighbor list at layer 0 and
 * optionally at higher layers (assigned by exponential distribution during insertion).
 *
 * <p>Neighbor storage is on-heap using {@link NeighborArray} per node per layer. Layer 0 allows
 * {@code 2*M} connections; upper layers allow {@code M} connections.
 */
public final class HnswGraph {

  private final int maxConnections; // M
  private final int maxConnections0; // 2*M
  private final NeighborArray[] layer0; // layer0[nodeId]
  private final List<NeighborArray[]> upperLayers; // upperLayers.get(l-1)[nodeId]
  private final int[] nodeLevels; // highest layer per node
  private int entryNode;
  private int maxLevel;
  private int size;
  // Layer-0 parent pointers that keep every record reachable (#224); null until a builder derives
  // them. Owned by the builders; see HnswReachabilityTree.
  private HnswReachabilityTree reachability;

  /**
   * Creates an empty graph.
   *
   * @param maxNodes maximum number of nodes the graph can hold
   * @param maxConnections the M parameter (connections per layer for upper layers)
   */
  public HnswGraph(int maxNodes, int maxConnections) {
    if (maxNodes <= 0) {
      throw new IllegalArgumentException("maxNodes must be positive: " + maxNodes);
    }
    if (maxConnections <= 0) {
      throw new IllegalArgumentException("maxConnections must be positive: " + maxConnections);
    }
    this.maxConnections = maxConnections;
    this.maxConnections0 = 2 * maxConnections;
    this.layer0 = new NeighborArray[maxNodes];
    this.upperLayers = new ArrayList<>();
    this.nodeLevels = new int[maxNodes];
    this.entryNode = -1;
    this.maxLevel = -1;
    this.size = 0;
  }

  /** Returns M (max connections for upper layers). */
  public int maxConnections() {
    return maxConnections;
  }

  /** Returns 2*M (max connections for layer 0). */
  public int maxConnections0() {
    return maxConnections0;
  }

  /** Returns the current entry node, or -1 if the graph is empty. */
  public int entryNode() {
    return entryNode;
  }

  /** Returns the highest layer in the graph, or -1 if the graph is empty. */
  public int maxLevel() {
    return maxLevel;
  }

  /**
   * How many nodes this graph can hold, which may exceed {@link #size()}.
   *
   * <p>A graph allocated with headroom can be extended in place: {@link #initNode} writes at the
   * next ordinal and {@link #size()} tracks how many are live. That is what lets an ingest grow one
   * graph instead of rebuilding it per commit.
   */
  public int capacity() {
    return layer0.length;
  }

  /** Returns the number of nodes in the graph. */
  public int size() {
    return size;
  }

  /** Returns the highest layer assigned to the given node. */
  public int nodeLevel(int nodeId) {
    return nodeLevels[nodeId];
  }

  /**
   * Returns the neighbor list for the given node at the given layer, or null if the node is not
   * present at that layer.
   */
  public NeighborArray getNeighbors(int nodeId, int layer) {
    if (layer == 0) {
      return layer0[nodeId];
    }
    int upperIndex = layer - 1;
    if (upperIndex >= upperLayers.size()) {
      return null;
    }
    NeighborArray[] layerArray = upperLayers.get(upperIndex);
    if (nodeId >= layerArray.length) {
      return null;
    }
    return layerArray[nodeId];
  }

  /**
   * Initializes a node at the given level, allocating neighbor arrays for layer 0 through the given
   * level. Expands upper layer storage as needed.
   *
   * <p>This method is public so that persistent-snapshot deserialization paths (e.g. {@code
   * com.integrallis.vectors.db.storage.HnswGraphCodec}) can reconstruct a graph from bytes. The
   * normal build path — {@link HnswGraphBuilder} — calls this during Algorithm 1 insertion.
   * External callers that bypass the builder are responsible for populating the resulting neighbor
   * arrays in descending score order and calling {@link #setEntryNode(int, int)} exactly once.
   */
  public void initNode(int nodeId, int level) {
    nodeLevels[nodeId] = level;
    // +1 capacity for temporary overflow during backlink insertion before diversity pruning
    layer0[nodeId] = new NeighborArray(maxConnections0 + 1);

    // Ensure upperLayers has enough layers
    while (upperLayers.size() < level) {
      upperLayers.add(new NeighborArray[layer0.length]);
    }

    // Allocate upper-layer neighbor arrays (+1 for temporary overflow)
    for (int l = 1; l <= level; l++) {
      upperLayers.get(l - 1)[nodeId] = new NeighborArray(maxConnections + 1);
    }
    size++;
  }

  /**
   * Updates the entry node. {@code maxLevel} is only raised, never lowered: the entry node is
   * always the node with the highest level seen so far, and {@code maxLevel} represents the global
   * peak of the graph.
   *
   * <p>This method is public so that persistent-snapshot deserialization paths (e.g. {@code
   * com.integrallis.vectors.db.storage.HnswGraphCodec}) can reconstruct a graph from bytes.
   */
  public void setEntryNode(int nodeId, int level) {
    if (reachability != null && reachability.root() != nodeId) {
      // The tree no longer describes paths from the entry; the next append derives a new one.
      reachability = null;
    }
    this.entryNode = nodeId;
    this.maxLevel = Math.max(this.maxLevel, level);
  }

  HnswReachabilityTree reachability() {
    return reachability;
  }

  /**
   * The reachability tree's parent of every record, for persisting beside the graph (#294), or
   * {@code null} if this graph has no complete tree rooted at its entry.
   *
   * <p>An append repairs a record when a prune drops the edge from its parent, so which parent each
   * record has decides the graph an append builds. A graph read back without its tree derives a
   * different one, and the same append then builds a different graph.
   *
   * @return a fresh array of {@link #size()} parents, the entry being its own parent, or {@code
   *     null}
   */
  public int[] reachabilityParents() {
    HnswReachabilityTree tree = reachability;
    if (tree == null || tree.root() != entryNode) {
      return null;
    }
    return tree.parentsOf(size());
  }

  /**
   * Installs a reachability tree read back from storage, so the next append continues from the same
   * tree as a graph that never left memory (#294). The tree is checked against this graph first:
   * the entry must be its own parent, every other record's parent must hold a layer-0 edge to it,
   * and every chain of parents must end at the entry.
   *
   * @param parents one parent per record, as {@link #reachabilityParents()} returned them
   * @return {@code true} if installed; {@code false} if the tree does not describe this graph, in
   *     which case the graph keeps no tree and its next append derives one
   */
  public boolean restoreReachabilityParents(int[] parents) {
    reachability = null;
    return HnswReachabilityTree.restore(this, parents);
  }

  void reachability(HnswReachabilityTree tree) {
    this.reachability = tree;
  }
}
