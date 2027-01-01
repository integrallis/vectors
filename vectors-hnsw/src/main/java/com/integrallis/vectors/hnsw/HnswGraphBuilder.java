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

/**
 * Single-threaded HNSW graph builder implementing Algorithm 1 from the original paper.
 *
 * <p>Inserts vectors one at a time, performing greedy descent through upper layers followed by beam
 * search at lower layers with diversity-based neighbor selection.
 *
 * <p>Scratch buffers (BitSet, NodeQueues) are allocated once and reused across insertions.
 */
public final class HnswGraphBuilder {

  private final int maxConnections;
  private final int efConstruction;
  private final RandomAccessVectors vectors;
  private final SimilarityFunction similarityFunction;
  private final HnswGraph graph;
  private final RandomLevelGenerator levelGenerator;

  // Scratch buffers reused across insertions
  private final int[] visitedTag;
  private int visitedGen;
  private final float[] queryScratch;
  private final ExactScoreCache scoreCache = new ExactScoreCache();
  private final NodeQueue candidates;
  private final NodeQueue results;
  // Reusable scratch for pruning calls inside NeighborSelector (eliminates per-call allocation).
  private final NeighborArray pruneResult;
  private final NeighborArray searchResults;

  private HnswGraphBuilder(
      int maxConnections,
      int efConstruction,
      RandomAccessVectors vectors,
      SimilarityFunction similarityFunction,
      long seed) {
    this.maxConnections = maxConnections;
    this.efConstruction = efConstruction;
    this.vectors = vectors;
    this.similarityFunction = similarityFunction;
    this.graph = new HnswGraph(vectors.size(), maxConnections);
    this.levelGenerator = new RandomLevelGenerator(maxConnections, seed);

    // Pre-allocate scratch buffers
    this.visitedTag = new int[vectors.size()];
    this.visitedGen = 1;
    this.queryScratch = vectors.sharesReturnBuffer() ? new float[vectors.dimension()] : null;
    this.candidates = new NodeQueue(efConstruction * 2, false); // max-heap
    this.results = new NodeQueue(efConstruction * 2, true); // min-heap
    this.pruneResult = new NeighborArray(Math.max(graph.maxConnections0(), maxConnections));
    this.searchResults = new NeighborArray(efConstruction);
  }

  /** Creates a builder with a specific seed for deterministic construction. */
  public static HnswGraphBuilder create(
      int maxConnections,
      int efConstruction,
      RandomAccessVectors vectors,
      SimilarityFunction similarityFunction,
      long seed) {
    return new HnswGraphBuilder(maxConnections, efConstruction, vectors, similarityFunction, seed);
  }

  /** Creates a builder seeded with {@link HnswIndex#DEFAULT_SEED}. */
  public static HnswGraphBuilder create(
      int maxConnections,
      int efConstruction,
      RandomAccessVectors vectors,
      SimilarityFunction similarityFunction) {
    return create(
        maxConnections, efConstruction, vectors, similarityFunction, HnswIndex.DEFAULT_SEED);
  }

  /** Builds the HNSW graph by inserting all vectors sequentially. */
  public HnswGraph build() {
    for (int i = 0; i < vectors.size(); i++) {
      insertNode(i);
    }
    return graph;
  }

  private void insertNode(int nodeId) {
    int level = levelGenerator.nextLevel();
    graph.initNode(nodeId, level);

    // First node becomes entry point
    if (graph.size() == 1) {
      graph.setEntryNode(nodeId, level);
      HnswReachabilityTree.rootedAt(graph, nodeId);
      return;
    }
    HnswReachabilityTree tree = graph.reachability();

    float[] queryVec = vectors.getVector(nodeId);
    if (queryScratch != null) {
      System.arraycopy(queryVec, 0, queryScratch, 0, queryScratch.length);
      queryVec = queryScratch;
    }

    int ep = graph.entryNode();
    int epLevel = graph.maxLevel();

    // Phase 1: Greedy descent from epLevel down to level+1
    int currentBest = ep;
    for (int layer = epLevel; layer > level; layer--) {
      currentBest = greedySearch(queryVec, currentBest, layer);
    }

    // Phase 2: Insert at min(level, epLevel) down to 0
    int insertTopLayer = Math.min(level, epLevel);
    int[] entryPoints = new int[] {currentBest};

    for (int layer = insertTopLayer; layer >= 0; layer--) {
      int maxConn = (layer == 0) ? graph.maxConnections0() : maxConnections;

      // Beam search from entry points
      NeighborArray searchResults = searchLayer(queryVec, entryPoints, efConstruction, layer);

      // Diversity-based neighbor selection
      NeighborArray neighbors =
          NeighborSelector.selectDiverse(
              searchResults, maxConn, vectors, similarityFunction, scoreCache);

      // Forward edges: nodeId → neighbors
      NeighborArray nodeNeighbors = graph.getNeighbors(nodeId, layer);
      nodeNeighbors.copyFrom(neighbors);

      // Reverse edges (backlinks): each neighbor → nodeId
      for (int i = 0; i < neighbors.size(); i++) {
        int neighborId = neighbors.node(i);
        // Reuse the forward-edge score: the metric is symmetric, so compare(neighbor, query) is
        // bit-identical to the score already carried for this neighbor (compare(query, neighbor)).
        float score = neighbors.score(i);
        NeighborArray nList = graph.getNeighbors(neighborId, layer);
        nList.insert(nodeId, score);

        // Prune if over limit. Result consumed immediately via copyFrom — reuse scratch. At layer 0
        // a dropped parent edge is recorded and repaired below (#224).
        if (nList.size() > maxConn) {
          if (layer == 0) {
            tree.prune(
                neighborId, nList, maxConn, vectors, similarityFunction, scoreCache, pruneResult);
          } else {
            NeighborArray pruned =
                NeighborSelector.selectDiverseWithScratch(
                    nList,
                    maxConn,
                    vectors,
                    similarityFunction,
                    scoreCache,
                    pruneResult,
                    null,
                    null);
            nList.copyFrom(pruned);
          }
        }
        if (layer == 0) {
          tree.tryAdopt(neighborId, nList, nodeId);
        }
      }

      // Entry points for next (lower) layer = top results from this layer
      entryPoints = topNodes(searchResults, Math.min(efConstruction, searchResults.size()));
    }

    // No neighbour kept the backlink: re-add it to the nearest one with room.
    tree.repair(graph, vectors, similarityFunction);
    tree.attachRemaining(graph, nodeId, nodeId + 1, vectors, similarityFunction);

    // Update entry point if this node has a higher level; the old entry stays reachable from it.
    if (level > epLevel) {
      tree.reroot(graph, nodeId, vectors, similarityFunction);
      graph.setEntryNode(nodeId, level);
    }
  }

  /**
   * Greedy search: starting from entryPoint, walk to the neighbor with the best score. Repeat until
   * no improvement.
   */
  private int greedySearch(float[] query, int entryPoint, int layer) {
    int current = entryPoint;
    float currentScore = similarityFunction.compare(query, vectors.getVector(current));

    boolean improved = true;
    while (improved) {
      improved = false;
      NeighborArray neighbors = graph.getNeighbors(current, layer);
      if (neighbors == null) break;

      for (int i = 0; i < neighbors.size(); i++) {
        int neighborId = neighbors.node(i);
        float score = similarityFunction.compare(query, vectors.getVector(neighborId));
        if (score > currentScore) {
          current = neighborId;
          currentScore = score;
          improved = true;
        }
      }
    }
    return current;
  }

  // Begins a new visited generation in O(1) time.
  private void nextVisitedGeneration() {
    if (++visitedGen == 0) {
      Arrays.fill(visitedTag, 0);
      visitedGen = 1;
    }
  }

  /**
   * Beam search at a given layer. Uses candidate max-heap and result min-heap with visited bitset.
   *
   * @param query the query vector
   * @param entryPoints starting node(s)
   * @param ef beam width
   * @param layer the graph layer to search
   * @return a NeighborArray of results sorted by score descending
   */
  NeighborArray searchLayer(float[] query, int[] entryPoints, int ef, int layer) {
    nextVisitedGeneration();
    candidates.clear();
    results.clear();

    // Seed with entry points
    for (int ep : entryPoints) {
      if (visitedTag[ep] != visitedGen) {
        visitedTag[ep] = visitedGen;
        float score = similarityFunction.compare(query, vectors.getVector(ep));
        candidates.add(ep, score);
        results.add(ep, score);
      }
    }

    // Beam search
    while (!candidates.isEmpty()) {
      long topCandidate = candidates.poll();
      float candidateScore = NodeQueue.score(topCandidate);
      int candidateId = NodeQueue.nodeId(topCandidate);

      // Early termination: if best candidate is worse than worst result, stop
      if (results.size() >= ef) {
        float worstResult = NodeQueue.score(results.peek());
        if (candidateScore < worstResult) {
          break;
        }
      }

      NeighborArray neighbors = graph.getNeighbors(candidateId, layer);
      if (neighbors == null) continue;

      for (int i = 0; i < neighbors.size(); i++) {
        int neighborId = neighbors.node(i);
        if (visitedTag[neighborId] == visitedGen) continue;
        visitedTag[neighborId] = visitedGen;

        float score = similarityFunction.compare(query, vectors.getVector(neighborId));

        // Single sift-down eviction; only explore the neighbor if it entered the result beam.
        if (results.insertWithOverflow(neighborId, score, ef)) {
          candidates.add(neighborId, score);
        }
      }
    }

    searchResults.clear();
    searchResults.drainResultsFrom(results);
    return searchResults;
  }

  /** Extracts the top-n node IDs from a NeighborArray (best-first). */
  private int[] topNodes(NeighborArray array, int n) {
    int count = Math.min(n, array.size());
    int[] result = new int[count];
    for (int i = 0; i < count; i++) {
      result[i] = array.node(i);
    }
    return result;
  }
}
