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

/**
 * Sorted parallel arrays of (nodeId, score) pairs, used for neighbor lists in HNSW graphs and as
 * scratch space during search.
 *
 * <p>Entries are maintained in <b>descending score order</b> (best first, worst at {@code size-1}).
 * This enables O(1) worst-neighbor access for eviction and ordered iteration for the diversity
 * heuristic.
 *
 * <p>For typical HNSW parameters (M=16-32), linear scan and {@link System#arraycopy} are faster
 * than tree-based structures due to cache locality.
 */
public final class NeighborArray {

  private final int[] nodes;
  private final float[] scores;
  private int size;

  /** Threshold below which linear scan insertion beats binary search + System.arraycopy. */
  private static final int LINEAR_SCAN_THRESHOLD = 64;

  /** Creates an empty array with the given maximum capacity. */
  public NeighborArray(int maxSize) {
    if (maxSize <= 0) {
      throw new IllegalArgumentException("maxSize must be positive: " + maxSize);
    }
    this.nodes = new int[maxSize];
    this.scores = new float[maxSize];
    this.size = 0;
  }

  /**
   * Drains a search result min-heap whose node IDs are distinct (enforced by the visited set).
   * Populating the arrays directly avoids quadratic duplicate scans and two temporary arrays.
   * Equal-score runs are reversed to preserve the legacy insert-before-equals ordering exactly.
   */
  static NeighborArray drainResults(NodeQueue results) {
    var array = new NeighborArray(Math.max(1, results.size()));
    array.drainResultsFrom(results);
    return array;
  }

  /** Replaces this array with distinct heap results, preserving legacy tie order. */
  void drainResultsFrom(NodeQueue results) {
    int count = results.size();
    if (count > nodes.length) throw new IllegalArgumentException("Result exceeds capacity");
    size = count;
    for (int i = count - 1; i >= 0; i--) {
      long entry = results.poll();
      nodes[i] = NodeQueue.nodeId(entry);
      scores[i] = NodeQueue.score(entry);
    }
    for (int start = 0; start < count; ) {
      int end = start + 1;
      while (end < count && scores[end] == scores[start]) end++;
      for (int lo = start, hi = end - 1; lo < hi; lo++, hi--) {
        int node = nodes[lo];
        nodes[lo] = nodes[hi];
        nodes[hi] = node;
        float score = scores[lo];
        scores[lo] = scores[hi];
        scores[hi] = score;
      }
      start = end;
    }
  }

  /** Returns the number of entries currently stored. */
  public int size() {
    return size;
  }

  /** Returns the maximum capacity. */
  public int maxSize() {
    return nodes.length;
  }

  /** Returns the node ID at the given index (0 = best score). */
  public int node(int index) {
    return nodes[index];
  }

  /** Returns the score at the given index (0 = best score). */
  public float score(int index) {
    return scores[index];
  }

  /**
   * Inserts a (nodeId, score) pair, maintaining descending score order.
   *
   * <p>If the array is full and the new score is worse than or equal to the worst entry, the
   * insertion is rejected. If the array is full and the new score is better, the worst entry is
   * evicted. Duplicate nodeIds are rejected.
   *
   * @return true if inserted, false if rejected (duplicate or worse than worst when full)
   */
  public boolean insert(int nodeId, float score) {
    // Reject duplicates
    for (int i = 0; i < size; i++) {
      if (nodes[i] == nodeId) {
        return false;
      }
    }

    if (nodes.length <= LINEAR_SCAN_THRESHOLD) {
      return insertLinear(nodeId, score);
    }

    // Find insertion position via binary search (descending order)
    int pos = findInsertPosition(score);

    if (size < nodes.length) {
      // Not full: shift right and insert
      System.arraycopy(nodes, pos, nodes, pos + 1, size - pos);
      System.arraycopy(scores, pos, scores, pos + 1, size - pos);
      nodes[pos] = nodeId;
      scores[pos] = score;
      size++;
      return true;
    } else {
      // Full: reject if score <= worst (last element)
      if (score <= scores[size - 1]) {
        return false;
      }
      // Evict worst (last), shift right from pos, insert
      if (pos < size - 1) {
        System.arraycopy(nodes, pos, nodes, pos + 1, size - 1 - pos);
        System.arraycopy(scores, pos, scores, pos + 1, size - 1 - pos);
      }
      nodes[pos] = nodeId;
      scores[pos] = score;
      return true;
    }
  }

  /**
   * Linear-scan insertion for small arrays. Scans backwards from the end — for descending-order
   * arrays that are mostly full, new scores are typically worse than existing ones, so the
   * insertion point is near the end and the backwards scan terminates quickly with good branch
   * prediction.
   */
  private boolean insertLinear(int nodeId, float score) {
    // Find insertion point scanning backwards
    int pos = size;
    while (pos > 0 && scores[pos - 1] <= score) {
      pos--;
    }

    if (size < nodes.length) {
      // Shift elements from pos to size-1 one position to the right
      for (int i = size; i > pos; i--) {
        nodes[i] = nodes[i - 1];
        scores[i] = scores[i - 1];
      }
      nodes[pos] = nodeId;
      scores[pos] = score;
      size++;
      return true;
    }
    // Full
    if (score <= scores[size - 1]) {
      return false;
    }
    for (int i = size - 1; i > pos; i--) {
      nodes[i] = nodes[i - 1];
      scores[i] = scores[i - 1];
    }
    nodes[pos] = nodeId;
    scores[pos] = score;
    return true;
  }

  /**
   * Inserts into available capacity when the caller has proved the ID is absent. Diversity
   * selection filters distinct candidate IDs into disjoint accepted and blocked sets, so its result
   * does not need another duplicate scan. Public insertion retains duplicate protection.
   */
  void insertDistinct(int nodeId, float score) {
    if (size == nodes.length) throw new IllegalStateException("Neighbor array is full");
    if (nodes.length <= LINEAR_SCAN_THRESHOLD) {
      int pos = size;
      while (pos > 0 && scores[pos - 1] <= score) {
        pos--;
      }
      for (int i = size; i > pos; i--) {
        nodes[i] = nodes[i - 1];
        scores[i] = scores[i - 1];
      }
      nodes[pos] = nodeId;
      scores[pos] = score;
      size++;
      return;
    }
    int pos = findInsertPosition(score);
    System.arraycopy(nodes, pos, nodes, pos + 1, size - pos);
    System.arraycopy(scores, pos, scores, pos + 1, size - pos);
    nodes[pos] = nodeId;
    scores[pos] = score;
    size++;
  }

  /** Returns true if the given nodeId is present. O(n) linear scan. */
  public boolean contains(int nodeId) {
    for (int i = 0; i < size; i++) {
      if (nodes[i] == nodeId) {
        return true;
      }
    }
    return false;
  }

  /** Removes the entry at {@code index}, keeping the remaining entries in order. */
  void removeAt(int index) {
    if (index < 0 || index >= size) {
      throw new IndexOutOfBoundsException("index " + index + " of size " + size);
    }
    System.arraycopy(nodes, index + 1, nodes, index, size - index - 1);
    System.arraycopy(scores, index + 1, scores, index, size - index - 1);
    size--;
  }

  /** Clears all entries (logical clear; does not zero arrays). */
  public void clear() {
    size = 0;
  }

  /**
   * Truncates this array to at most {@code n} entries, discarding the lowest-scoring tail. Because
   * entries are maintained in descending score order the first {@code n} entries are always the
   * best-scoring ones.
   *
   * <p>Used by {@link HnswGraphMerger} to trim the overflow slot ({@code capacity = 2*M+1}) back to
   * the official layer-0 maximum ({@code 2*M}) before the graph is handed to serialization.
   *
   * @param n the maximum number of entries to retain (must be ≥ 0)
   * @throws IllegalArgumentException if {@code n} is negative
   */
  public void trim(int n) {
    if (n < 0) {
      throw new IllegalArgumentException("n must be non-negative: " + n);
    }
    if (size > n) {
      size = n;
    }
  }

  /**
   * Copies all entries from {@code other} into this array, replacing existing content.
   *
   * @throws IllegalArgumentException if {@code other.size()} exceeds this array's capacity
   */
  public void copyFrom(NeighborArray other) {
    if (other.size > nodes.length) {
      throw new IllegalArgumentException(
          "Cannot copy "
              + other.size
              + " entries into array with capacity "
              + nodes.length
              + "; increase maxSize or truncate source first");
    }
    System.arraycopy(other.nodes, 0, this.nodes, 0, other.size);
    System.arraycopy(other.scores, 0, this.scores, 0, other.size);
    this.size = other.size;
  }

  /**
   * Replaces this array's content with {@code other}'s nodes in {@code other}'s order, scored by
   * {@code scores}, if those scores keep the order non-increasing; otherwise changes nothing and
   * returns {@code false}.
   *
   * <p>For rescoring a graph read back from storage (#301): its lists are already in the order the
   * builder made, and re-inserting entries one at a time would reverse every run of equal scores,
   * because an insertion lands before the entries it ties with.
   */
  boolean copyNodesRescored(NeighborArray other, float[] scores) {
    int n = other.size;
    if (n > nodes.length || scores.length < n) {
      throw new IllegalArgumentException("cannot copy " + n + " entries into " + nodes.length);
    }
    for (int i = 1; i < n; i++) {
      if (scores[i] > scores[i - 1]) {
        return false;
      }
    }
    System.arraycopy(other.nodes, 0, this.nodes, 0, n);
    System.arraycopy(scores, 0, this.scores, 0, n);
    this.size = n;
    return true;
  }

  /**
   * Finds the insertion position for a score in descending order. Returns the index where the score
   * should be inserted.
   */
  private int findInsertPosition(float score) {
    int lo = 0;
    int hi = size;
    while (lo < hi) {
      int mid = (lo + hi) >>> 1;
      if (scores[mid] > score) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }
}
