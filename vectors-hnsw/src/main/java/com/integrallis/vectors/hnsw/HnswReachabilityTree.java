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
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.util.Arrays;

/**
 * Keeps every layer-0 record reachable from the entry point while the graph is built or extended
 * (#224).
 *
 * <p>Diversity pruning drops one edge from an over-full neighbour list. Nothing in Algorithm 4
 * checks whether that edge was the last path to its target, so pruning can cut a record off, or a
 * whole component, including records carried over from an earlier graph. With identical vectors it
 * strands most of the graph even on one thread.
 *
 * <p>The repair is local. Every record except the root has one <em>parent</em>: a node whose
 * layer-0 list holds an edge to it. Parent pointers form a tree rooted at the entry point, so every
 * record whose chain of parent edges is intact is reachable. Insertion prunes exactly as Algorithm
 * 4 does; a prune that drops a parent edge only records the orphaned record. A new record adopts
 * the first neighbour whose list kept its backlink. When an insertion pass ends, each orphan is
 * given a new parent: an out-neighbour that already holds an edge back to it and does not hang
 * below it. Only if none exists is an edge re-added, at the old parent or the first node below it
 * with room; a new record that no neighbour kept is linked the same way. None of this reads more
 * than the neighbour lists of the records concerned and their ancestor chains, so an append does no
 * work proportional to the graph.
 *
 * <p>A first version kept parent edges through every prune instead. It also kept every record
 * reachable, but it changed thousands of edges per graph and lost recall (rejected; see
 * benchmark-results/2026-12-31-hnsw-local-reachability). This version leaves the pruned graph as
 * Algorithm 4 made it and adds edges only where a record would otherwise be lost.
 *
 * <p>Capacity: a list holds at most {@code 2M} entries, so it never holds more than {@code 2M}
 * children. A node whose list is all children passes a new child down its subtree to the first node
 * with room.
 *
 * <p>Entry-point changes re-root the tree: the new entry gains a parent edge to the old root, which
 * reaches everything. A graph read from storage (or built by a release without this class) has no
 * tree; the first append derives one with a single traversal and reconnects any record that
 * traversal does not reach. That cost is paid once per graph object, not per append. {@link
 * HnswGraph#setEntryNode} discards a tree whose root is no longer the entry, so a caller that moves
 * the entry directly gets a fresh derivation rather than a stale tree.
 *
 * <p>Threading: during a concurrent pass a parent pointer changes only from unattached to {@code
 * p}, while {@code p}'s lock is held, and pruning {@code p}'s list happens under the same lock, so
 * a pruning thread never misses one of its own orphans. Reads from other threads are acquire reads;
 * a stale read can only make a node look unattached, which sends it to the single-threaded
 * fallback. Repairs, re-rooting and derivation run single-threaded after the pass.
 */
final class HnswReachabilityTree {

  private static final VarHandle PARENT = MethodHandles.arrayElementVarHandle(int[].class);
  private static final int DETACHED = -1;

  private final int[] parent;
  private int root;
  // Records whose parent edge a prune dropped since the last repair. Appended under the pruned
  // node's lock by any worker; drained single-threaded.
  private final java.util.concurrent.ConcurrentLinkedQueue<Integer> orphans =
      new java.util.concurrent.ConcurrentLinkedQueue<>();
  // Edges this tree added to the graph (single-threaded phases only). Diagnostic.
  private long edgesAdded;

  private HnswReachabilityTree(int capacity, int root) {
    this.parent = new int[capacity];
    Arrays.fill(parent, DETACHED);
    this.root = root;
    if (root >= 0) {
      parent[root] = root;
    }
  }

  /** A tree for a graph whose only attached record is {@code root}, installed on the graph. */
  static HnswReachabilityTree rootedAt(HnswGraph graph, int root) {
    var tree = new HnswReachabilityTree(graph.capacity(), root);
    graph.reachability(tree);
    return tree;
  }

  /**
   * The graph's tree, deriving it when the graph has none or the entry moved. Derivation traverses
   * the graph once and reconnects every record the traversal misses; the caller must own the graph
   * exclusively.
   */
  static HnswReachabilityTree of(
      HnswGraph graph, RandomAccessVectors vectors, SimilarityFunction metric) {
    HnswReachabilityTree tree = graph.reachability();
    if (tree != null && tree.root == graph.entryNode()) {
      return tree;
    }
    tree = new HnswReachabilityTree(graph.capacity(), graph.entryNode());
    graph.reachability(tree);
    if (graph.entryNode() >= 0) {
      tree.derive(graph, vectors, metric);
    }
    return tree;
  }

  /** Installs a copy on a successor graph holding the same carried records and edges. */
  void copyFor(HnswGraph successor, int carried) {
    var copy = new HnswReachabilityTree(successor.capacity(), root);
    System.arraycopy(parent, 0, copy.parent, 0, carried);
    successor.reachability(copy);
  }

  int root() {
    return root;
  }

  /** Edges added so far to keep records reachable, beyond those insertion itself made. */
  long edgesAdded() {
    return edgesAdded;
  }

  boolean attached(int node) {
    return (int) PARENT.getAcquire(parent, node) != DETACHED;
  }

  /** Whether {@code owner}'s edge to {@code node} is {@code node}'s parent edge. */
  private boolean isChild(int owner, int node) {
    return node != owner && (int) PARENT.getAcquire(parent, node) == owner;
  }

  /**
   * Diversity-prunes {@code owner}'s layer-0 list to {@code maxConn} entries exactly as the
   * selector chooses, recording every record whose parent edge it dropped for {@link #repair}.
   */
  void prune(
      int owner,
      NeighborArray list,
      int maxConn,
      RandomAccessVectors vectors,
      SimilarityFunction metric,
      ExactScoreCache cache,
      NeighborArray scratch) {
    NeighborArray pruned =
        NeighborSelector.selectDiverseWithScratch(
            list, maxConn, vectors, metric, cache, scratch, null, null);
    for (int i = 0; i < list.size(); i++) {
      int node = list.node(i);
      if (isChild(owner, node) && !pruned.contains(node)) {
        recordOrphan(node);
      }
    }
    list.copyFrom(pruned);
  }

  private void recordOrphan(int node) {
    orphans.add(node);
  }

  /**
   * Single-threaded: re-parents every record whose parent edge was pruned since the last call, in
   * ordinal order. A record takes the first attached out-neighbour whose list holds an edge back to
   * it and whose ancestor chain is intact and does not pass through the record. If no such
   * neighbour exists once the other orphans are settled, an edge is re-added at the old parent or
   * the first node below it with room.
   *
   * @return how many edges were added
   */
  int repair(HnswGraph graph, RandomAccessVectors vectors, SimilarityFunction metric) {
    if (orphans.isEmpty()) {
      return 0;
    }
    int[] pending = new int[orphans.size()];
    int count = 0;
    for (Integer node; (node = orphans.poll()) != null; ) {
      if (count == pending.length) pending = Arrays.copyOf(pending, count * 2 + 1);
      pending[count++] = node;
    }
    Arrays.sort(pending, 0, count);
    var unresolved = new java.util.LinkedHashSet<Integer>();
    for (int i = 0; i < count; i++) {
      int node = pending[i];
      int owner = parent[node];
      if (owner != node && !graph.getNeighbors(owner, 0).contains(node)) {
        unresolved.add(node);
      }
    }
    int added = 0;
    while (!unresolved.isEmpty()) {
      boolean progress = false;
      for (var it = unresolved.iterator(); it.hasNext(); ) {
        int node = it.next();
        int replacement = intactInNeighbour(graph, node, unresolved);
        if (replacement >= 0) {
          PARENT.setRelease(parent, node, replacement);
          it.remove();
          progress = true;
        }
      }
      if (!progress) {
        // No orphan left can be re-parented: restore the first one's edge from its parent's
        // subtree. Its own subtree is unreachable from there, so the new edge cannot close a cycle.
        int node = unresolved.iterator().next();
        unresolved.remove(node);
        link(graph, withRoom(graph, parent[node]), node, vectors, metric);
        added++;
      }
    }
    return added;
  }

  /**
   * An out-neighbour of {@code node} that already holds an edge to it and whose parent chain
   * reaches the root without meeting {@code node} or an unresolved orphan, or -1.
   */
  private int intactInNeighbour(HnswGraph graph, int node, java.util.Set<Integer> unresolved) {
    NeighborArray out = graph.getNeighbors(node, 0);
    for (int i = 0; i < out.size(); i++) {
      int candidate = out.node(i);
      if (candidate == node
          || candidate >= graph.size()
          || !attached(candidate)
          || !graph.getNeighbors(candidate, 0).contains(node)) {
        continue;
      }
      if (chainIsIntact(candidate, unresolved, graph.size())) {
        return candidate;
      }
    }
    return -1;
  }

  /** Walks {@code from}'s parent chain; false if it meets an unresolved orphan (or loops). */
  private boolean chainIsIntact(int from, java.util.Set<Integer> unresolved, int limit) {
    int current = from;
    for (int steps = 0; current != root; steps++) {
      if (steps > limit || unresolved.contains(current)) {
        return false;
      }
      current = parent[current];
    }
    return true;
  }

  /** As {@link #prune}, but never removes a parent edge; for the single-threaded repair phases. */
  private void pruneKeeping(
      int owner,
      NeighborArray list,
      int maxConn,
      RandomAccessVectors vectors,
      SimilarityFunction metric,
      ExactScoreCache cache,
      NeighborArray scratch) {
    NeighborArray pruned =
        NeighborSelector.selectDiverseWithScratch(
            list, maxConn, vectors, metric, cache, scratch, null, null);
    for (int i = 0; i < list.size(); i++) {
      int node = list.node(i);
      if (!isChild(owner, node) || pruned.contains(node)) {
        continue;
      }
      pruned.removeAt(lowestNonChild(owner, pruned));
      pruned.insertDistinct(node, list.score(i));
    }
    list.copyFrom(pruned);
  }

  private int lowestNonChild(int owner, NeighborArray list) {
    for (int j = list.size() - 1; j >= 0; j--) {
      if (!isChild(owner, list.node(j))) {
        return j;
      }
    }
    // Unreachable while the capacity invariant holds: children never exceed the list limit.
    throw new IllegalStateException("every entry of node " + owner + " is a parent edge");
  }

  /**
   * Makes {@code owner} the parent of {@code node} if {@code node} has none, {@code owner} is
   * attached, and {@code owner}'s list still holds the backlink after pruning. Call with {@code
   * owner}'s lock held.
   */
  boolean tryAdopt(int owner, NeighborArray ownerList, int node) {
    if (attached(node) || !attached(owner) || !ownerList.contains(node)) {
      return false;
    }
    PARENT.setRelease(parent, node, owner);
    return true;
  }

  /**
   * Single-threaded: gives every unattached record in {@code [from, to)} a parent. A record keeps a
   * backlink it already has from an attached out-neighbour; otherwise one is added to its nearest
   * attached out-neighbour with room, or to the root's subtree if no out-neighbour is attached.
   *
   * @return how many records needed a new edge
   */
  int attachRemaining(
      HnswGraph graph, int from, int to, RandomAccessVectors vectors, SimilarityFunction metric) {
    int pending = 0;
    int[] detached = null;
    for (int node = from; node < to; node++) {
      if (!attached(node)) {
        if (detached == null) detached = new int[to - node];
        detached[pending++] = node;
      }
    }
    int added = 0;
    while (pending > 0) {
      int kept = 0;
      for (int i = 0; i < pending; i++) {
        int node = detached[i];
        int anchor = attachedOutNeighbour(graph, node);
        if (anchor < 0) {
          detached[kept++] = node; // its out-neighbours may attach later in this pass
        } else if (adoptOrLink(graph, node, anchor, vectors, metric)) {
          added++;
        }
      }
      if (kept == pending) {
        // No out-neighbour of any remaining record is attached: hang the first one off the root.
        adoptOrLink(graph, detached[0], root, vectors, metric);
        added++;
        System.arraycopy(detached, 1, detached, 0, --kept);
      }
      pending = kept;
    }
    return added;
  }

  /**
   * The best attached out-neighbour of {@code node} whose list already holds the backlink, else the
   * best attached out-neighbour, else -1.
   */
  private int attachedOutNeighbour(HnswGraph graph, int node) {
    NeighborArray out = graph.getNeighbors(node, 0);
    int first = -1;
    for (int i = 0; i < out.size(); i++) {
      int candidate = out.node(i);
      if (candidate == node || candidate >= graph.size() || !attached(candidate)) continue;
      if (graph.getNeighbors(candidate, 0).contains(node)) return candidate;
      if (first < 0) first = candidate;
    }
    return first;
  }

  /**
   * Attaches {@code node} (which has no children) below {@code anchor}: through an existing edge if
   * there is one, else through a new edge from the first node with room in {@code anchor}'s
   * subtree.
   *
   * @return whether an edge was added
   */
  private boolean adoptOrLink(
      HnswGraph graph,
      int node,
      int anchor,
      RandomAccessVectors vectors,
      SimilarityFunction metric) {
    if (graph.getNeighbors(anchor, 0).contains(node)) {
      PARENT.setRelease(parent, node, anchor);
      return false;
    }
    link(graph, withRoom(graph, anchor), node, vectors, metric);
    return true;
  }

  /** Adds the parent edge {@code owner -> node}; {@code owner} must have room for a child. */
  private void link(
      HnswGraph graph,
      int owner,
      int node,
      RandomAccessVectors vectors,
      SimilarityFunction metric) {
    PARENT.setRelease(parent, node, owner);
    NeighborArray list = graph.getNeighbors(owner, 0);
    if (list.insert(node, score(owner, node, vectors, metric))) {
      edgesAdded++;
    }
    int limit = graph.maxConnections0();
    if (list.size() > limit) {
      pruneKeeping(owner, list, limit, vectors, metric, null, new NeighborArray(limit + 1));
    }
  }

  /**
   * The first node at or below {@code start} in the tree with fewer than {@code 2M} children. A
   * node whose list is all children is passed over for its children; a leaf always has room, so the
   * walk ends inside the subtree.
   */
  private int withRoom(HnswGraph graph, int start) {
    int limit = graph.maxConnections0();
    int[] queue = {start};
    int head = 0;
    int tail = 1;
    while (head < tail) {
      int node = queue[head++];
      NeighborArray list = graph.getNeighbors(node, 0);
      if (children(node, list) < limit) {
        return node;
      }
      if (tail + list.size() > queue.length) {
        queue = Arrays.copyOf(queue, Math.max(queue.length * 2, tail + list.size()));
      }
      for (int i = 0; i < list.size(); i++) {
        queue[tail++] = list.node(i);
      }
    }
    throw new IllegalStateException("no node below " + start + " has room for a child");
  }

  private int children(int owner, NeighborArray list) {
    int count = 0;
    for (int i = 0; i < list.size(); i++) {
      if (isChild(owner, list.node(i))) count++;
    }
    return count;
  }

  /**
   * Single-threaded: makes {@code newRoot}, which must be attached, the root. It gains a parent
   * edge to the old root, so everything the old root reached stays reachable from the new entry.
   *
   * @return whether an edge was added
   */
  boolean reroot(
      HnswGraph graph, int newRoot, RandomAccessVectors vectors, SimilarityFunction metric) {
    int oldRoot = root;
    if (newRoot == oldRoot) {
      return false;
    }
    if (!attached(newRoot)) {
      throw new IllegalStateException("cannot promote unattached node " + newRoot);
    }
    boolean added = false;
    if (graph.getNeighbors(newRoot, 0).contains(oldRoot)) {
      PARENT.setRelease(parent, oldRoot, newRoot);
    } else {
      makeRoom(graph, newRoot, vectors, metric);
      link(graph, newRoot, oldRoot, vectors, metric);
      added = true;
    }
    PARENT.setRelease(parent, newRoot, newRoot);
    root = newRoot;
    return added;
  }

  /**
   * If every entry of {@code owner}'s list is a child, moves its lowest-scoring child under the
   * first node with room in a sibling's subtree. The moved node's edge from {@code owner} stays as
   * an ordinary edge.
   */
  private void makeRoom(
      HnswGraph graph, int owner, RandomAccessVectors vectors, SimilarityFunction metric) {
    NeighborArray list = graph.getNeighbors(owner, 0);
    int limit = graph.maxConnections0();
    if (children(owner, list) < limit) {
      return;
    }
    // A full list of children has limit >= 2 entries, so a sibling exists.
    int moved = list.node(list.size() - 1);
    int target = withRoom(graph, list.node(0));
    link(graph, target, moved, vectors, metric);
  }

  /**
   * Builds the tree of a graph that has none: one breadth-first traversal from the root, then a
   * parent edge for each record it did not reach (and a traversal of what that record reaches).
   *
   * @return how many edges were added
   */
  private int derive(HnswGraph graph, RandomAccessVectors vectors, SimilarityFunction metric) {
    int n = graph.size();
    int limit = graph.maxConnections0();
    for (int node = 0; node < n; node++) {
      // A list filled to the overflow slot by code outside the builders would let the next insert()
      // evict an entry without a prune, and so without recording an orphan. Trim it before the
      // traversal, so whatever the trim strands is reconnected below. Afterwards every layer-0 list
      // holds at most 2M entries, and every builder operation keeps it that way.
      NeighborArray list = graph.getNeighbors(node, 0);
      if (list.size() > limit) {
        list.trim(limit);
      }
    }
    int[] queue = new int[n];
    queue[0] = root;
    int reached = traverse(graph, queue, 0, 1);
    int added = 0;
    for (int node = 0; node < n && reached < n; node++) {
      if (attached(node)) continue;
      int anchor = attachedOutNeighbour(graph, node);
      if (adoptOrLink(graph, node, anchor >= 0 ? anchor : root, vectors, metric)) {
        added++;
      }
      queue[reached] = node;
      reached = traverse(graph, queue, reached, reached + 1);
    }
    return added;
  }

  private int traverse(HnswGraph graph, int[] queue, int head, int tail) {
    int n = graph.size();
    while (head < tail) {
      int node = queue[head++];
      NeighborArray list = graph.getNeighbors(node, 0);
      for (int i = 0; i < list.size(); i++) {
        int next = list.node(i);
        if (next >= 0 && next < n && !attached(next)) {
          PARENT.setRelease(parent, next, node);
          queue[tail++] = next;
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
