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
package com.integrallis.vectors.db.index;

import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder;
import com.integrallis.vectors.hnsw.HnswGraph;
import com.integrallis.vectors.hnsw.HnswGraphMerger;
import com.integrallis.vectors.hnsw.HnswIndex;
import com.integrallis.vectors.hnsw.InMemoryVectors;
import com.integrallis.vectors.hnsw.SearchResult;
import com.integrallis.vectors.quantization.CompressedVectors;
import java.util.Objects;
import java.util.function.IntPredicate;

/**
 * {@link IndexSpi} backed by an on-heap {@link HnswIndex}. Used by {@link
 * com.integrallis.vectors.db.VectorCollection} when {@code indexType == HNSW} in both in-memory
 * mode and as the staging builder during persistent commits (the commit pipeline calls {@link
 * #build(float[][], SimilarityFunction)} to construct a fresh graph from the successor vector
 * matrix, extracts the resulting {@link HnswGraph} via {@link #graph()}, and serializes it to
 * {@code graph.bin}).
 *
 * <p><b>Rebuild-on-commit.</b> Every call to {@link #build(float[][], SimilarityFunction)}
 * reconstructs the graph from scratch. This mirrors the flat-scan precedent ({@link
 * FlatScanAdapter#build}) and keeps the commit pipeline uniform — there is no incremental insertion
 * path. The caller guarantees that concurrent searches never overlap with a rebuild (enforced by
 * {@link com.integrallis.vectors.db.VectorCollection} via its writer lock).
 *
 * <p><b>Empty inputs.</b> {@link HnswIndex} cannot be built from zero vectors. When {@link
 * #build(float[][], SimilarityFunction)} receives an empty array, the adapter records the empty
 * state and {@link #search(float[], int, int, float) search} returns an empty {@link
 * SearchOutcome}. This is the "bootstrap" case used by {@link
 * com.integrallis.vectors.db.VectorCollection}'s in-memory open.
 *
 * <p><b>Thread-safety.</b> {@link HnswIndex} is thread-safe for concurrent search (its internal
 * {@code ThreadLocal<HnswSearcher>} pool). Construction is single-threaded when {@code buildThreads
 * == 1} and parallel when {@code buildThreads > 1}; in either mode this adapter does not support
 * concurrent {@link #build} calls. {@link #search} is thread-safe.
 */
public final class HnswIndexAdapter implements IndexSpi {

  /**
   * Minimum vector count at which an auto ({@code buildThreads == 0}) build goes parallel. Below
   * this, single-threaded construction is both fast enough and deterministic; the parallel
   * scheduler's overhead only pays off on larger graphs. HNSW build is distance-bound and scales
   * near-linearly with cores, so large builds default to all available processors.
   */
  private static final int PARALLEL_BUILD_MIN_SIZE = 10_000;

  private final int maxConnections;
  private final int efConstruction;
  private final int buildThreads;

  /**
   * Seed for node levels. A full build uses it as is; {@link #appendFrom} uses {@code seed ^
   * firstNewOrdinal}, so appending the same vectors to the same graph twice yields the same graph.
   */
  private final long seed;

  /** Whether builds and appends use batch-synchronous construction (#274). */
  private final boolean deterministicParallel;

  // Null until build() is called, or if build() was called with an empty vector array.
  private HnswIndex index;
  private int dimension;
  private int size;

  /**
   * Creates a new adapter with the given HNSW build parameters and a single-threaded
   * (deterministic) graph builder.
   *
   * @param maxConnections HNSW {@code M} (must be positive)
   * @param efConstruction beam width during construction (must be {@code >= maxConnections})
   * @throws IllegalArgumentException if either argument violates the contract
   */
  public HnswIndexAdapter(int maxConnections, int efConstruction) {
    this(maxConnections, efConstruction, 1);
  }

  /**
   * Creates a new adapter with the given HNSW build parameters and parallelism for graph
   * construction. Values {@code > 1} route through {@link
   * com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder}.
   *
   * @param maxConnections HNSW {@code M} (must be positive)
   * @param efConstruction beam width during construction (must be {@code >= maxConnections})
   * @param buildThreads worker threads for construction. {@code 0} = auto (resolved in {@link
   *     #build} to all cores for large graphs, single-threaded for small); explicit values must be
   *     {@code >= 1}
   * @throws IllegalArgumentException if any argument violates the contract
   */
  public HnswIndexAdapter(int maxConnections, int efConstruction, int buildThreads) {
    this(
        maxConnections,
        efConstruction,
        buildThreads,
        com.integrallis.vectors.db.VectorCollectionConfig.HnswParams.DEFAULT_SEED);
  }

  /**
   * Creates a new adapter with an explicit seed for node levels.
   *
   * <p>With {@code buildThreads == 1} (or auto below 10,000 vectors) two builds of the same vectors
   * with the same seed produce the same graph on the same library version. A parallel build shares
   * their levels and entry point but not their edges.
   *
   * @param maxConnections HNSW {@code M} (must be positive)
   * @param efConstruction beam width during construction (must be {@code >= maxConnections})
   * @param buildThreads worker threads for construction; {@code 0} = auto
   * @param seed seed for node levels in full builds and appends
   * @throws IllegalArgumentException if any argument violates the contract
   */
  public HnswIndexAdapter(int maxConnections, int efConstruction, int buildThreads, long seed) {
    this(maxConnections, efConstruction, buildThreads, seed, false);
  }

  /**
   * Creates a new adapter, optionally with batch-synchronous construction (#274), whose graph does
   * not depend on {@code buildThreads}.
   *
   * @param maxConnections HNSW {@code M} (must be positive)
   * @param efConstruction beam width during construction (must be {@code >= maxConnections})
   * @param buildThreads worker threads for construction; {@code 0} = auto
   * @param seed seed for node levels in full builds and appends
   * @param deterministicParallel whether to use batch-synchronous construction
   * @throws IllegalArgumentException if any argument violates the contract
   */
  public HnswIndexAdapter(
      int maxConnections,
      int efConstruction,
      int buildThreads,
      long seed,
      boolean deterministicParallel) {
    if (maxConnections <= 0) {
      throw new IllegalArgumentException("maxConnections must be positive: " + maxConnections);
    }
    if (efConstruction < maxConnections) {
      throw new IllegalArgumentException(
          "efConstruction ("
              + efConstruction
              + ") must be >= maxConnections ("
              + maxConnections
              + ")");
    }
    if (buildThreads < 0) {
      throw new IllegalArgumentException("buildThreads must be >= 0 (0 = auto): " + buildThreads);
    }
    this.maxConnections = maxConnections;
    this.efConstruction = efConstruction;
    this.buildThreads = buildThreads;
    this.seed = seed;
    this.deterministicParallel = deterministicParallel;
  }

  @Override
  public void build(float[][] vectors, SimilarityFunction metric) {
    Objects.requireNonNull(vectors, "vectors must not be null");
    Objects.requireNonNull(metric, "metric must not be null");
    this.size = vectors.length;
    this.dimension = vectors.length == 0 ? 0 : vectors[0].length;
    if (vectors.length == 0) {
      // HnswIndex rejects empty input in its builder. Record the empty state and short-circuit
      // search() below — matches the bootstrap path for an empty persistent/in-memory collection.
      // The metric is captured inside HnswIndex at build time; we don't need to retain a copy.
      this.index = null;
      return;
    }
    // Resolve auto (buildThreads == 0): parallel across all cores for large graphs, single-threaded
    // (deterministic) for small ones. HNSW build is ~76% distance computation (JFR-measured) and
    // parallelizes near-linearly, so large builds default to every available processor.
    int resolvedThreads =
        buildThreads == 0
            ? (vectors.length >= PARALLEL_BUILD_MIN_SIZE
                ? Runtime.getRuntime().availableProcessors()
                : 1)
            : buildThreads;
    this.index =
        HnswIndex.builder(vectors, metric)
            .maxConnections(maxConnections)
            .efConstruction(efConstruction)
            .parallelism(resolvedThreads)
            .seed(seed)
            .deterministicParallel(deterministicParallel)
            .build();
  }

  @Override
  public SearchOutcome search(float[] query, int k, int searchListSize, float overQueryFactor) {
    Objects.requireNonNull(query, "query must not be null");
    if (k <= 0) {
      throw new IllegalArgumentException("k must be positive: " + k);
    }
    if (size == 0 || index == null) {
      return new SearchOutcome(new int[0], new float[0]);
    }
    if (query.length != dimension) {
      throw new IllegalArgumentException(
          "Query dimension " + query.length + " does not match index dimension " + dimension);
    }
    // efSearch must be >= k (HnswSearcher contract). searchListSize is the caller-supplied beam
    // width hint — we honor it but clamp to the floor of k.
    int efSearch = Math.max(searchListSize, k);
    SearchResult result;
    if (overQueryFactor > 1.0f && index.isQuantizationEnabled()) {
      // Two-pass: coarse quantized pass + full-precision rescore.
      result = index.searchTwoPass(query, k, efSearch, overQueryFactor);
    } else {
      // Single-pass full-precision search.
      result = index.search(query, k, efSearch);
    }
    return new SearchOutcome(result.nodeIds(), result.scores());
  }

  /**
   * Multi-start parallel variant: routes through {@link HnswIndex#searchMultiStart} when {@code
   * searchMultiStart > 1}. Falls back to the single-start 4-arg {@link #search} path when {@code
   * searchMultiStart <= 1} or when quantized two-pass is active.
   */
  @Override
  public SearchOutcome search(
      float[] query, int k, int searchListSize, float overQueryFactor, int searchMultiStart) {
    Objects.requireNonNull(query, "query must not be null");
    if (k <= 0) {
      throw new IllegalArgumentException("k must be positive: " + k);
    }
    if (searchMultiStart <= 1) {
      return search(query, k, searchListSize, overQueryFactor);
    }
    if (size == 0 || index == null) {
      return new SearchOutcome(new int[0], new float[0]);
    }
    if (query.length != dimension) {
      throw new IllegalArgumentException(
          "Query dimension " + query.length + " does not match index dimension " + dimension);
    }
    if (overQueryFactor > 1.0f && index.isQuantizationEnabled()) {
      // Phase 1 does not combine two-pass rescore + multi-start; fall back to single-start.
      return search(query, k, searchListSize, overQueryFactor);
    }
    int efSearch = Math.max(searchListSize, k);
    SearchResult result = index.searchMultiStart(query, k, efSearch, searchMultiStart);
    return new SearchOutcome(result.nodeIds(), result.scores());
  }

  /**
   * ACORN-style pre-filtered search: delegates to {@link HnswIndex#searchFiltered} so the beam
   * search navigates non-matching nodes but only collects matching results.
   */
  @Override
  public SearchOutcome searchWithPredicate(
      float[] query, int k, int searchListSize, float overQueryFactor, IntPredicate predicate) {
    Objects.requireNonNull(query, "query must not be null");
    Objects.requireNonNull(predicate, "predicate must not be null");
    if (k <= 0) throw new IllegalArgumentException("k must be positive: " + k);
    if (size == 0 || index == null) return new SearchOutcome(new int[0], new float[0]);
    if (query.length != dimension) {
      throw new IllegalArgumentException(
          "Query dimension " + query.length + " does not match index dimension " + dimension);
    }
    int efSearch = Math.max(searchListSize, k);
    SearchResult result = index.searchFiltered(query, k, efSearch, predicate);
    return new SearchOutcome(result.nodeIds(), result.scores());
  }

  @Override
  public int size() {
    return size;
  }

  @Override
  public void close() {
    // No resources to release — the underlying HnswIndex holds only on-heap state.
  }

  /**
   * Attaches compressed vectors for two-pass quantized search. When active, {@link #search} with
   * {@code overQueryFactor > 1.0f} delegates to {@link HnswIndex#searchTwoPass}, which runs a
   * coarse quantized first pass followed by a full-precision rescore on the top candidates.
   *
   * @param compressed the compressed vectors produced by a quantizer's {@code encodeAll}
   * @throws IllegalStateException if this adapter has not been built yet
   */
  public void enableQuantization(CompressedVectors compressed) {
    Objects.requireNonNull(compressed, "compressed must not be null");
    if (index == null) {
      throw new IllegalStateException("Cannot enable quantization on an unbuilt or empty adapter");
    }
    index.enableQuantization(compressed);
  }

  /**
   * Returns the underlying {@link HnswGraph}, or {@code null} if this adapter has not been built
   * yet or was built from an empty vector array. Used exclusively by the persistent commit pipeline
   * in {@code VectorCollectionImpl} to extract the graph for serialization via {@code
   * HnswGraphCodec.encode}. Callers must not mutate the returned graph.
   */
  public HnswGraph graph() {
    return index == null ? null : index.graph();
  }

  /**
   * Merges the old HNSW graph into a new index by remapping surviving nodes and repairing
   * under-connected ones, without full reconstruction (IGTM compact path).
   *
   * <p>This is the incremental alternative to {@link #build(float[][], SimilarityFunction)} used by
   * {@code VectorCollectionImpl.compactInMemory} when a pre-existing graph is available. The cost
   * is O(N' · M · d) for edge remapping plus O(R · ef · M) for repair, where R is the number of
   * under-connected nodes after deletion. Both are substantially cheaper than O(N' · log N' · M ·
   * d) for a full rebuild when the deletion fraction is small.
   *
   * @param old the pre-compaction HNSW graph
   * @param newVectors dense array of surviving vectors indexed by new ordinal
   * @param oldToNew mapping: {@code oldToNew[oldOrdinal]} = new ordinal, or {@code -1} if deleted
   * @param metric similarity function (must match the one used to build {@code old})
   */
  public void mergeFrom(
      HnswGraph old, float[][] newVectors, int[] oldToNew, SimilarityFunction metric) {
    Objects.requireNonNull(old, "old must not be null");
    Objects.requireNonNull(newVectors, "newVectors must not be null");
    Objects.requireNonNull(oldToNew, "oldToNew must not be null");
    Objects.requireNonNull(metric, "metric must not be null");
    this.size = newVectors.length;
    this.dimension = newVectors.length == 0 ? 0 : newVectors[0].length;
    if (newVectors.length == 0) {
      this.index = null;
      return;
    }
    HnswGraph merged =
        HnswGraphMerger.merge(old, newVectors, oldToNew, metric, maxConnections, efConstruction);
    if (merged == null) {
      this.index = null;
      return;
    }
    this.index = HnswIndex.ofPrebuilt(merged, new InMemoryVectors(newVectors), metric);
  }

  /**
   * Extends {@code old} with the vectors appended after it, rather than rebuilding the graph.
   *
   * <p>This is the append counterpart to {@link #mergeFrom}: ordinals {@code [0, firstNewOrdinal)}
   * keep their edges from {@code old}, and the vectors beyond that are inserted through the
   * ordinary HNSW insertion path. Used by the commit pipeline when a generation only adds
   * documents, which turns an ingest committed in K batches from K full builds into one build plus
   * K appends.
   *
   * @param old the previous generation's graph; {@code old.size()} must equal {@code
   *     firstNewOrdinal}
   * @param allVectors every vector, old ordinals first, appended ones after
   * @param firstNewOrdinal the first appended ordinal
   *     <p>{@code old} is always a graph this adapter built and kept in memory — an in-memory
   *     collection never serialises its graph — so its neighbour scores are real and need no
   *     recomputation.
   * @param metric similarity function; must match the one {@code old} was built with
   */
  public void appendFrom(
      HnswGraph old, float[][] allVectors, int firstNewOrdinal, SimilarityFunction metric) {
    Objects.requireNonNull(old, "old must not be null");
    Objects.requireNonNull(allVectors, "allVectors must not be null");
    Objects.requireNonNull(metric, "metric must not be null");
    this.size = allVectors.length;
    this.dimension = allVectors.length == 0 ? 0 : allVectors[0].length;
    if (allVectors.length == 0) {
      this.index = null;
      return;
    }
    int resolvedThreads =
        buildThreads == 0
            ? (allVectors.length >= PARALLEL_BUILD_MIN_SIZE
                ? Runtime.getRuntime().availableProcessors()
                : 1)
            : buildThreads;
    InMemoryVectors vectors = new InMemoryVectors(allVectors);
    HnswGraph appended =
        ConcurrentHnswGraphBuilder.create(
                maxConnections, efConstruction, vectors, metric, seed ^ firstNewOrdinal)
            .deterministic(deterministicParallel)
            .append(old, firstNewOrdinal, resolvedThreads, /* scoresAreReal= */ true);
    if (appended == null) {
      this.index = null;
      return;
    }
    this.index = HnswIndex.ofPrebuilt(appended, vectors, metric);
  }

  /** Returns the HNSW {@code M} parameter this adapter was configured with. */
  public int maxConnections() {
    return maxConnections;
  }

  /** Returns the HNSW {@code efConstruction} parameter this adapter was configured with. */
  public int efConstruction() {
    return efConstruction;
  }

  /** Returns the number of worker threads used during graph construction. */
  public int buildThreads() {
    return buildThreads;
  }

  /** Returns the seed for node levels this adapter was configured with. */
  public long seed() {
    return seed;
  }
}
