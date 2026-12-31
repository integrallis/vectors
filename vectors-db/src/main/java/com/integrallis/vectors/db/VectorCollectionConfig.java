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
package com.integrallis.vectors.db;

import com.integrallis.vectors.core.EmbeddingRecipe;
import com.integrallis.vectors.core.SimilarityFunction;
import java.nio.file.Path;
import java.util.Objects;
import java.util.Optional;

/**
 * Immutable collection configuration. Captured on {@code build()} and persisted in {@code
 * manifest.bin} for on-disk collections.
 *
 * @param dimension fixed vector dimension (must be positive)
 * @param metric similarity function (never null)
 * @param indexType index backend (never null)
 * @param quantizerKind quantizer selector (never null; use {@link QuantizerKind#NONE} if unused)
 * @param autoCommitThreshold if the staging buffer reaches this many documents after an {@code
 *     add}/{@code addAll}, an implicit {@code commit()} runs before the write path returns. Must be
 *     positive. Use {@link Integer#MAX_VALUE} to disable auto-commit entirely (the default).
 * @param storageRoot absolute collection root for persistent mode. When {@code null} the collection
 *     operates as an in-memory-only collection. When non-null, every {@code commit()} writes a new
 *     generation directory under this path via {@link
 *     com.integrallis.vectors.db.storage.GenerationDirectory} and mmaps the result for the next
 *     read snapshot.
 * @param hnswParams HNSW build-time parameters. Must be {@code non-null iff indexType == HNSW}; any
 *     other combination is rejected by the compact constructor.
 * @param vamanaParams Vamana build-time parameters. Must be {@code non-null iff indexType ==
 *     VAMANA}; any other combination is rejected by the compact constructor.
 * @param quantizerParams build-time quantizer parameters. Must be {@code null} when {@code
 *     quantizerKind == NONE}. When non-NONE, may be {@code null} to use defaults. When non-null,
 *     the record type must match the quantizer kind.
 * @param normalizeCosineVectors when {@code false} (the default) and {@link #metric()} is {@link
 *     SimilarityFunction#COSINE}, vectors are stored verbatim and scored with the fused cosine
 *     kernel — a retrieved vector equals the original input. When {@code true}, vectors are
 *     L2-unit-normalized at ingest and the index scores them with {@link
 *     SimilarityFunction#DOT_PRODUCT} — cosine of unit vectors equals their dot product, so this is
 *     rank- and score-identical to cosine while running the cheaper single reduction kernel for a
 *     small (~1-6%) dot-product edge, at the cost of returning normalized (not verbatim) vectors on
 *     retrieval (see {@link #indexMetric()}). Ignored for non-COSINE metrics.
 */
public record VectorCollectionConfig(
    int dimension,
    SimilarityFunction metric,
    IndexType indexType,
    QuantizerKind quantizerKind,
    int autoCommitThreshold,
    Path storageRoot,
    HnswParams hnswParams,
    VamanaParams vamanaParams,
    QuantizerParams quantizerParams,
    IvfParams ivfParams,
    CuVsParams cuvsParams,
    IvfPqParams ivfPqParams,
    boolean normalizeCosineVectors,
    boolean quantizedOnly,
    Optional<EmbeddingRecipe> recipe) {

  /**
   * The 14-component form, without a recipe. Reports {@link Optional#empty()}, which a collection
   * is entitled to: using the store as plain vector storage is a legitimate choice, and one that
   * simply cannot be audited.
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold,
      Path storageRoot,
      HnswParams hnswParams,
      VamanaParams vamanaParams,
      QuantizerParams quantizerParams,
      IvfParams ivfParams,
      CuVsParams cuvsParams,
      IvfPqParams ivfPqParams,
      boolean normalizeCosineVectors,
      boolean quantizedOnly) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        hnswParams,
        vamanaParams,
        quantizerParams,
        ivfParams,
        cuvsParams,
        ivfPqParams,
        normalizeCosineVectors,
        quantizedOnly,
        Optional.empty());
  }

  /**
   * Returns this configuration with an embedding recipe attached.
   *
   * <p>A recipe is <b>immutable once a collection holds vectors</b>: changing it invalidates every
   * vector already stored, so it is a migration and not an update. That immutability is what allows
   * a {@link com.integrallis.vectors.core.Document} to carry a single content hash — every vector
   * in the collection came from this recipe, so a document is stale only if its own content moved.
   */
  public VectorCollectionConfig withRecipe(EmbeddingRecipe attached) {
    Objects.requireNonNull(attached, "recipe");
    if (attached.dimension() != dimension) {
      throw new IllegalArgumentException(
          "recipe dimension "
              + attached.dimension()
              + " does not match collection dimension "
              + dimension
              + ": a recipe that cannot have produced these vectors is worse than none, because it"
              + " would attest to something untrue");
    }
    if (attached.metric() != metric) {
      throw new IllegalArgumentException(
          "recipe metric "
              + attached.metric()
              + " does not match collection metric "
              + metric
              + ": the same vectors scored under a different metric are a different search");
    }
    return new VectorCollectionConfig(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        hnswParams,
        vamanaParams,
        quantizerParams,
        ivfParams,
        cuvsParams,
        ivfPqParams,
        normalizeCosineVectors,
        quantizedOnly,
        Optional.of(attached));
  }

  /**
   * Returns this configuration with its HNSW seed replaced by one recorded in a generation, unless
   * the seed was set explicitly on the builder (#231). A seed carried forward this way is still
   * inherited, so a later generation can replace it again.
   */
  public VectorCollectionConfig withInheritedHnswSeed(long recordedSeed) {
    if (hnswParams == null || hnswParams.seedExplicit() || hnswParams.seed() == recordedSeed) {
      return this;
    }
    return new VectorCollectionConfig(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        new HnswParams(
            hnswParams.m(),
            hnswParams.efConstruction(),
            hnswParams.threads(),
            recordedSeed,
            false,
            hnswParams.deterministicParallel()),
        vamanaParams,
        quantizerParams,
        ivfParams,
        cuvsParams,
        ivfPqParams,
        normalizeCosineVectors,
        quantizedOnly,
        recipe);
  }

  /**
   * 13-arg convenience constructor that defaults {@link #quantizedOnly()} to {@code false} (the
   * full-precision vectors are kept alongside any quantized codes, which is what a queryable
   * collection wants). Preserves the shape of every call site written before {@code quantizedOnly}
   * was added.
   *
   * @param dimension vector width
   * @param metric similarity function
   * @param indexType index backend
   * @param quantizerKind quantizer backend
   * @param autoCommitThreshold staged documents before an implicit commit
   * @param storageRoot persistent storage root, or null for in-memory
   * @param hnswParams HNSW parameters, or null
   * @param vamanaParams Vamana parameters, or null
   * @param quantizerParams quantizer parameters, or null
   * @param ivfParams IVF parameters, or null
   * @param cuvsParams cuVS parameters, or null
   * @param ivfPqParams IVF-PQ parameters, or null
   * @param normalizeCosineVectors whether COSINE vectors are unit-normalized at ingest
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold,
      Path storageRoot,
      HnswParams hnswParams,
      VamanaParams vamanaParams,
      QuantizerParams quantizerParams,
      IvfParams ivfParams,
      CuVsParams cuvsParams,
      IvfPqParams ivfPqParams,
      boolean normalizeCosineVectors) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        hnswParams,
        vamanaParams,
        quantizerParams,
        ivfParams,
        cuvsParams,
        ivfPqParams,
        normalizeCosineVectors,
        false);
  }

  /**
   * Returns {@code true} when vectors should be L2-unit-normalized at ingest/search so the index
   * can score them with {@link SimilarityFunction#DOT_PRODUCT} instead of the true {@link
   * SimilarityFunction#COSINE} kernel. This is exactly {@code metric == COSINE &&
   * normalizeCosineVectors}. For unit vectors {@code cosine == dot}, so the substitution is rank-
   * and score-identical while doing one reduction instead of three. Off by default: the default
   * COSINE path stores vectors verbatim and scores them with the fused cosine kernel.
   */
  public boolean normalizeForCosine() {
    return metric == SimilarityFunction.COSINE && normalizeCosineVectors;
  }

  /**
   * The similarity function the index is actually built and searched with. Returns {@link
   * SimilarityFunction#DOT_PRODUCT} when {@link #normalizeForCosine()} (the stored vectors are
   * unit-length, so dot equals cosine), otherwise the true {@link #metric()}. Public callers that
   * need the collection's declared metric must use {@link #metric()}, which always reports the true
   * metric (e.g. COSINE) regardless of this internal optimization.
   */
  public SimilarityFunction indexMetric() {
    return normalizeForCosine() ? SimilarityFunction.DOT_PRODUCT : metric;
  }

  public VectorCollectionConfig {
    if (dimension <= 0) {
      throw new IllegalArgumentException("dimension must be positive: " + dimension);
    }
    Objects.requireNonNull(metric, "metric must not be null");
    Objects.requireNonNull(indexType, "indexType must not be null");
    Objects.requireNonNull(quantizerKind, "quantizerKind must not be null");
    if (quantizedOnly) {
      if (quantizerKind == QuantizerKind.NONE) {
        throw new IllegalArgumentException(
            "quantizedOnly needs a quantizer: there would be nothing to store");
      }
      if (indexType != IndexType.FLAT) {
        throw new IllegalArgumentException(
            "quantizedOnly is only supported for FLAT collections; "
                + indexType
                + " builds its graph from full-precision vectors, which a quantized-only"
                + " collection does not keep");
      }
      if (storageRoot == null) {
        throw new IllegalArgumentException(
            "quantizedOnly only applies to persistent collections; an in-memory one keeps its"
                + " vectors either way");
      }
    }
    if (autoCommitThreshold <= 0) {
      throw new IllegalArgumentException(
          "autoCommitThreshold must be positive (use Integer.MAX_VALUE to disable): "
              + autoCommitThreshold);
    }
    // storageRoot is intentionally nullable — null = in-memory mode.
    if ((indexType == IndexType.HNSW) != (hnswParams != null)) {
      throw new IllegalArgumentException(
          "hnswParams must be non-null iff indexType == HNSW (indexType="
              + indexType
              + ", hnswParams="
              + (hnswParams == null ? "null" : "set")
              + ")");
    }
    if ((indexType == IndexType.VAMANA) != (vamanaParams != null)) {
      throw new IllegalArgumentException(
          "vamanaParams must be non-null iff indexType == VAMANA (indexType="
              + indexType
              + ", vamanaParams="
              + (vamanaParams == null ? "null" : "set")
              + ")");
    }
    // quantizerParams must be null when quantizerKind is NONE.
    if (quantizerKind == QuantizerKind.NONE && quantizerParams != null) {
      throw new IllegalArgumentException("quantizerParams must be null when quantizerKind is NONE");
    }
    if ((indexType == IndexType.IVF_FLAT) != (ivfParams != null)) {
      throw new IllegalArgumentException(
          "ivfParams must be non-null iff indexType == IVF_FLAT (indexType="
              + indexType
              + ", ivfParams="
              + (ivfParams == null ? "null" : "set")
              + ")");
    }
    if (ivfParams != null
        && ivfParams.harmonyKeyDims() > 0
        && (metric != SimilarityFunction.EUCLIDEAN || ivfParams.harmonyKeyDims() > dimension)) {
      throw new IllegalArgumentException(
          "harmonyKeyDims requires EUCLIDEAN and cannot exceed dimension");
    }
    if ((indexType == IndexType.IVF_PQ) != (ivfPqParams != null)) {
      throw new IllegalArgumentException(
          "ivfPqParams must be non-null iff indexType == IVF_PQ (indexType="
              + indexType
              + ", ivfPqParams="
              + (ivfPqParams == null ? "null" : "set")
              + ")");
    }
    boolean isCuvs = indexType == IndexType.CUVS_BRUTEFORCE || indexType == IndexType.CUVS_CAGRA;
    if (isCuvs != (cuvsParams != null)) {
      throw new IllegalArgumentException(
          "cuvsParams must be non-null iff indexType in {CUVS_BRUTEFORCE, CUVS_CAGRA} (indexType="
              + indexType
              + ", cuvsParams="
              + (cuvsParams == null ? "null" : "set")
              + ")");
    }
    if (indexType == IndexType.CUVS_BRUTEFORCE && !(cuvsParams instanceof CuVsParams.BruteForce)) {
      throw new IllegalArgumentException(
          "indexType CUVS_BRUTEFORCE requires CuVsParams.BruteForce, got "
              + cuvsParams.getClass().getSimpleName());
    }
    if (indexType == IndexType.CUVS_CAGRA && !(cuvsParams instanceof CuVsParams.Cagra)) {
      throw new IllegalArgumentException(
          "indexType CUVS_CAGRA requires CuVsParams.Cagra, got "
              + cuvsParams.getClass().getSimpleName());
    }
    if (isCuvs && storageRoot != null) {
      throw new IllegalArgumentException(
          "CUVS_* index types do not support persistent storage yet (storageRoot must be null)");
    }
    if (isCuvs && quantizerKind != QuantizerKind.NONE) {
      throw new IllegalArgumentException(
          "CUVS_* index types do not support quantization (quantizerKind must be NONE, got "
              + quantizerKind
              + ")");
    }
  }

  /**
   * 12-arg convenience constructor that defaults {@link #normalizeCosineVectors()} to {@code false}
   * (COSINE vectors are stored verbatim and scored with the fused cosine kernel by default;
   * cosine-normalization is opt-in). Preserves the shape of every call site written before {@code
   * normalizeCosineVectors} was added.
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold,
      Path storageRoot,
      HnswParams hnswParams,
      VamanaParams vamanaParams,
      QuantizerParams quantizerParams,
      IvfParams ivfParams,
      CuVsParams cuvsParams,
      IvfPqParams ivfPqParams) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        hnswParams,
        vamanaParams,
        quantizerParams,
        ivfParams,
        cuvsParams,
        ivfPqParams,
        false);
  }

  /**
   * 11-arg convenience constructor that defaults {@link #ivfPqParams()} to {@code null}. Preserves
   * the pre-IVF_PQ canonical shape for call sites written before Session 2 of the IVF-PQ effort.
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold,
      Path storageRoot,
      HnswParams hnswParams,
      VamanaParams vamanaParams,
      QuantizerParams quantizerParams,
      IvfParams ivfParams,
      CuVsParams cuvsParams) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        hnswParams,
        vamanaParams,
        quantizerParams,
        ivfParams,
        cuvsParams,
        null);
  }

  /**
   * 8-arg convenience constructor that defaults {@link #quantizerParams()}, {@link #ivfParams()},
   * {@link #cuvsParams()}, and {@link #ivfPqParams()} to {@code null}.
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold,
      Path storageRoot,
      HnswParams hnswParams,
      VamanaParams vamanaParams) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        hnswParams,
        vamanaParams,
        null,
        null,
        null,
        null);
  }

  /**
   * 7-arg convenience constructor that defaults {@link #vamanaParams()}, {@link
   * #quantizerParams()}, {@link #ivfParams()}, {@link #cuvsParams()}, and {@link #ivfPqParams()} to
   * {@code null}. Throws via the compact constructor if the caller asks for {@link
   * IndexType#VAMANA} without supplying {@link VamanaParams}.
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold,
      Path storageRoot,
      HnswParams hnswParams) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        hnswParams,
        null,
        null,
        null,
        null,
        null);
  }

  /**
   * 6-arg convenience constructor that defaults {@link #hnswParams()}, {@link #vamanaParams()}, and
   * {@link #quantizerParams()} to {@code null}. Suitable for flat-scan collections. Throws via the
   * compact constructor if the caller asks for {@link IndexType#HNSW} or {@link IndexType#VAMANA}
   * without supplying the matching parameter record.
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold,
      Path storageRoot) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        storageRoot,
        null,
        null,
        null,
        null,
        null,
        null);
  }

  /**
   * 5-arg convenience constructor for in-memory, flat-scan collections. Kept for test fixtures that
   * pre-date the IVF_FLAT, CUVS, and IVF_PQ support.
   */
  public VectorCollectionConfig(
      int dimension,
      SimilarityFunction metric,
      IndexType indexType,
      QuantizerKind quantizerKind,
      int autoCommitThreshold) {
    this(
        dimension,
        metric,
        indexType,
        quantizerKind,
        autoCommitThreshold,
        null,
        null,
        null,
        null,
        null,
        null,
        null);
  }

  /**
   * HNSW graph-construction parameters captured on {@code VectorCollection.builder().build()}.
   * {@code M} is persisted inside {@code graph.bin}. {@code seed} is recorded in every generation's
   * manifest, so a reopened collection that omits it builds with the same seed. {@code
   * efConstruction} and {@code threads} are build-time hints that are NOT preserved across a
   * close/reopen, so a reopened collection that triggers another commit will use whichever values
   * the caller sets on the new builder invocation.
   *
   * <p><b>What the seed guarantees.</b> The seed fixes the random level of every node, and it fixes
   * the level draws of every append. A full build with {@code threads == 1} (or auto with fewer
   * than 10,000 vectors) is then a pure function of the seed, the vectors in ordinal order, {@code
   * M}, {@code efConstruction}, the metric and the similarity kernel's floating-point results: two
   * such builds produce the same adjacency on every layer and the same entry point. A parallel
   * build ({@code threads > 1}, or auto at 10,000 vectors or more) uses the same levels and entry
   * point, but its edges depend on thread scheduling and are not reproducible.
   *
   * @param m max connections per upper layer (must be positive)
   * @param efConstruction beam width during construction (must be {@code >= m})
   * @param threads worker threads for graph construction. {@code 0} means auto (parallel across all
   *     cores for large builds, single-threaded for small ones); explicit values must be {@code >=
   *     1}, where {@code 1} forces deterministic single-threaded construction.
   * @param seed random seed for node levels in full builds and appends
   * @param seedExplicit whether the seed was set explicitly ({@code hnswSeed}). An inherited seed
   *     (the default, or one read from a generation) follows the newest generation the collection
   *     opens or refreshes to; an explicit one is kept and recorded by the next commit.
   * @param deterministicParallel whether builds and appends use batch-synchronous construction
   *     (#274), whose graph depends on the seed and the data but not on {@code threads}
   */
  public record HnswParams(
      int m,
      int efConstruction,
      int threads,
      long seed,
      boolean seedExplicit,
      boolean deterministicParallel) {

    /**
     * Seed used when none is given. It is the constant appends have always drawn levels from, so a
     * collection that never sets a seed appends exactly as it did before seeds were configurable.
     */
    public static final long DEFAULT_SEED = com.integrallis.vectors.hnsw.HnswIndex.DEFAULT_SEED;

    public HnswParams {
      if (m <= 0) {
        throw new IllegalArgumentException("M must be positive: " + m);
      }
      if (efConstruction < m) {
        throw new IllegalArgumentException(
            "efConstruction (" + efConstruction + ") must be >= M (" + m + ")");
      }
      if (threads < 0) {
        throw new IllegalArgumentException("threads must be >= 0 (0 = auto): " + threads);
      }
    }

    /** Constructor with the lock-based parallel construction. */
    public HnswParams(int m, int efConstruction, int threads, long seed, boolean seedExplicit) {
      this(m, efConstruction, threads, seed, seedExplicit, false);
    }

    /** Constructor with an explicit seed. */
    public HnswParams(int m, int efConstruction, int threads, long seed) {
      this(m, efConstruction, threads, seed, true);
    }

    /** Convenience constructor using {@link #DEFAULT_SEED} as an inherited seed. */
    public HnswParams(int m, int efConstruction, int threads) {
      this(m, efConstruction, threads, DEFAULT_SEED, false);
    }

    /** Convenience constructor defaulting to single-threaded (deterministic) construction. */
    public HnswParams(int m, int efConstruction) {
      this(m, efConstruction, 1);
    }
  }

  /**
   * Vamana graph-construction parameters captured on {@code VectorCollection.builder().build()}.
   * Only {@code maxDegree} is persisted on disk (inside {@code graph.bin}'s header); {@code
   * searchListSize}, {@code alpha}, and {@code seed} are all build-time hints that are NOT
   * preserved across a close/reopen, so a reopened collection that triggers another commit will use
   * whichever values the caller sets on the new builder invocation.
   *
   * <p>Naming mirrors the Vamana paper: {@code R} = maxDegree, {@code L} = searchListSize, {@code
   * alpha} is the robust-pruner diversity parameter (must be {@code >= 1.0}). {@code seed} drives
   * {@code VamanaGraphBuilder}'s random initialization so consecutive commits with the same data
   * produce byte-identical graphs.
   *
   * @param maxDegree Vamana {@code R} — max out-degree after robust pruning (must be positive)
   * @param searchListSize Vamana {@code L} — beam width during construction (must be {@code >=
   *     maxDegree})
   * @param alpha diversity parameter (must be {@code >= 1.0}; the Vamana default is {@code 1.2})
   * @param seed random seed for deterministic construction
   * @param threads worker thread count for graph construction (must be {@code >= 1}). Values {@code
   *     > 1} engage {@code ConcurrentVamanaGraphBuilder}; the default {@code 1} preserves byte
   *     identical, deterministic output.
   */
  public record VamanaParams(
      int maxDegree, int searchListSize, float alpha, long seed, int threads) {
    public VamanaParams {
      if (maxDegree <= 0) {
        throw new IllegalArgumentException("maxDegree must be positive: " + maxDegree);
      }
      if (searchListSize < maxDegree) {
        throw new IllegalArgumentException(
            "searchListSize (" + searchListSize + ") must be >= maxDegree (" + maxDegree + ")");
      }
      if (alpha < 1.0f) {
        throw new IllegalArgumentException("alpha must be >= 1.0: " + alpha);
      }
      if (threads < 1) {
        throw new IllegalArgumentException("threads must be >= 1: " + threads);
      }
    }

    /** Convenience constructor defaulting to single-threaded (deterministic) construction. */
    public VamanaParams(int maxDegree, int searchListSize, float alpha, long seed) {
      this(maxDegree, searchListSize, alpha, seed, 1);
    }
  }

  /**
   * IVF_FLAT build and search parameters.
   *
   * @param k number of clusters (must be positive)
   * @param nprobe number of clusters to probe during search (must be in [1, k])
   * @param maxIter maximum K-Means iterations (must be positive)
   * @param gamma SOAR spill ratio in [0, 1] (0 = no spill)
   * @param soar enable SOAR-style cluster spill during search
   * @param seed RNG seed for K-Means++ initialisation
   * @param harmonyKeyDims high-variance dimensions for EUCLIDEAN pruning; 0 disables it
   */
  public record IvfParams(
      int k, int nprobe, int maxIter, float gamma, boolean soar, long seed, int harmonyKeyDims) {
    public IvfParams {
      if (harmonyKeyDims < 0)
        throw new IllegalArgumentException("harmonyKeyDims must be nonnegative");
      if (k <= 0) throw new IllegalArgumentException("k must be positive: " + k);
      if (nprobe <= 0 || nprobe > k)
        throw new IllegalArgumentException("nprobe must be in [1, k]: " + nprobe);
      if (maxIter <= 0) throw new IllegalArgumentException("maxIter must be positive: " + maxIter);
      if (gamma < 0f || gamma > 1f)
        throw new IllegalArgumentException("gamma must be in [0, 1]: " + gamma);
    }

    /**
     * Default: nprobe = max(1, k/4), maxIter = 50, no SOAR, seed = 42.
     *
     * <p>Through 0.1.35 {@code BuoyIndex} ran a fixed 50 Lloyd iterations and ignored this value;
     * 0.1.36 honours it, so the default moves from the never-applied 30 to the 50 that every
     * collection was actually built with. Default behaviour is unchanged; an explicit {@code
     * ivfMaxIter} now takes effect.
     */
    public static IvfParams defaults(int k) {
      return new IvfParams(k, Math.max(1, k / 4), 50, 0f, false, 42L, 0);
    }
  }

  /**
   * IVF-PQ build and search parameters. Extends {@link IvfParams} with product-quantisation
   * settings (subspaces, per-subspace clusters, anisotropic threshold) and a search-time {@code
   * rescoreFactor} that controls the width of the wide candidate heap re-ranked against
   * full-precision vectors.
   *
   * @param k number of IVF clusters (must be positive)
   * @param nprobe number of clusters to probe during search (must be in {@code [1, k]})
   * @param maxIter maximum K-Means iterations (must be positive)
   * @param gamma SOAR spill ratio in {@code [0, 1]} (0 = no spill)
   * @param soar enable SOAR-style cluster spill during IVF search
   * @param seed RNG seed for K-Means++ initialisation
   * @param pqSubspaces number of PQ sub-vectors M (must be positive; must divide dimension)
   * @param pqClusters centroids per subspace Ks (must be in {@code [2, 256]})
   * @param pqAnisotropicThreshold anisotropic threshold for the coordinate-descent encoder; use
   *     {@code -1f} for unweighted (standard) PQ
   * @param rescoreFactor multiplier applied to {@code k} to size the wide candidate heap before
   *     full-precision rescoring (must be {@code >= 1}; {@code 1} disables rescoring)
   */
  public record IvfPqParams(
      int k,
      int nprobe,
      int maxIter,
      float gamma,
      boolean soar,
      long seed,
      int pqSubspaces,
      int pqClusters,
      float pqAnisotropicThreshold,
      int rescoreFactor) {
    public IvfPqParams {
      if (k <= 0) throw new IllegalArgumentException("k must be positive: " + k);
      if (nprobe <= 0 || nprobe > k)
        throw new IllegalArgumentException("nprobe must be in [1, k]: " + nprobe);
      if (maxIter <= 0) throw new IllegalArgumentException("maxIter must be positive: " + maxIter);
      if (gamma < 0f || gamma > 1f)
        throw new IllegalArgumentException("gamma must be in [0, 1]: " + gamma);
      if (pqSubspaces <= 0)
        throw new IllegalArgumentException("pqSubspaces must be positive: " + pqSubspaces);
      if (pqClusters < 2 || pqClusters > 256)
        throw new IllegalArgumentException("pqClusters must be in [2, 256]: " + pqClusters);
      if (pqAnisotropicThreshold != -1f
          && (pqAnisotropicThreshold < 0f || pqAnisotropicThreshold > 1f))
        throw new IllegalArgumentException(
            "pqAnisotropicThreshold must be -1 (unweighted) or in [0, 1]: "
                + pqAnisotropicThreshold);
      if (rescoreFactor < 1)
        throw new IllegalArgumentException("rescoreFactor must be >= 1: " + rescoreFactor);
    }
  }

  /**
   * NVIDIA cuVS index-build parameters. Sealed so {@link VectorCollectionConfig}'s compact
   * constructor can enforce a one-to-one mapping between {@link IndexType#CUVS_BRUTEFORCE}/{@link
   * IndexType#CUVS_CAGRA} and the variant carried here.
   */
  public sealed interface CuVsParams permits CuVsParams.BruteForce, CuVsParams.Cagra {

    /**
     * GPU brute-force parameters. {@link IndexType#CUVS_BRUTEFORCE} scores every query against
     * every vector on the GPU; no tunables are needed today.
     */
    record BruteForce() implements CuVsParams {
      public static BruteForce defaults() {
        return new BruteForce();
      }
    }

    /**
     * CAGRA graph index parameters.
     *
     * @param graphDegree degree of the final graph (must be positive; FAISS-equivalent to M)
     * @param intermediateGraphDegree degree of the intermediate graph used during build (must be
     *     {@code >= graphDegree})
     * @param itopkSize candidate-list size during search (must be positive; FAISS-equivalent to
     *     efSearch)
     * @param maxIterations max refinement iterations during search (0 = library default)
     */
    record Cagra(int graphDegree, int intermediateGraphDegree, int itopkSize, int maxIterations)
        implements CuVsParams {
      public Cagra {
        if (graphDegree <= 0) {
          throw new IllegalArgumentException("graphDegree must be positive: " + graphDegree);
        }
        if (intermediateGraphDegree < graphDegree) {
          throw new IllegalArgumentException(
              "intermediateGraphDegree ("
                  + intermediateGraphDegree
                  + ") must be >= graphDegree ("
                  + graphDegree
                  + ")");
        }
        if (itopkSize <= 0) {
          throw new IllegalArgumentException("itopkSize must be positive: " + itopkSize);
        }
        if (maxIterations < 0) {
          throw new IllegalArgumentException("maxIterations must be >= 0: " + maxIterations);
        }
      }

      /** Default: graphDegree=32, intermediateGraphDegree=64, itopkSize=64, maxIterations=0. */
      public static Cagra defaults() {
        return new Cagra(32, 64, 64, 0);
      }
    }
  }
}
