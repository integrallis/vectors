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
import com.integrallis.vectors.db.cache.QvCache;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.nio.file.Path;

/**
 * Fluent builder for {@link VectorCollection}.
 *
 * <p>Required settings: {@link #dimension(int)} and {@link #metric(SimilarityFunction)}. {@link
 * #build()} throws {@link IllegalStateException} if either is unset.
 *
 * <p>Supports {@link IndexType#FLAT}, {@link IndexType#HNSW}, {@link IndexType#VAMANA}, {@link
 * IndexType#IVF_FLAT}, and {@link IndexType#IVF_PQ} with supported quantizers in either in-memory
 * mode (no {@link #storagePath(Path)}) or persistent mmap-backed mode (absolute {@code
 * storagePath}).
 */
public final class VectorCollectionBuilder {

  /** HNSW {@code M} parameter default. Matches the HnswIndex.Builder default. */
  public static final int DEFAULT_HNSW_M = 16;

  /** HNSW {@code efConstruction} parameter default. Matches the HnswIndex.Builder default. */
  public static final int DEFAULT_HNSW_EF_CONSTRUCTION = 200;

  /**
   * HNSW build-time thread count default. {@code 0} = auto: large builds construct in parallel
   * across all cores via {@link com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder}, while
   * small builds stay single-threaded. Call {@link #hnswBuildThreads(int)} with {@code 1} to force
   * deterministic (bit-exact reproducible) single-threaded construction, or a specific count to pin
   * parallelism.
   */
  public static final int DEFAULT_HNSW_BUILD_THREADS = 0;

  /**
   * HNSW graph seed used when {@link #hnswSeed(long)} is not called and the collection has none
   * recorded. A fixed constant, so a single-threaded build is reproducible on the default path;
   * through 0.1.52 a full build seeded itself from {@code System.nanoTime()}.
   */
  public static final long DEFAULT_HNSW_SEED = VectorCollectionConfig.HnswParams.DEFAULT_SEED;

  /**
   * Vamana build-time thread count default. Defaults to {@code 1} (deterministic, single-threaded)
   * so the graph encoding is bit-exact reproducible; call {@link #vamanaBuildThreads(int)} to opt
   * in to parallel construction via {@code ConcurrentVamanaGraphBuilder}.
   */
  public static final int DEFAULT_VAMANA_BUILD_THREADS = 1;

  /** Vamana {@code R} (maxDegree) parameter default. Matches the VamanaIndex.Builder default. */
  public static final int DEFAULT_VAMANA_R = 64;

  /**
   * Vamana {@code L} (searchListSize) parameter default. Matches the VamanaIndex.Builder default.
   */
  public static final int DEFAULT_VAMANA_L = 128;

  /** Vamana {@code alpha} parameter default. Matches the VamanaIndex.Builder default. */
  public static final float DEFAULT_VAMANA_ALPHA = 1.2f;

  /** Default PQ number of clusters per subspace. */
  public static final int DEFAULT_PQ_CLUSTERS = 256;

  /** Default RaBitQ random seed. */
  public static final long DEFAULT_RABIT_SEED = 42L;

  /** Default Extended RaBitQ magnitude bit-width (matches full-precision recall, compact). */
  public static final int DEFAULT_EXTRABIT_BITS = 4;

  /** Default Extended RaBitQ rotation seed. */
  public static final long DEFAULT_EXTRABIT_SEED = 42L;

  /** Default TurboQuant per-coordinate bit-width. */
  public static final int DEFAULT_TURBO_BITS = 8;

  /** Default TurboQuant rotation seed. */
  public static final long DEFAULT_TURBO_SEED = 42L;

  /**
   * Default TurboQuant mode: the unbiased two-stage TurboQuant_prod (MSE + QJL residual), the
   * paper's recommended variant for nearest-neighbour search.
   */
  public static final boolean DEFAULT_TURBO_UNBIASED = true;

  /**
   * Default number of most-recent generations the background-compaction daemon retains on disk (the
   * crash-recovery walk-back window). Older retired generations are reclaimed once unreferenced.
   */
  public static final int DEFAULT_RETAIN_GENERATIONS = 2;

  /** Default IVF number of clusters (K). */
  public static final int DEFAULT_IVF_K = 16;

  /** Default IVF probe count. */
  public static final int DEFAULT_IVF_NPROBE = 4;

  /** Default IVF KMeans max iterations. */
  public // 50, not 30: BuoyIndex ran a fixed 50 iterations through 0.1.35 and ignored this value;
  // honouring it
  // from 0.1.36 must not change what every collection was built with (see CHANGELOG 0.1.36).
  static final int DEFAULT_IVF_MAX_ITER = 50;

  /** Default IVF KMeans seed. */
  public static final long DEFAULT_IVF_SEED = 42L;

  /**
   * Default Vamana graph-construction seed. Stable across runs so the documented byte-identical
   * graphs property holds on the default path — the previous default of {@code System.nanoTime()}
   * silently broke reproducibility for every build that did not explicitly call {@link
   * #vamanaSeed(long)}.
   */
  public static final long DEFAULT_VAMANA_SEED = 42L;

  private Integer dimension;
  private SimilarityFunction metric;
  private boolean normalizeCosineVectors = false;
  private IndexType indexType = IndexType.FLAT;
  private QuantizerKind quantizerKind = QuantizerKind.NONE;
  private boolean quantizedOnly;
  private int autoCommitThreshold = Integer.MAX_VALUE;
  private Path storageRoot;
  private int hnswM = DEFAULT_HNSW_M;
  private int hnswEfConstruction = DEFAULT_HNSW_EF_CONSTRUCTION;
  private int hnswBuildThreads = DEFAULT_HNSW_BUILD_THREADS;
  private Long hnswSeed; // null = the recorded seed, else DEFAULT_HNSW_SEED
  private boolean hnswDeterministicParallelBuild;
  private int vamanaMaxDegree = DEFAULT_VAMANA_R;
  private int vamanaSearchListSize = DEFAULT_VAMANA_L;
  private float vamanaAlpha = DEFAULT_VAMANA_ALPHA;

  /** Embedding recipe, or null for a collection that makes no provenance claim. */
  private EmbeddingRecipe recipe;

  private Long vamanaSeed; // lazily filled with DEFAULT_VAMANA_SEED at build() time if unset
  private int vamanaBuildThreads = DEFAULT_VAMANA_BUILD_THREADS;

  // IVF-specific params (shared across IVF_FLAT and IVF_PQ)
  private int ivfK = DEFAULT_IVF_K;
  private int ivfNprobe = DEFAULT_IVF_NPROBE;
  private int ivfMaxIter = DEFAULT_IVF_MAX_ITER;
  private float ivfGamma = 0f;
  private boolean ivfSoar = false;
  private long ivfSeed = DEFAULT_IVF_SEED;
  private int ivfHarmonyKeyDims;

  // IVF_PQ-only params (null = use defaults derived from dimension at build() time)
  private Integer ivfPqSubspaces;
  private Integer ivfPqClusters;
  private Float ivfPqAnisotropicThreshold;
  private int ivfRescoreFactor = 1;

  // cuVS-specific params (null = use defaults derived from indexType at build() time)
  private VectorCollectionConfig.CuVsParams cuvsParams;

  // QvCache — 0 means disabled
  private int cacheSize = 0;

  // P3.1 replication subscribers fired after each commit.
  private final java.util.List<GenerationSubscriber> subscribers = new java.util.ArrayList<>();

  // Object-storage durable floor (S3 / R2 / MinIO); the local storagePath is its cache.
  // Null = local-only persistence.
  private StorageBackend objectStoreBackend;
  private String objectStorePrefix = "";

  // I.6 background compaction: 0 = disabled (default).
  private long compactionIntervalMillis = 0L;
  private int retainGenerations = DEFAULT_RETAIN_GENERATIONS;

  // Quantizer-specific params (all nullable — null means "use defaults")
  private Integer pqSubspaces;
  private Integer pqClusters;
  private Boolean pqCenter;
  private Integer pqTrainThreads;
  private Boolean bqBbq;
  private Long rabitSeed;
  private Integer nvqSubvectors;
  private Integer turboBits;
  private Long turboSeed;
  private Boolean turboUnbiased;
  private Integer extRaBitBits;
  private Long extRaBitSeed;

  VectorCollectionBuilder() {}

  /** Sets the required fixed vector dimension. */
  public VectorCollectionBuilder dimension(int dimension) {
    if (dimension <= 0) {
      throw new IllegalArgumentException("dimension must be positive: " + dimension);
    }
    this.dimension = dimension;
    return this;
  }

  /** Sets the required similarity function. */
  public VectorCollectionBuilder metric(SimilarityFunction metric) {
    if (metric == null) {
      throw new IllegalArgumentException("metric must not be null");
    }
    this.metric = metric;
    return this;
  }

  /**
   * Opts into the COSINE unit-normalization optimization (#A). When {@code false} (the default) and
   * {@link #metric(SimilarityFunction)} is {@link SimilarityFunction#COSINE}, vectors are stored
   * verbatim (a retrieved vector equals the original input) and scored with the fused cosine kernel
   * (#D).
   *
   * <p>Pass {@code true} to unit-normalize every vector at ingest (the persisted {@code
   * vectors.bin} and the in-memory arrays hold unit vectors, and {@code get}/{@code search}
   * projections therefore return unit vectors) and build/search the index with {@link
   * SimilarityFunction#DOT_PRODUCT}. Because {@code cosine == dot} for unit vectors, rankings and
   * scores are identical to the true cosine path while the hot kernel does a single reduction
   * instead of three — a small (~1-6%) dot-product speed edge, at the cost of returning normalized
   * (not verbatim) vectors on retrieval. Ignored for non-COSINE metrics. The decision is persisted
   * in the manifest, so a reopened collection behaves identically to the one that wrote it
   * regardless of the value passed on reopen.
   */
  public VectorCollectionBuilder normalizeCosineVectors(boolean normalizeCosineVectors) {
    this.normalizeCosineVectors = normalizeCosineVectors;
    return this;
  }

  /** Selects the index backend. */
  public VectorCollectionBuilder indexType(IndexType indexType) {
    if (indexType == null) {
      throw new IllegalArgumentException("indexType must not be null");
    }
    this.indexType = indexType;
    return this;
  }

  /**
   * Stores only the quantized codes, discarding the full-precision vectors.
   *
   * <p>Ordinarily a quantizer <em>adds</em> a compressed copy beside {@code vectors.bin}: search
   * ranks cheaply on the codes and then rescores the candidates exactly, so the collection grows
   * rather than shrinks. That is the right trade for a queryable database and the wrong one for an
   * index that ships inside an artifact, where size is the point and exact scores are never read.
   *
   * <p>This drops the full-precision copy. Scores become approximate and final — there is nothing
   * left to rescore against — and the collection is sealed once committed, because re-encoding on a
   * later append would need the vectors that are no longer there.
   *
   * <p>Only valid for a persistent {@link IndexType#FLAT} collection with a quantizer set.
   *
   * @param quantizedOnly whether to discard full-precision vectors
   * @return this builder
   */
  public VectorCollectionBuilder quantizedOnly(boolean quantizedOnly) {
    this.quantizedOnly = quantizedOnly;
    return this;
  }

  /** Selects the quantizer. */
  public VectorCollectionBuilder quantizer(QuantizerKind quantizerKind) {
    if (quantizerKind == null) {
      throw new IllegalArgumentException("quantizerKind must not be null");
    }
    this.quantizerKind = quantizerKind;
    return this;
  }

  /**
   * Sets the HNSW {@code M} parameter (max connections per upper layer). Ignored unless {@link
   * #indexType(IndexType)} is {@link IndexType#HNSW}. Must be positive. Default: {@value
   * #DEFAULT_HNSW_M}.
   */
  public VectorCollectionBuilder hnswM(int m) {
    if (m <= 0) {
      throw new IllegalArgumentException("M must be positive: " + m);
    }
    this.hnswM = m;
    return this;
  }

  /**
   * Sets the HNSW {@code efConstruction} parameter (beam width during graph construction). Ignored
   * unless {@link #indexType(IndexType)} is {@link IndexType#HNSW}. Must be {@code >= hnswM(...)}.
   * Default: {@value #DEFAULT_HNSW_EF_CONSTRUCTION}.
   *
   * <p><b>Persistence note.</b> {@code efConstruction} is NOT stored on disk — only the structural
   * parameters captured in {@code graph.bin} (specifically {@code M}) survive a close/reopen cycle.
   * A reopened collection that triggers a fresh commit will use whichever {@code efConstruction}
   * the caller sets on the next {@code VectorCollection.builder()} invocation, or the default if
   * unset.
   */
  public VectorCollectionBuilder hnswEfConstruction(int efConstruction) {
    if (efConstruction <= 0) {
      throw new IllegalArgumentException("efConstruction must be positive: " + efConstruction);
    }
    this.hnswEfConstruction = efConstruction;
    return this;
  }

  /**
   * Sets the number of worker threads used during HNSW graph construction. Values {@code > 1} route
   * the build through {@link com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder}, which
   * produces valid (but non-deterministic) graphs with equivalent recall. {@code 1} forces
   * deterministic single-threaded construction. Ignored unless {@link #indexType(IndexType)} is
   * {@link IndexType#HNSW}. Must be {@code >= 1}. Default (when unset): {@link
   * #DEFAULT_HNSW_BUILD_THREADS} (auto — parallel for large builds, single-threaded for small).
   */
  public VectorCollectionBuilder hnswBuildThreads(int threads) {
    if (threads < 1) {
      throw new IllegalArgumentException("threads must be >= 1: " + threads);
    }
    this.hnswBuildThreads = threads;
    return this;
  }

  /**
   * Sets the seed for HNSW graph construction. Ignored unless {@link #indexType(IndexType)} is
   * {@link IndexType#HNSW}.
   *
   * <p>The seed draws every node's level, in full builds and in appends. With single-threaded
   * construction ({@code hnswBuildThreads(1)}, or the auto default below 10,000 vectors) two builds
   * of the same vectors in the same order, with the same seed, {@code M}, {@code efConstruction}
   * and metric, produce the same graph: the same adjacency on every layer and the same entry point,
   * and therefore the same search answers. A parallel build keeps the levels and entry point but
   * not the edges, which depend on thread scheduling. The guarantee holds within one library
   * version: a release that changes construction builds a different graph from the same seed, as
   * the release after 0.1.52 does (#224).
   *
   * <p>On a persistent collection the seed in use is recorded in every generation's manifest,
   * inside its self-CRC, from the bootstrap manifest onward. A reopened collection that does not
   * call this method uses the seed recorded in its newest generation. Calling it with a different
   * value changes the seed for later builds and is recorded by the next commit; graphs already
   * written are not rebuilt. Default: the recorded seed, else {@link #DEFAULT_HNSW_SEED}.
   */
  public VectorCollectionBuilder hnswSeed(long seed) {
    this.hnswSeed = seed;
    return this;
  }

  /**
   * Selects batch-synchronous HNSW construction (#274) for full builds and appends. Its graph
   * depends on the seed, the vectors in ordinal order, {@code M}, {@code efConstruction} and the
   * metric, but not on {@link #hnswBuildThreads(int)}: the same seed gives the same graph at any
   * thread count, including one, within one library version. It is a different graph from the
   * default construction's. Ignored unless {@link #indexType(IndexType)} is {@link IndexType#HNSW}.
   * Default: {@code false}.
   *
   * <p>Bit identity also needs the similarity kernel to return the same bits for the same pair;
   * under the default SIMD provider a score can differ by one ULP within a JVM (#237), on EUCLIDEAN
   * as well as COSINE, so bit identity is guaranteed only under the scalar provider.
   */
  public VectorCollectionBuilder hnswDeterministicParallelBuild(boolean enabled) {
    this.hnswDeterministicParallelBuild = enabled;
    return this;
  }

  /**
   * Sets the Vamana {@code R} (maxDegree) parameter — max out-degree after robust pruning. Ignored
   * unless {@link #indexType(IndexType)} is {@link IndexType#VAMANA}. Must be positive. Default:
   * {@value #DEFAULT_VAMANA_R}.
   */
  public VectorCollectionBuilder vamanaMaxDegree(int maxDegree) {
    if (maxDegree <= 0) {
      throw new IllegalArgumentException("maxDegree must be positive: " + maxDegree);
    }
    this.vamanaMaxDegree = maxDegree;
    return this;
  }

  /**
   * Sets the Vamana {@code L} (searchListSize) parameter — beam width during graph construction.
   * Ignored unless {@link #indexType(IndexType)} is {@link IndexType#VAMANA}. Must be {@code >=
   * vamanaMaxDegree(...)}. Default: {@value #DEFAULT_VAMANA_L}.
   *
   * <p><b>Persistence note.</b> {@code searchListSize} is NOT stored on disk — only the structural
   * parameter {@code maxDegree} captured in {@code graph.bin} survives a close/reopen cycle. A
   * reopened collection that triggers a fresh commit will use whichever {@code searchListSize} the
   * caller sets on the next {@code VectorCollection.builder()} invocation, or the default if unset.
   */
  public VectorCollectionBuilder vamanaSearchListSize(int searchListSize) {
    if (searchListSize <= 0) {
      throw new IllegalArgumentException("searchListSize must be positive: " + searchListSize);
    }
    this.vamanaSearchListSize = searchListSize;
    return this;
  }

  /**
   * Sets the Vamana {@code alpha} diversity parameter used by the robust pruner. Ignored unless
   * {@link #indexType(IndexType)} is {@link IndexType#VAMANA}. Must be {@code >= 1.0}. Default:
   * {@value #DEFAULT_VAMANA_ALPHA}.
   *
   * <p><b>Persistence note.</b> {@code alpha} is NOT stored on disk. A reopened collection that
   * triggers a fresh commit will use whichever value the caller sets on the next {@code
   * VectorCollection.builder()} invocation.
   */
  public VectorCollectionBuilder vamanaAlpha(float alpha) {
    if (alpha < 1.0f) {
      throw new IllegalArgumentException("alpha must be >= 1.0: " + alpha);
    }
    this.vamanaAlpha = alpha;
    return this;
  }

  /**
   * Sets the random seed used by {@code VamanaGraphBuilder} for deterministic graph construction.
   * Ignored unless {@link #indexType(IndexType)} is {@link IndexType#VAMANA}. Default: {@link
   * #DEFAULT_VAMANA_SEED} (a stable constant so the documented byte-identical-graph property holds
   * on the default path; before 2026-06 the default was {@code System.nanoTime()}, which silently
   * broke reproducibility on every build that did not call this method).
   */
  public VectorCollectionBuilder vamanaSeed(long seed) {
    this.vamanaSeed = seed;
    return this;
  }

  /**
   * Sets the number of worker threads used by {@code ConcurrentVamanaGraphBuilder} during
   * construction. Ignored unless {@link #indexType(IndexType)} is {@link IndexType#VAMANA}. Must be
   * {@code >= 1}. Default: {@link #DEFAULT_VAMANA_BUILD_THREADS} (single-threaded, deterministic).
   * Values {@code > 1} trade determinism for wall-clock parallelism; recall is preserved within
   * statistical noise.
   */
  public VectorCollectionBuilder vamanaBuildThreads(int threads) {
    if (threads < 1) {
      throw new IllegalArgumentException("threads must be >= 1: " + threads);
    }
    this.vamanaBuildThreads = threads;
    return this;
  }

  // ---------------------------------------------------------------------------
  // IVF-specific parameter setters
  // ---------------------------------------------------------------------------

  /**
   * Sets the IVF number of clusters (K). Ignored unless {@link #indexType(IndexType)} is {@link
   * IndexType#IVF_FLAT} or {@link IndexType#IVF_PQ}. Must be positive. Default: {@value
   * #DEFAULT_IVF_K}.
   */
  public VectorCollectionBuilder ivfK(int k) {
    if (k <= 0) throw new IllegalArgumentException("IVF k must be positive: " + k);
    this.ivfK = k;
    return this;
  }

  /**
   * Sets the IVF probe count — the number of clusters searched per query. Ignored unless {@link
   * #indexType(IndexType)} is {@link IndexType#IVF_FLAT} or {@link IndexType#IVF_PQ}. Must be
   * positive; values greater than the cluster count {@code k} are clamped to {@code k} at {@link
   * #build()}. Default: {@value #DEFAULT_IVF_NPROBE}.
   */
  public VectorCollectionBuilder ivfNprobe(int nprobe) {
    if (nprobe <= 0) throw new IllegalArgumentException("IVF nprobe must be positive: " + nprobe);
    this.ivfNprobe = nprobe;
    return this;
  }

  /**
   * Sets the maximum KMeans iterations for IVF cluster training. Ignored unless {@link
   * #indexType(IndexType)} is {@link IndexType#IVF_FLAT} or {@link IndexType#IVF_PQ}. Must be
   * positive. Default: {@value #DEFAULT_IVF_MAX_ITER}.
   */
  public VectorCollectionBuilder ivfMaxIter(int maxIter) {
    if (maxIter <= 0)
      throw new IllegalArgumentException("IVF maxIter must be positive: " + maxIter);
    this.ivfMaxIter = maxIter;
    return this;
  }

  /**
   * Sets the IVF SOAR spill ratio gamma in [0, 1]. Ignored unless {@link #indexType(IndexType)} is
   * {@link IndexType#IVF_FLAT}. Default: 0 (no spill).
   */
  public VectorCollectionBuilder ivfGamma(float gamma) {
    if (gamma < 0f || gamma > 1f)
      throw new IllegalArgumentException("IVF gamma must be in [0, 1]: " + gamma);
    this.ivfGamma = gamma;
    return this;
  }

  /**
   * Enables SOAR-style cluster spill during IVF search. Ignored unless {@link
   * #indexType(IndexType)} is {@link IndexType#IVF_FLAT}. Default: false.
   */
  public VectorCollectionBuilder ivfSoar(boolean soar) {
    this.ivfSoar = soar;
    return this;
  }

  /**
   * Sets the RNG seed for IVF KMeans++ initialisation. Ignored unless {@link #indexType(IndexType)}
   * is {@link IndexType#IVF_FLAT} or {@link IndexType#IVF_PQ}. Default: {@value #DEFAULT_IVF_SEED}.
   */
  public VectorCollectionBuilder ivfSeed(long seed) {
    this.ivfSeed = seed;
    return this;
  }

  /**
   * Selects high-variance dimensions for conservative partial-distance pruning. Zero disables it
   * (the default). Supported only for EUCLIDEAN IVF_FLAT, with at most {@code dimension} keys. This
   * changes scanning work, not the clusters probed or the required neighbor accuracy.
   */
  public VectorCollectionBuilder ivfHarmonyKeyDims(int dimensions) {
    if (dimensions < 0) throw new IllegalArgumentException("ivfHarmonyKeyDims must be nonnegative");
    this.ivfHarmonyKeyDims = dimensions;
    return this;
  }

  /**
   * Sets the IVF-PQ number of subspaces (M). Ignored unless {@link #indexType(IndexType)} is {@link
   * IndexType#IVF_PQ}. Must be positive; the chosen M should divide the vector dimension. Default:
   * {@code max(1, dimension / 8)}.
   */
  public VectorCollectionBuilder ivfPqSubspaces(int numSubspaces) {
    if (numSubspaces <= 0) {
      throw new IllegalArgumentException("ivfPqSubspaces must be positive: " + numSubspaces);
    }
    this.ivfPqSubspaces = numSubspaces;
    return this;
  }

  /**
   * Sets the IVF-PQ centroids per subspace (Ks). Ignored unless {@link #indexType(IndexType)} is
   * {@link IndexType#IVF_PQ}. Must be in {@code [2, 256]}. Default: {@value #DEFAULT_PQ_CLUSTERS}.
   */
  public VectorCollectionBuilder ivfPqClusters(int numClusters) {
    if (numClusters < 2 || numClusters > 256) {
      throw new IllegalArgumentException("ivfPqClusters must be in [2, 256]: " + numClusters);
    }
    this.ivfPqClusters = numClusters;
    return this;
  }

  /**
   * Sets the IVF-PQ anisotropic threshold used by the coordinate-descent encoder. Pass {@code -1f}
   * for standard (unweighted) PQ, or a value in {@code [0, 1]} to enable anisotropic encoding.
   * Ignored unless {@link #indexType(IndexType)} is {@link IndexType#IVF_PQ}. Default: {@code -1f}.
   */
  public VectorCollectionBuilder ivfPqAnisotropicThreshold(float threshold) {
    if (threshold != -1f && (threshold < 0f || threshold > 1f)) {
      throw new IllegalArgumentException(
          "ivfPqAnisotropicThreshold must be -1 or in [0, 1]: " + threshold);
    }
    this.ivfPqAnisotropicThreshold = threshold;
    return this;
  }

  /**
   * Sets the IVF-PQ search-time rescore factor — the wide heap sized {@code k × rescoreFactor} is
   * re-ranked against full-precision vectors before the top-k is returned. Must be {@code >= 1};
   * {@code 1} disables rescoring (raw ADC scores are returned). Ignored unless {@link
   * #indexType(IndexType)} is {@link IndexType#IVF_PQ}. Default: {@code 1}.
   */
  public VectorCollectionBuilder ivfRescoreFactor(int rescoreFactor) {
    if (rescoreFactor < 1) {
      throw new IllegalArgumentException("ivfRescoreFactor must be >= 1: " + rescoreFactor);
    }
    this.ivfRescoreFactor = rescoreFactor;
    return this;
  }

  /**
   * Sets cuVS GPU index parameters. Ignored unless {@link #indexType(IndexType)} is {@link
   * IndexType#CUVS_BRUTEFORCE} or {@link IndexType#CUVS_CAGRA}. When unset, defaults are derived
   * from the chosen {@link IndexType} at {@link #build()} time.
   */
  public VectorCollectionBuilder cuvsParams(VectorCollectionConfig.CuVsParams params) {
    this.cuvsParams = params;
    return this;
  }

  // ---------------------------------------------------------------------------
  // Quantizer-specific parameter setters
  // ---------------------------------------------------------------------------

  /**
   * Sets the PQ number of subspaces (M). Only used when {@link #quantizer(QuantizerKind)} is {@link
   * QuantizerKind#PQ}. Must be positive and must evenly divide the vector dimension. Default:
   * {@code max(1, dimension / 8)}.
   */
  public VectorCollectionBuilder pqSubspaces(int numSubspaces) {
    if (numSubspaces <= 0) {
      throw new IllegalArgumentException("numSubspaces must be positive: " + numSubspaces);
    }
    this.pqSubspaces = numSubspaces;
    return this;
  }

  /**
   * Sets the PQ number of clusters per subspace (Ks). Only used when {@link
   * #quantizer(QuantizerKind)} is {@link QuantizerKind#PQ}. Must be in [2, 256]. Default: {@value
   * #DEFAULT_PQ_CLUSTERS}.
   */
  public VectorCollectionBuilder pqClusters(int numClusters) {
    if (numClusters < 2 || numClusters > 256) {
      throw new IllegalArgumentException("numClusters must be in [2, 256]: " + numClusters);
    }
    this.pqClusters = numClusters;
    return this;
  }

  /**
   * Sets whether PQ subtracts a global centroid before quantization. Only used when {@link
   * #quantizer(QuantizerKind)} is {@link QuantizerKind#PQ}. Default: true.
   */
  public VectorCollectionBuilder pqCenter(boolean center) {
    this.pqCenter = center;
    return this;
  }

  /**
   * Sets the number of worker threads used by per-subspace k-means during PQ training. Ignored
   * unless {@link #quantizer(QuantizerKind)} is {@link QuantizerKind#PQ}. Must be {@code >= 1}.
   * Default: {@code 1} (single-threaded, byte-identical to pre-R2.E releases). Values {@code > 1}
   * route through the parallel train path of {@link
   * com.integrallis.vectors.quantization.ProductQuantizer}; the resulting codebook is deterministic
   * but numerically distinct from the sequential codebook.
   */
  public VectorCollectionBuilder pqTrainThreads(int threads) {
    if (threads < 1) {
      throw new IllegalArgumentException("threads must be >= 1: " + threads);
    }
    this.pqTrainThreads = threads;
    return this;
  }

  /**
   * Sets the BQ mode. Only used when {@link #quantizer(QuantizerKind)} is {@link QuantizerKind#BQ}.
   * Pass {@code true} for BBQ (Better Binary Quantization — computes a centroid and per-vector
   * corrections for asymmetric distance estimation), or {@code false} for plain sign-bit mode.
   * Default: true (BBQ is strictly more accurate).
   */
  public VectorCollectionBuilder bqMode(boolean bbq) {
    this.bqBbq = bbq;
    return this;
  }

  /**
   * Sets the random seed for RaBitQ's rotation matrix. Only used when {@link
   * #quantizer(QuantizerKind)} is {@link QuantizerKind#RABITQ}. Default: {@value
   * #DEFAULT_RABIT_SEED}.
   */
  public VectorCollectionBuilder rabitSeed(long seed) {
    this.rabitSeed = seed;
    return this;
  }

  /**
   * Sets the NVQ number of subvectors (M). Only used when {@link #quantizer(QuantizerKind)} is
   * {@link QuantizerKind#NVQ}. Must be positive and must evenly divide the vector dimension.
   * Default: {@code max(1, dimension / 4)}.
   */
  public VectorCollectionBuilder nvqSubvectors(int numSubvectors) {
    if (numSubvectors <= 0) {
      throw new IllegalArgumentException("numSubvectors must be positive: " + numSubvectors);
    }
    this.nvqSubvectors = numSubvectors;
    return this;
  }

  /**
   * Sets the TurboQuant per-coordinate bit-width. Only used when {@link #quantizer(QuantizerKind)}
   * is {@link QuantizerKind#TURBOQUANT}. Must be in {@code [1, 8]}. Default: {@value
   * #DEFAULT_TURBO_BITS}.
   */
  public VectorCollectionBuilder turboBits(int bits) {
    if (bits < 1 || bits > 8) {
      throw new IllegalArgumentException("TurboQuant bits must be in [1, 8]: " + bits);
    }
    this.turboBits = bits;
    return this;
  }

  /**
   * Sets the random seed for TurboQuant's rotation. Only used when {@link
   * #quantizer(QuantizerKind)} is {@link QuantizerKind#TURBOQUANT}. Default: {@value
   * #DEFAULT_TURBO_SEED}.
   */
  public VectorCollectionBuilder turboSeed(long seed) {
    this.turboSeed = seed;
    return this;
  }

  /**
   * Selects the TurboQuant variant. {@code true} (default) uses the unbiased two-stage
   * TurboQuant_prod (MSE + QJL residual) recommended by the paper for nearest-neighbour search;
   * {@code false} uses the smaller/faster MSE-only variant (biased inner products). Only used when
   * {@link #quantizer(QuantizerKind)} is {@link QuantizerKind#TURBOQUANT}.
   */
  public VectorCollectionBuilder turboUnbiased(boolean unbiased) {
    this.turboUnbiased = unbiased;
    return this;
  }

  /**
   * Sets the Extended RaBitQ magnitude bit-width. Only used when {@link #quantizer(QuantizerKind)}
   * is {@link QuantizerKind#EXTENDED_RABITQ}. Must be in {@code [2, 8]}. Default: {@value
   * #DEFAULT_EXTRABIT_BITS}.
   */
  public VectorCollectionBuilder extRaBitBits(int bits) {
    if (bits < 2 || bits > 8) {
      throw new IllegalArgumentException("Extended RaBitQ bits must be in [2, 8]: " + bits);
    }
    this.extRaBitBits = bits;
    return this;
  }

  /**
   * Sets the random seed for Extended RaBitQ's rotation. Only used when {@link
   * #quantizer(QuantizerKind)} is {@link QuantizerKind#EXTENDED_RABITQ}. Default: {@value
   * #DEFAULT_EXTRABIT_SEED}.
   */
  public VectorCollectionBuilder extRaBitSeed(long seed) {
    this.extRaBitSeed = seed;
    return this;
  }

  /**
   * Sets the staging buffer size at which {@code add}/{@code addAll} auto-commit before returning.
   * Must be positive. Pass {@link Integer#MAX_VALUE} to disable auto-commit (the default), which
   * forces the caller to drive {@link VectorCollection#commit()} explicitly.
   */
  public VectorCollectionBuilder autoCommitThreshold(int autoCommitThreshold) {
    if (autoCommitThreshold <= 0) {
      throw new IllegalArgumentException(
          "autoCommitThreshold must be positive (use Integer.MAX_VALUE to disable): "
              + autoCommitThreshold);
    }
    this.autoCommitThreshold = autoCommitThreshold;
    return this;
  }

  /**
   * Reconciles a requested recipe against whatever the collection on disk already holds.
   *
   * <p>Four cases, and three of them are refusals, because every one of those is a way a collection
   * could start attesting to something untrue:
   *
   * <ul>
   *   <li>nothing stored, none requested — no provenance, and that is fine;
   *   <li>nothing stored, one requested — adopt it, but only if the collection is empty. Attaching
   *       a recipe to vectors it did not produce would be a lie about every one of them;
   *   <li>stored, none requested — keep the stored one. Opening a collection without repeating its
   *       recipe must not silently strip its provenance;
   *   <li>stored and requested differ — refuse. The change invalidates every stored vector, so it
   *       is a migration.
   * </ul>
   */
  private VectorCollectionConfig reconcileStoredRecipe(VectorCollectionConfig config, Path root) {
    try {
      java.util.Optional<String> anchored = StoredRecipeAnchor.read(root);
      java.util.Optional<EmbeddingRecipe> stored =
          com.integrallis.vectors.db.storage.RecipeStore.read(root, anchored)
              .map(com.integrallis.vectors.db.storage.RecipeStore.Stored::recipe);

      if (stored.isEmpty()) {
        if (config.recipe().isPresent() && StoredRecipeAnchor.hasVectors(root)) {
          throw new IllegalStateException(
              "cannot attach an embedding recipe to a collection that already holds vectors at "
                  + root
                  + ": those vectors were not produced by it, so recording it would attest to"
                  + " something untrue. Rebuild the collection with the recipe from the start.");
        }
        return config;
      }
      if (config.recipe().isEmpty()) {
        // Reopening without repeating the recipe keeps it rather than dropping it.
        return config.withRecipe(stored.get());
      }
      if (!stored.get().recipeHash().equals(config.recipe().get().recipeHash())) {
        throw new IllegalStateException(
            "embedding recipe at "
                + root
                + " differs from the one requested.\n  stored:    "
                + stored.get().modelId()
                + ' '
                + stored.get().modelVersion()
                + " ("
                + stored.get().recipeHash()
                + ")\n  requested: "
                + config.recipe().get().modelId()
                + ' '
                + config.recipe().get().modelVersion()
                + " ("
                + config.recipe().get().recipeHash()
                + ")\nChanging a recipe invalidates every vector already stored, so it is a migration"
                + " and not an update. Create a new collection and re-embed.");
      }
      return config;
    } catch (java.io.IOException e) {
      throw new java.io.UncheckedIOException("failed to read the stored embedding recipe", e);
    }
  }

  /**
   * Records how this collection's vectors are produced.
   *
   * <p>A collection with a recipe can say which model filled it, tell which of its vectors are
   * stale, and — where the recipe pins a weights digest — have a stored vector re-derived and
   * compared. One without a recipe can do none of those; that is a legitimate way to use the store,
   * and it is what you get by not calling this.
   *
   * <p>Attaching a recipe also makes provenance <b>mandatory on add</b>: a document with no content
   * hash is refused, because a collection that records how its vectors are made must record what
   * each was made from or it cannot answer the staleness question the recipe exists for.
   *
   * <p>On a persistent collection the recipe is written to {@code recipe.json} and its hash is
   * anchored in the CRC-protected manifest. Reopening a collection whose stored recipe differs is
   * refused: the change invalidates every vector already written, so it is a migration and not an
   * update.
   */
  public VectorCollectionBuilder embeddingRecipe(EmbeddingRecipe embeddingRecipe) {
    this.recipe = embeddingRecipe;
    return this;
  }

  /**
   * Enables persistent mmap-backed mode rooted at {@code storageRoot}. The directory is created if
   * it does not already exist. On {@link #build()}, the collection runs the crash-recovery sweep
   * via {@link com.integrallis.vectors.db.storage.GenerationDirectory#recover} and opens the
   * resulting generation through a shared {@link java.lang.foreign.Arena}.
   *
   * <p>Passing {@code null} explicitly disables persistence (the default). The {@code storageRoot}
   * must be an absolute path when non-null; the builder stores whatever the caller passed, so the
   * caller owns resolving relative paths upfront.
   */
  public VectorCollectionBuilder storagePath(Path storageRoot) {
    this.storageRoot = storageRoot;
    return this;
  }

  /**
   * Upgrades an older on-disk manifest in place before opening, instead of refusing it.
   *
   * <p>Off by default. A collection written by an older build is otherwise refused, because
   * rewriting a file inside someone's collection is not something to do because they happened to
   * open it. With this on, {@link
   * com.integrallis.vectors.db.storage.ManifestMigration#migrate(java.nio.file.Path)} runs first
   * and keeps the previous manifest as a {@code .bak} beside the new one.
   *
   * <p>No vector is re-embedded and no payload file is rewritten: the manifest is the only thing
   * whose format changed. A collection already at the current version is untouched, so leaving this
   * on costs one directory listing per open.
   *
   * @param migrate whether to migrate an older manifest rather than refuse it
   * @return this builder
   */
  public VectorCollectionBuilder migrateOlderFormats(boolean migrate) {
    this.migrateOlderFormats = migrate;
    return this;
  }

  /**
   * Enables the {@link QvCache} query-result cache with the given LRU capacity.
   *
   * <p>Cached results are keyed by a scalar int8 quantization of the query vector combined with
   * {@code k} and a hash of the filter predicate. The cache is automatically invalidated after
   * every {@link VectorCollection#commit()}.
   *
   * @param maxEntries maximum number of cached query results; {@code 0} (the default) disables the
   *     cache entirely
   */
  public VectorCollectionBuilder cacheSize(int maxEntries) {
    if (maxEntries < 0) throw new IllegalArgumentException("cacheSize must be >= 0: " + maxEntries);
    this.cacheSize = maxEntries;
    return this;
  }

  /**
   * Registers a {@link GenerationSubscriber} fired after each commit (P3.1). May be called multiple
   * times; subscribers fire in registration order. If a subscriber implements {@link AutoCloseable}
   * it is closed when the collection closes. Only meaningful for persistent collections.
   */
  public VectorCollectionBuilder replicateTo(GenerationSubscriber subscriber) {
    if (subscriber == null) {
      throw new IllegalArgumentException("subscriber must not be null");
    }
    this.subscribers.add(subscriber);
    return this;
  }

  /**
   * Registers a {@link GenerationShippingSubscriber} that ships each committed generation to the
   * given replication target URI ({@code file://} or {@code s3://}) — convenience for {@link
   * #replicateTo(GenerationSubscriber)} with {@link GenerationShippingSubscriber#toUri(String)}.
   * The created subscriber (and the backend it owns) is closed when the collection closes.
   */
  public VectorCollectionBuilder replicateTo(String uri) {
    return replicateTo(GenerationShippingSubscriber.toUri(uri));
  }

  /**
   * Backs this collection with an object-storage durable floor — Amazon S3, Cloudflare R2, Google
   * Cloud Storage, MinIO, or any S3-compatible endpoint — using the local {@link
   * #storagePath(Path)} as its cache. On {@link #build()} the current generation is hydrated from
   * {@code backend} under {@code keyPrefix} into the local cache; every commit is shipped back to
   * {@code backend}. The full collection API — metadata, filters, and text — is preserved; object
   * storage is only the durable tier. Requires an absolute {@link #storagePath(Path)}. Remote
   * history is bounded by {@link #retainGenerations(int)} after each successful upload; cleanup
   * does not require background compaction. The prefix must be dedicated to this collection with
   * one publisher and strongly consistent listing. Provider version history and backups require
   * their own lifecycle policy.
   *
   * @param backend the object-storage backend (for example {@code S3StorageBackend.create(...)})
   * @param keyPrefix key prefix (namespace) under which this collection's generations live
   * @return this builder
   */
  public VectorCollectionBuilder objectStore(StorageBackend backend, String keyPrefix) {
    this.objectStoreBackend = java.util.Objects.requireNonNull(backend, "backend must not be null");
    this.objectStorePrefix = keyPrefix == null ? "" : keyPrefix;
    return this;
  }

  /**
   * Enables the background-compaction daemon (I.6) that reclaims retired generation directories
   * from disk on the given interval, keeping the most recent {@link #retainGenerations(int)}
   * generations for crash recovery and never deleting one an in-flight reader still holds. Only
   * meaningful for persistent collections; a non-positive interval (the default) leaves compaction
   * caller-driven.
   */
  public VectorCollectionBuilder backgroundCompaction(java.time.Duration interval) {
    if (interval == null || interval.isNegative() || interval.isZero()) {
      throw new IllegalArgumentException("compaction interval must be positive: " + interval);
    }
    this.compactionIntervalMillis = interval.toMillis();
    return this;
  }

  /**
   * Number of most-recent generations the compaction daemon keeps on disk (the recovery walk-back
   * window), and the automatic {@link #objectStore} shipper keeps remotely. Does not override a
   * custom replication subscriber's retention policy. Must be {@code >= 1}. Default: {@value
   * #DEFAULT_RETAIN_GENERATIONS}.
   */
  public VectorCollectionBuilder retainGenerations(int generations) {
    if (generations < 1) {
      throw new IllegalArgumentException("retainGenerations must be >= 1: " + generations);
    }
    this.retainGenerations = generations;
    return this;
  }

  /** Transient: an action taken on open, not part of the collection's persisted config. */
  private boolean migrateOlderFormats;

  /** Builds the collection. */
  public VectorCollection build() {
    if (dimension == null) {
      throw new IllegalStateException("dimension is required, call builder.dimension(d)");
    }
    if (metric == null) {
      throw new IllegalStateException("metric is required, call builder.metric(m)");
    }
    if (storageRoot != null && !storageRoot.isAbsolute()) {
      throw new IllegalArgumentException(
          "storagePath must be absolute when non-null (the collection must not depend on the JVM"
              + " working directory): "
              + storageRoot);
    }
    if (migrateOlderFormats && storageRoot != null) {
      try {
        com.integrallis.vectors.db.storage.ManifestMigration.migrate(storageRoot);
      } catch (java.io.IOException e) {
        throw new java.io.UncheckedIOException(
            "cannot migrate the collection at " + storageRoot + " to the current manifest format",
            e);
      }
    }
    VectorCollectionConfig.HnswParams hnswParams =
        (indexType == IndexType.HNSW)
            ? new VectorCollectionConfig.HnswParams(
                hnswM,
                hnswEfConstruction,
                hnswBuildThreads,
                resolveHnswSeed(),
                hnswSeed != null,
                hnswDeterministicParallelBuild)
            : null;
    VectorCollectionConfig.VamanaParams vamanaParams =
        (indexType == IndexType.VAMANA)
            ? new VectorCollectionConfig.VamanaParams(
                vamanaMaxDegree,
                vamanaSearchListSize,
                vamanaAlpha,
                vamanaSeed != null ? vamanaSeed : DEFAULT_VAMANA_SEED,
                vamanaBuildThreads)
            : null;
    if (ivfHarmonyKeyDims > 0
        && (indexType != IndexType.IVF_FLAT
            || metric != SimilarityFunction.EUCLIDEAN
            || ivfHarmonyKeyDims > dimension)) {
      throw new IllegalArgumentException(
          "ivfHarmonyKeyDims requires EUCLIDEAN IVF_FLAT and cannot exceed dimension");
    }
    VectorCollectionConfig.IvfParams ivfParams =
        (indexType == IndexType.IVF_FLAT)
            ? new VectorCollectionConfig.IvfParams(
                ivfK,
                Math.min(ivfNprobe, ivfK),
                ivfMaxIter,
                ivfGamma,
                ivfSoar,
                ivfSeed,
                ivfHarmonyKeyDims)
            : null;
    VectorCollectionConfig.IvfPqParams ivfPqParams =
        (indexType == IndexType.IVF_PQ)
            ? new VectorCollectionConfig.IvfPqParams(
                ivfK,
                Math.min(ivfNprobe, ivfK),
                ivfMaxIter,
                ivfGamma,
                ivfSoar,
                ivfSeed,
                ivfPqSubspaces != null ? ivfPqSubspaces : Math.max(1, dimension / 8),
                ivfPqClusters != null ? ivfPqClusters : DEFAULT_PQ_CLUSTERS,
                ivfPqAnisotropicThreshold != null ? ivfPqAnisotropicThreshold : -1f,
                ivfRescoreFactor)
            : null;
    VectorCollectionConfig.CuVsParams effectiveCuvsParams =
        switch (indexType) {
          case CUVS_BRUTEFORCE ->
              cuvsParams != null
                  ? cuvsParams
                  : VectorCollectionConfig.CuVsParams.BruteForce.defaults();
          case CUVS_CAGRA ->
              cuvsParams != null ? cuvsParams : VectorCollectionConfig.CuVsParams.Cagra.defaults();
          case FLAT, HNSW, VAMANA, IVF_FLAT, IVF_PQ -> null;
        };
    QuantizerParams quantizerParams = buildQuantizerParams();
    var config =
        new VectorCollectionConfig(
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
            effectiveCuvsParams,
            ivfPqParams,
            normalizeCosineVectors,
            quantizedOnly);
    if (recipe != null) {
      // withRecipe cross-checks dimension and metric: a recipe that could not have produced these
      // vectors is worse than none, because the UI would show it as attested.
      config = config.withRecipe(recipe);
    }
    if (storageRoot != null) {
      config = reconcileStoredRecipe(config, storageRoot);
      // Write the recipe sidecar when a recipe is present so that an empty collection (closed
      // before its first commit) still carries the recipe that its manifest anchors. Otherwise
      // reopening would find the hash in the manifest but no file on disk.
      //
      // The commit path also writes this, ordering the sidecar before the manifest that
      // references it; writing here is idempotent because the same bytes go to the same path.
      //
      // The storage root may not exist yet: before 0.1.34 nothing touched it until the first
      // commit created it (GenerationDirectory), and callers relied on that. Create it here, or
      // the sidecar write fails with NoSuchFileException on a fresh path.
      if (config.recipe().isPresent()) {
        try {
          java.nio.file.Files.createDirectories(storageRoot);
          com.integrallis.vectors.db.storage.RecipeStore.write(storageRoot, config.recipe().get());
        } catch (java.io.IOException e) {
          throw new java.io.UncheckedIOException(
              "failed to write " + com.integrallis.vectors.db.storage.FileFormat.RECIPE_FILE, e);
        }
      }
    }
    java.util.List<GenerationSubscriber> effectiveSubscribers = subscribers;
    if (objectStoreBackend != null) {
      if (storageRoot == null) {
        throw new IllegalStateException(
            "objectStore(...) requires storagePath(...) as the local cache directory");
      }
      // Hydrate the local cache from the object-storage durable floor (no-op if empty), then ship
      // every committed generation back to it.
      try {
        GenerationSync.pull(objectStoreBackend, objectStorePrefix, storageRoot);
      } catch (java.io.IOException e) {
        throw new java.io.UncheckedIOException(
            "failed to hydrate collection from object store under prefix '"
                + objectStorePrefix
                + "'",
            e);
      }
      effectiveSubscribers = new java.util.ArrayList<>(subscribers);
      effectiveSubscribers.add(
          GenerationShippingSubscriber.fullWithRetention(
              objectStoreBackend, objectStorePrefix, retainGenerations));
    }
    QvCache cache = cacheSize > 0 ? new QvCache(cacheSize) : QvCache.DISABLED;
    return new VectorCollectionImpl(
        config,
        cache,
        java.util.List.copyOf(effectiveSubscribers),
        compactionIntervalMillis,
        retainGenerations);
  }

  /**
   * The seed this build starts from: an explicit {@link #hnswSeed(long)}, else {@link
   * #DEFAULT_HNSW_SEED} as an inherited seed. A persistent collection then adopts the seed its
   * recovered generation recorded (and, on {@code refresh()}, the seed of each newer generation)
   * unless the seed is explicit; see {@code VectorCollectionImpl#adoptRecordedHnswSeed}. Reading it
   * there rather than here means the seed comes from the generation crash recovery actually opens,
   * not from whatever manifest happens to be newest on disk.
   */
  private long resolveHnswSeed() {
    return hnswSeed != null ? hnswSeed : DEFAULT_HNSW_SEED;
  }

  /**
   * Builds the {@link QuantizerParams} record appropriate for the current {@link #quantizerKind},
   * applying defaults for any unset parameters. Returns {@code null} for {@link
   * QuantizerKind#NONE}.
   */
  private QuantizerParams buildQuantizerParams() {
    return switch (quantizerKind) {
      case NONE -> null;
      case SQ8, SQ4 -> new QuantizerParams.ScalarParams();
      case FP16 -> new QuantizerParams.Fp16Params();
      case PQ ->
          new QuantizerParams.PqParams(
              pqSubspaces != null ? pqSubspaces : Math.max(1, dimension / 8),
              pqClusters != null ? pqClusters : DEFAULT_PQ_CLUSTERS,
              pqCenter != null ? pqCenter : true,
              pqTrainThreads != null ? pqTrainThreads : 1);
      case BQ -> new QuantizerParams.BqParams(bqBbq != null ? bqBbq : true);
      case RABITQ ->
          new QuantizerParams.RaBitParams(rabitSeed != null ? rabitSeed : DEFAULT_RABIT_SEED);
      case NVQ ->
          new QuantizerParams.NvqParams(
              nvqSubvectors != null ? nvqSubvectors : Math.max(1, dimension / 4));
      case TURBOQUANT ->
          new QuantizerParams.TurboParams(
              turboBits != null ? turboBits : DEFAULT_TURBO_BITS,
              turboSeed != null ? turboSeed : DEFAULT_TURBO_SEED,
              turboUnbiased != null ? turboUnbiased : DEFAULT_TURBO_UNBIASED);
      case EXTENDED_RABITQ ->
          new QuantizerParams.ExtRaBitParams(
              extRaBitBits != null ? extRaBitBits : DEFAULT_EXTRABIT_BITS,
              extRaBitSeed != null ? extRaBitSeed : DEFAULT_EXTRABIT_SEED);
    };
  }
}
