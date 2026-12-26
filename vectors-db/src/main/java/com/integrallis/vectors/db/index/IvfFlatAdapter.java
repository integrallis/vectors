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
import com.integrallis.vectors.ivf.IvfBuildParams;
import com.integrallis.vectors.ivf.IvfIndex;
import com.integrallis.vectors.ivf.IvfSearchRequest;
import com.integrallis.vectors.ivf.IvfSearchResult;
import java.util.Objects;

/**
 * In-memory {@link IndexSpi} backed by {@link IvfIndex}.
 *
 * <p>Used when {@code indexType == IVF_FLAT} in both in-memory mode and as the staging builder
 * during persistent commits (the commit pipeline calls {@link #build(float[][],
 * SimilarityFunction)} to construct a fresh IVF index from the successor vector matrix, extracts
 * the encoded bytes via {@link #encodedIndex()}, and serializes them to {@code graph.bin}).
 *
 * <p>Every call to {@link #build(float[][], SimilarityFunction)} reconstructs the index from
 * scratch via K-Means. Concurrent searches are safe (IvfIndex is immutable after construction);
 * concurrent builds are not (single-threaded build contract from IndexSpi).
 */
public final class IvfFlatAdapter implements IndexSpi {

  private final int k;
  private final int nprobe;
  private final int maxIter;
  private final float gamma;
  private final boolean soar;
  private final long seed;
  private final int harmonyKeyDims;

  // Null until build() is called or when built from an empty array.
  private IvfIndex index;
  private int dimension;
  private int size;

  /**
   * Creates an adapter with IVF build and search parameters.
   *
   * @param k number of clusters (must be positive)
   * @param nprobe clusters probed per query (must be in [1, k])
   * @param maxIter maximum K-Means iterations (must be positive)
   * @param gamma SOAR spill ratio at search time
   * @param soar enable SOAR spill at search time
   * @param harmonyKeyDims dimensions for EUCLIDEAN partial-distance pruning; 0 disables it
   * @param seed RNG seed for K-Means++
   */
  public IvfFlatAdapter(
      int k, int nprobe, int maxIter, float gamma, boolean soar, long seed, int harmonyKeyDims) {
    if (k <= 0) throw new IllegalArgumentException("k must be positive: " + k);
    if (nprobe <= 0) throw new IllegalArgumentException("nprobe must be positive: " + nprobe);
    if (maxIter <= 0) throw new IllegalArgumentException("maxIter must be positive: " + maxIter);
    this.k = k;
    this.nprobe = nprobe;
    this.maxIter = maxIter;
    this.gamma = gamma;
    this.soar = soar;
    this.seed = seed;
    if (harmonyKeyDims < 0)
      throw new IllegalArgumentException("harmonyKeyDims must be nonnegative");
    this.harmonyKeyDims = harmonyKeyDims;
  }

  @Override
  public void build(float[][] vectors, SimilarityFunction metric) {
    Objects.requireNonNull(vectors, "vectors must not be null");
    Objects.requireNonNull(metric, "metric must not be null");
    this.size = vectors.length;
    this.dimension = vectors.length == 0 ? 0 : vectors[0].length;
    if (vectors.length == 0) {
      this.index = null;
      return;
    }
    int effectiveK = Math.min(k, vectors.length);
    IvfBuildParams params = new IvfBuildParams(effectiveK, maxIter, 0f, soar, seed, harmonyKeyDims);
    this.index = IvfIndex.build(vectors, null, metric, params);
  }

  /**
   * Searches the IVF index, optionally with an over-query expansion pass.
   *
   * <p>When {@code overQueryFactor > 1.0}, the adapter probes {@code ⌈nprobe × overQueryFactor⌉}
   * clusters and requests {@code ⌈k × overQueryFactor⌉} candidates — the "coarse" pass. The results
   * are already scored exactly (IVF_FLAT uses brute-force scoring within each cluster), so the
   * "rescore" step simply trims the over-fetched candidate list back to {@code k}. This mirrors the
   * {@link com.integrallis.vectors.db.index.HnswIndexAdapter} two-pass contract and gives callers
   * the same recall-vs-latency tradeoff knob across all index types.
   *
   * <p>When {@code overQueryFactor <= 1.0} (the default), the search is identical to the
   * single-pass path: probe {@code nprobe} clusters, return at most {@code k} hits.
   */
  @Override
  public SearchOutcome search(float[] query, int k, int searchListSize, float overQueryFactor) {
    Objects.requireNonNull(query, "query must not be null");
    if (k <= 0) throw new IllegalArgumentException("k must be positive: " + k);
    if (size == 0 || index == null) {
      return new SearchOutcome(new int[0], new float[0]);
    }
    if (query.length != dimension) {
      throw new IllegalArgumentException(
          "Query dimension " + query.length + " does not match index dimension " + dimension);
    }

    // Per-query nprobe override: when the caller supplies searchListSize > 0, treat it as the
    // IVF beam width for this call (mirrors how HNSW/Vamana use searchListSize). Falls back to
    // the constructor-time nprobe when the caller passes 0 (the default). Clamped to index.k().
    int effectiveNprobe = (searchListSize > 0) ? searchListSize : nprobe;

    // Two-pass expansion: when overQueryFactor > 1, probe more clusters and retrieve more
    // candidates, then trim to k. Mirrors HnswIndexAdapter / VamanaIndexAdapter contract.
    boolean twoPass = overQueryFactor > 1.0f;
    int probeCount =
        twoPass
            ? Math.min((int) Math.ceil(effectiveNprobe * overQueryFactor), index.k())
            : Math.min(effectiveNprobe, index.k());
    int candidateK = twoPass ? (int) Math.ceil(k * overQueryFactor) : k;

    IvfSearchRequest req =
        new IvfSearchRequest(query, candidateK, probeCount, gamma, -Float.MAX_VALUE);
    IvfSearchResult result = index.search(req);

    // Trim to at most k (hits are sorted by score descending by IvfIndex)
    int sz = Math.min(result.hits().size(), k);
    int[] ordinals = new int[sz];
    float[] scores = new float[sz];
    for (int i = 0; i < sz; i++) {
      ordinals[i] = result.hits().get(i).ordinal();
      scores[i] = result.hits().get(i).score();
    }
    return new SearchOutcome(ordinals, scores);
  }

  @Override
  public int size() {
    return size;
  }

  /**
   * Returns the encoded bytes of the underlying {@link IvfIndex}, or {@code null} if the adapter
   * has not been built yet or was built from an empty array. Used by the persistent commit pipeline
   * to write {@code graph.bin}. Callers must not mutate the returned array.
   */
  public byte[] encodedIndex() {
    return index == null ? null : index.encode();
  }

  @Override
  public void close() {
    // no off-heap resources
  }
}
