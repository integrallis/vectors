/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Functional Source License, Version 1.1, Apache 2.0 Future License
 * (the "License"); you may not use this file except in compliance with the License.
 *
 *     https://fsl.software/FSL-1.1-ALv2.txt
 *
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
 * ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 *
 * Change Date: April 25, 2028
 * Change License: Apache License, Version 2.0
 */
package com.integrallis.vectors.server.dto;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.QuantizerKind;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.VectorCollectionBuilder;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.nio.file.Path;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

/**
 * Inbound body for {@code POST /v1/collections}.
 *
 * <p>Only {@code name}, {@code dimension}, {@code metric}, and {@code indexType} are required;
 * everything else is an optional tuning knob that defaults to the {@link VectorCollectionBuilder}
 * default when unset.
 *
 * <pre>{@code
 * {
 *   "name":                 "articles",
 *   "dimension":            384,
 *   "metric":               "COSINE",
 *   "indexType":            "HNSW",
 *   "quantizer":            "NONE",
 *   "hnswM":                16,
 *   "hnswEfConstruction":   100,
 *   "hnswBuildThreads":     8,
 *   "hnswSeed":             42,
 *   "hnswDeterministicParallelBuild": false,
 *   "vamanaMaxDegree":      64,
 *   "vamanaSearchListSize": 128,
 *   "vamanaAlpha":          1.2,
 *   "vamanaBuildThreads":   8,
 *   "ivfK":                 1024,
 *   "ivfNprobe":            32,
 *   "ivfMaxIter":           30,
 *   "ivfPqSubspaces":       16,
 *   "ivfPqClusters":        256,
 *   "ivfRescoreFactor":     4,
 *   "autoCommitThreshold":  32
 * }
 * }</pre>
 *
 * <p>Numbers and booleans are taken only as JSON literals ({@link LiteralJson}): {@code 1.5},
 * {@code 4.0} and {@code "16"} are refused for an integer field rather than converted. An
 * index-family field ({@code hnsw*}, {@code vamana*}, {@code ivf*}) is taken only for an index type
 * that uses it; {@link VectorCollectionBuilder} would otherwise drop it without a trace. Enum
 * strings are matched case-insensitively. Unknown enum values, out-of-range numbers, and misplaced
 * family fields produce a {@code 400 Bad Request}.
 */
public record CreateCollectionRequest(
    String name,
    Integer dimension,
    String metric,
    String indexType,
    String quantizer,
    Integer hnswM,
    Integer hnswEfConstruction,
    Integer hnswBuildThreads,
    Long hnswSeed,
    Boolean hnswDeterministicParallelBuild,
    Integer vamanaMaxDegree,
    Integer vamanaSearchListSize,
    Double vamanaAlpha,
    Integer vamanaBuildThreads,
    Integer ivfK,
    Integer ivfNprobe,
    Integer ivfMaxIter,
    Integer ivfPqSubspaces,
    Integer ivfPqClusters,
    Integer ivfRescoreFactor,
    Integer autoCommitThreshold) {

  /** URL-safe name charset: letters, digits, hyphen, underscore. 1..128 characters. */
  private static final Pattern NAME_PATTERN = Pattern.compile("^[A-Za-z0-9_-]{1,128}$");

  @JsonCreator
  public CreateCollectionRequest(
      @JsonProperty("name") String name,
      @JsonProperty("dimension") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer dimension,
      @JsonProperty("metric") String metric,
      @JsonProperty("indexType") String indexType,
      @JsonProperty("quantizer") String quantizer,
      @JsonProperty("hnswM") @JsonDeserialize(using = LiteralJson.IntegralInt.class) Integer hnswM,
      @JsonProperty("hnswEfConstruction") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer hnswEfConstruction,
      @JsonProperty("hnswBuildThreads") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer hnswBuildThreads,
      @JsonProperty("hnswSeed") @JsonDeserialize(using = LiteralJson.IntegralLong.class)
          Long hnswSeed,
      @JsonProperty("hnswDeterministicParallelBuild")
          @JsonDeserialize(using = LiteralJson.LiteralBoolean.class)
          Boolean hnswDeterministicParallelBuild,
      @JsonProperty("vamanaMaxDegree") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer vamanaMaxDegree,
      @JsonProperty("vamanaSearchListSize") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer vamanaSearchListSize,
      @JsonProperty("vamanaAlpha") @JsonDeserialize(using = LiteralJson.LiteralDouble.class)
          Double vamanaAlpha,
      @JsonProperty("vamanaBuildThreads") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer vamanaBuildThreads,
      @JsonProperty("ivfK") @JsonDeserialize(using = LiteralJson.IntegralInt.class) Integer ivfK,
      @JsonProperty("ivfNprobe") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer ivfNprobe,
      @JsonProperty("ivfMaxIter") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer ivfMaxIter,
      @JsonProperty("ivfPqSubspaces") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer ivfPqSubspaces,
      @JsonProperty("ivfPqClusters") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer ivfPqClusters,
      @JsonProperty("ivfRescoreFactor") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer ivfRescoreFactor,
      @JsonProperty("autoCommitThreshold") @JsonDeserialize(using = LiteralJson.IntegralInt.class)
          Integer autoCommitThreshold) {
    this.name = name;
    this.dimension = dimension;
    this.metric = metric;
    this.indexType = indexType;
    this.quantizer = quantizer;
    this.hnswM = hnswM;
    this.hnswEfConstruction = hnswEfConstruction;
    this.hnswBuildThreads = hnswBuildThreads;
    this.hnswSeed = hnswSeed;
    this.hnswDeterministicParallelBuild = hnswDeterministicParallelBuild;
    this.vamanaMaxDegree = vamanaMaxDegree;
    this.vamanaSearchListSize = vamanaSearchListSize;
    this.vamanaAlpha = vamanaAlpha;
    this.vamanaBuildThreads = vamanaBuildThreads;
    this.ivfK = ivfK;
    this.ivfNprobe = ivfNprobe;
    this.ivfMaxIter = ivfMaxIter;
    this.ivfPqSubspaces = ivfPqSubspaces;
    this.ivfPqClusters = ivfPqClusters;
    this.ivfRescoreFactor = ivfRescoreFactor;
    this.autoCommitThreshold = autoCommitThreshold;
  }

  /**
   * Validates required fields and parses enum strings. Returns the first field-level error message
   * encountered, or {@code null} if the request is well-formed.
   */
  public String validate() {
    if (name == null || !NAME_PATTERN.matcher(name).matches()) {
      return "name must match " + NAME_PATTERN.pattern();
    }
    if (dimension == null || dimension <= 0) {
      return "dimension must be a positive integer";
    }
    if (metric == null) {
      return "metric is required (EUCLIDEAN|DOT_PRODUCT|COSINE|MAXIMUM_INNER_PRODUCT)";
    }
    try {
      SimilarityFunction.valueOf(metric.toUpperCase());
    } catch (IllegalArgumentException e) {
      return "unknown metric: " + metric;
    }
    if (indexType == null) {
      return "indexType is required (FLAT|HNSW|VAMANA|IVF_FLAT|IVF_PQ)";
    }
    try {
      IndexType.valueOf(indexType.toUpperCase());
    } catch (IllegalArgumentException e) {
      return "unknown indexType: " + indexType;
    }
    if (quantizer != null) {
      try {
        QuantizerKind.valueOf(quantizer.toUpperCase());
      } catch (IllegalArgumentException e) {
        return "unknown quantizer: " + quantizer;
      }
    }
    String positive = firstNonPositive();
    if (positive != null) {
      return positive;
    }
    if (vamanaAlpha != null && vamanaAlpha < 1.0) {
      return "vamanaAlpha must be >= 1.0";
    }
    return null;
  }

  /**
   * Validates a new create request: {@link #validate()} plus the rule that an index-family field is
   * set only for an index type that uses it.
   *
   * <p>A request already recorded for an existing collection is checked with {@link #validate()}
   * alone, so a collection created before the rule existed still reopens.
   */
  public String validateForCreate() {
    String invalid = validate();
    if (invalid != null) {
      return invalid;
    }
    IndexType type = IndexType.valueOf(indexType.toUpperCase());
    for (FamilyField field : familyFields()) {
      if (field.value() != null && !field.indexTypes().contains(type)) {
        return field.name() + " applies only to indexType " + field.indexTypesText();
      }
    }
    return null;
  }

  /** An index-family field and the index types whose builder uses it. */
  record FamilyField(String name, Object value, Set<IndexType> indexTypes) {
    String indexTypesText() {
      return indexTypes.stream().map(IndexType::name).sorted().collect(Collectors.joining(" or "));
    }
  }

  /**
   * Every index-family field. {@code CreateCollectionRequestFieldsTest} fails when a record
   * component is neither listed here nor one of the fields that apply to every index type.
   */
  List<FamilyField> familyFields() {
    Set<IndexType> hnsw = EnumSet.of(IndexType.HNSW);
    Set<IndexType> vamana = EnumSet.of(IndexType.VAMANA);
    Set<IndexType> ivf = EnumSet.of(IndexType.IVF_FLAT, IndexType.IVF_PQ);
    Set<IndexType> ivfPq = EnumSet.of(IndexType.IVF_PQ);
    return List.of(
        new FamilyField("hnswM", hnswM, hnsw),
        new FamilyField("hnswEfConstruction", hnswEfConstruction, hnsw),
        new FamilyField("hnswBuildThreads", hnswBuildThreads, hnsw),
        new FamilyField("hnswSeed", hnswSeed, hnsw),
        new FamilyField("hnswDeterministicParallelBuild", hnswDeterministicParallelBuild, hnsw),
        new FamilyField("vamanaMaxDegree", vamanaMaxDegree, vamana),
        new FamilyField("vamanaSearchListSize", vamanaSearchListSize, vamana),
        new FamilyField("vamanaAlpha", vamanaAlpha, vamana),
        new FamilyField("vamanaBuildThreads", vamanaBuildThreads, vamana),
        new FamilyField("ivfK", ivfK, ivf),
        new FamilyField("ivfNprobe", ivfNprobe, ivf),
        new FamilyField("ivfMaxIter", ivfMaxIter, ivf),
        new FamilyField("ivfPqSubspaces", ivfPqSubspaces, ivfPq),
        new FamilyField("ivfPqClusters", ivfPqClusters, ivfPq),
        new FamilyField("ivfRescoreFactor", ivfRescoreFactor, ivfPq));
  }

  /** Returns an error message for the first int knob that is set but non-positive, else null. */
  private String firstNonPositive() {
    String[] names = {
      "hnswM", "hnswEfConstruction", "hnswBuildThreads",
      "vamanaMaxDegree", "vamanaSearchListSize", "vamanaBuildThreads",
      "ivfK", "ivfNprobe", "ivfMaxIter",
      "ivfPqSubspaces", "ivfPqClusters", "ivfRescoreFactor",
      "autoCommitThreshold"
    };
    Integer[] values = {
      hnswM, hnswEfConstruction, hnswBuildThreads,
      vamanaMaxDegree, vamanaSearchListSize, vamanaBuildThreads,
      ivfK, ivfNprobe, ivfMaxIter,
      ivfPqSubspaces, ivfPqClusters, ivfRescoreFactor,
      autoCommitThreshold
    };
    for (int i = 0; i < names.length; i++) {
      if (values[i] != null && values[i] <= 0) {
        return names[i] + " must be positive";
      }
    }
    return null;
  }

  /**
   * Builds a {@link VectorCollection} from this request under the given storage root.
   *
   * @param storageRoot optional absolute storage root; if {@code null} the collection is in-memory
   */
  public VectorCollection toCollection(
      Path storageRoot, StorageBackend objectStore, String keyPrefix) {
    VectorCollectionBuilder builder =
        VectorCollection.builder()
            .dimension(dimension)
            .metric(SimilarityFunction.valueOf(metric.toUpperCase()))
            .indexType(IndexType.valueOf(indexType.toUpperCase()));
    if (quantizer != null) {
      builder.quantizer(QuantizerKind.valueOf(quantizer.toUpperCase()));
    }
    // HNSW knobs.
    if (hnswM != null) {
      builder.hnswM(hnswM);
    }
    if (hnswEfConstruction != null) {
      builder.hnswEfConstruction(hnswEfConstruction);
    }
    if (hnswBuildThreads != null) {
      builder.hnswBuildThreads(hnswBuildThreads);
    }
    if (hnswSeed != null) {
      builder.hnswSeed(hnswSeed);
    }
    if (hnswDeterministicParallelBuild != null) {
      builder.hnswDeterministicParallelBuild(hnswDeterministicParallelBuild);
    }
    // Vamana knobs (search-time L is supplied per query via efSearch).
    if (vamanaMaxDegree != null) {
      builder.vamanaMaxDegree(vamanaMaxDegree);
    }
    if (vamanaSearchListSize != null) {
      builder.vamanaSearchListSize(vamanaSearchListSize);
    }
    if (vamanaAlpha != null) {
      builder.vamanaAlpha(vamanaAlpha.floatValue());
    }
    if (vamanaBuildThreads != null) {
      builder.vamanaBuildThreads(vamanaBuildThreads);
    }
    // IVF / IVF-PQ knobs (nprobe is a build-time setting in vectors, swept by rebuilding).
    if (ivfK != null) {
      builder.ivfK(ivfK);
    }
    if (ivfNprobe != null) {
      builder.ivfNprobe(ivfNprobe);
    }
    if (ivfMaxIter != null) {
      builder.ivfMaxIter(ivfMaxIter);
    }
    if (ivfPqSubspaces != null) {
      builder.ivfPqSubspaces(ivfPqSubspaces);
    }
    if (ivfPqClusters != null) {
      builder.ivfPqClusters(ivfPqClusters);
    }
    if (ivfRescoreFactor != null) {
      builder.ivfRescoreFactor(ivfRescoreFactor);
    }
    if (autoCommitThreshold != null) {
      builder.autoCommitThreshold(autoCommitThreshold);
    }
    if (storageRoot != null) {
      builder.storagePath(storageRoot);
    }
    if (objectStore != null) {
      builder.objectStore(objectStore, keyPrefix);
    }
    return builder.build();
  }

  /** Local-only variant: persistence on {@code storageRoot} with no object-storage floor. */
  public VectorCollection toCollection(Path storageRoot) {
    return toCollection(storageRoot, null, null);
  }
}
