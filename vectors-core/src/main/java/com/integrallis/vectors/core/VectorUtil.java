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
package com.integrallis.vectors.core;

import java.lang.foreign.MemorySegment;
import java.util.Objects;

/**
 * Public API facade for vector distance and similarity operations. Delegates to the best available
 * {@link VectorUtilSupport} implementation (SIMD or scalar).
 *
 * <p>All methods validate preconditions (matching dimensions) and assert result sanity. This is the
 * primary entry point for application code.
 *
 * <p>Usage:
 *
 * <pre>{@code
 * float[] a = {1.0f, 2.0f, 3.0f};
 * float[] b = {4.0f, 5.0f, 6.0f};
 * float dot = VectorUtil.dotProduct(a, b);
 * float l2 = VectorUtil.squareDistance(a, b);
 * float cos = VectorUtil.cosine(a, b);
 * }</pre>
 */
public final class VectorUtil {

  private static final VectorUtilSupport IMPL = VectorizationProvider.getInstance();

  private VectorUtil() {}

  /** Returns the SIMD and GGUF execution capabilities selected by vectors-core. */
  public static VectorRuntimeCapabilities runtimeCapabilities() {
    return VectorizationProvider.runtimeCapabilities();
  }

  /**
   * Milliseconds the persistent GGUF executor's workers poll at each stage barrier before they park
   * (default 5, or the {@code vectors.gguf.pollMillis} property). A polling worker keeps its core
   * for the next stage — measured on the Models pure-Java backend as +45 % decode against parking —
   * but it also keeps that core from anyone else: a caller that runs its own compute pool beside
   * this executor (the Models native kernel pool) should set 0 so the two do not contend. Takes
   * effect at the next barrier; 0 parks immediately, upper bound 60 s.
   */
  public static long ggufPollMillis() {
    return GgufPersistentRowExecutor.pollMillis();
  }

  /** Sets {@link #ggufPollMillis()} for every persistent GGUF executor in this JVM. */
  public static void setGgufPollMillis(long millis) {
    GgufPersistentRowExecutor.setPollMillis(millis);
  }

  /**
   * How many threads this machine can run compute-bound kernel work on: physical cores, capped by
   * the JVM's own processor budget so a CPU-limited container is not handed its host's core count.
   *
   * <p>Public because a caller that runs its own compute pool beside this one -- the Models native
   * kernel pool is the case this exists for -- has to size that pool from the same number. Two
   * pools each sized to {@code availableProcessors()} put twice the machine's threads on it, and on
   * an SMT machine {@code availableProcessors()} is already twice the cores that can do the
   * arithmetic.
   *
   * @return physical cores, or {@code availableProcessors()} where topology cannot be read
   */
  public static int computeThreads() {
    return CpuTopology.computeThreads();
  }

  /** Physical cores as detected, or {@code -1} when this platform does not report them. */
  public static int physicalCores() {
    return CpuTopology.physicalCores();
  }

  // --- Float distance operations ---

  /** Computes the dot product of two float vectors of equal length. */
  public static float dotProduct(float[] a, float[] b) {
    checkDimensions(a.length, b.length);
    float r = IMPL.dotProduct(a, b);
    assert Float.isFinite(r);
    return r;
  }

  /** Computes the dot product of sub-vectors at the given offsets and length. */
  public static float dotProduct(float[] a, int aOffset, float[] b, int bOffset, int length) {
    return IMPL.dotProduct(a, aOffset, b, bOffset, length);
  }

  /** Computes the squared Euclidean (L2) distance between two float vectors. */
  public static float squareDistance(float[] a, float[] b) {
    checkDimensions(a.length, b.length);
    float r = IMPL.squareDistance(a, b);
    assert Float.isFinite(r) && r >= 0f;
    return r;
  }

  /** Computes the squared L2 distance of sub-vectors at the given offsets. */
  public static float squareDistance(float[] a, int aOffset, float[] b, int bOffset, int length) {
    return IMPL.squareDistance(a, aOffset, b, bOffset, length);
  }

  /**
   * Computes the cosine similarity between two float vectors. Returns a value in {@code [-1, 1]}
   * for non-zero inputs.
   *
   * <p><strong>Zero-norm inputs:</strong> if either finite vector has a computed squared norm of
   * zero, similarity is defined as zero (including two zero vectors). This retrieval convention
   * keeps admitted zero vectors searchable across flat, IVF and graph indexes. Nonfinite input and
   * nonfinite arithmetic are not converted to finite scores. The same convention applies to byte,
   * segment, prepared-norm and batch overloads.
   */
  public static float cosine(float[] a, float[] b) {
    checkDimensions(a.length, b.length);
    return IMPL.cosine(a, b);
  }

  /**
   * Prepares the squared norm used by {@link #cosineWithQueryNorm(float[], float[], float)}.
   * Recompute after mutating the query. Use the same query and dimensions for each comparison.
   */
  public static float cosineQueryNorm(float[] query) {
    return IMPL.cosineQueryNorm(query);
  }

  /** Computes cosine using a norm prepared by {@link #cosineQueryNorm(float[])}. */
  public static float cosineWithQueryNorm(float[] query, float[] row, float queryNorm) {
    checkDimensions(query.length, row.length);
    return IMPL.cosineWithQueryNorm(query, row, queryNorm);
  }

  /** Whether the active provider can reuse both norms for this dimension. */
  public static boolean supportsCosineNormReuse(int dimensions) {
    return IMPL.supportsCosineNormReuse(dimensions);
  }

  /**
   * Computes cosine with both squared norms prepared by {@link #cosineQueryNorm(float[])}.
   * Recompute each norm after mutating its vector.
   */
  public static float cosineWithNorms(float[] a, float[] b, float norm1, float norm2) {
    checkDimensions(a.length, b.length);
    return IMPL.cosineWithNorms(a, b, norm1, norm2);
  }

  /** Computes segment cosine using the norm prepared from the corresponding query array. */
  public static float cosineWithQueryNorm(
      MemorySegment query, MemorySegment row, int dimensions, float queryNorm) {
    return IMPL.cosineWithQueryNorm(query, row, dimensions, queryNorm);
  }

  // --- Byte distance operations ---

  /** Computes the dot product of two signed byte vectors. */
  public static int dotProduct(byte[] a, byte[] b) {
    checkDimensions(a.length, b.length);
    return IMPL.dotProduct(a, b);
  }

  /** Computes the squared L2 distance between two signed byte vectors. */
  public static int squareDistance(byte[] a, byte[] b) {
    checkDimensions(a.length, b.length);
    return IMPL.squareDistance(a, b);
  }

  /** Computes the cosine similarity between two signed byte vectors. */
  public static float cosine(byte[] a, byte[] b) {
    checkDimensions(a.length, b.length);
    return IMPL.cosine(a, b);
  }

  // --- MemorySegment distance operations ---

  /** Computes the dot product from off-heap float vectors stored in MemorySegments. */
  public static float dotProduct(MemorySegment a, MemorySegment b, int dimensions) {
    return IMPL.dotProduct(a, b, dimensions);
  }

  /** Computes the squared L2 distance from off-heap float vectors stored in MemorySegments. */
  public static float squareDistance(MemorySegment a, MemorySegment b, int dimensions) {
    return IMPL.squareDistance(a, b, dimensions);
  }

  /** Computes the cosine similarity from off-heap float vectors stored in MemorySegments. */
  public static float cosine(MemorySegment a, MemorySegment b, int dimensions) {
    return IMPL.cosine(a, b, dimensions);
  }

  // --- Binary distance ---

  /** Computes the Hamming distance between two binary vectors stored as packed long arrays. */
  public static int hammingDistance(long[] a, long[] b) {
    checkDimensions(a.length, b.length);
    return IMPL.hammingDistance(a, b);
  }

  // --- Vector arithmetic ---

  /** Adds v2 to v1 element-wise in place. */
  public static void addInPlace(float[] v1, float[] v2) {
    checkDimensions(v1.length, v2.length);
    IMPL.addInPlace(v1, v2);
  }

  /** Adds {@code vector[vectorOffset..] * scale} into {@code out[outOffset..]} in place. */
  public static void addScaledInPlace(
      float[] out, int outOffset, float[] vector, int vectorOffset, int length, float scale) {
    checkSubVectorArguments(out, outOffset, vector, vectorOffset, length);
    IMPL.addScaledInPlace(out, outOffset, vector, vectorOffset, length, scale);
  }

  /** Applies {@code silu(gate) * up} over the requested sub-vector range. */
  public static void swiGlu(
      float[] out,
      int outOffset,
      float[] gate,
      int gateOffset,
      float[] up,
      int upOffset,
      int length) {
    checkSubVectorArguments(out, outOffset, gate, gateOffset, length);
    checkSubVectorArguments(out, outOffset, up, upOffset, length);
    IMPL.swiGlu(out, outOffset, gate, gateOffset, up, upOffset, length);
  }

  /** Applies sigmoid in place and writes {@code scale * softplus(value + bias)}. */
  public static void sigmoidAndScaledSoftplus(
      float[] sigmoidValues,
      int sigmoidOffset,
      float[] softplusValues,
      int softplusOffset,
      float[] bias,
      int biasOffset,
      float[] scale,
      int scaleOffset,
      float[] scaledSoftplus,
      int scaledSoftplusOffset,
      int length) {
    checkSubVectorArguments(sigmoidValues, sigmoidOffset, softplusValues, softplusOffset, length);
    checkSubVectorArguments(sigmoidValues, sigmoidOffset, bias, biasOffset, length);
    checkSubVectorArguments(sigmoidValues, sigmoidOffset, scale, scaleOffset, length);
    checkSubVectorArguments(
        sigmoidValues, sigmoidOffset, scaledSoftplus, scaledSoftplusOffset, length);
    IMPL.sigmoidAndScaledSoftplus(
        sigmoidValues,
        sigmoidOffset,
        softplusValues,
        softplusOffset,
        bias,
        biasOffset,
        scale,
        scaleOffset,
        scaledSoftplus,
        scaledSoftplusOffset,
        length);
  }

  /** Applies a tap-major causal depthwise convolution and SiLU, updating history in place. */
  public static void causalDepthwiseConv1dSilu(
      float[] values,
      int valuesOffset,
      float[] history,
      int historyOffset,
      float[] weights,
      int weightsOffset,
      int channels,
      int kernelSize) {
    Objects.requireNonNull(values, "values");
    Objects.requireNonNull(history, "history");
    Objects.requireNonNull(weights, "weights");
    if (channels < 1
        || kernelSize < 2
        || valuesOffset < 0
        || historyOffset < 0
        || weightsOffset < 0) {
      throw new IllegalArgumentException("invalid causal depthwise convolution shape or offset");
    }
    long historyElements = (long) (kernelSize - 1) * channels;
    long weightElements = (long) kernelSize * channels;
    if ((long) valuesOffset + channels > values.length
        || (long) historyOffset + historyElements > history.length
        || (long) weightsOffset + weightElements > weights.length) {
      throw new IllegalArgumentException("causal depthwise convolution buffer is too small");
    }
    IMPL.causalDepthwiseConv1dSilu(
        values, valuesOffset, history, historyOffset, weights, weightsOffset, channels, kernelSize);
  }

  /**
   * Adds a weighted sum of flat, strided matrix rows to {@code out} in ascending row order. Inputs
   * must not alias {@code out}.
   */
  public static void addWeightedRowsInPlace(
      float[] out,
      int outOffset,
      float[] matrix,
      int matrixOffset,
      int rowStride,
      float[] weights,
      int weightsOffset,
      int rows,
      int columns) {
    checkWeightedRowsArguments(
        out, outOffset, matrix, matrixOffset, rowStride, weights, weightsOffset, rows, columns);
    IMPL.addWeightedRowsInPlace(
        out, outOffset, matrix, matrixOffset, rowStride, weights, weightsOffset, rows, columns);
  }

  /** Subtracts v2 from v1 element-wise in place. */
  public static void subInPlace(float[] v1, float[] v2) {
    checkDimensions(v1.length, v2.length);
    IMPL.subInPlace(v1, v2);
  }

  /** Scales each element of the vector by the given multiplier. */
  public static void scale(float[] vector, float multiplier) {
    IMPL.scale(vector, multiplier);
  }

  /** Returns the sum of all elements in the vector. */
  public static float sum(float[] vector) {
    return IMPL.sum(vector);
  }

  // --- Batch distance operations (used by CentroidIndex for centroid scoring) ---

  /**
   * Fills {@code out[i]} with the dot product of {@code query} and {@code matrix[i]} for all rows
   * {@code i} in {@code [0, matrix.length)}. {@code out.length} must be &ge; {@code matrix.length}.
   *
   * <p>Delegates to {@link VectorUtilSupport#matVecDot}, which SIMD implementations override with a
   * fused 4-row kernel that loads each query SIMD chunk once and applies it to 4 rows
   * simultaneously, reducing query memory traffic by 4×.
   */
  public static void batchDotProduct(float[] query, float[][] matrix, float[] out) {
    checkBatchArguments(query, matrix, out, matrix.length);
    IMPL.matVecDot(query, matrix, out, matrix.length);
  }

  /**
   * Fused GEMV dot product over the first {@code numRows} rows of {@code matrix}. Useful when
   * {@code matrix} is a reusable scratch buffer sized for a maximum batch but the current call
   * processes only a prefix.
   */
  public static void batchDotProduct(float[] query, float[][] matrix, float[] out, int numRows) {
    checkBatchArguments(query, matrix, out, numRows);
    IMPL.matVecDot(query, matrix, out, numRows);
  }

  /**
   * Fused GEMV dot product over a flat row-major matrix. Fills {@code out[row]} with the dot
   * product of {@code query} and {@code rowMajorMatrix[row * cols .. row * cols + cols)}.
   *
   * <p>This is the preferred call shape for dense inference tensors because it avoids materializing
   * {@code float[][]} row wrappers around contiguous row-major weights.
   */
  public static void batchDotProduct(
      float[] query, float[] rowMajorMatrix, int rows, int cols, float[] out) {
    checkRowMajorBatchArguments(query, rowMajorMatrix, rows, cols, out);
    IMPL.matVecDot(query, rowMajorMatrix, rows, cols, out);
  }

  /**
   * Fills an output range from offset query and strided matrix rows. Every result is bit-identical
   * to calling this provider's offset {@link #dotProduct(float[], int, float[], int, int)} for that
   * row independently.
   *
   * <p>The output must not alias either input array.
   */
  public static void batchDotProductExact(
      float[] query,
      int queryOffset,
      float[] matrix,
      int matrixOffset,
      int rowStride,
      int rows,
      int columns,
      float[] out,
      int outOffset) {
    checkExactStridedBatchArguments(
        query, queryOffset, matrix, matrixOffset, rowStride, rows, columns, out, outOffset);
    IMPL.matVecDotExact(
        query, queryOffset, matrix, matrixOffset, rowStride, rows, columns, out, outOffset);
  }

  /**
   * Fused GEMV over a little-endian GGUF F32 matrix stored in mapped or off-heap memory.
   *
   * <p>This avoids copying the full matrix to a temporary heap array before each projection.
   */
  public static void ggufF32BatchDotProduct(
      float[] query, MemorySegment weight, int rows, int cols, float[] out) {
    checkGgufF32BatchArguments(query, weight, rows, cols, out);
    IMPL.ggufF32MatVecDot(query, weight, rows, cols, out);
  }

  /**
   * Multiplies a row-major symmetric signed-INT4 matrix with separately stored binary16 group
   * scales by a full-precision vector.
   */
  public static void packedInt4GroupMatVec(
      float[] input,
      MemorySegment packed,
      MemorySegment scales,
      int rows,
      int columns,
      int groupSize,
      float[] output) {
    checkPackedInt4GroupArguments(input, packed, scales, rows, columns, groupSize, output, false);
    IMPL.packedInt4GroupMatVec(input, packed, scales, rows, columns, groupSize, output);
  }

  /**
   * Multiplies a symmetric signed-INT4 tensor stored as {@code [input, packed-output]} by a
   * full-precision vector.
   */
  public static void packedInt4GroupRightMatVec(
      float[] input,
      MemorySegment packed,
      MemorySegment scales,
      int inputs,
      int outputs,
      int groupSize,
      float[] output) {
    checkPackedInt4GroupArguments(input, packed, scales, inputs, outputs, groupSize, output, true);
    IMPL.packedInt4GroupRightMatVec(input, packed, scales, inputs, outputs, groupSize, output);
  }

  /**
   * Batched form of {@link #packedInt4GroupMatVec}; inputs and outputs are contiguous batch-major
   * rows.
   */
  public static void packedInt4GroupMatVecBatch(
      float[] input,
      int batchSize,
      MemorySegment packed,
      MemorySegment scales,
      int rows,
      int columns,
      int groupSize,
      float[] output) {
    checkPackedInt4GroupBatchArguments(
        input, batchSize, packed, scales, rows, columns, groupSize, output, false);
    IMPL.packedInt4GroupMatVecBatch(
        input, batchSize, packed, scales, rows, columns, groupSize, output);
  }

  /**
   * Batched form of {@link #packedInt4GroupRightMatVec}; inputs and outputs are contiguous
   * batch-major rows.
   */
  public static void packedInt4GroupRightMatVecBatch(
      float[] input,
      int batchSize,
      MemorySegment packed,
      MemorySegment scales,
      int inputs,
      int outputs,
      int groupSize,
      float[] output) {
    checkPackedInt4GroupBatchArguments(
        input, batchSize, packed, scales, inputs, outputs, groupSize, output, true);
    IMPL.packedInt4GroupRightMatVecBatch(
        input, batchSize, packed, scales, inputs, outputs, groupSize, output);
  }

  /** Prepares groupwise signed-INT8 activations for adjacent-nibble packed-INT4 products. */
  public static void quantizeSignedInt8GroupsForPackedInt4(
      float[] input,
      int batchSize,
      int columns,
      int groupSize,
      byte[] quantized,
      float[] inputScales) {
    Objects.requireNonNull(input, "input");
    Objects.requireNonNull(quantized, "quantized");
    Objects.requireNonNull(inputScales, "inputScales");
    checkPackedInt4ActivationGeometry(batchSize, columns, groupSize);
    int inputEntries = checkedProduct(batchSize, columns, "batched activation length");
    int scaleEntries =
        checkedProduct(batchSize, columns / groupSize, "batched activation scale length");
    if (input.length < inputEntries
        || quantized.length < inputEntries
        || inputScales.length < scaleEntries) {
      throw new IllegalArgumentException(
          "activation, quantized, and scale buffers must cover "
              + inputEntries
              + "/"
              + inputEntries
              + "/"
              + scaleEntries);
    }
    IMPL.quantizeSignedInt8GroupsForPackedInt4(
        input, batchSize, columns, groupSize, quantized, inputScales);
  }

  /** Executes a packed-INT4 batch product from prequantized signed-INT8 activation groups. */
  public static void packedInt4GroupMatVecBatchPreparedInt8(
      byte[] quantizedInput,
      float[] inputScales,
      int batchSize,
      MemorySegment packed,
      MemorySegment weightScales,
      int rows,
      int columns,
      int groupSize,
      float[] output) {
    Objects.requireNonNull(quantizedInput, "quantizedInput");
    Objects.requireNonNull(inputScales, "inputScales");
    Objects.requireNonNull(output, "output");
    checkPackedInt4ActivationGeometry(batchSize, columns, groupSize);
    checkPackedInt4GroupGeometryAndStorage(packed, weightScales, rows, columns, groupSize, false);
    int inputEntries = checkedProduct(batchSize, columns, "quantized activation length");
    int scaleEntries =
        checkedProduct(batchSize, columns / groupSize, "quantized activation scale length");
    int outputEntries = checkedProduct(batchSize, rows, "batched output length");
    if (quantizedInput.length < inputEntries
        || inputScales.length < scaleEntries
        || output.length < outputEntries) {
      throw new IllegalArgumentException(
          "quantized activation, scale, and output buffers must cover "
              + inputEntries
              + "/"
              + scaleEntries
              + "/"
              + outputEntries);
    }
    IMPL.packedInt4GroupMatVecBatchPreparedInt8(
        quantizedInput,
        inputScales,
        batchSize,
        packed,
        weightScales,
        rows,
        columns,
        groupSize,
        output);
  }

  /**
   * Dot product of a full-precision query with one GGUF Q4_0 quantized row.
   *
   * <p>The operation fuses Q4_0 dequantization and dot-product accumulation without allocating a
   * temporary decoded row.
   */
  public static float ggufQ4_0DotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    checkGgufQuantizedDotArguments(
        query, qWeight, byteOffset, dimensions, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    return IMPL.ggufQ4_0DotProduct(query, qWeight, byteOffset, dimensions);
  }

  /**
   * Dot product of a full-precision query with one GGUF Q4_K quantized row.
   *
   * <p>The operation fuses Q4_K dequantization and dot-product accumulation without allocating a
   * temporary decoded row.
   */
  public static float ggufQ4_KDotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    checkGgufQuantizedDotArguments(
        query,
        qWeight,
        byteOffset,
        dimensions,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    return IMPL.ggufQ4_KDotProduct(query, qWeight, byteOffset, dimensions);
  }

  /** Dequantizes GGUF Q4_K blocks into a caller-owned float array. */
  public static void ggufQ4_KDequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    Objects.requireNonNull(qWeight, "qWeight");
    Objects.requireNonNull(out, "out");
    if (byteOffset < 0) {
      throw new IllegalArgumentException("byteOffset must be >= 0: " + byteOffset);
    }
    if (outOffset < 0 || dimensions < 0 || outOffset > out.length - dimensions) {
      throw new IllegalArgumentException(
          "out range is invalid: offset="
              + outOffset
              + ", dimensions="
              + dimensions
              + ", length="
              + out.length);
    }
    if (dimensions % VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE != 0) {
      throw new IllegalArgumentException(
          "GGUF Q4_K dimensions must be a multiple of 256: " + dimensions);
    }
    long required =
        byteOffset
            + ggufQuantizedRowBytes(
                dimensions,
                VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
                VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    if (required < byteOffset || required > qWeight.byteSize()) {
      throw new IllegalArgumentException(
          "qWeight byteSize is too small for requested values: "
              + qWeight.byteSize()
              + " < "
              + required);
    }
    IMPL.ggufQ4_KDequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  /** Dot product of a full-precision query with one GGUF Q5_K quantized row. */
  public static float ggufQ5_KDotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    checkGgufQuantizedDotArguments(
        query,
        qWeight,
        byteOffset,
        dimensions,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    return IMPL.ggufQ5_KDotProduct(query, qWeight, byteOffset, dimensions);
  }

  /** Dequantizes GGUF Q5_K blocks into a caller-owned float array. */
  public static void ggufQ5_KDequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    Objects.requireNonNull(qWeight, "qWeight");
    Objects.requireNonNull(out, "out");
    if (byteOffset < 0) {
      throw new IllegalArgumentException("byteOffset must be >= 0: " + byteOffset);
    }
    if (outOffset < 0 || dimensions < 0 || outOffset > out.length - dimensions) {
      throw new IllegalArgumentException(
          "out range is invalid: offset="
              + outOffset
              + ", dimensions="
              + dimensions
              + ", length="
              + out.length);
    }
    if (dimensions % VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE != 0) {
      throw new IllegalArgumentException(
          "GGUF Q5_K dimensions must be a multiple of 256: " + dimensions);
    }
    long required =
        byteOffset
            + ggufQuantizedRowBytes(
                dimensions,
                VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
                VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    if (required < byteOffset || required > qWeight.byteSize()) {
      throw new IllegalArgumentException(
          "qWeight byteSize is too small for requested values: "
              + qWeight.byteSize()
              + " < "
              + required);
    }
    IMPL.ggufQ5_KDequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  /** Dot product of a full-precision query with one GGUF Q5_0 quantized row. */
  public static float ggufQ5_0DotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    checkGgufQuantizedDotArguments(
        query, qWeight, byteOffset, dimensions, VectorUtilSupport.GGUF_Q5_0_BLOCK_BYTES);
    return IMPL.ggufQ5_0DotProduct(query, qWeight, byteOffset, dimensions);
  }

  /** Dequantizes GGUF Q5_0 blocks into a caller-owned float array. */
  public static void ggufQ5_0Dequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    Objects.requireNonNull(qWeight, "qWeight");
    Objects.requireNonNull(out, "out");
    if (byteOffset < 0) {
      throw new IllegalArgumentException("byteOffset must be >= 0: " + byteOffset);
    }
    if (outOffset < 0 || dimensions < 0 || outOffset > out.length - dimensions) {
      throw new IllegalArgumentException(
          "out range is invalid: offset="
              + outOffset
              + ", dimensions="
              + dimensions
              + ", length="
              + out.length);
    }
    if (dimensions % VectorUtilSupport.GGUF_Q_BLOCK_SIZE != 0) {
      throw new IllegalArgumentException(
          "GGUF Q5_0 dimensions must be a multiple of 32: " + dimensions);
    }
    long required =
        byteOffset
            + ggufQuantizedRowBytes(
                dimensions,
                VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
                VectorUtilSupport.GGUF_Q5_0_BLOCK_BYTES);
    if (required < byteOffset || required > qWeight.byteSize()) {
      throw new IllegalArgumentException(
          "qWeight byteSize is too small for requested values: "
              + qWeight.byteSize()
              + " < "
              + required);
    }
    IMPL.ggufQ5_0Dequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  /**
   * Dot product of a full-precision query with one GGUF Q8_0 quantized row.
   *
   * <p>The operation fuses Q8_0 dequantization and dot-product accumulation without allocating a
   * temporary decoded row.
   */
  public static float ggufQ8_0DotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    checkGgufQuantizedDotArguments(
        query, qWeight, byteOffset, dimensions, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    return IMPL.ggufQ8_0DotProduct(query, qWeight, byteOffset, dimensions);
  }

  /**
   * Dot product of a full-precision query with one GGUF Q6_K quantized row.
   *
   * <p>The operation fuses Q6_K dequantization and dot-product accumulation without allocating a
   * temporary decoded row.
   */
  public static float ggufQ6_KDotProduct(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions) {
    checkGgufQuantizedDotArguments(
        query,
        qWeight,
        byteOffset,
        dimensions,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_BYTES);
    return IMPL.ggufQ6_KDotProduct(query, qWeight, byteOffset, dimensions);
  }

  /** Dequantizes GGUF Q6_K blocks into a caller-owned float array. */
  public static void ggufQ6_KDequantize(
      MemorySegment qWeight, long byteOffset, float[] out, int outOffset, int dimensions) {
    Objects.requireNonNull(qWeight, "qWeight");
    Objects.requireNonNull(out, "out");
    if (byteOffset < 0) {
      throw new IllegalArgumentException("byteOffset must be >= 0: " + byteOffset);
    }
    if (outOffset < 0 || dimensions < 0 || outOffset > out.length - dimensions) {
      throw new IllegalArgumentException(
          "out range is invalid: offset="
              + outOffset
              + ", dimensions="
              + dimensions
              + ", length="
              + out.length);
    }
    if (dimensions % VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE != 0) {
      throw new IllegalArgumentException(
          "GGUF Q6_K dimensions must be a multiple of 256: " + dimensions);
    }
    long required =
        byteOffset
            + ggufQuantizedRowBytes(
                dimensions,
                VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE,
                VectorUtilSupport.GGUF_Q6_K_BLOCK_BYTES);
    if (required < byteOffset || required > qWeight.byteSize()) {
      throw new IllegalArgumentException(
          "qWeight byteSize is too small for requested values: "
              + qWeight.byteSize()
              + " < "
              + required);
    }
    IMPL.ggufQ6_KDequantize(qWeight, byteOffset, out, outOffset, dimensions);
  }

  /** Batched row-major GEMV over GGUF Q4_0 rows. */
  public static void ggufQ4_0BatchDotProduct(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    checkGgufQuantizedBatchArguments(
        query, qWeight, rows, cols, out, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    IMPL.ggufQ4_0MatVecDot(query, qWeight, rows, cols, out);
  }

  /**
   * GGML-compatible GEMV over Q4_0 rows using a Q8_0-quantized activation vector.
   *
   * <p>The query is quantized once per call into caller-owned scratch arrays, then reused for every
   * matrix row.
   *
   * @param q8Quants scratch space with at least {@code cols} entries
   * @param q8Scales scratch space with at least {@code cols / 32} entries
   * @param q8ZeroPointCorrections scratch space with at least {@code cols / 4} entries; kernels
   *     using unsigned Q4 arithmetic populate it during activation quantization
   */
  public static void ggufQ4_0Q8_0BatchDotProduct(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections) {
    ggufQ4_0Q8_0BatchDotProduct(
        query,
        qWeight,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        GgufQ4Kernel.WIDENED);
  }

  /** Q4_0 by Q8_0 GEMV with an explicit arithmetic-kernel policy. */
  public static void ggufQ4_0Q8_0BatchDotProduct(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      GgufQ4Kernel kernel) {
    checkGgufQuantizedBatchArguments(
        query, qWeight, rows, cols, out, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    checkGgufQ4CorrectionScratch(q8ZeroPointCorrections, cols);
    IMPL.ggufQ4_0Q8_0MatVecDot(
        query,
        qWeight,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        Objects.requireNonNull(kernel, "kernel"));
  }

  /**
   * Multiplies two Q4_0 matrices by the same activation with one Q8_0 quantization and one row
   * dispatch.
   *
   * <p>This is intended for transformer projections such as SwiGLU gate/up matrices that consume
   * the same normalized activation.
   */
  public static void ggufQ4_0Q8_0DualBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections) {
    ggufQ4_0Q8_0DualBatchDotProduct(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        GgufQ4Kernel.WIDENED);
  }

  /** Two Q4_0 projections with an explicit arithmetic-kernel policy. */
  public static void ggufQ4_0Q8_0DualBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      GgufQ4Kernel kernel) {
    checkGgufQuantizedBatchArguments(
        query, firstWeight, firstRows, cols, firstOut, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query, secondWeight, secondRows, cols, secondOut, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    checkGgufQ4CorrectionScratch(q8ZeroPointCorrections, cols);
    IMPL.ggufQ4_0Q8_0DualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        Objects.requireNonNull(kernel, "kernel"));
  }

  /**
   * Multiplies three Q4_0 matrices by the same activation with one Q8_0 quantization and one row
   * dispatch.
   *
   * <p>This is intended for grouped query/key/value transformer projections.
   */
  public static void ggufQ4_0Q8_0TripleBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections) {
    ggufQ4_0Q8_0TripleBatchDotProduct(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        GgufQ4Kernel.WIDENED);
  }

  /** Three Q4_0 projections with an explicit arithmetic-kernel policy. */
  public static void ggufQ4_0Q8_0TripleBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      GgufQ4Kernel kernel) {
    checkGgufQuantizedBatchArguments(
        query, firstWeight, firstRows, cols, firstOut, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query, secondWeight, secondRows, cols, secondOut, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query, thirdWeight, thirdRows, cols, thirdOut, VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    checkGgufQ4CorrectionScratch(q8ZeroPointCorrections, cols);
    IMPL.ggufQ4_0Q8_0TripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        Objects.requireNonNull(kernel, "kernel"));
  }

  /**
   * Multiplies one Q4_0 matrix by a batch-major collection of activation vectors.
   *
   * <p>{@code queries} is laid out as {@code [batchSize][cols]} and {@code out} as {@code
   * [batchSize][rows]}. Activation quantization scratch is caller-owned so repeated prefill calls
   * do not allocate in the hot path.
   *
   * @param q8Quants scratch space with at least {@code batchSize * cols} entries
   * @param q8Scales scratch space with at least {@code batchSize * (cols / 32)} entries
   * @param q8ZeroPointCorrections scratch space with at least {@code batchSize * cols / 4} entries;
   *     kernels using unsigned Q4 arithmetic populate it during activation quantization
   */
  public static void ggufQ4_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections) {
    ggufQ4_0Q8_0BatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        GgufQ4Kernel.WIDENED);
  }

  /** Q4_0 batched matrix multiplication with an explicit arithmetic-kernel policy. */
  public static void ggufQ4_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      GgufQ4Kernel kernel) {
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    ggufQ4_0Q8_0BatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        new float[checkedProduct(outputEntries, 8, "Q4 lane scratch")],
        kernel);
  }

  /**
   * Allocation-free Q4_0 batched matrix multiplication with caller-owned reduction lanes.
   *
   * @param q8ZeroPointCorrections scratch space with at least {@code batchSize * cols / 4} entries
   * @param laneScratch scratch space with at least {@code batchSize * rows * 8} entries
   */
  public static void ggufQ4_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch) {
    ggufQ4_0Q8_0BatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        GgufQ4Kernel.WIDENED);
  }

  /** Allocation-free Q4_0 batched matrix multiplication with an explicit kernel policy. */
  public static void ggufQ4_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    Objects.requireNonNull(queries, "queries");
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(q8Quants, "q8Quants");
    Objects.requireNonNull(q8Scales, "q8Scales");
    Objects.requireNonNull(q8ZeroPointCorrections, "q8ZeroPointCorrections");
    Objects.requireNonNull(laneScratch, "laneScratch");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    int queryEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    int laneEntries = checkedProduct(outputEntries, 8, "Q4 lane scratch");
    int scaleEntries =
        checkedProduct(batchSize, cols / VectorUtilSupport.GGUF_Q_BLOCK_SIZE, "batch scales");
    if (queries.length < queryEntries) {
      throw new IllegalArgumentException(
          "queries.length must be >= batchSize * cols: " + queries.length + " < " + queryEntries);
    }
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    if (q8Quants.length < queryEntries) {
      throw new IllegalArgumentException(
          "q8Quants.length must be >= batchSize * cols: " + q8Quants.length + " < " + queryEntries);
    }
    if (q8Scales.length < scaleEntries) {
      throw new IllegalArgumentException(
          "q8Scales.length must be >= batch scales: " + q8Scales.length + " < " + scaleEntries);
    }
    checkGgufQ4CorrectionScratch(q8ZeroPointCorrections, queryEntries);
    if (laneScratch.length < laneEntries) {
      throw new IllegalArgumentException(
          "lane scratch length must be >= batchSize * rows * 8: "
              + laneScratch.length
              + " < "
              + laneEntries);
    }
    IMPL.ggufQ4_0Q8_0BatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        Objects.requireNonNull(kernel, "kernel"));
  }

  /**
   * Computes a non-empty Q4_0 output-row range from a caller-prequantized activation batch.
   *
   * <p>This low-level operation performs no quantization and no worker publication, allowing a
   * {@link GgufStagePlan} to compose dependent matrix stages without nested scheduling.
   */
  public static void ggufQ4_0Q8_0BatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    if (fromRow < 0 || fromRow >= toRow || toRow > rows) {
      throw new IndexOutOfBoundsException(
          "row range must satisfy 0 <= fromRow < toRow <= rows: "
              + fromRow
              + ".."
              + toRow
              + " for "
              + rows);
    }
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(activation, "activation");
    Objects.requireNonNull(laneScratch, "laneScratch");
    Objects.requireNonNull(kernel, "kernel");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    if (batchSize > activation.batchCapacity()) {
      throw new IllegalArgumentException(
          "batchSize exceeds activation capacity: "
              + batchSize
              + " > "
              + activation.batchCapacity());
    }
    if (cols != activation.dimensions()) {
      throw new IllegalArgumentException(
          "cols must equal activation dimensions: " + cols + " != " + activation.dimensions());
    }
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    checkGgufQ4LaneScratch(laneScratch, batchSize, rows, "Q4 row-range lane scratch");
    IMPL.ggufQ4_0Q8_0BatchedMatmulRows(
        qWeight, batchSize, rows, cols, fromRow, toRow, out, activation, laneScratch, kernel);
  }

  /** Two Q4_0 matrices over an activation batch with one Q8_0 quantization and row dispatch. */
  public static void ggufQ4_0Q8_0DualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch) {
    ggufQ4_0Q8_0DualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        GgufQ4Kernel.WIDENED);
  }

  /** Two Q4_0 batched projections with an explicit arithmetic-kernel policy. */
  public static void ggufQ4_0Q8_0DualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    checkGgufQuantizedBatchedArguments(
        queries,
        firstWeight,
        batchSize,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        secondWeight,
        batchSize,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    int activationEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    checkGgufActivationScratch(
        q8Quants, q8Scales, activationEntries, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    checkGgufQ4CorrectionScratch(q8ZeroPointCorrections, activationEntries);
    checkGgufQ4LaneScratch(
        laneScratch, batchSize, Math.addExact(firstRows, secondRows), "dual Q4 lane scratch");
    IMPL.ggufQ4_0Q8_0DualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        Objects.requireNonNull(kernel, "kernel"));
  }

  /** Three Q4_0 matrices over an activation batch with one Q8_0 quantization and row dispatch. */
  public static void ggufQ4_0Q8_0TripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch) {
    ggufQ4_0Q8_0TripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        GgufQ4Kernel.WIDENED);
  }

  /** Three Q4_0 batched projections with an explicit arithmetic-kernel policy. */
  public static void ggufQ4_0Q8_0TripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      int[] q8ZeroPointCorrections,
      float[] laneScratch,
      GgufQ4Kernel kernel) {
    checkGgufQuantizedBatchedArguments(
        queries,
        firstWeight,
        batchSize,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        secondWeight,
        batchSize,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        thirdWeight,
        batchSize,
        thirdRows,
        cols,
        thirdOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_0_BLOCK_BYTES);
    int activationEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    checkGgufActivationScratch(
        q8Quants, q8Scales, activationEntries, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    checkGgufQ4CorrectionScratch(q8ZeroPointCorrections, activationEntries);
    int totalRows = Math.addExact(Math.addExact(firstRows, secondRows), thirdRows);
    checkGgufQ4LaneScratch(laneScratch, batchSize, totalRows, "triple Q4 lane scratch");
    IMPL.ggufQ4_0Q8_0TripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8ZeroPointCorrections,
        laneScratch,
        Objects.requireNonNull(kernel, "kernel"));
  }

  /** Batched row-major GEMV over GGUF Q4_K rows. */
  public static void ggufQ4_KBatchDotProduct(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    checkGgufQuantizedBatchArguments(
        query,
        qWeight,
        rows,
        cols,
        out,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    IMPL.ggufQ4_KMatVecDot(query, qWeight, rows, cols, out);
  }

  /**
   * GGML-compatible GEMV over Q4_K rows using a Q8_K-quantized activation vector.
   *
   * <p>The query is quantized once per call into caller-owned scratch arrays, then reused for every
   * matrix row. The 16-value sums carry Q8_K's block sums used by Q4_K's minimum correction.
   *
   * @param q8Quants scratch space with at least {@code cols} entries
   * @param q8Scales scratch space with at least {@code cols / 256} entries
   * @param q8Sums scratch space with at least {@code cols / 16} entries
   */
  public static void ggufQ4_KQ8_KBatchDotProduct(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    checkGgufQuantizedBatchArguments(
        query,
        qWeight,
        rows,
        cols,
        out,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, cols);
    IMPL.ggufQ4_KQ8_KMatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales, q8Sums);
  }

  /**
   * Multiplies one Q4_K matrix by a batch-major collection of activation vectors.
   *
   * <p>{@code queries} is laid out as {@code [batchSize][cols]} and {@code out} as {@code
   * [batchSize][rows]}. Each activation row is quantized independently to Q8_K in caller-owned
   * scratch before the matrix rows are evaluated.
   *
   * @param q8Quants scratch space with at least {@code batchSize * cols} entries
   * @param q8Scales scratch space with at least {@code batchSize * (cols / 256)} entries
   * @param q8Sums scratch space with at least {@code batchSize * (cols / 16)} entries
   */
  public static void ggufQ4_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    ggufQ4_KQ8_KBatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        q8Sums,
        GgufBatchedMatmulKernel.active());
  }

  /**
   * Multiplies one Q4_K matrix by batch-major activations using an explicit arithmetic {@code
   * kernel}. Arguments are validated identically for every kernel.
   *
   * @throws IllegalStateException if {@code kernel} is {@link GgufBatchedMatmulKernel#BAND_F32} and
   *     the Vector API provider is not active
   */
  public static void ggufQ4_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums,
      GgufBatchedMatmulKernel kernel) {
    Objects.requireNonNull(kernel, "kernel");
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    Objects.requireNonNull(queries, "queries");
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(q8Quants, "q8Quants");
    Objects.requireNonNull(q8Scales, "q8Scales");
    Objects.requireNonNull(q8Sums, "q8Sums");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    int queryEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    int scaleEntries =
        checkedProduct(
            batchSize, cols / VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE, "batch Q8_K scales");
    int sumEntries =
        checkedProduct(
            batchSize, cols / VectorUtilSupport.GGUF_Q8_K_SUM_BLOCK_SIZE, "batch Q8_K sums");
    if (queries.length < queryEntries) {
      throw new IllegalArgumentException(
          "queries.length must be >= batchSize * cols: " + queries.length + " < " + queryEntries);
    }
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    if (q8Quants.length < queryEntries) {
      throw new IllegalArgumentException(
          "q8Quants.length must be >= batchSize * cols: " + q8Quants.length + " < " + queryEntries);
    }
    if (q8Scales.length < scaleEntries) {
      throw new IllegalArgumentException(
          "q8Scales.length must be >= batch Q8_K scales: "
              + q8Scales.length
              + " < "
              + scaleEntries);
    }
    if (q8Sums.length < sumEntries) {
      throw new IllegalArgumentException(
          "q8Sums.length must be >= batch Q8_K sums: " + q8Sums.length + " < " + sumEntries);
    }
    boolean band = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q4_K, batchSize);
    if (band) {
      withRoutedTiming(
          GgufBatchedMatmulKernel.FORMAT_Q4_K,
          band,
          () -> GgufBandGemm.ggufQ4_K(queries, qWeight, batchSize, rows, cols, out));
      return;
    }
    withRoutedTiming(
        GgufBatchedMatmulKernel.FORMAT_Q4_K,
        band,
        () ->
            IMPL.ggufQ4_KQ8_KBatchedMatmul(
                queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales, q8Sums));
  }

  /**
   * Multiplies two Q4_K matrices by a batch of activations with one Q8_K quantization pass and one
   * row dispatch.
   */
  public static void ggufQ4_KQ8_KDualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    ggufQ4_KQ8_KDualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums,
        GgufBatchedMatmulKernel.active());
  }

  /** {@link #ggufQ4_KQ8_KDualBatchedMatmul} with an explicit arithmetic {@code kernel}. */
  public static void ggufQ4_KQ8_KDualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums,
      GgufBatchedMatmulKernel kernel) {
    checkGgufQuantizedBatchedArguments(
        queries,
        firstWeight,
        batchSize,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        secondWeight,
        batchSize,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    int activationEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    checkGgufActivationScratch(
        q8Quants, q8Scales, activationEntries, VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, activationEntries);
    boolean firstBand = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q4_K, batchSize);
    boolean secondBand = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q4_K, batchSize);
    GgufBatchedMatmulKernel.recordGrouped(GgufBatchedMatmulKernel.FORMAT_Q4_K, batchSize);
    if (firstBand && secondBand) {
      GgufBandGemm.ggufQ4_K(queries, firstWeight, batchSize, firstRows, cols, firstOut);
      GgufBandGemm.ggufQ4_K(queries, secondWeight, batchSize, secondRows, cols, secondOut);
      return;
    }
    IMPL.ggufQ4_KQ8_KDualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  /** Multiplies two Q4_K matrices by one shared Q8_K activation quantization and row dispatch. */
  public static void ggufQ4_KQ8_KDualBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    checkGgufQuantizedBatchArguments(
        query,
        firstWeight,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        secondWeight,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, cols);
    IMPL.ggufQ4_KQ8_KDualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  /** Multiplies three Q4_K matrices by one shared Q8_K activation quantization and row dispatch. */
  public static void ggufQ4_KQ8_KTripleBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    checkGgufQuantizedBatchArguments(
        query,
        firstWeight,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        secondWeight,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        thirdWeight,
        thirdRows,
        cols,
        thirdOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, cols);
    IMPL.ggufQ4_KQ8_KTripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  /**
   * Multiplies two Q4_K matrices and one Q6_K matrix by one shared Q8_K activation quantization and
   * row dispatch.
   */
  public static void ggufQ4_KQ4_KQ6_KQ8_KTripleBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    checkGgufQuantizedBatchArguments(
        query,
        firstWeight,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        secondWeight,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        thirdWeight,
        thirdRows,
        cols,
        thirdOut,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, cols);
    IMPL.ggufQ4_KQ4_KQ6_KQ8_KTripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  /**
   * Multiplies two Q4_K matrices and one Q6_K matrix by a batch of activations with one Q8_K
   * quantization pass and one row dispatch.
   */
  public static void ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums,
        GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
  }

  /**
   * Multiplies two Q4_K matrices and one Q6_K matrix by a batch of activations using an explicit
   * Q6_K register-tile strategy.
   */
  public static void ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums,
      GgufQ6BatchedKernel q6Kernel) {
    ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums,
        q6Kernel,
        GgufBatchedMatmulKernel.active());
  }

  /**
   * {@link #ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul} with an explicit arithmetic {@code kernel}.
   * Each matrix is routed by its own format; when only the Q4_K matrices take the band arm, the
   * Q6_K matrix runs the single-matrix integer kernel (one extra activation quantization pass).
   */
  public static void ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums,
      GgufQ6BatchedKernel q6Kernel,
      GgufBatchedMatmulKernel kernel) {
    Objects.requireNonNull(q6Kernel, "q6Kernel");
    checkGgufQuantizedBatchedArguments(
        queries,
        firstWeight,
        batchSize,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        secondWeight,
        batchSize,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q4_K_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        thirdWeight,
        batchSize,
        thirdRows,
        cols,
        thirdOut,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_BYTES);
    int activationEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    checkGgufActivationScratch(
        q8Quants, q8Scales, activationEntries, VectorUtilSupport.GGUF_Q4_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, activationEntries);
    boolean firstBand = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q4_K, batchSize);
    boolean secondBand = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q4_K, batchSize);
    boolean thirdBand = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q6_K, batchSize);
    GgufBatchedMatmulKernel.recordGrouped(GgufBatchedMatmulKernel.FORMAT_Q4_K, batchSize);
    GgufBatchedMatmulKernel.recordGrouped(GgufBatchedMatmulKernel.FORMAT_Q6_K, batchSize);
    if (firstBand || thirdBand) {
      if (firstBand && secondBand) {
        GgufBandGemm.ggufQ4_K(queries, firstWeight, batchSize, firstRows, cols, firstOut);
        GgufBandGemm.ggufQ4_K(queries, secondWeight, batchSize, secondRows, cols, secondOut);
      } else {
        IMPL.ggufQ4_KQ8_KDualBatchedMatmul(
            queries,
            firstWeight,
            firstRows,
            firstOut,
            secondWeight,
            secondRows,
            secondOut,
            batchSize,
            cols,
            q8Quants,
            q8Scales,
            q8Sums);
      }
      if (thirdBand) {
        GgufBandGemm.ggufQ6_K(queries, thirdWeight, batchSize, thirdRows, cols, thirdOut);
      } else {
        IMPL.ggufQ6_KQ8_KBatchedMatmul(
            queries,
            thirdWeight,
            batchSize,
            thirdRows,
            cols,
            thirdOut,
            q8Quants,
            q8Scales,
            q6Kernel);
      }
      return;
    }
    IMPL.ggufQ4_KQ4_KQ6_KQ8_KTripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        q8Sums,
        q6Kernel);
  }

  /** Batched row-major GEMV over GGUF Q5_K rows. */
  public static void ggufQ5_KBatchDotProduct(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    checkGgufQuantizedBatchArguments(
        query,
        qWeight,
        rows,
        cols,
        out,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    IMPL.ggufQ5_KMatVecDot(query, qWeight, rows, cols, out);
  }

  /**
   * GGML-compatible GEMV over Q5_K rows using a Q8_K-quantized activation vector.
   *
   * @param q8Quants scratch space with at least {@code cols} entries
   * @param q8Scales scratch space with at least {@code cols / 256} entries
   * @param q8Sums scratch space with at least {@code cols / 16} entries
   */
  public static void ggufQ5_KQ8_KBatchDotProduct(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    checkGgufQuantizedBatchArguments(
        query,
        qWeight,
        rows,
        cols,
        out,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, cols);
    IMPL.ggufQ5_KQ8_KMatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales, q8Sums);
  }

  /**
   * Multiplies one Q5_K matrix by a batch-major collection of activation vectors.
   *
   * <p>{@code queries} is laid out as {@code [batchSize][cols]} and {@code out} as {@code
   * [batchSize][rows]}. Each activation row is quantized independently to Q8_K in caller-owned
   * scratch before the matrix rows are evaluated.
   *
   * @param q8Quants scratch space with at least {@code batchSize * cols} entries
   * @param q8Scales scratch space with at least {@code batchSize * (cols / 256)} entries
   * @param q8Sums scratch space with at least {@code batchSize * (cols / 16)} entries
   */
  public static void ggufQ5_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    Objects.requireNonNull(queries, "queries");
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(q8Quants, "q8Quants");
    Objects.requireNonNull(q8Scales, "q8Scales");
    Objects.requireNonNull(q8Sums, "q8Sums");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    int queryEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    int scaleEntries =
        checkedProduct(
            batchSize, cols / VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE, "batch Q8_K scales");
    int sumEntries =
        checkedProduct(
            batchSize, cols / VectorUtilSupport.GGUF_Q8_K_SUM_BLOCK_SIZE, "batch Q8_K sums");
    if (queries.length < queryEntries) {
      throw new IllegalArgumentException(
          "queries.length must be >= batchSize * cols: " + queries.length + " < " + queryEntries);
    }
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    if (q8Quants.length < queryEntries) {
      throw new IllegalArgumentException(
          "q8Quants.length must be >= batchSize * cols: " + q8Quants.length + " < " + queryEntries);
    }
    if (q8Scales.length < scaleEntries) {
      throw new IllegalArgumentException(
          "q8Scales.length must be >= batch Q8_K scales: "
              + q8Scales.length
              + " < "
              + scaleEntries);
    }
    if (q8Sums.length < sumEntries) {
      throw new IllegalArgumentException(
          "q8Sums.length must be >= batch Q8_K sums: " + q8Sums.length + " < " + sumEntries);
    }
    IMPL.ggufQ5_KQ8_KBatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales, q8Sums);
  }

  /** Multiplies two Q5_K matrices by one shared Q8_K activation quantization and row dispatch. */
  public static void ggufQ5_KQ8_KDualBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    checkGgufQuantizedBatchArguments(
        query,
        firstWeight,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        secondWeight,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, cols);
    IMPL.ggufQ5_KQ8_KDualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  /** Multiplies three Q5_K matrices by one shared Q8_K activation quantization and row dispatch. */
  public static void ggufQ5_KQ8_KTripleBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      short[] q8Sums) {
    checkGgufQuantizedBatchArguments(
        query,
        firstWeight,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        secondWeight,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query,
        thirdWeight,
        thirdRows,
        cols,
        thirdOut,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q5_K_BLOCK_SIZE);
    checkGgufQ8KSums(q8Sums, cols);
    IMPL.ggufQ5_KQ8_KTripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales,
        q8Sums);
  }

  /** Batched row-major GEMV over GGUF Q5_0 rows. */
  public static void ggufQ5_0BatchDotProduct(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    checkGgufQuantizedBatchArguments(
        query, qWeight, rows, cols, out, VectorUtilSupport.GGUF_Q5_0_BLOCK_BYTES);
    IMPL.ggufQ5_0MatVecDot(query, qWeight, rows, cols, out);
  }

  /**
   * GGML-compatible GEMV over Q5_0 rows using a Q8_0-quantized activation vector.
   *
   * @param q8Quants scratch space with at least {@code cols} entries
   * @param q8Scales scratch space with at least {@code cols / 32} entries
   */
  public static void ggufQ5_0Q8_0BatchDotProduct(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    checkGgufQuantizedBatchArguments(
        query, qWeight, rows, cols, out, VectorUtilSupport.GGUF_Q5_0_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    IMPL.ggufQ5_0Q8_0MatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales);
  }

  /**
   * Multiplies one Q5_0 matrix by a batch-major collection of activation vectors.
   *
   * <p>{@code queries} is laid out as {@code [batchSize][cols]} and {@code out} as {@code
   * [batchSize][rows]}. Each activation row is quantized independently to Q8_0 in caller-owned
   * scratch before the matrix rows are evaluated.
   *
   * @param q8Quants scratch space with at least {@code batchSize * cols} entries
   * @param q8Scales scratch space with at least {@code batchSize * (cols / 32)} entries
   */
  public static void ggufQ5_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    Objects.requireNonNull(queries, "queries");
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(q8Quants, "q8Quants");
    Objects.requireNonNull(q8Scales, "q8Scales");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q5_0_BLOCK_BYTES);
    int queryEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    int scaleEntries =
        checkedProduct(batchSize, cols / VectorUtilSupport.GGUF_Q_BLOCK_SIZE, "batch Q8_0 scales");
    if (queries.length < queryEntries) {
      throw new IllegalArgumentException(
          "queries.length must be >= batchSize * cols: " + queries.length + " < " + queryEntries);
    }
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    if (q8Quants.length < queryEntries) {
      throw new IllegalArgumentException(
          "q8Quants.length must be >= batchSize * cols: " + q8Quants.length + " < " + queryEntries);
    }
    if (q8Scales.length < scaleEntries) {
      throw new IllegalArgumentException(
          "q8Scales.length must be >= batch Q8_0 scales: "
              + q8Scales.length
              + " < "
              + scaleEntries);
    }
    IMPL.ggufQ5_0Q8_0BatchedMatmul(
        queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales);
  }

  /** Batched row-major GEMV over GGUF Q8_0 rows. */
  public static void ggufQ8_0BatchDotProduct(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    checkGgufQuantizedBatchArguments(
        query, qWeight, rows, cols, out, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    IMPL.ggufQ8_0MatVecDot(query, qWeight, rows, cols, out);
  }

  /**
   * GGML-compatible GEMV over Q8_0 rows using a Q8_0-quantized activation vector.
   *
   * <p>The query is quantized once per call into caller-owned scratch arrays, then reused for every
   * matrix row.
   *
   * @param q8Quants scratch space with at least {@code cols} entries
   * @param q8Scales scratch space with at least {@code cols / 32} entries
   */
  public static void ggufQ8_0Q8_0BatchDotProduct(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    checkGgufQuantizedBatchArguments(
        query, qWeight, rows, cols, out, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    IMPL.ggufQ8_0Q8_0MatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales);
  }

  /**
   * Multiplies one Q8_0 matrix by a batch-major collection of activation vectors.
   *
   * <p>{@code queries} is laid out as {@code [batchSize][cols]} and {@code out} as {@code
   * [batchSize][rows]}. Each activation row is quantized independently to Q8_0 in caller-owned
   * scratch before the matrix rows are evaluated.
   *
   * @param q8Quants scratch space with at least {@code batchSize * cols} entries
   * @param q8Scales scratch space with at least {@code batchSize * (cols / 32)} entries
   */
  public static void ggufQ8_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    ggufQ8_0Q8_0BatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        GgufBatchedMatmulKernel.active());
  }

  /**
   * Multiplies one Q8_0 matrix by batch-major activations using an explicit arithmetic {@code
   * kernel}. Arguments are validated identically for every kernel.
   *
   * @throws IllegalStateException if {@code kernel} is {@link GgufBatchedMatmulKernel#BAND_F32} and
   *     the Vector API provider is not active
   */
  public static void ggufQ8_0Q8_0BatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      GgufBatchedMatmulKernel kernel) {
    Objects.requireNonNull(kernel, "kernel");
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    Objects.requireNonNull(queries, "queries");
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(q8Quants, "q8Quants");
    Objects.requireNonNull(q8Scales, "q8Scales");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    int queryEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    int scaleEntries =
        checkedProduct(batchSize, cols / VectorUtilSupport.GGUF_Q_BLOCK_SIZE, "batch Q8_0 scales");
    if (queries.length < queryEntries) {
      throw new IllegalArgumentException(
          "queries.length must be >= batchSize * cols: " + queries.length + " < " + queryEntries);
    }
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    if (q8Quants.length < queryEntries) {
      throw new IllegalArgumentException(
          "q8Quants.length must be >= batchSize * cols: " + q8Quants.length + " < " + queryEntries);
    }
    if (q8Scales.length < scaleEntries) {
      throw new IllegalArgumentException(
          "q8Scales.length must be >= batch Q8_0 scales: "
              + q8Scales.length
              + " < "
              + scaleEntries);
    }
    boolean band = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    if (band) {
      withRoutedTiming(
          GgufBatchedMatmulKernel.FORMAT_Q8_0,
          band,
          () -> GgufBandGemm.ggufQ8_0(queries, qWeight, batchSize, rows, cols, out));
      return;
    }
    withRoutedTiming(
        GgufBatchedMatmulKernel.FORMAT_Q8_0,
        band,
        () ->
            IMPL.ggufQ8_0Q8_0BatchedMatmul(
                queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales));
  }

  /**
   * Computes a non-empty Q8_0 output-row range from a caller-prequantized activation batch.
   *
   * <p>This low-level operation performs no quantization and no worker publication, allowing a
   * {@link GgufStagePlan} to compose dependent matrix stages without nested scheduling.
   */
  public static void ggufQ8_0Q8_0BatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation) {
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    if (fromRow < 0 || fromRow >= toRow || toRow > rows) {
      throw new IndexOutOfBoundsException(
          "row range must satisfy 0 <= fromRow < toRow <= rows: "
              + fromRow
              + ".."
              + toRow
              + " for "
              + rows);
    }
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(activation, "activation");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    if (batchSize > activation.batchCapacity()) {
      throw new IllegalArgumentException(
          "batchSize exceeds activation capacity: "
              + batchSize
              + " > "
              + activation.batchCapacity());
    }
    if (cols != activation.dimensions()) {
      throw new IllegalArgumentException(
          "cols must equal activation dimensions: " + cols + " != " + activation.dimensions());
    }
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    IMPL.ggufQ8_0Q8_0BatchedMatmulRows(
        qWeight, batchSize, rows, cols, fromRow, toRow, out, activation);
  }

  /**
   * Computes a non-empty Q8_0 output-row range from block-major caller-prequantized activations.
   *
   * <p>This opt-in operation reads each block's activation rows sequentially while traversing the
   * matrix. The activation must use {@link GgufQ8ActivationLayout#BLOCK_MAJOR_BYTES}.
   */
  public static void ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation) {
    ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
        qWeight,
        batchSize,
        rows,
        cols,
        fromRow,
        toRow,
        out,
        activation,
        GgufQ8BlockMajorKernel.SCATTERED);
  }

  /**
   * Computes a non-empty Q8_0 output-row range with an explicit block-major accumulation kernel.
   */
  public static void ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      int fromRow,
      int toRow,
      float[] out,
      GgufQ8_0Batch activation,
      GgufQ8BlockMajorKernel kernel) {
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    if (fromRow < 0 || fromRow >= toRow || toRow > rows) {
      throw new IndexOutOfBoundsException(
          "row range must satisfy 0 <= fromRow < toRow <= rows: "
              + fromRow
              + ".."
              + toRow
              + " for "
              + rows);
    }
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(activation, "activation");
    Objects.requireNonNull(kernel, "kernel");
    if (activation.layout() != GgufQ8ActivationLayout.BLOCK_MAJOR_BYTES) {
      throw new IllegalArgumentException(
          "activation layout must be BLOCK_MAJOR_BYTES: " + activation.layout());
    }
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    if (batchSize > activation.batchCapacity()) {
      throw new IllegalArgumentException(
          "batchSize exceeds activation capacity: "
              + batchSize
              + " > "
              + activation.batchCapacity());
    }
    if (cols != activation.dimensions()) {
      throw new IllegalArgumentException(
          "cols must equal activation dimensions: " + cols + " != " + activation.dimensions());
    }
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    IMPL.ggufQ8_0Q8_0BlockMajorBatchedMatmulRows(
        qWeight, batchSize, rows, cols, fromRow, toRow, out, activation, kernel);
  }

  /** Two Q8_0 matrices over an activation batch with one Q8_0 quantization and row dispatch. */
  public static void ggufQ8_0Q8_0DualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    ggufQ8_0Q8_0DualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        GgufBatchedMatmulKernel.active());
  }

  /** {@link #ggufQ8_0Q8_0DualBatchedMatmul} with an explicit arithmetic {@code kernel}. */
  public static void ggufQ8_0Q8_0DualBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      GgufBatchedMatmulKernel kernel) {
    checkGgufQuantizedBatchedArguments(
        queries,
        firstWeight,
        batchSize,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        secondWeight,
        batchSize,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    int activationEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    checkGgufActivationScratch(
        q8Quants, q8Scales, activationEntries, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    boolean firstBand = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    boolean secondBand = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    GgufBatchedMatmulKernel.recordGrouped(GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    if (firstBand && secondBand) {
      GgufBandGemm.ggufQ8_0(queries, firstWeight, batchSize, firstRows, cols, firstOut);
      GgufBandGemm.ggufQ8_0(queries, secondWeight, batchSize, secondRows, cols, secondOut);
      return;
    }
    IMPL.ggufQ8_0Q8_0DualBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales);
  }

  /** Three Q8_0 matrices over an activation batch with one Q8_0 quantization and row dispatch. */
  public static void ggufQ8_0Q8_0TripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    ggufQ8_0Q8_0TripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales,
        GgufBatchedMatmulKernel.active());
  }

  /** {@link #ggufQ8_0Q8_0TripleBatchedMatmul} with an explicit arithmetic {@code kernel}. */
  public static void ggufQ8_0Q8_0TripleBatchedMatmul(
      float[] queries,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int batchSize,
      int cols,
      byte[] q8Quants,
      float[] q8Scales,
      GgufBatchedMatmulKernel kernel) {
    checkGgufQuantizedBatchedArguments(
        queries,
        firstWeight,
        batchSize,
        firstRows,
        cols,
        firstOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        secondWeight,
        batchSize,
        secondRows,
        cols,
        secondOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufQuantizedBatchedArguments(
        queries,
        thirdWeight,
        batchSize,
        thirdRows,
        cols,
        thirdOut,
        VectorUtilSupport.GGUF_Q_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    int activationEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    checkGgufActivationScratch(
        q8Quants, q8Scales, activationEntries, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    boolean band = routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    routeBand(kernel, GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    GgufBatchedMatmulKernel.recordGrouped(GgufBatchedMatmulKernel.FORMAT_Q8_0, batchSize);
    if (band) {
      GgufBandGemm.ggufQ8_0(queries, firstWeight, batchSize, firstRows, cols, firstOut);
      GgufBandGemm.ggufQ8_0(queries, secondWeight, batchSize, secondRows, cols, secondOut);
      GgufBandGemm.ggufQ8_0(queries, thirdWeight, batchSize, thirdRows, cols, thirdOut);
      return;
    }
    IMPL.ggufQ8_0Q8_0TripleBatchedMatmul(
        queries,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        batchSize,
        cols,
        q8Quants,
        q8Scales);
  }

  /**
   * Multiplies two Q8_0 matrices by the same activation with one Q8_0 quantization and one row
   * dispatch.
   */
  public static void ggufQ8_0Q8_0DualBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    checkGgufQuantizedBatchArguments(
        query, firstWeight, firstRows, cols, firstOut, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query, secondWeight, secondRows, cols, secondOut, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    IMPL.ggufQ8_0Q8_0DualMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        cols,
        q8Quants,
        q8Scales);
  }

  /**
   * Multiplies three Q8_0 matrices by the same activation with one Q8_0 quantization and one row
   * dispatch.
   */
  public static void ggufQ8_0Q8_0TripleBatchDotProduct(
      float[] query,
      MemorySegment firstWeight,
      int firstRows,
      float[] firstOut,
      MemorySegment secondWeight,
      int secondRows,
      float[] secondOut,
      MemorySegment thirdWeight,
      int thirdRows,
      float[] thirdOut,
      int cols,
      byte[] q8Quants,
      float[] q8Scales) {
    checkGgufQuantizedBatchArguments(
        query, firstWeight, firstRows, cols, firstOut, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query, secondWeight, secondRows, cols, secondOut, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufQuantizedBatchArguments(
        query, thirdWeight, thirdRows, cols, thirdOut, VectorUtilSupport.GGUF_Q8_0_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q_BLOCK_SIZE);
    IMPL.ggufQ8_0Q8_0TripleMatVecDot(
        query,
        firstWeight,
        firstRows,
        firstOut,
        secondWeight,
        secondRows,
        secondOut,
        thirdWeight,
        thirdRows,
        thirdOut,
        cols,
        q8Quants,
        q8Scales);
  }

  /** Batched row-major GEMV over GGUF Q6_K rows. */
  public static void ggufQ6_KBatchDotProduct(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out) {
    checkGgufQuantizedBatchArguments(
        query,
        qWeight,
        rows,
        cols,
        out,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_BYTES);
    IMPL.ggufQ6_KMatVecDot(query, qWeight, rows, cols, out);
  }

  /**
   * GGML-compatible GEMV over Q6_K rows using a Q8_K-quantized activation vector.
   *
   * <p>The query is quantized once per call into caller-owned scratch arrays, then reused for every
   * matrix row. This matches GGML's Q6_K matrix multiplication semantics while keeping the hot path
   * free of large temporary allocations.
   *
   * @param q8Quants scratch space with at least {@code cols} entries
   * @param q8Scales scratch space with at least {@code cols / 256} entries
   */
  public static void ggufQ6_KQ8_KBatchDotProduct(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    checkGgufQuantizedBatchArguments(
        query,
        qWeight,
        rows,
        cols,
        out,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_BYTES);
    checkGgufActivationScratch(q8Quants, q8Scales, cols, VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE);
    IMPL.ggufQ6_KQ8_KMatVecDot(query, qWeight, rows, cols, out, q8Quants, q8Scales);
  }

  /**
   * Multiplies one Q6_K matrix by a batch-major collection of activation vectors.
   *
   * <p>{@code queries} is laid out as {@code [batchSize][cols]} and {@code out} as {@code
   * [batchSize][rows]}. Each activation row is quantized independently to Q8_K in caller-owned
   * scratch before the matrix rows are evaluated.
   *
   * @param q8Quants scratch space with at least {@code batchSize * cols} entries
   * @param q8Scales scratch space with at least {@code batchSize * (cols / 256)} entries
   */
  public static void ggufQ6_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales) {
    ggufQ6_KQ8_KBatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
        GgufBatchedMatmulKernel.active());
  }

  /**
   * Multiplies one Q6_K matrix by batch-major activations using an explicit arithmetic {@code
   * kernel}; the integer kernel uses {@link GgufQ6BatchedKernel#ONE_QUERY_BLOCK}. Arguments are
   * validated identically for every kernel.
   *
   * @throws IllegalStateException if {@code kernel} is {@link GgufBatchedMatmulKernel#BAND_F32} and
   *     the Vector API provider is not active
   */
  public static void ggufQ6_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      GgufBatchedMatmulKernel kernel) {
    ggufQ6_KQ8_KBatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
        kernel);
  }

  /**
   * Multiplies one Q6_K matrix by batch-major activation vectors using {@code kernel}.
   *
   * <p>The kernel changes only the SIMD register-tile shape. Both strategies preserve the same
   * output layout and arithmetic order for each query.
   */
  public static void ggufQ6_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      GgufQ6BatchedKernel kernel) {
    ggufQ6_KQ8_KBatchedMatmul(
        queries,
        qWeight,
        batchSize,
        rows,
        cols,
        out,
        q8Quants,
        q8Scales,
        kernel,
        GgufBatchedMatmulKernel.active());
  }

  private static void ggufQ6_KQ8_KBatchedMatmul(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      byte[] q8Quants,
      float[] q8Scales,
      GgufQ6BatchedKernel kernel,
      GgufBatchedMatmulKernel arithmetic) {
    Objects.requireNonNull(arithmetic, "kernel");
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    if (rows < 1) {
      throw new IllegalArgumentException("rows must be >= 1: " + rows);
    }
    Objects.requireNonNull(queries, "queries");
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(q8Quants, "q8Quants");
    Objects.requireNonNull(q8Scales, "q8Scales");
    Objects.requireNonNull(kernel, "kernel");
    checkGgufQuantizedMatrixArguments(
        qWeight,
        rows,
        cols,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE,
        VectorUtilSupport.GGUF_Q6_K_BLOCK_BYTES);
    int queryEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    int scaleEntries =
        checkedProduct(
            batchSize, cols / VectorUtilSupport.GGUF_Q6_K_BLOCK_SIZE, "batch Q8_K scales");
    if (queries.length < queryEntries) {
      throw new IllegalArgumentException(
          "queries.length must be >= batchSize * cols: " + queries.length + " < " + queryEntries);
    }
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
    if (q8Quants.length < queryEntries) {
      throw new IllegalArgumentException(
          "q8Quants.length must be >= batchSize * cols: " + q8Quants.length + " < " + queryEntries);
    }
    if (q8Scales.length < scaleEntries) {
      throw new IllegalArgumentException(
          "q8Scales.length must be >= batch Q8_K scales: "
              + q8Scales.length
              + " < "
              + scaleEntries);
    }
    boolean band = routeBand(arithmetic, GgufBatchedMatmulKernel.FORMAT_Q6_K, batchSize);
    if (band) {
      withRoutedTiming(
          GgufBatchedMatmulKernel.FORMAT_Q6_K,
          band,
          () -> GgufBandGemm.ggufQ6_K(queries, qWeight, batchSize, rows, cols, out));
      return;
    }
    withRoutedTiming(
        GgufBatchedMatmulKernel.FORMAT_Q6_K,
        band,
        () ->
            IMPL.ggufQ6_KQ8_KBatchedMatmul(
                queries, qWeight, batchSize, rows, cols, out, q8Quants, q8Scales, kernel));
  }

  /**
   * Fills {@code out[i]} with the squared L2 distance from {@code query} to {@code matrix[i]} for
   * all rows {@code i} in {@code [0, matrix.length)}. {@code out.length} must be &ge; {@code
   * matrix.length}.
   *
   * <p>Delegates to {@link VectorUtilSupport#matVecSquaredL2} with a fused 4-row SIMD kernel.
   */
  public static void batchSquaredL2(float[] query, float[][] matrix, float[] out) {
    checkBatchArguments(query, matrix, out, matrix.length);
    IMPL.matVecSquaredL2(query, matrix, out, matrix.length);
  }

  /**
   * Fused GEMV squared-L2 over the first {@code numRows} rows of {@code matrix}. Useful when {@code
   * matrix} is a reusable scratch buffer sized for a maximum batch but the current call processes
   * only a prefix.
   */
  public static void batchSquaredL2(float[] query, float[][] matrix, float[] out, int numRows) {
    checkBatchArguments(query, matrix, out, numRows);
    IMPL.matVecSquaredL2(query, matrix, out, numRows);
  }

  /**
   * Off-heap fused GEMV dot product: fills {@code out[i]} with the dot product of {@code query} and
   * the off-heap row {@code rows[i]} for {@code i in [0, count)}. Each {@code rows[i]} is a {@link
   * MemorySegment} holding {@code dim} little-endian float32s (typically a zero-copy mmap slice).
   *
   * <p>Delegates to {@link VectorUtilSupport#matVecDot(float[], MemorySegment[], int, float[],
   * int)}, which SIMD implementations override with a fused 4-row kernel that loads each query SIMD
   * chunk once and applies it to 4 segment rows simultaneously — the zero-copy analogue of {@link
   * #batchDotProduct(float[], float[][], float[], int)}.
   */
  public static void batchDotProduct(
      float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    checkBatchSegmentArguments(query, rows, dim, out, count);
    IMPL.matVecDot(query, rows, dim, out, count);
  }

  /**
   * Off-heap fused GEMV squared-L2: fills {@code out[i]} with the squared L2 distance from {@code
   * query} to the off-heap row {@code rows[i]} for {@code i in [0, count)}. Zero-copy analogue of
   * {@link #batchSquaredL2(float[], float[][], float[], int)}.
   */
  public static void batchSquaredL2(
      float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    checkBatchSegmentArguments(query, rows, dim, out, count);
    IMPL.matVecSquaredL2(query, rows, dim, out, count);
  }

  /**
   * Fills {@code out[i]} with the raw cosine similarity (in {@code [-1, 1]}) of {@code query} and
   * {@code rows[i]} for {@code i in [0, count)}. Callers apply the {@code (1+cos)/2} score
   * transform.
   *
   * <p>Delegates to {@link VectorUtilSupport#batchCosine(float[], float[][], float[], int)}, which
   * SIMD implementations override with a fused 4-row kernel that computes the query norm once and
   * loads each query SIMD chunk once for 4 rows — the cosine analogue of {@link
   * #batchDotProduct(float[], float[][], float[], int)}.
   */
  public static void batchCosine(float[] query, float[][] rows, float[] out, int count) {
    checkBatchArguments(query, rows, out, count);
    IMPL.batchCosine(query, rows, out, count);
  }

  /**
   * Off-heap fused GEMV cosine: fills {@code out[i]} with the raw cosine similarity of {@code
   * query} and the off-heap row {@code rows[i]} for {@code i in [0, count)}. Zero-copy analogue of
   * {@link #batchCosine(float[], float[][], float[], int)}.
   */
  public static void batchCosine(
      float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    checkBatchSegmentArguments(query, rows, dim, out, count);
    IMPL.batchCosine(query, rows, dim, out, count);
  }

  /**
   * Prepares the squared query norm for repeated {@code batchCosineWithQueryNorm} calls. This uses
   * the batch kernel's reduction order, which can differ from {@link #cosineQueryNorm}. Recompute
   * after any query mutation; the supplied norm must belong to this query.
   */
  public static float batchCosineQueryNorm(float[] query) {
    return IMPL.batchCosineQueryNorm(query);
  }

  /**
   * Prepared cosine over rows addressed by byte offsets, avoiding one view object per row. Offsets
   * may be noncontiguous, padded or repeated; each must cover {@code dim} float32 values.
   */
  public static void batchCosineWithQueryNorm(
      float[] query,
      MemorySegment matrix,
      long[] offsets,
      int dim,
      float queryNorm,
      float[] out,
      int count) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(matrix, "matrix");
    Objects.requireNonNull(offsets, "offsets");
    Objects.requireNonNull(out, "out");
    checkDimensions(query.length, dim);
    if (count < 0 || count > offsets.length || count > out.length)
      throw new IllegalArgumentException("count exceeds offsets or output: " + count);
    long rowBytes = (long) dim * Float.BYTES;
    for (int i = 0; i < count; i++)
      Objects.checkFromIndexSize(offsets[i], rowBytes, matrix.byteSize());
    IMPL.batchCosineWithQueryNorm(query, matrix, offsets, dim, queryNorm, out, count);
  }

  // --- PQ ADC (Asymmetric Distance Computation) kernels ---

  /**
   * Sums one entry per subspace from {@code table}, indexed by the unsigned PQ codes starting at
   * {@code codesOffset}. Returns the raw partial sum — callers typically remap it through a
   * similarity-specific transform (e.g. {@code 1/(1+d)} for L2).
   *
   * @see VectorUtilSupport#assembleAndSum
   */
  public static float assembleAndSum(
      float[][] table, byte[] codes, int codesOffset, int numSubspaces) {
    return IMPL.assembleAndSum(table, codes, codesOffset, numSubspaces);
  }

  /**
   * Batched ADC scorer: fills {@code out[i]} with the partial-sum score for the {@code i}-th
   * neighbor whose M codes occupy bytes {@code [codesOffset + i*M, codesOffset + (i+1)*M)} of
   * {@code packedCodes}. See {@link VectorUtilSupport#batchAssembleAndSum} for the 4-row unroll
   * pattern.
   */
  public static void batchAssembleAndSum(
      float[][] table,
      byte[] packedCodes,
      int codesOffset,
      float[] out,
      int count,
      int numSubspaces) {
    IMPL.batchAssembleAndSum(table, packedCodes, codesOffset, out, count, numSubspaces);
  }

  // --- Normalization ---

  /**
   * L2-normalizes the given vector in place and returns it.
   *
   * @param v the vector to normalize
   * @param throwOnZero if true, throws for zero-length vectors
   * @return the normalized vector (same array reference)
   */
  public static float[] l2normalize(float[] v, boolean throwOnZero) {
    return IMPL.l2normalize(v, throwOnZero);
  }

  private static void checkDimensions(int len1, int len2) {
    if (len1 != len2) {
      throw new IllegalArgumentException("Vector dimensions differ: " + len1 + " != " + len2);
    }
  }

  private static void checkBatchArguments(
      float[] query, float[][] matrix, float[] out, int numRows) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(matrix, "matrix");
    Objects.requireNonNull(out, "out");
    if (numRows < 0 || numRows > matrix.length) {
      throw new IllegalArgumentException(
          "numRows must be in [0, matrix.length]: " + numRows + " for " + matrix.length);
    }
    if (out.length < numRows) {
      throw new IllegalArgumentException(
          "out.length must be >= numRows: " + out.length + " < " + numRows);
    }
    // Lazy failure messages: building "matrix[" + i + "]" eagerly per row (Objects.requireNonNull
    // evaluates its message arg unconditionally) cost ~18% of search time in a JFR profile — the
    // string concatenation ran on every batch-score call. Only construct the message on failure.
    int qlen = query.length;
    for (int i = 0; i < numRows; i++) {
      float[] row = matrix[i];
      if (row == null) {
        throw new NullPointerException("matrix[" + i + "]");
      }
      if (row.length != qlen) {
        throw new IllegalArgumentException(
            "Vector dimensions differ at row " + i + ": " + qlen + " != " + row.length);
      }
    }
  }

  private static void checkBatchSegmentArguments(
      float[] query, MemorySegment[] rows, int dim, float[] out, int count) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(rows, "rows");
    Objects.requireNonNull(out, "out");
    checkDimensions(query.length, dim);
    if (count < 0 || count > rows.length) {
      throw new IllegalArgumentException(
          "count must be in [0, rows.length]: " + count + " for " + rows.length);
    }
    if (out.length < count) {
      throw new IllegalArgumentException(
          "out.length must be >= count: " + out.length + " < " + count);
    }
    // Lazy message (see checkBatchArguments): don't build "rows[i]" per row on the success path.
    for (int i = 0; i < count; i++) {
      if (rows[i] == null) {
        throw new NullPointerException("rows[" + i + "]");
      }
    }
  }

  private static void checkRowMajorBatchArguments(
      float[] query, float[] rowMajorMatrix, int rows, int cols, float[] out) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(rowMajorMatrix, "rowMajorMatrix");
    Objects.requireNonNull(out, "out");
    if (rows < 0) {
      throw new IllegalArgumentException("rows must be >= 0: " + rows);
    }
    if (cols < 0) {
      throw new IllegalArgumentException("cols must be >= 0: " + cols);
    }
    checkDimensions(query.length, cols);
    long required = (long) rows * cols;
    if (required > rowMajorMatrix.length) {
      throw new IllegalArgumentException(
          "rowMajorMatrix.length must be >= rows * cols: "
              + rowMajorMatrix.length
              + " < "
              + required);
    }
    if (out.length < rows) {
      throw new IllegalArgumentException(
          "out.length must be >= rows: " + out.length + " < " + rows);
    }
  }

  private static void checkExactStridedBatchArguments(
      float[] query,
      int queryOffset,
      float[] matrix,
      int matrixOffset,
      int rowStride,
      int rows,
      int columns,
      float[] out,
      int outOffset) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(matrix, "matrix");
    Objects.requireNonNull(out, "out");
    if (queryOffset < 0 || matrixOffset < 0 || outOffset < 0) {
      throw new IllegalArgumentException("query, matrix, and output offsets must be >= 0");
    }
    if (rows < 0 || columns < 0) {
      throw new IllegalArgumentException("rows and columns must be >= 0");
    }
    if (rowStride < columns) {
      throw new IllegalArgumentException(
          "rowStride must be >= columns: " + rowStride + " < " + columns);
    }
    if (queryOffset > query.length - columns) {
      throw new IllegalArgumentException("query range exceeds query.length");
    }
    long matrixEnd =
        rows == 0 ? matrixOffset : matrixOffset + (long) (rows - 1) * rowStride + columns;
    if (matrixEnd > matrix.length) {
      throw new IllegalArgumentException("strided matrix range exceeds matrix.length");
    }
    if (outOffset > out.length - rows) {
      throw new IllegalArgumentException("output range exceeds out.length");
    }
    if (out == query || out == matrix) {
      throw new IllegalArgumentException("out must not alias query or matrix");
    }
  }

  private static void checkGgufF32BatchArguments(
      float[] query, MemorySegment weight, int rows, int cols, float[] out) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(weight, "weight");
    Objects.requireNonNull(out, "out");
    if (rows < 0) {
      throw new IllegalArgumentException("rows must be >= 0: " + rows);
    }
    if (cols < 0) {
      throw new IllegalArgumentException("cols must be >= 0: " + cols);
    }
    checkDimensions(query.length, cols);
    long requiredBytes = (long) rows * cols * Float.BYTES;
    if (requiredBytes > weight.byteSize()) {
      throw new IllegalArgumentException(
          "weight byteSize must be >= rows * cols * 4: "
              + weight.byteSize()
              + " < "
              + requiredBytes);
    }
    if (out.length < rows) {
      throw new IllegalArgumentException(
          "out.length must be >= rows: " + out.length + " < " + rows);
    }
  }

  private static void checkSubVectorArguments(
      float[] out, int outOffset, float[] vector, int vectorOffset, int length) {
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(vector, "vector");
    if (outOffset < 0) {
      throw new IllegalArgumentException("outOffset must be >= 0: " + outOffset);
    }
    if (vectorOffset < 0) {
      throw new IllegalArgumentException("vectorOffset must be >= 0: " + vectorOffset);
    }
    if (length < 0) {
      throw new IllegalArgumentException("length must be >= 0: " + length);
    }
    if ((long) outOffset + length > out.length) {
      throw new IllegalArgumentException(
          "outOffset + length must be <= out.length: "
              + outOffset
              + " + "
              + length
              + " > "
              + out.length);
    }
    if ((long) vectorOffset + length > vector.length) {
      throw new IllegalArgumentException(
          "vectorOffset + length must be <= vector.length: "
              + vectorOffset
              + " + "
              + length
              + " > "
              + vector.length);
    }
  }

  private static void checkWeightedRowsArguments(
      float[] out,
      int outOffset,
      float[] matrix,
      int matrixOffset,
      int rowStride,
      float[] weights,
      int weightsOffset,
      int rows,
      int columns) {
    Objects.requireNonNull(out, "out");
    Objects.requireNonNull(matrix, "matrix");
    Objects.requireNonNull(weights, "weights");
    if (out == matrix || out == weights) {
      throw new IllegalArgumentException("matrix and weights must not alias out");
    }
    if (outOffset < 0 || matrixOffset < 0 || weightsOffset < 0) {
      throw new IllegalArgumentException("offsets must be >= 0");
    }
    if (rows < 0 || columns < 0) {
      throw new IllegalArgumentException("rows and columns must be >= 0");
    }
    if (rowStride < columns) {
      throw new IllegalArgumentException(
          "rowStride must be >= columns: " + rowStride + " < " + columns);
    }
    if ((long) outOffset + columns > out.length) {
      throw new IllegalArgumentException("output range exceeds out.length");
    }
    if ((long) weightsOffset + rows > weights.length) {
      throw new IllegalArgumentException("weight range exceeds weights.length");
    }
    long matrixEnd =
        rows == 0 ? matrixOffset : (long) matrixOffset + (long) (rows - 1) * rowStride + columns;
    if (matrixEnd > matrix.length) {
      throw new IllegalArgumentException("matrix range exceeds matrix.length");
    }
  }

  private static void checkGgufQuantizedDotArguments(
      float[] query, MemorySegment qWeight, long byteOffset, int dimensions, int blockBytes) {
    checkGgufQuantizedDotArguments(
        query, qWeight, byteOffset, dimensions, VectorUtilSupport.GGUF_Q_BLOCK_SIZE, blockBytes);
  }

  private static void checkGgufQuantizedDotArguments(
      float[] query,
      MemorySegment qWeight,
      long byteOffset,
      int dimensions,
      int blockSize,
      int blockBytes) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(qWeight, "qWeight");
    if (byteOffset < 0) {
      throw new IllegalArgumentException("byteOffset must be >= 0: " + byteOffset);
    }
    checkGgufQuantizedDimensions(query, dimensions, blockSize);
    long required = byteOffset + ggufQuantizedRowBytes(dimensions, blockSize, blockBytes);
    if (required < byteOffset || required > qWeight.byteSize()) {
      throw new IllegalArgumentException(
          "qWeight byteSize is too small for requested row: "
              + qWeight.byteSize()
              + " < "
              + required);
    }
  }

  private static void checkGgufQuantizedBatchArguments(
      float[] query, MemorySegment qWeight, int rows, int cols, float[] out, int blockBytes) {
    checkGgufQuantizedBatchArguments(
        query, qWeight, rows, cols, out, VectorUtilSupport.GGUF_Q_BLOCK_SIZE, blockBytes);
  }

  private static void checkGgufQuantizedBatchArguments(
      float[] query,
      MemorySegment qWeight,
      int rows,
      int cols,
      float[] out,
      int blockSize,
      int blockBytes) {
    Objects.requireNonNull(query, "query");
    Objects.requireNonNull(out, "out");
    // A prefix, like out and like the q8 scratch arrays this path already documents as holding "at
    // least cols" entries: the kernels quantize and read exactly cols values and never consult
    // query.length. Requiring exact equality here made one buffer sized for a maximum width
    // unusable
    // for a narrower call, which is how a model whose feed-forward width varies per layer -- Gemma
    // 4
    // E2B publishes [6144 x15, 12288 x20] -- failed on the quantized path while the float path,
    // which takes cols the same way and checks nothing, worked.
    if (query.length < cols) {
      throw new IllegalArgumentException(
          "query.length must be >= cols: " + query.length + " < " + cols);
    }
    checkGgufQuantizedMatrixArguments(qWeight, rows, cols, blockSize, blockBytes);
    if (out.length < rows) {
      throw new IllegalArgumentException(
          "out.length must be >= rows: " + out.length + " < " + rows);
    }
  }

  private static void checkGgufQuantizedBatchedArguments(
      float[] queries,
      MemorySegment qWeight,
      int batchSize,
      int rows,
      int cols,
      float[] out,
      int blockSize,
      int blockBytes) {
    Objects.requireNonNull(queries, "queries");
    Objects.requireNonNull(out, "out");
    if (batchSize < 1) {
      throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
    }
    checkGgufQuantizedMatrixArguments(qWeight, rows, cols, blockSize, blockBytes);
    int queryEntries = checkedProduct(batchSize, cols, "batchSize * cols");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    if (queries.length < queryEntries) {
      throw new IllegalArgumentException(
          "queries.length must be >= batchSize * cols: " + queries.length + " < " + queryEntries);
    }
    if (out.length < outputEntries) {
      throw new IllegalArgumentException(
          "out.length must be >= batchSize * rows: " + out.length + " < " + outputEntries);
    }
  }

  private static void checkGgufQuantizedMatrixArguments(
      MemorySegment qWeight, int rows, int cols, int blockSize, int blockBytes) {
    Objects.requireNonNull(qWeight, "qWeight");
    if (rows < 0) {
      throw new IllegalArgumentException("rows must be >= 0: " + rows);
    }
    if (cols < 0) {
      throw new IllegalArgumentException("cols must be >= 0: " + cols);
    }
    if (cols % blockSize != 0) {
      throw new IllegalArgumentException(
          "GGUF quantized dimensions must be a multiple of " + blockSize + ": " + cols);
    }
    long rowBytes = ggufQuantizedRowBytes(cols, blockSize, blockBytes);
    long required = rowBytes * rows;
    if (rows != 0 && required / rows != rowBytes) {
      throw new IllegalArgumentException("rows * rowBytes overflows: " + rows + " * " + rowBytes);
    }
    if (required > qWeight.byteSize()) {
      throw new IllegalArgumentException(
          "qWeight byteSize must be >= rows * rowBytes: " + qWeight.byteSize() + " < " + required);
    }
  }

  private static void checkGgufQuantizedDimensions(float[] query, int dimensions, int blockSize) {
    checkDimensions(query.length, dimensions);
    if (dimensions % blockSize != 0) {
      throw new IllegalArgumentException(
          "GGUF quantized dimensions must be a multiple of " + blockSize + ": " + dimensions);
    }
  }

  private static void checkGgufActivationScratch(
      byte[] q8Quants, float[] q8Scales, int dimensions, int blockSize) {
    Objects.requireNonNull(q8Quants, "q8Quants");
    Objects.requireNonNull(q8Scales, "q8Scales");
    if (q8Quants.length < dimensions) {
      throw new IllegalArgumentException(
          "q8Quants.length must be >= dimensions: " + q8Quants.length + " < " + dimensions);
    }
    int blocks = dimensions / blockSize;
    if (q8Scales.length < blocks) {
      throw new IllegalArgumentException(
          "q8Scales.length must be >= dimensions / "
              + blockSize
              + ": "
              + q8Scales.length
              + " < "
              + blocks);
    }
  }

  private static void checkPackedInt4GroupArguments(
      float[] input,
      MemorySegment packed,
      MemorySegment scales,
      int firstDimension,
      int secondDimension,
      int groupSize,
      float[] output,
      boolean rightHand) {
    Objects.requireNonNull(input, "input");
    Objects.requireNonNull(output, "output");
    checkPackedInt4GroupGeometryAndStorage(
        packed, scales, firstDimension, secondDimension, groupSize, rightHand);
    int requiredInput = rightHand ? firstDimension : secondDimension;
    int requiredOutput = rightHand ? secondDimension : firstDimension;
    checkDimensions(input.length, requiredInput);
    checkDimensions(output.length, requiredOutput);
  }

  private static void checkPackedInt4ActivationGeometry(int batchSize, int columns, int groupSize) {
    if (batchSize <= 0) {
      throw new IllegalArgumentException("batchSize must be positive: " + batchSize);
    }
    if (groupSize <= 0 || (groupSize & 1) != 0) {
      throw new IllegalArgumentException("groupSize must be positive and even: " + groupSize);
    }
    if (columns <= 0 || columns % groupSize != 0) {
      throw new IllegalArgumentException(
          "columns must be positive and divisible by groupSize: " + columns);
    }
  }

  private static void checkPackedInt4GroupGeometryAndStorage(
      MemorySegment packed,
      MemorySegment scales,
      int firstDimension,
      int secondDimension,
      int groupSize,
      boolean rightHand) {
    Objects.requireNonNull(packed, "packed");
    Objects.requireNonNull(scales, "scales");
    String firstName = rightHand ? "inputs" : "rows";
    String secondName = rightHand ? "outputs" : "columns";
    if (firstDimension <= 0) {
      throw new IllegalArgumentException(firstName + " must be positive: " + firstDimension);
    }
    if (groupSize <= 0 || (groupSize & 1) != 0) {
      throw new IllegalArgumentException("groupSize must be positive and even: " + groupSize);
    }
    if (secondDimension <= 0 || (secondDimension & 1) != 0 || secondDimension % groupSize != 0) {
      throw new IllegalArgumentException(
          secondName + " must be positive, even, and divisible by groupSize: " + secondDimension);
    }
    long packedBytes = Math.multiplyExact((long) firstDimension, secondDimension / 2L);
    long scaleBytes =
        Math.multiplyExact(
            Math.multiplyExact((long) firstDimension, secondDimension / groupSize), Short.BYTES);
    if (packed.byteSize() < packedBytes) {
      throw new IllegalArgumentException(
          "packed byteSize must be at least " + packedBytes + ": " + packed.byteSize());
    }
    if (scales.byteSize() < scaleBytes) {
      throw new IllegalArgumentException(
          "scales byteSize must be at least " + scaleBytes + ": " + scales.byteSize());
    }
  }

  private static void checkPackedInt4GroupBatchArguments(
      float[] input,
      int batchSize,
      MemorySegment packed,
      MemorySegment scales,
      int firstDimension,
      int secondDimension,
      int groupSize,
      float[] output,
      boolean rightHand) {
    if (batchSize <= 0) {
      throw new IllegalArgumentException("batchSize must be positive: " + batchSize);
    }
    Objects.requireNonNull(input, "input");
    Objects.requireNonNull(output, "output");
    checkPackedInt4GroupGeometryAndStorage(
        packed, scales, firstDimension, secondDimension, groupSize, rightHand);
    int inputWidth = rightHand ? firstDimension : secondDimension;
    int outputWidth = rightHand ? secondDimension : firstDimension;
    int requiredInput = checkedProduct(batchSize, inputWidth, "batched input length");
    int requiredOutput = checkedProduct(batchSize, outputWidth, "batched output length");
    if (input.length < requiredInput || output.length < requiredOutput) {
      throw new IllegalArgumentException(
          "batched input/output lengths must be at least "
              + requiredInput
              + "/"
              + requiredOutput
              + "; got "
              + input.length
              + "/"
              + output.length);
    }
  }

  private static void checkGgufQ8KSums(short[] q8Sums, int dimensions) {
    Objects.requireNonNull(q8Sums, "q8Sums");
    int requiredSums = dimensions / VectorUtilSupport.GGUF_Q8_K_SUM_BLOCK_SIZE;
    if (q8Sums.length < requiredSums) {
      throw new IllegalArgumentException(
          "q8Sums.length must be >= dimensions / "
              + VectorUtilSupport.GGUF_Q8_K_SUM_BLOCK_SIZE
              + ": "
              + q8Sums.length
              + " < "
              + requiredSums);
    }
  }

  private static void checkGgufQ4CorrectionScratch(
      int[] q8ZeroPointCorrections, int activationEntries) {
    Objects.requireNonNull(q8ZeroPointCorrections, "q8ZeroPointCorrections");
    int required = activationEntries / 4;
    if (q8ZeroPointCorrections.length < required) {
      throw new IllegalArgumentException(
          "q8ZeroPointCorrections.length must be >= activation entries / 4: "
              + q8ZeroPointCorrections.length
              + " < "
              + required);
    }
  }

  private static void checkGgufQ4LaneScratch(
      float[] laneScratch, int batchSize, int rows, String label) {
    Objects.requireNonNull(laneScratch, "laneScratch");
    int outputEntries = checkedProduct(batchSize, rows, "batchSize * rows");
    int required = checkedProduct(outputEntries, 8, label);
    if (laneScratch.length < required) {
      throw new IllegalArgumentException(
          "lane scratch length must be >= batchSize * rows * 8: "
              + laneScratch.length
              + " < "
              + required);
    }
  }

  private static long ggufQuantizedRowBytes(int dimensions, int blockSize, int blockBytes) {
    return (long) (dimensions / blockSize) * blockBytes;
  }

  /**
   * Decides and counts the arm for one matrix of {@code format} over {@code batch} activation rows.
   */
  private static boolean routeBand(GgufBatchedMatmulKernel kernel, int format, int batch) {
    Objects.requireNonNull(kernel, "kernel");
    if (kernel != GgufBatchedMatmulKernel.INTEGER && !(IMPL instanceof PanamaVectorUtilSupport)) {
      throw new IllegalStateException(
          "GGUF "
              + kernel
              + " kernel requires the Vector API provider; active provider is "
              + IMPL.getClass().getSimpleName());
    }
    boolean band = kernel.usesBand(format, batch);
    GgufBatchedMatmulKernel.record(format, band, batch);
    return band;
  }

  private static int checkedProduct(int left, int right, String label) {
    long product = (long) left * right;
    if (product > Integer.MAX_VALUE) {
      throw new IllegalArgumentException(label + " exceeds maximum Java array length: " + product);
    }
    return (int) product;
  }

  /** Instruments the body of a routed dispatch block with latency recording. */
  static void withRoutedTiming(int format, boolean band, Runnable work) {
    long start = System.nanoTime();
    try {
      work.run();
    } finally {
      GgufBatchedMatmulKernel.recordLatency(format, band, System.nanoTime() - start);
    }
  }
}
