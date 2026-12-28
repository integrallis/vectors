/*
 * Copyright 2025-2026 Integrallis Software, LLC
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
 * Unless required by law or agreed in writing, software is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
 */
package com.integrallis.vectors.ivf;

import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.core.VectorizationProvider;
import com.integrallis.vectors.core.VectorUtil;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/** Selected columns and query-local cached bounds; production search remains unchanged. */
public final class HarmonyColumns {
  static final String[] ARMS = {"off", "current", "sidecar", "columns-scalar", "columns-simd"};

  /**
   * Exactly max(0,nextDown(x)) when x is a nonnegative sum (or NaN).
   * Positive IEEE binary64 encodings are monotone: subtracting one from their bit
   * pattern gives the preceding representable value, including infinity -> MAX_VALUE
   * and MIN_VALUE -> +0. Zeros are explicitly +0; NaNs remain NaNs. This is applied
   * after EVERY addition, not an approximation replacing multiple rounding steps.
   */
  static DoubleVector downward(DoubleVector value) {
    var previous = value.reinterpretAsLongs().sub(1L).reinterpretAsDoubles();
    var result = value.blend(previous, value.compare(VectorOperators.GT, 0d));
    return result.blend(0d, value.compare(VectorOperators.EQ, 0d));
  }

  static final class Columns extends HarmonyKernels.Source {
    final int[] partitionOf, position;
    final int[][] keys;
    final float[][] columns;
    final int[] stride, count;
    final int paddedRows;
    int profilePartition = -1, profileBlock = -1;
    int[] profileKeys;

    Columns(float[][] data, String arm, ClusterPartition[] parts, boolean profile) {
      super(data, arm, parts, profile);
      partitionOf = new int[data.length];
      position = new int[data.length];
      Arrays.fill(partitionOf, -1);
      keys = new int[parts.length][];
      columns = new float[parts.length][];
      stride = new int[parts.length];
      count = new int[parts.length];
      int total = 0, assigned = 0;
      for (int p = 0; p < parts.length; p++) {
        var part = parts[p];
        count[p] = part.size();
        keys[p] = part.keyDimensions() == null ? new int[0] : part.keyDimensions().clone();
        if (count[p] != 0 && keys[p].length == 0)
          throw new IllegalArgumentException("column prototype requires prepared keys");
        stride[p] = (count[p] + 3) & ~3;
        total += stride[p];
        columns[p] = new float[Math.multiplyExact(stride[p], keys[p].length)];
        for (int r = 0; r < count[p]; r++) {
          int ordinal = part.ordinals()[r];
          if (partitionOf[ordinal] != -1) throw new IllegalArgumentException("spill not supported");
          partitionOf[ordinal] = p;
          position[ordinal] = r;
          assigned++;
          for (int k = 0; k < keys[p].length; k++)
            columns[p][k * stride[p] + r] = data[ordinal][keys[p][k]];
        }
      }
      if (assigned != data.length) throw new IllegalArgumentException("incomplete partition membership");
      paddedRows = total;
    }

    @Override long payloadBytes() {
      long bytes = 0;
      for (var column : columns) bytes += 4L * column.length;
      return bytes;
    }
    @Override long mapBytes() { return 8L * data.length; }
    @Override int storedRows() { return paddedRows; }
    @Override void beginProfile() {
      physicalCoordinates = 0;
      profilePartition = profileBlock = -1;
      profileKeys = null;
    }
    @Override void profileBound(int ordinal, int[] selectedKeys) {
      int p = partitionOf[ordinal], block = position[ordinal] & ~63;
      if (profilePartition != p || profileBlock != block || profileKeys != selectedKeys) {
        int rows = Math.min(64, count[p] - block);
        if (arm.equals("columns-simd") && VectorizationProvider.isPanamaEnabled()) rows = (rows + 3) & ~3;
        physicalCoordinates += (long) rows * selectedKeys.length;
        profilePartition = p;
        profileBlock = block;
        profileKeys = selectedKeys;
      }
    }

    @Override Scorer unprofiledScorer(float[] query, SimilarityFunction metric) {
      if (metric != HarmonyKernels.METRIC || query.length != dimension())
        throw new IllegalArgumentException("Euclidean query with matching dimension required");
      Scorer delegate = full.scorer(query, metric);
      boolean vector = arm.equals("columns-simd") && VectorizationProvider.isPanamaEnabled();
      return new Scorer() {
        final double[] cached = new double[64];
        float[] packed;
        int lastPartition = -1, lastBlock = -1;
        int[] lastKeys;

        public void score(int[] ordinals, int count, float[] output) {
          delegate.score(ordinals, count, output);
        }

        public double lowerBound(int ordinal, int[] selectedKeys) {
          int p = partitionOf[ordinal], row = position[ordinal], block = row & ~63;
          if (lastPartition != p || lastKeys != selectedKeys) {
            if (!Arrays.equals(selectedKeys, keys[p]))
              throw new IllegalArgumentException("keys differ from prepared column layout");
            if (packed == null || packed.length < selectedKeys.length)
              packed = new float[selectedKeys.length];
            for (int k = 0; k < selectedKeys.length; k++) packed[k] = query[selectedKeys[k]];
            lastPartition = p;
            lastKeys = selectedKeys;
            lastBlock = -1;
          }
          if (lastBlock != block) {
            int n = Math.min(64, count[p] - block);
            if (vector) {
              int rounded = (n + 3) & ~3;
              for (int r = 0; r < rounded; r += 4) {
                var sum = DoubleVector.zero(DoubleVector.SPECIES_256);
                for (int k = 0; k < selectedKeys.length; k++) {
                  var q = FloatVector.broadcast(FloatVector.SPECIES_128, packed[k]);
                  var values = FloatVector.fromArray(FloatVector.SPECIES_128, columns[p],
                      k * stride[p] + block + r);
                  // Float subtraction must precede conversion, matching the full scorer.
                  var diff = (DoubleVector) q.sub(values).convertShape(
                      VectorOperators.F2D, DoubleVector.SPECIES_256, 0);
                  // Products of two finite float differences are exact in binary64.
                  sum = downward(sum.add(diff.mul(diff)));
                }
                sum.intoArray(cached, r);
              }
            } else {
              for (int r = 0; r < n; r++) {
                double sum = 0;
                for (int k = 0; k < selectedKeys.length; k++) {
                  float diff = packed[k] - columns[p][k * stride[p] + block + r];
                  sum = Math.max(0, Math.nextDown(sum + (double) diff * diff));
                }
                cached[r] = sum;
              }
            }
            for (int r = 0; r < n; r++)
              cached[r] = DimensionAnalysis.conservativeSquaredDistanceBound(cached[r], query.length);
            lastBlock = block;
          }
          return cached[row - block];
        }
      };
    }
  }

  static HarmonyKernels.Source source(float[][] data, String arm, ClusterPartition[] parts, boolean profile) {
    return arm.startsWith("columns-") ? new Columns(data, arm, parts, profile)
        : new HarmonyKernels.Source(data, arm, parts, profile);
  }

  static void rejects(Runnable operation) {
    try { operation.run(); }
    catch (IllegalArgumentException expected) { return; }
    throw new AssertionError("invalid column input accepted");
  }

  static void invalidLayouts() {
    float[][] data = {{1, 2}, {3, 4}};
    int[] selected = {0};
    var first = new ClusterPartition(0, new float[2], new int[] {0}, 1, selected);
    var duplicate = new ClusterPartition(1, new float[2], new int[] {0, 1}, 2, selected);
    rejects(() -> new Columns(data, "columns-scalar", new ClusterPartition[] {first}, false));
    rejects(() -> new Columns(data, "columns-scalar", new ClusterPartition[] {first, duplicate}, false));
    var missingKeys = new ClusterPartition(0, new float[2], new int[] {0, 1}, 2, null);
    rejects(() -> new Columns(data, "columns-scalar", new ClusterPartition[] {missingKeys}, false));
    var valid = new ClusterPartition(0, new float[2], new int[] {0, 1}, 2, selected);
    var source = new Columns(data, "columns-scalar", new ClusterPartition[] {valid}, false);
    rejects(() -> source.scorer(new float[1], HarmonyKernels.METRIC));
    rejects(() -> source.scorer(new float[2], SimilarityFunction.COSINE));
    var scorer = source.scorer(new float[2], HarmonyKernels.METRIC);
    rejects(() -> scorer.lowerBound(0, new int[] {1}));
    // Equal keys in a different array are valid and must invalidate cached query packing safely.
    if (scorer.lowerBound(0, selected) != scorer.lowerBound(0, selected.clone()))
      throw new AssertionError("equal selected keys changed bound");
  }

  static void smoke() throws Exception {
    if (VectorizationProvider.isPanamaEnabled() == Boolean.getBoolean("vectors.forceScalar"))
      throw new AssertionError("requested scorer unavailable");
    if (VectorizationProvider.isPanamaEnabled() && "128".equals(System.getProperty("vectors.maxBits"))
        && VectorUtil.runtimeCapabilities().activeVectorBits() != 128)
      throw new AssertionError("requested 128-bit full scorer unavailable");
    invalidLayouts();
    // Check actual subnormal differences and subtraction overflow before the final
    // conservative allowance can turn tiny accumulated bounds into zero.
    float[][] left = {{0f, -0f, Float.MAX_VALUE, -Float.MAX_VALUE},
        {Float.MIN_NORMAL, -Float.MIN_NORMAL, Float.POSITIVE_INFINITY, Float.NaN}};
    float[][] right = {{Float.MIN_VALUE, -Float.MIN_VALUE, -Float.MAX_VALUE, Float.MAX_VALUE},
        {Math.nextDown(Float.MIN_NORMAL), Math.nextUp(-Float.MIN_NORMAL),
            Float.POSITIVE_INFINITY, 0f}};
    for (int c = 0; c < left.length; c++) {
      var difference = FloatVector.fromArray(FloatVector.SPECIES_128, left[c], 0)
          .sub(FloatVector.fromArray(FloatVector.SPECIES_128, right[c], 0));
      var converted = (DoubleVector) difference.convertShape(
          VectorOperators.F2D, DoubleVector.SPECIES_256, 0);
      double[] actual = converted.toArray(), squares = converted.mul(converted).toArray();
      for (int i = 0; i < 4; i++) {
        float expected = left[c][i] - right[c][i];
        if (Double.doubleToLongBits(expected) != Double.doubleToLongBits(actual[i])
            || Double.doubleToLongBits((double) expected * expected) != Double.doubleToLongBits(squares[i]))
          throw new AssertionError("subnormal/overflow difference or square differs");
      }
    }
    Random rng = new Random(26202);
    // Check the exact downward operation independently of any search.
    double[] lane = {0d, -0d, Double.MIN_VALUE, Double.MIN_NORMAL};
    for (int trial = 0; trial < 10000; trial++) {
      if (trial == 1) lane = new double[] {Double.MAX_VALUE, Double.POSITIVE_INFINITY, Double.NaN, 1d};
      else if (trial > 1) for (int i = 0; i < 4; i++)
        lane[i] = Double.longBitsToDouble(rng.nextLong() & Long.MAX_VALUE);
      double[] actual = new double[4];
      downward(DoubleVector.fromArray(DoubleVector.SPECIES_256, lane, 0)).intoArray(actual, 0);
      for (int i = 0; i < 4; i++) {
        double expected = Math.max(0, Math.nextDown(lane[i]));
        if (Double.doubleToLongBits(expected) != Double.doubleToLongBits(actual[i]))
          throw new AssertionError("downward rounding differs");
      }
    }
    // Partition boundaries, partial batches, shuffled calls, exceptional values and independent scorers.
    for (int dims : new int[] {32, 33, 960, 961}) {
      float[][] data = new float[131][dims];
      float[] query = new float[dims], second = new float[dims];
      for (var row : data) for (int d = 0; d < dims; d++) row[d] = rng.nextFloat();
      for (int d = 0; d < dims; d++) { query[d] = rng.nextFloat(); second[d] = rng.nextFloat(); }
      for (int m : new int[] {1, 2, 3, 4, 5, 8, 16, 32}) {
        int[] selected = new int[m];
        for (int k = 0; k < m; k++) selected[k] = dims - 1 - k;
        var parts = new ClusterPartition[2];
        for (int p = 0; p < 2; p++) {
          int start = p == 0 ? 0 : 65, length = p == 0 ? 65 : 66;
          int[] ordinals = new int[length];
          for (int r = 0; r < length; r++) ordinals[r] = start + r;
          parts[p] = new ClusterPartition(p, new float[dims], ordinals, length, selected);
        }
        for (String arm : new String[] {"columns-scalar", "columns-simd"}) {
          var source = new Columns(data, arm, parts, false);
          var a = source.scorer(query, HarmonyKernels.METRIC);
          var b = source.scorer(second, HarmonyKernels.METRIC);
          for (int pass = 0; pass < 2; pass++) for (int i = 0; i < data.length; i++) {
            int ordinal = pass == 0 ? i : (i * 67) % data.length;
            double expected = DimensionAnalysis.partialSquaredDistanceLowerBound(query, data[ordinal], selected);
            if (Double.doubleToLongBits(expected) != Double.doubleToLongBits(a.lowerBound(ordinal, selected)))
              throw new AssertionError("column bound bits");
            double expectedB = DimensionAnalysis.partialSquaredDistanceLowerBound(second, data[ordinal], selected);
            if (Double.doubleToLongBits(expectedB) != Double.doubleToLongBits(b.lowerBound(ordinal, selected)))
              throw new AssertionError("query state leaked");
          }
          for (float value : new float[] {0, -0f, Float.MIN_VALUE, Float.MIN_NORMAL,
              Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NaN}) {
            float[][] extreme = new float[131][dims];
            for (var row : extreme) Arrays.fill(row, value);
            float[] negativeMax = new float[dims];
            Arrays.fill(negativeMax, -Float.MAX_VALUE);
            for (float[] edgeQuery : new float[][] {query, new float[dims], negativeMax}) {
              var e = new Columns(extreme, arm, parts, false).scorer(edgeQuery, HarmonyKernels.METRIC);
              for (int ordinal : new int[] {0, 63, 64, 65, 128, 130}) {
                double expected = DimensionAnalysis.partialSquaredDistanceLowerBound(edgeQuery, extreme[ordinal], selected);
                if (Double.doubleToLongBits(expected) != Double.doubleToLongBits(e.lowerBound(ordinal, selected)))
                  throw new AssertionError("exceptional column bound bits");
              }
            }
          }
        }
      }
      data[1] = data[0].clone();
      HarmonyKernels.run(data, new float[][] {data[0].clone(), query, second},
          0, 1, 1, ARMS, HarmonyColumns::source);
    }
    System.out.println("{\"kind\":\"smoke_complete\"}");
  }

  public static void main(String[] args) throws Exception {
    if (args.length == 1 && args[0].equals("--smoke")) { smoke(); return; }
    if (args.length != 3) throw new IllegalArgumentException("train.fbin query.fbin fork");
    float[][] data = HarmonyKernels.read(Path.of(args[0]), 10000);
    float[][] queries = HarmonyKernels.read(Path.of(args[1]), 100);
    if (data[0].length != queries[0].length) throw new IllegalArgumentException("dimension mismatch");
    int fork = Integer.parseInt(args[2]);
    if (fork < 0 || fork > 2) throw new IllegalArgumentException("invalid fork");
    HarmonyKernels.run(data, queries, fork, 3, 5, ARMS, HarmonyColumns::source);
  }
}
