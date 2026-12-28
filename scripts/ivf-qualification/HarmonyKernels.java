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
import com.integrallis.vectors.core.VectorUtil;
import com.integrallis.vectors.core.VectorizationProvider;
import com.sun.management.ThreadMXBean;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;
import java.util.TreeSet;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

/** Experimental bounds around the unchanged production search and full-distance scorer. */
public final class HarmonyKernels {
  static final SimilarityFunction METRIC = SimilarityFunction.EUCLIDEAN;
  static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_128;
  static final String[] ARMS = {"off", "current", "packed-query", "gather128", "sidecar"};
  static volatile double blackhole;
  static final ThreadMXBean ALLOCATION = allocationBean();

  static ThreadMXBean allocationBean() {
    var bean = ManagementFactory.getThreadMXBean();
    if (bean instanceof ThreadMXBean allocation && allocation.isThreadAllocatedMemorySupported()) {
      if (!allocation.isThreadAllocatedMemoryEnabled()) allocation.setThreadAllocatedMemoryEnabled(true);
      return allocation;
    }
    return null;
  }

  static long allocated() {
    return ALLOCATION == null ? -1 : ALLOCATION.getThreadAllocatedBytes(Thread.currentThread().threadId());
  }

  static float[][] read(Path file, int expectedRows) throws Exception {
    try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))) {
      int rows = Integer.reverseBytes(in.readInt()), dims = Integer.reverseBytes(in.readInt());
      if (rows != expectedRows || dims < 1 || dims > 4096 || Files.size(file) != 8L + 4L * rows * dims)
        throw new IllegalArgumentException("unexpected fbin shape: " + file);
      float[][] result = new float[rows][dims];
      for (float[] row : result) for (int d = 0; d < dims; d++) {
        row[d] = Float.intBitsToFloat(Integer.reverseBytes(in.readInt()));
        if (!Float.isFinite(row[d])) throw new IllegalArgumentException("nonfinite corpus");
      }
      return result;
    }
  }

  static ClusterPartition[] partitions(IvfIndex base, float[][] data, int keys) {
    var result = new ClusterPartition[base.k()];
    for (int c = 0; c < result.length; c++) {
      var p = base.partition(c);
      var rows = new float[p.size()][];
      for (int i = 0; i < rows.length; i++) rows[i] = data[p.ordinals()[i]];
      int[] selected = rows.length == 0 || keys == 0 ? null : DimensionAnalysis.topVarianceDimensions(rows, keys);
      result[c] = new ClusterPartition(c, p.centroid(), p.ordinals(), p.size(), selected);
    }
    return result;
  }

  static class Source implements IvfVectors {
    final ArrayIvfVectors full;
    final float[][] data;
    final String arm;
    final float[][] sidecar;
    final boolean profile;
    long boundNs, scoreNs, attempts, scored, physicalCoordinates;
    final int[] occupancy = new int[65];

    Source(float[][] data, String arm, ClusterPartition[] parts, boolean profile) {
      this.data = data;
      this.arm = arm;
      this.profile = profile;
      full = new ArrayIvfVectors(data, METRIC);
      if (arm.equals("sidecar")) {
        sidecar = new float[data.length][];
        for (var p : parts) {
          int[] keys = p.keyDimensions();
          for (int ordinal : p.ordinals()) {
            if (sidecar[ordinal] != null) throw new IllegalArgumentException("sidecar prototype requires no spill");
            sidecar[ordinal] = new float[keys.length];
            for (int k = 0; k < keys.length; k++) sidecar[ordinal][k] = data[ordinal][keys[k]];
          }
        }
      } else sidecar = null;
    }
    public int size() { return data.length; }
    public int dimension() { return data[0].length; }
    long payloadBytes() {
      if (sidecar == null) return 0;
      long bytes = 0;
      for (var row : sidecar) if (row != null) bytes += 4L * row.length;
      return bytes;
    }
    long mapBytes() { return 0; }
    int storedRows() { return sidecar == null ? 0 : sidecar.length; }
    void beginProfile() { physicalCoordinates = 0; }
    void profileBound(int ordinal, int[] keys) { physicalCoordinates += keys.length; }
    Scorer unprofiledScorer(float[] query, SimilarityFunction metric) {
      Scorer delegate = full.scorer(query, metric);
      return arm.equals("current") || arm.equals("off")
          ? delegate : new BoundScorer(this, query, delegate);
    }
    public Scorer scorer(float[] query, SimilarityFunction metric) {
      Scorer selected = unprofiledScorer(query, metric);
      if (!profile) return selected;
      boundNs = scoreNs = attempts = scored = 0;
      beginProfile();
      Arrays.fill(occupancy, 0);
      return new Scorer() {
        public void score(int[] ordinals, int count, float[] output) {
          long start = System.nanoTime();
          selected.score(ordinals, count, output);
          scoreNs += System.nanoTime() - start;
          scored += count;
          occupancy[count]++;
        }
        public double lowerBound(int ordinal, int[] keys) {
          long start = System.nanoTime();
          double value = selected.lowerBound(ordinal, keys);
          boundNs += System.nanoTime() - start;
          attempts++;
          profileBound(ordinal, keys);
          return value;
        }
      };
    }
  }

  static final class BoundScorer implements IvfVectors.Scorer {
    final Source source;
    final float[] query;
    final IvfVectors.Scorer delegate;
    int[] previousKeys;
    float[] packed;
    float[] differences;

    BoundScorer(Source source, float[] query, IvfVectors.Scorer delegate) {
      this.source = source;
      this.query = query;
      this.delegate = delegate;
    }
    public void score(int[] ordinals, int count, float[] output) {
      delegate.score(ordinals, count, output);
    }
    public double lowerBound(int ordinal, int[] keys) {
      if (previousKeys != keys) {
        if (packed == null || packed.length < keys.length) {
          packed = new float[keys.length];
          differences = new float[keys.length];
        }
        for (int i = 0; i < keys.length; i++) packed[i] = query[keys[i]];
        previousKeys = keys;
      }
      float[] row = source.data[ordinal];
      if (source.arm.equals("gather128") && VectorizationProvider.isPanamaEnabled()) {
        int end = SPECIES.loopBound(keys.length);
        for (int i = 0; i < end; i += SPECIES.length()) {
          var q = FloatVector.fromArray(SPECIES, packed, i);
          var v = FloatVector.fromArray(SPECIES, row, 0, keys, i);
          q.sub(v).intoArray(differences, i);
        }
        for (int i = end; i < keys.length; i++) differences[i] = packed[i] - row[keys[i]];
      } else {
        float[] selected = source.sidecar == null ? null : source.sidecar[ordinal];
        double sum = 0;
        for (int i = 0; i < keys.length; i++) {
          float diff = packed[i] - (selected == null ? row[keys[i]] : selected[i]);
          sum = Math.max(0, Math.nextDown(sum + (double) diff * diff));
        }
        return DimensionAnalysis.conservativeSquaredDistanceBound(sum, query.length);
      }
      double sum = 0;
      for (int i = 0; i < keys.length; i++) {
        float diff = differences[i];
        sum = Math.max(0, Math.nextDown(sum + (double) diff * diff));
      }
      return DimensionAnalysis.conservativeSquaredDistanceBound(sum, query.length);
    }
  }

  static void parity(IvfSearchResult expected, IvfSearchResult actual) {
    if (expected.hits().size() != actual.hits().size()) throw new AssertionError("hit count");
    for (int i = 0; i < expected.hits().size(); i++) {
      var a = expected.hits().get(i);
      var b = actual.hits().get(i);
      if (a.ordinal() != b.ordinal() || Float.floatToIntBits(a.score()) != Float.floatToIntBits(b.score()))
        throw new AssertionError("ordered exact parity at rank " + i + ": " + a + " / " + b);
    }
    if (expected.clustersSearched() != actual.clustersSearched()
        || expected.fullDistanceEvaluations() + expected.partialDistancePruned()
          != actual.fullDistanceEvaluations() + actual.partialDistancePruned())
      throw new AssertionError("routing/candidate accounting");
  }

  static String hits(IvfSearchResult result) {
    StringBuilder s = new StringBuilder("[");
    for (var h : result.hits()) {
      if (s.length() > 1) s.append(',');
      s.append('[').append(h.ordinal()).append(',').append(Float.floatToIntBits(h.score())).append(']');
    }
    return s.append(']').toString();
  }

  static int correct(float[] distance, IvfSearchResult result, int k) {
    var sorted = distance.clone();
    Arrays.sort(sorted);
    float boundary = sorted[k - 1];
    int strict = 0, better = 0, ties = 0;
    for (float d : distance) if (d < boundary) strict++;
    for (var hit : result.hits()) {
      float d = distance[hit.ordinal()];
      if (d < boundary) better++;
      else if (d == boundary) ties++;
    }
    return better + Math.min(ties, k - strict);
  }

  static void run(float[][] data, float[][] queries, int fork, int warmup, int passes) throws Exception {
    run(data, queries, fork, warmup, passes, ARMS, Source::new);
  }

  interface SourceFactory {
    Source create(float[][] data, String arm, ClusterPartition[] parts, boolean profile);
  }

  static void run(float[][] data, float[][] queries, int fork, int warmup, int passes,
      String[] arms, SourceFactory factory) throws Exception {
    int[] counts = new TreeSet<>(Arrays.asList(4, 16, 32, data[0].length / 8))
        .stream().filter(n -> n > 0 && n <= data[0].length).mapToInt(n -> n).toArray();
    var cap = VectorUtil.runtimeCapabilities();
    System.out.println("{\"kind\":\"runtime\",\"rows\":" + data.length + ",\"queries\":" + queries.length
        + ",\"dimension\":" + data[0].length + ",\"keys\":" + Arrays.toString(counts)
        + ",\"simd\":" + VectorizationProvider.isPanamaEnabled() + ",\"bits\":" + cap.activeVectorBits()
        + ",\"vector_fma\":" + cap.fastVectorFma() + ",\"scalar_fma\":" + cap.fastScalarFma()
        + ",\"gather_bits\":" + (VectorizationProvider.isPanamaEnabled() ? 128 : 0)
        + ",\"warmup\":" + warmup + ",\"passes\":" + passes + ",\"fork\":" + fork
        + ",\"arms\":[\"" + String.join("\",\"", arms) + "\"]"
        + (Arrays.asList(arms).contains("columns-simd")
            ? ",\"column_float_bits\":" + (VectorizationProvider.isPanamaEnabled() ? 128 : 0)
              + ",\"column_double_bits\":" + (VectorizationProvider.isPanamaEnabled() ? 256 : 0)
            : "") + "}");
    long buildStart = System.nanoTime();
    try (var base = IvfIndex.build(data, null, METRIC, new IvfBuildParams(16, 8, 0, false, 42, 0))) {
      System.out.println("{\"kind\":\"training\",\"ns\":" + (System.nanoTime() - buildStart) + "}");
      float[][] truth = new float[queries.length][data.length];
      for (int q = 0; q < queries.length; q++) VectorUtil.batchSquaredL2(queries[q], data, truth[q]);
      for (int keys : counts) {
        long keysStart = System.nanoTime();
        var parts = partitions(base, data, keys);
        System.out.println("{\"kind\":\"keys\",\"keys\":" + keys + ",\"ns\":" + (System.nanoTime() - keysStart) + "}");
        var indexes = new IvfIndex[arms.length];
        for (int a = 0; a < arms.length; a++) {
          long start = System.nanoTime();
          var p = a == 0 ? partitions(base, data, 0) : parts;
          var source = factory.create(data, arms[a], p, false);
          try (var encoded = IvfIndex.fromPrebuilt(base.buoyIndex(), p, data, METRIC)) {
            indexes[a] = IvfIndex.decode(encoded.encode(), source, METRIC);
          }
          System.out.println("{\"kind\":\"build\",\"keys\":" + keys + ",\"arm\":\"" + arms[a]
              + "\",\"ns\":" + (System.nanoTime() - start) + ",\"sidecar_payload_bytes\":" + source.payloadBytes()
              + ",\"map_bytes\":" + source.mapBytes() + ",\"stored_rows\":" + source.storedRows() + "}");
        }
        try {
          // Includes initial cold comparisons; exact parity remains active through warmup.
          for (int pass = -warmup; pass < passes; pass++) for (int q = 0; q < queries.length; q++) {
            var req = IvfSearchRequest.of(queries[q], 10, 8);
            var results = new IvfSearchResult[arms.length];
            long[] times = new long[arms.length], allocations = new long[arms.length];
            for (int j = 0; j < arms.length; j++) {
              int a = Math.floorMod(j + q + pass + fork, arms.length);
              long before = allocated(), start = System.nanoTime();
              results[a] = indexes[a].search(req);
              times[a] = System.nanoTime() - start;
              long after = allocated();
              allocations[a] = before < 0 || after < 0 ? -1 : after - before;
            }
            for (int a = 0; a < arms.length; a++) {
              parity(results[0], results[a]);
              if (a > 1 && results[a].partialDistancePruned() != results[1].partialDistancePruned())
                throw new AssertionError("equivalent bound changed rejection count");
              if (pass >= 0) System.out.println("{\"kind\":\"query\",\"keys\":" + keys + ",\"q\":" + q
                  + ",\"pass\":" + pass + ",\"arm\":\"" + arms[a] + "\",\"ns\":" + times[a]
                  + ",\"allocated\":" + allocations[a] + ",\"full\":" + results[a].fullDistanceEvaluations()
                  + ",\"rejected\":" + results[a].partialDistancePruned()
                  + ",\"correct\":" + correct(truth[q], results[a], 10) + ",\"hits\":" + hits(results[a]) + "}");
            }
          }
          for (int a = 1; a < arms.length; a++) {
            var source = factory.create(data, arms[a], parts, true);
            try (var diagnostic = IvfIndex.decode(indexes[a].encode(), source, METRIC)) {
              for (int q = 0; q < queries.length; q++) {
                var req = IvfSearchRequest.of(queries[q], 10, 8);
                long start = System.nanoTime();
                var result = diagnostic.search(req);
                long elapsed = System.nanoTime() - start;
                parity(indexes[0].search(req), result);
                if (source.scored != result.fullDistanceEvaluations()
                    || source.attempts < result.partialDistancePruned()
                    || source.boundNs + source.scoreNs > elapsed)
                  throw new AssertionError("profiling accounting");
                System.out.println("{\"kind\":\"profile\",\"keys\":" + keys + ",\"q\":" + q
                    + ",\"arm\":\"" + arms[a] + "\",\"elapsed_ns\":" + elapsed
                    + ",\"bound_ns\":" + source.boundNs + ",\"score_ns\":" + source.scoreNs
                    + ",\"attempts\":" + source.attempts + ",\"coordinates\":" + source.attempts * keys
                    + ",\"physical_coordinates\":" + source.physicalCoordinates
                    + ",\"scored\":" + source.scored + ",\"rejected\":" + result.partialDistancePruned()
                    + ",\"occupancy\":" + Arrays.toString(source.occupancy) + "}");
              }
            }
          }
        } finally {
          for (var index : indexes) if (index != null) index.close();
        }
      }
    }
    System.out.println("{\"kind\":\"complete\"}");
  }

  static void smoke() throws Exception {
    if (VectorizationProvider.isPanamaEnabled() == Boolean.getBoolean("vectors.forceScalar"))
      throw new AssertionError("requested scorer unavailable; check runtime service resources");
    Random rng = new Random(262);
    for (int dims : new int[] {32, 33, 960, 961}) {
      float[][] data = new float[128][dims], queries = new float[3][dims];
      for (var row : data) for (int d = 0; d < dims; d++) row[d] = rng.nextFloat();
      data[1] = data[0].clone();
      for (var q : queries) for (int d = 0; d < dims; d++) q[d] = rng.nextFloat();
      queries[0] = data[0].clone();
      run(data, queries, 0, 1, 1);
    }
    // Bound kernels must preserve the current bound exactly, including exceptional arithmetic.
    for (float value : new float[] {0, -0f, Float.MIN_VALUE, Float.MIN_NORMAL,
        Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NaN}) {
      float[] query = new float[33], row = new float[33];
      Arrays.fill(row, value);
      int[] keys = {32, 0, 16, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
      var part = new ClusterPartition(0, query, new int[] {0}, 1, keys);
      double expected = DimensionAnalysis.partialSquaredDistanceLowerBound(query, row, keys);
      for (String arm : Arrays.copyOfRange(ARMS, 2, ARMS.length)) {
        var source = new Source(new float[][] {row}, arm, new ClusterPartition[] {part}, false);
        double actual = source.scorer(query, METRIC).lowerBound(0, keys);
        if (Double.doubleToLongBits(expected) != Double.doubleToLongBits(actual))
          throw new AssertionError("bound bits " + arm + " / " + value);
        blackhole = actual;
      }
    }
    System.out.println("{\"kind\":\"smoke_complete\"}");
  }

  public static void main(String[] args) throws Exception {
    if (args.length == 1 && args[0].equals("--smoke")) { smoke(); return; }
    if (args.length != 3) throw new IllegalArgumentException("train.fbin query.fbin fork");
    float[][] data = read(Path.of(args[0]), 10000), queries = read(Path.of(args[1]), 100);
    if (data[0].length != queries[0].length) throw new IllegalArgumentException("dimension mismatch");
    int fork = Integer.parseInt(args[2]);
    if (fork < 0 || fork > 2) throw new IllegalArgumentException("fork must be 0..2");
    run(data, queries, fork, 3, 5);
  }
}
