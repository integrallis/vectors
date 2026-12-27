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
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.TreeSet;

/** Uses the production scan and scorer; diagnostic counters never enter timed searches. */
public final class HarmonyPayoff {
  private static final SimilarityFunction METRIC = SimilarityFunction.EUCLIDEAN;

  static float[][] read(Path file) throws Exception {
    try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))) {
      int rows = Integer.reverseBytes(in.readInt());
      int dims = Integer.reverseBytes(in.readInt());
      if (rows <= 0 || rows > 10000 || dims <= 0 || dims > 4096
          || Files.size(file) != 8L + 4L * rows * dims) {
        throw new IllegalArgumentException("invalid bounded fbin: " + file);
      }
      float[][] result = new float[rows][dims];
      for (float[] row : result) {
        for (int d = 0; d < dims; d++) {
          row[d] = Float.intBitsToFloat(Integer.reverseBytes(in.readInt()));
          if (!Float.isFinite(row[d])) throw new IllegalArgumentException("nonfinite input");
        }
      }
      return result;
    }
  }

  static int[] keyCounts(int dims) {
    var counts = new TreeSet<Integer>();
    for (int n : new int[] {1, 2, 4, 8, 16, 32, Math.max(1, dims / 8)}) {
      counts.add(Math.min(n, dims));
    }
    return counts.stream().mapToInt(Integer::intValue).toArray();
  }

  static IvfIndex withKeys(IvfIndex base, float[][] data, int keys) {
    ClusterPartition[] parts = new ClusterPartition[base.k()];
    for (int c = 0; c < parts.length; c++) {
      var part = base.partition(c);
      float[][] rows = new float[part.size()][];
      for (int i = 0; i < rows.length; i++) rows[i] = data[part.ordinals()[i]];
      int[] selected = rows.length == 0 ? null : DimensionAnalysis.topVarianceDimensions(rows, keys);
      parts[c] = new ClusterPartition(c, part.centroid(), part.ordinals(), part.size(), selected);
    }
    return IvfIndex.fromPrebuilt(base.buoyIndex(), parts, data, METRIC);
  }

  static void requireParity(IvfSearchResult off, IvfSearchResult on) {
    if (off.hits().size() != on.hits().size()) throw new AssertionError("hit count changed");
    for (int i = 0; i < off.hits().size(); i++) {
      var a = off.hits().get(i);
      var b = on.hits().get(i);
      if (a.ordinal() != b.ordinal()
          || Float.floatToIntBits(a.score()) != Float.floatToIntBits(b.score())) {
        throw new AssertionError("ranked ordinal/score bits changed at " + i
            + "; off=" + hits(off) + "; on=" + hits(on));
      }
    }
    if (off.clustersSearched() != on.clustersSearched()
        || off.fullDistanceEvaluations()
            != on.fullDistanceEvaluations() + on.partialDistancePruned()) {
      throw new AssertionError("scan accounting changed");
    }
  }

  record Truth(float[] distances, float boundary, int strict, int k) {
    int correct(List<IvfHit> hits) {
      int better = 0, tied = 0;
      for (var hit : hits) {
        float distance = distances[hit.ordinal()];
        if (distance < boundary) better++;
        else if (distance == boundary) tied++;
      }
      return better + Math.min(tied, k - strict);
    }
  }

  static Truth truth(float[][] data, float[] query, int k) {
    float[] distance = new float[data.length];
    VectorUtil.batchSquaredL2(query, data, distance);
    float[] sorted = distance.clone();
    Arrays.sort(sorted);
    float boundary = sorted[k - 1];
    int strict = 0;
    for (float d : distance) if (d < boundary) strict++;
    return new Truth(distance, boundary, strict, k);
  }

  static String hits(IvfSearchResult result) {
    StringBuilder out = new StringBuilder("[");
    for (var hit : result.hits()) {
      if (out.length() > 1) out.append(',');
      out.append('[').append(hit.ordinal()).append(',')
          .append(Float.floatToIntBits(hit.score())).append(']');
    }
    return out.append(']').toString();
  }

  static String sha(byte[] bytes) throws Exception {
    return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
  }

  /** Wrap the real heap scorer only for a separate, untimed diagnostic pass. */
  static final class CountedVectors implements IvfVectors {
    final ArrayIvfVectors delegate;
    int attempted;
    int scored;
    final int[] batches = new int[65];

    CountedVectors(float[][] data) { delegate = new ArrayIvfVectors(data, METRIC); }
    @Override public int size() { return delegate.size(); }
    @Override public int dimension() { return delegate.dimension(); }
    @Override public Scorer scorer(float[] query, SimilarityFunction metric) {
      attempted = 0;
      scored = 0;
      Arrays.fill(batches, 0);
      Scorer actual = delegate.scorer(query, metric);
      return new Scorer() {
        @Override public void score(int[] ordinals, int count, float[] output) {
          scored += count;
          batches[count]++;
          actual.score(ordinals, count, output);
        }
        @Override public double lowerBound(int ordinal, int[] keys) {
          attempted++;
          return actual.lowerBound(ordinal, keys);
        }
      };
    }
  }

  public static void main(String[] args) throws Exception {
    if (args.length != 4) throw new IllegalArgumentException("train.fbin query.fbin warmup passes");
    float[][] data = read(Path.of(args[0])), queries = read(Path.of(args[1]));
    int warmup = Integer.parseInt(args[2]), passes = Integer.parseInt(args[3]);
    if (data.length < 16 || queries.length < 2 || queries.length > 100
        || data[0].length != queries[0].length || warmup < 1 || passes < 1) {
      throw new IllegalArgumentException("invalid bounded run configuration");
    }
    int k = 10, nprobe = 8;
    var capabilities = VectorUtil.runtimeCapabilities();
    System.out.println("{\"kind\":\"runtime\",\"provider\":\""
        + VectorizationProvider.getProviderName() + "\",\"simd\":"
        + VectorizationProvider.isPanamaEnabled() + ",\"vector_bits\":" + capabilities.activeVectorBits()
        + ",\"fast_vector_fma\":" + capabilities.fastVectorFma()
        + ",\"fast_scalar_fma\":" + capabilities.fastScalarFma() + ",\"rows\":" + data.length
        + ",\"queries\":" + queries.length + ",\"dimension\":" + data[0].length
        + ",\"keys\":" + Arrays.toString(keyCounts(data[0].length))
        + ",\"warmup\":" + warmup + ",\"passes\":" + passes + "}");
    Truth[] exact = new Truth[queries.length];
    for (int q = 0; q < queries.length; q++) exact[q] = truth(data, queries[q], k);
    long start = System.nanoTime();
    try (var off = IvfIndex.build(data, null, METRIC, new IvfBuildParams(16, 8, 0, false, 42, 0))) {
      System.out.println("{\"kind\":\"build\",\"ns\":" + (System.nanoTime() - start)
          + ",\"bytes\":" + off.encode().length + ",\"metadata_sha256\":\""
          + sha(off.encode()) + "\",\"routing_sha256\":\"" + sha(off.buoyIndex().encode()) + "\"}");
      for (int c = 0; c < off.k(); c++) {
        if (off.partition(c).hasKeyDimensions()) throw new AssertionError("off has keys");
      }
      for (int keys : keyCounts(data[0].length)) {
        start = System.nanoTime();
        try (var on = withKeys(off, data, keys)) {
          long metadataNs = System.nanoTime() - start;
          if (off.buoyIndex() != on.buoyIndex()) throw new AssertionError("routing changed");
          for (int c = 0; c < off.k(); c++) {
            if (!Arrays.equals(off.partition(c).ordinals(), on.partition(c).ordinals())) {
              throw new AssertionError("posting order changed");
            }
          }
          System.out.println("{\"kind\":\"metadata\",\"keys\":" + keys + ",\"ns\":"
              + metadataNs + ",\"bytes\":" + (on.encode().length - off.encode().length)
              + ",\"metadata_sha256\":\"" + sha(on.encode()) + "\"}");
          for (int pass = 0; pass < warmup; pass++) {
            for (int q = 0; q < queries.length; q++) {
              var req = IvfSearchRequest.of(queries[q], k, nprobe);
              if ((q + pass) % 2 == 0) { off.search(req); on.search(req); }
              else { on.search(req); off.search(req); }
            }
          }
          for (int pass = 0; pass < passes; pass++) {
            for (int q = 0; q < queries.length; q++) {
              var req = IvfSearchRequest.of(queries[q], k, nprobe);
              IvfSearchResult a, b;
              long aNs, bNs;
              if ((q + pass) % 2 == 0) {
                start = System.nanoTime(); a = off.search(req); aNs = System.nanoTime() - start;
                start = System.nanoTime(); b = on.search(req); bNs = System.nanoTime() - start;
              } else {
                start = System.nanoTime(); b = on.search(req); bNs = System.nanoTime() - start;
                start = System.nanoTime(); a = off.search(req); aNs = System.nanoTime() - start;
              }
              try {
                requireParity(a, b);
              } catch (AssertionError failure) {
                throw new AssertionError("keys=" + keys + " query=" + q + " pass=" + pass, failure);
              }
              System.out.println("{\"kind\":\"query\",\"keys\":" + keys + ",\"q\":" + q
                  + ",\"pass\":" + pass + ",\"off_first\":" + ((q + pass) % 2 == 0)
                  + ",\"off_ns\":" + aNs + ",\"on_ns\":" + bNs
                  + ",\"off_full\":" + a.fullDistanceEvaluations()
                  + ",\"on_full\":" + b.fullDistanceEvaluations()
                  + ",\"rejected\":" + b.partialDistancePruned()
                  + ",\"correct\":" + exact[q].correct(b.hits()) + ",\"k\":" + k
                  + ",\"off_hits\":" + hits(a) + ",\"hits\":" + hits(b) + "}");
            }
          }
          var counted = new CountedVectors(data);
          try (var diagnostic = IvfIndex.decode(on.encode(), counted, METRIC)) {
            for (int q = 0; q < queries.length; q++) {
              var req = IvfSearchRequest.of(queries[q], k, nprobe);
              var result = diagnostic.search(req);
              requireParity(off.search(req), result);
              if (counted.scored != result.fullDistanceEvaluations()
                  || counted.attempted < result.partialDistancePruned()) {
                throw new AssertionError("diagnostic counter mismatch");
              }
              System.out.println("{\"kind\":\"diagnostic\",\"keys\":" + keys + ",\"q\":" + q
                  + ",\"attempted\":" + counted.attempted + ",\"scored\":" + counted.scored
                  + ",\"rejected\":" + result.partialDistancePruned()
                  + ",\"batches\":" + Arrays.toString(counted.batches) + "}");
            }
          }
        }
      }
    }
    System.out.println("{\"kind\":\"complete\"}");
  }
}
