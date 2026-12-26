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
import com.integrallis.vectors.core.*;
import com.integrallis.vectors.db.*;
import com.integrallis.vectors.ivf.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

/** Bounded published-data qualification. Arguments are frozen by run.py. */
public class IvfQualification {
  static float[][] read(Path path, int max) throws Exception {
    var b = ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);
    boolean fvec = path.toString().endsWith(".fvecs");
    int n, dim;
    if (fvec) { dim = b.getInt(0); n = Math.min(max, b.remaining() / (4 + 4 * dim)); }
    else { n = Math.min(max, b.getInt()); dim = b.getInt(); }
    float[][] data = new float[n][dim];
    for (var row : data) {
      if (fvec && b.getInt() != dim) throw new AssertionError("ragged fvecs");
      for (int d = 0; d < dim; d++) row[d] = b.getFloat();
    }
    return data;
  }
  static VectorCollectionBuilder builder(int dim, IndexType type, Path path) {
    return VectorCollection.builder().dimension(dim).metric(SimilarityFunction.EUCLIDEAN)
        .indexType(type).ivfK(64).ivfNprobe(8).ivfMaxIter(20).ivfSeed(42)
        .ivfPqSubspaces(16).ivfPqClusters(16).ivfRescoreFactor(4).storagePath(path);
  }
  static long usedHeap() throws Exception {
    System.gc(); Thread.sleep(150);
    return Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();
  }
  static String ids(List<IvfHit> hits) { return hits.stream().map(h -> "" + h.ordinal()).toList().toString(); }
  static String publicIds(List<SearchResult.Hit> hits) { return hits.stream().map(SearchResult.Hit::id).toList().toString(); }
  public static void main(String[] args) throws Exception {
    String mode = args[0]; Path train = Path.of(args[1]), queries = Path.of(args[2]);
    Path fixture = Path.of(args[3]); IndexType type = IndexType.valueOf(args[4]);
    if (mode.equals("prepare")) {
      float[][] data = read(train, 10000);
      long start = System.nanoTime();
      try (var collection = builder(data[0].length, type, fixture).build()) {
        for (int i = 0; i < data.length; i++) collection.add(Document.of("" + i, data[i]));
        collection.commit();
      }
      System.out.println("{\"kind\":\"build\",\"rows\":" + data.length + ",\"dim\":" + data[0].length
          + ",\"ns\":" + (System.nanoTime() - start) + "}");
      return;
    }
    float[][] qs = read(queries, 100);
    if (mode.equals("open")) {
      for (int cycle = 0; cycle < 2; cycle++) {
        long heapBefore = usedHeap(), start = System.nanoTime();
        try (var collection = builder(qs[0].length, type, fixture).build()) {
          long openNs = System.nanoTime() - start;
          long heapDelta = usedHeap() - heapBefore;
          for (int pass = 0; pass < 3; pass++) for (var q : qs)
            collection.search(SearchRequest.builder(q, 10).searchListSize(8).overQueryFactor(1).build());
          long[] times = new long[qs.length * 5];
          int idx = 0;
          for (int pass = 0; pass < 5; pass++) for (int q = 0; q < qs.length; q++) {
            start = System.nanoTime();
            var hits = collection.search(SearchRequest.builder(qs[q], 10).searchListSize(8).overQueryFactor(1).build()).hits();
            times[idx++] = System.nanoTime() - start;
            if (pass == 0) System.out.println("{\"kind\":\"hits\",\"cycle\":" + cycle + ",\"q\":" + q + ",\"ids\":" + publicIds(hits) + "}");
          }
          Arrays.sort(times);
          System.out.println("{\"kind\":\"open\",\"cycle\":" + cycle + ",\"open_ns\":" + openNs
              + ",\"heap_delta\":" + heapDelta + ",\"median_ns\":" + times[times.length/2]
              + ",\"p95_ns\":" + times[(int)(times.length*.95)] + "}");
        }
      }
      return;
    }
    float[][] data = read(train, 10000);
    var params = new IvfBuildParams(64, 20, 0, false, 42, 0);
    // Compute exact full-scan ground truth independently of routing or pruning.
    int[][] gt = new int[qs.length][10];
    for (int q = 0; q < qs.length; q++) {
      float[] dist = new float[data.length]; VectorUtil.batchSquaredL2(qs[q], data, dist);
      Integer[] ord = new Integer[data.length]; Arrays.setAll(ord, i -> i);
      Arrays.sort(ord, Comparator.<Integer>comparingDouble(i -> dist[i]).thenComparingInt(i -> i));
      for (int k = 0; k < 10; k++) gt[q][k] = ord[k];
    }
    long start = System.nanoTime();
    try (var baseline = IvfIndex.build(data, null, SimilarityFunction.EUCLIDEAN, params)) {
      System.out.println("{\"kind\":\"direct_build\",\"keys\":0,\"ns\":" + (System.nanoTime() - start) + "}");
      for (int keys : new int[] {data[0].length / 8, data[0].length / 4}) {
        start = System.nanoTime();
        try (var pruned = IvfIndex.build(data, null, SimilarityFunction.EUCLIDEAN, params.withHarmony(keys))) {
          System.out.println("{\"kind\":\"direct_build\",\"keys\":" + keys + ",\"ns\":" + (System.nanoTime() - start) + "}");
          if (!Arrays.deepEquals(baseline.buoyIndex().buoyVectors(), pruned.buoyIndex().buoyVectors())) throw new AssertionError("routing changed");
          for (int probe : new int[] {8, 16}) {
            for (int pass = 0; pass < 3; pass++) for (var q : qs) {
              var req = IvfSearchRequest.of(q, 10, probe); baseline.search(req); pruned.search(req);
            }
            for (int q = 0; q < qs.length; q++) {
            var req = IvfSearchRequest.of(qs[q], 10, probe);
            IvfSearchResult base, actual; long baseNs, prunedNs;
            if (q % 2 == 0) {
              start = System.nanoTime(); base = baseline.search(req); baseNs = System.nanoTime()-start;
              start = System.nanoTime(); actual = pruned.search(req); prunedNs = System.nanoTime()-start;
            } else {
              start = System.nanoTime(); actual = pruned.search(req); prunedNs = System.nanoTime()-start;
              start = System.nanoTime(); base = baseline.search(req); baseNs = System.nanoTime()-start;
            }
            if (!ids(base.hits()).equals(ids(actual.hits()))) throw new AssertionError("pruning changed neighbors: q=" + q);
            int[] truth = gt[q];
            long correct = actual.hits().stream().filter(h -> Arrays.stream(truth).anyMatch(i -> i == h.ordinal())).count();
            System.out.println("{\"kind\":\"pruning\",\"keys\":" + keys + ",\"probe\":" + probe + ",\"q\":" + q
                + ",\"baseline_full\":" + base.fullDistanceEvaluations() + ",\"pruned_full\":" + actual.fullDistanceEvaluations()
                + ",\"baseline_ns\":" + baseNs + ",\"pruned_ns\":" + prunedNs
                + ",\"skipped\":" + actual.partialDistancePruned() + ",\"correct\":" + correct + ",\"ids\":" + ids(actual.hits()) + "}");
            }
          }
        }
      }
    }
  }
}
