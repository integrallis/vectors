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
package com.integrallis.vectors.hnsw;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.SimilarityFunction;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.Random;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * The cost of the reachability repair (#282). The repair's fixed-point loop rescanned every
 * unresolved orphan on every pass, which made a lock-based build of identical vectors 28.6x slower
 * (benchmark-results/2027-01-01-hnsw-build-merge-cost). These tests pin two things: the repair's
 * work is bounded by the orphans it resolves, and the graphs are bit-identical to the ones the
 * fixed-point loop produced (digests recorded from origin/main 0baad974 before the change).
 */
class ReachabilityRepairCostTest {

  private static final int M = 16;
  private static final int EF = 100;
  private static final long SEED = 7;

  /**
   * A lock-based build of identical vectors at one thread repairs thousands of orphans in one call
   * at the end of the build. Each orphan must cost a bounded number of neighbour checks, not one
   * per pass of a loop over all of them.
   */
  @Test
  void repairWorkIsBoundedByTheOrphansItResolves() {
    HnswGraph graph = build("lock1", tied(4096, 64));
    HnswReachabilityTest.assertReachable(graph);
    HnswReachabilityTree tree = graph.reachability();
    assertThat(tree.repairOrphans()).as("orphans repaired").isGreaterThan(1_000);
    assertThat(tree.repairChecks())
        .as("parent checks for %d orphans", tree.repairOrphans())
        .isLessThanOrEqualTo(4 * tree.repairOrphans());
  }

  @Tag("scalar-determinism")
  @ParameterizedTest(name = "{0} {1}")
  @CsvSource({
    "seq,tied,1b9e9fc0dbc18a88d99ad619007e8c676f4328ee4e9fc5e8ba1bbdb780d89a84",
    "lock1,tied,6f09861317f67598035b81d677b410376e61fe82e1dbfcb15d747214e34b3c2b",
    "det3,tied,0c2aba08c28b4a0cff8e39cf464e86949fbb6b91042344bd43541ead019d148b",
    "seq,clustered,59259ed59df84e501e80601b13eef164933d8c9e942d89e6916fe23816fd9100",
    "lock1,clustered,36268ac0c0dcf26103217b870f0e7e54880dde17d077c21cb8cd6643ff4a37cb",
    "det3,clustered,03a03f0c54d79523f32079af8e9ed3ecedd0923f7191e290e5827e9593060586",
    "det2,tied,0c2aba08c28b4a0cff8e39cf464e86949fbb6b91042344bd43541ead019d148b",
    "det2,clustered,03a03f0c54d79523f32079af8e9ed3ecedd0923f7191e290e5827e9593060586",
    "det8,tied,0c2aba08c28b4a0cff8e39cf464e86949fbb6b91042344bd43541ead019d148b",
    "det8,clustered,03a03f0c54d79523f32079af8e9ed3ecedd0923f7191e290e5827e9593060586",
    "merge,tied,b5ff92f8fedaf1f01981b9c127c2059efe512cab0f976d6d6b5adeda762100ba",
    "merge,clustered,7c6dbe2ed4167738d0a242308327e55a74a5439cfa99363a45bedb563ce5b845"
  })
  void graphsAreUnchangedByTheRepairRewrite(String builder, String data, String digest)
      throws Exception {
    float[][] rows = data.equals("tied") ? tied(2048, 32) : clustered(3000, 32, 16);
    HnswGraph graph = builder.equals("merge") ? merged(rows) : build(builder, rows);
    HnswReachabilityTest.assertReachable(graph);
    assertThat(digest(graph)).isEqualTo(digest);
  }

  /**
   * Many small graphs with M=4 orphan many records per repair, with orphans below other orphans, so
   * the order in which a repair settles them is exercised. One digest over all of them, recorded
   * from origin/main 0baad974 before the change.
   */
  @Tag("scalar-determinism")
  @Test
  void manySmallGraphsAreUnchangedByTheRepairRewrite() throws Exception {
    StringBuilder all = new StringBuilder();
    for (long seed = 0; seed < 24; seed++) {
      float[][] rows = seed % 3 == 0 ? tied(300, 8) : clusteredSeeded(600, 8, 6, seed);
      var vectors = new InMemoryVectors(rows);
      var metric = SimilarityFunction.EUCLIDEAN;
      all.append(digest(HnswGraphBuilder.create(4, 32, vectors, metric, seed).build()));
      all.append(digest(ConcurrentHnswGraphBuilder.create(4, 32, vectors, metric, seed).build(1)));
      all.append(
          digest(
              ConcurrentHnswGraphBuilder.create(4, 32, vectors, metric, seed)
                  .deterministic(true)
                  .build(2)));
    }
    assertThat(sha(all.toString())).isEqualTo(SMALL_GRAPHS_DIGEST);
  }

  /**
   * M=2 lock-based builds of tight clusters, picked from a sweep of 540 small graphs because they
   * depend on the order a repair pass settles orphans in: a record that becomes checkable partway
   * through a pass must be checked later in that same pass, as the fixed-point loop did, not in the
   * next one. Digest recorded from origin/main 0baad974.
   */
  @Tag("scalar-determinism")
  @Test
  void repairPassOrderIsThatOfTheFixedPointLoop() throws Exception {
    StringBuilder all = new StringBuilder();
    StringBuilder parallel = new StringBuilder();
    for (long[] c : PASS_ORDER_CASES) {
      long seed = c[0];
      float[][] rows = passOrderRows(seed, (int) c[1]);
      HnswGraph graph =
          ConcurrentHnswGraphBuilder.create(
                  2, 16, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, seed)
              .build(1);
      HnswReachabilityTest.assertReachable(graph);
      all.append(digest(graph));
      // The same rows through the deterministic builder, whose per-batch repair runs on the pool.
      HnswGraph batched =
          ConcurrentHnswGraphBuilder.create(
                  2, 16, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, seed)
              .deterministic(true)
              .build(3);
      HnswReachabilityTest.assertReachable(batched);
      parallel.append(digest(batched));
    }
    assertThat(sha(all.toString())).isEqualTo(PASS_ORDER_DIGEST);
    assertThat(sha(parallel.toString())).isEqualTo(PASS_ORDER_PARALLEL_DIGEST);
  }

  private static final String PASS_ORDER_DIGEST =
      "c2790c731f31aa625ac7a8b040a813feba573bd5101471140cc50e4ce44dd9cf";

  /** The deterministic builds of the pass-order fixtures, recorded from origin/main 62ee90e0. */
  private static final String PASS_ORDER_PARALLEL_DIGEST =
      "82a4dd48346a89a743e984ad6f85bd341f74cb31267c29d78ff783c1335eb89c";

  private static final String SMALL_GRAPHS_DIGEST =
      "872cc7afec418458a73d20f62f7c4e665a489b04d5e0d5cc54abfd7a40b1fb63";

  /**
   * Every repair of the deterministic builder takes the parallel first pass (threshold 1): the
   * graphs must still be main's, the pass must have run, and some answers checked ahead must have
   * been re-checked because an orphan they waited on was settled earlier in the pass.
   */
  @Tag("scalar-determinism")
  @Test
  void theParallelFirstPassGivesTheSerialGraphs() throws Exception {
    int saved = HnswReachabilityTree.parallelFirstPassMin;
    HnswReachabilityTree.parallelFirstPassMin = 1;
    try {
      long ahead = 0;
      long kept = 0;
      for (String data : new String[] {"tied", "clustered"}) {
        float[][] rows = data.equals("tied") ? tied(2048, 32) : clustered(3000, 32, 16);
        String expected = data.equals("tied") ? DET_TIED : DET_CLUSTERED;
        for (String builder : new String[] {"det2", "det3", "det8"}) {
          HnswGraph graph = build(builder, rows);
          assertThat(digest(graph)).as("%s %s", builder, data).isEqualTo(expected);
          ahead += graph.reachability().checksAhead();
          kept += graph.reachability().checksAheadKept();
        }
      }
      StringBuilder parallel = new StringBuilder();
      for (long[] c : PASS_ORDER_CASES) {
        float[][] rows = passOrderRows(c[0], (int) c[1]);
        HnswGraph graph =
            ConcurrentHnswGraphBuilder.create(
                    2, 16, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, c[0])
                .deterministic(true)
                .build(3);
        parallel.append(digest(graph));
        ahead += graph.reachability().checksAhead();
        kept += graph.reachability().checksAheadKept();
      }
      assertThat(sha(parallel.toString())).isEqualTo(PASS_ORDER_PARALLEL_DIGEST);
      assertThat(ahead).as("checks made ahead").isPositive();
      assertThat(kept).as("answers kept").isPositive().isLessThan(ahead);
    } finally {
      HnswReachabilityTree.parallelFirstPassMin = saved;
    }
  }

  /**
   * Small, orphan-heavy deterministic builds (M=2, 400 rows in tight 4-d clusters) with every
   * repair on the parallel path. In seeds 8 and 14 an answer checked ahead succeeds only after a
   * candidate before it was blocked; if that blocker is not kept with the answer, a settle earlier
   * in the pass goes unnoticed and the graph differs (review mutant M8 on #300). Digest recorded
   * from the serial repair of origin/main 0e20822d.
   */
  @Tag("scalar-determinism")
  @Test
  void answersCheckedAheadKeepTheBlockersBeforeTheirReplacement() throws Exception {
    int saved = HnswReachabilityTree.parallelFirstPassMin;
    HnswReachabilityTree.parallelFirstPassMin = 1;
    try {
      StringBuilder all = new StringBuilder();
      for (long seed = 0; seed < 16; seed++) {
        Random random = new Random(seed);
        int clusters = 3 + (int) (seed % 4) * 3;
        float[][] centres = new float[clusters][4];
        for (float[] x : centres) for (int d = 0; d < 4; d++) x[d] = random.nextFloat();
        float[][] rows = new float[400][4];
        for (float[] row : rows) {
          float[] centre = centres[random.nextInt(clusters)];
          for (int d = 0; d < 4; d++) row[d] = centre[d] + 0.001f * (float) random.nextGaussian();
        }
        HnswGraph graph =
            ConcurrentHnswGraphBuilder.create(
                    2, 16, new InMemoryVectors(rows), SimilarityFunction.EUCLIDEAN, seed)
                .deterministic(true)
                .build(3);
        HnswReachabilityTest.assertReachable(graph);
        all.append(digest(graph));
      }
      assertThat(sha(all.toString())).isEqualTo(BLOCKERS_BEFORE_REPLACEMENT_DIGEST);
    } finally {
      HnswReachabilityTree.parallelFirstPassMin = saved;
    }
  }

  private static final String BLOCKERS_BEFORE_REPLACEMENT_DIGEST =
      "ab6ecfb02de6752c51d4fea346fafb100ac55cfd045f6fb57ce1ed923746adab";

  private static final long[][] PASS_ORDER_CASES = {{36, 12}, {43, 3}, {44, 3}};

  private static float[][] passOrderRows(long seed, int clusters) {
    Random random = new Random(seed);
    float[][] centres = new float[clusters][4];
    for (float[] x : centres) for (int d = 0; d < 4; d++) x[d] = random.nextFloat();
    float[][] rows = new float[400][4];
    for (float[] row : rows) {
      float[] centre = centres[random.nextInt(clusters)];
      for (int d = 0; d < 4; d++) row[d] = centre[d] + 0.001f * (float) random.nextGaussian();
    }
    return rows;
  }

  private static final String DET_TIED =
      "0c2aba08c28b4a0cff8e39cf464e86949fbb6b91042344bd43541ead019d148b";
  private static final String DET_CLUSTERED =
      "03a03f0c54d79523f32079af8e9ed3ecedd0923f7191e290e5827e9593060586";

  private static HnswGraph build(String builder, float[][] rows) {
    var vectors = new InMemoryVectors(rows);
    var metric = SimilarityFunction.EUCLIDEAN;
    return switch (builder) {
      case "seq" -> HnswGraphBuilder.create(M, EF, vectors, metric, SEED).build();
      case "lock1" -> ConcurrentHnswGraphBuilder.create(M, EF, vectors, metric, SEED).build(1);
      case "det2", "det3", "det8" ->
          ConcurrentHnswGraphBuilder.create(M, EF, vectors, metric, SEED)
              .deterministic(true)
              .build(builder.charAt(3) - '0');
      default -> throw new IllegalArgumentException(builder);
    };
  }

  /** The #282 merge cell: a deterministic graph with 30% of its records deleted (seed 282). */
  private static HnswGraph merged(float[][] rows) {
    HnswGraph old = build("det3", rows);
    var random = new SplittableRandom(282);
    int[] oldToNew = new int[rows.length];
    var kept = new ArrayList<float[]>();
    for (int i = 0; i < rows.length; i++) {
      if (random.nextInt(100) < 30) {
        oldToNew[i] = -1;
      } else {
        oldToNew[i] = kept.size();
        kept.add(rows[i]);
      }
    }
    return HnswGraphMerger.merge(
        old, kept.toArray(float[][]::new), oldToNew, SimilarityFunction.EUCLIDEAN, M, EF);
  }

  private static float[][] tied(int n, int dim) {
    float[][] rows = new float[n][dim];
    for (float[] row : rows) java.util.Arrays.fill(row, 0.5f);
    return rows;
  }

  private static float[][] clustered(int n, int dim, int clusters) {
    return clusteredSeeded(n, dim, clusters, 283);
  }

  private static float[][] clusteredSeeded(int n, int dim, int clusters, long seed) {
    Random random = new Random(seed);
    float[][] centres = new float[clusters][dim];
    for (float[] c : centres) for (int d = 0; d < dim; d++) c[d] = random.nextFloat();
    float[][] rows = new float[n][dim];
    for (int i = 0; i < n; i++) {
      float[] c = centres[random.nextInt(clusters)];
      for (int d = 0; d < dim; d++) rows[i][d] = c[d] + 0.01f * (float) random.nextGaussian();
    }
    return rows;
  }

  private static String digest(HnswGraph g) throws Exception {
    StringBuilder sb = new StringBuilder();
    sb.append(g.entryNode()).append('/').append(g.maxLevel()).append('\n');
    for (int u = 0; u < g.size(); u++) {
      sb.append(u).append('@').append(g.nodeLevel(u)).append(':');
      for (int layer = 0; layer <= g.nodeLevel(u); layer++) {
        NeighborArray na = g.getNeighbors(u, layer);
        sb.append('[');
        for (int k = 0; k < na.size(); k++) {
          sb.append(na.node(k))
              .append('=')
              .append(Float.floatToRawIntBits(na.score(k)))
              .append(',');
        }
        sb.append(']');
      }
      sb.append('\n');
    }
    return sha(sb.toString());
  }

  private static String sha(String text) throws Exception {
    byte[] hash =
        MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8));
    return HexFormat.of().formatHex(hash);
  }
}
