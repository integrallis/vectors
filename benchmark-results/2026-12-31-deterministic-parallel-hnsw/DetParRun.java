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

import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.hnsw.HnswGraph;
import com.integrallis.vectors.hnsw.HnswIndex;
import com.integrallis.vectors.hnsw.NeighborArray;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Locale;

/**
 * One run of the #274 protocol. Args: dataset train.fbin test.fbin gt.ibin metric arm(lock|det)
 * threads seed. Prints one JSON line.
 */
public final class DetParRun {
  private static final int[] EFS = {10, 20, 40, 80, 160};

  public static void main(String[] args) throws Exception {
    String dataset = args[0];
    float[][] train = readF(Path.of(args[1]));
    float[][] test = readF(Path.of(args[2]));
    int[][] gt = readI(Path.of(args[3]));
    SimilarityFunction metric = SimilarityFunction.valueOf(args[4]);
    String arm = args[5];
    int threads = Integer.parseInt(args[6]);
    long seed = Long.parseLong(args[7]);
    double load = ManagementFactory.getOperatingSystemMXBean().getSystemLoadAverage();

    HnswIndex.Builder b =
        HnswIndex.builder(train, metric)
            .maxConnections(16)
            .efConstruction(200)
            .seed(seed)
            .parallelism(threads);
    if (arm.equals("det")) b.deterministicParallel(true);
    else if (!arm.equals("lock")) throw new IllegalArgumentException(arm);
    long t0 = System.nanoTime();
    HnswIndex index = b.build();
    double buildMs = (System.nanoTime() - t0) / 1e6;
    String hash = graphHash(index.graph());

    StringBuilder recall = new StringBuilder();
    StringBuilder expanded = new StringBuilder();
    for (int ef : EFS) {
      long hits = 0;
      long before = index.nodesVisitedTotal();
      for (int q = 0; q < test.length; q++) {
        int[] ids = index.search(test[q], 10, ef).nodeIds();
        for (int id : ids) for (int k = 0; k < 10; k++) if (gt[q][k] == id) hits++;
      }
      long visited = index.nodesVisitedTotal() - before;
      if (recall.length() > 0) {
        recall.append(',');
        expanded.append(',');
      }
      recall.append(String.format(Locale.ROOT, "\"%d\":%.5f", ef, hits / (10.0 * test.length)));
      expanded.append(String.format(Locale.ROOT, "\"%d\":%.2f", ef, visited / (double) test.length));
    }
    System.out.printf(
        Locale.ROOT,
        "{\"dataset\":\"%s\",\"n\":%d,\"dim\":%d,\"metric\":\"%s\",\"arm\":\"%s\",\"threads\":%d,"
            + "\"seed\":%d,\"nproc\":%d,\"load1\":%.2f,\"build_ms\":%.1f,\"graph_sha256\":\"%s\","
            + "\"recall_at_10\":{%s},\"expanded_per_query\":{%s},\"queries\":%d,\"java\":\"%s\"}%n",
        dataset, train.length, train[0].length, metric, arm, threads, seed,
        Runtime.getRuntime().availableProcessors(), load, buildMs, hash, recall, expanded,
        test.length, System.getProperty("java.runtime.version"));
  }

  /** SHA-256 over entry, max level, then per node its level and every layer's ids and score bits. */
  static String graphHash(HnswGraph g) throws Exception {
    MessageDigest md = MessageDigest.getInstance("SHA-256");
    ByteBuffer buf = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
    buf.putInt(g.entryNode()).putInt(g.maxLevel()).putInt(g.size());
    for (int u = 0; u < g.size(); u++) {
      int level = g.nodeLevel(u);
      flushIfNeeded(md, buf, 8);
      buf.putInt(u).putInt(level);
      for (int layer = 0; layer <= level; layer++) {
        NeighborArray na = g.getNeighbors(u, layer);
        flushIfNeeded(md, buf, 4 + 8 * na.size());
        buf.putInt(na.size());
        for (int k = 0; k < na.size(); k++) {
          buf.putInt(na.node(k)).putInt(Float.floatToRawIntBits(na.score(k)));
        }
      }
    }
    buf.flip();
    md.update(buf);
    return HexFormat.of().formatHex(md.digest());
  }

  private static void flushIfNeeded(MessageDigest md, ByteBuffer buf, int need) {
    if (buf.remaining() < need) {
      buf.flip();
      md.update(buf);
      buf.clear();
    }
  }

  private static ByteBuffer map(Path p) throws IOException {
    try (FileChannel ch = FileChannel.open(p, StandardOpenOption.READ)) {
      return ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size()).order(ByteOrder.LITTLE_ENDIAN);
    }
  }

  private static float[][] readF(Path p) throws IOException {
    ByteBuffer b = map(p);
    int n = b.getInt(0), d = b.getInt(4);
    var fb = b.position(8).slice().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
    float[][] rows = new float[n][d];
    for (float[] r : rows) fb.get(r);
    return rows;
  }

  private static int[][] readI(Path p) throws IOException {
    ByteBuffer b = map(p);
    int n = b.getInt(0), d = b.getInt(4);
    var ib = b.position(8).slice().order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
    int[][] rows = new int[n][d];
    for (int[] r : rows) ib.get(r);
    return rows;
  }
}
