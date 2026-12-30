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

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.SearchRequest;
import com.integrallis.vectors.db.SearchResult;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.VectorCollectionBuilder;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.Comparator;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

/**
 * One run of the #231 protocol: build a persistent HNSW collection, time the commit, hash graph.bin,
 * measure recall@10. Prints one JSON line.
 *
 * <p>Args: dataset train.fbin test.fbin metric n arm(seq|par) seed workDir
 */
public final class BuildSeedRun {
  public static void main(String[] args) throws Exception {
    String dataset = args[0];
    float[][] train = readFbin(Path.of(args[1]), Integer.parseInt(args[4]));
    float[][] test = readFbin(Path.of(args[2]), Integer.MAX_VALUE);
    SimilarityFunction metric = SimilarityFunction.valueOf(args[3]);
    String arm = args[5];
    long seed = Long.parseLong(args[6]);
    Path work = Files.createTempDirectory(Path.of(args[7]), "run-");
    double load = ManagementFactory.getOperatingSystemMXBean().getSystemLoadAverage();

    VectorCollectionBuilder b =
        VectorCollection.builder()
            .dimension(train[0].length)
            .metric(metric)
            .indexType(IndexType.HNSW)
            .hnswSeed(seed)
            .autoCommitThreshold(Integer.MAX_VALUE)
            .storagePath(work);
    if (arm.equals("seq")) {
      b.hnswBuildThreads(1);
    } else if (!arm.equals("par")) {
      throw new IllegalArgumentException("arm must be seq or par: " + arm);
    }
    long buildNanos;
    double recall;
    String sha;
    try (VectorCollection c = b.build()) {
      for (int i = 0; i < train.length; i++) c.add(Document.of("v" + i, train[i]));
      long t0 = System.nanoTime();
      c.commit();
      buildNanos = System.nanoTime() - t0;
      sha = sha256(graphFile(work));
      int hits = 0;
      for (float[] q : test) {
        Set<String> exact = exactTop10(train, q, metric);
        for (SearchResult.Hit h :
            c.search(SearchRequest.builder(q, 10).searchListSize(100).build()).hits()) {
          if (exact.contains(h.id())) hits++;
        }
      }
      recall = hits / (10.0 * test.length);
    }
    deleteTree(work);
    System.out.printf(
        "{\"dataset\":\"%s\",\"n\":%d,\"dim\":%d,\"metric\":\"%s\",\"arm\":\"%s\",\"seed\":%d,"
            + "\"processors\":%d,\"load1\":%.2f,\"build_ms\":%.1f,\"graph_sha256\":\"%s\","
            + "\"recall_at_10\":%.4f,\"queries\":%d,\"java\":\"%s\"}%n",
        dataset,
        train.length,
        train[0].length,
        metric,
        arm,
        seed,
        Runtime.getRuntime().availableProcessors(),
        load,
        buildNanos / 1e6,
        sha,
        recall,
        test.length,
        System.getProperty("java.runtime.version"));
  }

  private static Set<String> exactTop10(float[][] train, float[] q, SimilarityFunction metric) {
    Integer[] order = new Integer[train.length];
    float[] scores = new float[train.length];
    for (int i = 0; i < train.length; i++) {
      order[i] = i;
      scores[i] = metric.compare(q, train[i]);
    }
    java.util.Arrays.sort(order, Comparator.comparingDouble((Integer i) -> -scores[i]));
    Set<String> top = new HashSet<>();
    for (int i = 0; i < 10; i++) top.add("v" + order[i]);
    return top;
  }

  private static Path graphFile(Path root) throws IOException {
    try (Stream<Path> s = Files.walk(root)) {
      List<Path> graphs =
          s.filter(p -> p.getFileName().toString().equals("graph.bin"))
              .filter(p -> p.getParent().getFileName().toString().startsWith("gen-"))
              .sorted()
              .toList();
      if (graphs.isEmpty()) throw new IOException("no committed graph.bin under " + root);
      return graphs.getLast();
    }
  }

  private static String sha256(Path p) throws Exception {
    return HexFormat.of()
        .formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(p)));
  }

  private static float[][] readFbin(Path p, int limit) throws IOException {
    try (var ch = java.nio.channels.FileChannel.open(p, StandardOpenOption.READ)) {
      ByteBuffer head = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
      ch.read(head, 0);
      int n = Math.min(head.getInt(0), limit);
      int d = head.getInt(4);
      ByteBuffer body = ByteBuffer.allocate(n * d * 4).order(ByteOrder.LITTLE_ENDIAN);
      long pos = 8;
      while (body.hasRemaining()) pos += ch.read(body, pos);
      body.flip();
      float[][] rows = new float[n][d];
      var fb = body.asFloatBuffer();
      for (float[] row : rows) fb.get(row);
      return rows;
    }
  }

  private static void deleteTree(Path root) throws IOException {
    try (Stream<Path> s = Files.walk(root)) {
      for (Path p : s.sorted(Comparator.reverseOrder()).toList()) Files.delete(p);
    }
  }
}
