package com.integrallis.vectors.hnsw;

import com.integrallis.vectors.core.SimilarityFunction;
import io.jhdf.HdfFile;
import java.io.BufferedWriter;
import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Duration;
import java.time.Instant;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.concurrent.Executors;
import java.util.concurrent.locks.ReentrantLock;

/** Shared-host diagnostic: never a shipping performance qualification. */
public final class AppendCostProbe {
  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("input-hdf5 fresh-output-directory");
    Path input = Path.of(args[0]);
    Path output = Path.of(args[1]);
    Files.createDirectory(output);
    long deadline = System.nanoTime() + Duration.ofMinutes(15).toNanos();
    var digest = MessageDigest.getInstance("SHA-256");
    try (var stream = Files.newInputStream(input)) {
      byte[] buffer = new byte[131072];
      int length;
      while ((length = stream.read(buffer)) != -1) digest.update(buffer, 0, length);
    }
    String hash = HexFormat.of().formatHex(digest.digest());
    if (!hash.equals("544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"))
      throw new IllegalStateException("input hash mismatch");
    Files.writeString(output.resolve("runtime.txt"), Instant.now() + "\n" + hash + "\n"
        + System.getProperty("java.runtime.version") + "\n" + System.getProperty("java.vendor")
        + "\n" + System.getProperty("os.name") + " " + System.getProperty("os.version") + " "
        + System.getProperty("os.arch") + "\nprocessors=" + Runtime.getRuntime().availableProcessors()
        + "\n" + ManagementFactory.getRuntimeMXBean().getInputArguments() + "\n");
    float[][] rows;
    try (var hdf = new HdfFile(input)) {
      Object data = hdf.getDatasetByPath("/train").getData(new long[] {0, 0}, new int[] {66560, 100});
      if (data instanceof float[][] matrix) rows = matrix;
      else if (data instanceof float[] flat) {
        rows = new float[66560][];
        for (int i = 0; i < rows.length; i++) rows[i] = Arrays.copyOfRange(flat, i * 100, (i + 1) * 100);
      } else throw new IllegalStateException("unexpected dataset shape");
    }
    try (BufferedWriter out = Files.newBufferedWriter(output.resolve("observations.tsv"));
        var executor = Executors.newFixedThreadPool(4)) {
      out.write("size\tappend\tphase\tcycle\tposition\tarm\tnanos\tunreachable\n");
      for (int size : new int[] {8192, 65536}) {
        var baseVectors = new InMemoryVectors(Arrays.copyOf(rows, size));
        long setupStart = System.nanoTime();
        HnswGraph base = BaselineConcurrentHnswGraphBuilder.create(16, 100, baseVectors,
            SimilarityFunction.COSINE, 7).build(4);
        HnswConnectivity.repair(base, baseVectors, SimilarityFunction.COSINE);
        Files.writeString(output.resolve("setup-" + size + ".txt"), "buildAndRepairNanos="
            + (System.nanoTime() - setupStart) + "\ngraphSha256=" + graphHash(base) + "\n");
        for (int appended : new int[] {1, 32, 1024}) {
          var vectors = new InMemoryVectors(Arrays.copyOf(rows, size + appended));
          var locks = new ReentrantLock[size + appended];
          Arrays.setAll(locks, ignored -> new ReentrantLock());
          for (int cycle = -1; cycle < 3; cycle++) {
            for (int position = 0; position < 4; position++) {
              if (System.nanoTime() > deadline) throw new IllegalStateException("15 minute stop");
              boolean candidate = position == 1 || position == 2;
              HnswGraph graph = copy(base, size + appended);
              var a = BaselineConcurrentHnswGraphBuilder.create(16, 100, vectors, SimilarityFunction.COSINE, 7);
              var b = ConcurrentHnswGraphBuilder.create(16, 100, vectors, SimilarityFunction.COSINE, 7);
              long start = System.nanoTime();
              if (candidate) b.appendInPlace(graph, size, 4, locks, executor);
              else a.appendInPlace(graph, size, 4, locks, executor);
              long elapsed = System.nanoTime() - start;
              var health = HnswGraphDiagnostics.inspect(graph);
              out.write(size + "\t" + appended + "\t" + (cycle < 0 ? "warmup" : "measurement")
                  + "\t" + cycle + "\t" + position + "\t" + (candidate ? "B" : "A")
                  + "\t" + elapsed + "\t" + health.unreachableFromEntry() + "\n");
              out.flush();
              if (candidate && (!health.isHealthy() || health.maxOutDegree() > 32))
                throw new IllegalStateException("candidate graph failure: " + health);
            }
          }
          System.out.println("Completed size=" + size + " append=" + appended);
        }
      }
    }
    Files.writeString(output.resolve("COMPLETE"), Instant.now() + "\nDiagnostic only.\n");
  }

  private static HnswGraph copy(HnswGraph old, int capacity) {
    var graph = new HnswGraph(capacity, old.maxConnections());
    for (int node = 0; node < old.size(); node++) {
      graph.initNode(node, old.nodeLevel(node));
      for (int layer = 0; layer <= old.nodeLevel(node); layer++)
        graph.getNeighbors(node, layer).copyFrom(old.getNeighbors(node, layer));
    }
    graph.setEntryNode(old.entryNode(), old.maxLevel());
    return graph;
  }

  private static String graphHash(HnswGraph graph) throws Exception {
    var digest = MessageDigest.getInstance("SHA-256");
    var bytes = ByteBuffer.allocate(4);
    update(digest, bytes, graph.size()); update(digest, bytes, graph.entryNode());
    update(digest, bytes, graph.maxLevel());
    for (int node = 0; node < graph.size(); node++) {
      update(digest, bytes, graph.nodeLevel(node));
      for (int layer = 0; layer <= graph.nodeLevel(node); layer++) {
        var neighbors = graph.getNeighbors(node, layer);
        update(digest, bytes, neighbors.size());
        for (int i = 0; i < neighbors.size(); i++) {
          update(digest, bytes, neighbors.node(i));
          update(digest, bytes, Float.floatToRawIntBits(neighbors.score(i)));
        }
      }
    }
    return HexFormat.of().formatHex(digest.digest());
  }

  private static void update(MessageDigest digest, ByteBuffer bytes, int value) {
    bytes.clear(); bytes.putInt(value); digest.update(bytes.array());
  }
}
