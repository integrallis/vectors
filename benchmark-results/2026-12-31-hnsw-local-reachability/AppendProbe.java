package com.integrallis.vectors.hnsw;

import com.integrallis.vectors.core.SimilarityFunction;
import io.jhdf.HdfFile;
import java.io.BufferedWriter;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.Arrays;
import java.util.concurrent.Executors;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Append-cost diagnostic (PROTOCOL.md). On a shared workstation this can only reject; the
 * qualification run belongs on the dedicated host (README, host protocol).
 */
public final class AppendProbe {
  private static final String GLOVE =
      "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4";
  private static final String ORDER = "ABCCBA";

  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("input-hdf5 fresh-output-directory");
    Path input = Path.of(args[0]);
    Path output = Path.of(args[1]);
    Files.createDirectory(output);
    long deadline = System.nanoTime() + Duration.ofMinutes(15).toNanos();
    String hash = Qualification.sha256(input);
    if (!hash.equals(GLOVE)) throw new IllegalStateException("input hash mismatch");
    Files.writeString(output.resolve("runtime.txt"), Instant.now() + "\n" + hash + "\n"
        + System.getProperty("java.runtime.version") + "\n" + System.getProperty("java.vendor")
        + "\n" + System.getProperty("os.name") + " " + System.getProperty("os.version") + " "
        + System.getProperty("os.arch") + "\nprocessors=" + Runtime.getRuntime().availableProcessors()
        + "\n" + ManagementFactory.getRuntimeMXBean().getInputArguments() + "\n");
    int maxRows = 65536 + 1024;
    float[][] rows;
    try (var hdf = new HdfFile(input)) {
      Object data = hdf.getDatasetByPath("/train").getData(new long[] {0, 0}, new int[] {maxRows, 100});
      if (data instanceof float[][] matrix) rows = matrix;
      else if (data instanceof float[] flat) {
        rows = new float[maxRows][];
        for (int i = 0; i < rows.length; i++) rows[i] = Arrays.copyOfRange(flat, i * 100, (i + 1) * 100);
      } else throw new IllegalStateException("unexpected dataset shape");
    }
    var metric = SimilarityFunction.COSINE;
    try (BufferedWriter out = Files.newBufferedWriter(output.resolve("observations.tsv"));
        var executor = Executors.newFixedThreadPool(4)) {
      out.write("size\tappend\tphase\tcycle\tposition\tarm\tnanos\tunreachable\ttreeEdgesAdded\n");
      for (int size : new int[] {8192, 65536}) {
        var baseVectors = new InMemoryVectors(Arrays.copyOf(rows, size));
        long setupStart = System.nanoTime();
        HnswGraph base = ConcurrentHnswGraphBuilder.create(16, 100, baseVectors, metric, 7).build(4);
        var health = HnswGraphDiagnostics.inspect(base);
        if (!health.isFullyReachable() || base.reachability() == null)
          throw new IllegalStateException("base graph unusable: " + health);
        Files.writeString(output.resolve("setup-" + size + ".txt"), "buildNanos="
            + (System.nanoTime() - setupStart) + "\ngraphSha256=" + Qualification.graphHash(base)
            + "\n" + health + "\n");
        for (int appended : new int[] {1, 32, 1024}) {
          var vectors = new InMemoryVectors(Arrays.copyOf(rows, size + appended));
          var locks = new ReentrantLock[size + appended];
          Arrays.setAll(locks, ignored -> new ReentrantLock());
          for (int cycle = -1; cycle < 3; cycle++) {
            for (int position = 0; position < ORDER.length(); position++) {
              if (System.nanoTime() > deadline) throw new IllegalStateException("15 minute stop");
              char arm = ORDER.charAt(position);
              HnswGraph graph = copy(base, size + appended);
              if (arm == 'B') base.reachability().copyFor(graph, size);
              var a = BaselineConcurrentHnswGraphBuilder.create(16, 100, vectors, metric, 7);
              var b = ConcurrentHnswGraphBuilder.create(16, 100, vectors, metric, 7);
              long start = System.nanoTime();
              if (arm == 'A') a.appendInPlace(graph, size, 4, locks, executor);
              else b.appendInPlace(graph, size, 4, locks, executor);
              long elapsed = System.nanoTime() - start;
              var report = HnswGraphDiagnostics.inspect(graph);
              long added = arm == 'A' || graph.reachability() == null
                  ? -1 : graph.reachability().edgesAdded();
              out.write(size + "\t" + appended + "\t" + (cycle < 0 ? "warmup" : "measurement")
                  + "\t" + cycle + "\t" + position + "\t" + arm + "\t" + elapsed + "\t"
                  + report.unreachableFromEntry() + "\t" + added + "\n");
              out.flush();
              if (arm != 'A' && (!report.isFullyReachable() || !report.isHealthy()
                  || report.maxOutDegree() > 32))
                throw new IllegalStateException("candidate graph failure: " + report);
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
}
