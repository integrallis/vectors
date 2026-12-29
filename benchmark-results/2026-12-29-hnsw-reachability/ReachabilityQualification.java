package com.integrallis.vectors.hnsw;

import com.integrallis.vectors.core.SimilarityFunction;
import io.jhdf.HdfFile;
import io.jhdf.api.Dataset;
import java.io.BufferedWriter;
import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.zip.GZIPOutputStream;

/** Paired structural/retrieval qualification; shared-host elapsed time is not a performance result. */
public final class ReachabilityQualification {
  private static final int N = 4096;
  private static final int Q = 64;

  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("dataset-directory fresh-output-directory");
    Path data = Path.of(args[0]);
    Path output = Path.of(args[1]);
    Files.createDirectory(output);
    long deadline = System.nanoTime() + Duration.ofMinutes(30).toNanos();
    List<String> failures = new ArrayList<>();
    try (var observations = Files.newBufferedWriter(output.resolve("observations.tsv"));
        var rankings = Files.newBufferedWriter(output.resolve("rankings.tsv"))) {
      observations.write("dataset\tpath\ttrial\tbeforeUnreachableL0\tbeforeUnreachableAllLayers\tbeforeZeroIndegree\tbridges\tafterUnreachableL0\tbeforeHits\tafterHits\tqueries\tk\taddedEdges\tremovedEdges\tvectorReads\n");
      rankings.write("dataset\tpath\ttrial\tarm\tquery\trank\tid\tscoreBits\n");
      run(data, output, "glove-100-angular", "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4",
          SimilarityFunction.COSINE, deadline, observations, rankings, failures);
      run(data, output, "fashion-mnist-784-euclidean", "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07",
          SimilarityFunction.EUCLIDEAN, deadline, observations, rankings, failures);
    }
    Files.writeString(output.resolve("FAILURES.txt"), String.join("\n", failures));
    if (!failures.isEmpty()) throw new AssertionError("qualification failed: " + failures);
    Files.writeString(output.resolve("SUCCESS"), "All 30 registered paired cells passed.\n");
  }

  private static void run(Path data, Path output, String name, String expectedHash,
      SimilarityFunction metric, long deadline, BufferedWriter observations,
      BufferedWriter rankings, List<String> failures) throws Exception {
    Path input = data.resolve(name + ".hdf5");
    var digest = MessageDigest.getInstance("SHA-256");
    try (var stream = Files.newInputStream(input)) {
      byte[] buffer = new byte[128 * 1024];
      int length;
      while ((length = stream.read(buffer)) != -1) digest.update(buffer, 0, length);
    }
    String hash = HexFormat.of().formatHex(digest.digest());
    if (!hash.equals(expectedHash)) throw new IllegalStateException("input hash mismatch: " + name);
    Files.writeString(output.resolve(name + ".sha256"), hash + "\n");
    float[][] rows;
    float[][] queries;
    try (var hdf = new HdfFile(input)) {
      rows = rows(hdf.getDatasetByPath("/train"), N);
      queries = rows(hdf.getDatasetByPath("/test"), Q);
    }
    var vectors = new InMemoryVectors(rows);
    int[][] truth = truth(rows, queries, metric);
    for (String mode : List.of("build", "append", "in-place")) {
      for (int trial = 0; trial < 5; trial++) {
        if (System.nanoTime() > deadline) throw new IllegalStateException("30 minute stop rule");
        HnswGraph graph = baseline(rows, metric, mode);
        String cell = name + "-" + mode + "-" + trial;
        dump(graph, output.resolve(cell + "-before.bin.gz"));
        var before = HnswGraphDiagnostics.inspect(graph);
        int unreachableAll = HnswGraphDiagnostics.unreachableAcrossLayers(graph);
        int[][] edges = edges(graph);
        int[] incoming = new int[N];
        for (int[] neighbors : edges) for (int node : neighbors) incoming[node]++;
        long zeroIncoming = Arrays.stream(incoming).filter(n -> n == 0).count();
        int beforeHits = search(graph, vectors, metric, queries, truth, name, mode, trial, "before", rankings);
        var counted = new Counted(vectors);
        int bridges = HnswConnectivity.repair(graph, counted, metric);
        var after = HnswGraphDiagnostics.inspect(graph);
        int afterHits = search(graph, vectors, metric, queries, truth, name, mode, trial, "after", rankings);
        int added = 0;
        int removed = 0;
        int[][] nextEdges = edges(graph);
        for (int node = 0; node < N; node++) {
          for (int edge : nextEdges[node]) if (Arrays.binarySearch(edges[node], edge) < 0) added++;
          for (int edge : edges[node]) if (Arrays.binarySearch(nextEdges[node], edge) < 0) removed++;
        }
        observations.write(String.join("\t", name, mode, "" + trial,
            "" + before.unreachableFromEntry(), "" + unreachableAll, "" + zeroIncoming,
            "" + bridges, "" + after.unreachableFromEntry(), "" + beforeHits, "" + afterHits,
            "" + Q, "10", "" + added, "" + removed, "" + counted.reads) + "\n");
        observations.flush();
        rankings.flush();
        dump(graph, output.resolve(cell + "-after.bin.gz"));
        if (!after.isHealthy() || after.maxOutDegree() > 32 || beforeHits - afterHits > Q * 10 * 0.005)
          failures.add(cell + ": " + after + ", hits " + beforeHits + " -> " + afterHits);
        if (counted.reads != bridges * 2 || added != bridges || removed > bridges)
          failures.add(cell + ": unexpected bridge work");
        System.out.println(cell + " unreachable " + before.unreachableFromEntry() + " -> "
            + after.unreachableFromEntry() + ", hits " + beforeHits + " -> " + afterHits);
      }
    }
  }

  private static HnswGraph baseline(float[][] rows, SimilarityFunction metric, String mode) {
    if (mode.equals("build")) return builder(rows, metric).build(4);
    HnswGraph old = builder(Arrays.copyOf(rows, 3072), metric).build(4);
    if (mode.equals("append")) return builder(rows, metric).append(old, 3072, 4, true);
    var grown = new HnswGraph(N, 16);
    for (int node = 0; node < old.size(); node++) {
      grown.initNode(node, old.nodeLevel(node));
      for (int layer = 0; layer <= old.nodeLevel(node); layer++)
        grown.getNeighbors(node, layer).copyFrom(old.getNeighbors(node, layer));
    }
    grown.setEntryNode(old.entryNode(), old.maxLevel());
    return builder(rows, metric).appendInPlace(grown, 3072, 4);
  }

  private static BaselineConcurrentHnswGraphBuilder builder(float[][] rows, SimilarityFunction metric) {
    return BaselineConcurrentHnswGraphBuilder.create(16, 100, new InMemoryVectors(rows), metric, 7);
  }

  private static int[][] truth(float[][] rows, float[][] queries, SimilarityFunction metric) {
    int[][] result = new int[queries.length][];
    for (int q = 0; q < queries.length; q++) {
      float[] scores = new float[rows.length];
      Integer[] ids = new Integer[rows.length];
      for (int i = 0; i < rows.length; i++) { ids[i] = i; scores[i] = metric.compare(queries[q], rows[i]); }
      Arrays.sort(ids, (a, b) -> { int order = Float.compare(scores[b], scores[a]); return order != 0 ? order : Integer.compare(a, b); });
      result[q] = Arrays.stream(ids).limit(10).mapToInt(Integer::intValue).sorted().toArray();
    }
    return result;
  }

  private static int search(HnswGraph graph, RandomAccessVectors vectors, SimilarityFunction metric,
      float[][] queries, int[][] truth, String dataset, String mode, int trial, String arm,
      BufferedWriter output) throws Exception {
    var searcher = new HnswSearcher(graph, vectors, metric);
    int hits = 0;
    for (int q = 0; q < queries.length; q++) {
      var result = searcher.search(queries[q], 10, 100);
      if (result.nodeIds().length != 10) throw new AssertionError("incomplete search result");
      for (int rank = 0; rank < 10; rank++) {
        int id = result.nodeIds()[rank];
        if (Arrays.binarySearch(truth[q], id) >= 0) hits++;
        output.write(String.join("\t", dataset, mode, "" + trial, arm, "" + q, "" + rank,
            "" + id, Integer.toUnsignedString(Float.floatToRawIntBits(result.scores()[rank]))) + "\n");
      }
    }
    return hits;
  }

  private static int[][] edges(HnswGraph graph) {
    int[][] result = new int[graph.size()][];
    for (int node = 0; node < result.length; node++) {
      var neighbors = graph.getNeighbors(node, 0);
      result[node] = new int[neighbors.size()];
      for (int i = 0; i < neighbors.size(); i++) result[node][i] = neighbors.node(i);
      Arrays.sort(result[node]);
    }
    return result;
  }

  private static void dump(HnswGraph graph, Path file) throws Exception {
    try (var output = new DataOutputStream(new GZIPOutputStream(Files.newOutputStream(file)))) {
      output.writeInt(graph.size()); output.writeInt(graph.maxConnections());
      output.writeInt(graph.entryNode()); output.writeInt(graph.maxLevel());
      for (int node = 0; node < graph.size(); node++) {
        output.writeInt(graph.nodeLevel(node));
        for (int layer = 0; layer <= graph.nodeLevel(node); layer++) {
          var neighbors = graph.getNeighbors(node, layer);
          output.writeInt(neighbors.size());
          for (int i = 0; i < neighbors.size(); i++) {
            output.writeInt(neighbors.node(i)); output.writeInt(Float.floatToRawIntBits(neighbors.score(i)));
          }
        }
      }
    }
  }

  private static float[][] rows(Dataset dataset, int count) {
    int dimension = dataset.getDimensions()[1];
    Object data = dataset.getData(new long[] {0, 0}, new int[] {count, dimension});
    if (data instanceof float[][] matrix) return matrix;
    if (data instanceof float[] flat) {
      float[][] result = new float[count][];
      for (int i = 0; i < count; i++) result[i] = Arrays.copyOfRange(flat, i * dimension, (i + 1) * dimension);
      return result;
    }
    throw new IllegalArgumentException("unexpected vector type: " + data.getClass());
  }

  private static final class Counted implements RandomAccessVectors {
    private final RandomAccessVectors delegate;
    private int reads;
    Counted(RandomAccessVectors delegate) { this.delegate = delegate; }
    public int size() { return delegate.size(); }
    public int dimension() { return delegate.dimension(); }
    public float[] getVector(int node) { reads++; return delegate.getVector(node); }
  }
}
