package com.integrallis.vectors.hnsw;

import com.integrallis.vectors.core.SimilarityFunction;
import io.jhdf.HdfFile;
import io.jhdf.api.Dataset;
import java.io.BufferedWriter;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.zip.GZIPOutputStream;

/** #224 local-repair qualification: structure and recall only (PROTOCOL.md). No timing claims. */
public final class Qualification {
  private static final int N = 4096;
  private static final int BASE = 3072;
  private static final int Q = 64;
  private static final int K = 10;
  private static final int M = 16;
  private static final int EF_C = 100;
  private static final int EF_S = 100;

  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("dataset-directory fresh-output-dir");
    Path data = Path.of(args[0]);
    Path output = Path.of(args[1]);
    Files.createDirectory(output);
    long deadline = System.nanoTime() + Duration.ofMinutes(30).toNanos();
    List<String> failures = new ArrayList<>();
    try (var observations = Files.newBufferedWriter(output.resolve("observations.tsv"));
        var rankings =
            new BufferedWriter(
                new OutputStreamWriter(
                    new GZIPOutputStream(Files.newOutputStream(output.resolve("rankings.tsv.gz"))),
                    StandardCharsets.UTF_8))) {
      observations.write(
          String.join(
                  "\t",
                  "dataset",
                  "arm",
                  "path",
                  "trial",
                  "seed",
                  "builder",
                  "unreachableL0",
                  "unreachableAllLayers",
                  "zeroIndegree",
                  "maxOutDegree",
                  "healthy",
                  "treeEdgesAdded",
                  "edgeSymmetricDifference",
                  "hits",
                  "queries",
                  "k",
                  "graphSha256")
              + "\n");
      rankings.write("dataset\tarm\tpath\ttrial\tbuilder\tquery\trank\tid\tscoreBits\n");
      run(data, "glove-100-angular",
          "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4",
          SimilarityFunction.COSINE, deadline, output, observations, rankings, failures);
      run(data, "fashion-mnist-784-euclidean",
          "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07",
          SimilarityFunction.EUCLIDEAN, deadline, output, observations, rankings, failures);
    }
    Files.writeString(output.resolve("FAILURES.txt"), String.join("\n", failures));
    Files.writeString(output.resolve("COMPLETE"), "all arms ran; gates are applied by summarize.py\n");
  }

  private static void run(Path data, String name, String expectedHash, SimilarityFunction metric,
      long deadline, Path output, BufferedWriter observations, BufferedWriter rankings,
      List<String> failures) throws Exception {
    Path input = data.resolve(name + ".hdf5");
    String hash = sha256(input);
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
    for (String arm : List.of("paired", "deterministic", "concurrent")) {
      for (String path : List.of("build", "append", "in-place")) {
        for (int trial = 0; trial < 5; trial++) {
          if (System.nanoTime() > deadline) throw new IllegalStateException("30 minute stop rule");
          long seed = 7 + trial;
          HnswGraph baseline = graph(rows, metric, arm, path, seed, false);
          HnswGraph candidate = graph(rows, metric, arm, path, seed, true);
          int[][] baseEdges = edges(baseline);
          int[][] candEdges = edges(candidate);
          long difference = 0;
          for (int node = 0; node < N; node++) {
            for (int e : candEdges[node]) if (Arrays.binarySearch(baseEdges[node], e) < 0) difference++;
            for (int e : baseEdges[node]) if (Arrays.binarySearch(candEdges[node], e) < 0) difference++;
          }
          for (boolean isCandidate : new boolean[] {false, true}) {
            HnswGraph graph = isCandidate ? candidate : baseline;
            String builder = isCandidate ? "candidate" : "baseline";
            var report = HnswGraphDiagnostics.inspect(graph);
            int[] incoming = new int[N];
            for (int[] list : isCandidate ? candEdges : baseEdges) for (int to : list) incoming[to]++;
            long zero = Arrays.stream(incoming).filter(c -> c == 0).count();
            int hits = search(graph, vectors, metric, queries, truth, name, arm, path, trial,
                builder, rankings);
            long added = isCandidate && graph.reachability() != null
                ? graph.reachability().edgesAdded() : -1;
            observations.write(String.join("\t", name, arm, path, "" + trial, "" + seed, builder,
                "" + report.unreachableFromEntry(),
                "" + HnswGraphDiagnostics.unreachableAcrossLayers(graph), "" + zero,
                "" + report.maxOutDegree(), "" + report.isHealthy(), "" + added,
                arm.equals("concurrent") ? "NA" : "" + difference, "" + hits, "" + Q, "" + K,
                graphHash(graph)) + "\n");
            if (isCandidate && (!report.isFullyReachable() || !report.isHealthy()
                || report.maxOutDegree() > 2 * M)) {
              failures.add(name + "/" + arm + "/" + path + "/" + trial + ": " + report);
            }
          }
          observations.flush();
          System.out.println(name + " " + arm + " " + path + " " + trial + " done");
        }
      }
    }
  }

  private static HnswGraph graph(float[][] rows, SimilarityFunction metric, String arm,
      String path, long seed, boolean candidate) {
    int workers = arm.equals("paired") ? 1 : 4;
    boolean deterministic = arm.equals("deterministic");
    float[][] base = Arrays.copyOf(rows, BASE);
    if (path.equals("build")) return build(rows, metric, seed, candidate, deterministic, workers);
    HnswGraph old = build(base, metric, seed, candidate, deterministic, workers);
    if (path.equals("append")) {
      return candidate
          ? ConcurrentHnswGraphBuilder.create(M, EF_C, new InMemoryVectors(rows), metric, seed)
              .deterministic(deterministic).append(old, BASE, workers, true)
          : BaselineConcurrentHnswGraphBuilder.create(M, EF_C, new InMemoryVectors(rows), metric,
              seed).deterministic(deterministic).append(old, BASE, workers, true);
    }
    // In-place: a tree-less copy, i.e. a graph read back from storage.
    var grown = new HnswGraph(N, M);
    for (int node = 0; node < old.size(); node++) {
      grown.initNode(node, old.nodeLevel(node));
      for (int layer = 0; layer <= old.nodeLevel(node); layer++)
        grown.getNeighbors(node, layer).copyFrom(old.getNeighbors(node, layer));
    }
    grown.setEntryNode(old.entryNode(), old.maxLevel());
    return candidate
        ? ConcurrentHnswGraphBuilder.create(M, EF_C, new InMemoryVectors(rows), metric, seed)
            .deterministic(deterministic).appendInPlace(grown, BASE, workers)
        : BaselineConcurrentHnswGraphBuilder.create(M, EF_C, new InMemoryVectors(rows), metric,
            seed).deterministic(deterministic).appendInPlace(grown, BASE, workers);
  }

  private static HnswGraph build(float[][] rows, SimilarityFunction metric, long seed,
      boolean candidate, boolean deterministic, int workers) {
    var vectors = new InMemoryVectors(rows);
    return candidate
        ? ConcurrentHnswGraphBuilder.create(M, EF_C, vectors, metric, seed)
            .deterministic(deterministic).build(workers)
        : BaselineConcurrentHnswGraphBuilder.create(M, EF_C, vectors, metric, seed)
            .deterministic(deterministic).build(workers);
  }

  private static int[][] truth(float[][] rows, float[][] queries, SimilarityFunction metric) {
    int[][] result = new int[queries.length][];
    for (int q = 0; q < queries.length; q++) {
      float[] scores = new float[rows.length];
      Integer[] ids = new Integer[rows.length];
      for (int i = 0; i < rows.length; i++) {
        ids[i] = i;
        scores[i] = metric.compare(queries[q], rows[i]);
      }
      Arrays.sort(ids, (a, b) -> {
        int order = Float.compare(scores[b], scores[a]);
        return order != 0 ? order : Integer.compare(a, b);
      });
      result[q] = Arrays.stream(ids).limit(K).mapToInt(Integer::intValue).sorted().toArray();
    }
    return result;
  }

  private static int search(HnswGraph graph, RandomAccessVectors vectors, SimilarityFunction metric,
      float[][] queries, int[][] truth, String dataset, String arm, String path, int trial,
      String builder, BufferedWriter out) throws Exception {
    var searcher = new HnswSearcher(graph, vectors, metric);
    int hits = 0;
    for (int q = 0; q < queries.length; q++) {
      var result = searcher.search(queries[q], K, EF_S);
      if (result.nodeIds().length != K) throw new AssertionError("incomplete search result");
      for (int rank = 0; rank < K; rank++) {
        int id = result.nodeIds()[rank];
        if (Arrays.binarySearch(truth[q], id) >= 0) hits++;
        out.write(String.join("\t", dataset, arm, path, "" + trial, builder, "" + q, "" + rank,
            "" + id, Integer.toUnsignedString(Float.floatToRawIntBits(result.scores()[rank])))
            + "\n");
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

  static String graphHash(HnswGraph graph) throws Exception {
    var digest = MessageDigest.getInstance("SHA-256");
    var bytes = java.nio.ByteBuffer.allocate(4);
    java.util.function.IntConsumer put = v -> {
      bytes.clear();
      bytes.putInt(v);
      digest.update(bytes.array());
    };
    put.accept(graph.size());
    put.accept(graph.entryNode());
    put.accept(graph.maxLevel());
    for (int node = 0; node < graph.size(); node++) {
      put.accept(graph.nodeLevel(node));
      for (int layer = 0; layer <= graph.nodeLevel(node); layer++) {
        var neighbors = graph.getNeighbors(node, layer);
        put.accept(neighbors.size());
        for (int i = 0; i < neighbors.size(); i++) {
          put.accept(neighbors.node(i));
          put.accept(Float.floatToRawIntBits(neighbors.score(i)));
        }
      }
    }
    return HexFormat.of().formatHex(digest.digest());
  }

  static String sha256(Path file) throws Exception {
    var digest = MessageDigest.getInstance("SHA-256");
    try (var stream = Files.newInputStream(file)) {
      byte[] buffer = new byte[1 << 17];
      for (int n; (n = stream.read(buffer)) != -1; ) digest.update(buffer, 0, n);
    }
    return HexFormat.of().formatHex(digest.digest());
  }

  private static float[][] rows(Dataset dataset, int count) {
    int dimension = dataset.getDimensions()[1];
    Object data = dataset.getData(new long[] {0, 0}, new int[] {count, dimension});
    if (data instanceof float[][] matrix) return matrix;
    if (data instanceof float[] flat) {
      float[][] result = new float[count][];
      for (int i = 0; i < count; i++)
        result[i] = Arrays.copyOfRange(flat, i * dimension, (i + 1) * dimension);
      return result;
    }
    throw new IllegalArgumentException("unexpected vector type: " + data.getClass());
  }
}
