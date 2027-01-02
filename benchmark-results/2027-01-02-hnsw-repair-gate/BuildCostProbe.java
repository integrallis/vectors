package com.integrallis.vectors.hnsw;

import com.integrallis.vectors.core.SimilarityFunction;
import io.jhdf.HdfFile;
import java.io.BufferedWriter;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.SplittableRandom;

/**
 * #282 build- and merge-cost probe (PROTOCOL.md). One fresh JVM per fork; the same source is
 * compiled against each arm's classes, so it only uses API common to both.
 */
public final class BuildCostProbe {
  static final String GLOVE = "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4";
  static final String FASHION = "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07";
  static final int M = 16;
  static final int EF = 100;
  static final long SEED = 7;
  static final int THREADS = 4;
  static final int WARMUP = 1;
  static final int MEASURED = 3;
  static final String[] BUILDERS = {"sequential", "lockBased", "deterministic", "merge"};

  record Dataset(String name, float[][] rows, SimilarityFunction metric) {}

  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("data-directory fresh-output-directory");
    Path data = Path.of(args[0]);
    Path out = Path.of(args[1]);
    Files.createDirectory(out);
    Files.writeString(out.resolve("runtime.txt"), Instant.now() + "\n"
        + System.getProperty("java.runtime.version") + "\n" + System.getProperty("os.name") + " "
        + System.getProperty("os.version") + " " + System.getProperty("os.arch") + "\nprocessors="
        + Runtime.getRuntime().availableProcessors() + "\n"
        + ManagementFactory.getRuntimeMXBean().getInputArguments() + "\n");
    // -Dcost282.smoke=true divides every size by 20 (harness check only; never reported).
    int div = Boolean.getBoolean("cost282.smoke") ? 20 : 1;
    List<Dataset> datasets = List.of(
        new Dataset("tied-4096", tied(4096 / div, 64), SimilarityFunction.EUCLIDEAN),
        new Dataset("clustered-20000", clustered(20000 / div, 64, 16), SimilarityFunction.EUCLIDEAN),
        new Dataset("fashion-20000", hdf5(data.resolve("fashion-mnist-784-euclidean.hdf5"),
            FASHION, 20000 / div, 784), SimilarityFunction.EUCLIDEAN),
        new Dataset("glove-60000", hdf5(data.resolve("glove-100-angular.hdf5"), GLOVE,
            60000 / div, 100), SimilarityFunction.COSINE));
    try (BufferedWriter obs = Files.newBufferedWriter(out.resolve("observations.tsv"))) {
      obs.write("dataset\tbuilder\tphase\tindex\tnanos\tunreachable\tgraphSha256\n");
      for (Dataset dataset : datasets) {
        var vectors = new InMemoryVectors(dataset.rows());
        // The merge input: a lock-based graph of the same rows, 30% of them deleted (seeded).
        HnswGraph old = ConcurrentHnswGraphBuilder.create(M, EF, vectors, dataset.metric(), SEED)
            .build(THREADS);
        var random = new SplittableRandom(282);
        int[] oldToNew = new int[dataset.rows().length];
        var kept = new ArrayList<float[]>();
        for (int i = 0; i < oldToNew.length; i++) {
          if (random.nextInt(100) < 30) oldToNew[i] = -1;
          else {
            oldToNew[i] = kept.size();
            kept.add(dataset.rows()[i]);
          }
        }
        float[][] survivors = kept.toArray(float[][]::new);
        for (String builder : BUILDERS) {
          for (int i = 0; i < WARMUP + MEASURED; i++) {
            long start = System.nanoTime();
            HnswGraph graph = switch (builder) {
              case "sequential" ->
                  HnswGraphBuilder.create(M, EF, vectors, dataset.metric(), SEED).build();
              case "lockBased" ->
                  ConcurrentHnswGraphBuilder.create(M, EF, vectors, dataset.metric(), SEED)
                      .build(THREADS);
              case "deterministic" ->
                  ConcurrentHnswGraphBuilder.create(M, EF, vectors, dataset.metric(), SEED)
                      .deterministic(true).build(THREADS);
              case "merge" ->
                  HnswGraphMerger.merge(old, survivors, oldToNew, dataset.metric(), M, EF);
              default -> throw new IllegalStateException(builder);
            };
            long nanos = System.nanoTime() - start;
            int unreachable = HnswGraphDiagnostics.inspect(graph).unreachableFromEntry();
            obs.write(dataset.name() + "\t" + builder + "\t" + (i < WARMUP ? "warmup" : "measured")
                + "\t" + i + "\t" + nanos + "\t" + unreachable + "\t"
                + (builder.equals("lockBased") ? "-" : graphHash(graph)) + "\n");
            obs.flush();
          }
        }
        System.out.println("completed " + dataset.name());
      }
    }
    Files.writeString(out.resolve("COMPLETE"), Instant.now() + "\n");
  }

  static float[][] tied(int n, int dim) {
    var random = new SplittableRandom(282);
    float[] row = new float[dim];
    for (int d = 0; d < dim; d++) row[d] = (float) random.nextDouble(-1, 1);
    float[][] rows = new float[n][];
    for (int i = 0; i < n; i++) rows[i] = row.clone();
    return rows;
  }

  static float[][] clustered(int n, int dim, int clusters) {
    var random = new SplittableRandom(283);
    float[][] centers = new float[clusters][dim];
    for (float[] c : centers) for (int d = 0; d < dim; d++) c[d] = (float) random.nextDouble(-1, 1);
    float[][] rows = new float[n][dim];
    for (int i = 0; i < n; i++) {
      float[] c = centers[random.nextInt(clusters)];
      for (int d = 0; d < dim; d++) rows[i][d] = c[d] + (float) (random.nextGaussian() * 0.01);
    }
    return rows;
  }

  static float[][] hdf5(Path file, String sha, int n, int dim) throws Exception {
    if (!sha256(file).equals(sha)) throw new IllegalStateException("hash mismatch: " + file);
    try (var hdf = new HdfFile(file)) {
      Object raw = hdf.getDatasetByPath("/train").getData(new long[] {0, 0}, new int[] {n, dim});
      if (raw instanceof float[][] m) return m;
      float[] flat = (float[]) raw;
      float[][] rows = new float[n][];
      for (int i = 0; i < n; i++) rows[i] = Arrays.copyOfRange(flat, i * dim, (i + 1) * dim);
      return rows;
    }
  }

  static String sha256(Path file) throws Exception {
    var digest = MessageDigest.getInstance("SHA-256");
    try (var in = Files.newInputStream(file)) {
      byte[] buffer = new byte[1 << 20];
      for (int read; (read = in.read(buffer)) > 0; ) digest.update(buffer, 0, read);
    }
    return HexFormat.of().formatHex(digest.digest());
  }

  /** Structure hash (same as the #224 record's Qualification.graphHash). */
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
}
