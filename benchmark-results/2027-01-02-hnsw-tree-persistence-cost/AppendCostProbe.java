package com.integrallis.vectors.db;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import io.jhdf.HdfFile;
import java.io.BufferedWriter;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.SplittableRandom;
import java.util.stream.Stream;

/**
 * #294 tree-persistence cost probe (PROTOCOL.md). One fresh JVM per fork; the same source is
 * compiled against each arm's classes, so it only uses the public VectorCollection API.
 */
public final class AppendCostProbe {
  static final String GLOVE = "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4";
  static final int M = 16;
  static final int EF = 100;
  static final long SEED = 7;
  static final int THREADS = 4;
  static final int WARMUP = 1;
  static final int MEASURED = 5;
  static final int[] SIZES = {1, 32, 1024};
  static final String TREE_FILE = "graph-tree.bin";

  record Dataset(String name, float[][] rows, SimilarityFunction metric, int base) {}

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
    // -Dcost294.smoke=true divides every size by 16 (harness check only; never reported).
    int div = Boolean.getBoolean("cost294.smoke") ? 16 : 1;
    int base = 65536 / div;
    int extra = 2 * SIZES[SIZES.length - 1];
    List<Dataset> datasets = List.of(
        new Dataset("gaussian-65536", gaussian(base + extra, 64), SimilarityFunction.EUCLIDEAN, base),
        new Dataset("glove-65536", hdf5(data.resolve("glove-100-angular.hdf5"), GLOVE, base + extra,
            100), SimilarityFunction.COSINE, base));
    Path scratch = Files.createTempDirectory("cost294");
    try (BufferedWriter obs = Files.newBufferedWriter(out.resolve("observations.tsv"))) {
      obs.write("dataset\tphase\tb\tkind\tindex\tnanos\ttreeFile\ttreeBytes\n");
      for (Dataset dataset : datasets) {
        Path template = scratch.resolve(dataset.name() + "-template");
        try (VectorCollection c = builder(template, dataset).build()) {
          add(c, dataset.rows(), 0, dataset.base());
        }
        for (int b : SIZES) {
          for (int rep = 0; rep < WARMUP + MEASURED; rep++) {
            String kind = rep < WARMUP ? "warmup" : "measured";
            int index = rep < WARMUP ? rep : rep - WARMUP;
            Path work = scratch.resolve(dataset.name() + "-work");
            deleteTree(work);
            copyTree(template, work);
            long t0 = System.nanoTime();
            VectorCollection c = builder(work, dataset).build();
            long t1 = System.nanoTime();
            add(c, dataset.rows(), dataset.base(), b);
            long t2 = System.nanoTime();
            add(c, dataset.rows(), dataset.base() + b, b);
            long t3 = System.nanoTime();
            c.close();
            Path newest = newestGeneration(work);
            boolean tree = Files.isRegularFile(newest.resolve(TREE_FILE));
            long treeBytes = tree ? Files.size(newest.resolve(TREE_FILE)) : 0;
            String tail = "\t" + tree + "\t" + treeBytes + "\n";
            obs.write(dataset.name() + "\treopen\t" + b + "\t" + kind + "\t" + index + "\t" + (t1 - t0) + tail);
            obs.write(dataset.name() + "\tcopyingAppend\t" + b + "\t" + kind + "\t" + index + "\t" + (t2 - t1) + tail);
            obs.write(dataset.name() + "\tinPlaceAppend\t" + b + "\t" + kind + "\t" + index + "\t" + (t3 - t2) + tail);
            obs.flush();
          }
        }
        deleteTree(template);
        deleteTree(scratch.resolve(dataset.name() + "-work"));
      }
    }
    Files.writeString(out.resolve("COMPLETE"), Instant.now() + "\n");
  }

  static VectorCollectionBuilder builder(Path root, Dataset dataset) {
    return VectorCollection.builder()
        .dimension(dataset.rows()[0].length)
        .metric(dataset.metric())
        .indexType(IndexType.HNSW)
        .hnswM(M)
        .hnswEfConstruction(EF)
        .hnswBuildThreads(THREADS)
        .hnswSeed(SEED)
        .autoCommitThreshold(Integer.MAX_VALUE)
        .storagePath(root);
  }

  static void add(VectorCollection c, float[][] rows, int from, int count) {
    for (int i = from; i < from + count; i++) {
      c.add(Document.of("d" + i, rows[i]));
    }
    c.commit();
  }

  static Path newestGeneration(Path root) throws IOException {
    try (Stream<Path> gens = Files.list(root)) {
      return gens.filter(p -> p.getFileName().toString().startsWith("gen-"))
          .max(Comparator.comparing(p -> p.getFileName().toString()))
          .orElseThrow();
    }
  }

  static void copyTree(Path from, Path to) throws IOException {
    try (Stream<Path> walk = Files.walk(from)) {
      for (Path p : (Iterable<Path>) walk::iterator) {
        Path target = to.resolve(from.relativize(p).toString());
        if (Files.isDirectory(p)) Files.createDirectories(target);
        else Files.copy(p, target);
      }
    }
  }

  static void deleteTree(Path dir) throws IOException {
    if (!Files.exists(dir)) return;
    try (Stream<Path> walk = Files.walk(dir)) {
      for (Path p : walk.sorted(Comparator.reverseOrder()).toList()) Files.delete(p);
    }
  }

  static float[][] gaussian(int n, int dim) {
    var random = new SplittableRandom(294);
    float[][] rows = new float[n][dim];
    for (float[] row : rows) for (int d = 0; d < dim; d++) row[d] = (float) random.nextGaussian();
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
}
