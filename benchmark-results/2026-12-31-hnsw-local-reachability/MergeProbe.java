package com.integrallis.vectors.hnsw;

import com.integrallis.vectors.core.SimilarityFunction;
import io.jhdf.HdfFile;
import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.SplittableRandom;

/** Merge-cost diagnostic (PROTOCOL.md, note after review). Shared-host timing: cannot qualify. */
public final class MergeProbe {
  private static final String FASHION =
      "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07";
  private static final int N = 20_000;

  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("input-hdf5 fresh-output-directory");
    Path input = Path.of(args[0]);
    Path output = Path.of(args[1]);
    Files.createDirectory(output);
    if (!Qualification.sha256(input).equals(FASHION)) throw new IllegalStateException("hash");
    float[][] rows;
    try (var hdf = new HdfFile(input)) {
      Object data = hdf.getDatasetByPath("/train").getData(new long[] {0, 0}, new int[] {N, 784});
      if (data instanceof float[][] m) rows = m;
      else {
        float[] flat = (float[]) data;
        rows = new float[N][];
        for (int i = 0; i < N; i++) rows[i] = Arrays.copyOfRange(flat, i * 784, (i + 1) * 784);
      }
    }
    var metric = SimilarityFunction.EUCLIDEAN;
    HnswGraph old =
        ConcurrentHnswGraphBuilder.create(16, 100, new InMemoryVectors(rows), metric, 7).build(4);
    Files.writeString(output.resolve("setup.txt"), Instant.now() + "\n"
        + System.getProperty("java.runtime.version") + "\n" + HnswGraphDiagnostics.inspect(old)
        + "\ngraphSha256=" + Qualification.graphHash(old) + "\n");
    try (BufferedWriter out = Files.newBufferedWriter(output.resolve("observations.tsv"))) {
      out.write("deletedPercent\tphase\tcycle\tposition\tarm\tnanos\tunreachable\n");
      for (int percent : new int[] {10, 30, 50}) {
        var random = new SplittableRandom(11L);
        int[] oldToNew = new int[N];
        var survivors = new ArrayList<float[]>();
        for (int i = 0; i < N; i++) {
          if (random.nextInt(100) < percent) oldToNew[i] = -1;
          else {
            oldToNew[i] = survivors.size();
            survivors.add(rows[i]);
          }
        }
        float[][] kept = survivors.toArray(float[][]::new);
        for (int cycle = -1; cycle < 3; cycle++) {
          for (int position = 0; position < 4; position++) {
            char arm = "ABBA".charAt(position);
            long start = System.nanoTime();
            HnswGraph merged = arm == 'A'
                ? BaselineHnswGraphMerger.merge(old, kept, oldToNew, metric, 16, 100)
                : HnswGraphMerger.merge(old, kept, oldToNew, metric, 16, 100);
            long elapsed = System.nanoTime() - start;
            out.write(percent + "\t" + (cycle < 0 ? "warmup" : "measurement") + "\t" + cycle + "\t"
                + position + "\t" + arm + "\t" + elapsed + "\t"
                + HnswGraphDiagnostics.inspect(merged).unreachableFromEntry() + "\n");
            out.flush();
          }
        }
        System.out.println("Completed " + percent + "%");
      }
    }
    Files.writeString(output.resolve("COMPLETE"), Instant.now() + "\nDiagnostic only.\n");
  }
}
