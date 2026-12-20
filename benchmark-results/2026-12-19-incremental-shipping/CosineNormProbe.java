import com.integrallis.vectors.core.VectorUtil;
import io.jhdf.HdfFile;
import java.nio.file.Path;
import java.util.LinkedHashMap;

/** Diagnostic only: repeat the unchanged query norm without any collection or transport. */
public class CosineNormProbe {
  public static void main(String[] args) {
    try (var file = new HdfFile(Path.of(args[0]))) {
      var dataset = file.getDatasetByPath("/test");
      Object raw = dataset.getData(new long[] {17, 0}, new int[] {1, 100});
      float[] query = raw instanceof float[][] matrix ? matrix[0] : (float[]) raw;
      var counts = new LinkedHashMap<Integer, Integer>();
      for (int i = 0; i < 50_000; i++) {
        int bits = Float.floatToIntBits(VectorUtil.cosineQueryNorm(query));
        counts.merge(bits, 1, Integer::sum);
      }
      System.out.println("QUERY_NORM_BITS " + counts);
      Object stored = file.getDatasetByPath("/train").getData(new long[] {3899, 0}, new int[] {1, 100});
      float[] row = stored instanceof float[][] matrix ? matrix[0] : (float[]) stored;
      var scores = new LinkedHashMap<Integer, Integer>();
      try (var arena = java.lang.foreign.Arena.ofConfined()) {
        var a = arena.allocateFrom(java.lang.foreign.ValueLayout.JAVA_FLOAT, query);
        var b = arena.allocateFrom(java.lang.foreign.ValueLayout.JAVA_FLOAT, row);
        float norm = VectorUtil.cosineQueryNorm(query);
        for (int i = 0; i < 50_000; i++) {
          float score = (1f + VectorUtil.cosineWithQueryNorm(a, b, 100, norm)) / 2f;
          scores.merge(Float.floatToIntBits(score), 1, Integer::sum);
        }
      }
      System.out.println("UNCHANGED_PAIR_SCORE_BITS " + scores);
    }
  }
}
