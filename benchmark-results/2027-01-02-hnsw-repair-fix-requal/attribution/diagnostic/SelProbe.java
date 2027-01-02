package com.integrallis.vectors.hnsw;
import com.integrallis.vectors.core.SimilarityFunction;
import java.util.Random;
public class SelProbe {
  public static void main(String[] a) {
    Random random = new Random(283); int n = 20000, dim = 64, clusters = 16;
    float[][] c = new float[clusters][dim]; for (float[] x : c) for (int d = 0; d < dim; d++) x[d] = random.nextFloat();
    float[][] rows = new float[n][dim]; for (int i = 0; i < n; i++) { float[] cc = c[random.nextInt(clusters)]; for (int d = 0; d < dim; d++) rows[i][d] = cc[d] + 0.01f * (float) random.nextGaussian(); }
    float[][] tied = new float[4096][64]; for (float[] r : tied) java.util.Arrays.fill(r, 0.5f);
    for (String data : new String[] {"clustered", "tied"}) for (String b : new String[] {"seq", "det4"}) {
      float[][] r = data.equals("tied") ? tied : rows; var v = new InMemoryVectors(r);
      NeighborSelector.CALLS.reset();
      HnswGraph g = b.equals("seq") ? HnswGraphBuilder.create(16, 100, v, SimilarityFunction.EUCLIDEAN, 7).build()
          : ConcurrentHnswGraphBuilder.create(16, 100, v, SimilarityFunction.EUCLIDEAN, 7).deterministic(true).build(4);
      System.out.println(data + "\t" + b + "\tselectDiverse calls=" + NeighborSelector.CALLS.sum() + "\tunreachable=" + HnswGraphDiagnostics.inspect(g).unreachableFromEntry());
    }
  }
}
