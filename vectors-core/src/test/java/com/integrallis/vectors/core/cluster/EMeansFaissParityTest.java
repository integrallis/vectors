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
package com.integrallis.vectors.core.cluster;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.Properties;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Parity of {@link EMeans} with the pinned FAISS reference ({@code contrib/e_means} at the revision
 * in {@code META-INF/NOTICE}).
 *
 * <p>The expected values come from {@code tools/emeans-parity/emeans_oracle.py}, which runs the
 * reference and writes one properties file per fixture with its provenance. The two implementations
 * draw from different RNG streams (NumPy {@code RandomState} versus {@code java.util.Random}), so
 * centroids are not expected to match. What must match is:
 *
 * <ul>
 *   <li>the resolved recipe, exactly: batch law, batch size, alpha0, rows and updates per epoch,
 *       total updates and the revival constants;
 *   <li>the final MSE of the closing centroids, within the tolerance below.
 * </ul>
 *
 * <p>The fixture matrix is regenerated here from the same integer-only SplitMix64 stream the tool
 * uses, and its SHA-256 is checked against the tool's before anything is trained, so both sides
 * cluster bit-identical data.
 */
class EMeansFaissParityTest {

  // Generator constants shared with tools/emeans-parity/emeans_oracle.py.
  private static final long DATA_SEED = 0x5EED_E3EA_0000_0191L;
  private static final int COMPONENTS = 64;
  private static final double SIGMA = 0.15;
  private static final long GOLDEN = 0x9E3779B97F4A7C15L;

  /**
   * Largest accepted relative gap between the Java and FAISS mean MSE over the same five seeds,
   * fixed before the first Java measurement. Measured at introduction (default lanes,
   * -Dvectors.maxBits=128 and -Dvectors.forceScalar=true agree to four digits): +0.01% on
   * mixture-20k-256-64, -4.60% on mixture-20k-100-8 and -1.89% on mixture-20k-16-32. The 8-D
   * fixture's gap is inside the reference's own seed range there (0.0600 to 0.0921 across five
   * seeds), so it measures seed variance more than the port.
   */
  private static final double MSE_TOLERANCE = 0.05;

  @ParameterizedTest
  @ValueSource(strings = {"mixture-20k-256-64", "mixture-20k-100-8", "mixture-20k-16-32"})
  void matchesThePinnedFaissReference(String fixture) throws Exception {
    Properties oracle = load(fixture);
    int n = intOf(oracle, "fixture.n");
    int k = intOf(oracle, "fixture.k");
    int d = intOf(oracle, "fixture.d");
    float nepochs = Float.parseFloat(oracle.getProperty("fixture.nepochs"));
    assertThat(Long.parseLong(oracle.getProperty("fixture.dataSeed"))).isEqualTo(DATA_SEED);
    assertThat(intOf(oracle, "fixture.components")).isEqualTo(COMPONENTS);
    assertThat(Double.parseDouble(oracle.getProperty("fixture.sigma"))).isEqualTo(SIGMA);

    float[][] data = fixture(n, d);
    assertThat(sha256(data)).as("fixture bytes").isEqualTo(oracle.getProperty("fixture.sha256"));

    // -- Recipe: exact --
    EMeans.Recipe recipe = EMeans.resolveRecipe(n, k, nepochs, d);
    assertThat(recipe.batchLaw()).isEqualTo(oracle.getProperty("recipe.batchLaw"));
    assertThat(recipe.batchSize()).isEqualTo(intOf(oracle, "recipe.batchSize"));
    // FAISS keeps alpha0 as a double; the port stores it as a float, so equality is at float
    // precision: the port's value must be the double rounded to the nearest float.
    assertThat(recipe.alpha0())
        .isEqualTo((float) Double.parseDouble(oracle.getProperty("recipe.alpha0")));
    assertThat(recipe.epochRows()).isEqualTo(intsOf(oracle, "recipe.epochRows"));
    assertThat(recipe.epochSteps()).isEqualTo(intsOf(oracle, "recipe.epochSteps"));
    assertThat(recipe.totalSteps()).isEqualTo(intOf(oracle, "recipe.totalSteps"));
    assertThat(recipe.unusedThreshold())
        .isEqualTo((float) Double.parseDouble(oracle.getProperty("recipe.unusedThreshold")));
    assertThat(EMeans.Recipe.ALPHA_MIN_FACTOR)
        .isEqualTo(Double.parseDouble(oracle.getProperty("recipe.alphaMinFactor")));
    assertThat(EMeans.Recipe.CHECK_UNUSED_EVERY)
        .isEqualTo(intOf(oracle, "recipe.checkUnusedEvery"));
    assertThat(EMeans.Recipe.SPLIT_EPSILON)
        .isEqualTo((float) Double.parseDouble(oracle.getProperty("recipe.splitEpsilon")));
    assertThat(EMeans.Recipe.INIT_USAGE)
        .isEqualTo((float) Double.parseDouble(oracle.getProperty("recipe.initUsage")));

    // -- Loss: same seeds, different streams, bounded gap --
    long[] seeds =
        Arrays.stream(oracle.getProperty("seeds").split(",")).mapToLong(Long::parseLong).toArray();
    double[] mse = new double[seeds.length];
    for (int i = 0; i < seeds.length; i++) {
      mse[i] = mse(data, EMeans.train(data, k, nepochs, seeds[i]));
    }
    double javaMean = Arrays.stream(mse).average().orElseThrow();
    double faissMean = Double.parseDouble(oracle.getProperty("mse.mean"));
    double gap = (javaMean - faissMean) / faissMean;
    System.out.printf(
        "EMeans parity %s: java mse mean=%.6g [%.6g, %.6g], faiss mean=%.6g [%s, %s],"
            + " relative gap=%+.4f%n",
        fixture,
        javaMean,
        Arrays.stream(mse).min().orElseThrow(),
        Arrays.stream(mse).max().orElseThrow(),
        faissMean,
        oracle.getProperty("mse.min"),
        oracle.getProperty("mse.max"),
        gap);
    assertThat(Math.abs(gap))
        .as("relative MSE gap to FAISS on %s (java %.6g, faiss %.6g)", fixture, javaMean, faissMean)
        .isLessThanOrEqualTo(MSE_TOLERANCE);
  }

  // -------------------------------------------------------------------------

  private static long splitmix64(long index) {
    long z = DATA_SEED + (index + 1) * GOLDEN;
    z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
    z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
    return z ^ (z >>> 31);
  }

  private static double uniform(long index) {
    return (splitmix64(index) >>> 11) * 0x1.0p-53;
  }

  /** Mirrors {@code fixture()} in emeans_oracle.py operation for operation. */
  static float[][] fixture(int n, int d) {
    double[][] centres = new double[COMPONENTS][d];
    for (int c = 0; c < COMPONENTS; c++) {
      for (int j = 0; j < d; j++) {
        centres[c][j] = 2.0 * uniform((long) c * d + j) - 1.0;
      }
    }
    long stride = 1 + 4L * d;
    float[][] out = new float[n][d];
    for (int i = 0; i < n; i++) {
      long base = (long) COMPONENTS * d + i * stride;
      int component = (int) Long.remainderUnsigned(splitmix64(base), COMPONENTS);
      for (int j = 0; j < d; j++) {
        long u = base + 1 + 4L * j;
        double noise = (((uniform(u) + uniform(u + 1)) + uniform(u + 2)) + uniform(u + 3)) - 2.0;
        out[i][j] = (float) (centres[component][j] + SIGMA * noise);
      }
    }
    return out;
  }

  private static double mse(float[][] data, float[][] centroids) {
    double total = 0;
    for (float[] row : data) {
      double best = Double.MAX_VALUE;
      for (float[] centroid : centroids) {
        double dist = 0;
        for (int j = 0; j < row.length; j++) {
          double diff = (double) row[j] - centroid[j];
          dist += diff * diff;
        }
        best = Math.min(best, dist);
      }
      total += best;
    }
    return total / data.length;
  }

  private static String sha256(float[][] data) throws NoSuchAlgorithmException {
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    ByteBuffer row = ByteBuffer.allocate(data[0].length * Float.BYTES);
    row.order(ByteOrder.LITTLE_ENDIAN);
    for (float[] values : data) {
      row.clear();
      row.asFloatBuffer().put(values);
      digest.update(row.array());
    }
    return HexFormat.of().formatHex(digest.digest());
  }

  private static Properties load(String fixture) throws IOException {
    String name = "emeans-faiss-" + fixture + ".properties";
    try (InputStream in = EMeansFaissParityTest.class.getResourceAsStream(name)) {
      assertThat(in).as("oracle resource %s", name).isNotNull();
      Properties properties = new Properties();
      properties.load(in);
      return properties;
    }
  }

  private static int intOf(Properties p, String key) {
    return Integer.parseInt(p.getProperty(key));
  }

  private static int[] intsOf(Properties p, String key) {
    return Arrays.stream(p.getProperty(key).split(",")).mapToInt(Integer::parseInt).toArray();
  }
}
