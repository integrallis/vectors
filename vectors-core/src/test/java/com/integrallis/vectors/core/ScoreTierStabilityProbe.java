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
package com.integrallis.vectors.core;

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/**
 * Fresh-JVM probe used by {@link ScoreTierStabilityTest}: every public score kernel must return the
 * same bits on its first, interpreted call as after C2 has compiled it.
 *
 * <p>The first pass runs before any kernel has been invoked more than a few dozen times, so each
 * reduction executes in the interpreter, where {@code reduceLanes(ADD)} sums lanes sequentially.
 * The warm pass then runs every kernel far past the C2 threshold, and the parent forks this JVM
 * with background compilation off, so the compiled code is installed before the hot pass reads it.
 * A kernel whose reduction order is left to the compiler returns different bits for some inputs.
 */
final class ScoreTierStabilityProbe {
  private static final int[] DIMENSIONS = {7, 16, 33, 65, 100, 128, 384, 768, 960, 961, 1536};
  private static final int PAIRS_PER_DIMENSION = 6;
  private static final int BATCH_ROWS = 7;
  private static final int WARM_CALLS = 24_000;

  private static volatile float sink;

  private ScoreTierStabilityProbe() {}

  /** One input case: a query, a batch of rows, and the same data in native-order segments. */
  private record Case(
      int dim,
      float[] query,
      float[][] rows,
      float[] rowMajor,
      MemorySegment querySegment,
      MemorySegment[] rowSegments,
      MemorySegment packed,
      long[] offsets,
      byte[] byteQuery,
      byte[] byteRow,
      long[] bitsQuery,
      long[] bitsRow) {}

  /** A scorer maps a case to the bit patterns of every score it produced. */
  @FunctionalInterface
  private interface Scorer {
    int[] score(Case c);
  }

  /**
   * Positive control: a raw {@code reduceLanes(ADD)} dot product, which leaves the lane order to
   * the JIT tier. It must come out UNSTABLE. If it is stable, C2 never compiled the probe (for
   * example under {@code -XX:TieredStopAtLevel=1} or {@code -Xint}) and every STABLE line is
   * vacuous.
   */
  static final String CONTROL = "CONTROL raw reduceLanes(ADD) dot";

  public static void main(String[] args) {
    String lane = args.length == 0 ? "deterministic" : args[0];
    checkLane(lane);
    List<Case> cases = cases();
    Map<String, Scorer> scorers = scorers();
    scorers.put(CONTROL, c -> one(rawReduceLanesDot(c.query(), c.rows()[0])));
    System.out.println("lane=" + lane);
    System.out.println(
        "provider="
            + VectorizationProvider.buildToggleSummary(VectorizationProvider.getInstance())
            + " floatLanes="
            + (VectorizationProvider.isPanamaEnabled()
                ? PanamaVectorUtilSupport.FLOAT_SPECIES.length()
                : 1));

    Map<String, List<int[]>> cold = new LinkedHashMap<>();
    for (var scorer : scorers.entrySet()) {
      List<int[]> bits = new ArrayList<>();
      for (Case c : cases) bits.add(scorer.getValue().score(c));
      cold.put(scorer.getKey(), bits);
    }

    for (Scorer scorer : scorers.values()) {
      for (int call = 0; call < WARM_CALLS; call++) {
        sink += scorer.score(cases.get(call % cases.size()))[0];
      }
    }

    List<String> unstable = new ArrayList<>();
    for (var scorer : scorers.entrySet()) {
      int changed = 0;
      int hotDigest = 1;
      String first = null;
      List<int[]> before = cold.get(scorer.getKey());
      for (int index = 0; index < cases.size(); index++) {
        int[] hot = scorer.getValue().score(cases.get(index));
        hotDigest = 31 * hotDigest + Arrays.hashCode(hot);
        if (!Arrays.equals(before.get(index), hot)) {
          changed++;
          if (first == null) {
            first =
                "dim="
                    + cases.get(index).dim()
                    + " cold="
                    + Arrays.toString(before.get(index))
                    + " hot="
                    + Arrays.toString(hot);
          }
        }
      }
      String line =
          scorer.getKey()
              + " changedCases="
              + changed
              + "/"
              + cases.size()
              + " hotDigest="
              + Integer.toHexString(hotDigest)
              + " "
              + nullToEmpty(first);
      System.out.println((changed == 0 ? "STABLE   " : "UNSTABLE ") + line);
      if (scorer.getKey().equals(CONTROL)) {
        if (changed == 0) {
          throw new AssertionError(
              "positive control stayed stable: C2 did not compile the probe, so the stability"
                  + " results prove nothing (JVM arguments: "
                  + java.lang.management.ManagementFactory.getRuntimeMXBean().getInputArguments()
                  + ")");
        }
      } else if (changed != 0) {
        unstable.add(scorer.getKey());
      }
    }
    if (!unstable.isEmpty()) {
      throw new AssertionError("score bits changed between cold and hot calls: " + unstable);
    }
    System.out.println(
        "all "
            + (scorers.size() - 1)
            + " scorers bit-stable across JIT tiers; positive control changed");
  }

  /** The lane label must describe the provider that actually ran. */
  private static void checkLane(String lane) {
    boolean panama = VectorizationProvider.isPanamaEnabled();
    boolean deterministic =
        VectorizationProvider.getInstance() instanceof DeterministicPanamaVectorUtilSupport;
    int bits = panama ? PanamaVectorUtilSupport.FLOAT_SPECIES.vectorBitSize() : 0;
    boolean ok =
        switch (lane) {
          case "deterministic" ->
              deterministic
                  && System.getProperty("vectors.maxBits") == null
                  && System.getProperty("vectors.forceScalar") == null;
          case "deterministic maxBits=128" -> deterministic && bits == 128;
          case "forceScalar" -> !panama && VectorizationProvider.isForcedScalar();
          default -> false;
        };
    if (!ok) {
      throw new AssertionError(
          "lane "
              + lane
              + " ran panama="
              + panama
              + " provider="
              + VectorizationProvider.getInstance().getClass().getSimpleName()
              + " floatBits="
              + bits
              + " with JVM arguments "
              + java.lang.management.ManagementFactory.getRuntimeMXBean().getInputArguments());
    }
  }

  private static float rawReduceLanesDot(float[] a, float[] b) {
    var species = PanamaVectorUtilSupport.FLOAT_SPECIES;
    FloatVector accumulator = FloatVector.zero(species);
    int limit = species.loopBound(a.length);
    for (int i = 0; i < limit; i += species.length()) {
      accumulator =
          FloatVector.fromArray(species, a, i)
              .fma(FloatVector.fromArray(species, b, i), accumulator);
    }
    float sum = accumulator.reduceLanes(VectorOperators.ADD);
    for (int i = limit; i < a.length; i++) sum = Math.fma(a[i], b[i], sum);
    return sum;
  }

  private static String nullToEmpty(String value) {
    return value == null ? "" : value;
  }

  private static Map<String, Scorer> scorers() {
    Map<String, Scorer> scorers = new LinkedHashMap<>();
    scorers.put("dotProduct(float[])", c -> one(VectorUtil.dotProduct(c.query(), c.rows()[0])));
    scorers.put(
        "dotProduct(float[],offset)",
        c -> one(VectorUtil.dotProduct(c.query(), 0, c.rowMajor(), c.dim(), c.dim())));
    scorers.put(
        "squareDistance(float[])", c -> one(VectorUtil.squareDistance(c.query(), c.rows()[0])));
    scorers.put(
        "squareDistance(float[],offset)",
        c -> one(VectorUtil.squareDistance(c.query(), 0, c.rowMajor(), c.dim(), c.dim())));
    scorers.put("cosine(float[])", c -> one(VectorUtil.cosine(c.query(), c.rows()[0])));
    scorers.put("cosineQueryNorm(float[])", c -> one(VectorUtil.cosineQueryNorm(c.query())));
    scorers.put(
        "cosineWithQueryNorm(float[])",
        c ->
            one(
                VectorUtil.cosineWithQueryNorm(
                    c.query(), c.rows()[0], VectorUtil.cosineQueryNorm(c.query()))));
    scorers.put(
        "cosineWithNorms(float[])",
        c ->
            one(
                VectorUtil.cosineWithNorms(
                    c.query(),
                    c.rows()[0],
                    VectorUtil.cosineQueryNorm(c.query()),
                    VectorUtil.cosineQueryNorm(c.rows()[0]))));
    scorers.put(
        "dotProduct(MemorySegment)",
        c -> one(VectorUtil.dotProduct(c.querySegment(), c.rowSegments()[0], c.dim())));
    scorers.put(
        "squareDistance(MemorySegment)",
        c -> one(VectorUtil.squareDistance(c.querySegment(), c.rowSegments()[0], c.dim())));
    scorers.put(
        "cosine(MemorySegment)",
        c -> one(VectorUtil.cosine(c.querySegment(), c.rowSegments()[0], c.dim())));
    scorers.put(
        "cosineWithQueryNorm(MemorySegment)",
        c ->
            one(
                VectorUtil.cosineWithQueryNorm(
                    c.querySegment(),
                    c.rowSegments()[0],
                    c.dim(),
                    VectorUtil.cosineQueryNorm(c.query()))));
    scorers.put("sum(float[])", c -> one(VectorUtil.sum(c.query())));
    scorers.put(
        "batchDotProduct(float[][])",
        c -> batch(out -> VectorUtil.batchDotProduct(c.query(), c.rows(), out, BATCH_ROWS)));
    scorers.put(
        "batchDotProduct(rowMajor)",
        c ->
            batch(
                out ->
                    VectorUtil.batchDotProduct(c.query(), c.rowMajor(), BATCH_ROWS, c.dim(), out)));
    scorers.put(
        "batchDotProduct(MemorySegment[])",
        c ->
            batch(
                out ->
                    VectorUtil.batchDotProduct(
                        c.query(), c.rowSegments(), c.dim(), out, BATCH_ROWS)));
    scorers.put(
        "batchSquaredL2(float[][])",
        c -> batch(out -> VectorUtil.batchSquaredL2(c.query(), c.rows(), out, BATCH_ROWS)));
    scorers.put(
        "batchSquaredL2(MemorySegment[])",
        c ->
            batch(
                out ->
                    VectorUtil.batchSquaredL2(
                        c.query(), c.rowSegments(), c.dim(), out, BATCH_ROWS)));
    scorers.put(
        "batchCosine(float[][])",
        c -> batch(out -> VectorUtil.batchCosine(c.query(), c.rows(), out, BATCH_ROWS)));
    scorers.put(
        "batchCosine(MemorySegment[])",
        c ->
            batch(
                out ->
                    VectorUtil.batchCosine(c.query(), c.rowSegments(), c.dim(), out, BATCH_ROWS)));
    scorers.put(
        "batchCosineQueryNorm(float[])", c -> one(VectorUtil.batchCosineQueryNorm(c.query())));
    scorers.put(
        "batchCosineWithQueryNorm(offsets)",
        c ->
            batch(
                out ->
                    VectorUtil.batchCosineWithQueryNorm(
                        c.query(),
                        c.packed(),
                        c.offsets(),
                        c.dim(),
                        VectorUtil.batchCosineQueryNorm(c.query()),
                        out,
                        BATCH_ROWS)));
    // Integer-accumulated controls. Integer addition is associative (modulo 2^n), so any lane
    // order gives the same sum; these must be stable before and after the fix alike.
    scorers.put(
        "dotProduct(byte[])", c -> new int[] {VectorUtil.dotProduct(c.byteQuery(), c.byteRow())});
    scorers.put(
        "squareDistance(byte[])",
        c -> new int[] {VectorUtil.squareDistance(c.byteQuery(), c.byteRow())});
    scorers.put("cosine(byte[])", c -> one(VectorUtil.cosine(c.byteQuery(), c.byteRow())));
    scorers.put(
        "hammingDistance(long[])",
        c -> new int[] {VectorUtil.hammingDistance(c.bitsQuery(), c.bitsRow())});
    return scorers;
  }

  private static int[] one(float value) {
    return new int[] {Float.floatToRawIntBits(value)};
  }

  private interface BatchCall {
    void fill(float[] out);
  }

  private static int[] batch(BatchCall call) {
    float[] out = new float[BATCH_ROWS];
    call.fill(out);
    int[] bits = new int[BATCH_ROWS];
    for (int row = 0; row < BATCH_ROWS; row++) bits[row] = Float.floatToRawIntBits(out[row]);
    return bits;
  }

  private static List<Case> cases() {
    SplittableRandom random = new SplittableRandom(237);
    List<Case> cases = new ArrayList<>();
    for (int dim : DIMENSIONS) {
      for (int pair = 0; pair < PAIRS_PER_DIMENSION; pair++) {
        float[] query = randomFloats(random, dim);
        float[][] rows = new float[BATCH_ROWS][];
        float[] rowMajor = new float[BATCH_ROWS * dim];
        MemorySegment[] rowSegments = new MemorySegment[BATCH_ROWS];
        // Row-major copy padded by one float per row, so offsets are not simply r * dim.
        float[] padded = new float[BATCH_ROWS * (dim + 1)];
        long[] offsets = new long[BATCH_ROWS];
        for (int row = 0; row < BATCH_ROWS; row++) {
          rows[row] = randomFloats(random, dim);
          System.arraycopy(rows[row], 0, rowMajor, row * dim, dim);
          rowSegments[row] = MemorySegment.ofArray(rows[row]);
          System.arraycopy(rows[row], 0, padded, row * (dim + 1) + 1, dim);
          offsets[row] = (long) (row * (dim + 1) + 1) * Float.BYTES;
        }
        byte[] byteQuery = new byte[dim];
        byte[] byteRow = new byte[dim];
        random.nextBytes(byteQuery);
        random.nextBytes(byteRow);
        long[] bitsQuery = new long[(dim + 63) / 64];
        long[] bitsRow = new long[bitsQuery.length];
        for (int word = 0; word < bitsQuery.length; word++) {
          bitsQuery[word] = random.nextLong();
          bitsRow[word] = random.nextLong();
        }
        cases.add(
            new Case(
                dim,
                query,
                rows,
                rowMajor,
                MemorySegment.ofArray(query.clone()),
                rowSegments,
                MemorySegment.ofArray(padded),
                offsets,
                byteQuery,
                byteRow,
                bitsQuery,
                bitsRow));
      }
    }
    return cases;
  }

  private static float[] randomFloats(SplittableRandom random, int dim) {
    float[] values = new float[dim];
    for (int index = 0; index < dim; index++) values[index] = (float) random.nextDouble(-1, 1);
    return values;
  }
}
