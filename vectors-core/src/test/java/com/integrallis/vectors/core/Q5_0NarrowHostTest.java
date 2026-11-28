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

import static org.junit.jupiter.api.Assertions.*;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.SplittableRandom;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Q5_0 by Q8_0 kernels on a host whose vectors are 128 bits wide (ARM NEON, Apple Silicon).
 *
 * <p>The wide kernels accumulate in {@code IntVector.SPECIES_256}. A 128-bit host cannot intrinsify
 * that species, so every vector operation ran through the Vector API's Java fallback: about 4.7 MB
 * allocated per 64x896 GEMV call and 16-19x slower than integer block sums on Neoverse-N2. The
 * probe runs in a child JVM with {@code -XX:MaxVectorSize=16}, which reproduces that host on any
 * machine. It asserts that warmed calls allocate nothing per call and that the results are
 * bit-identical to the scalar reference.
 */
@Tag("unit")
class Q5_0NarrowHostTest {

  @Test
  void q5_0KernelsOnA128BitHostMatchTheScalarReferenceWithoutAllocating() throws Exception {
    Path log = Files.createTempFile("q5_0-narrow-", ".txt");
    String classpath =
        Path.of(
                PanamaVectorUtilSupport.class
                    .getProtectionDomain()
                    .getCodeSource()
                    .getLocation()
                    .toURI())
            + java.io.File.pathSeparator
            + Path.of(
                Q5_0NarrowHostTest.class
                    .getProtectionDomain()
                    .getCodeSource()
                    .getLocation()
                    .toURI());
    Process process =
        new ProcessBuilder(
                Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                "--add-modules=jdk.incubator.vector",
                "-XX:MaxVectorSize=16",
                "-Xbatch",
                "-XX:-TieredCompilation",
                "-cp",
                classpath,
                Probe.class.getName())
            .redirectErrorStream(true)
            .redirectOutput(log.toFile())
            .start();
    try {
      assertTrue(process.waitFor(300, TimeUnit.SECONDS), "Q5_0 narrow-host probe timed out");
      String output = Files.readString(log);
      System.out.print(output);
      assertEquals(0, process.exitValue(), output);
    } finally {
      process.destroyForcibly();
      Files.deleteIfExists(log);
    }
  }

  /** Runs in the child JVM; exits non-zero with a message on any failure. */
  public static final class Probe {
    private static final int ROWS = 64;
    private static final int COLS = 896;
    private static final int BATCH = 4;
    private static final int WARMUP = 2_000;
    private static final int MEASURED = 200;
    // The defect allocated about 4.7 MB per GEMV call; one fixed allocation for the parallel
    // dispatch is allowed, a per-element or per-vector-operation one is not.
    private static final long MAX_BYTES_PER_CALL = 4_096;

    public static void main(String[] args) {
      if (PanamaVectorUtilSupport.VECTOR_BITSIZE != 128) {
        fail(
            "expected a 128-bit host under -XX:MaxVectorSize=16, got "
                + PanamaVectorUtilSupport.VECTOR_BITSIZE);
      }
      SplittableRandom random = new SplittableRandom(0x5_0L);
      try (Arena arena = Arena.ofConfined()) {
        int blocks = COLS / VectorUtilSupport.GGUF_Q_BLOCK_SIZE;
        MemorySegment weight =
            arena.allocate((long) ROWS * blocks * VectorUtilSupport.GGUF_Q5_0_BLOCK_BYTES);
        for (long offset = 0; offset < weight.byteSize(); offset++) {
          weight.set(ValueLayout.JAVA_BYTE, offset, (byte) random.nextInt(256));
        }
        // Keep every block scale a small finite float16 so sums are well defined.
        for (int block = 0; block < ROWS * blocks; block++) {
          long offset = (long) block * VectorUtilSupport.GGUF_Q5_0_BLOCK_BYTES;
          short scale = Float.floatToFloat16((float) (random.nextDouble(0.001, 0.05)));
          weight.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, scale);
        }
        float[] queries = new float[BATCH * COLS];
        for (int index = 0; index < queries.length; index++) {
          queries[index] = (float) random.nextGaussian();
        }

        VectorUtilSupport scalar = new ScalarVectorUtilSupport();
        float[] expectedGemv = new float[ROWS];
        float[] expectedBatch = new float[BATCH * ROWS];
        scalar.ggufQ5_0Q8_0MatVecDot(
            queries, weight, ROWS, COLS, expectedGemv, new byte[COLS], new float[blocks]);
        scalar.ggufQ5_0Q8_0BatchedMatmul(
            queries,
            weight,
            BATCH,
            ROWS,
            COLS,
            expectedBatch,
            new byte[BATCH * COLS],
            new float[BATCH * blocks]);

        float[] gemv = new float[ROWS];
        float[] batch = new float[BATCH * ROWS];
        byte[] quants = new byte[BATCH * COLS];
        float[] scales = new float[BATCH * blocks];
        // Constructed directly: the child classpath carries no service file, and the subject is
        // the Panama kernel itself, not provider discovery.
        VectorUtilSupport panama = new PanamaVectorUtilSupport();
        Runnable gemvCall =
            () -> panama.ggufQ5_0Q8_0MatVecDot(queries, weight, ROWS, COLS, gemv, quants, scales);
        Runnable batchCall =
            () ->
                panama.ggufQ5_0Q8_0BatchedMatmul(
                    queries, weight, BATCH, ROWS, COLS, batch, quants, scales);

        check("GEMV", gemvCall, gemv, expectedGemv);
        check("batch" + BATCH, batchCall, batch, expectedBatch);
      }
      System.out.println("Q5_0 narrow-host probe passed");
    }

    private static void check(String name, Runnable call, float[] actual, float[] expected) {
      for (int iteration = 0; iteration < WARMUP; iteration++) call.run();
      var threads = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
      long before = threads.getTotalThreadAllocatedBytes();
      for (int iteration = 0; iteration < MEASURED; iteration++) call.run();
      long perCall = (threads.getTotalThreadAllocatedBytes() - before) / MEASURED;
      for (int index = 0; index < expected.length; index++) {
        if (Float.floatToRawIntBits(actual[index]) != Float.floatToRawIntBits(expected[index])) {
          fail(
              name
                  + " output "
                  + index
                  + " differs from the scalar reference: "
                  + actual[index]
                  + " != "
                  + expected[index]);
        }
      }
      System.out.println(name + ": " + perCall + " bytes allocated per warmed call");
      if (perCall > MAX_BYTES_PER_CALL) {
        fail(
            name
                + " allocates "
                + perCall
                + " bytes per warmed call on a 128-bit host (limit "
                + MAX_BYTES_PER_CALL
                + ")");
      }
    }

    private static void fail(String message) {
      System.out.println("FAIL: " + message);
      System.exit(1);
    }
  }
}
