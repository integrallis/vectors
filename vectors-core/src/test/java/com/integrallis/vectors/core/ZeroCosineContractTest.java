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

import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("unit")
class ZeroCosineContractTest {
  @Test
  void everyProviderAndScoringShapePreservesFiniteZeroVectors() {
    for (VectorUtilSupport provider :
        new VectorUtilSupport[] {new ScalarVectorUtilSupport(), new PanamaVectorUtilSupport()}) {
      for (int dim : new int[] {1, 4, 15, 16, 17, 64, 65, 960}) {
        float[] zero = new float[dim], unit = new float[dim];
        Arrays.fill(unit, 1f);
        for (float[][] pair : new float[][][] {{zero, unit}, {unit, zero}, {zero, zero}}) {
          float[] a = pair[0], b = pair[1];
          var as = MemorySegment.ofArray(a);
          var bs = MemorySegment.ofArray(b);
          assertEquals(0f, provider.cosine(a, b));
          assertEquals(0f, provider.cosine(as, bs, dim));
          float norm = provider.cosineQueryNorm(a);
          assertEquals(0f, provider.cosineWithQueryNorm(a, b, norm));
          assertEquals(0f, provider.cosineWithQueryNorm(as, bs, dim, norm));
          assertEquals(0f, provider.cosineWithNorms(a, b, norm, provider.cosineQueryNorm(b)));
          float[][] rows = {b, b, b, b, b};
          MemorySegment[] segments = {bs, bs, bs, bs, bs};
          float[] out = new float[5];
          provider.batchCosine(a, rows, out, 5);
          assertArrayEquals(new float[5], out);
          provider.batchCosine(a, segments, dim, out, 5);
          assertArrayEquals(new float[5], out);
          provider.batchCosineWithQueryNorm(
              a, bs, new long[5], dim, provider.batchCosineQueryNorm(a), out, 5);
          assertArrayEquals(new float[5], out);
          assertEquals(.5f, SimilarityFunction.COSINE.compare(a, b));
          assertEquals(.5f, SimilarityFunction.COSINE.compare(as, bs, dim));
        }
        byte[] bz = new byte[dim], bu = new byte[dim];
        Arrays.fill(bu, (byte) 1);
        assertEquals(0f, provider.cosine(bz, bu));
        assertEquals(0f, provider.cosine(bu, bz));
        assertEquals(0f, provider.cosine(bz, bz));
      }
    }
  }

  @Test
  void nonzeroByteArithmeticKeepsIntegerPrecisionBeforeFinalFloatRounding() {
    var random = new java.util.Random(269);
    for (int trial = 0; trial < 100; trial++) {
      byte[] a = new byte[4097], b = new byte[4097];
      random.nextBytes(a);
      random.nextBytes(b);
      int dot = 0, na = 0, nb = 0;
      for (int i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
      }
      float expected = (float) (dot / Math.sqrt((double) na * (double) nb));
      assertEquals(expected, new ScalarVectorUtilSupport().cosine(a, b));
      assertEquals(expected, new PanamaVectorUtilSupport().cosine(a, b));
    }
  }

  @Test
  void zeroConventionDoesNotHideNonFiniteInput() {
    for (VectorUtilSupport provider :
        new VectorUtilSupport[] {new ScalarVectorUtilSupport(), new PanamaVectorUtilSupport()}) {
      for (int dim : new int[] {4, 65, 960}) {
        for (float bad :
            new float[] {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}) {
          float[] invalid = new float[dim], zero = new float[dim];
          invalid[dim - 1] = bad;
          assertTrue(Float.isNaN(provider.cosine(zero, invalid)));
          assertTrue(Float.isNaN(provider.cosine(invalid, zero)));
          assertTrue(
              Float.isNaN(
                  provider.cosine(
                      MemorySegment.ofArray(zero), MemorySegment.ofArray(invalid), dim)));
          float[] out = new float[5];
          provider.batchCosine(
              zero, new float[][] {invalid, invalid, invalid, invalid, invalid}, out, 5);
          for (float score : out) assertTrue(Float.isNaN(score));
          var invalidSegment = MemorySegment.ofArray(invalid);
          provider.batchCosine(
              zero,
              new MemorySegment[] {
                invalidSegment, invalidSegment, invalidSegment, invalidSegment, invalidSegment
              },
              dim,
              out,
              5);
          for (float score : out) assertTrue(Float.isNaN(score));
          provider.batchCosineWithQueryNorm(
              zero, invalidSegment, new long[5], dim, provider.batchCosineQueryNorm(zero), out, 5);
          for (float score : out) assertTrue(Float.isNaN(score));
          assertTrue(
              Float.isNaN(
                  provider.cosineWithQueryNorm(zero, invalid, provider.cosineQueryNorm(zero))));
          assertTrue(
              Float.isNaN(
                  provider.cosineWithNorms(
                      zero,
                      invalid,
                      provider.cosineQueryNorm(zero),
                      provider.cosineQueryNorm(invalid))));
        }
      }
    }
  }
}
