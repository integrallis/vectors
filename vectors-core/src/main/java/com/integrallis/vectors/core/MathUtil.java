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

/**
 * Mathematical utility methods for vector operations. Provides FMA (fused multiply-add) helpers and
 * common numerical operations used throughout the library.
 */
public final class MathUtil {

  private MathUtil() {}

  /**
   * Converts a dot product and squared norms to raw cosine. Finite zero-norm inputs have similarity
   * zero, including two zero vectors. Nonfinite arithmetic remains visible to the caller; this is
   * not a blanket NaN fallback.
   */
  static float cosineFromNorms(float dot, float norm1, float norm2) {
    if ((norm1 == 0f || norm2 == 0f)
        && Float.isFinite(dot)
        && Float.isFinite(norm1)
        && Float.isFinite(norm2)) {
      return 0f;
    }
    return (float) (dot / Math.sqrt((double) norm1 * (double) norm2));
  }

  /** Keeps byte-kernel integer accumulators exact until the final division. */
  static float cosineFromNorms(int dot, int norm1, int norm2) {
    if (norm1 == 0 || norm2 == 0) return 0f;
    return (float) (dot / Math.sqrt((double) norm1 * (double) norm2));
  }

  /** Threshold for considering a vector as unit-length (squared norm within this of 1.0). */
  private static final float UNIT_VECTOR_EPSILON = 1e-5f;

  /**
   * Returns true if the given squared norm indicates a unit vector. A squared norm is considered
   * unit if {@code |squaredNorm - 1.0| < epsilon}.
   */
  public static boolean isUnitVector(float squaredNorm) {
    return Math.abs(squaredNorm - 1.0f) < UNIT_VECTOR_EPSILON;
  }

  /** Returns the square of a float value. */
  public static float square(float x) {
    return x * x;
  }

  /**
   * Scalar fused multiply-add: returns {@code a * b + c}. Uses {@link Math#fma} when the platform
   * has fast scalar FMA, otherwise falls back to {@code a * b + c}.
   */
  public static float fma(float a, float b, float c) {
    if (PanamaConstants.HAS_FAST_SCALAR_FMA) {
      return Math.fma(a, b, c);
    } else {
      return a * b + c;
    }
  }
}
