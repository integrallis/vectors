/*
 * Copyright 2025-2026 Integrallis Software, LLC
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
 * Unless required by law or agreed in writing, software is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
 */
package com.integrallis.vectors.ivf;

import java.util.List;
import java.util.Random;

/** Tiny functional checks run on scalar and SIMD; no benchmark acceptance assertions. */
public final class HarmonyPayoffSelfTest {
  public static void main(String[] args) {
    // Exact ties at the cutoff must not punish another equally good ordinal.
    var truth = new HarmonyPayoff.Truth(new float[] {0, 1, 1, 1, 2}, 1, 1, 3);
    if (truth.correct(List.of(new IvfHit(0, null, 0), new IvfHit(2, null, -1),
        new IvfHit(3, null, -1))) != 3) throw new AssertionError("tie-aware recall");
    if (truth.correct(List.of(new IvfHit(1, null, -1), new IvfHit(2, null, -1),
        new IvfHit(3, null, -1))) != 2) throw new AssertionError("missed strict neighbor");
    var a = new IvfSearchResult(List.of(new IvfHit(1, null, -1)), 1, 64, 0);
    var b = new IvfSearchResult(List.of(new IvfHit(1, null, Math.nextDown(-1f))), 1, 60, 4);
    boolean rejected = false;
    try { HarmonyPayoff.requireParity(a, b); }
    catch (AssertionError expected) { rejected = true; }
    if (!rejected) throw new AssertionError("score-bit mismatch accepted");
    var rng = new Random(42);
    if (Float.floatToIntBits(rng.nextFloat()) != Float.floatToIntBits(0.7275636792182922f)) {
      throw new AssertionError("synthetic RNG contract");
    }
    System.out.println("HARMONY harness functional checks passed");
  }
}
