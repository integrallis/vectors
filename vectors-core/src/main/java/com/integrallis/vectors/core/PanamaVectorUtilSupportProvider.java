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

import java.util.Optional;
import java.util.logging.Logger;

/**
 * Built-in {@link VectorUtilSupportProvider} for the Panama Vector API ({@code
 * jdk.incubator.vector}) SIMD kernels. Highest-priority of the two built-ins, so SIMD stays the
 * default when available.
 *
 * <p>Availability is probed in three stages:
 *
 * <ol>
 *   <li>Can the {@code jdk.incubator.vector} module resolve at all? This catches the common mistake
 *       of launching without {@code --add-modules=jdk.incubator.vector} and produces an actionable
 *       error message early.
 *   <li>Can {@link PanamaVectorUtilSupport} instantiate? This catches ClassDefNotFoundError, module
 *       removals after a JDK upgrade, etc.
 * </ol>
 *
 * The probe instance is discarded; {@link #create()} builds a fresh one, which is cheap because the
 * heavy SIMD constants live in static fields computed once at class-load.
 */
public class PanamaVectorUtilSupportProvider implements VectorUtilSupportProvider {

  private static final Logger LOG =
      Logger.getLogger(PanamaVectorUtilSupportProvider.class.getName());

  /**
   * System property selecting {@link DeterministicPanamaVectorUtilSupport}: float scores that are
   * bit-identical in every JIT tier, at a measured speed cost. Read once, when the provider is
   * created; the default kernels are used when it is absent or not {@code true}.
   */
  public static final String DETERMINISTIC_SCORES_PROPERTY = "vectors.deterministicScores";

  private Throwable failure;

  /** Public no-arg constructor required by {@link java.util.ServiceLoader}. */
  public PanamaVectorUtilSupportProvider() {}

  @Override
  public String name() {
    return "panama";
  }

  @Override
  public int priority() {
    return PANAMA_PRIORITY;
  }

  @Override
  public boolean isAvailable() {
    if (failure != null) {
      return false;
    }
    // Stage 1: Explicit module check. Without --add-modules=jdk.incubator.vector the JVM simply
    // refuses to resolve FloatVector. Detecting this before touching PanamaConstants produces an
    // actionable startup error instead of a mysterious NoClassDefFoundError inside class-init.
    try {
      Class.forName("jdk.incubator.vector.FloatVector");
    } catch (ClassNotFoundException e) {
      failure =
          new IllegalStateException(
              "jdk.incubator.vector module is not available. "
                  + "Launch with --add-modules=jdk.incubator.vector, or disable SIMD with "
                  + "-Dvectors.forceScalar=true",
              e);
      return false;
    }
    // Stage 2: Full construction probe. This catches module removals after a JDK upgrade or
    // architectural mismatches.
    try {
      VectorUtilSupport probe = new PanamaVectorUtilSupport();
      LOG.fine(
          () ->
              "vectors-core: Panama SIMD probe succeeded ("
                  + probe.getClass().getSimpleName()
                  + ")");
      return true;
    } catch (Throwable t) {
      // A removed/renamed jdk.incubator.vector after a JDK upgrade often surfaces with a null/empty
      // message; keep the throwable (type + stack) so the silent scalar fallback is diagnosable.
      failure = t;
      return false;
    }
  }

  @Override
  public VectorUtilSupport create() {
    boolean deterministic = Boolean.getBoolean(DETERMINISTIC_SCORES_PROPERTY);
    // The kernel is chosen once, here; the default path is PanamaVectorUtilSupport unchanged.
    VectorUtilSupport instance =
        deterministic ? new DeterministicPanamaVectorUtilSupport() : new PanamaVectorUtilSupport();
    String capNote =
        PanamaVectorUtilSupport.VECTOR_BITSIZE < PanamaConstants.PREFERRED_BITS
            ? " (capped from hardware-preferred "
                + PanamaConstants.PREFERRED_BITS
                + "; raise with -Dvectors.maxBits)"
            : "";
    LOG.info(
        "vectors-core: Using Panama Vector API SIMD provider (vector bits: "
            + PanamaVectorUtilSupport.VECTOR_BITSIZE
            + capNote
            + (deterministic ? "; tier-deterministic float scores" : "")
            + ")");
    return instance;
  }

  @Override
  public Optional<Throwable> unavailabilityCause() {
    return Optional.ofNullable(failure);
  }
}
