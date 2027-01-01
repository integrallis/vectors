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

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * With {@code -Dvectors.deterministicScores=true}, every public score kernel returns the same bits
 * for an unchanged input in every JIT tier (#237). The default Panama kernels make no such promise
 * and are not tested here; {@code DefaultScoreKernelsMatchMainTest} pins them to main's code.
 *
 * <p>A fresh JVM is required: in this test JVM other tests have already compiled the kernels, so
 * the first call here would not be interpreted and a tier change could not be observed. Each lane
 * runs in its own fork: the deterministic provider at the preferred species and at 128-bit lanes,
 * and the forced scalar provider, which is tier-stable by construction. Background compilation is
 * off so the hot pass reads compiled code.
 *
 * <p>Two checks keep a green run from being vacuous: the probe refuses a lane whose provider does
 * not match its label, and a raw {@code reduceLanes(ADD)} positive control must change bits, which
 * proves C2 compiled the probe. Inherited {@code JAVA_TOOL_OPTIONS} are cleared for the fork.
 */
@Tag("unit")
class ScoreTierStabilityTest {

  @ParameterizedTest(name = "{0}")
  @ValueSource(strings = {"deterministic", "deterministic maxBits=128", "forceScalar"})
  void everyScoreKernelReturnsTheSameBitsColdAndHot(String lane) throws Exception {
    List<String> command = new ArrayList<>();
    command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
    command.add("--add-modules");
    command.add("jdk.incubator.vector");
    command.add("-XX:-BackgroundCompilation");
    switch (lane) {
      case "deterministic" -> command.add("-Dvectors.deterministicScores=true");
      case "deterministic maxBits=128" -> {
        command.add("-Dvectors.deterministicScores=true");
        command.add("-Dvectors.maxBits=128");
      }
      case "forceScalar" -> command.add("-Dvectors.forceScalar=true");
      default -> throw new IllegalArgumentException(lane);
    }
    command.add("-cp");
    command.add(System.getProperty("java.class.path"));
    command.add(ScoreTierStabilityProbe.class.getName());
    command.add(lane);

    ProcessBuilder builder = ForkedJvmCoverage.process(command).redirectErrorStream(true);
    // CI portability lanes set JAVA_TOOL_OPTIONS (for example -Dvectors.forceScalar=true); a fork
    // inheriting it would run that lane under every label, and a JIT flag there could keep C2 out.
    builder.environment().remove("JAVA_TOOL_OPTIONS");
    builder.environment().remove("JDK_JAVA_OPTIONS");
    builder.environment().remove("_JAVA_OPTIONS");
    Process process = builder.start();
    String output;
    boolean completed;
    try {
      output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
      completed = process.waitFor(5, TimeUnit.MINUTES);
    } finally {
      process.destroyForcibly();
    }
    System.out.print(output);
    assertThat(completed).as("probe timed out; output:%n%s", output).isTrue();
    assertThat(process.exitValue()).as("lane %s probe output:%n%s", lane, output).isZero();
    assertThat(output).contains("bit-stable across JIT tiers; positive control changed");
  }
}
