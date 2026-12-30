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
 * Every public score kernel returns the same bits for an unchanged input in every JIT tier (#237).
 *
 * <p>A fresh JVM is required: in this test JVM other tests have already compiled the kernels, so
 * the first call here would not be interpreted and a tier change could not be observed. Each lane
 * runs in its own fork: the preferred species, 128-bit lanes, and the forced scalar provider, which
 * are the CI portability lanes. Background compilation is off so the hot pass reads compiled code.
 */
@Tag("unit")
class ScoreTierStabilityTest {

  @ParameterizedTest(name = "{0}")
  @ValueSource(strings = {"preferred", "maxBits=128", "forceScalar"})
  void everyScoreKernelReturnsTheSameBitsColdAndHot(String lane) throws Exception {
    List<String> command = new ArrayList<>();
    command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
    command.add("--add-modules");
    command.add("jdk.incubator.vector");
    command.add("-XX:-BackgroundCompilation");
    switch (lane) {
      case "maxBits=128" -> command.add("-Dvectors.maxBits=128");
      case "forceScalar" -> command.add("-Dvectors.forceScalar=true");
      default -> {}
    }
    command.add("-cp");
    command.add(System.getProperty("java.class.path"));
    command.add(ScoreTierStabilityProbe.class.getName());

    Process process = ForkedJvmCoverage.process(command).redirectErrorStream(true).start();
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
    assertThat(output).contains("bit-stable across JIT tiers");
  }
}
