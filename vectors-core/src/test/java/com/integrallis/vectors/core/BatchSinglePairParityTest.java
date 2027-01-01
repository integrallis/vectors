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
 * Under {@code -Dvectors.deterministicScores=true} a pair scores the same through a batch kernel as
 * through its single-pair kernel (#275), so a flat scan and a rescore of the same candidate agree
 * bit for bit. The default kernels make no such promise and are unchanged.
 */
@Tag("unit")
class BatchSinglePairParityTest {

  @ParameterizedTest(name = "maxBits={0}")
  @ValueSource(strings = {"preferred", "128"})
  void batchAndSinglePairScoresAreBitIdenticalColdAndHot(String bits) throws Exception {
    List<String> command = new ArrayList<>();
    command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
    command.add("--add-modules");
    command.add("jdk.incubator.vector");
    command.add("-XX:-BackgroundCompilation");
    command.add("-Dvectors.deterministicScores=true");
    if (!bits.equals("preferred")) command.add("-Dvectors.maxBits=" + bits);
    command.add("-cp");
    command.add(System.getProperty("java.class.path"));
    command.add(BatchSinglePairParityProbe.class.getName());
    ProcessBuilder builder = ForkedJvmCoverage.process(command).redirectErrorStream(true);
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
    assertThat(process.exitValue()).as("maxBits=%s probe output:%n%s", bits, output).isZero();
    assertThat(output).contains("bit-identical, cold and hot");
  }
}
