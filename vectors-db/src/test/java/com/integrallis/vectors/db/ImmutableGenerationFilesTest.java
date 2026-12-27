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
package com.integrallis.vectors.db;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ImmutableGenerationFilesTest {
  @TempDir Path directory;

  @Test
  void unsupportedHardLinksCopyTheExactExtentAndKeepTheSource() throws Exception {
    Path source = directory.resolve("source.bin");
    byte[] bytes = {1, 2, 3, 4, 5};
    Files.write(source, bytes);
    try (var zip =
        FileSystems.newFileSystem(directory.resolve("no-links.zip"), Map.of("create", "true"))) {
      Path target = zip.getPath("/payload.bin");
      ImmutableGenerationFiles.reuse(source, target, 3, true);
      assertThat(Files.readAllBytes(target)).containsExactly((byte) 1, (byte) 2, (byte) 3);
      assertThat(Files.readAllBytes(source)).isEqualTo(bytes);
    }
  }

  @Test
  void truncatedOrUnexpectedlyExtendedImmutableSourcesAreRefused() throws Exception {
    Path source = directory.resolve("source.bin");
    Files.write(source, new byte[] {1, 2, 3});
    assertThatThrownBy(
            () -> ImmutableGenerationFiles.reuse(source, directory.resolve("short.bin"), 4, true))
        .isInstanceOf(IOException.class);
    assertThatThrownBy(
            () -> ImmutableGenerationFiles.reuse(source, directory.resolve("long.bin"), 2, false))
        .isInstanceOf(IOException.class);
    assertThat(directory.resolve("short.bin")).doesNotExist();
    assertThat(directory.resolve("long.bin")).doesNotExist();
  }
}
