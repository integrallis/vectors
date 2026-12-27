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

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.FileSystemException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/** Reuses immutable extents without ever appending to or truncating their source files. */
final class ImmutableGenerationFiles {
  private ImmutableGenerationFiles() {}

  static void reuse(Path source, Path destination, long length, boolean permitsTail)
      throws IOException {
    long actualLength = Files.size(source);
    if (actualLength < length || (!permitsTail && actualLength != length)) {
      throw new IOException(
          "predecessor payload length differs from manifest: " + source.getFileName());
    }
    if (actualLength == length) {
      try {
        Files.createLink(destination, source);
        // Source contents were fsynced at publication. GenerationDirectory fsyncs the new entry.
        return;
      } catch (UnsupportedOperationException | FileSystemException unsupported) {
        // Filesystems without hard links retain the same format and durability via copying.
      }
    }
    // A recovered HNSW source may contain an abandoned append tail beyond its manifest extent.
    // Copy exactly that extent; do not truncate a file which another generation may still use.
    try (var input = FileChannel.open(source, StandardOpenOption.READ);
        var output =
            FileChannel.open(
                destination, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
      ByteBuffer buffer = ByteBuffer.allocate(64 * 1024);
      long remaining = length;
      while (remaining > 0) {
        buffer.clear().limit((int) Math.min(buffer.capacity(), remaining));
        int read = input.read(buffer);
        if (read < 0) {
          throw new EOFException("truncated predecessor payload: " + source.getFileName());
        }
        remaining -= read;
        buffer.flip();
        while (buffer.hasRemaining()) {
          output.write(buffer);
        }
      }
      output.force(true);
    }
  }
}
