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

import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.db.storage.MappedIdMapper;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.FileSystemException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * A deletion changes only tombstones and the manifest. Reuse already-durable payloads without
 * reconstructing documents or vectors. This source never modifies a predecessor file. Compaction
 * still writes fresh payloads, physically removing deleted rows from the new generation.
 */
final class TombstoneGenerationSource implements GenerationDirectory.GenerationSource {
  private final Path predecessor;
  private final Manifest manifest;
  private final byte[] tombstones;

  TombstoneGenerationSource(Path predecessor, Manifest manifest, byte[] tombstones) {
    this.predecessor = predecessor;
    this.manifest = manifest;
    this.tombstones = tombstones;
  }

  @Override
  public void writeVectors(Path destination) throws IOException {
    reuse(FileFormat.VECTORS_FILE, destination, manifest.vectorsBinLength(), true);
  }

  @Override
  public void writeIdmap(Path destination) throws IOException {
    reuse(FileFormat.IDMAP_FILE, destination, manifest.idmapBinLength(), false);
  }

  @Override
  public void writeMetadata(Path destination) throws IOException {
    reuse(FileFormat.METADATA_FILE, destination, manifest.metadataBinLength(), false);
  }

  @Override
  public void writeGraph(Path destination) throws IOException {
    reuse(FileFormat.GRAPH_FILE, destination, manifest.graphBinLength(), false);
  }

  @Override
  public void writeTombstones(Path destination) throws IOException {
    MappedIdMapper.Writer.writeBytesAndFsync(destination, tombstones);
  }

  private void reuse(String name, Path destination, long length, boolean permitsTail)
      throws IOException {
    Path source = predecessor.resolve(name);
    long actualLength = Files.size(source);
    if (actualLength < length || (!permitsTail && actualLength != length)) {
      throw new IOException("predecessor payload length differs from manifest: " + name);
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
          throw new EOFException("truncated predecessor payload: " + name);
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
