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
import java.io.IOException;
import java.nio.file.Path;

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

  /** A deletion-only commit keeps graph.bin byte for byte, so the predecessor's tree still fits. */
  @Override
  public boolean hasGraphTree() {
    return java.nio.file.Files.isRegularFile(predecessor.resolve(FileFormat.GRAPH_TREE_FILE));
  }

  @Override
  public void writeGraphTree(Path destination) throws IOException {
    Path source = predecessor.resolve(FileFormat.GRAPH_TREE_FILE);
    ImmutableGenerationFiles.reuse(source, destination, java.nio.file.Files.size(source), false);
  }

  @Override
  public void writeTombstones(Path destination) throws IOException {
    MappedIdMapper.Writer.writeBytesAndFsync(destination, tombstones);
  }

  private void reuse(String name, Path destination, long length, boolean permitsTail)
      throws IOException {
    ImmutableGenerationFiles.reuse(predecessor.resolve(name), destination, length, permitsTail);
    if (manifest.segmentedPayloads()
        && (name.equals(FileFormat.VECTORS_FILE) || name.equals(FileFormat.METADATA_FILE))) {
      var kind =
          name.equals(FileFormat.VECTORS_FILE)
              ? com.integrallis.vectors.db.storage.SegmentedPayload.Kind.VECTORS
              : com.integrallis.vectors.db.storage.SegmentedPayload.Kind.METADATA;
      var parts =
          com.integrallis.vectors.db.storage.SegmentedPayload.read(predecessor.resolve(name), kind);
      for (int i = 0; i < parts.parts().size(); i++) {
        ImmutableGenerationFiles.reuse(
            predecessor.resolve(kind.partName(i)),
            destination.resolveSibling(kind.partName(i)),
            parts.parts().get(i).length(),
            false);
      }
    }
  }
}
