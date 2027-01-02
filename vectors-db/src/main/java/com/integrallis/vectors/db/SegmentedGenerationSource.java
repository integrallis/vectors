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

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.db.storage.MappedIdMapper;
import com.integrallis.vectors.db.storage.MappedMetadataStore;
import com.integrallis.vectors.db.storage.SegmentedPayload;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Reuses immutable predecessor parts and writes only staged vector/document payloads. */
final class SegmentedGenerationSource implements GenerationDirectory.GenerationSource {
  private final Path predecessor;
  private final Manifest previous;
  private final SuccessorVectors vectors;
  private final MappedMetadataStore.Writer.Image metadata;
  private final SegmentedPayload vectorParts;
  private final SegmentedPayload metadataParts;
  private final byte[] ids;
  private final byte[] graph;
  private final byte[] tombstones;
  private byte[] graphTree;

  SegmentedGenerationSource(
      Path predecessor,
      Manifest previous,
      List<Document> staged,
      boolean hashes,
      byte[] ids,
      byte[] graph,
      byte[] tombstones)
      throws IOException {
    this.predecessor = predecessor;
    this.previous = previous;
    this.vectors = new SuccessorVectors(null, 0, staged, previous.dimension());
    this.metadata = new MappedMetadataStore.Writer.Image(staged, hashes);
    this.ids = ids;
    this.graph = graph;
    this.tombstones = tombstones;
    this.vectorParts =
        extend(SegmentedPayload.Kind.VECTORS, vectors.length(), vectors.crc32(), staged.size());
    this.metadataParts =
        extend(SegmentedPayload.Kind.METADATA, metadata.length(), metadata.crc32(), staged.size());
  }

  private SegmentedPayload extend(SegmentedPayload.Kind kind, long length, long crc, int rows)
      throws IOException {
    var parts = new ArrayList<SegmentedPayload.Part>();
    if (previous.segmentedPayloads()) {
      var prior = SegmentedPayload.read(predecessor.resolve(kind.descriptorName()), kind);
      prior.verifyShape(previous);
      parts.addAll(prior.parts());
    } else {
      parts.add(
          new SegmentedPayload.Part(
              Math.toIntExact(previous.liveCount() + previous.tombstoneCount()),
              kind == SegmentedPayload.Kind.VECTORS
                  ? previous.vectorsBinLength()
                  : previous.metadataBinLength(),
              kind == SegmentedPayload.Kind.VECTORS
                  ? previous.vectorsBinCrc32()
                  : previous.metadataBinCrc32()));
    }
    parts.add(new SegmentedPayload.Part(rows, length, crc));
    return new SegmentedPayload(kind, parts);
  }

  byte[] vectorDescriptor() {
    return vectorParts.encode();
  }

  byte[] metadataDescriptor() {
    return metadataParts.encode();
  }

  @Override
  public void writeVectors(Path path) throws IOException {
    writeParts(path, vectorParts);
  }

  @Override
  public void writeMetadata(Path path) throws IOException {
    writeParts(path, metadataParts);
  }

  private void writeParts(Path descriptor, SegmentedPayload directory) throws IOException {
    int last = directory.parts().size() - 1;
    for (int i = 0; i < last; i++) {
      Path source =
          predecessor.resolve(
              previous.segmentedPayloads()
                  ? directory.kind().partName(i)
                  : directory.kind().descriptorName());
      ImmutableGenerationFiles.reuse(
          source,
          descriptor.resolveSibling(directory.kind().partName(i)),
          directory.parts().get(i).length(),
          !previous.segmentedPayloads() && directory.kind() == SegmentedPayload.Kind.VECTORS);
    }
    Path tail = descriptor.resolveSibling(directory.kind().partName(last));
    if (directory.kind() == SegmentedPayload.Kind.VECTORS) {
      vectors.writeTo(tail);
    } else {
      metadata.writeTo(tail);
    }
    MappedIdMapper.Writer.writeBytesAndFsync(descriptor, directory.encode());
  }

  @Override
  public void writeIdmap(Path path) throws IOException {
    MappedIdMapper.Writer.writeBytesAndFsync(path, ids);
  }

  @Override
  public void writeGraph(Path path) throws IOException {
    MappedIdMapper.Writer.writeBytesAndFsync(path, graph);
  }

  /** Attaches the reachability tree of the graph this source writes (#294). */
  SegmentedGenerationSource graphTree(byte[] bytes) {
    this.graphTree = bytes;
    return this;
  }

  @Override
  public boolean hasGraphTree() {
    return graphTree != null;
  }

  @Override
  public void writeGraphTree(Path path) throws IOException {
    MappedIdMapper.Writer.writeBytesAndFsync(path, graphTree);
  }

  @Override
  public void writeTombstones(Path path) throws IOException {
    MappedIdMapper.Writer.writeBytesAndFsync(path, tombstones);
  }
}
