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

import com.integrallis.vectors.db.storage.Checksums;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.db.storage.HnswTreeCodec;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.db.storage.ManifestMigration;
import com.integrallis.vectors.db.storage.SegmentedPayload;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.concurrent.locks.ReentrantLock;
import java.util.zip.CRC32;

/**
 * Follower-side counterpart to {@link GenerationShippingSubscriber}: downloads the latest shipped
 * generation from a {@link StorageBackend} into a local storage root, so a replica that serves
 * reads via mmap (which needs local files) can {@link VectorCollection#refresh()} onto it (P3.1).
 *
 * <p>Backends contain opaque objects, including the framed {@code file://} backend. Materialise
 * them through {@code pull} before opening or refreshing a local collection.
 */
public final class GenerationSync {

  private static final ReentrantLock[] PULL_LOCKS = locks();

  private GenerationSync() {}

  /**
   * Downloads the generation referenced by the remote {@code CURRENT} into {@code localRoot}, then
   * publishes a local {@code CURRENT} pointing at it (written last, atomically). After a successful
   * pull, call {@link VectorCollection#refresh()} on a collection opened at {@code localRoot} to
   * serve the new generation.
   *
   * <p>Idempotent: an already-present generation is verified and never overwritten. New files are
   * downloaded into a temporary generation, checked against the manifest, fsynced, and atomically
   * published. Missing or corrupt payloads leave the previous snapshot intact. Pulls into the same
   * normalized root are serialized within this JVM; the cache must have one writer process.
   *
   * @param backend the source store (the shipping target)
   * @param keyPrefix the same prefix the shipper used
   * @param localRoot the replica's local storage root
   * @return the pulled generation number, or {@code -1} if nothing has been shipped yet
   * @throws IOException on storage or filesystem failure
   */
  public static long pull(StorageBackend backend, String keyPrefix, Path localRoot)
      throws IOException {
    return pullRequested(backend, keyPrefix, localRoot, -1);
  }

  /**
   * Downloads a specific retained generation, using the same verification and atomic publication as
   * {@link #pull(StorageBackend, String, Path)}. This supports stores whose committed descriptor
   * names an older vectors snapshot than the latest shipped generation.
   *
   * <p>Never substitutes a newer snapshot when the requested one is unavailable, never restores a
   * generation beyond remote {@code CURRENT}, and never moves a local collection backwards. Use a
   * separate local root to read an older snapshot. The caller must coordinate remote retention;
   * this call does not pin remote objects against concurrent pruning. It supports legacy and
   * incremental shipping formats.
   *
   * @param backend source store
   * @param keyPrefix prefix used by the shipper
   * @param localRoot replica storage root
   * @param generation retained generation to restore
   * @return the requested generation after verified publication
   * @throws IllegalArgumentException if the generation is outside the supported range
   * @throws IOException if unavailable, corrupt, newer than remote CURRENT, or older than local
   *     CURRENT
   */
  public static long pull(StorageBackend backend, String keyPrefix, Path localRoot, long generation)
      throws IOException {
    if (generation < 0 || generation > FileFormat.MAX_GENERATION_NUMBER) {
      throw new IllegalArgumentException("invalid requested generation number");
    }
    return pullRequested(backend, keyPrefix, localRoot, generation);
  }

  /**
   * Reads the generation named by remote {@code CURRENT} in either shipping format. This validates
   * the pointer, not its payload, and returns {@code -1} when no pointer exists. The observation is
   * not a retention lease; use {@code pull} to verify and reconstruct a generation locally.
   *
   * @param backend source store
   * @param keyPrefix prefix used by the shipper
   * @return published generation number, or {@code -1} when absent
   * @throws IOException on a malformed pointer or backend failure
   */
  public static long currentGeneration(StorageBackend backend, String keyPrefix)
      throws IOException {
    byte[] bytes = backend.get(normalizePrefix(keyPrefix) + FileFormat.CURRENT_FILE);
    return bytes == null ? -1 : pointerGeneration(bytes);
  }

  private static long pointerGeneration(byte[] bytes) throws IOException {
    long generation =
        bytes.length == Long.BYTES
            ? ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getLong()
            : ChunkedGenerationTransport.generation(bytes);
    if (generation < 0 || generation > FileFormat.MAX_GENERATION_NUMBER) {
      throw new IOException("invalid remote generation number");
    }
    return generation;
  }

  private static long pullRequested(
      StorageBackend backend, String keyPrefix, Path localRoot, long requested) throws IOException {
    Path root = localRoot.toAbsolutePath().normalize();
    ReentrantLock lock = PULL_LOCKS[Math.floorMod(root.hashCode(), PULL_LOCKS.length)];
    lock.lock();
    try {
      return pullLocked(backend, keyPrefix, root, requested);
    } finally {
      lock.unlock();
    }
  }

  private static long pullLocked(
      StorageBackend backend, String keyPrefix, Path localRoot, long requested) throws IOException {
    String prefix = normalizePrefix(keyPrefix);

    byte[] currentBytes = backend.get(prefix + FileFormat.CURRENT_FILE);
    if (currentBytes == null) {
      if (requested >= 0) {
        throw new IOException("requested generation has no published remote CURRENT");
      }
      return -1L; // nothing shipped yet
    }
    long current = pointerGeneration(currentBytes);
    if (requested > current) {
      throw new IOException("requested generation is newer than remote CURRENT");
    }
    long generationNumber = requested < 0 ? current : requested;
    ChunkedGenerationTransport.Recipe recipe =
        currentBytes.length == Long.BYTES
            ? null
            : generationNumber == current
                ? ChunkedGenerationTransport.read(backend, prefix, currentBytes)
                : ChunkedGenerationTransport.readGeneration(backend, prefix, generationNumber);
    long localCurrent = GenerationDirectory.readCurrent(localRoot);
    if (localCurrent > generationNumber) {
      throw new IOException("requested generation would move the follower backwards");
    }

    String genDirName = FileFormat.generationDirName(generationNumber);
    String genKeyPrefix = prefix + genDirName + "/";
    byte[] manifestBytes =
        recipe == null
            ? backend.get(genKeyPrefix + FileFormat.MANIFEST_FILE)
            : recipe.manifestBytes();
    if (manifestBytes == null) {
      throw new IOException("published generation has no manifest");
    }
    // A leader that has not been upgraded yet ships older manifests; read them as recording no
    // HNSW seed and store them locally in the current format (#231).
    Manifest manifest = Manifest.fromBytesAcceptingOlder(manifestBytes);
    if (manifest.generationNumber() != generationNumber) {
      throw new IOException("requested generation and manifest generations disagree");
    }
    var source = new Download(backend, genKeyPrefix, manifest, recipe, prefix);
    Path localGenDir = localRoot.resolve(genDirName);
    if (Files.exists(localGenDir)) {
      // Compare parsed manifests: either side may be a version 6 header read as version 7.
      if (!Manifest.readFrom(localGenDir.resolve(FileFormat.MANIFEST_FILE)).equals(manifest)) {
        throw new IOException("existing generation differs from remote manifest");
      }
      source.verifyExisting(localGenDir);
      if (localCurrent != generationNumber) {
        // Publishing CURRENT over older retained manifests needs the same upgrade a new
        // generation gets, or an older build walks CURRENT back (#231).
        ManifestMigration.upgradeRetainedGenerations(localRoot);
        GenerationDirectory.writeCurrentAtomic(localRoot, generationNumber);
      }
      return generationNumber;
    }
    Files.createDirectories(localRoot);
    GenerationDirectory.writeGeneration(localRoot, generationNumber, source, manifest);
    return generationNumber;
  }

  private static int physicalNodes(Manifest manifest) throws IOException {
    long nodes = manifest.liveCount() + manifest.tombstoneCount();
    if (nodes < 0 || nodes > Integer.MAX_VALUE) {
      throw new IOException("manifest node count out of range: " + nodes);
    }
    return (int) nodes;
  }

  private record Download(
      StorageBackend backend,
      String prefix,
      Manifest manifest,
      ChunkedGenerationTransport.Recipe recipe,
      String storePrefix)
      implements GenerationDirectory.GenerationSource {
    @Override
    public void writeVectors(Path path) throws IOException {
      copy(path, manifest.vectorsBinLength(), manifest.vectorsBinCrc32());
      copyParts(path, SegmentedPayload.Kind.VECTORS);
    }

    @Override
    public void writeIdmap(Path path) throws IOException {
      copy(path, manifest.idmapBinLength(), manifest.idmapBinCrc32());
    }

    @Override
    public void writeMetadata(Path path) throws IOException {
      copy(path, manifest.metadataBinLength(), manifest.metadataBinCrc32());
      copyParts(path, SegmentedPayload.Kind.METADATA);
    }

    @Override
    public void writeGraph(Path path) throws IOException {
      copy(path, manifest.graphBinLength(), manifest.graphBinCrc32());
    }

    @Override
    public void writeQuantized(Path path) throws IOException {
      copy(path, manifest.quantizedBinLength(), manifest.quantizedBinCrc32());
    }

    @Override
    public void writeTombstones(Path path) throws IOException {
      copy(path, manifest.tombstonesBinLength(), manifest.tombstonesBinCrc32());
    }

    /**
     * The publisher's reachability tree (#294), when it published one: every HNSW generation a
     * current build commits has it, older publications do not. Optional, like the file itself.
     */
    @Override
    public boolean hasGraphTree() throws IOException {
      if (manifest.indexType() != com.integrallis.vectors.db.IndexType.HNSW
          || manifest.graphBinLength() <= 0) {
        return false;
      }
      if (recipe != null) {
        return recipe.files().containsKey(FileFormat.GRAPH_TREE_FILE);
      }
      try (var input = backend.open(prefix + FileFormat.GRAPH_TREE_FILE)) {
        return input != null;
      }
    }

    /**
     * Copies graph-tree.bin and checks it against the graph it claims to describe. A file that
     * fails the check is not kept: the generation is complete without it, and its first append
     * derives the tree.
     */
    @Override
    public void writeGraphTree(Path path) throws IOException {
      String name = FileFormat.GRAPH_TREE_FILE;
      long expected = HnswTreeCodec.fileLength(physicalNodes(manifest));
      byte[] bytes;
      try (var input =
          recipe == null ? backend.open(prefix + name) : recipe.open(backend, storePrefix, name)) {
        if (input == null) {
          return;
        }
        bytes = input.readNBytes((int) Math.min(Integer.MAX_VALUE - 8L, expected + 1));
      }
      try {
        HnswTreeCodec.decodeAnchored(
            bytes, physicalNodes(manifest), manifest.graphBinLength(), manifest.graphBinCrc32());
      } catch (IOException invalid) {
        java.util.logging.Logger.getLogger(GenerationSync.class.getName())
            .warning(
                () ->
                    "not keeping the pulled "
                        + name
                        + " ("
                        + invalid.getMessage()
                        + "); the first append derives the reachability tree instead");
        return;
      }
      try (var output =
          FileChannel.open(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
        var buffer = ByteBuffer.wrap(bytes);
        while (buffer.hasRemaining()) {
          output.write(buffer);
        }
        output.force(true);
      }
    }

    private void copyParts(Path descriptor, SegmentedPayload.Kind kind) throws IOException {
      if (!manifest.segmentedPayloads()) {
        return;
      }
      var parts = SegmentedPayload.read(descriptor, kind);
      parts.verifyShape(manifest);
      for (int i = 0; i < parts.parts().size(); i++) {
        var part = parts.parts().get(i);
        copy(descriptor.resolveSibling(kind.partName(i)), part.length(), part.crc32());
      }
    }

    private void copy(Path path, long length, long checksum) throws IOException {
      var name =
          java.util.Objects.requireNonNull(path.getFileName(), "payload filename").toString();
      try (var input =
          recipe == null ? backend.open(prefix + name) : recipe.open(backend, storePrefix, name)) {
        if (input == null) {
          throw new IOException("missing generation payload: " + name);
        }
        try (var output =
            FileChannel.open(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
          var crc = new CRC32();
          var buffer = new byte[64 * 1024];
          long total = 0;
          int count;
          while ((count = input.read(buffer)) != -1) {
            total += count;
            if (total > length) {
              throw new IOException("generation payload exceeds manifest length: " + name);
            }
            crc.update(buffer, 0, count);
            var bytes = ByteBuffer.wrap(buffer, 0, count);
            while (bytes.hasRemaining()) {
              output.write(bytes);
            }
          }
          if (total != length || crc.getValue() != checksum) {
            throw new IOException("generation payload does not match manifest: " + name);
          }
          output.force(true);
        }
      }
    }

    private void verifyExisting(Path directory) throws IOException {
      verify(
          directory.resolve(FileFormat.VECTORS_FILE),
          manifest.vectorsBinLength(),
          manifest.vectorsBinCrc32());
      verify(
          directory.resolve(FileFormat.IDMAP_FILE),
          manifest.idmapBinLength(),
          manifest.idmapBinCrc32());
      verify(
          directory.resolve(FileFormat.METADATA_FILE),
          manifest.metadataBinLength(),
          manifest.metadataBinCrc32());
      if (manifest.graphBinLength() > 0) {
        verify(
            directory.resolve(FileFormat.GRAPH_FILE),
            manifest.graphBinLength(),
            manifest.graphBinCrc32());
      }
      if (manifest.quantizedBinLength() > 0) {
        verify(
            directory.resolve(FileFormat.QUANTIZED_FILE),
            manifest.quantizedBinLength(),
            manifest.quantizedBinCrc32());
      }
      if (manifest.tombstonesBinLength() > 0) {
        verify(
            directory.resolve(FileFormat.TOMBSTONES_FILE),
            manifest.tombstonesBinLength(),
            manifest.tombstonesBinCrc32());
      }
      if (manifest.segmentedPayloads()) {
        for (var kind : SegmentedPayload.Kind.values()) {
          var parts = SegmentedPayload.read(directory.resolve(kind.descriptorName()), kind);
          parts.verifyShape(manifest);
          parts.verify(directory);
        }
      }
    }

    private static void verify(Path path, long length, long checksum) throws IOException {
      var actual = Checksums.ofFile(path);
      if (actual.length() != length || actual.crc32() != checksum) {
        throw new IOException(
            "existing generation payload does not match manifest: " + path.getFileName());
      }
    }
  }

  private static ReentrantLock[] locks() {
    var locks = new ReentrantLock[64];
    for (int i = 0; i < locks.length; i++) {
      locks[i] = new ReentrantLock();
    }
    return locks;
  }

  private static String normalizePrefix(String prefix) {
    if (prefix == null || prefix.isEmpty() || prefix.equals("/")) {
      return "";
    }
    String p = prefix.startsWith("/") ? prefix.substring(1) : prefix;
    return p.endsWith("/") ? p : p + "/";
  }
}
