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
import com.integrallis.vectors.db.storage.HnswTreeCodec;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.db.storage.SegmentedPayload;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.zip.CRC32;

/** Versioned immutable transport; local generation formats remain unchanged. */
final class ChunkedGenerationTransport {
  private static final int MAGIC = 0x56474348;

  /** The CURRENT pointer's format; unchanged by recipe version 2. */
  private static final int VERSION = 1;

  /**
   * Recipe format written by this build. Version 2 (#294) is version 1 plus, for an HNSW generation
   * that has one, {@code graph-tree.bin}: the only file a recipe may list beyond those the manifest
   * declares. Version 1 recipes, which never list it, are still read. A build that reads only
   * version 1 refuses a version 2 recipe by its version number.
   */
  static final int RECIPE_VERSION = 2;

  /** The oldest recipe format this build reads. */
  static final int OLDEST_RECIPE_VERSION = 1;

  private static final int CHUNK_SIZE = 16 * 1024;
  private static final int MAX_RECIPE_BYTES = 16 * 1024 * 1024;
  private static final String OBJECTS = "replication-v1/objects/";
  private static final String RECIPES = "replication-v1/generations/";

  private ChunkedGenerationTransport() {}

  static void ship(StorageBackend backend, String prefix, GenerationCommitEvent event, int retain)
      throws IOException {
    var observed = backend.getWithEtag(prefix + FileFormat.CURRENT_FILE);
    byte[] current = observed == null ? null : observed.value();
    long previous = -1;
    if (current != null) {
      previous = pointer(current).generation(); // Explicitly refuse legacy-prefix migration.
      if (previous > event.generationNumber()) {
        throw new IOException("cannot publish a generation older than remote CURRENT");
      }
    }
    byte[] manifestBytes =
        Files.readAllBytes(event.generationDir().resolve(FileFormat.MANIFEST_FILE));
    Manifest manifest = Manifest.fromBytes(manifestBytes);
    if (manifest.generationNumber() != event.generationNumber()) {
      throw new IOException("source manifest and event generations disagree");
    }
    var existing = new HashSet<>(backend.list(prefix + OBJECTS));
    var descriptors = new LinkedHashMap<String, byte[]>();
    if (manifest.segmentedPayloads()) {
      for (var kind : SegmentedPayload.Kind.values()) {
        var path = event.generationDir().resolve(kind.descriptorName());
        if (Files.size(path) > SegmentedPayload.MAX_BYTES) {
          throw new IOException("segment descriptor too large");
        }
        descriptors.put(kind.descriptorName(), Files.readAllBytes(path));
      }
    }
    var files = new LinkedHashMap<String, FileRecipe>();
    var toShip = new LinkedHashMap<>(expectedFiles(manifest, descriptors));
    Path tree = event.generationDir().resolve(FileFormat.GRAPH_TREE_FILE);
    if (treeAllowed(manifest) && Files.isRegularFile(tree)) {
      // Optional (#294): not in the manifest, so its length and CRC are taken from the file; the
      // follower checks the content against graph.bin before keeping it.
      toShip.put(
          FileFormat.GRAPH_TREE_FILE,
          new Expected(Files.size(tree), Checksums.ofBytes(Files.readAllBytes(tree))));
    }
    for (var entry : toShip.entrySet()) {
      files.put(
          entry.getKey(),
          uploadFile(
              backend,
              prefix,
              event.generationDir().resolve(entry.getKey()),
              existing,
              entry.getValue(),
              manifest.segmentedPayloads()));
    }
    var recipe = new Recipe(manifestBytes, manifest, Map.copyOf(files), Map.copyOf(descriptors));
    byte[] encoded = encode(recipe);
    String recipeKey = recipeKey(prefix, event.generationNumber());
    if (previous == event.generationNumber()) {
      // A retry of the same generation must not change the meaning of an existing publication.
      if (!java.util.Arrays.equals(backend.get(recipeKey), encoded)) {
        throw new IOException("generation already published with different content");
      }
    } else {
      GenerationPublication.immutable(backend, recipeKey, encoded);
    }
    GenerationPublication.current(
        backend,
        prefix + FileFormat.CURRENT_FILE,
        encodePointer(event.generationNumber(), encoded),
        observed);
    if (retain > 0) {
      prune(backend, prefix, event.generationNumber(), retain, -1);
    }
  }

  static void pruneBefore(StorageBackend backend, String prefix, long oldest) throws IOException {
    byte[] current = backend.get(prefix + FileFormat.CURRENT_FILE);
    if (current == null) {
      throw new IOException("cannot prune before a generation has been published");
    }
    // Verify the published recipe against CURRENT before deleting any objects.
    long generation = read(backend, prefix, current).manifest().generationNumber();
    if (oldest > generation) {
      throw new IOException("retention boundary exceeds remote CURRENT");
    }
    prune(backend, prefix, generation, 0, oldest);
  }

  static Recipe read(StorageBackend backend, String prefix, byte[] current) throws IOException {
    var pointer = pointer(current);
    byte[] encoded = backend.get(recipeKey(prefix, pointer.generation()));
    if (encoded == null || !digest(encoded).equals(pointer.hash())) {
      throw new IOException("missing or corrupt generation recipe");
    }
    Recipe recipe = decode(encoded);
    if (recipe.manifest().generationNumber() != pointer.generation()) {
      throw new IOException("CURRENT and recipe generations disagree");
    }
    return recipe;
  }

  static long generation(byte[] current) throws IOException {
    return pointer(current).generation();
  }

  static Recipe readGeneration(StorageBackend backend, String prefix, long generation)
      throws IOException {
    byte[] encoded = backend.get(recipeKey(prefix, generation));
    if (encoded == null) {
      throw new IOException("requested generation recipe is missing or has been pruned");
    }
    Recipe recipe = decode(encoded);
    if (recipe.manifest().generationNumber() != generation) {
      throw new IOException("requested generation and recipe disagree");
    }
    return recipe;
  }

  record Recipe(
      byte[] manifestBytes,
      Manifest manifest,
      Map<String, FileRecipe> files,
      Map<String, byte[]> descriptors) {
    InputStream open(StorageBackend backend, String prefix, String name) throws IOException {
      var file = files.get(name);
      if (file == null) {
        throw new IOException("missing file in generation recipe: " + name);
      }
      // Fetch one bounded chunk at a time; verify it before exposing bytes to the downloader.
      return new InputStream() {
        private int next;
        private ByteArrayInputStream chunk = new ByteArrayInputStream(new byte[0]);
        private boolean closed;

        @Override
        public int read() throws IOException {
          if (!advance()) {
            return -1;
          }
          return chunk.read();
        }

        @Override
        public int read(byte[] bytes, int offset, int length) throws IOException {
          java.util.Objects.checkFromIndexSize(offset, length, bytes.length);
          if (length == 0) {
            return 0;
          }
          if (!advance()) {
            return -1;
          }
          return chunk.read(bytes, offset, length);
        }

        private boolean advance() throws IOException {
          if (closed) {
            throw new IOException("chunk stream is closed");
          }
          if (chunk.available() > 0) {
            return true;
          }
          if (next == file.chunks().size()) {
            return false;
          }
          Chunk reference = file.chunks().get(next++);
          byte[] bytes = backend.get(prefix + OBJECTS + reference.hash());
          if (bytes == null
              || bytes.length != reference.length()
              || !digest(bytes).equals(reference.hash())) {
            throw new IOException("missing or corrupt generation chunk");
          }
          chunk = new ByteArrayInputStream(bytes);
          return true;
        }

        @Override
        public void close() {
          closed = true;
          chunk = new ByteArrayInputStream(new byte[0]);
        }
      };
    }
  }

  private record Chunk(String hash, int length) {}

  private record FileRecipe(long length, List<Chunk> chunks) {}

  private record Expected(long length, long crc) {}

  private record Pointer(long generation, String hash) {}

  /** Whether a recipe for this manifest may carry graph-tree.bin. */
  private static boolean treeAllowed(Manifest manifest) {
    return manifest.indexType() == IndexType.HNSW && manifest.graphBinLength() > 0;
  }

  private static int physicalNodes(Manifest manifest) throws IOException {
    long nodes = manifest.liveCount() + manifest.tombstoneCount();
    if (nodes < 0 || nodes > Integer.MAX_VALUE) {
      throw new IOException("manifest node count out of range: " + nodes);
    }
    return (int) nodes;
  }

  private static Map<String, Expected> expectedFiles(
      Manifest manifest, Map<String, byte[]> descriptors) throws IOException {
    var files = new LinkedHashMap<String, Expected>();
    files.put("vectors.bin", new Expected(manifest.vectorsBinLength(), manifest.vectorsBinCrc32()));
    files.put("idmap.bin", new Expected(manifest.idmapBinLength(), manifest.idmapBinCrc32()));
    files.put(
        "metadata.bin", new Expected(manifest.metadataBinLength(), manifest.metadataBinCrc32()));
    if (manifest.graphBinLength() > 0) {
      files.put("graph.bin", new Expected(manifest.graphBinLength(), manifest.graphBinCrc32()));
    }
    if (manifest.quantizedBinLength() > 0) {
      files.put(
          "quantized.bin",
          new Expected(manifest.quantizedBinLength(), manifest.quantizedBinCrc32()));
    }
    if (manifest.tombstonesBinLength() > 0) {
      files.put(
          "tombstones.bin",
          new Expected(manifest.tombstonesBinLength(), manifest.tombstonesBinCrc32()));
    }
    if (manifest.segmentedPayloads()) {
      for (var kind : SegmentedPayload.Kind.values()) {
        byte[] bytes = descriptors.get(kind.descriptorName());
        var expected = files.get(kind.descriptorName());
        if (bytes == null
            || bytes.length != expected.length()
            || Checksums.ofBytes(bytes) != expected.crc()) {
          throw new IOException("segment descriptor differs from manifest");
        }
        var parts = SegmentedPayload.decode(bytes, kind);
        parts.verifyShape(manifest);
        for (int i = 0; i < parts.parts().size(); i++) {
          var part = parts.parts().get(i);
          files.put(kind.partName(i), new Expected(part.length(), part.crc32()));
        }
      }
    }
    return files;
  }

  private static FileRecipe uploadFile(
      StorageBackend backend,
      String prefix,
      Path path,
      Set<String> existing,
      Expected expected,
      boolean segmented)
      throws IOException {
    var chunks = new ArrayList<Chunk>();
    var crc = new CRC32();
    try (var input = FileChannel.open(path, StandardOpenOption.READ)) {
      long size = input.size();
      if (size != expected.length()) {
        throw new IOException("source length differs from manifest: " + path.getFileName());
      }
      List<Long> ends = new ArrayList<>();
      String name =
          java.util.Objects.requireNonNull(path.getFileName(), "payload filename").toString();
      if ((name.equals("idmap.bin")
              || name.startsWith("metadata-part-")
              || name.equals("metadata.bin") && !segmented)
          && size >= 16) {
        var header = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        readFully(input, header);
        int count = header.getInt(8);
        long heap = 16L + 8L * count;
        if (count < 0 || heap > size) {
          throw new IOException("invalid source offset table");
        }
        ends.add(16L);
        ends.add(heap);
        input.position(0);
      }
      ends.add(size);
      for (long end : ends) {
        while (input.position() < end) {
          byte[] bytes = new byte[(int) Math.min(CHUNK_SIZE, end - input.position())];
          readFully(input, ByteBuffer.wrap(bytes));
          crc.update(bytes);
          String hash = digest(bytes);
          String key = prefix + OBJECTS + hash;
          if (existing.add(key)) {
            GenerationPublication.immutable(backend, key, bytes);
          }
          chunks.add(new Chunk(hash, bytes.length));
        }
      }
      if (crc.getValue() != expected.crc()) {
        throw new IOException("source checksum differs from manifest: " + path.getFileName());
      }
    }
    return new FileRecipe(expected.length(), List.copyOf(chunks));
  }

  private static void readFully(FileChannel input, ByteBuffer buffer) throws IOException {
    while (buffer.hasRemaining()) {
      if (input.read(buffer) < 0) {
        throw new IOException("truncated generation source");
      }
    }
  }

  private static byte[] encode(Recipe recipe) throws IOException {
    var buffer = new ByteArrayOutputStream();
    try (var output = new DataOutputStream(buffer)) {
      output.writeInt(MAGIC);
      output.writeInt(RECIPE_VERSION);
      output.writeInt(recipe.manifestBytes().length);
      output.write(recipe.manifestBytes());
      if (recipe.manifest().segmentedPayloads()) {
        for (var kind : SegmentedPayload.Kind.values()) {
          byte[] descriptor = recipe.descriptors().get(kind.descriptorName());
          output.writeInt(descriptor.length);
          output.write(descriptor);
        }
      }
      output.writeInt(recipe.files().size());
      for (String name : recipe.files().keySet().stream().sorted().toList()) {
        var file = recipe.files().get(name);
        output.writeUTF(name);
        output.writeLong(file.length());
        output.writeInt(file.chunks().size());
        for (var chunk : file.chunks()) {
          output.write(HexFormat.of().parseHex(chunk.hash()));
          output.writeInt(chunk.length());
        }
      }
    }
    buffer.writeBytes(HexFormat.of().parseHex(digest(buffer.toByteArray())));
    byte[] bytes = buffer.toByteArray();
    if (bytes.length > MAX_RECIPE_BYTES) {
      throw new IOException("generation recipe exceeds transport size limit");
    }
    return bytes;
  }

  private static Recipe decode(byte[] bytes) throws IOException {
    if (bytes.length < 32 || bytes.length > MAX_RECIPE_BYTES) {
      throw new IOException("generation recipe exceeds transport size limit");
    }
    byte[] payload = java.util.Arrays.copyOf(bytes, bytes.length - 32);
    byte[] checksum = java.util.Arrays.copyOfRange(bytes, bytes.length - 32, bytes.length);
    if (!digest(payload).equals(HexFormat.of().formatHex(checksum))) {
      throw new IOException("generation recipe checksum mismatch");
    }
    try (var input = new DataInputStream(new ByteArrayInputStream(payload))) {
      if (input.readInt() != MAGIC) {
        throw new IOException("unsupported generation recipe");
      }
      int version = input.readInt();
      if (version < OLDEST_RECIPE_VERSION || version > RECIPE_VERSION) {
        throw new IOException(
            "unsupported generation recipe version "
                + version
                + "; this build reads "
                + OLDEST_RECIPE_VERSION
                + " to "
                + RECIPE_VERSION);
      }
      int manifestLength = input.readInt();
      if (manifestLength < 1 || manifestLength > input.available()) {
        throw new IOException("invalid embedded manifest length");
      }
      byte[] manifestBytes = input.readNBytes(manifestLength);
      // Chunked recipes postdate version 6, which fromBytes reads directly; nothing older exists.
      Manifest manifest = Manifest.fromBytes(manifestBytes);
      var descriptors = new LinkedHashMap<String, byte[]>();
      if (manifest.segmentedPayloads()) {
        for (var kind : SegmentedPayload.Kind.values()) {
          int length = input.readInt();
          if (length < 36 || length > SegmentedPayload.MAX_BYTES || length > input.available()) {
            throw new IOException("invalid embedded segment descriptor length");
          }
          descriptors.put(kind.descriptorName(), input.readNBytes(length));
        }
      }
      var expected = expectedFiles(manifest, descriptors);
      int required = expected.size();
      if (version >= 2 && treeAllowed(manifest)) {
        // Length only: the tree is not in the manifest, and its chunk hashes verify its bytes.
        expected.put(
            FileFormat.GRAPH_TREE_FILE,
            new Expected(HnswTreeCodec.fileLength(physicalNodes(manifest)), -1));
      }
      int count = input.readInt();
      if (count != required && count != expected.size()) {
        throw new IOException("recipe files do not match manifest");
      }
      var files = new LinkedHashMap<String, FileRecipe>();
      for (int i = 0; i < count; i++) {
        String name = input.readUTF();
        if (!expected.containsKey(name) || files.containsKey(name)) {
          throw new IOException("invalid or duplicate recipe filename");
        }
        long length = input.readLong();
        int number = input.readInt();
        if (length != expected.get(name).length()
            || number < 0
            || number > input.available() / 36) {
          throw new IOException("invalid recipe file length or chunk count");
        }
        long total = 0;
        var chunks = new ArrayList<Chunk>();
        for (int j = 0; j < number; j++) {
          String hash = HexFormat.of().formatHex(input.readNBytes(32));
          int chunkLength = input.readInt();
          if (chunkLength <= 0 || chunkLength > CHUNK_SIZE) {
            throw new IOException("invalid chunk length");
          }
          total += chunkLength;
          chunks.add(new Chunk(hash, chunkLength));
        }
        if (total != length) {
          throw new IOException("chunk lengths do not reconstruct manifest length");
        }
        files.put(name, new FileRecipe(length, List.copyOf(chunks)));
      }
      if (input.available() != 0) {
        throw new IOException("trailing bytes in generation recipe");
      }
      return new Recipe(manifestBytes, manifest, Map.copyOf(files), Map.copyOf(descriptors));
    }
  }

  private static byte[] encodePointer(long generation, byte[] recipe) {
    return ByteBuffer.allocate(56)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putLong(-1)
        .putInt(MAGIC)
        .putInt(VERSION)
        .putLong(generation)
        .put(HexFormat.of().parseHex(digest(recipe)))
        .array();
  }

  private static Pointer pointer(byte[] bytes) throws IOException {
    if (bytes.length != 56) {
      throw new IOException(
          "incremental shipping requires an empty prefix or a version-1 chunk store");
    }
    var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    if (buffer.getLong() != -1 || buffer.getInt() != MAGIC || buffer.getInt() != VERSION) {
      throw new IOException("unsupported incremental CURRENT format");
    }
    long generation = buffer.getLong();
    if (generation < 0 || generation > FileFormat.MAX_GENERATION_NUMBER) {
      throw new IOException("invalid incremental generation number");
    }
    var hash = new byte[32];
    buffer.get(hash);
    return new Pointer(generation, HexFormat.of().formatHex(hash));
  }

  private static String recipeKey(String prefix, long generation) {
    return prefix + RECIPES + FileFormat.generationDirName(generation);
  }

  private static void prune(
      StorageBackend backend, String prefix, long current, int retain, long oldest)
      throws IOException {
    var keys = backend.list(prefix + RECIPES);
    var generations = new ArrayList<Long>();
    for (String key : keys) {
      long number = FileFormat.parseGenerationDirName(key.substring((prefix + RECIPES).length()));
      if (number >= 0 && number <= current) {
        generations.add(number);
      }
    }
    generations.sort(Comparator.reverseOrder());
    if (generations.isEmpty() || generations.getFirst() != current) {
      throw new IOException("published recipe missing from listing; refusing retention cleanup");
    }
    Set<String> retained = new HashSet<>();
    Set<String> liveObjects = new HashSet<>();
    for (long generation :
        generations.stream()
            .filter(number -> oldest < 0 || number >= oldest)
            .limit(oldest < 0 ? retain : Long.MAX_VALUE)
            .toList()) {
      String key = recipeKey(prefix, generation);
      byte[] bytes = backend.get(key);
      if (bytes == null) {
        throw new IOException("retained recipe disappeared; refusing retention cleanup");
      }
      Recipe recipe = decode(bytes);
      if (recipe.manifest().generationNumber() != generation) {
        throw new IOException("retained recipe generation mismatch");
      }
      retained.add(key);
      for (var file : recipe.files().values()) {
        for (var chunk : file.chunks()) {
          liveObjects.add(prefix + OBJECTS + chunk.hash());
        }
      }
    }
    for (String key : keys) {
      if (!retained.contains(key)) {
        backend.delete(key);
      }
    }
    for (String key : backend.list(prefix + OBJECTS)) {
      if (!liveObjects.contains(key)) {
        backend.delete(key);
      }
    }
    if (oldest >= 0) {
      // Applications can use explicit cleanup as part of a purge. Verify deletion rather than
      // treating a backend's successful return as proof that retired content is gone.
      if (!retained.containsAll(backend.list(prefix + RECIPES))
          || !liveObjects.containsAll(backend.list(prefix + OBJECTS))) {
        throw new IOException("retired generation objects remain after cleanup");
      }
    }
  }

  private static String digest(byte[] bytes) {
    try {
      return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
    } catch (NoSuchAlgorithmException impossible) {
      throw new IllegalStateException("JDK must provide SHA-256", impossible);
    }
  }
}
