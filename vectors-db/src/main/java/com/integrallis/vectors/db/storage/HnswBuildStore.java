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
package com.integrallis.vectors.db.storage;

import java.io.IOException;
import java.io.StringReader;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.Objects;
import java.util.OptionalLong;
import java.util.Properties;

/**
 * Reads and writes {@link FileFormat#HNSW_BUILD_FILE}, the HNSW build settings a collection keeps
 * at its root.
 *
 * <p>The file records the graph seed the caller asked for, so a collection reopened without
 * repeating it builds its next graph with the same seed. It is a build hint, not part of any
 * generation: losing it changes which seed later builds use, never whether a stored generation can
 * be read. That is why it is not anchored in the manifest, and why a malformed file is refused
 * rather than ignored: silently falling back to another seed is exactly the irreproducibility the
 * file exists to prevent.
 *
 * <p>The file is local to the collection root. It is not shipped by {@code GenerationSync} or the
 * generation-shipping subscriber, so a collection hydrated from object storage starts from the seed
 * its builder gives it.
 */
public final class HnswBuildStore {

  /** Key holding the seed as a signed decimal {@code long}. */
  public static final String SEED_KEY = "seed";

  private HnswBuildStore() {}

  /**
   * Returns the recorded seed, or empty when the file does not exist.
   *
   * @throws IOException if the file exists but holds no valid seed
   */
  public static OptionalLong readSeed(Path collectionRoot) throws IOException {
    Objects.requireNonNull(collectionRoot, "collectionRoot");
    Path target = collectionRoot.resolve(FileFormat.HNSW_BUILD_FILE);
    if (!Files.exists(target)) {
      return OptionalLong.empty();
    }
    Properties props = new Properties();
    props.load(new StringReader(Files.readString(target, StandardCharsets.UTF_8)));
    String value = props.getProperty(SEED_KEY);
    if (value == null) {
      throw new IOException(target + " has no '" + SEED_KEY + "' entry");
    }
    try {
      return OptionalLong.of(Long.parseLong(value.trim()));
    } catch (NumberFormatException e) {
      throw new IOException(target + " holds an invalid seed '" + value + "'", e);
    }
  }

  /** Writes the seed, replacing the file atomically and fsyncing it before returning. */
  public static void writeSeed(Path collectionRoot, long seed) throws IOException {
    Objects.requireNonNull(collectionRoot, "collectionRoot");
    Files.createDirectories(collectionRoot);
    Path tmp = collectionRoot.resolve(FileFormat.HNSW_BUILD_TMP_FILE);
    Path target = collectionRoot.resolve(FileFormat.HNSW_BUILD_FILE);
    byte[] body = (SEED_KEY + '=' + seed + '\n').getBytes(StandardCharsets.UTF_8);
    Files.write(
        tmp,
        body,
        StandardOpenOption.CREATE,
        StandardOpenOption.TRUNCATE_EXISTING,
        StandardOpenOption.WRITE);
    try (FileChannel channel = FileChannel.open(tmp, StandardOpenOption.WRITE)) {
      channel.force(true);
    }
    Files.move(tmp, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    try (FileChannel dir = FileChannel.open(collectionRoot, StandardOpenOption.READ)) {
      dir.force(true);
    } catch (IOException ignored) {
      // Some filesystems refuse to open a directory for fsync; the atomic rename still holds.
    }
  }
}
