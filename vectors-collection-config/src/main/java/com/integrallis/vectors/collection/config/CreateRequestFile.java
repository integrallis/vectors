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
package com.integrallis.vectors.collection.config;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.QuantizerKind;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.db.storage.Manifest;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.AccessDeniedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.Objects;
import java.util.Optional;

/**
 * The create request a persistent collection was made with, kept beside its generations so a
 * restarted server reopens the collection with the same configuration.
 *
 * <p>The manifest records only what the storage layer needs to read a generation back: dimension,
 * metric, index type, quantizer and the HNSW seed. Every other field of {@link
 * CreateCollectionRequest} (graph degree, construction beam, build threads, the Vamana and IVF
 * knobs, the auto-commit threshold) exists nowhere else on disk. Without this file a reopened
 * collection is built with builder defaults, and an HNSW collection created with a non-default
 * {@code M} refuses appends (#292).
 *
 * <p>The file is written before the collection's first generation, atomically (temporary file,
 * fsync, rename, directory fsync), so no collection reaches disk without it. Reading is strict:
 * unknown fields, an unknown {@code formatVersion}, or a request that no longer validates all fail
 * the reopen instead of silently dropping a setting, which is the defect this file exists to
 * prevent.
 */
public final class CreateRequestFile {

  /** File name under the collection's storage root. */
  public static final String FILE_NAME = "create-request.json";

  /** The one format version this build writes and reads. */
  static final int FORMAT_VERSION = 1;

  /** Strict: an unknown field fails the read instead of being dropped. */
  private static final ObjectMapper MAPPER =
      new ObjectMapper()
          .enable(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES)
          .setDefaultPropertyInclusion(JsonInclude.Include.NON_NULL);

  private CreateRequestFile() {}

  /** On-disk envelope. */
  record Envelope(int formatVersion, CreateCollectionRequest request) {
    @JsonCreator
    Envelope(
        @JsonProperty(value = "formatVersion", required = true) int formatVersion,
        @JsonProperty(value = "request", required = true) CreateCollectionRequest request) {
      this.formatVersion = formatVersion;
      this.request = request;
    }
  }

  /**
   * Writes {@code request} under {@code storageRoot}, replacing any previous file atomically.
   *
   * @throws IOException if the file cannot be written durably
   */
  public static void write(Path storageRoot, CreateCollectionRequest request) throws IOException {
    Objects.requireNonNull(storageRoot, "storageRoot");
    Objects.requireNonNull(request, "request");
    if (holdsGenerations(storageRoot)) {
      // The file describes those generations; replacing it would reopen them under another
      // request and destroy the record of the one they were built with.
      throw new IOException(
          "refusing to replace " + FILE_NAME + " beside existing generations in " + storageRoot);
    }
    Path target = storageRoot.resolve(FILE_NAME);
    Path tmp = storageRoot.resolve(FILE_NAME + ".tmp");
    byte[] json = MAPPER.writeValueAsBytes(new Envelope(FORMAT_VERSION, request));
    try (FileChannel ch =
        FileChannel.open(
            tmp,
            StandardOpenOption.CREATE,
            StandardOpenOption.TRUNCATE_EXISTING,
            StandardOpenOption.WRITE)) {
      ch.write(java.nio.ByteBuffer.wrap(json));
      ch.force(true);
    }
    Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    fsyncDirectory(storageRoot);
  }

  /**
   * Whether {@code storageRoot} already holds a collection: a {@code CURRENT} pointer (or its
   * temporary) or any generation directory. A directory holding only this file, left by a crash
   * before the first generation, holds none.
   */
  public static boolean holdsGenerations(Path storageRoot) throws IOException {
    if (!Files.isDirectory(storageRoot)) {
      return false;
    }
    return Files.exists(storageRoot.resolve(FileFormat.CURRENT_FILE))
        || Files.exists(storageRoot.resolve(FileFormat.CURRENT_TMP_FILE))
        || !GenerationDirectory.listGenerationDirectories(storageRoot).isEmpty();
  }

  /** Removes the file if present, for a create that failed after writing it. */
  public static void deleteIfExists(Path storageRoot) throws IOException {
    Files.deleteIfExists(storageRoot.resolve(FILE_NAME));
  }

  /**
   * Reads the create request recorded under {@code storageRoot}.
   *
   * @return the request, or empty if the collection predates this file
   * @throws IOException if the file exists but cannot be parsed, has an unknown format version, or
   *     holds a request that does not validate
   */
  public static Optional<CreateCollectionRequest> read(Path storageRoot) throws IOException {
    Path file = storageRoot.resolve(FILE_NAME);
    if (!Files.exists(file)) {
      return Optional.empty();
    }
    Envelope envelope;
    try {
      envelope = MAPPER.readValue(file.toFile(), Envelope.class);
    } catch (IOException e) {
      throw new IOException(FILE_NAME + " is unreadable: " + e.getMessage(), e);
    }
    if (envelope.formatVersion() != FORMAT_VERSION) {
      throw new IOException(
          FILE_NAME
              + " has formatVersion "
              + envelope.formatVersion()
              + "; this build reads "
              + FORMAT_VERSION);
    }
    String invalid = envelope.request().validate();
    if (invalid != null) {
      throw new IOException(FILE_NAME + " holds an invalid create request: " + invalid);
    }
    return Optional.of(envelope.request());
  }

  /**
   * Checks that {@code request} describes the collection {@code manifest} belongs to.
   *
   * @throws IOException naming the first field that disagrees
   */
  public static void checkMatches(
      CreateCollectionRequest request, String directoryName, Manifest manifest) throws IOException {
    if (!directoryName.equals(request.name())) {
      throw mismatch("name", request.name(), directoryName);
    }
    if (request.dimension() != manifest.dimension()) {
      throw mismatch("dimension", request.dimension(), manifest.dimension());
    }
    SimilarityFunction metric = SimilarityFunction.valueOf(request.metric().toUpperCase());
    if (metric != manifest.metric()) {
      throw mismatch("metric", metric, manifest.metric());
    }
    IndexType indexType = IndexType.valueOf(request.indexType().toUpperCase());
    if (indexType != manifest.indexType()) {
      throw mismatch("indexType", indexType, manifest.indexType());
    }
    QuantizerKind quantizer =
        request.quantizer() == null
            ? QuantizerKind.NONE
            : QuantizerKind.valueOf(request.quantizer().toUpperCase());
    if (quantizer != manifest.quantizerKind()) {
      throw mismatch("quantizer", quantizer, manifest.quantizerKind());
    }
  }

  private static IOException mismatch(String field, Object recorded, Object onDisk) {
    return new IOException(
        FILE_NAME + " records " + field + "=" + recorded + " but the collection has " + onDisk);
  }

  private static void fsyncDirectory(Path dir) throws IOException {
    try (FileChannel ch = FileChannel.open(dir, StandardOpenOption.READ)) {
      ch.force(true);
    } catch (AccessDeniedException windows) {
      // NTFS does not open directories as files; it journals the rename itself.
    }
  }
}
