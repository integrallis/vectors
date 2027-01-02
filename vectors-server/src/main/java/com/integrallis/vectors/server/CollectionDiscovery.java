/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Functional Source License, Version 1.1, Apache 2.0 Future License
 * (the "License"); you may not use this file except in compliance with the License.
 *
 *     https://fsl.software/FSL-1.1-ALv2.txt
 *
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
 * ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 *
 * Change Date: April 25, 2028
 * Change License: Apache License, Version 2.0
 */
package com.integrallis.vectors.server;

import com.integrallis.vectors.collection.config.CreateCollectionRequest;
import com.integrallis.vectors.collection.config.CreateRequestFile;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.VectorCollectionBuilder;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.time.Instant;
import java.util.Objects;
import java.util.Optional;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Scans a {@code dataDir} on startup and reopens every persisted collection it finds into the
 * supplied {@link CollectionRegistry}.
 *
 * <p>A directory is treated as a valid collection iff its name matches the URL-safe collection-name
 * pattern and it contains a {@code CURRENT} pointer file plus the generation directory it
 * references. Everything else — stray files, unrecognised subdirectories, in-flight {@code *.tmp}
 * artifacts — is logged and skipped so one damaged collection can't take the server down.
 */
public final class CollectionDiscovery {

  private static final Logger LOG = LoggerFactory.getLogger(CollectionDiscovery.class);

  /** Must match the same charset / length as the {@code CreateCollectionRequest} validator. */
  private static final Pattern NAME_PATTERN = Pattern.compile("^[A-Za-z0-9_-]{1,128}$");

  private CollectionDiscovery() {}

  /**
   * Scans {@code dataDir} and reopens all persisted collections into {@code registry}.
   *
   * <p>No-op if {@code dataDir} is {@code null} or does not yet exist — a fresh server started with
   * {@code --data-dir} pointed at an empty directory is supported.
   *
   * @return the number of collections reopened
   */
  public static int discoverAndOpen(CollectionRegistry registry, ServerConfig config) {
    Objects.requireNonNull(registry, "registry");
    Objects.requireNonNull(config, "config");
    Path dataDir = config.dataDir();
    if (dataDir == null || !Files.isDirectory(dataDir)) {
      return 0;
    }
    StorageBackend objectStore =
        config.isObjectStoreBacked() ? ObjectStoreSupport.open(config.objectStore()) : null;
    int reopened = 0;
    try (Stream<Path> subdirs = Files.list(dataDir)) {
      for (Path candidate : (Iterable<Path>) subdirs::iterator) {
        if (!Files.isDirectory(candidate)) {
          continue;
        }
        Path fileName = candidate.getFileName();
        if (fileName == null) {
          continue;
        }
        String name = fileName.toString();
        if (!NAME_PATTERN.matcher(name).matches()) {
          LOG.debug("skipping non-collection directory: {}", candidate);
          continue;
        }
        if (reopenOne(registry, name, candidate, objectStore, config)) {
          reopened++;
        }
      }
    } catch (IOException e) {
      LOG.warn("failed to scan data dir {}: {}", dataDir, e.getMessage());
    }
    return reopened;
  }

  private static boolean reopenOne(
      CollectionRegistry registry,
      String name,
      Path storageRoot,
      StorageBackend objectStore,
      ServerConfig config) {
    try {
      long gen = GenerationDirectory.readCurrent(storageRoot);
      if (gen < 0) {
        if (CreateRequestFile.holdsGenerations(storageRoot)) {
          LOG.warn("skipping {}: generation directories but no CURRENT pointer", name);
          registry.recordClosed(name, "it has generation directories but no CURRENT pointer");
        } else {
          LOG.debug("skipping {}: no CURRENT pointer", storageRoot);
        }
        return false;
      }
      Path genDir = storageRoot.resolve(FileFormat.generationDirName(gen));
      Path manifestFile = genDir.resolve(FileFormat.MANIFEST_FILE);
      if (!Files.exists(manifestFile)) {
        LOG.warn("skipping {}: manifest missing at {}", name, manifestFile);
        registry.recordClosed(name, "the current generation has no manifest");
        return false;
      }
      Manifest manifest = Manifest.readFrom(manifestFile);
      Instant createdAt = readCreationInstant(storageRoot, manifest);
      String keyPrefix =
          objectStore == null ? null : ObjectStoreSupport.keyPrefixFor(config.objectStore(), name);
      Optional<CreateCollectionRequest> recorded = CreateRequestFile.read(storageRoot);
      if (recorded.isPresent()) {
        CreateRequestFile.checkMatches(recorded.get(), name, manifest);
      } else {
        LOG.warn(
            "collection '{}' has no {}: it predates recorded create requests and reopens with"
                + " builder defaults for every setting the manifest does not record",
            name,
            CreateRequestFile.FILE_NAME);
      }
      registry.reopen(
          name,
          n ->
              recorded.isPresent()
                  ? recorded.get().toCollection(storageRoot, objectStore, keyPrefix)
                  : buildFromManifest(manifest, storageRoot, objectStore, keyPrefix),
          createdAt,
          manifest.generationNumber());
      LOG.info(
          "reopened collection '{}' dim={} metric={} index={} size={}",
          name,
          manifest.dimension(),
          manifest.metric(),
          manifest.indexType(),
          manifest.liveCount());
      return true;
    } catch (IOException | RuntimeException e) {
      LOG.warn("failed to reopen {}: {}", name, e.getMessage());
      registry.recordClosed(name, String.valueOf(e.getMessage()));
      return false;
    }
  }

  /**
   * Reopens a collection that has no {@link CreateRequestFile}: only what the manifest records is
   * restored, and every other setting takes its builder default.
   */
  private static VectorCollection buildFromManifest(
      Manifest manifest, Path storageRoot, StorageBackend objectStore, String keyPrefix) {
    VectorCollectionBuilder builder =
        VectorCollection.builder()
            .dimension(manifest.dimension())
            .metric(manifest.metric())
            .indexType(manifest.indexType())
            .quantizer(manifest.quantizerKind())
            .storagePath(storageRoot);
    if (objectStore != null) {
      builder.objectStore(objectStore, keyPrefix);
    }
    return builder.build();
  }

  private static Instant readCreationInstant(Path storageRoot, Manifest manifest) {
    try {
      BasicFileAttributes attrs = Files.readAttributes(storageRoot, BasicFileAttributes.class);
      long millis = attrs.creationTime().toMillis();
      if (millis > 0) {
        return Instant.ofEpochMilli(millis);
      }
    } catch (IOException ignored) {
      // fall through
    }
    return Instant.ofEpochMilli(manifest.createdEpochMillis());
  }
}
