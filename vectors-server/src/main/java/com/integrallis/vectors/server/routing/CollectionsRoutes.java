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
package com.integrallis.vectors.server.routing;

import com.integrallis.vectors.collection.config.CreateCollectionRequest;
import com.integrallis.vectors.collection.config.CreateRequestFile;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.server.CollectionRegistry;
import com.integrallis.vectors.server.ObjectStoreSupport;
import com.integrallis.vectors.server.ServerConfig;
import com.integrallis.vectors.server.dto.CollectionInfo;
import com.integrallis.vectors.server.dto.ListCollectionsResponse;
import io.helidon.http.Status;
import io.helidon.webserver.http.HttpRules;
import io.helidon.webserver.http.HttpService;
import io.helidon.webserver.http.ServerRequest;
import io.helidon.webserver.http.ServerResponse;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.Stream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * HTTP routes for collection lifecycle: create, list, describe, drop.
 *
 * <p>The registry holds one in-memory or mmap-backed {@link VectorCollection} per collection.
 * Persisted collections under {@link ServerConfig#dataDir()} are reopened on startup.
 *
 * <p>All error responses use RFC 7807 {@code application/problem+json} bodies.
 */
public final class CollectionsRoutes implements HttpService {

  private static final Logger LOG = LoggerFactory.getLogger(CollectionsRoutes.class);

  private final CollectionRegistry registry;
  private final ServerConfig config;

  // Shared object-storage durable floor for all collections; null when persistence is local-only.
  private final com.integrallis.vectors.storage.backend.StorageBackend objectStore;

  /**
   * @param registry shared registry of open collections
   * @param config server configuration (data directory for persistent collections)
   */
  public CollectionsRoutes(CollectionRegistry registry, ServerConfig config) {
    this.registry = Objects.requireNonNull(registry, "registry");
    this.config = Objects.requireNonNull(config, "config");
    this.objectStore =
        config.isObjectStoreBacked() ? ObjectStoreSupport.open(config.objectStore()) : null;
  }

  @Override
  public void routing(HttpRules rules) {
    rules
        .post("/v1/collections", this::create)
        .get("/v1/collections", this::list)
        .get("/v1/collections/{name}", this::describe)
        .delete("/v1/collections/{name}", this::drop);
  }

  private void create(ServerRequest req, ServerResponse res) {
    CreateCollectionRequest body;
    try {
      body =
          RouteSupport.MAPPER.readValue(req.content().inputStream(), CreateCollectionRequest.class);
    } catch (Exception e) {
      RouteSupport.sendProblem(
          res, Status.BAD_REQUEST_400, "malformed request body", e.getMessage(), req);
      return;
    }
    String validationError = body.validateForCreate();
    if (validationError != null) {
      RouteSupport.sendProblem(
          res, Status.BAD_REQUEST_400, "invalid create request", validationError, req);
      return;
    }
    if (registry.get(body.name()).isPresent()) {
      RouteSupport.sendProblem(
          res, Status.CONFLICT_409, "collection already exists", body.name(), req);
      return;
    }
    try {
      Path storageRoot = storageRootFor(body.name());
      VectorCollection created =
          registry.create(
              body.name(),
              name -> {
                if (storageRoot == null) {
                  return body.toCollection(null);
                }
                // Under the registry's per-name lock: generations already on disk belong to a
                // collection this server did not open, and a create must not take them over.
                refuseExistingGenerations(name, storageRoot);
                // Recorded before the first generation exists, so a restarted server always finds
                // the request a collection was created with (#292).
                writeCreateRequest(storageRoot, body);
                try {
                  return objectStore != null
                      ? body.toCollection(
                          storageRoot,
                          objectStore,
                          ObjectStoreSupport.keyPrefixFor(config.objectStore(), name))
                      : body.toCollection(storageRoot);
                } catch (RuntimeException e) {
                  deleteCreateRequest(storageRoot, e);
                  throw e;
                }
              });
      Instant ts =
          registry
              .createdAt(body.name())
              .orElseThrow(() -> new IllegalStateException("missing createdAt"));
      RouteSupport.sendJson(res, Status.CREATED_201, CollectionInfo.of(body.name(), created, ts));
    } catch (ClosedOnDisk closed) {
      RouteSupport.sendProblem(
          res,
          Status.CONFLICT_409,
          "collection exists on disk but is closed",
          closed.getMessage(),
          req);
    } catch (IllegalStateException dup) {
      RouteSupport.sendProblem(
          res, Status.CONFLICT_409, "collection already exists", body.name(), req);
    } catch (IllegalArgumentException | UnsupportedOperationException e) {
      LOG.debug("rejected create for '{}': {}", body.name(), e.getMessage());
      RouteSupport.sendProblem(
          res, Status.BAD_REQUEST_400, "invalid collection spec", e.getMessage(), req);
    }
  }

  private void list(ServerRequest req, ServerResponse res) {
    List<CollectionInfo> infos = new ArrayList<>(registry.size());
    for (String name : registry.names()) {
      Optional<VectorCollection> col = registry.get(name);
      Optional<Instant> ts = registry.createdAt(name);
      if (col.isPresent() && ts.isPresent()) {
        infos.add(CollectionInfo.of(name, col.get(), ts.get()));
      }
    }
    RouteSupport.sendJson(res, Status.OK_200, new ListCollectionsResponse(List.copyOf(infos)));
  }

  private void describe(ServerRequest req, ServerResponse res) {
    String name = req.path().pathParameters().get("name");
    if (!RouteSupport.validateName(name, req, res)) return;
    Optional<VectorCollection> col = registry.get(name);
    Optional<Instant> ts = registry.createdAt(name);
    if (col.isEmpty() || ts.isEmpty()) {
      RouteSupport.sendProblem(res, Status.NOT_FOUND_404, "collection not found", name, req);
      return;
    }
    RouteSupport.sendJson(res, Status.OK_200, CollectionInfo.of(name, col.get(), ts.get()));
  }

  private void drop(ServerRequest req, ServerResponse res) {
    String name = req.path().pathParameters().get("name");
    if (!RouteSupport.validateName(name, req, res)) return;
    boolean removed = registry.drop(name);
    if (!removed) {
      RouteSupport.sendProblem(res, Status.NOT_FOUND_404, "collection not found", name, req);
      return;
    }
    if (config.isPersistent()) {
      Path dir = config.dataDir().resolve(name);
      try {
        deleteRecursively(dir);
      } catch (IOException e) {
        // The in-memory registration is gone but the on-disk files are not — surface this so the
        // operator can clean up the orphan instead of silently returning 204.
        LOG.error("failed to delete storage dir for '{}': {}", name, e.getMessage(), e);
        RouteSupport.sendProblem(
            res,
            Status.INTERNAL_SERVER_ERROR_500,
            "partial drop: storage cleanup failed",
            "collection '"
                + name
                + "' was unregistered but its data directory could not be"
                + " fully removed; manual cleanup may be required",
            req);
        return;
      }
    }
    res.status(Status.NO_CONTENT_204).send();
  }

  /** A create refused because the name's directory already holds a collection that is not open. */
  private static final class ClosedOnDisk extends RuntimeException {
    private static final long serialVersionUID = 1L;

    ClosedOnDisk(String message) {
      super(message);
    }
  }

  private void refuseExistingGenerations(String name, Path storageRoot) {
    boolean occupied;
    try {
      occupied = CreateRequestFile.holdsGenerations(storageRoot);
    } catch (IOException e) {
      throw new UncheckedIOException("failed to inspect the storage dir for " + name, e);
    }
    if (occupied) {
      throw new ClosedOnDisk(
          "collection '"
              + name
              + "' already has generations on disk and was not opened: "
              + registry.closedReason(name).orElse("this server did not find them at startup"));
    }
  }

  private static void writeCreateRequest(Path storageRoot, CreateCollectionRequest body) {
    try {
      CreateRequestFile.write(storageRoot, body);
    } catch (IOException e) {
      throw new UncheckedIOException("failed to record the create request for " + storageRoot, e);
    }
  }

  private static void deleteCreateRequest(Path storageRoot, RuntimeException cause) {
    try {
      CreateRequestFile.deleteIfExists(storageRoot);
    } catch (IOException e) {
      cause.addSuppressed(e);
    }
  }

  private Path storageRootFor(String name) {
    if (!config.isPersistent()) {
      return null;
    }
    Path root = config.dataDir().resolve(name).toAbsolutePath();
    try {
      if (!Files.isDirectory(root)) {
        Files.createDirectories(root);
        // Make the new directory entry durable, so a collection's directory cannot vanish in a
        // crash after its first generation was written into it.
        fsyncDirectory(config.dataDir());
      }
    } catch (IOException e) {
      throw new IllegalStateException("failed to create storage dir for '" + name + "'", e);
    }
    return root;
  }

  private static void fsyncDirectory(Path dir) throws IOException {
    try (java.nio.channels.FileChannel ch =
        java.nio.channels.FileChannel.open(dir, java.nio.file.StandardOpenOption.READ)) {
      ch.force(true);
    } catch (java.nio.file.AccessDeniedException windows) {
      // NTFS does not open directories as files; it journals the new entry itself.
    }
  }

  private static void deleteRecursively(Path dir) throws IOException {
    if (!Files.exists(dir)) {
      return;
    }
    try (Stream<Path> walk = Files.walk(dir)) {
      walk.sorted(Comparator.reverseOrder())
          .forEach(
              p -> {
                try {
                  Files.deleteIfExists(p);
                } catch (IOException e) {
                  throw new RuntimeException(e);
                }
              });
    } catch (RuntimeException wrapped) {
      if (wrapped.getCause() instanceof IOException ioe) {
        throw ioe;
      }
      throw wrapped;
    }
  }
}
