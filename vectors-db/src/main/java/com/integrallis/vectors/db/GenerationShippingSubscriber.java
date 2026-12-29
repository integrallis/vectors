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
import com.integrallis.vectors.storage.backend.LocalFileStorageBackend;
import com.integrallis.vectors.storage.backend.S3StorageBackend;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BiConsumer;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.stream.Stream;

/**
 * {@link GenerationSubscriber} that ships each committed {@code gen-NNNN/} directory to a {@link
 * StorageBackend} so read-replicas can pull it and serve reads (P3.1). Shipping is <b>asynchronous
 * and ordered</b>: {@link #onGenerationCommitted} enqueues to a single background thread and
 * returns immediately, so it never blocks the producer's commit.
 *
 * <p><b>Default key layout</b> under the configured prefix mirrors the on-disk layout: every file
 * of the generation directory is written as {@code <prefix>gen-NNNN/<file>}, and only after all of
 * them land is {@code <prefix>CURRENT} written (an 8-byte little-endian generation number,
 * identical to the local {@code CURRENT} format). A follower that reads {@code CURRENT} therefore
 * only ever sees a generation whose payload is fully present — the same publish-last discipline as
 * the local commit. Use {@link GenerationSync#pull} on the follower to download into a local root,
 * then {@link VectorCollection#refresh()} to serve it.
 *
 * <p>{@link #incremental(StorageBackend, String, int)} instead stores immutable chunks and complete
 * versioned generation recipes, reusing unchanged payloads across commits. It retains the same
 * publish-last discipline and follower API; its format and retention requirements are documented on
 * that factory method.
 *
 * <p>Generation objects are immutable and CURRENT uses the backend's conditional-put contract. A
 * delayed conditional request cannot replace a newer pointer, and a conflicting generation is
 * refused rather than overwritten. Identical retries remain valid. This does not allocate
 * generation numbers or support concurrent publishers: recovery must choose non-conflicting
 * generations, and old clients making unconditional writes must be quiesced before sharing the
 * prefix. The producer's confirmed upload boundary is {@link #lastSuccessfullyShippedGeneration()},
 * not another writer's remote CURRENT.
 *
 * <p>Construct directly from a {@link StorageBackend} (the caller owns its lifecycle) or via {@link
 * #toUri(String)} for a {@code file://} or {@code s3://} target (this subscriber then owns and
 * closes the backend it created).
 */
public final class GenerationShippingSubscriber implements GenerationSubscriber, AutoCloseable {

  private static final Logger LOG = Logger.getLogger(GenerationShippingSubscriber.class.getName());

  private final StorageBackend backend;
  private final String keyPrefix; // "" or "some/prefix/"
  private final boolean ownsBackend;
  private final ExecutorService executor;
  private final BiConsumer<Long, Throwable> failureSink;
  private final int chunkedRetention;
  private final int fullRetention;
  private final ReentrantLock transportLock = new ReentrantLock(true);
  private final AtomicLong shipFailureCount = new AtomicLong();
  private final AtomicLong lastSuccessfullyShippedGeneration = new AtomicLong(-1);
  private final AtomicReference<Throwable> lastShipFailure = new AtomicReference<>();

  /**
   * Ships to {@code backend} under {@code keyPrefix}. The caller retains ownership of {@code
   * backend} (it is not closed by {@link #close()}). Remote retention is application-controlled: no
   * generation is deleted automatically. Use {@link #fullWithRetention} for standalone replication
   * with a bounded remote history.
   *
   * @param backend the destination store
   * @param keyPrefix key prefix (a trailing {@code /} is added if missing; {@code ""} for the root)
   */
  public GenerationShippingSubscriber(StorageBackend backend, String keyPrefix) {
    this(backend, keyPrefix, false, null);
  }

  /**
   * Ships to {@code backend} under {@code keyPrefix} with an observable failure callback. Producer
   * commits never block on shipping (the work is enqueued to a daemon thread), so without this
   * visibility hook a follower can silently miss a generation when the destination put fails. The
   * sink is invoked from the shipping thread with the generation number and the underlying cause;
   * exceptions from the sink are caught and recorded as another failure (the pool thread is never
   * crashed by a broken sink). {@link #shipFailureCount()} and {@link #lastShipFailure()} expose
   * the same data for metric scraping.
   *
   * @param backend the destination store
   * @param keyPrefix key prefix (a trailing {@code /} is added if missing; {@code ""} for the root)
   * @param failureSink callback {@code (generationNumber, throwable)}; {@code null} disables it
   */
  public GenerationShippingSubscriber(
      StorageBackend backend, String keyPrefix, BiConsumer<Long, Throwable> failureSink) {
    this(backend, keyPrefix, false, failureSink);
  }

  /**
   * Ships complete generation files and, after publishing CURRENT, retains only the specified
   * number of most-recent generation directories. Deletion is verified by listing; a cleanup
   * failure is reported through {@link #shipFailureCount()} and {@link #lastShipFailure()} and does
   * not advance {@link #lastSuccessfullyShippedGeneration()}. A subsequent successful ship retries
   * cleanup. Requires a dedicated prefix, one publisher and strongly consistent listing.
   *
   * <p>The caller owns the backend. Readers delayed beyond the retention window may fail their pull
   * and must retry from CURRENT; their materialized local snapshots are unaffected. Applications
   * with separately committed descriptors must instead use application-controlled retention. Object
   * version history and provider backups are outside this contract.
   *
   * @param backend destination store
   * @param keyPrefix dedicated remote prefix
   * @param retainGenerations number of generation directories to keep, at least one
   * @return asynchronous ordered full-file shipper
   */
  public static GenerationShippingSubscriber fullWithRetention(
      StorageBackend backend, String keyPrefix, int retainGenerations) {
    if (retainGenerations < 1) {
      throw new IllegalArgumentException("retainGenerations must be at least one");
    }
    return new GenerationShippingSubscriber(backend, keyPrefix, false, null, 0, retainGenerations);
  }

  private GenerationShippingSubscriber(
      StorageBackend backend, String keyPrefix, boolean ownsBackend) {
    this(backend, keyPrefix, ownsBackend, null);
  }

  private GenerationShippingSubscriber(
      StorageBackend backend,
      String keyPrefix,
      boolean ownsBackend,
      BiConsumer<Long, Throwable> failureSink) {
    this(backend, keyPrefix, ownsBackend, failureSink, 0);
  }

  /**
   * Opts into immutable chunk shipping, retaining at least two complete remote generations.
   * Requires an empty prefix, one publisher per prefix and strongly consistent backend listing.
   * Existing constructors retain the legacy full-file format. Updated followers use the same {@link
   * GenerationSync#pull} API; older followers reject the new pointer format.
   *
   * <p>A follower delayed beyond retention retries the latest generation if its source disappears.
   * Its existing local snapshot remains usable. Local generation construction is unchanged. The
   * caller owns the backend. Failures remain visible through {@link #shipFailureCount()}.
   *
   * @param backend destination store
   * @param keyPrefix dedicated remote prefix
   * @param retainGenerations number of complete remote generations to retain, at least two
   * @return asynchronous ordered shipper
   */
  public static GenerationShippingSubscriber incremental(
      StorageBackend backend, String keyPrefix, int retainGenerations) {
    if (retainGenerations < 2) {
      throw new IllegalArgumentException("retainGenerations must be at least two");
    }
    return new GenerationShippingSubscriber(backend, keyPrefix, false, null, retainGenerations);
  }

  /**
   * Opts into immutable chunk shipping with retention controlled by the application. No generation
   * or orphan chunk is deleted automatically. The application calls {@link #pruneBefore(long)}
   * after committing its own descriptors, preserving every generation they still reference. This is
   * for applications whose durable commit can lag several vector commits.
   *
   * <p>The format, single-publisher and backend requirements of {@link #incremental} apply. Use
   * this same subscriber for shipping and cleanup; separate active subscribers for one prefix are
   * unsupported. The caller owns the backend. Without explicit pruning, remote usage grows.
   *
   * @param backend destination store
   * @param keyPrefix dedicated remote prefix
   * @return asynchronous shipper with application-controlled retention
   */
  public static GenerationShippingSubscriber incrementalWithExternalRetention(
      StorageBackend backend, String keyPrefix) {
    return new GenerationShippingSubscriber(backend, keyPrefix, false, null, -1);
  }

  /**
   * Deletes incremental recipes older than {@code oldestRetainedGeneration}, then chunks no
   * remaining recipe references. Requires {@link #incrementalWithExternalRetention}. Runs
   * synchronously, serialized with this subscriber's uploads; failures are thrown to the caller. A
   * retry can finish interrupted cleanup. Remote CURRENT is never changed.
   *
   * <p>The caller must choose a boundary that preserves committed descriptors, pending commits and
   * active remote restores. This method does not discover or lease those references. It may retain
   * only the current generation, as needed after an application has retired all older descriptors.
   * Provider version history and backups are outside this cleanup contract.
   *
   * <p>Cleanup remains available after {@link #close()} stops shipping, provided the caller-owned
   * backend remains open. This lets an application drain uploads, commit its final descriptor and
   * then prune. Cleanup still serializes with any upload finishing during close.
   *
   * @param oldestRetainedGeneration inclusive lower bound for retained generation numbers
   * @throws IllegalStateException unless retention is application-controlled
   * @throws IllegalArgumentException if the boundary is outside the supported generation range
   * @throws IOException if unavailable, corrupt, or the boundary exceeds remote CURRENT
   */
  public void pruneBefore(long oldestRetainedGeneration) throws IOException {
    if (chunkedRetention != -1) {
      throw new IllegalStateException("pruning requires application-controlled retention");
    }
    if (oldestRetainedGeneration < 0
        || oldestRetainedGeneration > FileFormat.MAX_GENERATION_NUMBER) {
      throw new IllegalArgumentException("invalid retention boundary");
    }
    transportLock.lock();
    try {
      ChunkedGenerationTransport.pruneBefore(backend, keyPrefix, oldestRetainedGeneration);
    } finally {
      transportLock.unlock();
    }
  }

  private GenerationShippingSubscriber(
      StorageBackend backend,
      String keyPrefix,
      boolean ownsBackend,
      BiConsumer<Long, Throwable> failureSink,
      int chunkedRetention) {
    this(backend, keyPrefix, ownsBackend, failureSink, chunkedRetention, 0);
  }

  private GenerationShippingSubscriber(
      StorageBackend backend,
      String keyPrefix,
      boolean ownsBackend,
      BiConsumer<Long, Throwable> failureSink,
      int chunkedRetention,
      int fullRetention) {
    this.backend = backend;
    this.keyPrefix = normalizePrefix(keyPrefix);
    this.ownsBackend = ownsBackend;
    this.failureSink = failureSink;
    this.chunkedRetention = chunkedRetention;
    this.fullRetention = fullRetention;
    this.executor =
        Executors.newSingleThreadExecutor(
            r -> {
              Thread t = new Thread(r, "vectors-generation-shipper");
              t.setDaemon(true);
              return t;
            });
  }

  /**
   * Creates a shipper for a replication target URI. Supported schemes:
   *
   * <ul>
   *   <li>{@code file:///abs/dir} — ships to a {@link LocalFileStorageBackend} rooted at the
   *       directory (empty key prefix).
   *   <li>{@code s3://bucket/optional/prefix} — ships to the S3 bucket under {@code
   *       optional/prefix}; region resolves from the {@code aws.region} system property or {@code
   *       AWS_REGION} env var, credentials from the default AWS chain.
   * </ul>
   *
   * <p>The target is an opaque blob store (its bytes are framed with etags), so a follower always
   * materialises generations with {@link GenerationSync#pull} into a clean local root before {@link
   * VectorCollection#refresh()} — it does not open the shipped directory in place.
   *
   * <p>{@code http(s)://} is not supported — there is no HTTP {@link StorageBackend}; pass a custom
   * {@link StorageBackend} to the constructor instead.
   *
   * @throws IllegalArgumentException if the scheme is unsupported or S3 region is unset
   * @throws UncheckedIOException if a {@code file://} backend cannot be created
   */
  public static GenerationShippingSubscriber toUri(String uri) {
    URI parsed = URI.create(uri);
    String scheme = parsed.getScheme();
    if (scheme == null) {
      throw new IllegalArgumentException("replication URI has no scheme: " + uri);
    }
    switch (scheme) {
      case "file" -> {
        Path root = Path.of(parsed.getPath());
        try {
          return new GenerationShippingSubscriber(new LocalFileStorageBackend(root), "", true);
        } catch (IOException e) {
          throw new UncheckedIOException("cannot open file replication target " + root, e);
        }
      }
      case "s3" -> {
        String bucket = parsed.getHost();
        if (bucket == null || bucket.isBlank()) {
          throw new IllegalArgumentException("s3 replication URI has no bucket: " + uri);
        }
        String region = System.getProperty("aws.region", System.getenv("AWS_REGION"));
        if (region == null || region.isBlank()) {
          throw new IllegalArgumentException(
              "s3 replication requires a region via the 'aws.region' system property or AWS_REGION"
                  + " env var");
        }
        String prefix = parsed.getPath() == null ? "" : parsed.getPath();
        return new GenerationShippingSubscriber(
            S3StorageBackend.create(bucket, region), prefix, true);
      }
      default ->
          throw new IllegalArgumentException(
              "unsupported replication scheme '" + scheme + "' (supported: file, s3)");
    }
  }

  @Override
  public void onGenerationCommitted(GenerationCommitEvent event) {
    // Manually constructed events have no collection-owned lifetime to retain.
    onGenerationCommitted(event, () -> {});
  }

  @Override
  public void onGenerationCommitted(GenerationCommitEvent event, Lease lease) {
    var upload = new Upload(event, lease);
    try {
      executor.execute(upload);
    } catch (RuntimeException rejected) {
      lease.close();
      throw rejected;
    }
  }

  private final class Upload implements Runnable {
    private final GenerationCommitEvent event;
    private final Lease lease;

    private Upload(GenerationCommitEvent event, Lease lease) {
      this.event = event;
      this.lease = lease;
    }

    @Override
    public void run() {
      try (lease) {
        shipQuietly(event);
      }
    }

    private void cancel() {
      lease.close();
    }
  }

  private void shipQuietly(GenerationCommitEvent event) {
    try {
      ship(event);
      lastSuccessfullyShippedGeneration.accumulateAndGet(event.generationNumber(), Math::max);
    } catch (Exception e) {
      // A replica that misses this generation will catch up on the next one (CURRENT is
      // monotonic), so log and continue rather than crash the shipping thread. Surface the
      // failure on observable counters and via the optional sink so operators can detect
      // "follower fell behind" without scraping logs.
      shipFailureCount.incrementAndGet();
      lastShipFailure.set(e);
      LOG.log(
          Level.WARNING,
          e,
          () -> "failed to ship generation " + event.generationNumber() + " to " + describe());
      BiConsumer<Long, Throwable> sink = failureSink;
      if (sink != null) {
        try {
          sink.accept(event.generationNumber(), e);
        } catch (Throwable sinkFailure) {
          // A broken sink must not crash the shipping thread; record it so it's still observable.
          shipFailureCount.incrementAndGet();
          lastShipFailure.set(sinkFailure);
          LOG.log(Level.WARNING, sinkFailure, () -> "failureSink threw while reporting a failure");
        }
      }
    }
  }

  /**
   * Number of generations whose shipping (or whose failure-sink invocation) has thrown since this
   * subscriber was constructed. A non-zero value means at least one follower may be missing the
   * corresponding generation; the next successful ship of a later generation will republish {@code
   * CURRENT} and the follower will catch up.
   */
  public long shipFailureCount() {
    return shipFailureCount.get();
  }

  /**
   * Highest generation this subscriber has successfully uploaded and published, or {@code -1}
   * before any success. Includes successful identical retries. Failed or ambiguous attempts do not
   * advance it, even if their requests later reach storage. Automatic retention must also succeed.
   *
   * <p>This is a producer-local observation, not a read of remote CURRENT and not a guarantee that
   * another actor cannot later delete the snapshot. It survives close but not a new subscriber.
   *
   * @return the highest successfully shipped generation, or {@code -1}
   */
  public long lastSuccessfullyShippedGeneration() {
    return lastSuccessfullyShippedGeneration.get();
  }

  /** Most recent throwable from a failed ship, or {@code null} if none has failed. */
  public Throwable lastShipFailure() {
    return lastShipFailure.get();
  }

  private void ship(GenerationCommitEvent event) throws IOException {
    if (chunkedRetention != 0) {
      transportLock.lock();
      try {
        ChunkedGenerationTransport.ship(backend, keyPrefix, event, chunkedRetention);
      } finally {
        transportLock.unlock();
      }
      return;
    }
    var observed = backend.getWithEtag(keyPrefix + FileFormat.CURRENT_FILE);
    byte[] previous = observed == null ? null : observed.value();
    if (previous != null && previous.length != Long.BYTES) {
      throw new IOException("cannot overwrite an incremental store with legacy shipping");
    }
    if (previous != null
        && ByteBuffer.wrap(previous).order(ByteOrder.LITTLE_ENDIAN).getLong()
            > event.generationNumber()) {
      throw new IOException("cannot publish a generation older than remote CURRENT");
    }
    String genDirName = fileName(event.generationDir());
    List<Path> files = new ArrayList<>();
    try (Stream<Path> s = Files.list(event.generationDir())) {
      s.filter(Files::isRegularFile).forEach(files::add);
    }
    // Reserve the immutable manifest before any payload, so a conflicting retry cannot add or
    // replace files of an already-published generation. CURRENT remains the completion boundary.
    files.sort(
        java.util.Comparator.comparing(
            file -> fileName(file).equals(FileFormat.MANIFEST_FILE) ? "" : fileName(file)));
    // Ship all payload files first ...
    for (Path file : files) {
      byte[] bytes = Files.readAllBytes(file);
      GenerationPublication.immutable(
          backend, keyPrefix + genDirName + "/" + fileName(file), bytes);
    }
    // ... then publish CURRENT last, so a follower never observes a partial generation.
    byte[] current =
        ByteBuffer.allocate(Long.BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
            .putLong(event.generationNumber())
            .array();
    GenerationPublication.current(backend, keyPrefix + FileFormat.CURRENT_FILE, current, observed);
    if (fullRetention > 0) {
      FullGenerationRetention.prune(backend, keyPrefix, event.generationNumber(), fullRetention);
    }
  }

  private String describe() {
    return backend.getClass().getSimpleName() + "[" + keyPrefix + "]";
  }

  /** Last path element as a string; never null for a generation directory or its files. */
  private static String fileName(Path path) {
    Path name = path.getFileName();
    if (name == null) {
      throw new IllegalArgumentException("path has no file name: " + path);
    }
    return name.toString();
  }

  /**
   * Stops the shipping thread (waiting briefly for in-flight uploads) and, if this subscriber
   * created the backend via {@link #toUri}, closes it.
   */
  @Override
  public void close() {
    executor.shutdown();
    try {
      if (!executor.awaitTermination(30, TimeUnit.SECONDS)) {
        cancelQueuedUploads();
      }
    } catch (InterruptedException e) {
      cancelQueuedUploads();
      Thread.currentThread().interrupt();
    }
    if (ownsBackend && backend instanceof Closeable c) {
      try {
        c.close();
      } catch (IOException e) {
        LOG.log(Level.WARNING, e, () -> "failed to close replication backend " + describe());
      }
    }
  }

  private void cancelQueuedUploads() {
    for (Runnable queued : executor.shutdownNow()) {
      if (queued instanceof GenerationShippingSubscriber.Upload upload) {
        upload.cancel();
      }
    }
  }

  private static String normalizePrefix(String prefix) {
    if (prefix == null || prefix.isEmpty() || prefix.equals("/")) {
      return "";
    }
    String p = prefix.startsWith("/") ? prefix.substring(1) : prefix;
    return p.endsWith("/") ? p : p + "/";
  }
}
