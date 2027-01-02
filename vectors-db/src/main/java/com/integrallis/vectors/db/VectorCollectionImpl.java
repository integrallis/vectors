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
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.core.VectorUtil;
import com.integrallis.vectors.core.filter.Filter;
import com.integrallis.vectors.db.cache.QvCache;
import com.integrallis.vectors.db.cache.QvCacheKey;
import com.integrallis.vectors.db.filter.FilterExecutor;
import com.integrallis.vectors.db.id.IdMapper;
import com.integrallis.vectors.db.id.InMemoryIdMapper;
import com.integrallis.vectors.db.index.CuVsBruteForceAdapter;
import com.integrallis.vectors.db.index.CuVsCagraAdapter;
import com.integrallis.vectors.db.index.FlatScanAdapter;
import com.integrallis.vectors.db.index.HnswIndexAdapter;
import com.integrallis.vectors.db.index.IndexSpi;
import com.integrallis.vectors.db.index.IvfFlatAdapter;
import com.integrallis.vectors.db.index.IvfPqAdapter;
import com.integrallis.vectors.db.index.MappedFlatScanAdapter;
import com.integrallis.vectors.db.index.QuantizedFlatScanAdapter;
import com.integrallis.vectors.db.index.QuantizedOnlyScanAdapter;
import com.integrallis.vectors.db.index.VamanaIndexAdapter;
import com.integrallis.vectors.db.internal.StagingBuffer;
import com.integrallis.vectors.db.metadata.InMemoryMetadataStore;
import com.integrallis.vectors.db.metadata.MetadataStore;
import com.integrallis.vectors.db.storage.Checksums;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.GenerationDirectory;
import com.integrallis.vectors.db.storage.HnswGraphCodec;
import com.integrallis.vectors.db.storage.HnswTreeCodec;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.db.storage.MappedHnswIndexAdapter;
import com.integrallis.vectors.db.storage.MappedIdMapper;
import com.integrallis.vectors.db.storage.MappedIvfFlatAdapter;
import com.integrallis.vectors.db.storage.MappedIvfPqAdapter;
import com.integrallis.vectors.db.storage.MappedMetadataStore;
import com.integrallis.vectors.db.storage.MappedVamanaPagedIndexAdapter;
import com.integrallis.vectors.db.storage.MemorySegmentRandomAccessVectors;
import com.integrallis.vectors.db.storage.MemorySegmentVectors;
import com.integrallis.vectors.db.storage.PagedVamanaTopology;
import com.integrallis.vectors.db.storage.QuantizedVectorsCodec;
import com.integrallis.vectors.db.storage.SegmentedPayload;
import com.integrallis.vectors.db.storage.TombstoneCodec;
import com.integrallis.vectors.db.storage.VamanaGraphCodec;
import com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder;
import com.integrallis.vectors.hnsw.HnswGraph;
import com.integrallis.vectors.hnsw.HnswGraphMerger;
import com.integrallis.vectors.hnsw.InMemoryVectors;
import com.integrallis.vectors.ivf.IvfBuildParams;
import com.integrallis.vectors.ivf.IvfIndex;
import com.integrallis.vectors.ivf.SegmentIvfVectors;
import com.integrallis.vectors.quantization.ArrayVectorDataset;
import com.integrallis.vectors.quantization.BinaryMode;
import com.integrallis.vectors.quantization.BinaryQuantizer;
import com.integrallis.vectors.quantization.CompressedVectors;
import com.integrallis.vectors.quantization.ExtendedRaBitQuantizer;
import com.integrallis.vectors.quantization.Fp16Quantizer;
import com.integrallis.vectors.quantization.NVQuantizer;
import com.integrallis.vectors.quantization.ProductQuantizer;
import com.integrallis.vectors.quantization.Quantizer;
import com.integrallis.vectors.quantization.RaBitQuantizer;
import com.integrallis.vectors.quantization.ScalarBits;
import com.integrallis.vectors.quantization.ScalarQuantizer;
import com.integrallis.vectors.quantization.TurboQuantizer;
import com.integrallis.vectors.quantization.VectorDataset;
import com.integrallis.vectors.storage.memory.AlignmentUtil;
import com.integrallis.vectors.vamana.VamanaGraph;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.IntPredicate;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * {@link VectorCollection} implementation with tombstone-based deletion, upsert, compact, and a
 * volatile-snapshot publication model with dual in-memory / mmap-backed persistence.
 *
 * <p><b>Concurrency model.</b> All live state is packed into an immutable {@link Generation} (plain
 * class, not record, so it can carry an {@link AtomicInteger} refcount). On every read path the
 * caller:
 *
 * <ol>
 *   <li>does a single volatile read of {@link #generation}
 *   <li>acquires a refcount on that snapshot ({@link Generation#acquire()})
 *   <li>uses the snapshot for the entire call
 *   <li>releases the refcount in a {@code finally} block
 * </ol>
 *
 * <p><b>Tombstone semantics.</b> Deletes flip a bit in the generation's tombstone {@link BitSet} —
 * no ordinal reuse, no ANN graph modification, no quantized code modification. Tombstoned ordinals
 * retain their original vectors in the ANN index so graph traversal preserves the geometry of
 * existing edges. Search results skip tombstoned ordinals via a post-visit tombstone check — not by
 * replacing their vector content. {@link #compact()} is the explicit escape hatch — rebuilds from
 * scratch with dense ordinals.
 */
final class VectorCollectionImpl implements VectorCollection {

  /**
   * The HNSW graph this process built on its last commit, kept so the next commit appends onto real
   * neighbour scores. {@link HnswGraphCodec} stores node ids without scores, so reading the
   * committed generation back would force an O(N·M) rescore on every commit. Written and read under
   * the writer lock, and cleared whenever the live generation stops being this graph's successor.
   */
  private HnswGraph writerGraph;

  /**
   * Per-node locks and workers for graph insertion, owned by the collection rather than the commit.
   *
   * <p>Insertion needs one lock per node and a pool of threads. Allocating them per commit made an
   * ingest create a lock for every live node and a fresh pool on every commit — work proportional
   * to the collection, repeated. They are grown with {@link #writerGraph} and closed with the
   * collection.
   */
  private java.util.concurrent.locks.ReentrantLock[] writerLocks;

  private ExecutorService writerGraphExecutor;

  private static final Logger LOGGER = Logger.getLogger(VectorCollectionImpl.class.getName());

  /**
   * Immutable snapshot of the collection's searchable state plus a per-generation refcount.
   * Published via a single volatile write from {@link #commit}. Readers capture one volatile
   * reference, acquire a refcount on it, and use it for the full call.
   */
  private static final class Generation {
    final IndexSpi spi;
    final boolean supportsPreFilter;
    final IdMapper idMapper;
    final MetadataStore metadataStore;
    final int physicalCount;
    final BitSet tombstones;
    final long generationNumber;

    /**
     * Cached {@code physicalCount - tombstones.cardinality()}. A {@link Generation} is an immutable
     * snapshot once published (its {@code tombstones} bitset is never mutated after construction),
     * so the live count is invariant; computing {@link BitSet#cardinality()} once here avoids an
     * O(words) scan on every {@link #liveCount()} call (hot on the search path — filter expansion
     * and diagnostics both call it).
     */
    final int liveCount;

    /** Shared arena owning all mmap'd files for this generation; {@code null} in in-memory mode. */
    final Arena arena;

    /** Absolute path to the {@code gen-NNNN/} directory; {@code null} in in-memory mode. */
    final Path directory;

    /** Zero-copy view of {@code vectors.bin}; {@code null} in in-memory mode. */
    final MemorySegmentVectors mappedVectors;

    private final AtomicInteger refs = new AtomicInteger(1);

    Generation(
        IndexSpi spi,
        IdMapper idMapper,
        MetadataStore metadataStore,
        int physicalCount,
        BitSet tombstones,
        long generationNumber,
        Arena arena,
        Path directory,
        MemorySegmentVectors mappedVectors) {
      this.spi = spi;
      this.supportsPreFilter =
          spi instanceof HnswIndexAdapter
              || spi instanceof MappedHnswIndexAdapter
              || spi instanceof VamanaIndexAdapter
              || spi instanceof MappedVamanaPagedIndexAdapter;
      this.idMapper = idMapper;
      this.metadataStore = metadataStore;
      this.physicalCount = physicalCount;
      this.tombstones = tombstones;
      this.liveCount = physicalCount - tombstones.cardinality();
      this.generationNumber = generationNumber;
      this.arena = arena;
      this.directory = directory;
      this.mappedVectors = mappedVectors;
    }

    int liveCount() {
      return liveCount;
    }

    boolean acquire() {
      while (true) {
        int c = refs.get();
        if (c <= 0) {
          return false;
        }
        if (refs.compareAndSet(c, c + 1)) {
          return true;
        }
      }
    }

    void release() {
      int c = refs.decrementAndGet();
      if (c == 0) {
        closeResources();
      }
    }

    /** Current reference count (>0 while readers hold this generation; 0 once fully released). */
    int refCount() {
      return refs.get();
    }

    private void closeResources() {
      try {
        spi.close();
      } catch (Exception e) {
        LOGGER.log(
            Level.WARNING,
            e,
            () ->
                "SPI close failed for generation "
                    + generationNumber
                    + "; continuing to"
                    + " release arena");
      }
      if (arena != null) {
        arena.close();
      }
    }
  }

  /**
   * {@link GenerationDirectory.GenerationSource} backed by pre-built byte images for each of the
   * generation's data files.
   */
  private static final class BufferedGenerationSource
      implements GenerationDirectory.GenerationSource {
    private final byte[] vectorsBytes;
    private final byte[] idmapBytes;
    private final byte[] metadataBytes;
    private final byte[] graphBytes;
    private final byte[] quantizedBytes;
    private final byte[] tombstonesBytes;

    /** graph-tree.bin for an HNSW graph (#294), or null to publish none. */
    private byte[] graphTreeBytes;

    /** Set when vectors.bin is streamed instead of buffered; then {@code vectorsBytes} is null. */
    private final SuccessorVectors streamingVectors;

    /**
     * Set when metadata.bin is streamed instead of buffered; then {@code metadataBytes} is null.
     */
    private final MappedMetadataStore.Writer.Image streamingMetadata;

    BufferedGenerationSource(
        byte[] vectorsBytes,
        byte[] idmapBytes,
        byte[] metadataBytes,
        byte[] graphBytes,
        byte[] quantizedBytes,
        byte[] tombstonesBytes) {
      this(
          vectorsBytes,
          idmapBytes,
          metadataBytes,
          graphBytes,
          quantizedBytes,
          tombstonesBytes,
          null,
          null);
    }

    BufferedGenerationSource(
        byte[] vectorsBytes,
        byte[] idmapBytes,
        byte[] metadataBytes,
        byte[] graphBytes,
        byte[] quantizedBytes,
        byte[] tombstonesBytes,
        SuccessorVectors streamingVectors,
        MappedMetadataStore.Writer.Image streamingMetadata) {
      this.streamingVectors = streamingVectors;
      this.streamingMetadata = streamingMetadata;
      this.vectorsBytes = vectorsBytes;
      this.idmapBytes = idmapBytes;
      this.metadataBytes = metadataBytes;
      this.graphBytes = graphBytes;
      this.quantizedBytes = quantizedBytes;
      this.tombstonesBytes = tombstonesBytes;
    }

    @Override
    public void writeVectors(Path destination) throws IOException {
      if (streamingVectors != null) {
        streamingVectors.writeTo(destination);
        return;
      }
      MappedIdMapper.Writer.writeBytesAndFsync(destination, vectorsBytes);
    }

    @Override
    public void writeIdmap(Path destination) throws IOException {
      MappedIdMapper.Writer.writeBytesAndFsync(destination, idmapBytes);
    }

    @Override
    public void writeMetadata(Path destination) throws IOException {
      if (streamingMetadata != null) {
        streamingMetadata.writeTo(destination);
        return;
      }
      MappedMetadataStore.Writer.writeBytesAndFsync(destination, metadataBytes);
    }

    @Override
    public void writeGraph(Path destination) throws IOException {
      if (graphBytes == null || graphBytes.length == 0) {
        throw new IOException(
            "BufferedGenerationSource.writeGraph invoked with no graph bytes (did the caller"
                + " forget to pass HnswGraphCodec.encode / VamanaGraphCodec.encode through the"
                + " constructor?)");
      }
      MappedIdMapper.Writer.writeBytesAndFsync(destination, graphBytes);
    }

    /** Attaches the reachability tree of the graph this source writes. */
    BufferedGenerationSource graphTree(byte[] bytes) {
      this.graphTreeBytes = bytes;
      return this;
    }

    @Override
    public boolean hasGraphTree() {
      return graphTreeBytes != null;
    }

    @Override
    public void writeGraphTree(Path destination) throws IOException {
      MappedIdMapper.Writer.writeBytesAndFsync(destination, graphTreeBytes);
    }

    @Override
    public void writeQuantized(Path destination) throws IOException {
      if (quantizedBytes == null || quantizedBytes.length == 0) {
        throw new IOException(
            "BufferedGenerationSource.writeQuantized invoked with no quantized bytes (did the"
                + " caller forget to pass QuantizedVectorsCodec.encode through the constructor?)");
      }
      MappedIdMapper.Writer.writeBytesAndFsync(destination, quantizedBytes);
    }

    @Override
    public void writeTombstones(Path destination) throws IOException {
      if (tombstonesBytes == null || tombstonesBytes.length == 0) {
        throw new IOException(
            "BufferedGenerationSource.writeTombstones invoked with no tombstones bytes");
      }
      MappedIdMapper.Writer.writeBytesAndFsync(destination, tombstonesBytes);
    }
  }

  // Volatile, not final: an inherited HNSW seed follows the newest generation opened or refreshed
  // (#231). Replaced only under the writer lock.
  private volatile VectorCollectionConfig config;

  /**
   * #A: whether vectors are L2-unit-normalized at ingest/search so the index scores them with
   * {@link SimilarityFunction#DOT_PRODUCT} instead of the true COSINE kernel. Initialized from
   * {@link VectorCollectionConfig#normalizeForCosine()} for a fresh collection; for a reopened
   * persistent collection it is overridden in {@link #bootstrapPersistent(Path)} from the recovered
   * manifest's {@code vectorsNormalized} flag so the reopened collection honors however the on-disk
   * vectors were actually written. Assigned once during construction (before the initial {@code
   * generation} is published) and never mutated afterward, so it is safe to read lock-free.
   */
  private boolean normalizeForCosine;

  private final ReentrantLock writerLock = new ReentrantLock();

  /**
   * Maximum wait for {@link #writerLock} on user-facing write/commit paths. A bare {@code lock()}
   * would block forever on a stalled fsync or a blocking {@link GenerationSubscriber}; this bound
   * surfaces the stall as a {@link WriterLockTimeoutException} so callers can fail loudly. Mutable
   * for tests via {@link #setWriterLockTimeoutMillisForTesting}; otherwise effectively constant.
   */
  private volatile long writerLockTimeoutMillis = DEFAULT_WRITER_LOCK_TIMEOUT_MILLIS;

  private static final long DEFAULT_WRITER_LOCK_TIMEOUT_MILLIS = 60_000L;

  /** Shorter bound for the background compaction daemon — it can simply skip a tick on stall. */
  private static final long PRUNE_LOCK_TIMEOUT_MILLIS = 1_000L;

  /** Shorter bound for {@link #close()} so a wedged writer can't block JVM shutdown forever. */
  private static final long CLOSE_LOCK_TIMEOUT_MILLIS = 5_000L;

  /**
   * Per-thread scratch for cosine-normalized queries. Eliminates the per-search {@code
   * request.query().clone()} allocation when {@link #normalizeForCosine} is true. Sized lazily to
   * the largest dimension seen on this thread; overwritten on every call, which is safe because the
   * normalized query is consumed synchronously and never escapes the search method.
   */
  private static final ThreadLocal<float[]> QUERY_NORMALIZE_SCRATCH = new ThreadLocal<>();

  /** Staging buffer, guarded exclusively by {@link #writerLock}. */
  private final StagingBuffer staging = new StagingBuffer();

  /**
   * Current searchable generation; {@code null} once the collection is closed. Published via
   * volatile write from {@link #commit} and {@link #close}.
   */
  private volatile Generation generation;

  /**
   * Next generation number to write. Guarded by {@link #writerLock}. Advances unconditionally after
   * a successful write.
   */
  private long nextGenerationNumber;

  /**
   * Test-only hook. When non-null, {@link #openGeneration} throws this {@link IOException} instead
   * of opening the generation directory.
   */
  volatile IOException openGenerationFailureHook;

  /** QVCache — never null; {@link QvCache#DISABLED} when caching is off. */
  private final QvCache queryCache;

  /** Returns the active query cache (test / monitoring access). */
  public QvCache queryCache() {
    return queryCache;
  }

  /** Post-commit replication subscribers (P3.1); empty when replication is not configured. */
  private final java.util.List<GenerationSubscriber> subscribers;

  // Background compaction (I.6): when intervalMillis > 0 on a persistent collection, a daemon
  // reclaims retired generation directories that fall outside the retention window and are no
  // longer referenced by any in-flight reader. 0 = disabled (default).
  private final long compactionIntervalMillis;
  private final int retainGenerations;

  /**
   * Retired persistent generations awaiting on-disk reclamation; guarded by {@link #writerLock}.
   */
  private final java.util.List<Generation> retiredGenerations = new java.util.ArrayList<>();

  /** Compaction daemon; {@code null} unless background compaction is enabled. */
  private final java.util.concurrent.ScheduledExecutorService compactionExecutor;

  VectorCollectionImpl(VectorCollectionConfig config) {
    this(config, QvCache.DISABLED, java.util.List.of());
  }

  VectorCollectionImpl(VectorCollectionConfig config, QvCache cache) {
    this(config, cache, java.util.List.of());
  }

  VectorCollectionImpl(
      VectorCollectionConfig config,
      QvCache cache,
      java.util.List<GenerationSubscriber> subscribers) {
    this(config, cache, subscribers, 0L, VectorCollectionBuilder.DEFAULT_RETAIN_GENERATIONS);
  }

  VectorCollectionImpl(
      VectorCollectionConfig config,
      QvCache cache,
      java.util.List<GenerationSubscriber> subscribers,
      long compactionIntervalMillis,
      int retainGenerations) {
    this.config = Objects.requireNonNull(config, "config must not be null");
    // #A: default from config; bootstrapPersistent() overrides from the recovered manifest so a
    // reopened collection matches however its on-disk vectors were written.
    this.normalizeForCosine = config.normalizeForCosine();
    this.queryCache = Objects.requireNonNull(cache, "cache must not be null");
    this.subscribers = java.util.List.copyOf(subscribers);
    this.compactionIntervalMillis = compactionIntervalMillis;
    this.retainGenerations = Math.max(1, retainGenerations);
    if (config.storageRoot() == null) {
      this.generation = bootstrapInMemory();
      this.nextGenerationNumber = 0L;
    } else {
      try {
        this.generation = bootstrapPersistent(config.storageRoot());
        this.nextGenerationNumber = this.generation.generationNumber + 1L;
      } catch (IOException e) {
        throw new UncheckedIOException(
            "Failed to open persistent collection at " + config.storageRoot(), e);
      }
    }
    // Start the compaction daemon only for a persistent collection with a positive interval.
    if (config.storageRoot() != null && compactionIntervalMillis > 0L) {
      this.compactionExecutor =
          java.util.concurrent.Executors.newSingleThreadScheduledExecutor(
              r -> {
                Thread t = new Thread(r, "vectors-compaction");
                t.setDaemon(true);
                return t;
              });
      this.compactionExecutor.scheduleWithFixedDelay(
          this::pruneRetiredGenerationsQuietly,
          compactionIntervalMillis,
          compactionIntervalMillis,
          java.util.concurrent.TimeUnit.MILLISECONDS);
    } else {
      this.compactionExecutor = null;
    }
  }

  // ---------------------------------------------------------------------------
  // Bootstrap (constructor helpers)
  // ---------------------------------------------------------------------------

  private Generation bootstrapInMemory() {
    IndexSpi emptySpi = newInMemoryAdapter();
    emptySpi.build(new float[0][], indexMetric());
    return new Generation(
        emptySpi,
        new InMemoryIdMapper(),
        new InMemoryMetadataStore(),
        0,
        new BitSet(),
        0L,
        null,
        null,
        null);
  }

  /**
   * #A: the similarity function the index is actually built/searched with. Returns {@link
   * SimilarityFunction#DOT_PRODUCT} when {@link #normalizeForCosine} (stored vectors are unit
   * length, so dot equals cosine), otherwise the collection's true {@code config.metric()}. Every
   * index build/adapter/decode site uses this; public metric reporting still uses {@code
   * config.metric()} (the true metric, e.g. COSINE).
   */
  private SimilarityFunction indexMetric() {
    return normalizeForCosine ? SimilarityFunction.DOT_PRODUCT : config.metric();
  }

  /**
   * #A: returns a Document whose vector is an isolated copy of the input. When {@link
   * #normalizeForCosine} the copy is L2-unit-normalised (zero-norm vectors are left as-is).
   * Otherwise the copy is unmodified. Applied at the single ingest choke point so callers are free
   * to mutate their original arrays while the stored version remains isolated.
   */
  private Document maybeNormalizeForCosine(Document doc) {
    if (doc.vector() == null) {
      return doc;
    }
    float[] copy = doc.vector().clone();
    if (normalizeForCosine) {
      VectorUtil.l2normalize(copy, false);
    }
    return withIngestedVector(doc, copy);
  }

  /**
   * Whether this collection holds a content hash that is not the SHA-256 of its document's stored
   * text: one supplied for content kept elsewhere, or one covering an embedding recipe's prefix.
   * Such a hash cannot be re-derived on read, so once this is set {@code metadata.bin} is written
   * in the version that stores hashes ({@link FileFormat#VERSION_METADATA_WITH_HASHES}); until then
   * the version 1 file is written, byte for byte as before. It only ever turns on: at ingest
   * ({@link #withIngestedVector}) or when a generation that already stores hashes is opened.
   */
  private volatile boolean storeContentHashes;

  /**
   * {@code doc} with {@code vector} in place of its own, keeping the hash the caller gave it
   * (#216).
   *
   * <p>Telling a supplied hash from a derived one would normally mean hashing the text a second
   * time. It does not here, because this method always rebuilt the document through the constructor
   * that derives the hash: that derivation is the comparison. So an ordinary document costs exactly
   * what it did, and once the collection is known to hold supplied hashes the hash is passed
   * through and nothing is derived at all.
   */
  private Document withIngestedVector(Document doc, float[] vector) {
    if (storeContentHashes) {
      return new Document(doc.id(), vector, doc.text(), doc.metadata(), doc.contentHash());
    }
    Document derived = new Document(doc.id(), vector, doc.text(), doc.metadata());
    if (Objects.equals(derived.contentHash(), doc.contentHash())) {
      return derived;
    }
    storeContentHashes = true;
    return new Document(doc.id(), vector, doc.text(), doc.metadata(), doc.contentHash());
  }

  private IndexSpi newInMemoryAdapter() {
    return switch (config.indexType()) {
      case FLAT -> new FlatScanAdapter();
      case HNSW -> {
        VectorCollectionConfig.HnswParams p = config.hnswParams();
        yield new HnswIndexAdapter(
            p.m(), p.efConstruction(), p.threads(), p.seed(), p.deterministicParallel());
      }
      case VAMANA -> {
        VectorCollectionConfig.VamanaParams p = config.vamanaParams();
        yield new VamanaIndexAdapter(
            p.maxDegree(), p.searchListSize(), p.alpha(), p.seed(), p.threads());
      }
      case IVF_FLAT -> {
        VectorCollectionConfig.IvfParams p = config.ivfParams();
        yield new IvfFlatAdapter(
            p.k(), p.nprobe(), p.maxIter(), p.gamma(), p.soar(), p.seed(), p.harmonyKeyDims());
      }
      case IVF_PQ -> {
        VectorCollectionConfig.IvfPqParams p = config.ivfPqParams();
        yield new IvfPqAdapter(
            p.k(),
            p.nprobe(),
            p.maxIter(),
            p.gamma(),
            p.soar(),
            p.seed(),
            p.pqSubspaces(),
            p.pqClusters(),
            p.pqAnisotropicThreshold(),
            p.rescoreFactor());
      }
      case CUVS_BRUTEFORCE ->
          new CuVsBruteForceAdapter(
              (VectorCollectionConfig.CuVsParams.BruteForce) config.cuvsParams());
      case CUVS_CAGRA ->
          new CuVsCagraAdapter((VectorCollectionConfig.CuVsParams.Cagra) config.cuvsParams());
    };
  }

  private Generation bootstrapPersistent(Path storageRoot) throws IOException {
    byte[] emptyIdmap = MappedIdMapper.Writer.toBytes(List.of());
    byte[] emptyMetadata = MappedMetadataStore.Writer.toBytes(List.of());
    byte[] emptyVectors = new byte[0];
    Manifest bootstrap =
        Manifest.build(
            config,
            0L,
            0L,
            (long) emptyVectors.length,
            Checksums.ofBytes(emptyVectors),
            (long) emptyMetadata.length,
            Checksums.ofBytes(emptyMetadata),
            (long) emptyIdmap.length,
            Checksums.ofBytes(emptyIdmap),
            0L,
            0L,
            0L,
            0L);
    GenerationDirectory.GenerationSource bootstrapSource =
        new BufferedGenerationSource(emptyVectors, emptyIdmap, emptyMetadata, null, null, null);

    GenerationDirectory.RecoveryResult rr =
        GenerationDirectory.recover(storageRoot, bootstrapSource, bootstrap);
    // #A: restore the normalize/DOT-scoring decision from the recovered manifest BEFORE any index
    // adapter is built in openGeneration(), so a reopened collection honors however its on-disk
    // vectors.bin was actually written (rather than whatever the reopening builder happened to
    // pass). For a fresh collection this equals config.normalizeForCosine() by construction.
    this.normalizeForCosine = rr.manifest().vectorsNormalized();
    adoptRecordedHnswSeed(rr.manifest());
    return openGeneration(rr.generationDir(), rr.manifest());
  }

  /**
   * Adopts the HNSW seed a generation recorded, unless the builder set one explicitly. Without this
   * a follower opened before its first pull would stamp the default seed onto its next commit and
   * drop the seed the leader shipped.
   */
  private void adoptRecordedHnswSeed(Manifest manifest) {
    if (manifest.hnswSeed().isPresent()) {
      this.config = config.withInheritedHnswSeed(manifest.hnswSeed().getAsLong());
    }
  }

  private Generation openGeneration(Path genDir, Manifest manifest) throws IOException {
    return openGeneration(genDir, manifest, null);
  }

  /**
   * Opens a generation, optionally reusing an HNSW graph this process already holds in memory.
   *
   * <p>Passing {@code prebuiltGraph} skips reading {@code graph.bin} back and decoding it — the
   * commit that just wrote those bytes still holds the graph they were encoded from, and a decode
   * is O(N·M) plus the file read. {@code null} means read from disk, which is what a reopen or a
   * refresh does.
   */
  private Generation openGeneration(Path genDir, Manifest manifest, HnswGraph prebuiltGraph)
      throws IOException {
    IOException injected = openGenerationFailureHook;
    if (injected != null) {
      throw injected;
    }
    Arena arena = Arena.ofShared();
    try {
      // physicalCount = liveCount + tombstoneCount (liveCount in the manifest is the count of
      // non-tombstoned vectors)
      int physicalCount = Math.toIntExact(manifest.liveCount() + manifest.tombstoneCount());

      // A quantized-only generation has no full-precision vectors: quantized.bin is the index.
      // Read from the manifest rather than the config so a collection opened with default settings
      // cannot mistake one for an ordinary generation whose vectors.bin failed to load.
      boolean quantizedOnly =
          manifest.vectorsBinLength() == 0L
              && manifest.quantizedBinLength() > 0L
              && physicalCount > 0;
      MemorySegmentVectors mapped =
          quantizedOnly
              ? null
              : manifest.segmentedPayloads()
                  ? MemorySegmentVectors.openSegmented(
                      genDir.resolve(FileFormat.VECTORS_FILE),
                      physicalCount,
                      manifest.dimension(),
                      arena)
                  : MemorySegmentVectors.open(
                      genDir.resolve(FileFormat.VECTORS_FILE),
                      physicalCount,
                      manifest.dimension(),
                      arena);
      IdMapper idMapper = MappedIdMapper.open(genDir.resolve(FileFormat.IDMAP_FILE), arena);
      MappedMetadataStore metadataStore =
          manifest.segmentedPayloads()
              ? MappedMetadataStore.openSegmented(genDir.resolve(FileFormat.METADATA_FILE), arena)
              : MappedMetadataStore.open(genDir.resolve(FileFormat.METADATA_FILE), arena);
      if (metadataStore.storesContentHashes()) {
        // This generation holds hashes that cannot be re-derived; the next commit must store them
        // too or they are gone.
        storeContentHashes = true;
      }

      // Load tombstones if present.
      BitSet tombstones;
      if (manifest.tombstonesBinLength() > 0L) {
        byte[] tombstonesBytes =
            java.nio.file.Files.readAllBytes(genDir.resolve(FileFormat.TOMBSTONES_FILE));
        tombstones = TombstoneCodec.decode(tombstonesBytes);
      } else {
        tombstones = new BitSet();
      }

      IndexSpi spi =
          quantizedOnly
              ? null
              : switch (manifest.indexType()) {
                case FLAT -> new MappedFlatScanAdapter(mapped, indexMetric());
                case HNSW ->
                    manifest.graphBinLength() > 0L
                        ? openHnswAdapter(genDir, manifest, mapped, prebuiltGraph)
                        : new MappedFlatScanAdapter(mapped, indexMetric());
                case VAMANA ->
                    manifest.graphBinLength() > 0L
                        ? openVamanaAdapter(genDir, manifest, mapped, arena)
                        : new MappedFlatScanAdapter(mapped, indexMetric());
                case IVF_FLAT ->
                    manifest.graphBinLength() > 0L
                        ? openIvfFlatAdapter(genDir, manifest, mapped)
                        : new MappedFlatScanAdapter(mapped, indexMetric());
                case IVF_PQ ->
                    manifest.graphBinLength() > 0L
                        ? openIvfPqAdapter(genDir, manifest, mapped)
                        : new MappedFlatScanAdapter(mapped, indexMetric());
                case CUVS_BRUTEFORCE, CUVS_CAGRA ->
                    throw new UnsupportedOperationException(
                        "CUVS_* index types do not support persistent storage yet: "
                            + manifest.indexType());
              };

      if (manifest.quantizedBinLength() > 0L) {
        byte[] quantizedBytes =
            java.nio.file.Files.readAllBytes(genDir.resolve(FileFormat.QUANTIZED_FILE));
        try {
          CompressedVectors compressed = QuantizedVectorsCodec.decode(quantizedBytes);
          if (compressed.size() != physicalCount
              || compressed.dimension() != manifest.dimension()) {
            int compressedSize = compressed.size();
            int compressedDimension = compressed.dimension();
            compressed.close();
            throw new IOException(
                "quantized.bin shape "
                    + compressedSize
                    + "x"
                    + compressedDimension
                    + " does not match manifest shape "
                    + physicalCount
                    + "x"
                    + manifest.dimension());
          }
          if (quantizedOnly) {
            spi = new QuantizedOnlyScanAdapter(compressed, indexMetric());
          } else if (spi instanceof MappedFlatScanAdapter fa) {
            spi = new QuantizedFlatScanAdapter(fa, fa, indexMetric(), compressed);
          } else if (spi instanceof MappedHnswIndexAdapter ha) {
            ha.enableQuantization(compressed);
          } else if (spi instanceof MappedVamanaPagedIndexAdapter vp) {
            vp.enableQuantization(compressed);
          }
        } catch (IOException qe) {
          throw new IOException(
              "Failed to decode quantized.bin for generation " + manifest.generationNumber(), qe);
        }
      }

      return new Generation(
          spi,
          idMapper,
          metadataStore,
          physicalCount,
          tombstones,
          manifest.generationNumber(),
          arena,
          genDir,
          mapped);
    } catch (Exception e) {
      try {
        arena.close();
      } catch (Exception suppressed) {
        e.addSuppressed(suppressed);
      }
      if (e instanceof IOException io) {
        throw io;
      }
      throw new IOException("Failed to open generation at " + genDir, e);
    }
  }

  private IndexSpi openHnswAdapter(
      Path genDir, Manifest manifest, MemorySegmentVectors mapped, HnswGraph prebuiltGraph)
      throws IOException {
    Path graphFile = genDir.resolve(FileFormat.GRAPH_FILE);
    if (manifest.graphBinLength() <= 0L) {
      throw new IOException(
          "HNSW generation " + manifest.generationNumber() + " has no graph.bin recorded");
    }
    HnswGraph graph;
    long physicalCount = manifest.liveCount() + manifest.tombstoneCount();
    if (prebuiltGraph != null && prebuiltGraph.size() == physicalCount) {
      graph = prebuiltGraph; // already in memory, and with real neighbour scores
    } else {
      graph = HnswGraphCodec.decode(java.nio.file.Files.readAllBytes(graphFile));
      restoreReachabilityTree(genDir, manifest, graph);
    }
    MemorySegmentRandomAccessVectors vectors = new MemorySegmentRandomAccessVectors(mapped);
    return new MappedHnswIndexAdapter(graph, vectors, indexMetric());
  }

  /**
   * Installs the reachability tree persisted beside graph.bin, so the next append extends the graph
   * exactly as the process that wrote it would have (#294). A missing file (data written before it
   * existed) or one that fails a check leaves the graph without a tree: its first append derives
   * one, as before, and the generation that append publishes carries a fresh file. An untrustworthy
   * file is logged, never fatal: the tree can always be rebuilt from the graph.
   */
  private static void restoreReachabilityTree(Path genDir, Manifest manifest, HnswGraph graph) {
    Path treeFile = genDir.resolve(FileFormat.GRAPH_TREE_FILE);
    if (!java.nio.file.Files.isRegularFile(treeFile)) {
      return;
    }
    String problem;
    try {
      int[] parents =
          HnswTreeCodec.decode(
              java.nio.file.Files.readAllBytes(treeFile),
              graph.size(),
              graph.entryNode(),
              manifest.graphBinLength(),
              manifest.graphBinCrc32());
      if (graph.restoreReachabilityParents(parents)) {
        return;
      }
      problem = "its parents do not form a reachability tree of graph.bin";
    } catch (IOException e) {
      problem = e.getMessage();
    }
    String reason = problem;
    LOGGER.warning(
        () ->
            "ignoring "
                + treeFile
                + " ("
                + reason
                + "); the next append derives the reachability tree instead");
  }

  private IndexSpi openVamanaAdapter(
      Path genDir, Manifest manifest, MemorySegmentVectors mapped, Arena arena) throws IOException {
    Path graphFile = genDir.resolve(FileFormat.GRAPH_FILE);
    if (manifest.graphBinLength() <= 0L) {
      throw new IOException(
          "VAMANA generation " + manifest.generationNumber() + " has no graph.bin recorded");
    }
    // Map graph.bin into the per-generation arena and page neighbour lists from it on demand, so
    // the graph adjacency stays off-heap (I.4). The arena owns the mapping; it is unmapped exactly
    // once when the generation's refcount drops to zero (the adapter's close() is a no-op).
    MemorySegment graphSeg;
    try (java.nio.channels.FileChannel ch =
        java.nio.channels.FileChannel.open(graphFile, java.nio.file.StandardOpenOption.READ)) {
      graphSeg = ch.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, 0L, ch.size(), arena);
    }
    PagedVamanaTopology topology = PagedVamanaTopology.open(graphSeg);
    MemorySegmentRandomAccessVectors vectors = new MemorySegmentRandomAccessVectors(mapped);
    return new MappedVamanaPagedIndexAdapter(topology, vectors, indexMetric());
  }

  private IndexSpi openIvfFlatAdapter(Path genDir, Manifest manifest, MemorySegmentVectors mapped)
      throws IOException {
    if (manifest.graphBinLength() <= 0L) {
      throw new IOException(
          "IVF_FLAT generation " + manifest.generationNumber() + " has no graph.bin recorded");
    }
    byte[] ivfBytes = java.nio.file.Files.readAllBytes(genDir.resolve(FileFormat.GRAPH_FILE));
    int dim = config.dimension();
    IvfIndex ivfIndex =
        IvfIndex.decode(
            ivfBytes,
            new SegmentIvfVectors(mapped.size(), dim, mapped::vectorSlice),
            indexMetric());
    VectorCollectionConfig.IvfParams p = config.ivfParams();
    return new MappedIvfFlatAdapter(ivfIndex, p.nprobe(), p.gamma(), dim);
  }

  private IndexSpi openIvfPqAdapter(Path genDir, Manifest manifest, MemorySegmentVectors mapped)
      throws IOException {
    if (manifest.graphBinLength() <= 0L) {
      throw new IOException(
          "IVF_PQ generation " + manifest.generationNumber() + " has no graph.bin recorded");
    }
    byte[] ivfBytes = java.nio.file.Files.readAllBytes(genDir.resolve(FileFormat.GRAPH_FILE));
    int dim = config.dimension();
    IvfIndex ivfIndex =
        IvfIndex.decode(
            ivfBytes,
            new SegmentIvfVectors(mapped.size(), dim, mapped::vectorSlice),
            indexMetric());
    VectorCollectionConfig.IvfPqParams p = config.ivfPqParams();
    return new MappedIvfPqAdapter(ivfIndex, p.nprobe(), p.gamma(), p.rescoreFactor(), dim);
  }

  // ---------------------------------------------------------------------------
  // Writer-lock acquisition (bounded — see writerLockTimeoutMillis)
  // ---------------------------------------------------------------------------

  /**
   * Acquires {@link #writerLock} with the bounded wait declared on the collection. Throws {@link
   * WriterLockTimeoutException} if the wait elapses without acquisition; re-asserts the interrupt
   * flag and throws on interrupt. The bare {@code lock()} that this replaces would have parked the
   * caller indefinitely.
   */
  private void acquireWriterLockOrThrow(String operation) {
    long timeoutMs = writerLockTimeoutMillis;
    try {
      if (!writerLock.tryLock(timeoutMs, TimeUnit.MILLISECONDS)) {
        throw new WriterLockTimeoutException(
            operation + " timed out after " + timeoutMs + "ms waiting for the writer lock");
      }
    } catch (InterruptedException ie) {
      Thread.currentThread().interrupt();
      throw new WriterLockTimeoutException(
          operation + " interrupted while waiting for the writer lock");
    }
  }

  /**
   * Test-only: override the writer-lock timeout for this collection. Production code uses {@link
   * #DEFAULT_WRITER_LOCK_TIMEOUT_MILLIS}; tests shorten this so they don't have to wait the full
   * default to observe a timeout.
   */
  void setWriterLockTimeoutMillisForTesting(long millis) {
    if (millis <= 0L) {
      throw new IllegalArgumentException("writerLockTimeoutMillis must be > 0");
    }
    this.writerLockTimeoutMillis = millis;
  }

  // ---------------------------------------------------------------------------
  // Write API
  // ---------------------------------------------------------------------------

  @Override
  public void add(Document doc) {
    validateForInsert(doc);
    Document normalized = maybeNormalizeForCosine(doc);
    acquireWriterLockOrThrow("add");
    try {
      ensureOpenUnderLock();
      stageUnderLock(normalized);
      maybeAutoCommit();
    } finally {
      writerLock.unlock();
    }
  }

  @Override
  public void addAll(Collection<Document> docs) {
    Objects.requireNonNull(docs, "docs must not be null");
    if (docs.isEmpty()) {
      return;
    }
    java.util.List<Document> normalized = new java.util.ArrayList<>(docs.size());
    for (Document d : docs) {
      validateForInsert(d);
      normalized.add(maybeNormalizeForCosine(d));
    }
    acquireWriterLockOrThrow("addAll");
    try {
      ensureOpenUnderLock();
      for (Document d : normalized) {
        stageUnderLock(d);
      }
      maybeAutoCommit();
    } finally {
      writerLock.unlock();
    }
  }

  private void validateForInsert(Document doc) {
    Objects.requireNonNull(doc, "doc must not be null");
    // A collection that records how its vectors are produced must record what each was produced
    // from,
    // or it cannot answer the staleness question its recipe exists for. Collections with no recipe
    // impose no such duty -- using the store as plain vector storage stays possible.
    config.recipe().ifPresent(recipe -> recipe.requireProvenance(doc));
    if (doc.vector() == null) {
      throw new IllegalArgumentException("Document vector must not be null on insertion");
    }
    if (doc.vector().length != config.dimension()) {
      throw new IllegalArgumentException(
          "Document vector dimension "
              + doc.vector().length
              + " does not match collection dimension "
              + config.dimension());
    }
    for (float value : doc.vector()) {
      if (!Float.isFinite(value)) {
        throw new IllegalArgumentException("Document vector must contain only finite values");
      }
    }
  }

  private void stageUnderLock(Document doc) {
    String id = doc.id();
    Generation gen = this.generation;
    // Check id is not in live generation (and not tombstoned) and not in staging
    int liveOrd = gen.idMapper.contains(id) ? gen.idMapper.ordinalOf(id) : -1;
    boolean liveAndNotTombstoned = liveOrd >= 0 && !gen.tombstones.get(liveOrd);
    if (liveAndNotTombstoned || staging.contains(id)) {
      throw new IllegalArgumentException("Duplicate id: " + id);
    }
    staging.append(doc);
  }

  private void maybeAutoCommit() {
    if (staging.size() >= config.autoCommitThreshold()) {
      commitUnderLock();
    }
  }

  // ---------------------------------------------------------------------------
  // Delete / Upsert
  // ---------------------------------------------------------------------------

  @Override
  public boolean delete(String id) {
    Objects.requireNonNull(id, "id must not be null");
    acquireWriterLockOrThrow("delete");
    try {
      ensureOpenUnderLock();
      return deleteUnderLock(id);
    } finally {
      writerLock.unlock();
    }
  }

  private boolean deleteUnderLock(String id) {
    // Case 1: id is in staging buffer (not-yet-committed add) — remove from staging.
    if (staging.contains(id)) {
      staging.removeDocument(id);
      return true;
    }
    // Case 2: id is in live generation AND not tombstoned AND not already pending tombstone.
    Generation gen = this.generation;
    int ord = gen.idMapper.ordinalOf(id);
    if (ord >= 0 && !gen.tombstones.get(ord) && !staging.isTombstoned(id)) {
      staging.stageDelete(id);
      return true;
    }
    // Case 3: unknown or already deleted.
    return false;
  }

  @Override
  public int deleteWhere(Filter filter) {
    Objects.requireNonNull(filter, "filter must not be null");
    acquireWriterLockOrThrow("deleteWhere");
    try {
      ensureOpenUnderLock();
      int count = 0;
      Generation gen = this.generation;

      // Walk live generation ordinals, skip tombstoned and already-pending.
      for (int i = 0; i < gen.physicalCount; i++) {
        if (gen.tombstones.get(i)) {
          continue;
        }
        String id = gen.idMapper.idOf(i);
        if (staging.isTombstoned(id)) {
          continue;
        }
        Document doc = gen.metadataStore.get(i);
        if (doc != null && FilterExecutor.matches(filter, doc.metadata())) {
          staging.stageDelete(id);
          count++;
        }
      }

      // Also walk staged (not-yet-committed) documents and remove matches.
      List<String> stagedToRemove = new ArrayList<>();
      for (Document doc : staging.documents()) {
        if (FilterExecutor.matches(filter, doc.metadata())) {
          stagedToRemove.add(doc.id());
        }
      }
      for (String id : stagedToRemove) {
        staging.removeDocument(id);
        count++;
      }

      return count;
    } finally {
      writerLock.unlock();
    }
  }

  @Override
  public void upsert(Document doc) {
    validateForInsert(doc);
    acquireWriterLockOrThrow("upsert");
    try {
      ensureOpenUnderLock();
      String id = doc.id();

      // If id in staging buffer: remove old staged version.
      if (staging.contains(id)) {
        staging.removeDocument(id);
      } else {
        // If id in live generation and not tombstoned: stage tombstone for old ordinal.
        Generation gen = this.generation;
        int ord = gen.idMapper.ordinalOf(id);
        if (ord >= 0 && !gen.tombstones.get(ord) && !staging.isTombstoned(id)) {
          staging.stageDelete(id);
        }
      }

      // Stage new document (gets a new ordinal at the end).
      staging.append(maybeNormalizeForCosine(doc));
      maybeAutoCommit();
    } finally {
      writerLock.unlock();
    }
  }

  // ---------------------------------------------------------------------------
  // Commit
  // ---------------------------------------------------------------------------

  @Override
  public void commit() {
    acquireWriterLockOrThrow("commit");
    try {
      ensureOpenUnderLock();
      commitUnderLock(); // invalidates the query cache when a new generation is published
    } finally {
      writerLock.unlock();
    }
  }

  @Override
  public void advanceGenerationPast(long observedGeneration) {
    if (observedGeneration < -1 || observedGeneration >= FileFormat.MAX_GENERATION_NUMBER) {
      throw new IllegalArgumentException("no supported generation follows the observation");
    }
    acquireWriterLockOrThrow("advanceGenerationPast");
    try {
      ensureOpenUnderLock();
      if (config.storageRoot() == null) {
        throw new IllegalStateException("generation allocation requires persistent storage");
      }
      nextGenerationNumber = Math.max(nextGenerationNumber, observedGeneration + 1);
    } finally {
      writerLock.unlock();
    }
  }

  @Override
  public boolean refresh() {
    Path storageRoot = config.storageRoot();
    if (storageRoot == null) {
      return false; // in-memory collections have no shipped generations to reload
    }
    acquireWriterLockOrThrow("refresh");
    try {
      Generation current = this.generation;
      if (current == null) {
        throw new IllegalStateException("collection is closed");
      }
      // Re-run crash-style recovery on the local root to find the newest valid generation. This is
      // robust to a generation that is mid-arrival from a shipper: a generation with a missing or
      // CRC-failing payload is skipped and recovery walks back to the last fully-present one.
      GenerationDirectory.RecoveryResult rr = GenerationDirectory.recover(storageRoot, null, null);
      if (rr.generationNumber() <= current.generationNumber) {
        return false; // nothing newer than what we already serve
      }
      Generation newGen = openGeneration(rr.generationDir(), rr.manifest());
      adoptRecordedHnswSeed(rr.manifest());
      this.generation = newGen;
      adoptWriterGraph(null); // this generation came from elsewhere; discard its predecessor
      this.nextGenerationNumber = Math.max(this.nextGenerationNumber, rr.generationNumber() + 1L);
      retire(current);
      queryCache.invalidateAll();
      return true;
    } catch (IOException e) {
      throw new UncheckedIOException("refresh failed for " + storageRoot, e);
    } finally {
      writerLock.unlock();
    }
  }

  private void commitUnderLock() {
    if (!staging.hasWork()) {
      return;
    }
    Generation oldGen = this.generation;
    try {
      if (config.storageRoot() == null) {
        commitInMemory(oldGen);
      } else {
        commitPersistent(oldGen);
      }
    } catch (RuntimeException | Error failure) {
      // An append may mutate our private graph before publication fails. Retry from the
      // published generation, never from partially inserted nodes or their edge scores.
      adoptWriterGraph(null);
      throw failure;
    }
    // A new generation is now live. Drop cached query results here — not only in the public
    // commit() — so that an auto-commit (maybeAutoCommit) or compact()-triggered commit also
    // prevents stale hits that omit the newly committed documents.
    queryCache.invalidateAll();
  }

  // ---------------------------------------------------------------------------
  // In-memory commit
  // ---------------------------------------------------------------------------

  private void commitInMemory(Generation oldGen) {
    int oldPhysicalCount = oldGen.physicalCount;
    int stagedCount = staging.size();
    int newPhysicalCount = oldPhysicalCount + stagedCount;

    // Apply tombstones. For the common append-only case (no pending tombstones), share the
    // predecessor's BitSet by reference — saves an O(N/8) clone of the live-cardinality bitmap.
    java.util.Set<String> pendingTombstones = staging.pendingTombstones();
    BitSet newTombstones =
        pendingTombstones.isEmpty() ? oldGen.tombstones : (BitSet) oldGen.tombstones.clone();
    for (String id : pendingTombstones) {
      int ord = oldGen.idMapper.ordinalOf(id);
      if (ord >= 0) {
        newTombstones.set(ord);
      }
    }

    InMemoryIdMapper newMapper = InMemoryIdMapper.copyOf((InMemoryIdMapper) oldGen.idMapper);
    InMemoryMetadataStore newMeta =
        InMemoryMetadataStore.copyOf((InMemoryMetadataStore) oldGen.metadataStore);

    // Build the successor vector matrix. All ordinals — including tombstoned ones — retain their
    // original vectors so graph traversal preserves the geometry of existing HNSW/Vamana edges.
    // Replacing a deleted node with a zero vector would change traversal, even with finite scores.
    // Tombstoned ordinals are excluded from search results by the tombstone check in search(),
    // not by zeroing out their vector content. This makes in-memory mode consistent with the
    // persistent path, which bulk-copies vectors.bin byte-for-byte (tombstoned bytes included).
    //
    // Vector arrays are shared by reference with the predecessor generation, matching the
    // documented contract on {@link Document} ("the collection stores the reference directly for
    // zero-copy ingestion, and the same reference is handed back through the metadata store and
    // through the backend's vector matrix"). This makes commit O(newPhysicalCount) reference
    // copies instead of O(newPhysicalCount × dim) deep clones — a 100×+ reduction in commit-path
    // allocation for typical embedding dimensions. Without this, a write-heavy workload makes the
    // young-gen GC churn dominate concurrent reader latency.
    float[][] next = new float[newPhysicalCount][];
    for (int i = 0; i < oldPhysicalCount; i++) {
      Document stored = oldGen.metadataStore.get(i);
      if (stored == null) {
        throw new IllegalStateException(
            "Missing document in metadata store for ordinal " + i + " during commit");
      }
      next[i] = stored.vector();
    }
    List<Document> stagedDocs = staging.documents();
    for (int i = 0; i < stagedCount; i++) {
      Document doc = stagedDocs.get(i);
      // Use putOrReplace because an upserted doc may have the same id as a tombstoned ordinal
      // in the predecessor generation (the old forward mapping must be overwritten).
      int ordinal = newMapper.putOrReplace(doc.id());
      int expected = oldPhysicalCount + i;
      if (ordinal != expected) {
        throw new IllegalStateException(
            "Ordinal mismatch: expected " + expected + " but got " + ordinal);
      }
      newMeta.put(ordinal, doc);
      next[ordinal] = doc.vector();
    }

    // Append into the predecessor's graph when the generation only adds ordinals, which is every
    // commit: staged documents always take fresh ordinals (an upsert tombstones the old one), and
    // tombstoned ordinals keep their vectors. Rebuilding instead made an ingest committed in K
    // batches cost K full builds of growing size.
    IndexSpi newSpi = newInMemoryAdapter();
    HnswGraph carryOver = hnswGraphToExtend(oldGen, newSpi, oldPhysicalCount);
    if (carryOver != null) {
      ((HnswIndexAdapter) newSpi).appendFrom(carryOver, next, oldPhysicalCount, indexMetric());
    } else {
      newSpi.build(next, indexMetric());
    }

    // Train quantizer if configured.
    if (config.quantizerKind() != QuantizerKind.NONE
        && liveCountFrom(newPhysicalCount, newTombstones) > 0) {
      // Build a dataset of only live vectors for quantizer training.
      float[][] liveVectors = extractLiveVectors(next, newTombstones);
      if (liveVectors.length > 0) {
        VectorDataset dataset = new ArrayVectorDataset(liveVectors);
        TrainedQuantization tq = trainQuantizer(dataset, config);
        if (newSpi instanceof FlatScanAdapter fa) {
          newSpi = new QuantizedFlatScanAdapter(fa, fa, indexMetric(), tq.compressed());
        } else if (newSpi instanceof HnswIndexAdapter ha) {
          ha.enableQuantization(tq.compressed());
        } else if (newSpi instanceof VamanaIndexAdapter va) {
          va.enableQuantization(tq.compressed());
        }
      }
    }

    Generation newGen =
        new Generation(
            newSpi, newMapper, newMeta, newPhysicalCount, newTombstones, 0L, null, null, null);
    this.generation = newGen;
    staging.clear();
    retire(oldGen);
  }

  // ---------------------------------------------------------------------------
  // Persistent commit
  // ---------------------------------------------------------------------------

  private void commitPersistent(Generation oldGen) {
    // The recipe sidecar is written BEFORE the manifest that anchors its hash. A crash between the
    // two leaves an orphan sidecar, which every reader ignores because no manifest references it --
    // recoverable. The reverse order would leave a manifest anchoring a file that does not exist,
    // which is a collection that refuses to open. Order the failure so the recoverable case
    // happens.
    // Idempotent: rewriting identical bytes each commit costs one small atomic rename.
    if (config.recipe().isPresent() && config.storageRoot() != null) {
      try {
        com.integrallis.vectors.db.storage.RecipeStore.write(
            config.storageRoot(), config.recipe().get());
      } catch (java.io.IOException e) {
        throw new java.io.UncheckedIOException(
            "failed to write " + com.integrallis.vectors.db.storage.FileFormat.RECIPE_FILE, e);
      }
    }
    int oldPhysicalCount = oldGen.physicalCount;
    int stagedCount = staging.size();
    int newPhysicalCount = oldPhysicalCount + stagedCount;
    int dim = config.dimension();

    // Apply tombstones. Share the predecessor BitSet when there are no pending tombstones
    // (common append-only case) to avoid an O(N/8) clone of the live-cardinality bitmap.
    java.util.Set<String> pendingTombstones = staging.pendingTombstones();
    BitSet newTombstones =
        pendingTombstones.isEmpty() ? oldGen.tombstones : (BitSet) oldGen.tombstones.clone();
    for (String id : pendingTombstones) {
      int ord = oldGen.idMapper.ordinalOf(id);
      if (ord >= 0) {
        newTombstones.set(ord);
      }
    }

    if (stagedCount == 0
        && oldPhysicalCount > 0
        && oldGen.mappedVectors != null
        && config.quantizerKind() == QuantizerKind.NONE
        && (config.indexType() == IndexType.FLAT || config.indexType() == IndexType.HNSW)
        && tryCommitTombstones(oldGen, newTombstones)) {
      return;
    }

    if (stagedCount > 0
        && oldPhysicalCount > 0
        && oldGen.mappedVectors != null
        && config.quantizerKind() == QuantizerKind.NONE
        && (config.indexType() == IndexType.FLAT || canAppendHnswGraph(oldGen))
        && (!subscribers.isEmpty() || !oldGen.mappedVectors.isContiguous())
        && tryCommitSegments(oldGen, newTombstones)) {
      return;
    }

    // 1. Build the ordered (id, document) lists for the successor generation.
    //    ALL ordinals 0..physicalCount-1 are included (including tombstoned).
    List<String> newIds = new ArrayList<>(newPhysicalCount);
    List<Document> newDocs = new ArrayList<>(newPhysicalCount);
    for (int i = 0; i < oldPhysicalCount; i++) {
      newIds.add(oldGen.idMapper.idOf(i));
      newDocs.add(oldGen.metadataStore.get(i));
    }
    for (Document d : staging.documents()) {
      newIds.add(d.id());
      newDocs.add(d);
    }

    // 2. Build the data-file byte images.
    boolean needMatrix =
        config.indexType() == IndexType.HNSW
            || config.indexType() == IndexType.VAMANA
            || config.indexType() == IndexType.FLAT && config.quantizerKind() != QuantizerKind.NONE
            || config.indexType() == IndexType.IVF_FLAT
            || config.indexType() == IndexType.IVF_PQ;
    if (oldGen.mappedVectors == null && oldPhysicalCount > 0) {
      // Quantized-only: the full-precision vectors this would have to re-encode are gone by
      // design. Failing here beats writing a generation whose codes silently omit every row that
      // is already stored.
      throw new IllegalStateException(
          "this collection stores only quantized codes and is sealed after its first commit;"
              + " rebuild it from the source vectors to change it");
    }
    // An appending HNSW commit needs no heap copy of the collection: the graph builder reads the
    // carried-over vectors straight from the predecessor's mapping through
    // SuccessorVectors.asVectors,
    // and vectors.bin is streamed rather than built in memory. Every other path still wants a
    // matrix
    // (a full rebuild, Vamana, IVF, or quantizer training all consume float[][]).

    SuccessorVectors successor =
        new SuccessorVectors(oldGen.mappedVectors, oldPhysicalCount, staging.documents(), dim);
    boolean appendOnly = canAppendHnswGraph(oldGen) && config.quantizerKind() == QuantizerKind.NONE;
    if (appendOnly
        && subscribers.isEmpty()
        && oldGen.directory != null
        && oldGen.mappedVectors.isContiguous()) {
      // Hand the predecessor's payload over so this commit writes the batch, not the collection.
      // Withheld whenever anything subscribes to generations: a shipper uploads a generation's
      // vectors.bin as one object, and a hard-linked file can carry a successor's tail beyond this
      // generation's declared length.
      try {
        Manifest previous = Manifest.readFrom(oldGen.directory.resolve(FileFormat.MANIFEST_FILE));
        successor.carriedFrom(
            oldGen.directory.resolve(FileFormat.VECTORS_FILE), previous.vectorsBinCrc32());
      } catch (IOException | RuntimeException e) {
        // Without the predecessor's checksum the successor is written and checksummed in full,
        // which
        // is slower and still correct. Never fail a commit over an optimisation.
        LOGGER.log(
            java.util.logging.Level.FINE,
            "could not read the predecessor manifest; writing vectors.bin in full",
            e);
      }
    }
    boolean materialiseMatrix = needMatrix && !appendOnly;
    Materialized materialized =
        materializeSuccessor(
            oldGen.mappedVectors,
            oldPhysicalCount,
            staging.documents(),
            dim,
            materialiseMatrix,
            !appendOnly);
    byte[] vectorsBin = materialized.vectorsBin();

    byte[] idmapBin;
    byte[] metadataBin;
    MappedMetadataStore.Writer.Image metadataImage = null;
    try {
      // The id map stays buffered: ids are short, so it is a few megabytes even at a million
      // documents. Metadata carries each document's stored text, so it is the one that grows.
      idmapBin = MappedIdMapper.Writer.toBytes(newIds);
      if (appendOnly) {
        metadataImage = new MappedMetadataStore.Writer.Image(newDocs, storeContentHashes);
        metadataBin = null;
      } else {
        metadataBin = MappedMetadataStore.Writer.toBytes(newDocs, storeContentHashes);
      }
    } catch (IOException e) {
      throw new UncheckedIOException("Failed to serialize commit payload", e);
    }

    // 2a. Graph bytes.
    lastEncodedHnswGraph = null;
    byte[] graphBin = null;
    long graphBinLength = 0L;
    long graphBinCrc = 0L;
    boolean needGraph =
        config.indexType() == IndexType.HNSW
            || config.indexType() == IndexType.VAMANA
            || config.indexType() == IndexType.IVF_FLAT
            || config.indexType() == IndexType.IVF_PQ;
    if (needGraph) {
      graphBin =
          materialized.matrix() != null
              ? encodeGraphBytesAppending(materialized.matrix(), oldGen)
              : encodeGraphBytesAppending(successor, oldGen);
      if (graphBin != null) {
        graphBinLength = (long) graphBin.length;
        graphBinCrc = Checksums.ofBytes(graphBin);
      }
    }
    byte[] graphTree = graphTreeBytes(graphBin);

    // 2b. Quantization.
    byte[] quantizedBin = null;
    long quantizedBinLength = 0L;
    long quantizedBinCrc = 0L;
    int liveCount = liveCountFrom(newPhysicalCount, newTombstones);
    if (config.quantizerKind() != QuantizerKind.NONE
        && liveCount > 0
        && materialized.matrix() != null) {
      float[][] liveVectors = extractLiveVectors(materialized.matrix(), newTombstones);
      if (liveVectors.length > 0) {
        VectorDataset dataset = new ArrayVectorDataset(liveVectors);
        // Training ignores tombstone placeholders, but codes must preserve physical ordinals:
        // idmap, metadata and graph rows are not renumbered until compaction.
        TrainedQuantization trainedQ =
            trainQuantizer(dataset, new ArrayVectorDataset(materialized.matrix()), config);
        quantizedBin =
            QuantizedVectorsCodec.encode(
                trainedQ.compressed(), trainedQ.quantizer(), config.quantizerKind());
        quantizedBinLength = (long) quantizedBin.length;
        quantizedBinCrc = Checksums.ofBytes(quantizedBin);
      }
    }

    // 2c. Tombstones.

    byte[] tombstonesBin = TombstoneCodec.encode(newTombstones, newPhysicalCount);
    long tombstonesBinLength = (long) tombstonesBin.length;
    long tombstonesBinCrc = tombstonesBin.length > 0 ? Checksums.ofBytes(tombstonesBin) : 0L;
    int tombstoneCount = newTombstones.cardinality();

    if (config.quantizedOnly()) {
      if (quantizedBin == null) {
        throw new IllegalStateException(
            "quantizedOnly collection produced no codes to store; refusing to write a generation"
                + " with neither vectors nor quantization");
      }
      // The point of the mode: quantized.bin becomes the index rather than an addition to it.
      // A zero-length vectors.bin is what the open path reads back as quantized-only.
      vectorsBin = new byte[0];
    }

    // Payload lengths and checksums for the manifest. Computed here, after the quantizedOnly
    // block above may have replaced vectorsBin with an empty array: that mode writes its index to
    // quantized.bin and a zero-length vectors.bin is how the open path recognises it, so a length
    // measured before that substitution would describe bytes the generation never writes.
    long vectorsBinLength = vectorsBin != null ? vectorsBin.length : successor.length();
    long vectorsBinCrc = vectorsBin != null ? Checksums.ofBytes(vectorsBin) : successor.crc32();
    long metadataBinLength;
    long metadataBinCrc;
    try {
      metadataBinLength = metadataBin != null ? metadataBin.length : metadataImage.length();
      metadataBinCrc = metadataBin != null ? Checksums.ofBytes(metadataBin) : metadataImage.crc32();
    } catch (IOException e) {
      throw new UncheckedIOException("Failed to checksum metadata.bin", e);
    }

    // 3. Build the manifest.
    long newGenNumber = nextGenerationNumber;
    Manifest manifest =
        Manifest.buildWithTombstones(
            config,
            newGenNumber,
            (long) liveCount,
            vectorsBinLength,
            vectorsBinCrc,
            metadataBinLength,
            metadataBinCrc,
            (long) idmapBin.length,
            Checksums.ofBytes(idmapBin),
            graphBinLength,
            graphBinCrc,
            quantizedBinLength,
            quantizedBinCrc,
            (long) tombstoneCount,
            tombstonesBinLength,
            tombstonesBinCrc);

    publishGeneration(
        oldGen,
        new BufferedGenerationSource(
                vectorsBin,
                idmapBin,
                metadataBin,
                graphBin,
                quantizedBin,
                tombstonesBin,
                vectorsBin == null ? successor : null,
                metadataImage)
            .graphTree(graphTree),
        manifest);
  }

  private boolean tryCommitSegments(Generation oldGen, BitSet tombstones) {
    try {
      Manifest previous = Manifest.readFrom(oldGen.directory.resolve(FileFormat.MANIFEST_FILE));
      if (previous.dimension() != config.dimension()
          || previous.metric() != config.metric()
          || previous.indexType() != config.indexType()
          || previous.quantizerKind() != QuantizerKind.NONE) {
        return false;
      }
      if (previous.segmentedPayloads()) {
        for (var kind : SegmentedPayload.Kind.values()) {
          var parts = SegmentedPayload.read(oldGen.directory.resolve(kind.descriptorName()), kind);
          parts.verifyShape(previous);
          if (parts.parts().size() == SegmentedPayload.MAX_PARTS) {
            return false;
          }
        }
      }
      var staged = staging.documents();
      var ids = new ArrayList<String>(oldGen.physicalCount + staged.size());
      for (int i = 0; i < oldGen.physicalCount; i++) {
        ids.add(oldGen.idMapper.idOf(i));
      }
      for (Document document : staged) {
        ids.add(document.id());
      }
      byte[] idmap = MappedIdMapper.Writer.toBytes(ids);
      lastEncodedHnswGraph = null;
      byte[] graph =
          config.indexType() == IndexType.HNSW
              ? encodeGraphBytesAppending(
                  new SuccessorVectors(
                      oldGen.mappedVectors, oldGen.physicalCount, staged, config.dimension()),
                  oldGen)
              : null;
      byte[] dead = TombstoneCodec.encode(tombstones, ids.size());
      byte[] graphTree = graphTreeBytes(graph);
      var source =
          new SegmentedGenerationSource(
                  oldGen.directory, previous, staged, storeContentHashes, idmap, graph, dead)
              .graphTree(graphTree);
      byte[] vectors = source.vectorDescriptor();
      byte[] metadata = source.metadataDescriptor();
      Manifest manifest =
          Manifest.buildWithTombstones(
                  config,
                  nextGenerationNumber,
                  liveCountFrom(ids.size(), tombstones),
                  vectors.length,
                  Checksums.ofBytes(vectors),
                  metadata.length,
                  Checksums.ofBytes(metadata),
                  idmap.length,
                  Checksums.ofBytes(idmap),
                  graph == null ? 0L : graph.length,
                  graph == null ? 0L : Checksums.ofBytes(graph),
                  0L,
                  0L,
                  tombstones.cardinality(),
                  dead.length,
                  dead.length == 0 ? 0L : Checksums.ofBytes(dead))
              .withSegmentedPayloads();
      publishGeneration(oldGen, source, manifest);
      return true;
    } catch (IOException e) {
      throw new UncheckedIOException("Failed to build immutable mutation segments", e);
    }
  }

  private boolean tryCommitTombstones(Generation oldGen, BitSet tombstones) {
    Manifest previous;
    try {
      previous = Manifest.readFrom(oldGen.directory.resolve(FileFormat.MANIFEST_FILE));
    } catch (IOException e) {
      throw new UncheckedIOException("Failed to read predecessor manifest", e);
    }
    // Reopening may request a different index or quantizer. Such a commit must still rebuild.
    if (previous.dimension() != config.dimension()
        || previous.metric() != config.metric()
        || previous.indexType() != config.indexType()
        || previous.quantizerKind() != QuantizerKind.NONE) {
      return false;
    }
    byte[] encoded = TombstoneCodec.encode(tombstones, oldGen.physicalCount);
    Manifest manifest =
        new Manifest(
            previous.dimension(),
            previous.metric(),
            previous.indexType(),
            previous.quantizerKind(),
            nextGenerationNumber,
            System.currentTimeMillis(),
            liveCountFrom(oldGen.physicalCount, tombstones),
            previous.vectorsBinLength(),
            previous.vectorsBinCrc32(),
            previous.metadataBinLength(),
            previous.metadataBinCrc32(),
            previous.idmapBinLength(),
            previous.idmapBinCrc32(),
            previous.graphBinLength(),
            previous.graphBinCrc32(),
            0L,
            0L,
            tombstones.cardinality(),
            encoded.length,
            Checksums.ofBytes(encoded),
            previous.vectorsNormalized(),
            config.recipe().map(com.integrallis.vectors.core.EmbeddingRecipe::recipeHash));
    if (previous.segmentedPayloads()) {
      manifest = manifest.withSegmentedPayloads();
    }
    publishGeneration(
        oldGen, new TombstoneGenerationSource(oldGen.directory, previous, encoded), manifest);
    return true;
  }

  private void publishGeneration(
      Generation oldGen, GenerationDirectory.GenerationSource source, Manifest manifest) {
    manifest =
        manifest
            .withVectorsNormalized(normalizeForCosine)
            .withHnswSeed(
                config.hnswParams() == null
                    ? java.util.OptionalLong.empty()
                    : java.util.OptionalLong.of(config.hnswParams().seed()));
    long newGenNumber = manifest.generationNumber();
    GenerationDirectory.WriteResult wr;
    try {
      wr =
          GenerationDirectory.writeGeneration(config.storageRoot(), newGenNumber, source, manifest);
    } catch (IOException e) {
      throw new UncheckedIOException("Failed to write generation " + newGenNumber, e);
    }

    nextGenerationNumber = newGenNumber + 1L;

    Generation newGen;
    try {
      newGen = openGeneration(wr.generationDir(), wr.manifest(), null);
    } catch (IOException e) {
      throw new UncheckedIOException(
          "Generation "
              + newGenNumber
              + " written but cannot be opened; retry commit() to land"
              + " a successor generation",
          e);
    }

    this.generation = newGen;
    notifyGenerationSubscribers(newGenNumber, wr.generationDir());
    staging.clear();
    retire(oldGen);
  }

  /**
   * Delivers a post-commit event to each replication subscriber, in generation order, under the
   * writer lock (P3.1). Subscribers must not block; one that throws is logged and skipped so it can
   * never fail the commit.
   */
  private void notifyGenerationSubscribers(long generationNumber, Path generationDir) {
    if (subscribers.isEmpty()) {
      return;
    }
    GenerationCommitEvent event =
        new GenerationCommitEvent(generationNumber, generationDir, config.storageRoot());
    for (GenerationSubscriber subscriber : subscribers) {
      Generation held = this.generation;
      if (!held.acquire()) {
        throw new IllegalStateException("committed generation is already released");
      }
      var released = new java.util.concurrent.atomic.AtomicBoolean();
      GenerationSubscriber.Lease lease =
          () -> {
            if (released.compareAndSet(false, true)) {
              held.release();
            }
          };
      try {
        subscriber.onGenerationCommitted(event, lease);
      } catch (RuntimeException e) {
        lease.close();
        LOGGER.log(
            Level.WARNING,
            e,
            () ->
                "GenerationSubscriber "
                    + subscriber.getClass().getName()
                    + " failed for generation "
                    + generationNumber);
      }
    }
  }

  /**
   * Releases a generation being retired and, when background compaction is enabled, records its
   * directory so the daemon can reclaim it once it ages out and no reader holds it. Callers must
   * hold {@link #writerLock} (every commit/compact/refresh path does).
   */
  private void retire(Generation oldGen) {
    oldGen.release();
    if (compactionExecutor != null && oldGen.directory != null) {
      retiredGenerations.add(oldGen);
    }
  }

  private void pruneRetiredGenerationsQuietly() {
    try {
      pruneRetiredGenerations();
    } catch (RuntimeException e) {
      LOGGER.log(Level.WARNING, e, () -> "background compaction tick failed");
    }
  }

  /**
   * Reclaims retired generation directories on disk (I.6): deletes any {@code gen-NNNN/} older than
   * the {@code retainGenerations} window, except ones a live reader still references (refcount &gt;
   * 0). Keeping the most recent {@code retainGenerations} preserves the crash-recovery walk-back.
   * Package-visible so tests can drive a deterministic pass without waiting for the daemon.
   */
  void pruneRetiredGenerations() {
    Path root = config.storageRoot();
    if (root == null) {
      return;
    }
    long currentGen;
    java.util.Set<Long> protectedNumbers = new java.util.HashSet<>();
    // The daemon must never park on a stalled writer — skip this tick and retry on the next one.
    try {
      if (!writerLock.tryLock(PRUNE_LOCK_TIMEOUT_MILLIS, TimeUnit.MILLISECONDS)) {
        LOGGER.log(
            Level.FINE,
            () ->
                "compaction: writer lock busy for "
                    + PRUNE_LOCK_TIMEOUT_MILLIS
                    + "ms; skipping this tick");
        return;
      }
    } catch (InterruptedException ie) {
      Thread.currentThread().interrupt();
      return;
    }
    try {
      Generation g = this.generation;
      if (g == null) {
        return; // closed
      }
      currentGen = g.generationNumber;
      protectedNumbers.add(currentGen);
      java.util.Iterator<Generation> it = retiredGenerations.iterator();
      while (it.hasNext()) {
        Generation r = it.next();
        if (r.refCount() > 0) {
          protectedNumbers.add(r.generationNumber); // an in-flight reader still holds it
        } else {
          it.remove(); // fully released and unmapped; the retention window governs its directory
        }
      }
    } finally {
      writerLock.unlock();
    }

    List<Long> onDisk;
    try {
      onDisk = GenerationDirectory.listGenerationDirectories(root);
    } catch (IOException e) {
      LOGGER.log(Level.WARNING, e, () -> "compaction: failed to list generations under " + root);
      return;
    }
    // Allocation can skip numbers after an application restores an older remote snapshot.
    // Retain actual snapshots, not a numeric interval, so the recovery predecessor survives.
    onDisk.stream()
        .filter(n -> n <= currentGen)
        .sorted(java.util.Comparator.reverseOrder())
        .limit(retainGenerations)
        .forEach(protectedNumbers::add);
    for (long n : onDisk) {
      if (n > currentGen || protectedNumbers.contains(n)) {
        continue; // within the retention window, current, or still referenced
      }
      Path dir = root.resolve(FileFormat.generationDirName(n));
      try {
        GenerationDirectory.deleteRecursively(dir);
      } catch (IOException e) {
        LOGGER.log(
            Level.WARNING, e, () -> "compaction: failed to delete retired generation " + dir);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Compact
  // ---------------------------------------------------------------------------

  @Override
  public void compact() {
    acquireWriterLockOrThrow("compact");
    try {
      ensureOpenUnderLock();
      // Commit any pending work first.
      if (staging.hasWork()) {
        commitUnderLock();
      }
      Generation gen = this.generation;
      if (gen.tombstones.isEmpty()) {
        return; // no-op if no tombstones
      }
      if (config.storageRoot() == null) {
        compactInMemory(gen);
      } else {
        compactPersistent(gen);
      }
    } finally {
      writerLock.unlock();
    }
  }

  private void compactInMemory(Generation oldGen) {
    int liveCount = oldGen.liveCount();
    InMemoryIdMapper newMapper = new InMemoryIdMapper();
    InMemoryMetadataStore newMeta = new InMemoryMetadataStore();
    float[][] next = new float[liveCount][];

    // Build oldToNew mapping alongside the live-document gather loop so we can
    // pass it to HnswGraphMerger without a second pass.
    int[] oldToNew = new int[oldGen.physicalCount];
    Arrays.fill(oldToNew, -1);
    int slot = 0;
    for (int i = 0; i < oldGen.physicalCount; i++) {
      if (oldGen.tombstones.get(i)) {
        continue;
      }
      String id = oldGen.idMapper.idOf(i);
      Document doc = oldGen.metadataStore.get(i);
      if (doc == null) {
        continue;
      }
      oldToNew[i] = slot;
      int ordinal = newMapper.put(id);
      newMeta.put(ordinal, doc);
      next[slot] = doc.vector() != null ? doc.vector().clone() : new float[config.dimension()];
      slot++;
    }

    IndexSpi newSpi = newInMemoryAdapter();

    // IGTM: for HNSW, merge the existing graph instead of rebuilding from scratch.
    // The merger remaps surviving edges and repairs under-connected nodes via beam search —
    // O(N'·M·d + R·ef·M) vs O(N'·log N'·M·d) for a full rebuild.
    if (config.indexType() == IndexType.HNSW
        && liveCount > 0
        && newSpi instanceof HnswIndexAdapter ha
        && oldGen.spi instanceof HnswIndexAdapter oldHa
        && oldHa.graph() != null) {
      ha.mergeFrom(oldHa.graph(), next, oldToNew, indexMetric());
    } else {
      newSpi.build(next, indexMetric());
    }

    // Retrain quantizer on compacted data.
    if (config.quantizerKind() != QuantizerKind.NONE && liveCount > 0) {
      VectorDataset dataset = new ArrayVectorDataset(next);
      TrainedQuantization tq = trainQuantizer(dataset, config);
      if (newSpi instanceof FlatScanAdapter fa) {
        newSpi = new QuantizedFlatScanAdapter(fa, fa, indexMetric(), tq.compressed());
      } else if (newSpi instanceof HnswIndexAdapter ha) {
        ha.enableQuantization(tq.compressed());
      } else if (newSpi instanceof VamanaIndexAdapter va) {
        va.enableQuantization(tq.compressed());
      }
    }

    Generation newGen =
        new Generation(newSpi, newMapper, newMeta, liveCount, new BitSet(), 0L, null, null, null);
    this.generation = newGen;
    retire(oldGen);
  }

  private void compactPersistent(Generation oldGen) {
    // Gather only live documents into dense ordinal order.
    // Build oldToNew in the same loop for the IGTM HNSW merge path.
    int liveCount = oldGen.liveCount();
    List<String> newIds = new ArrayList<>(liveCount);
    List<Document> newDocs = new ArrayList<>(liveCount);
    float[][] matrix = new float[liveCount][];
    int[] oldToNew = new int[oldGen.physicalCount];
    Arrays.fill(oldToNew, -1);

    int slot = 0;
    for (int i = 0; i < oldGen.physicalCount; i++) {
      if (oldGen.tombstones.get(i)) {
        continue;
      }
      String id = oldGen.idMapper.idOf(i);
      Document doc = oldGen.metadataStore.get(i);
      newIds.add(id);
      newDocs.add(doc);
      oldToNew[i] = slot;
      // Hydrate vector from mmap if needed.
      if (doc != null && doc.vector() != null) {
        matrix[slot] = doc.vector().clone();
      } else if (oldGen.mappedVectors != null) {
        float[] v = new float[config.dimension()];
        MemorySegment.copy(
            oldGen.mappedVectors.vectorSlice(i),
            ValueLayout.JAVA_FLOAT,
            0L,
            v,
            0,
            config.dimension());
        matrix[slot] = v;
      } else {
        matrix[slot] = new float[config.dimension()];
      }
      slot++;
    }

    int dim = config.dimension();

    // Build vectors.bin from the compacted matrix.
    byte[] vectorsBin = buildVectorsBinFromMatrix(matrix, dim);
    byte[] idmapBin;
    byte[] metadataBin;
    try {
      idmapBin = MappedIdMapper.Writer.toBytes(newIds);
      metadataBin = MappedMetadataStore.Writer.toBytes(newDocs, storeContentHashes);
    } catch (IOException e) {
      throw new UncheckedIOException("Failed to serialize compact payload", e);
    }

    // Graph.
    byte[] graphBin = null;
    long graphBinLength = 0L;
    long graphBinCrc = 0L;
    boolean needGraph =
        config.indexType() == IndexType.HNSW
            || config.indexType() == IndexType.VAMANA
            || config.indexType() == IndexType.IVF_FLAT
            || config.indexType() == IndexType.IVF_PQ;
    // Compaction remaps ordinals, including when all rows were deleted.
    adoptWriterGraph(null);
    lastEncodedHnswGraph = null;
    if (needGraph && liveCount > 0) {
      // IGTM: for HNSW, merge the existing graph instead of rebuilding from scratch.
      if (config.indexType() == IndexType.HNSW
          && oldGen.spi instanceof MappedHnswIndexAdapter mapped) {
        HnswGraph oldGraph = mapped.graph();
        if (oldGraph != null) {
          VectorCollectionConfig.HnswParams hp = config.hnswParams();
          HnswGraph merged =
              HnswGraphMerger.merge(
                  oldGraph, matrix, oldToNew, indexMetric(), hp.m(), hp.efConstruction());
          graphBin = merged != null ? encodeHnsw(merged) : null;
        } else {
          graphBin = encodeGraphBytes(matrix);
        }
      } else {
        graphBin = encodeGraphBytes(matrix);
      }
      if (graphBin != null) {
        graphBinLength = (long) graphBin.length;
        graphBinCrc = Checksums.ofBytes(graphBin);
      }
    }
    byte[] graphTree = graphTreeBytes(graphBin);

    // Quantization.
    byte[] quantizedBin = null;
    long quantizedBinLength = 0L;
    long quantizedBinCrc = 0L;
    TrainedQuantization trainedQ = null;
    if (config.quantizerKind() != QuantizerKind.NONE && liveCount > 0) {
      VectorDataset dataset = new ArrayVectorDataset(matrix);
      trainedQ = trainQuantizer(dataset, config);
      quantizedBin =
          QuantizedVectorsCodec.encode(
              trainedQ.compressed(), trainedQ.quantizer(), config.quantizerKind());
      quantizedBinLength = (long) quantizedBin.length;
      quantizedBinCrc = Checksums.ofBytes(quantizedBin);
    }

    // No tombstones after compact.
    long newGenNumber = nextGenerationNumber;
    Manifest manifest =
        Manifest.buildWithTombstones(
            config,
            newGenNumber,
            (long) liveCount,
            (long) vectorsBin.length,
            Checksums.ofBytes(vectorsBin),
            (long) metadataBin.length,
            Checksums.ofBytes(metadataBin),
            (long) idmapBin.length,
            Checksums.ofBytes(idmapBin),
            graphBinLength,
            graphBinCrc,
            quantizedBinLength,
            quantizedBinCrc,
            0L,
            0L,
            0L);

    publishGeneration(
        oldGen,
        new BufferedGenerationSource(
                vectorsBin, idmapBin, metadataBin, graphBin, quantizedBin, null)
            .graphTree(graphTree),
        manifest);
  }

  /** Builds a vectors.bin byte image from a float[][] matrix. */
  private static byte[] buildVectorsBinFromMatrix(float[][] matrix, int dim) {
    long strideL = AlignmentUtil.alignUp((long) dim * Float.BYTES, AlignmentUtil.VECTOR_ALIGNMENT);
    int stride = (int) strideL;
    long totalL = strideL * (long) matrix.length;
    if (totalL > Integer.MAX_VALUE) {
      throw new IllegalStateException("vectors.bin exceeds 2 GiB: " + totalL);
    }
    byte[] out = new byte[(int) totalL];
    int rawVecBytes = dim * Float.BYTES;
    ByteBuffer buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN);
    for (float[] v : matrix) {
      for (int j = 0; j < dim; j++) {
        buf.putFloat(v[j]);
      }
      buf.position(buf.position() + (stride - rawVecBytes));
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Materialization helpers
  // ---------------------------------------------------------------------------

  private record Materialized(byte[] vectorsBin, float[][] matrix) {}

  private static Materialized materializeSuccessor(
      MemorySegmentVectors oldMapped,
      int physicalCount,
      List<Document> staged,
      int dim,
      boolean needMatrix,
      boolean needBytes) {
    if (!needBytes && !needMatrix) {
      return new Materialized(null, null); // streamed by SuccessorVectors; nothing to buffer
    }
    long strideL = AlignmentUtil.alignUp((long) dim * Float.BYTES, AlignmentUtil.VECTOR_ALIGNMENT);
    if (strideL > Integer.MAX_VALUE) {
      throw new IllegalStateException("vector stride exceeds 2 GiB: " + strideL);
    }
    int stride = (int) strideL;
    int newSize = physicalCount + staged.size();
    long totalL = strideL * (long) newSize;
    if (needBytes && totalL > Integer.MAX_VALUE) {
      // Only the buffered path is bounded by an array length. An appending HNSW commit without a
      // quantizer streams vectors.bin through SuccessorVectors and has no such limit.
      throw new IllegalStateException(
          "vectors.bin exceeds 2 GiB (" + totalL + ") and this commit path buffers it");
    }
    byte[] out = needBytes ? new byte[(int) totalL] : null;
    float[][] matrix = needMatrix ? new float[newSize][] : null;

    // Bulk-copy the old generation byte-for-byte.
    if (physicalCount > 0 && oldMapped != null) {
      long oldBytes = strideL * physicalCount;
      if (needBytes) {
        oldMapped.copyBytes(0L, out, 0, (int) oldBytes);
      }
      if (needMatrix) {
        for (int i = 0; i < physicalCount; i++) {
          float[] v = new float[dim];
          MemorySegment.copy(oldMapped.vectorSlice(i), ValueLayout.JAVA_FLOAT, 0L, v, 0, dim);
          matrix[i] = v;
        }
      }
    }

    int rawVecBytes = dim * Float.BYTES;
    ByteBuffer buf = needBytes ? ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN) : null;
    if (needBytes) {
      buf.position(stride * physicalCount);
    }
    for (int s = 0; s < staged.size(); s++) {
      float[] v = staged.get(s).vector();
      if (needMatrix) {
        matrix[physicalCount + s] = v.clone();
      }
      if (needBytes) {
        for (int j = 0; j < dim; j++) {
          buf.putFloat(v[j]);
        }
        buf.position(buf.position() + (stride - rawVecBytes));
      }
    }
    return new Materialized(out, matrix);
  }

  /**
   * The predecessor generation's HNSW graph when the successor can be built by appending to it, or
   * {@code null} when a full rebuild is required.
   *
   * <p>Requires an HNSW collection whose new index is the in-memory adapter, a predecessor graph
   * covering exactly the predecessor's ordinals, and at least one carried-over node. Quantization
   * is trained after the graph is built either way, so it does not affect this decision.
   */
  private HnswGraph hnswGraphToExtend(Generation oldGen, IndexSpi newSpi, int oldPhysicalCount) {
    if (config.indexType() != IndexType.HNSW
        || oldPhysicalCount <= 0
        || !(newSpi instanceof HnswIndexAdapter)) {
      return null;
    }
    HnswGraph old = hnswGraphOf(oldGen.spi);
    return old != null && old.size() == oldPhysicalCount ? old : null;
  }

  /** The HNSW graph behind an index, for either the in-memory or the mmap-backed adapter. */
  private static HnswGraph hnswGraphOf(IndexSpi spi) {
    if (spi instanceof HnswIndexAdapter inMemory) {
      return inMemory.graph();
    }
    if (spi instanceof MappedHnswIndexAdapter mapped) {
      return mapped.graph();
    }
    return null;
  }

  /**
   * Workers for graph insertion, created once per collection.
   *
   * <p>Sized from the configuration or the machine, never from the batch in hand. A per-batch size
   * is what a single append wants — a build below {@code PARALLEL_BUILD_MIN_SIZE} resolves to one
   * thread for determinism — but this pool outlives the batch: sizing it from the first append of a
   * fine-cadence ingest pinned every later append, over a graph of any size, to a single thread.
   * That cost 4.8x on a 40-commit ingest of 100,000 vectors. A small append simply submits few
   * tasks.
   */
  private ExecutorService graphExecutor() {
    if (writerGraphExecutor == null) {
      VectorCollectionConfig.HnswParams hp = config.hnswParams();
      int size = hp.threads() != 0 ? hp.threads() : Runtime.getRuntime().availableProcessors();
      writerGraphExecutor = Executors.newFixedThreadPool(Math.max(1, size));
    }
    return writerGraphExecutor;
  }

  /**
   * Takes ownership of a freshly built or extended graph, sizing the lock table to its capacity.
   *
   * <p>The table is allocated once per graph, not once per commit, so a run of in-place appends
   * allocates nothing here at all.
   */
  private void adoptWriterGraph(HnswGraph graph) {
    writerGraph = graph;
    if (graph == null) {
      writerLocks = null;
      return;
    }
    if (writerLocks == null || writerLocks.length < graph.capacity()) {
      java.util.concurrent.locks.ReentrantLock[] grown =
          new java.util.concurrent.locks.ReentrantLock[graph.capacity()];
      int existing = writerLocks == null ? 0 : writerLocks.length;
      if (existing > 0) {
        System.arraycopy(writerLocks, 0, grown, 0, existing);
      }
      for (int i = existing; i < grown.length; i++) {
        grown[i] = new java.util.concurrent.locks.ReentrantLock();
      }
      writerLocks = grown;
    }
  }

  /** Whether this commit can extend the predecessor's HNSW graph rather than rebuild it. */
  private boolean canAppendHnswGraph(Generation oldGen) {
    if (config.indexType() != IndexType.HNSW || oldGen == null || oldGen.physicalCount <= 0) {
      return false;
    }
    int carried = oldGen.physicalCount;
    HnswGraph candidate =
        writerGraph != null && writerGraph.size() == carried
            ? writerGraph
            : hnswGraphOf(oldGen.spi);
    return candidate != null && candidate.size() == carried;
  }

  /**
   * Graph bytes for an appending commit that never materialised a matrix: the builder reads the
   * carried-over vectors through the predecessor's mapping and the staged ones from the staging
   * buffer, so nothing proportional to the collection is allocated.
   */
  private byte[] encodeGraphBytesAppending(SuccessorVectors successor, Generation oldGen) {
    int carried = oldGen.physicalCount;
    boolean scoresAreReal = writerGraph != null && writerGraph.size() == carried;
    HnswGraph old = scoresAreReal ? writerGraph : hnswGraphOf(oldGen.spi);
    if (old == null || old.size() != carried) {
      throw new IllegalStateException(
          "append was chosen but the predecessor graph is unusable; canAppendHnswGraph and this"
              + " method disagree");
    }
    VectorCollectionConfig.HnswParams hp = config.hnswParams();
    int threads =
        hp.threads() == 0
            ? (successor.size() >= 10_000 ? Runtime.getRuntime().availableProcessors() : 1)
            : hp.threads();
    var builder =
        ConcurrentHnswGraphBuilder.create(
                hp.m(),
                hp.efConstruction(),
                successor.asVectors(),
                indexMetric(),
                hp.seed() ^ carried)
            .deterministic(hp.deterministicParallel());

    HnswGraph appended;
    if (old == writerGraph && old.capacity() >= successor.size()) {
      // Our own graph, with room: extend it. Nothing carried is touched.
      appended = builder.appendInPlace(old, carried, threads, writerLocks, graphExecutor());
    } else {
      // Either the graph came from disk, or it is full. Copy once, with headroom so the next few
      // commits take the branch above: doubling makes the copying O(collection) across an ingest
      // rather than O(collection) per commit.
      appended =
          builder.append(
              old, carried, threads, scoresAreReal, Math.max(successor.size() * 2, 1_024));
    }

    adoptWriterGraph(appended);
    if (appended == null) {
      return null;
    }

    return encodeHnsw(appended);
  }

  /**
   * Graph bytes for a persistent commit, appending to the predecessor's graph where that is
   * possible and falling back to {@link #encodeGraphBytes(float[][])} otherwise.
   */
  private byte[] encodeGraphBytesAppending(float[][] matrix, Generation oldGen) {
    if (config.indexType() != IndexType.HNSW || matrix == null || oldGen == null) {
      return encodeGraphBytes(matrix);
    }
    int carried = oldGen.physicalCount;
    if (carried <= 0 || matrix.length <= carried) {
      return encodeGraphBytes(matrix);
    }
    // Prefer the graph this process built last: its scores are real, so the append skips the
    // rescore
    // that reading the committed generation back would need.
    boolean scoresAreReal = writerGraph != null && writerGraph.size() == carried;
    HnswGraph old = scoresAreReal ? writerGraph : hnswGraphOf(oldGen.spi);
    if (old == null || old.size() != carried) {
      adoptWriterGraph(null);
      return encodeGraphBytes(matrix);
    }
    VectorCollectionConfig.HnswParams hp = config.hnswParams();
    int threads =
        hp.threads() == 0
            ? (matrix.length >= 10_000 ? Runtime.getRuntime().availableProcessors() : 1)
            : hp.threads();
    HnswGraph appended =
        ConcurrentHnswGraphBuilder.create(
                hp.m(),
                hp.efConstruction(),
                new InMemoryVectors(matrix),
                indexMetric(),
                hp.seed() ^ carried)
            .deterministic(hp.deterministicParallel())
            .append(old, carried, threads, scoresAreReal);
    writerGraph = appended;
    return appended == null ? null : encodeHnsw(appended);
  }

  /**
   * The HNSW graph most recently encoded for the commit or compaction in progress, so its tree can
   * be published beside it (#294). Reset before each graph is produced; every HNSW graph this class
   * writes goes through {@link #encodeHnsw}.
   */
  private HnswGraph lastEncodedHnswGraph;

  private byte[] encodeHnsw(HnswGraph graph) {
    lastEncodedHnswGraph = graph;
    return HnswGraphCodec.encode(graph);
  }

  /**
   * graph-tree.bin for the HNSW graph just encoded into {@code graphBin}, or null when there is no
   * graph or it carries no complete tree (the next append then derives one, as for older data).
   */
  private byte[] graphTreeBytes(byte[] graphBin) {
    HnswGraph graph = lastEncodedHnswGraph;
    lastEncodedHnswGraph = null;
    if (graphBin == null || graph == null || config.indexType() != IndexType.HNSW) {
      return null;
    }
    int[] parents = graph.reachabilityParents();
    if (parents == null) {
      return null;
    }
    return HnswTreeCodec.encode(
        parents, graph.entryNode(), graphBin.length, Checksums.ofBytes(graphBin));
  }

  private byte[] encodeGraphBytes(float[][] matrix) {
    return switch (config.indexType()) {
      case HNSW -> {
        VectorCollectionConfig.HnswParams hp = config.hnswParams();
        HnswIndexAdapter adapter =
            new HnswIndexAdapter(
                hp.m(), hp.efConstruction(), hp.threads(), hp.seed(), hp.deterministicParallel());
        adapter.build(matrix, indexMetric());
        HnswGraph graph = adapter.graph();
        adoptWriterGraph(graph); // seeds the append chain for the next commit
        yield graph == null ? null : encodeHnsw(graph);
      }
      case VAMANA -> {
        VectorCollectionConfig.VamanaParams vp = config.vamanaParams();
        VamanaIndexAdapter adapter =
            new VamanaIndexAdapter(
                vp.maxDegree(), vp.searchListSize(), vp.alpha(), vp.seed(), vp.threads());
        adapter.build(matrix, indexMetric());
        VamanaGraph graph = adapter.graph();
        yield graph == null ? null : VamanaGraphCodec.encode(graph);
      }
      case IVF_FLAT -> {
        if (matrix == null || matrix.length == 0) {
          yield null;
        }
        VectorCollectionConfig.IvfParams p = config.ivfParams();
        int effectiveK = Math.min(p.k(), matrix.length);
        IvfBuildParams bp =
            new IvfBuildParams(effectiveK, p.maxIter(), 0f, p.soar(), p.seed(), p.harmonyKeyDims());
        IvfIndex idx = IvfIndex.build(matrix, null, indexMetric(), bp);
        yield idx.encode();
      }
      case IVF_PQ -> {
        if (matrix == null || matrix.length == 0) {
          yield null;
        }
        VectorCollectionConfig.IvfPqParams p = config.ivfPqParams();
        int effectiveK = Math.min(p.k(), matrix.length);
        IvfBuildParams base =
            new IvfBuildParams(effectiveK, p.maxIter(), 0f, p.soar(), p.seed(), 0);
        IvfBuildParams bp =
            base.withPq(p.pqSubspaces(), p.pqClusters(), p.pqAnisotropicThreshold());
        IvfIndex idx = IvfIndex.build(matrix, null, indexMetric(), bp);
        yield idx.encode();
      }
      case FLAT ->
          throw new IllegalStateException(
              "encodeGraphBytes called with non-graph indexType " + config.indexType());
      case CUVS_BRUTEFORCE, CUVS_CAGRA ->
          throw new UnsupportedOperationException(
              "CUVS_* index types do not support persistent storage yet: " + config.indexType());
    };
  }

  // ---------------------------------------------------------------------------
  // Quantization training
  // ---------------------------------------------------------------------------

  private record TrainedQuantization(Quantizer<?> quantizer, CompressedVectors compressed) {}

  private static TrainedQuantization trainQuantizer(
      VectorDataset dataset, VectorCollectionConfig config) {
    return trainQuantizer(dataset, dataset, config);
  }

  @SuppressWarnings("unchecked")
  private static TrainedQuantization trainQuantizer(
      VectorDataset dataset, VectorDataset encodedDataset, VectorCollectionConfig config) {
    QuantizerParams params = config.quantizerParams();
    Quantizer<?> quantizer =
        switch (config.quantizerKind()) {
          case NONE -> throw new IllegalStateException("trainQuantizer called with NONE");
          case SQ8 -> ScalarQuantizer.train(dataset, ScalarBits.INT8);
          case SQ4 -> ScalarQuantizer.train(dataset, ScalarBits.INT4);
          case PQ -> {
            QuantizerParams.PqParams pq =
                params instanceof QuantizerParams.PqParams p
                    ? p
                    : new QuantizerParams.PqParams(
                        Math.max(1, config.dimension() / 8),
                        VectorCollectionBuilder.DEFAULT_PQ_CLUSTERS,
                        true);
            yield ProductQuantizer.train(
                dataset, pq.numSubspaces(), pq.numClusters(), pq.center(), pq.trainThreads());
          }
          case BQ -> {
            boolean bbq = params instanceof QuantizerParams.BqParams b ? b.bbq() : true;
            yield BinaryQuantizer.train(dataset, bbq ? BinaryMode.BBQ : BinaryMode.SIGN_BIT);
          }
          case RABITQ -> {
            long seed =
                params instanceof QuantizerParams.RaBitParams r
                    ? r.seed()
                    : VectorCollectionBuilder.DEFAULT_RABIT_SEED;
            yield RaBitQuantizer.train(dataset, seed);
          }
          case NVQ -> {
            int numSv =
                params instanceof QuantizerParams.NvqParams n
                    ? n.numSubvectors()
                    : Math.max(1, config.dimension() / 4);
            yield NVQuantizer.train(dataset, numSv);
          }
          case TURBOQUANT -> {
            QuantizerParams.TurboParams t =
                params instanceof QuantizerParams.TurboParams tp
                    ? tp
                    : new QuantizerParams.TurboParams(
                        VectorCollectionBuilder.DEFAULT_TURBO_BITS,
                        VectorCollectionBuilder.DEFAULT_TURBO_SEED,
                        VectorCollectionBuilder.DEFAULT_TURBO_UNBIASED);
            yield t.unbiased()
                ? TurboQuantizer.trainProd(dataset, t.bits(), t.seed())
                : TurboQuantizer.train(dataset, t.bits(), t.seed());
          }
          case FP16 -> Fp16Quantizer.train(dataset);
          case EXTENDED_RABITQ -> {
            QuantizerParams.ExtRaBitParams e =
                params instanceof QuantizerParams.ExtRaBitParams ep
                    ? ep
                    : new QuantizerParams.ExtRaBitParams(
                        VectorCollectionBuilder.DEFAULT_EXTRABIT_BITS,
                        VectorCollectionBuilder.DEFAULT_EXTRABIT_SEED);
            yield ExtendedRaBitQuantizer.train(dataset, e.bits(), e.seed());
          }
        };
    @SuppressWarnings("rawtypes")
    CompressedVectors compressed = ((Quantizer) quantizer).encodeAll(encodedDataset);
    return new TrainedQuantization(quantizer, compressed);
  }

  // ---------------------------------------------------------------------------
  // Tombstone helpers
  // ---------------------------------------------------------------------------

  private static int liveCountFrom(int physicalCount, BitSet tombstones) {
    return physicalCount - tombstones.cardinality();
  }

  /**
   * Extracts only the live (non-tombstoned) vectors from a matrix. Used for quantizer training
   * which should not see zero-placeholder vectors.
   */
  private static float[][] extractLiveVectors(float[][] matrix, BitSet tombstones) {
    int liveCount = matrix.length - tombstones.cardinality();
    float[][] live = new float[liveCount][];
    int slot = 0;
    for (int i = 0; i < matrix.length; i++) {
      if (!tombstones.get(i)) {
        live[slot++] = matrix[i];
      }
    }
    return live;
  }

  // ---------------------------------------------------------------------------
  // Read API
  // ---------------------------------------------------------------------------

  @Override
  public List<SearchResult> searchBatch(List<SearchRequest> requests) {
    if (requests != null && requests.size() > 1) {
      return FlatScanAdapter.withConcurrentQueries(() -> searchBatchInternal(requests));
    }
    return searchBatchInternal(requests);
  }

  private List<SearchResult> searchBatchInternal(List<SearchRequest> requests) {
    int workers = Runtime.getRuntime().availableProcessors();
    if (!canShareFlatScans(requests, workers)) {
      return VectorCollection.super.searchBatch(requests);
    }
    Generation gen;
    try {
      gen = acquireReadSnapshot();
    } catch (RuntimeException e) {
      throw new RuntimeException("searchBatch query failed", e);
    }
    if (!(gen.spi instanceof FlatScanAdapter)) {
      gen.release();
      return VectorCollection.super.searchBatch(requests);
    }
    // Pin the snapshot until executor.close() has joined every task, including failed batches.
    try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
      List<Future<List<SearchResult>>> futures = new ArrayList<>(workers);
      for (int worker = 0; worker < workers; worker++) {
        int from = worker * requests.size() / workers;
        int to = (worker + 1) * requests.size() / workers;
        futures.add(executor.submit(() -> searchFlatBatch(gen, requests.subList(from, to))));
      }
      List<SearchResult> results = new ArrayList<>(requests.size());
      for (var future : futures) {
        try {
          results.addAll(future.get());
        } catch (ExecutionException e) {
          throw new RuntimeException("searchBatch query failed", e.getCause());
        }
      }
      return List.copyOf(results);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new RuntimeException("searchBatch interrupted", e);
    } finally {
      gen.release();
    }
  }

  private boolean canShareFlatScans(List<SearchRequest> requests, int workers) {
    // Keep all processors busy, with at least four queries sharing each row norm and scan.
    if (requests == null
        || requests.size() / 4 < workers
        || config.indexType() != IndexType.FLAT
        || indexMetric() != SimilarityFunction.COSINE
        || queryCache.isEnabled()
        || !VectorUtil.supportsCosineNormReuse(config.dimension())) {
      return false;
    }
    int k = requests.getFirst() == null ? -1 : requests.getFirst().k();
    for (var request : requests) {
      if (request == null
          || request.query().length != config.dimension()
          || request.k() != k
          || (request.filter() != null && !(request.filter() instanceof Filter.All))) {
        return false;
      }
    }
    return true;
  }

  private List<SearchResult> searchFlatBatch(Generation gen, List<SearchRequest> requests) {
    long start = System.nanoTime();
    float[][] queries = new float[requests.size()][];
    for (int i = 0; i < queries.length; i++) queries[i] = requests.get(i).query();
    var first = requests.getFirst();
    int candidateK = candidatesIncludingTombstones(gen, first.k());
    var outcomes =
        gen.spi.searchBatch(
            queries,
            candidateK,
            Math.max(candidateK, first.searchListSize()),
            first.overQueryFactor());
    List<SearchResult> results = new ArrayList<>(requests.size());
    for (int q = 0; q < outcomes.length; q++) {
      var request = requests.get(q);
      var outcome = outcomes[q];
      List<SearchResult.Hit> hits =
          new ArrayList<>(Math.min(outcome.ordinals().length, request.k()));
      for (int i = 0; i < outcome.ordinals().length && hits.size() < request.k(); i++) {
        int ordinal = outcome.ordinals()[i];
        float score = outcome.scores()[i];
        if (gen.tombstones.get(ordinal) || score < request.minScore()) continue;
        Document stored = gen.metadataStore.get(ordinal);
        if (stored == null) continue;
        float[] vector =
            request.includeVector() ? hydrateVector(gen, ordinal, stored).vector() : null;
        hits.add(
            new SearchResult.Hit(stored.id(), score, projectDocument(stored, vector, request)));
      }
      results.add(new SearchResult(hits, System.nanoTime() - start, config.metric()));
    }
    return results;
  }

  @Override
  public SearchResult search(SearchRequest request) {
    Objects.requireNonNull(request, "request must not be null");
    if (request.query().length != config.dimension()) {
      throw new IllegalArgumentException(
          "Query dimension "
              + request.query().length
              + " does not match collection dimension "
              + config.dimension());
    }
    Filter filter = request.filter();
    boolean hasFilter = filter != null && !(filter instanceof Filter.All);

    // #A: when the collection normalizes for cosine, the index scores with DOT over unit vectors,
    // so the query must be unit-normalized to match. Use a per-thread scratch buffer to avoid
    // allocating a new float[] per search call; the normalized query is consumed synchronously and
    // never escapes this method, so reuse is safe.
    float[] query;
    if (normalizeForCosine) {
      float[] scratch = QUERY_NORMALIZE_SCRATCH.get();
      int dim = request.query().length;
      if (scratch == null || scratch.length != dim) {
        scratch = new float[dim];
        QUERY_NORMALIZE_SCRATCH.set(scratch);
      }
      System.arraycopy(request.query(), 0, scratch, 0, dim);
      VectorUtil.l2normalize(scratch, false);
      query = scratch;
    } else {
      query = request.query();
    }

    // QvCache: only cache results that do not embed vectors (ids + scores + text + metadata are
    // stable across snapshots; vectors require mmap reads that callers may store separately).
    // Use the scratch-based get first: on a hit there is zero allocation. On a miss, build a
    // permanent key only once for the put that follows the search.
    boolean cacheEligible = !request.includeVector() && queryCache.isEnabled();
    QvCacheKey cacheKey = null;
    if (cacheEligible) {
      var cached =
          queryCache.get(
              query,
              request.k(),
              filter,
              request.minScore(),
              request.includeText(),
              request.includeMetadata());
      if (cached.isPresent()) return cached.get();
      // Miss: build a permanent key for the put that follows the search.
      cacheKey =
          queryCache.buildKey(
              query,
              request.k(),
              filter,
              request.minScore(),
              request.includeText(),
              request.includeMetadata());
    }

    Generation gen = acquireReadSnapshot();
    try {
      long start = System.nanoTime();

      // ACORN pre-filter: HNSW and Vamana SPI implementations navigate non-matching nodes for
      // routing but only collect matching ones in the result set — avoids recall collapse on
      // selective filters without expanding the candidate pool.
      boolean preFilterActive = hasFilter && gen.supportsPreFilter;

      int candidateK = request.k();
      int candidateSearchListSize = request.searchListSize();
      IndexSpi.SearchOutcome outcome;

      if (preFilterActive) {
        // Build an ordinal-level predicate combining tombstone + metadata filter.
        final Generation snapshot = gen;
        final Filter f = filter;
        IntPredicate pred =
            ordinal -> {
              if (snapshot.tombstones.get(ordinal)) return false;
              Document doc = snapshot.metadataStore.get(ordinal);
              if (doc == null) return false;
              return FilterExecutor.matches(f, doc.metadata());
            };
        // No candidate expansion needed — the predicate enforces filter during traversal.
        // Phase 1: filtered multi-start is deferred; ignore searchMultiStart here.
        if (request.searchMultiStart() > 1) {
          LOGGER.log(
              java.util.logging.Level.FINE,
              "searchMultiStart={0} ignored on ACORN pre-filter path (Phase 1 scope)",
              request.searchMultiStart());
        }
        outcome =
            gen.spi.searchWithPredicate(
                query, candidateK, candidateSearchListSize, request.overQueryFactor(), pred);
      } else {
        // Post-filter path: expand the candidate pool so the filter has enough to choose from.
        if (hasFilter) {
          candidateK =
              Math.min(
                  Math.max((int) Math.ceil(request.k() * request.filterExpansion()), request.k()),
                  Math.max(gen.liveCount(), request.k()));
          candidateSearchListSize = Math.max(candidateK, request.searchListSize());
        }
        // The SPI's physical top-k may contain deleted/replaced rows. Reserve room for every
        // possible tombstone before filtering so those rows cannot consume live result slots.
        candidateK = candidatesIncludingTombstones(gen, candidateK);
        candidateSearchListSize = Math.max(candidateK, candidateSearchListSize);
        if (request.searchMultiStart() > 1) {
          outcome =
              gen.spi.search(
                  query,
                  candidateK,
                  candidateSearchListSize,
                  request.overQueryFactor(),
                  request.searchMultiStart());
        } else {
          outcome =
              gen.spi.search(query, candidateK, candidateSearchListSize, request.overQueryFactor());
        }
      }

      int[] ordinals = outcome.ordinals();
      float[] scores = outcome.scores();

      List<SearchResult.Hit> hits = new ArrayList<>(Math.min(ordinals.length, request.k()));
      for (int i = 0; i < ordinals.length && hits.size() < request.k(); i++) {
        int ordinal = ordinals[i];
        // Tombstone + metadata filter: skip when ACORN predicate already handled them.
        if (!preFilterActive) {
          if (gen.tombstones.get(ordinal)) {
            continue;
          }
        }
        float score = scores[i];
        if (score < request.minScore()) {
          continue;
        }
        Document stored = gen.metadataStore.get(ordinal);
        if (stored == null) {
          continue;
        }
        if (!preFilterActive && hasFilter && !FilterExecutor.matches(filter, stored.metadata())) {
          continue;
        }
        float[] vector = null;
        if (request.includeVector()) {
          vector = stored.vector();
          if (vector == null && gen.mappedVectors != null) {
            vector = new float[config.dimension()];
            MemorySegment.copy(
                gen.mappedVectors.vectorSlice(ordinal),
                ValueLayout.JAVA_FLOAT,
                0L,
                vector,
                0,
                config.dimension());
          }
        }
        hits.add(
            new SearchResult.Hit(stored.id(), score, projectDocument(stored, vector, request)));
      }

      if (hasFilter && hits.size() < request.k() && gen.liveCount() >= request.k()) {
        LOGGER.log(
            Level.FINE,
            "Filtered search returned {0} of {1} requested results "
                + "(filter was too selective for the candidate pool of {2})",
            new Object[] {hits.size(), request.k(), ordinals.length});
      }

      long elapsed = System.nanoTime() - start;
      SearchResult result = new SearchResult(hits, elapsed, config.metric());
      if (cacheEligible) {
        queryCache.put(cacheKey, result);
      }
      return result;
    } finally {
      gen.release();
    }
  }

  private static int candidatesIncludingTombstones(Generation gen, int requested) {
    int deleted = gen.physicalCount - gen.liveCount;
    // Cached counts keep this O(1); long addition avoids overflow for large requested k.
    return (int) Math.min((long) requested + deleted, Math.max(requested, gen.physicalCount));
  }

  @Override
  public Document get(String id) {
    Objects.requireNonNull(id, "id must not be null");
    Generation gen = acquireReadSnapshot();
    try {
      int ord = gen.idMapper.ordinalOf(id);
      if (ord < 0 || gen.tombstones.get(ord)) {
        return null;
      }
      Document doc = gen.metadataStore.get(ord);
      return doc == null ? null : hydrateVector(gen, ord, doc);
    } finally {
      gen.release();
    }
  }

  /**
   * Returns {@code doc} with its vector populated. For persistent generations the metadata store
   * holds the document without its vector (it lives in the mmap store), so both {@link
   * #get(String)} and {@link #documents()} must hydrate it from {@code mappedVectors} to stay
   * consistent.
   */
  private Document hydrateVector(Generation gen, int ord, Document doc) {
    if (doc.vector() != null || gen.mappedVectors == null) {
      return doc;
    }
    float[] v = new float[config.dimension()];
    MemorySegment.copy(
        gen.mappedVectors.vectorSlice(ord), ValueLayout.JAVA_FLOAT, 0L, v, 0, config.dimension());
    return new Document(doc.id(), v, doc.text(), doc.metadata(), doc.contentHash());
  }

  /**
   * Projects a stored document according to the request's include flags, reusing the stored
   * document reference when the projection would be identical (common all-fields-included case).
   * This eliminates one {@code Document} allocation per hit on the hot search path.
   */
  private static Document projectDocument(Document stored, float[] vector, SearchRequest request) {
    // If the vector reference is the same (no hydration happened) and the request asks for every
    // field that is non-null in the stored document, the stored document is already the projection.
    if (vector == stored.vector()
        && (request.includeText() || stored.text() == null)
        && (request.includeMetadata() || stored.metadata() == null)) {
      return stored;
    }
    // The hash goes with the document whatever the projection leaves out: it identifies what the
    // vector was produced from, and dropping the text is exactly when it cannot be re-derived.
    return new Document(
        stored.id(),
        vector,
        request.includeText() ? stored.text() : null,
        request.includeMetadata() ? stored.metadata() : null,
        stored.contentHash());
  }

  @Override
  public boolean contains(String id) {
    Objects.requireNonNull(id, "id must not be null");
    Generation gen = acquireReadSnapshot();
    try {
      int ord = gen.idMapper.ordinalOf(id);
      return ord >= 0 && !gen.tombstones.get(ord);
    } finally {
      gen.release();
    }
  }

  @Override
  public List<Document> documents() {
    Generation gen = acquireReadSnapshot();
    try {
      List<Document> result = new ArrayList<>(gen.liveCount());
      for (int i = 0; i < gen.physicalCount; i++) {
        if (gen.tombstones.get(i)) continue;
        Document doc = gen.metadataStore.get(i);
        if (doc == null) continue;
        // Hydrate vector from mmap if not embedded in the document (persistent generations).
        result.add(hydrateVector(gen, i, doc));
      }
      return Collections.unmodifiableList(result);
    } finally {
      gen.release();
    }
  }

  @Override
  public int size() {
    Generation gen = acquireReadSnapshot();
    try {
      return gen.liveCount();
    } finally {
      gen.release();
    }
  }

  @Override
  public long generationNumber() {
    Generation gen = this.generation; // volatile read
    return gen == null ? -1L : gen.generationNumber;
  }

  @Override
  public int physicalSize() {
    Generation gen = acquireReadSnapshot();
    try {
      return gen.physicalCount;
    } finally {
      gen.release();
    }
  }

  @Override
  public VectorCollectionConfig config() {
    return config;
  }

  @Override
  public void flush() {
    // No-op in both modes.
  }

  @Override
  public void close() {
    // Release the graph-insertion workers. They are per-collection rather than per-commit, so they
    // must be shut down here or an application that opens many collections leaks threads.
    if (writerGraphExecutor != null) {
      writerGraphExecutor.shutdownNow();
      writerGraphExecutor = null;
    }
    // Stop the compaction daemon first so it cannot race the generation teardown below. Request an
    // orderly shutdown and wait briefly so an in-flight compaction (mid directory delete/rename)
    // can
    // finish instead of being interrupted half-way; force it only if it overruns the grace period.
    if (compactionExecutor != null) {
      compactionExecutor.shutdown();
      try {
        if (!compactionExecutor.awaitTermination(10, TimeUnit.SECONDS)) {
          LOGGER.warning("compaction daemon did not stop within 10s; forcing shutdown");
          compactionExecutor.shutdownNow();
        }
      } catch (InterruptedException e) {
        compactionExecutor.shutdownNow();
        Thread.currentThread().interrupt();
      }
    }
    // close() must never park forever — a stalled writer cannot be allowed to block JVM shutdown.
    // On lock-timeout we proceed best-effort: drop the generation reference and let the GC reclaim
    // it. The retired-generations directories may leak until process exit, which is the lesser evil
    // versus a hung close().
    boolean haveLock = false;
    try {
      haveLock = writerLock.tryLock(CLOSE_LOCK_TIMEOUT_MILLIS, TimeUnit.MILLISECONDS);
    } catch (InterruptedException ie) {
      Thread.currentThread().interrupt();
    }
    if (!haveLock) {
      LOGGER.warning(
          () ->
              "close(): writer lock busy after "
                  + CLOSE_LOCK_TIMEOUT_MILLIS
                  + "ms; proceeding without it. Some retired generations may leak until process"
                  + " exit.");
    }
    try {
      Generation gen = this.generation;
      if (gen == null) {
        return;
      }
      this.generation = null;
      if (haveLock) adoptWriterGraph(null);
      staging.clear();
      gen.release();
    } finally {
      if (haveLock) {
        writerLock.unlock();
      }
    }
    // Close any AutoCloseable replication subscribers (e.g. GenerationShippingSubscriber flushes
    // and shuts down its shipping thread). Outside the writer lock; close() is single-call.
    for (GenerationSubscriber subscriber : subscribers) {
      if (subscriber instanceof AutoCloseable closeable) {
        try {
          closeable.close();
        } catch (Exception e) {
          LOGGER.log(Level.WARNING, e, () -> "failed to close GenerationSubscriber " + subscriber);
        }
      }
    }
  }

  private Generation acquireReadSnapshot() {
    while (true) {
      Generation gen = this.generation;
      if (gen == null) {
        throw new IllegalStateException("VectorCollection is closed");
      }
      if (gen.acquire()) {
        return gen;
      }
    }
  }

  private void ensureOpenUnderLock() {
    if (this.generation == null) {
      throw new IllegalStateException("VectorCollection is closed");
    }
  }
}
