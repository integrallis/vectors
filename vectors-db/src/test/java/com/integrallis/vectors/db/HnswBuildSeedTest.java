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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.db.storage.HnswGraphCodec;
import com.integrallis.vectors.db.storage.Manifest;
import com.integrallis.vectors.hnsw.HnswGraph;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * The HNSW build seed (#231): what it makes reproducible, and that it survives a reopen.
 *
 * <p>The graph oracle is the committed {@code graph.bin}, which encodes every node's level, the
 * adjacency of every layer in stored order, and the entry point. Equal bytes mean equal graphs.
 */
@Tag("unit")
class HnswBuildSeedTest {

  private static final int DIM = 24;
  private static final int N = 1_500;

  @TempDir Path dir;

  @ParameterizedTest
  @EnumSource(
      value = SimilarityFunction.class,
      names = {"EUCLIDEAN", "COSINE"})
  void sameSeedSequentialBuildsAreIdenticalGraphsAndAnswers(SimilarityFunction metric)
      throws IOException {
    float[][] rows = rows(N, 11L);
    Path a = dir.resolve("a");
    Path b = dir.resolve("b");
    List<String> answersA = buildAndSearch(a, metric, 1, 7L, rows);
    List<String> answersB = buildAndSearch(b, metric, 1, 7L, rows);

    assertThat(graphBytes(b)).as("graph.bin of two seed-7 builds").isEqualTo(graphBytes(a));
    assertThat(answersB).as("ids and score bits of two seed-7 builds").isEqualTo(answersA);
  }

  @Test
  void differentSeedsGiveDifferentGraphs() throws IOException {
    // Guards against a seed that is accepted but never reaches the graph builder (a constant seed
    // would pass the identity test above).
    float[][] rows = rows(N, 11L);
    buildAndSearch(dir.resolve("a"), SimilarityFunction.EUCLIDEAN, 1, 7L, rows);
    buildAndSearch(dir.resolve("b"), SimilarityFunction.EUCLIDEAN, 1, 8L, rows);

    HnswGraph a = graph(dir.resolve("a"));
    HnswGraph b = graph(dir.resolve("b"));
    assertThat(levels(b)).as("node levels of seed 7 vs seed 8").isNotEqualTo(levels(a));
  }

  @Test
  void appendsDrawLevelsFromTheSeed() throws IOException {
    // A second commit extends the first commit's graph instead of rebuilding it; the appended
    // nodes' levels must come from the configured seed too.
    float[][] rows = rows(N, 11L);
    int half = N / 2;
    for (long seed : new long[] {7L, 7L, 8L}) {
      Path root = dir.resolve("s" + seed + "-" + Files.list(dir).count());
      try (VectorCollection c = open(root, SimilarityFunction.EUCLIDEAN, 1, seed)) {
        for (int i = 0; i < half; i++) c.add(Document.of("v" + i, rows[i]));
        c.commit();
        for (int i = half; i < N; i++) c.add(Document.of("v" + i, rows[i]));
        c.commit();
      }
    }
    List<Path> roots;
    try (Stream<Path> listed = Files.list(dir)) {
      roots = listed.sorted().toList();
    }
    // Sorted names: s7-0, s7-1, s8-2.
    assertThat(graphBytes(roots.get(1))).isEqualTo(graphBytes(roots.get(0)));
    List<Integer> seven = levels(graph(roots.get(0))).subList(half, N);
    List<Integer> eight = levels(graph(roots.get(2))).subList(half, N);
    assertThat(eight).as("appended levels under seed 7 vs seed 8").isNotEqualTo(seven);
  }

  @Test
  void inMemoryAppendsUseTheSeedLikePersistentOnes() {
    // In-memory and persistent collections extend a graph through different code paths. With the
    // same seed both must append the same levels, so a two-commit ingest gives the same answers.
    float[][] rows = rows(N, 11L);
    List<String> inMemory = idsOf(twoCommitIngestAndSearch(null, 8L, rows));
    List<String> persistent = idsOf(twoCommitIngestAndSearch(dir.resolve("p"), 8L, rows));
    assertThat(inMemory).isEqualTo(persistent);
  }

  @Test
  void defaultSeedIsAFixedConstantAndReproducible() throws IOException {
    float[][] rows = rows(N, 11L);
    List<String> answersA =
        buildAndSearch(dir.resolve("a"), SimilarityFunction.EUCLIDEAN, 1, null, rows);
    List<String> answersB =
        buildAndSearch(dir.resolve("b"), SimilarityFunction.EUCLIDEAN, 1, null, rows);

    assertThat(graphBytes(dir.resolve("b"))).isEqualTo(graphBytes(dir.resolve("a")));
    assertThat(answersB).isEqualTo(answersA);
    try (VectorCollection c = open(dir.resolve("a"), SimilarityFunction.EUCLIDEAN, 1, null)) {
      assertThat(c.config().hnswParams().seed())
          .isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
    }
    assertThat(newestManifest(dir.resolve("a")).hnswSeed())
        .as("the default seed is recorded like any other")
        .hasValue(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
  }

  @Test
  void inMemorySameSeedBuildsGiveIdenticalAnswers() {
    float[][] rows = rows(N, 11L);
    List<String> a = buildAndSearch(null, SimilarityFunction.EUCLIDEAN, 1, 7L, rows);
    List<String> b = buildAndSearch(null, SimilarityFunction.EUCLIDEAN, 1, 7L, rows);
    List<String> other = buildAndSearch(null, SimilarityFunction.EUCLIDEAN, 1, 8L, rows);

    assertThat(b).isEqualTo(a);
    assertThat(other).as("a different seed reaches the in-memory build").isNotEqualTo(a);
  }

  @Test
  void parallelSeededBuildsShareLevelsAndEntryPointOnly() throws IOException {
    // The documented boundary: a parallel build reproduces levels and the entry point, which the
    // seed alone decides, but not its edges. Edges are not asserted either way.
    float[][] rows = rows(N, 11L);
    buildAndSearch(dir.resolve("a"), SimilarityFunction.EUCLIDEAN, 4, 7L, rows);
    buildAndSearch(dir.resolve("b"), SimilarityFunction.EUCLIDEAN, 1, 7L, rows);

    HnswGraph parallel = graph(dir.resolve("a"));
    HnswGraph sequential = graph(dir.resolve("b"));
    assertThat(levels(parallel)).isEqualTo(levels(sequential));
    assertThat(parallel.entryNode()).isEqualTo(sequential.entryNode());
    assertThat(parallel.maxLevel()).isEqualTo(sequential.maxLevel());
  }

  @Test
  void reopenedCollectionBuildsWithTheRecordedSeed() throws IOException {
    float[][] rows = rows(N, 11L);
    Path reference = dir.resolve("reference");
    buildAndSearch(reference, SimilarityFunction.EUCLIDEAN, 1, 7L, rows);

    // Record the seed on an empty collection, then build its graph after a reopen that omits it.
    Path reopened = dir.resolve("reopened");
    open(reopened, SimilarityFunction.EUCLIDEAN, 1, 7L).close();
    try (VectorCollection c = open(reopened, SimilarityFunction.EUCLIDEAN, 1, null)) {
      assertThat(c.config().hnswParams().seed()).isEqualTo(7L);
      addAll(c, rows);
    }
    assertThat(graphBytes(reopened)).isEqualTo(graphBytes(reference));
  }

  @Test
  void emptyCollectionRecordsItsSeedBeforeAnyCommit() throws IOException {
    // The bootstrap manifest carries the seed, so no window exists in which the collection has a
    // seed that is not on disk (the recipe sidecar once had one: vectors#105).
    Path root = dir.resolve("empty");
    open(root, SimilarityFunction.EUCLIDEAN, 1, 7L).close();
    assertThat(newestManifest(root).hnswSeed()).hasValue(7L);
  }

  @Test
  void explicitSeedOnReopenIsRecordedByTheNextCommit() throws IOException {
    Path root = dir.resolve("c");
    open(root, SimilarityFunction.EUCLIDEAN, 1, 7L).close();
    try (VectorCollection c = open(root, SimilarityFunction.EUCLIDEAN, 1, 9L)) {
      c.add(Document.of("v0", rows(1, 3L)[0]));
      c.commit();
    }
    assertThat(newestManifest(root).hnswSeed()).hasValue(9L);
    try (VectorCollection c = open(root, SimilarityFunction.EUCLIDEAN, 1, null)) {
      assertThat(c.config().hnswParams().seed()).isEqualTo(9L);
    }
  }

  @Test
  void recordedSeedIsCoveredByTheManifestCrc() throws IOException {
    Path root = dir.resolve("crc");
    open(root, SimilarityFunction.EUCLIDEAN, 1, 7L).close();
    Path manifest = newestManifestPath(root);
    byte[] bytes = Files.readAllBytes(manifest);
    bytes[Manifest.HNSW_SEED_OFFSET] ^= 1;
    Files.write(manifest, bytes);
    assertThatThrownBy(() -> Manifest.fromBytes(bytes)).hasMessageContaining("self-CRC");
    assertThatThrownBy(() -> open(root, SimilarityFunction.EUCLIDEAN, 1, null).close())
        .isInstanceOf(RuntimeException.class);
  }

  @Test
  void nonHnswCollectionsRecordNoSeed() throws IOException {
    Path root = dir.resolve("flat");
    VectorCollection.builder()
        .dimension(DIM)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.FLAT)
        .storagePath(root)
        .build()
        .close();
    assertThat(newestManifest(root).hnswSeed()).isEmpty();
  }

  // ---------------------------------------------------------------------------

  private static VectorCollection open(
      Path root, SimilarityFunction metric, int threads, Long seed) {
    VectorCollectionBuilder builder =
        VectorCollection.builder()
            .dimension(DIM)
            .metric(metric)
            .indexType(IndexType.HNSW)
            .hnswM(8)
            .hnswEfConstruction(40)
            .hnswBuildThreads(threads)
            .autoCommitThreshold(Integer.MAX_VALUE);
    if (seed != null) builder.hnswSeed(seed);
    if (root != null) builder.storagePath(root);
    return builder.build();
  }

  private static void addAll(VectorCollection c, float[][] rows) {
    for (int i = 0; i < rows.length; i++) c.add(Document.of("v" + i, rows[i]));
    c.commit();
  }

  /** Builds, then returns one line per hit of 40 narrow-beam queries: id and raw score bits. */
  private static List<String> buildAndSearch(
      Path root, SimilarityFunction metric, int threads, Long seed, float[][] rows) {
    float[][] queries = rows(40, 99L);
    List<String> out = new ArrayList<>();
    try (VectorCollection c = open(root, metric, threads, seed)) {
      addAll(c, rows);
      for (float[] q : queries) {
        // A beam as narrow as k keeps the answer sensitive to the graph's shape.
        for (SearchResult.Hit h :
            c.search(SearchRequest.builder(q, 10).searchListSize(10).build()).hits()) {
          out.add(h.id() + ':' + Float.floatToRawIntBits(h.score()));
        }
        out.add("|");
      }
    }
    return out;
  }

  private static List<String> twoCommitIngestAndSearch(Path root, long seed, float[][] rows) {
    List<String> out = new ArrayList<>();
    try (VectorCollection c = open(root, SimilarityFunction.EUCLIDEAN, 1, seed)) {
      int half = rows.length / 2;
      for (int i = 0; i < half; i++) c.add(Document.of("v" + i, rows[i]));
      c.commit();
      for (int i = half; i < rows.length; i++) c.add(Document.of("v" + i, rows[i]));
      c.commit();
      for (float[] q : rows(40, 99L)) {
        for (SearchResult.Hit h :
            c.search(SearchRequest.builder(q, 10).searchListSize(10).build()).hits()) {
          out.add(h.id() + ':' + Float.floatToRawIntBits(h.score()));
        }
        out.add("|");
      }
    }
    return out;
  }

  private static List<String> idsOf(List<String> answers) {
    return answers.stream().map(a -> a.split(":")[0]).toList();
  }

  private static byte[] graphBytes(Path root) throws IOException {
    try (Stream<Path> files = Files.walk(root)) {
      List<Path> graphs =
          files
              .filter(p -> p.getFileName().toString().equals(FileFormat.GRAPH_FILE))
              .filter(p -> p.getParent().getFileName().toString().startsWith("gen-"))
              .sorted()
              .toList();
      assertThat(graphs).as("committed graph.bin under " + root).isNotEmpty();
      return Files.readAllBytes(graphs.getLast());
    }
  }

  private static Path newestManifestPath(Path root) throws IOException {
    try (Stream<Path> gens = Files.list(root)) {
      return gens.filter(p -> p.getFileName().toString().startsWith("gen-"))
          .sorted()
          .reduce((a, b) -> b)
          .orElseThrow()
          .resolve(FileFormat.MANIFEST_FILE);
    }
  }

  private static Manifest newestManifest(Path root) throws IOException {
    return Manifest.readFrom(newestManifestPath(root));
  }

  private static HnswGraph graph(Path root) throws IOException {
    return HnswGraphCodec.decode(graphBytes(root));
  }

  private static List<Integer> levels(HnswGraph g) {
    List<Integer> levels = new ArrayList<>(g.size());
    for (int i = 0; i < g.size(); i++) levels.add(g.nodeLevel(i));
    return levels;
  }

  private static float[][] rows(int n, long seed) {
    Random random = new Random(seed);
    float[][] rows = new float[n][DIM];
    for (float[] row : rows) for (int d = 0; d < DIM; d++) row[d] = (float) random.nextGaussian();
    return rows;
  }
}
