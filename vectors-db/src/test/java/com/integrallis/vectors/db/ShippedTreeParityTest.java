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

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.storage.FileFormat;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * A follower that pulled a generation appends exactly like the leader (#294): the pull carries
 * graph-tree.bin, over full and chunked shipping, so the follower starts its append from the tree
 * the leader's graph carries.
 *
 * <p>Runs in {@code shippingScalarTest} (forced scalar provider), so score bits cannot differ for
 * reasons unrelated to construction (#237).
 */
@Tag("scalar-determinism")
class ShippedTreeParityTest {

  private static final int DIM = 24;

  @TempDir Path dir;

  @ParameterizedTest(name = "incremental={0} M={1} n={2}+{3}")
  @CsvSource({
    "false, 8, 1500, 300",
    "true, 8, 1500, 300",
    "false, 16, 2000, 1",
    "true, 16, 2000, 32",
    "true, 6, 800, 800",
  })
  void aFollowerAppendsExactlyLikeTheLeader(boolean incremental, int m, int first, int second)
      throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path leaderRoot = dir.resolve("leader");
    Path followerRoot = dir.resolve("follower");
    try (var shipper =
            incremental
                ? GenerationShippingSubscriber.incremental(backend, "repl", 2)
                : new GenerationShippingSubscriber(backend, "repl");
        var leader = builder(leaderRoot, m).replicateTo(shipper).build()) {
      add(leader, rows(1, first), 0);
      IncrementalShippingContractTest.awaitGeneration(backend, leader.generationNumber());
      long pulled = GenerationSync.pull(backend, "repl", followerRoot);
      Path followerGen = followerRoot.resolve(FileFormat.generationDirName(pulled));
      Path leaderGen = leaderRoot.resolve(FileFormat.generationDirName(leader.generationNumber()));
      assertThat(followerGen.resolve(FileFormat.GRAPH_TREE_FILE)).exists();
      assertThat(Files.readAllBytes(followerGen.resolve(FileFormat.GRAPH_TREE_FILE)))
          .as("the pulled tree is the leader's")
          .isEqualTo(Files.readAllBytes(leaderGen.resolve(FileFormat.GRAPH_TREE_FILE)));
      add(leader, rows(2, second), first);
    }
    try (var follower = builder(followerRoot, m).build()) {
      add(follower, rows(2, second), first);
    }
    assertThat(Files.readAllBytes(newestGraph(followerRoot)))
        .as("graph.bin after the same append on leader and follower")
        .isEqualTo(Files.readAllBytes(newestGraph(leaderRoot)));
  }

  /**
   * A chunked publication written before the tree was carried (recipe version 1, no tree) is still
   * read: the follower opens it, derives the tree, and its next commit writes one.
   */
  @org.junit.jupiter.api.Test
  void aVersionOneRecipeIsStillRead() throws Exception {
    var backend = new IncrementalShippingContractTest.ObservedBackend();
    Path leaderRoot = dir.resolve("leader");
    Path followerRoot = dir.resolve("follower");
    long generation;
    try (var shipper = GenerationShippingSubscriber.incremental(backend, "repl", 2);
        var leader = builder(leaderRoot, 8).replicateTo(shipper).build()) {
      add(leader, rows(1, 600), 0);
      generation = leader.generationNumber();
      IncrementalShippingContractTest.awaitGeneration(backend, generation);
    }
    // Rewrite the publication as version 1 would have written it: the tree's entry removed, the
    // version field set to 1, the recipe digest and the CURRENT pointer's hash recomputed.
    String recipeKey =
        "repl/replication-v1/generations/" + FileFormat.generationDirName(generation);
    byte[] v2 = backend.get(recipeKey);
    assertThat(java.nio.ByteBuffer.wrap(v2).getInt(4))
        .isEqualTo(ChunkedGenerationTransport.RECIPE_VERSION);
    byte[] v1 = RecipeRewriter.asVersionOne(v2);
    backend.put(recipeKey, v1);
    byte[] pointer = backend.get("repl/" + FileFormat.CURRENT_FILE);
    java.nio.ByteBuffer.wrap(pointer)
        .order(java.nio.ByteOrder.LITTLE_ENDIAN)
        .position(24)
        .put(java.security.MessageDigest.getInstance("SHA-256").digest(v1));
    backend.put("repl/" + FileFormat.CURRENT_FILE, pointer);

    long pulled = GenerationSync.pull(backend, "repl", followerRoot);
    assertThat(pulled).isEqualTo(generation);
    Path followerGen = followerRoot.resolve(FileFormat.generationDirName(pulled));
    assertThat(followerGen.resolve(FileFormat.GRAPH_TREE_FILE)).doesNotExist();
    try (var follower = builder(followerRoot, 8).build()) {
      assertThat(follower.size()).isEqualTo(600);
      add(follower, rows(2, 50), 600);
    }
    assertThat(newestGraph(followerRoot).resolveSibling(FileFormat.GRAPH_TREE_FILE)).exists();
  }

  /** Re-encodes a version 2 recipe as version 1 by dropping graph-tree.bin. */
  static final class RecipeRewriter {
    static byte[] asVersionOne(byte[] recipe) throws Exception {
      byte[] payload = java.util.Arrays.copyOf(recipe, recipe.length - 32);
      var in = new java.io.DataInputStream(new java.io.ByteArrayInputStream(payload));
      var buffer = new java.io.ByteArrayOutputStream();
      var out = new java.io.DataOutputStream(buffer);
      out.writeInt(in.readInt()); // magic
      in.readInt();
      out.writeInt(1);
      int manifestLength = in.readInt();
      out.writeInt(manifestLength);
      out.write(in.readNBytes(manifestLength));
      // HNSW generations here are not segmented, so no descriptors follow.
      int count = in.readInt();
      var kept = new java.io.ByteArrayOutputStream();
      var keptOut = new java.io.DataOutputStream(kept);
      int written = 0;
      for (int i = 0; i < count; i++) {
        String name = in.readUTF();
        long length = in.readLong();
        int chunks = in.readInt();
        byte[] body = in.readNBytes(36 * chunks);
        if (name.equals(FileFormat.GRAPH_TREE_FILE)) {
          continue;
        }
        keptOut.writeUTF(name);
        keptOut.writeLong(length);
        keptOut.writeInt(chunks);
        keptOut.write(body);
        written++;
      }
      assertThat(written).as("the tree was the one file dropped").isEqualTo(count - 1);
      out.writeInt(written);
      out.write(kept.toByteArray());
      out.flush();
      byte[] rewritten = buffer.toByteArray();
      byte[] digest = java.security.MessageDigest.getInstance("SHA-256").digest(rewritten);
      byte[] result = java.util.Arrays.copyOf(rewritten, rewritten.length + 32);
      System.arraycopy(digest, 0, result, rewritten.length, 32);
      return result;
    }
  }

  private static VectorCollectionBuilder builder(Path root, int m) {
    return VectorCollection.builder()
        .dimension(DIM)
        .metric(SimilarityFunction.EUCLIDEAN)
        .indexType(IndexType.HNSW)
        .hnswM(m)
        .hnswEfConstruction(40)
        .hnswBuildThreads(1)
        .hnswSeed(42)
        .autoCommitThreshold(Integer.MAX_VALUE)
        .storagePath(root);
  }

  private static void add(VectorCollection c, float[][] rows, int firstId) {
    for (int i = 0; i < rows.length; i++) {
      c.add(Document.of("d" + (firstId + i), rows[i]));
    }
    c.commit();
  }

  private static Path newestGraph(Path root) throws Exception {
    try (var files = Files.walk(root)) {
      return files
          .filter(p -> p.getFileName().toString().equals(FileFormat.GRAPH_FILE))
          .filter(p -> p.getParent().getFileName().toString().startsWith("gen-"))
          .sorted()
          .reduce((x, y) -> y)
          .orElseThrow();
    }
  }

  private static float[][] rows(long seed, int n) {
    Random random = new Random(seed);
    float[][] rows = new float[n][DIM];
    for (float[] row : rows) {
      for (int d = 0; d < DIM; d++) {
        row[d] = (float) random.nextGaussian();
      }
    }
    return rows;
  }
}
