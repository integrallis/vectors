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

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.integrallis.vectors.collection.config.CreateRequestFile;
import com.integrallis.vectors.db.VectorCollectionBuilder;
import com.integrallis.vectors.db.VectorCollectionConfig;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A collection reopened by a restarted server is built with the configuration it was created with,
 * not only the dimension, metric, index type and quantizer that the manifest records.
 */
class ReopenBuildConfigTest {

  private static final ObjectMapper JSON = ObjectMapperHolder.shared();
  private static final HttpClient CLIENT =
      HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
  private static final int DIM = 16;

  /** Every creation knob of each index family, set to a non-default value. */
  private static String createBody(String name, String indexType) {
    String knobs =
        switch (indexType) {
          case "HNSW" ->
              "\"quantizer\":\"SQ8\",\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswBuildThreads\":1,"
                  + "\"hnswSeed\":7,\"hnswDeterministicParallelBuild\":true";
          case "VAMANA" ->
              "\"vamanaMaxDegree\":12,\"vamanaSearchListSize\":24,\"vamanaAlpha\":1.3,"
                  + "\"vamanaBuildThreads\":1";
          case "IVF_FLAT" -> "\"ivfK\":4,\"ivfNprobe\":2,\"ivfMaxIter\":7";
          case "IVF_PQ" ->
              "\"ivfK\":4,\"ivfNprobe\":2,\"ivfMaxIter\":7,\"ivfPqSubspaces\":4,"
                  + "\"ivfPqClusters\":16,\"ivfRescoreFactor\":3";
          default -> throw new IllegalArgumentException(indexType);
        };
    return "{\"name\":\""
        + name
        + "\",\"dimension\":"
        + DIM
        + ",\"metric\":\"EUCLIDEAN\",\"indexType\":\""
        + indexType
        + "\",\"autoCommitThreshold\":50000,"
        + knobs
        + "}";
  }

  @ParameterizedTest
  @ValueSource(strings = {"HNSW", "VAMANA", "IVF_FLAT", "IVF_PQ"})
  void everyCreationKnobSurvivesRestart(String indexType, @TempDir Path dataDir) throws Exception {
    VectorCollectionConfig before;
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertCreated(post(h.port(), "/v1/collections", createBody("c", indexType)));
      upsert(h.port(), "c", vectors(1, 400), 0);
      before = h.registry().get("c").orElseThrow().config();
    }
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertThat(h.registry().get("c").orElseThrow().config()).isEqualTo(before);
    }
  }

  @Test
  void restartedHnswCollectionAppendsLikeOneNeverRestarted(
      @TempDir Path restartedDir, @TempDir Path twinDir) throws Exception {
    String create = createBody("c", "HNSW");
    String restarted;
    try (var h = VectorsServer.start(persistent(restartedDir))) {
      assertCreated(post(h.port(), "/v1/collections", create));
      upsert(h.port(), "c", vectors(1, 1500), 0);
    }
    try (var h = VectorsServer.start(persistent(restartedDir))) {
      upsert(h.port(), "c", vectors(2, 300), 1500);
      restarted = results(h.port(), "c");
    }
    String twin;
    try (var h = VectorsServer.start(persistent(twinDir))) {
      assertCreated(post(h.port(), "/v1/collections", create));
      upsert(h.port(), "c", vectors(1, 1500), 0);
      upsert(h.port(), "c", vectors(2, 300), 1500);
      twin = results(h.port(), "c");
    }
    assertThat(restarted).isEqualTo(twin);
  }

  @Test
  void collectionWithoutARecordedRequestStillReopens(@TempDir Path dataDir) throws Exception {
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertCreated(post(h.port(), "/v1/collections", createBody("c", "HNSW")));
      upsert(h.port(), "c", vectors(1, 100), 0);
    }
    Files.delete(dataDir.resolve("c").resolve(CreateRequestFile.FILE_NAME));
    try (var h = VectorsServer.start(persistent(dataDir))) {
      var reopened = h.registry().get("c").orElseThrow();
      assertThat(reopened.size()).isEqualTo(100);
      assertThat(reopened.config().hnswParams().m())
          .isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_M);
    }
  }

  @ParameterizedTest
  @ValueSource(
      strings = {
        "\"dimension\":16,\"dimension\":17",
        "\"indexType\":\"HNSW\",\"indexType\":\"FLAT\"",
        "\"name\":\"c\",\"name\":\"other\"",
        "\"formatVersion\":1,\"formatVersion\":2",
        "\"hnswM\":8,\"hnswM\":8,\"hnswNotAField\":8",
        "\"hnswM\":8,\"hnswM\":0",
      })
  void aRecordedRequestThatCannotBeTrustedRefusesTheReopen(String edit, @TempDir Path dataDir)
      throws Exception {
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertCreated(post(h.port(), "/v1/collections", createBody("c", "HNSW")));
      upsert(h.port(), "c", vectors(1, 100), 0);
    }
    Path file = dataDir.resolve("c").resolve(CreateRequestFile.FILE_NAME);
    String[] fromTo = edit.split(",", 2);
    String json = Files.readString(file);
    assertThat(json).contains(fromTo[0]);
    Files.writeString(file, json.replace(fromTo[0], fromTo[1]));
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertThat(h.registry().get("c")).isEmpty();
    }
  }

  @Test
  void aRejectedCreateLeavesNoRecordedRequest(@TempDir Path dataDir) throws Exception {
    try (var h = VectorsServer.start(persistent(dataDir))) {
      var response =
          post(
              h.port(),
              "/v1/collections",
              "{\"name\":\"c\",\"dimension\":16,\"metric\":\"EUCLIDEAN\","
                  + "\"indexType\":\"IVF_PQ\",\"ivfPqClusters\":300}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(400);
    }
    assertThat(dataDir.resolve("c").resolve(CreateRequestFile.FILE_NAME)).doesNotExist();
  }

  /**
   * A collection kept closed keeps its evidence: a create with the same name is refused with 409
   * naming the reason, and neither the recorded request nor the generations change.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\"hnswM\":24", "\"dimension\":8"})
  void aCreateDoesNotOverwriteACollectionKeptClosed(String override, @TempDir Path dataDir)
      throws Exception {
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertCreated(post(h.port(), "/v1/collections", createBody("c", "HNSW")));
      upsert(h.port(), "c", vectors(1, 100), 0);
    }
    Path file = dataDir.resolve("c").resolve(CreateRequestFile.FILE_NAME);
    String corrupted = Files.readString(file).replace("\"dimension\":16", "\"dimension\":17");
    Files.writeString(file, corrupted);
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertThat(h.registry().get("c")).isEmpty();
      String create =
          "{\"name\":\"c\",\"dimension\":16,\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\","
              + override
              + "}";
      var response = post(h.port(), "/v1/collections", create);
      assertThat(response.statusCode()).as(response.body()).isEqualTo(409);
      assertThat(response.body()).contains("c").contains("dimension=17");
      assertThat(h.registry().get("c")).isEmpty();
    }
    assertThat(Files.readString(file)).isEqualTo(corrupted);
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertThat(h.registry().get("c")).isEmpty();
    }
  }

  /** Generations that appear after startup were never opened; a create must not claim them. */
  @Test
  void aCreateDoesNotClaimGenerationsItDidNotOpen(@TempDir Path dataDir, @TempDir Path elsewhere)
      throws Exception {
    try (var h = VectorsServer.start(persistent(elsewhere))) {
      assertCreated(post(h.port(), "/v1/collections", createBody("c", "HNSW")));
      upsert(h.port(), "c", vectors(1, 100), 0);
    }
    try (var h = VectorsServer.start(persistent(dataDir))) {
      copyTree(elsewhere.resolve("c"), dataDir.resolve("c"));
      String before = Files.readString(dataDir.resolve("c").resolve(CreateRequestFile.FILE_NAME));
      var response = post(h.port(), "/v1/collections", createBody("c", "HNSW"));
      assertThat(response.statusCode()).as(response.body()).isEqualTo(409);
      assertThat(Files.readString(dataDir.resolve("c").resolve(CreateRequestFile.FILE_NAME)))
          .isEqualTo(before);
    }
  }

  /** The file writer itself refuses, whatever route reaches it. */
  @Test
  void theRecordedRequestIsNeverReplacedBesideGenerations(@TempDir Path dataDir) throws Exception {
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertCreated(post(h.port(), "/v1/collections", createBody("c", "HNSW")));
      upsert(h.port(), "c", vectors(1, 50), 0);
    }
    Path root = dataDir.resolve("c");
    String before = Files.readString(root.resolve(CreateRequestFile.FILE_NAME));
    var other =
        JSON.readValue(
            "{\"name\":\"c\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"FLAT\"}",
            com.integrallis.vectors.collection.config.CreateCollectionRequest.class);
    org.assertj.core.api.Assertions.assertThatThrownBy(() -> CreateRequestFile.write(root, other))
        .isInstanceOf(java.io.IOException.class);
    assertThat(Files.readString(root.resolve(CreateRequestFile.FILE_NAME))).isEqualTo(before);
  }

  /** A generation directory alone, without its CURRENT pointer, still belongs to a collection. */
  @Test
  void aCreateDoesNotClaimGenerationsWithoutACurrentPointer(@TempDir Path dataDir)
      throws Exception {
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertCreated(post(h.port(), "/v1/collections", createBody("c", "HNSW")));
      upsert(h.port(), "c", vectors(1, 50), 0);
    }
    Path root = dataDir.resolve("c");
    Files.delete(root.resolve("CURRENT"));
    String before = Files.readString(root.resolve(CreateRequestFile.FILE_NAME));
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertThat(h.registry().get("c")).isEmpty();
      var response = post(h.port(), "/v1/collections", createBody("c", "HNSW"));
      assertThat(response.statusCode()).as(response.body()).isEqualTo(409);
      assertThat(response.body()).contains("no CURRENT pointer");
    }
    assertThat(Files.readString(root.resolve(CreateRequestFile.FILE_NAME))).isEqualTo(before);
  }

  /** A crash after the request was recorded but before the first generation may be retried. */
  @Test
  void aDirectoryHoldingOnlyARecordedRequestMayBeCreatedAgain(@TempDir Path dataDir)
      throws Exception {
    Path root = Files.createDirectories(dataDir.resolve("c"));
    Files.writeString(
        root.resolve(CreateRequestFile.FILE_NAME),
        "{\"formatVersion\":1,\"request\":{\"name\":\"c\",\"dimension\":8,"
            + "\"metric\":\"EUCLIDEAN\",\"indexType\":\"FLAT\"}}");
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertThat(h.registry().get("c")).isEmpty();
      assertCreated(post(h.port(), "/v1/collections", createBody("c", "HNSW")));
      upsert(h.port(), "c", vectors(1, 50), 0);
    }
    try (var h = VectorsServer.start(persistent(dataDir))) {
      assertThat(h.registry().get("c").orElseThrow().config().hnswParams().m()).isEqualTo(8);
    }
  }

  private static void copyTree(Path from, Path to) throws Exception {
    try (var walk = Files.walk(from)) {
      for (Path p : (Iterable<Path>) walk::iterator) {
        Path target = to.resolve(from.relativize(p).toString());
        if (Files.isDirectory(p)) {
          Files.createDirectories(target);
        } else {
          Files.copy(p, target);
        }
      }
    }
  }

  private static ServerConfig persistent(Path dataDir) {
    return new ServerConfig(0, dataDir.toAbsolutePath(), 64, 5);
  }

  private static void assertCreated(HttpResponse<String> response) {
    assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
  }

  private static float[][] vectors(long seed, int n) {
    Random random = new Random(seed);
    float[][] out = new float[n][DIM];
    for (float[] v : out) {
      for (int i = 0; i < DIM; i++) {
        v[i] = (float) random.nextGaussian();
      }
    }
    return out;
  }

  private static void upsert(int port, String name, float[][] vectors, int firstId)
      throws Exception {
    ObjectNode body = JSON.createObjectNode();
    ArrayNode docs = body.putArray("documents");
    for (int i = 0; i < vectors.length; i++) {
      ObjectNode doc = docs.addObject();
      doc.put("id", "d" + (firstId + i));
      ArrayNode vector = doc.putArray("vector");
      for (float x : vectors[i]) {
        vector.add(x);
      }
    }
    var response =
        post(port, "/v1/collections/" + name + "/documents", JSON.writeValueAsString(body));
    assertThat(response.statusCode()).as(response.body()).isEqualTo(200);
  }

  /** Top-10 ids and scores for 100 fixed queries, one line per query. */
  private static String results(int port, String name) throws Exception {
    List<String> lines = new ArrayList<>();
    for (float[] query : vectors(999, 100)) {
      ObjectNode body = JSON.createObjectNode();
      ArrayNode vector = body.putArray("queryVector");
      for (float x : query) {
        vector.add(x);
      }
      body.put("k", 10);
      body.put("efSearch", 10);
      var response =
          post(port, "/v1/collections/" + name + "/search", JSON.writeValueAsString(body));
      assertThat(response.statusCode()).as(response.body()).isEqualTo(200);
      StringBuilder line = new StringBuilder();
      for (JsonNode hit : JSON.readTree(response.body()).get("hits")) {
        line.append(hit.get("id").asText()).append(':').append(hit.get("score").asDouble());
        line.append(',');
      }
      lines.add(line.toString());
    }
    return String.join("\n", lines);
  }

  private static HttpResponse<String> post(int port, String path, String body) throws Exception {
    return CLIENT.send(
        HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
            .timeout(Duration.ofSeconds(60))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build(),
        HttpResponse.BodyHandlers.ofString());
  }
}
