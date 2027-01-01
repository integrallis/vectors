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
import com.integrallis.vectors.db.VectorCollectionBuilder;
import com.integrallis.vectors.db.VectorCollectionConfig;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * {@code hnswSeed} and {@code hnswDeterministicParallelBuild} reach the collection over HTTP
 * (#278).
 */
class HnswSeedAndDeterministicBuildTest {

  private static final ObjectMapper JSON = ObjectMapperHolder.shared();
  private static final int DIM = 16;

  @Test
  void seedAndDeterministicBuildAreAppliedWhenSet() throws Exception {
    try (VectorsServer.ServerHandle handle = VectorsServer.start(ServerConfig.forTesting())) {
      var response =
          post(
              handle.port(),
              "{\"name\":\"seeded\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\","
                  + "\"hnswSeed\":42,\"hnswDeterministicParallelBuild\":true}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
      var hnsw = handle.registry().get("seeded").orElseThrow().config().hnswParams();
      assertThat(hnsw.seed()).isEqualTo(42L);
      assertThat(hnsw.seedExplicit()).isTrue();
      assertThat(hnsw.deterministicParallel()).isTrue();
    }
  }

  @Test
  void seedAndDeterministicBuildAreOffWhenOmitted() throws Exception {
    try (VectorsServer.ServerHandle handle = VectorsServer.start(ServerConfig.forTesting())) {
      var response =
          post(
              handle.port(),
              "{\"name\":\"plain\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\"}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
      var hnsw = handle.registry().get("plain").orElseThrow().config().hnswParams();
      assertThat(hnsw.seedExplicit()).isFalse();
      assertThat(hnsw.seed()).isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
      assertThat(hnsw.deterministicParallel()).isFalse();
    }
  }

  /** Only a JSON integer is a seed, and only a JSON boolean is the flag: no coercion. */
  @ParameterizedTest
  @ValueSource(
      strings = {
        "\"hnswSeed\":1.5",
        "\"hnswSeed\":1.0",
        "\"hnswSeed\":1e3",
        "\"hnswSeed\":\"42\"",
        "\"hnswSeed\":true",
        "\"hnswSeed\":9223372036854775808",
        "\"hnswSeed\":[42]",
        "\"hnswDeterministicParallelBuild\":1",
        "\"hnswDeterministicParallelBuild\":0",
        "\"hnswDeterministicParallelBuild\":\"true\"",
        "\"hnswDeterministicParallelBuild\":\"yes\"",
      })
  void nonLiteralValuesAreRefused(String field) throws Exception {
    try (VectorsServer.ServerHandle handle = VectorsServer.start(ServerConfig.forTesting())) {
      var response =
          post(
              handle.port(),
              "{\"name\":\"c\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\","
                  + field
                  + "}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(400);
      assertThat(handle.registry().get("c")).isEmpty();
    }
  }

  /** Extremes and JSON null are accepted; null means the same as leaving the field out. */
  @ParameterizedTest
  @ValueSource(
      strings = {
        "\"hnswSeed\":-9223372036854775808",
        "\"hnswSeed\":9223372036854775807",
        "\"hnswSeed\":-1",
        "\"hnswSeed\":null",
        "\"hnswDeterministicParallelBuild\":false",
        "\"hnswDeterministicParallelBuild\":null",
      })
  void literalValuesAreAccepted(String field) throws Exception {
    try (VectorsServer.ServerHandle handle = VectorsServer.start(ServerConfig.forTesting())) {
      var response =
          post(
              handle.port(),
              "{\"name\":\"c\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\","
                  + field
                  + "}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
    }
  }

  /** The two fields configure an HNSW graph; on any other index type they would do nothing. */
  @ParameterizedTest
  @CsvSource({
    "FLAT, '\"hnswSeed\":42'",
    "FLAT, '\"hnswDeterministicParallelBuild\":true'",
    "FLAT, '\"hnswDeterministicParallelBuild\":false'",
    "VAMANA, '\"hnswSeed\":42'",
    "IVF_FLAT, '\"hnswDeterministicParallelBuild\":true'",
    "IVF_PQ, '\"hnswSeed\":42'",
  })
  void refusedOnIndexTypesOtherThanHnsw(String indexType, String field) throws Exception {
    try (VectorsServer.ServerHandle handle = VectorsServer.start(ServerConfig.forTesting())) {
      var response =
          post(
              handle.port(),
              "{\"name\":\"c\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\""
                  + indexType
                  + "\","
                  + field
                  + "}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(400);
      assertThat(handle.registry().get("c")).isEmpty();
    }
  }

  /**
   * The blocker from the #289 review: a restarted server rebuilt the collection without the
   * deterministic flag or the thread count, and the next append built a different graph.
   */
  @Test
  void deterministicBuildSurvivesRestart(@TempDir Path restartedDir, @TempDir Path twinDir)
      throws Exception {
    String create =
        "{\"name\":\"c\",\"dimension\":"
            + DIM
            + ",\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\",\"hnswSeed\":42,"
            + "\"hnswDeterministicParallelBuild\":true,\"hnswBuildThreads\":4}";
    VectorCollectionConfig.HnswParams before;
    try (var h = VectorsServer.start(persistent(restartedDir))) {
      assertCreated(post(h.port(), create));
      upsert(h.port(), vectors(1, 1500), 0);
      before = h.registry().get("c").orElseThrow().config().hnswParams();
    }
    String restarted;
    try (var h = VectorsServer.start(persistent(restartedDir))) {
      assertThat(h.registry().get("c").orElseThrow().config().hnswParams()).isEqualTo(before);
      upsert(h.port(), vectors(2, 300), 1500);
      restarted = results(h.port());
    }
    String twin;
    try (var h = VectorsServer.start(persistent(twinDir))) {
      assertCreated(post(h.port(), create));
      upsert(h.port(), vectors(1, 1500), 0);
      upsert(h.port(), vectors(2, 300), 1500);
      twin = results(h.port());
    }
    assertThat(restarted).isEqualTo(twin);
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

  private static void upsert(int port, float[][] vectors, int firstId) throws Exception {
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
    var response = post(port, "/v1/collections/c/documents", JSON.writeValueAsString(body));
    assertThat(response.statusCode()).as(response.body()).isEqualTo(200);
  }

  /** Top-10 ids and scores for 100 fixed queries, one line per query. */
  private static String results(int port) throws Exception {
    List<String> lines = new ArrayList<>();
    for (float[] query : vectors(999, 100)) {
      ObjectNode body = JSON.createObjectNode();
      ArrayNode vector = body.putArray("queryVector");
      for (float x : query) {
        vector.add(x);
      }
      body.put("k", 10);
      body.put("efSearch", 10);
      var response = post(port, "/v1/collections/c/search", JSON.writeValueAsString(body));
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

  private static HttpResponse<String> post(int port, String body) throws Exception {
    return post(port, "/v1/collections", body);
  }

  private static HttpResponse<String> post(int port, String path, String body) throws Exception {
    HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    return client.send(
        HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
            .timeout(Duration.ofSeconds(60))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build(),
        HttpResponse.BodyHandlers.ofString());
  }
}
